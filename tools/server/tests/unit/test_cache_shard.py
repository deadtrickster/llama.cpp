import glob
import os
import re
import shutil
import socket

import pytest
from utils import *

# [shard] one owner box writes a conversation; another box restores it by streaming the owner's records over HTTP
# into memory, writes nothing of it to its own disk, and with --cache-tier-peer-forward sends its later records back to
# the owner. Plus the content model key, which lets a copy of the model at another path read the same records.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
MORE = " Then the fox ran into the woods and found a small stream full of fish."


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_server(cache_dir: str, log: str, extra: list[str] | None = None, model: str = MODEL) -> ServerProcess:
    if not os.path.exists(model):
        pytest.skip(f"test model not available: {model}")

    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "n_probs": 5})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def cache_files(d: str) -> dict:
    """the cache's own files in `d`: records and pack stores. Every server also writes its metadata into
    --slot-save-path (lock-<key>, eta-dataset/, mem-plan-measured.txt) whatever conversation it serves, and those
    say nothing about what of a conversation reached this disk"""
    return {n: s for n, s in payload_files(d).items() if n.startswith(("l2p-", "pkp-", "pkc-"))}


def disk_bytes(d: str) -> int:
    return sum(cache_files(d).values())


def write_record(cache_dir: str, log: str, extra: list[str] | None = None, model: str = MODEL,
                 prompt: str = PROMPT) -> None:
    """a conversation on the owner's disk: written at the reply end and flushed by a clean stop"""
    for i in range(3):
        server = make_server(cache_dir, f"{log}.{i}", extra, model)
        server.start()
        try:
            complete(server, prompt)
            complete(server, "Hi.", n_predict=1)
        finally:
            server.stop()
        if records(cache_dir):
            return
    pytest.fail(f"no record in {cache_dir}")


def first_token_probs(body: dict) -> list:
    probs = body.get("completion_probabilities") or []
    return probs[0] if probs else None


def log_text(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_reader_restores_from_owner_and_writes_nothing(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))

    # the reference: the owner restoring its own record
    owner = make_server(owner_dir, str(tmp_path / "own.log"))
    owner.start()
    try:
        ref = complete(owner, PROMPT)
    finally:
        owner.stop()
    assert ref["timings"]["cache_n"] > 0, f"the owner did not restore its own record: {ref['timings']}"

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"), ["--cache-tier-serve", f"127.0.0.1:{port}"])
    owner.start()
    before = payload_files(owner_dir)
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"])
        reader.start()
        try:
            got = complete(reader, PROMPT)
        finally:
            reader.stop()
    finally:
        owner.stop()

    assert got["timings"]["cache_n"] > 0, f"the reader did not restore from the owner: {got['timings']}"
    assert got["content"] == ref["content"]
    assert first_token_probs(got) == first_token_probs(ref), "first-token probabilities differ from the owner's restore"

    # nothing of the owner's conversation reached the reader's disk: the restore streamed into RAM, and without an
    # ingesting owner the shutdown flush had nowhere to go but was not written here either
    assert disk_bytes(reader_dir) == 0, f"the reader wrote {cache_files(reader_dir)}"
    # and the owner's files are the owner's: a reader only reads them
    assert set(before) <= set(payload_files(owner_dir))


def test_reader_forwards_its_records_to_the_owner(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))
    n_before = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"])
        reader.start()
        try:
            first = complete(reader, PROMPT)
            longer = complete(reader, PROMPT + MORE, n_predict=8)
        finally:
            reader.stop()

        # the owner took the reader's records as its own: a longer one than it wrote
        deadline = time.time() + 20
        n_after = n_before
        while time.time() < deadline:
            n_after = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))
            if n_after > n_before:
                break
            time.sleep(0.2)
    finally:
        owner.stop()

    assert first["timings"]["cache_n"] > 0
    assert n_after > n_before, f"no longer record reached the owner: {records(owner_dir)}"
    assert disk_bytes(reader_dir) == 0, f"the reader wrote {cache_files(reader_dir)}"
    assert "took a forwarded record" in log_text(str(tmp_path / "owner.log"))

    # and the owner restores what the reader forwarded
    owner = make_server(owner_dir, str(tmp_path / "owner2.log"))
    owner.start()
    try:
        again = complete(owner, PROMPT + MORE, n_predict=8)
    finally:
        owner.stop()
    assert again["timings"]["cache_n"] > n_before, f"the forwarded record did not restore: {again['timings']}"


def test_reader_forwards_under_mem_static(tmp_path):
    """[mem-static] the reader sends a record as pieces of its job's buffers: the owner takes it and restores it.
    Every server has the static pool's geometry, which the record key names"""
    geo = ["--kv-unified", "--seq-max", "2", "--pool-static"]
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"), geo)
    n_before = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        geo + ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             geo + ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward",
                                    "--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])
        reader.start()
        try:
            complete(reader, PROMPT)
            complete(reader, PROMPT + MORE, n_predict=8)
        finally:
            reader.stop()
        deadline = time.time() + 20
        n_after = n_before
        while time.time() < deadline:
            n_after = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))
            if n_after > n_before:
                break
            time.sleep(0.2)
    finally:
        owner.stop()

    reader_log = log_text(str(tmp_path / "reader.log"))
    assert "[mem-static] state arena 64 MiB" in reader_log
    assert " - L2: forwarded " in reader_log, "the reader forwarded nothing"
    assert n_after > n_before, f"no longer record reached the owner: {records(owner_dir)}"
    assert disk_bytes(reader_dir) == 0, f"the reader wrote {cache_files(reader_dir)}"

    owner = make_server(owner_dir, str(tmp_path / "owner2.log"), geo)
    owner.start()
    try:
        again = complete(owner, PROMPT + MORE, n_predict=8)
    finally:
        owner.stop()
    assert again["timings"]["cache_n"] > n_before, f"the forwarded record did not restore: {again['timings']}"


def test_content_key_reads_a_copy_and_the_path_key(tmp_path):
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "w.log"))
    path_records = records(d)

    # the same records under the content key: the path key is an alias, read and restored
    server = make_server(d, str(tmp_path / "c1.log"), ["--cache-tier-model-key", "content"])
    server.start()
    try:
        got = complete(server, PROMPT)
    finally:
        server.stop()
    assert got["timings"]["cache_n"] > 0, f"a path-key record did not restore under the content key: {got['timings']}"

    # a copy of the model at another path with another mtime is the same content: it reads the content-key records
    copy = str(tmp_path / "copy" / "model-copy.gguf")
    os.makedirs(os.path.dirname(copy))
    shutil.copyfile(MODEL, copy)
    os.utime(copy, (1, 1))
    assert len(records(d)) > len(path_records) or any(r not in path_records for r in records(d)), \
        "no record was written under the content key"

    server = make_server(d, str(tmp_path / "c2.log"), ["--cache-tier-model-key", "content"], model=copy)
    server.start()
    try:
        got2 = complete(server, PROMPT)
    finally:
        server.stop()
    assert got2["timings"]["cache_n"] > 0, f"the copy did not read the content-key records: {got2['timings']}"

    # and the path key alone does not: that is the failure the content key is for
    server = make_server(d, str(tmp_path / "c3.log"), model=copy)
    server.start()
    try:
        got3 = complete(server, PROMPT)
    finally:
        server.stop()
    assert got3["timings"]["cache_n"] == 0


def wear_mib(log: str, trigger: str) -> float:
    vals = re.findall(rf"\b{trigger} ([0-9.]+)", log)
    return float(vals[-1]) if vals else 0.0


TURNS = [PROMPT + " " + ("And then? " * i) for i in range(1, 6)]


def run_turns(tmp_path, name: str, extra: list[str], idle_s: float = 1.5) -> str:
    d = str(tmp_path / name)
    log = str(tmp_path / f"{name}.log")
    # a record per --cache-tier-record-tokens: the reply-end write of a short turn is rows only, the case tips fix
    server = make_server(d, log, ["--cache-tier-record-tokens", "1024"] + extra)
    server.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "50"}
    server.start()
    try:
        for t in TURNS:
            complete(server, t)
        time.sleep(idle_s)
        server.make_request("GET", "/slots")
        time.sleep(0.3)
        server.make_request("GET", "/slots")
    finally:
        server.stop()
    return log_text(log)


def test_tip_records_follow_the_budget(tmp_path):
    off = run_turns(tmp_path, "off", [])
    on = run_turns(tmp_path, "on", ["--cache-tier-tip-records", "--cache-tier-tip-budget-mib", "64"])
    tight = run_turns(tmp_path, "tight", ["--cache-tier-tip-records", "--cache-tier-tip-budget-mib", "1"])

    assert wear_mib(off, "tip") == 0.0
    assert wear_mib(on, "tip") > 0.0, "no tip record under a budget with room"
    # every turn got its tip record under the loose budget; the tight one stopped once a MiB was spent
    assert "tip record refused" in tight
    assert wear_mib(tight, "tip") < wear_mib(on, "tip")


def test_idle_seated_conversation_gets_a_tip_record(tmp_path):
    # the reply-end tips run out of a 1 MiB budget; once its 1 s window has passed, the idle seat gets its tip
    log = run_turns(tmp_path, "idle", ["--cache-tier-tip-records", "--cache-tier-tip-idle-s", "1", "--cache-tier-tip-budget-mib", "1",
                                       "--cache-tier-tip-window-s", "1"], idle_s=3.0)
    assert "tip record refused" in log
    assert "tip record of an idle conversation" in log


def test_takeover_moves_the_writer_and_releases_the_old_copy(tmp_path):
    owner_dir = str(tmp_path / "owner")
    new_dir = str(tmp_path / "new")
    write_record(owner_dir, str(tmp_path / "w.log"))
    before = records(owner_dir)
    taken = max(before, key=lambda r: int(os.path.basename(r).split("-")[-2]))

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    try:
        new = make_server(new_dir, str(tmp_path / "new.log"),
                          ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"])
        new.start()
        try:
            res = new.make_request("POST", "/completion", data={
                "prompt": PROMPT, "n_predict": 1, "cache_prompt": True},
                headers={"X-Cache-Owner": f"http://127.0.0.1:{port}", "X-Cache-Takeover": "1"})
            assert res.status_code == 200
            assert res.body["timings"]["cache_n"] > 0, f"the takeover did not restore from the owner: {res.body}"

            deadline = time.time() + 20
            while time.time() < deadline and (not records(new_dir) or os.path.exists(taken)):
                time.sleep(0.2)
        finally:
            new.stop()
    finally:
        owner.stop()

    assert records(new_dir), "the new owner wrote no record of its own"
    assert not os.path.exists(taken), f"the old owner kept the record it handed over: {records(owner_dir)}"
    assert "released" in log_text(str(tmp_path / "owner.log"))

    # the takeover's tip record is the one the shutdown adopts: no record of the same tokens written twice
    sizes = re.findall(r"L2: wrote through\s+(\d+) tokens", log_text(str(tmp_path / "new.log")))
    assert sizes and all(sizes.count(n) == 1 for n in sizes), f"a record was written twice: {sizes}"


def serve_and_read(tmp_path, owner_dir: str, reader_dir: str, owner_extra: list[str], reader_extra: list[str],
                   prompts: list[str], n_predict: int = 4, ports: int = 1) -> list[dict]:
    """an owner serving owner_dir and a reader restoring from it; the reader's replies, in order"""
    port = free_port()
    serve = []
    for i in range(ports):
        serve += ["--cache-tier-serve", f"127.0.0.{i + 1}:{port}"]
    owner = make_server(owner_dir, str(tmp_path / "owner.log"), serve + owner_extra)
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"] + reader_extra)
        reader.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "50"}
        reader.start()
        try:
            return [complete(reader, p, n_predict) for p in prompts]
        finally:
            reader.stop()
    finally:
        owner.stop()


def own_reference(tmp_path, owner_dir: str, prompt: str) -> dict:
    owner = make_server(owner_dir, str(tmp_path / "own.log"))
    owner.start()
    try:
        return complete(owner, prompt)
    finally:
        owner.stop()


@pytest.mark.parametrize("owner_z,reader_z", [(True, True), (False, True), (True, False)])
def test_wire_zstd_restores_the_same_state(tmp_path, owner_z, reader_z):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))
    ref = own_reference(tmp_path, owner_dir, PROMPT)

    got = serve_and_read(tmp_path, owner_dir, reader_dir,
                         ["--cache-tier-wire-zstd"] if owner_z else [],
                         (["--cache-tier-wire-zstd"] if reader_z else []) + ["--cache-tier-peer-streams", "4"], [PROMPT])[0]

    assert got["timings"]["cache_n"] > 0, f"the reader did not restore from the owner: {got['timings']}"
    assert got["content"] == ref["content"]
    assert first_token_probs(got) == first_token_probs(ref)
    assert disk_bytes(reader_dir) == 0

    # compressed only when both ends have it: negotiated per fetch, and a raw answer reads the same
    owner_log = log_text(str(tmp_path / "owner.log"))
    reader_log = log_text(str(tmp_path / "reader.log"))
    if owner_z and reader_z and "this build has no zstd" in owner_log:
        pytest.skip("this build has no zstd: nothing is compressed to check")
    assert ("served z" in owner_log) == (owner_z and reader_z)
    assert ("wire in" in reader_log) == (owner_z and reader_z)


def test_striped_fetch_uses_every_path_and_survives_a_dead_one(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    prompts = ["Alpha. " + FOX * 2, "Bravo. " + FOX * 2, PROMPT]
    for i, prompt in enumerate(prompts):
        write_record(owner_dir, str(tmp_path / f"w{i}.log"), prompt=prompt)
    ref = own_reference(tmp_path, owner_dir, PROMPT)

    port = free_port()
    dead = free_port()
    alt = f"http://127.0.0.1:{port},http://127.0.0.2:{port},http://127.0.0.3:{dead}"
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve", f"127.0.0.2:{port}", "--cache-tier-wire-zstd"])
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward", "--cache-tier-wire-zstd",
                              "--cache-tier-peer-streams", "4", "--cache-tier-peer-alt", alt])
        reader.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "50", "LLAMA_SERVER_L2_READ_DEPTH": "8"}
        reader.start()
        try:
            # three restores cross the 4 MiB grace, so path 1 is picked even when the reads do not overlap
            got = None
            for prompt in prompts:
                got = complete(reader, prompt)
                assert got["timings"]["cache_n"] > 0, f"the striped restore failed: {got['timings']}"
        finally:
            reader.stop()
    finally:
        owner.stop()

    assert got["timings"]["cache_n"] > 0, f"the striped restore failed: {got['timings']}"
    assert got["content"] == ref["content"]
    assert first_token_probs(got) == first_token_probs(ref)

    log = log_text(str(tmp_path / "reader.log"))
    paths = re.findall(r"\| paths (.*)", log)
    assert paths, "no per-path line"
    last = paths[-1]
    for host in ("127.0.0.1", "127.0.0.2"):
        m = re.search(rf"http://{re.escape(host)}:{port} ([0-9.]+) MiB", last)
        assert m and float(m.group(1)) > 0, f"nothing came over {host}: {last}"
    m = re.search(rf"http://127\.0\.0\.3:{dead} ([0-9.]+) MiB", last)
    assert m and float(m.group(1)) == 0, f"the dead path carried bytes: {last}"


def test_fallback_writes_here_when_the_owner_is_gone(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                         ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward",
                          "--cache-tier-peer-fallback", "--cache-tier-serve", f"127.0.0.1:{free_port()}"])
    reader.start()
    try:
        first = complete(reader, PROMPT)
        assert first["timings"]["cache_n"] > 0
        owner.stop()

        # the owner is gone: the reader's next records cannot be forwarded, so it writes them and owns the conversation
        complete(reader, PROMPT + MORE, n_predict=8)
        deadline = time.time() + 30
        while time.time() < deadline and not records(reader_dir):
            time.sleep(0.2)
        assert records(reader_dir), "nothing was written here after the owner went away"

        res = reader.make_request("POST", "/completion", data={
            "prompt": PROMPT + MORE + " The fish", "n_predict": 2, "cache_prompt": True})
        assert res.status_code == 200
        assert res.headers.get("X-Cache-Owner-Now", "").startswith("http://127.0.0.1:"), res.headers
        assert res.headers.get("X-Cache-Owner-Was") == f"http://127.0.0.1:{port}"
    finally:
        reader.stop()
        owner.stop()

    log = log_text(str(tmp_path / "reader.log"))
    assert "this box owns the conversation now" in log or "this box owns them now" in log

    # what it wrote restores on its own, owner gone
    alone = make_server(reader_dir, str(tmp_path / "alone.log"))
    alone.start()
    try:
        again = complete(alone, PROMPT + MORE, n_predict=8)
    finally:
        alone.stop()
    assert again["timings"]["cache_n"] > 0, f"the fallback record did not restore: {again['timings']}"


def test_forward_in_batches_lands_the_same(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))
    n_before = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward",
                              "--cache-tier-peer-forward-batch-mib", "1"])
        reader.start()
        try:
            complete(reader, PROMPT)
            complete(reader, PROMPT + MORE, n_predict=8)
        finally:
            reader.stop()
        deadline = time.time() + 20
        n_after = n_before
        while time.time() < deadline:
            n_after = max(int(os.path.basename(r).split("-")[-2]) for r in records(owner_dir))
            if n_after > n_before:
                break
            time.sleep(0.2)
    finally:
        owner.stop()

    assert n_after > n_before, f"no longer record reached the owner: {records(owner_dir)}"
    assert disk_bytes(reader_dir) == 0

    owner = make_server(owner_dir, str(tmp_path / "owner2.log"))
    owner.start()
    try:
        again = complete(owner, PROMPT + MORE, n_predict=8)
    finally:
        owner.stop()
    assert again["timings"]["cache_n"] > n_before


LONG = PROMPT + MORE + " The fish were silver and quick, and the fox watched them for a long time."
BRANCH = PROMPT + MORE + " Suddenly it began to rain"


@pytest.mark.parametrize("lcp_flag", [False, True])
def test_network_restore_fetches_the_state_below_the_divergence(tmp_path, lcp_flag):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    server = make_server(owner_dir, str(tmp_path / "w.log"), ["--cache-tier-ckpt-tokens", "16"])
    server.start()
    try:
        complete(server, PROMPT)
        complete(server, PROMPT + MORE)
        complete(server, LONG, n_predict=8)
    finally:
        server.stop()

    got = serve_and_read(tmp_path, owner_dir, reader_dir, [],
                         ["--cache-tier-peer-ckpt", "1"] + (["--cache-tier-peer-ckpt-lcp"] if lcp_flag else []), [BRANCH])[0]
    log = log_text(str(tmp_path / "reader.log"))
    if lcp_flag:
        m = re.search(r"the request leaves this (\d+)-token record at (\d+): fetching (\d+) checkpoint state\(s\), deepest at (-?\d+)", log)
        assert m, "no divergence-picked fetch"
        assert int(m.group(4)) <= int(m.group(2)) and int(m.group(4)) > 0
        assert got["timings"]["cache_n"] >= int(m.group(4)) - 1, got["timings"]
    else:
        assert "the request leaves this" not in log
    print("cache_n", got["timings"]["cache_n"], "prompt_n", got["timings"]["prompt_n"])
