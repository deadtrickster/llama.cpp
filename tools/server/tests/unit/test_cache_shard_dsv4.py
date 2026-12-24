import glob
import os
import shutil
import socket
import subprocess
import time

import pytest
from utils import *

# [shard] DeepSeek V4.1 records across boxes. The model has no row groups, so every record is one whole state:
# compressed MLA + SWA rows + indexer and compressor state, plus the draft context's state. A record written by one
# box must restore on another box with a different context size, slot count or layer split, and give the text and
# logprobs the writer gets from its own restore.

MODEL = os.environ.get("DSV4_TINY_MODEL") or "/build/tmp/hostram-models/test-models/deepseek41-moe.gguf"
# a draft with an ordinary KV cache, as DSpark's is, on the same generated vocab
DRAFT = os.environ.get("DSV4_TINY_DRAFT") or os.path.join(os.path.dirname(MODEL), "llama-dense.gguf")
RPC_SERVER = os.environ.get("LLAMA_RPC_SERVER_BIN_PATH")

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
MORE = " Then the fox ran into the woods and found a small stream full of fish."
N_PREDICT = 8


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_server(cache_dir: str, log: str, extra: list[str] | None = None, n_ctx: int = 256, n_slots: int = 1,
                draft: bool = False) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "deepseek41"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = n_slots
    sp.n_ctx = n_ctx
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = N_PREDICT
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    if draft:
        # the record gains a draft half, as DSpark's context gives one
        if not os.path.exists(DRAFT):
            pytest.skip(f"draft model not available: {DRAFT}")
        sp.model_draft = DRAFT
        sp.extra_args += ["--spec-type", "draft-simple", "--spec-draft-n-max", "3", "-ngld", "0"]
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = N_PREDICT) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "n_probs": 5, "temperature": 0.0})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def log_text(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def probs(body: dict) -> list:
    return [[(t["id"], round(t["logprob"], 5)) for t in p["top_logprobs"]] for p in body["completion_probabilities"]]


def write_record(cache_dir: str, log: str, **kw) -> None:
    """a conversation on the owner's disk: written at the reply end and flushed by a clean stop"""
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        complete(server, PROMPT)
        complete(server, "Hi.", n_predict=1)
    finally:
        server.stop()
    assert records(cache_dir), f"no record in {cache_dir}"


def own_restore(tmp_path, cache_dir: str, name: str, **kw) -> dict:
    server = make_server(cache_dir, str(tmp_path / f"{name}.log"), **kw)
    server.start()
    try:
        got = complete(server, PROMPT)
    finally:
        server.stop()
    assert got["timings"]["cache_n"] > 0, f"{name}: no restore {got['timings']}"
    return got


def peer_restore(tmp_path, owner_dir: str, reader_dir: str, owner_kw: dict, reader_kw: dict,
                 owner_extra: list[str] | None = None, reader_extra: list[str] | None = None,
                 prompts: list[str] | None = None) -> list[dict]:
    port = free_port()
    owner_kw = dict(owner_kw)
    reader_kw = dict(reader_kw)
    owner = make_server(owner_dir, str(tmp_path / "owner.log"), ["--cache-tier-serve", f"127.0.0.1:{port}"] +
                        (owner_extra or []) + owner_kw.pop("extra", []), **owner_kw)
    owner.start()
    try:
        reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"] +
                             (reader_extra or []) + reader_kw.pop("extra", []), **reader_kw)
        reader.start()
        try:
            return [complete(reader, p) for p in (prompts or [PROMPT])]
        finally:
            reader.stop()
    finally:
        owner.stop()


@pytest.mark.parametrize("draft", [False, True])
def test_peer_restore_gives_the_owners_text_and_logprobs(tmp_path, draft):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"), draft=draft)
    ref = own_restore(tmp_path, owner_dir, "own", draft=draft)

    got = peer_restore(tmp_path, owner_dir, reader_dir, {"draft": draft}, {"draft": draft},
                       reader_extra=["--cache-tier-peer-whole"])[0]

    assert got["timings"]["cache_n"] == ref["timings"]["cache_n"], (got["timings"], ref["timings"])
    assert got["content"] == ref["content"]
    assert probs(got) == probs(ref)
    log = log_text(str(tmp_path / "reader.log"))
    assert "restored" in log and "http://127.0.0.1:" in log
    if draft:
        assert "carries no draft state" not in log, "the record lost its draft half"
    # the restore streamed into RAM: nothing of the owner's conversation lands here
    assert not records(reader_dir), records(reader_dir)


def test_whole_records_go_to_their_owner(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))
    before = set(records(owner_dir))

    got = peer_restore(tmp_path, owner_dir, reader_dir, {}, {}, owner_extra=["--cache-tier-serve-ingest"],
                       reader_extra=["--cache-tier-peer-whole"], prompts=[PROMPT, PROMPT + MORE])
    assert got[0]["timings"]["cache_n"] > 0
    assert not records(reader_dir), f"the reader wrote {records(reader_dir)}"
    assert set(records(owner_dir)) - before, "no forwarded record reached the owner"
    assert "took a forwarded record" in log_text(str(tmp_path / "owner.log"))

    # the owner restores what the reader forwarded
    again = make_server(owner_dir, str(tmp_path / "owner2.log"))
    again.start()
    try:
        res = complete(again, PROMPT + MORE)
    finally:
        again.stop()
    assert res["timings"]["cache_n"] > got[0]["timings"]["cache_n"], (res["timings"], got[0]["timings"])


def test_whole_records_are_written_here_without_the_flag(tmp_path):
    # the behaviour --cache-tier-peer-whole changes: without it a whole-state write-through ignores the owner
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    write_record(owner_dir, str(tmp_path / "w.log"))
    peer_restore(tmp_path, owner_dir, reader_dir, {}, {})
    assert records(reader_dir), "a whole-state record was forwarded without --cache-tier-peer-whole"


# the production launcher's layout (-c 786432 --parallel 3 --parallel-max 3 --pool-static), scaled down, against a
# box with one slot; and two plain layouts of different size
@pytest.mark.parametrize("owner_kw,reader_kw", [
    ({}, {"n_ctx": 512, "n_slots": 2}),
    ({"n_ctx": 768, "n_slots": 3, "pool": True}, {}),
    ({}, {"n_ctx": 768, "n_slots": 3, "pool": True}),
])
def test_portable_key_crosses_context_size_and_slot_count(tmp_path, owner_kw, reader_kw):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    key = ["--cache-tier-model-key", "portable"]

    def kw(d):
        d = dict(d)
        extra = list(key)
        if d.pop("pool", False):
            extra += ["--parallel-max", str(d["n_slots"]), "--pool-static"]
        return {**d, "extra": extra}

    write_record(owner_dir, str(tmp_path / "w.log"), **kw(owner_kw))
    ref = own_restore(tmp_path, owner_dir, "own", **kw(owner_kw))

    # the content key names the context size and the slot count, the portable key does not
    got = peer_restore(tmp_path, owner_dir, reader_dir, kw(owner_kw), kw(reader_kw),
                       reader_extra=["--cache-tier-peer-whole"])[0]
    assert got["timings"]["cache_n"] == ref["timings"]["cache_n"], (got["timings"], ref["timings"])
    assert got["content"] == ref["content"]
    assert probs(got) == probs(ref)

    content = {**kw(reader_kw), "extra": ["--cache-tier-model-key", "content"]}
    miss = peer_restore(tmp_path, owner_dir, str(tmp_path / "reader2"), kw(owner_kw), content)[0]
    assert miss["timings"]["cache_n"] == 0, "the content key matched across a layout it names"


class RpcPair:
    """two ggml-rpc-server processes, each a CPU device: a layer split without a GPU"""

    def __init__(self, tmp_path):
        if not RPC_SERVER or not os.path.exists(RPC_SERVER):
            pytest.skip("LLAMA_RPC_SERVER_BIN_PATH is not set")
        self.ports = [free_port(), free_port()]
        self.procs = []
        for i, port in enumerate(self.ports):
            log = open(str(tmp_path / f"rpc{i}.log"), "w")
            self.procs.append(subprocess.Popen([RPC_SERVER, "-H", "127.0.0.1", "-p", str(port), "-t", "2"],
                                               stdout=log, stderr=subprocess.STDOUT))
        deadline = time.time() + 10
        for port in self.ports:
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                    break
                except OSError:
                    assert time.time() < deadline, "rpc server did not start"
                    time.sleep(0.1)

    def args(self, ts: str) -> list[str]:
        return ["--rpc", ",".join(f"127.0.0.1:{p}" for p in self.ports), "-ts", ts, "--fit", "off"]

    def stop(self):
        for p in self.procs:
            p.terminate()
            p.wait(timeout=10)


def split_server(cache_dir: str, log: str, rpc: RpcPair | None, ts: str) -> ServerProcess:
    sp = make_server(cache_dir, log, rpc.args(ts) if rpc else [])
    sp.n_gpu_layer = 99 if rpc else 0
    return sp


# layers 2 and 4 are kv sources, 3 and 5 read them. -ts 1,2 puts layers 0-2 on RPC0 and 3-5 on RPC1, so layer 3
# reads a per-device mirror of 2; -ts 2,1 puts 0-4 on RPC0, so 5 reads a mirror of 4; -ts 1,1 (0-3 | 4-5) has none
@pytest.mark.parametrize("writer_ts,reader_ts", [("cpu", "1,2"), ("1,2", "cpu"), ("1,2", "2,1"), ("1,1", "1,2")])
def test_record_moves_between_layer_splits(tmp_path, writer_ts, reader_ts):
    rpc = RpcPair(tmp_path)
    try:
        w_dir = str(tmp_path / "writer")
        r_dir = str(tmp_path / "reader")

        def run(d, name, ts, prompt):
            s = split_server(d, str(tmp_path / f"{name}.log"), None if ts == "cpu" else rpc, ts)
            s.start()
            try:
                return complete(s, prompt)
            finally:
                s.stop()

        run(w_dir, "w", writer_ts, PROMPT)
        assert records(w_dir)

        # the reader's own record of the same tokens is the reference: same placement, same kernels
        run(r_dir, "r0", reader_ts, PROMPT)
        own = run(r_dir, "r1", reader_ts, PROMPT)
        assert own["timings"]["cache_n"] > 0

        # the writer's records replace the reader's: same name (same key and tokens), same size
        mine = {os.path.basename(p): os.path.getsize(p) for p in records(r_dir)}
        theirs = {os.path.basename(p): os.path.getsize(p) for p in records(w_dir)}
        assert set(mine) & set(theirs), f"the placements keyed different names: {mine} vs {theirs}"
        for name in set(mine) & set(theirs):
            assert mine[name] == theirs[name], f"{name}: record size depends on placement"
        shutil.rmtree(r_dir)
        shutil.copytree(w_dir, r_dir)

        got = run(r_dir, "r2", reader_ts, PROMPT)
        log = log_text(str(tmp_path / "r2.log"))
        assert "mismatch" not in log, "the state did not read under another split"
        assert got["timings"]["cache_n"] == own["timings"]["cache_n"], (got["timings"], own["timings"])
        assert got["content"] == own["content"]
        assert probs(got) == probs(own), "the restored state differs from the one this split computes"
    finally:
        rpc.stop()


def test_record_bytes_do_not_depend_on_the_split(tmp_path):
    # the same kernels on both sides (CPU, and CPU behind RPC), so a format that named the placement would show here
    rpc = RpcPair(tmp_path)
    try:
        out = {}
        for ts in ("cpu", "1,2", "2,1"):
            d = str(tmp_path / ts.replace(",", "_"))
            s = split_server(d, str(tmp_path / f"{ts}.log"), None if ts == "cpu" else rpc, ts)
            s.start()
            try:
                complete(s, PROMPT)
            finally:
                s.stop()
            out[ts] = {os.path.basename(p): open(p, "rb").read() for p in records(d)}
        assert out["cpu"], "no record written"
        for ts in ("1,2", "2,1"):
            assert out[ts].keys() == out["cpu"].keys(), (ts, sorted(out[ts]), sorted(out["cpu"]))
            for name, data in out["cpu"].items():
                assert out[ts][name] == data, f"{name}: -ts {ts} wrote other bytes than the CPU box"
    finally:
        rpc.stop()
