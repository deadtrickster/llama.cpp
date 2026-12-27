import glob
import os
import re
import struct
import threading
import time

import pytest
from utils import *

# What a damaged cache directory must cost: a miss, and the broken file put aside. A crash loop, a record that
# cannot read back but keeps winning the match, or a silent unlink failure all cost more than the bytes lost.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# a model whose memory is per-token rows: the checks that ask whether a window installed anything mean nothing
# for a hybrid or recurrent one, which keeps one state and resumes from a checkpoint
MODEL_PLAIN = os.environ.get("CACHE_TIER_MODEL_PLAIN") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M-q4_0.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 9


def make_server(cache_dir: str, log: str, *, wt_tokens: int | None = WT_TOKENS,
                cache_tier_disk_mib: int = 256, cache_ram: int = 2, reap_seconds: int | None = None,
                record_tokens: int | None = None, extra_env: dict | None = None,
                model: str | None = None) -> ServerProcess:
    model_file = model or MODEL
    if not os.path.exists(model_file):
        pytest.skip(f"test model not available: {model_file}")

    sp = ServerProcess()
    sp.model_file = model_file
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = cache_tier_disk_mib
    sp.cache_reap_seconds = reap_seconds
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_tokens = record_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if extra_env:
        sp.env.update(extra_env)
    return sp


def complete(server: ServerProcess, prompt: str = PROMPT, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read_log(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return ""


def wait_for_log(path: str, needle: str, timeout_s: float = 20.0) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        text = read_log(path)
        if needle in text:
            return text
        time.sleep(0.05)
    return read_log(path)


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def settle(cache_dir: str, prefix: str = "l2p-", quiet_s: float = 0.6, timeout_s: float = 20.0) -> int:
    """wait until the store under this prefix stops changing, and answer what it holds"""
    deadline = time.time() + timeout_s
    last, stable = -1, 0.0
    while time.time() < deadline:
        now = payload_bytes(cache_dir, prefix)
        if now == last:
            stable += 0.1
            if stable >= quiet_s:
                return now
        else:
            last, stable = now, 0.0
        time.sleep(0.1)
    return -1


def write_a_conversation(cache_dir: str, log: str, prompt: str = PROMPT, model: str | None = None) -> None:
    """a conversation whose record is on the disk when the server stops: a clean stop flushes the writer"""
    server = make_server(cache_dir, log, model=model)
    server.start()
    try:
        complete(server, prompt)
        settle(cache_dir)
    finally:
        server.stop()


def records(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def complete_record(path: str) -> bool:
    """a v7+ record ends with the manifest trailer the writer puts there last: a name without one is a write
    that is still filling the file"""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() < 12:
            return False
        f.seek(-12, os.SEEK_END)
        _, magic = struct.unpack("<QI", f.read(12))
    return magic == 0x4C325452


def zero_every_group_hash(path: str) -> int:
    """a record whose windows all name zero hash: the list says "nothing here" for every window of the span.
    answers how many windows it rewrote, so a caller can tell a record it could parse from one it could not"""
    data = bytearray(open(path, "rb").read())
    magic, version = struct.unpack_from("<II", data, 0)
    assert magic == 0x4C325350, f"not a record: {path}"

    off = 16                                   # magic, version, the header section's length
    n_tok, = struct.unpack_from("<Q", data, off)
    off += 8 + n_tok                           # the serialized tokens
    n_ckpt, = struct.unpack_from("<I", data, off)
    off += 4

    for _ in range(n_ckpt):
        off += 8 + 4 + 4 + 4 + 8               # n_tokens, id_task, pos_min, pos_max, state_bytes
        if version >= 8:
            where = data[off]
            off += 1
            if where == 1:
                off += 4 + 8 + 8               # the store id of a named state

    off += 1                                   # deep_reuse
    n_groups, = struct.unpack_from("<I", data, off)
    off += 4

    for _ in range(n_groups):
        off += 4 + 4                           # pos_lo, n_window
        struct.pack_into("<QQ", data, off, 0, 0)
        off += 16

    with open(path, "wb") as f:
        f.write(data)
    return n_groups


# ---------------------------------------------------------------------------------------------------------
# R3S-01: a record's header is sized from what its file says
# ---------------------------------------------------------------------------------------------------------

HEADER_BYTES_AT = 8   # magic (4) + version (4), then the header section's length as a u64


def test_a_record_with_an_impossible_header_is_quarantined_not_a_crash_loop(tmp_path):
    """One flipped bit in a header length asks the reader for an allocation no machine has. index_disk runs from
    load_model, so while the file is there every start dies on it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "first.log")

    write_a_conversation(cache_dir, log)
    found = records(cache_dir)
    assert found, f"precondition: no record was written: {sorted(os.listdir(cache_dir))}"

    broken = found[0]
    with open(broken, "r+b") as f:
        f.seek(HEADER_BYTES_AT)
        f.write((1 << 40).to_bytes(8, "little"))
    with open(broken, "rb") as f:
        head = f.read(16)
    assert int.from_bytes(head[HEADER_BYTES_AT:], "little") == 1 << 40, "the header length was not written"

    log2 = str(tmp_path / "second.log")
    server = make_server(cache_dir, log2)
    server.start()   # unbounded, the allocation throws inside index_disk and the process dies here
    try:
        res = server.make_request("GET", "/health")
        assert res.status_code == 200
        text = wait_for_log(log2, "corrupt", 10.0)
    finally:
        server.stop()

    assert log_lines(text, "corrupt"), \
        (f"the broken record was not reported as corrupt: {log_lines(text, 'L2:')[-8:]}")
    assert not os.path.exists(broken), \
        f"the broken record is still where it was, so every start pays for it again: {os.listdir(cache_dir)}"

    log3 = str(tmp_path / "third.log")
    server = make_server(cache_dir, log3)
    server.start()
    try:
        text3 = read_log(log3)
    finally:
        server.stop()
    assert not log_lines(text3, os.path.basename(broken)), \
        f"the quarantined record is indexed again on the next start: {log_lines(text3, 'L2:')[-6:]}"


# ---------------------------------------------------------------------------------------------------------
# R2S-04a: a record that cannot install is not a match, and supersedes nothing
# ---------------------------------------------------------------------------------------------------------

def test_a_record_whose_rows_the_store_lost_is_not_a_match(tmp_path):
    """A record names row groups, and the store no longer holds them - the packs went with the disk they were on.
    It cannot install, so taking it is an eviction and a failed read for a restore that ends in a full prefill."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        prompt = ids[:32]
    finally:
        warm.stop()

    write_a_conversation(cache_dir, str(tmp_path / "write.log"), prompt=prompt)
    assert records(cache_dir), f"precondition: no record was written: {os.listdir(cache_dir)}"

    # the rows are in the packs beside the record; the files that hold them are what a lost device takes
    packs = glob.glob(os.path.join(cache_dir, "pkp-*"))
    assert packs, f"precondition: the record's rows are not in a pack: {os.listdir(cache_dir)}"
    for path in packs:
        os.unlink(path)

    log = str(tmp_path / "second.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, prompt, n_predict=1)
        complete(server, prompt, n_predict=1)
        text = wait_for_log(log, "fewer group", 10.0)
    finally:
        server.stop()

    assert log_lines(text, "fewer group"), \
        (f"precondition: the record was not indexed as naming rows the store lacks: {log_lines(text, 'L2:')[-6:]}")
    assert not log_lines(text, "no longer holds the"), \
        (f"a record the store cannot serve was taken as a match and read anyway: "
         f"{log_lines(text, 'no longer holds the')[:3]}")
    record = os.path.basename(records(cache_dir)[0])
    assert not [l for l in log_lines(text, "restored") if record in l], \
        (f"the record the store cannot serve was installed anyway: {log_lines(text, 'restored')[:3]}")


# ---------------------------------------------------------------------------------------------------------
# R3S-10 / R2S-02: a record is written beside its name, not into it
# ---------------------------------------------------------------------------------------------------------

def test_a_record_under_its_final_name_is_always_complete(tmp_path):
    """A record written in place is a file a reader can open while it is being written. Written beside and renamed,
    the name is complete from the moment it exists."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    log = str(tmp_path / "write.log")
    server = make_server(cache_dir, log, extra_env={"LLAMA_SERVER_L2_WRITE_STALL_MS": "2000"})
    server.start()
    incomplete = []
    try:
        result = {}

        def request():
            result["res"] = server.make_request("POST", "/completion",
                                                data={"prompt": PROMPT, "n_predict": 1, "cache_prompt": True})

        thread = threading.Thread(target=request)
        thread.start()

        deadline = time.time() + 30.0
        while thread.is_alive() or time.time() < deadline:
            for path in records(cache_dir):
                try:
                    if not complete_record(path):
                        incomplete.append(path)
                except FileNotFoundError:
                    pass   # renamed between the listing and the read: that is the point of the rename
            if not thread.is_alive() and (records(cache_dir) or time.time() > deadline):
                break
            time.sleep(0.01)

        thread.join(10.0)
        assert result["res"].status_code == 200, result["res"].body
    finally:
        server.stop()

    assert incomplete == [], \
        f"a record is visible under its final name before it is complete: {sorted(set(incomplete))}"
    assert records(cache_dir), f"the record never landed: {log_lines(read_log(log), 'L2:', 'wrote')[-6:]}"


# ---------------------------------------------------------------------------------------------------------
# R2S-03 / L-58: dead entries, and a file that would not go
# ---------------------------------------------------------------------------------------------------------

def test_a_file_that_could_not_be_removed_is_not_silent(tmp_path):
    """An unlink that fails leaves a record on the disk whose bytes have left the budget, and nothing says so.
    The failure has to be visible or the directory grows with records this replica has forgotten."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    write_a_conversation(cache_dir, str(tmp_path / "first.log"))
    assert records(cache_dir), f"precondition: no record was written: {sorted(os.listdir(cache_dir))}"

    log = str(tmp_path / "reap.log")
    server = make_server(cache_dir, log, reap_seconds=1)
    os.chmod(cache_dir, 0o500)   # the entry can be reaped, the file cannot go
    try:
        server.start()
        time.sleep(2.5)          # the reap runs on an update, and an idle loop makes one every second at most
        complete(server, "tick", n_predict=1)
        text = wait_for_log(log, "could not be removed", 10.0)
    finally:
        server.stop()
        os.chmod(cache_dir, 0o700)

    assert log_lines(text, "reap") or log_lines(text, "dropping the file"), \
        (f"precondition: nothing was reaped, so no unlink was attempted: {log_lines(text, 'L2:')[-6:]}")
    assert log_lines(text, "could not be removed"), \
        (f"a record the reaper dropped stayed on the disk and nothing said so: "
         f"{log_lines(text, 'L2:', 'reap')[-8:]}")


def test_a_record_whose_file_is_gone_is_dead_not_transient(tmp_path):
    """A record whose file is gone cannot read back on any later attempt. Classed transient its entry stays and
    keeps winning the match, which costs an eviction and a full prefill per request; it is dead."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    write_a_conversation(cache_dir, str(tmp_path / "first.log"))

    log = str(tmp_path / "second.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, "warm up", n_predict=1)          # the server is up and has indexed the directory
        text = wait_for_log(log, "indexed", 10.0)
        assert records(cache_dir), f"precondition: no record to remove: {sorted(os.listdir(cache_dir))}"
        for path in records(cache_dir):
            os.unlink(path)                                # the file goes under the index
        complete(server, PROMPT)
        complete(server, PROMPT)
        text = read_log(log)
    finally:
        server.stop()

    reopened = log_lines(text, "cannot reopen")
    assert len(reopened) == 1, \
        (f"the entry whose file is gone was tried {len(reopened)} time(s): one miss, not one per request. "
         f"{reopened[:3]}")
    assert log_lines(text, "is gone"), \
        (f"a record with no file was not said to be dead: {log_lines(text, 'cannot reopen')[:3]}")


# ---------------------------------------------------------------------------------------------------------
# R3S-05: a release whose windows are all on the disk still saves the whole state
# ---------------------------------------------------------------------------------------------------------

def test_a_release_whose_windows_are_on_the_disk_saves_only_the_record(tmp_path):
    """Every window of this conversation is already in the packs when the seat is released, so the release has
    nothing to extract - and nothing to copy but the little a span cannot carry."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        assert len(ids) >= 128, f"precondition: the prompt is too short: {len(ids)}"
        prompt = ids[:128]           # four whole windows of 32, and not one token past them
    finally:
        warm.stop()

    log = str(tmp_path / "release.log")
    server = make_server(cache_dir, log, record_tokens=200)   # every pass of this prefill is a chunk
    server.start()
    try:
        res = server.make_request("POST", "/completion",
                                  data={"prompt": prompt, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        # the reply goes out before the release's own write is logged, and the chunk writes log before both
        text = wait_for_log(log, "stop processing", 20.0)
        settle(cache_dir)
    finally:
        server.stop()

    assert [l for l in log_lines(text, "wrote through") if "128 tokens" in l], \
        (f"the release saved the whole state instead of the record that names the windows: "
         f"{log_lines(text, 'wrote through', 'spilled', 'mirrored')[-6:]}")
    assert [p for p in records(cache_dir) if "-128-" in os.path.basename(p)], \
        f"no record names the windows the packs hold: {records(cache_dir)}"


# ---------------------------------------------------------------------------------------------------------
# R3S-11: a write that lands while the server is idle
# ---------------------------------------------------------------------------------------------------------

APPLIED = re.compile(r"L2: (wrote through|spilled|mirrored).* in [0-9]+ ms .*l2p-")


def wait_for_applied(path: str, timeout_s: float = 20.0) -> str:
    """the log once poll_writes has applied a record: the line it writes then names the file and its time"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        text = read_log(path)
        if APPLIED.search(text):
            return text
        time.sleep(0.05)
    return read_log(path)


def test_a_finished_write_is_applied_while_the_server_is_idle(tmp_path):
    """update_slots is where poll_writes runs, and the idle wait goes back to waiting without it. A write that
    finishes with no request in flight stays unapplied until one arrives, its buffers mapped."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    log = str(tmp_path / "idle.log")
    server = make_server(cache_dir, log, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "3000"})
    server.start()
    try:
        complete(server, PROMPT, n_predict=1)
        # nothing else is sent: the write lands ~3 s from here, with the loop idle
        text = wait_for_applied(log, 25.0)
    finally:
        server.stop()

    applied = [l for l in log_lines(text, "wrote through") if "l2p-" in l and " ms " in l]
    assert applied, \
        (f"the write finished while the server was idle and was never applied: "
         f"{log_lines(text, 'L2:', 'wrote')[-8:]}")


# ---------------------------------------------------------------------------------------------------------
# R3S-02 / R3S-04: install_groups does not check that the KV covers the record
# ---------------------------------------------------------------------------------------------------------

def test_a_record_whose_windows_hold_no_rows_is_a_miss(tmp_path):
    """A grouped record names a window per span and the store can answer "nothing here" for one. A per-token-row
    cache then holds a hole where the conversation is, and the answer built over it is wrong rather than short."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"), model=MODEL_PLAIN)
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        assert len(ids) >= 64, f"precondition: the prompt is too short: {len(ids)}"
        prompt = ids[:64]            # two whole windows and no tail rows behind them
    finally:
        warm.stop()

    write_a_conversation(cache_dir, str(tmp_path / "first.log"), prompt=prompt, model=MODEL_PLAIN)
    assert records(cache_dir), f"precondition: no record was written: {sorted(os.listdir(cache_dir))}"

    record = records(cache_dir)[0]
    windows = zero_every_group_hash(record)
    assert windows == 2, f"precondition: the record names {windows} window(s), not two: {record}"

    log = str(tmp_path / "second.log")
    server = make_server(cache_dir, log, model=MODEL_PLAIN)
    server.start()
    try:
        complete(server, prompt)
        complete(server, prompt)
        text = read_log(log)
    finally:
        server.stop()

    assert log_lines(text, "windows whose rows are not in the cache"), \
        (f"a record that installed none of its rows was taken as a restore: "
         f"{log_lines(text, 'restored', 'row group')[-6:]}")
    assert not log_lines(text, "as 0 row groups"), \
        (f"the seat was told it holds a conversation the cache does not: {log_lines(text, 'as 0 row groups')[:3]}")
