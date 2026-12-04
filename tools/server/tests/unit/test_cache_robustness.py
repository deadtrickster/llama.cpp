import glob
import os
import re
import time

import pytest
from utils import *

# What a damaged cache directory must cost: a miss, and the broken file put aside. A crash loop, a record that
# cannot read back but keeps winning the match, or a silent unlink failure all cost more than the bytes lost.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 9


def make_server(cache_dir: str, log: str, *, wt_tokens: int | None = WT_TOKENS,
                cache_disk: int = 256, cache_ram: int = 2, reap_seconds: int | None = None,
                record_tokens: int | None = None, extra_env: dict | None = None) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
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
    sp.cache_disk = cache_disk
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
        now = sum(os.path.getsize(p) for p in glob.glob(os.path.join(cache_dir, prefix + "*")))
        if now == last:
            stable += 0.1
            if stable >= quiet_s:
                return now
        else:
            last, stable = now, 0.0
        time.sleep(0.1)
    return -1


def write_a_conversation(cache_dir: str, log: str, prompt: str = PROMPT) -> None:
    """a conversation whose record is on the disk when the server stops: a clean stop flushes the writer"""
    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, prompt)
        settle(cache_dir)
    finally:
        server.stop()


def records(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


# ---------------------------------------------------------------------------------------------------------
# R3S-01: a record's header is sized from what its file says
# ---------------------------------------------------------------------------------------------------------

HEADER_BYTES_AT = 8   # magic (4) + version (4), then the header section's length as a u64


def test_a_record_with_an_impossible_header_is_quarantined_not_a_crash_loop(tmp_path):
    """A header length comes from the file, and one flipped bit in it asks for an allocation no machine has.
    The reader must bound it and put the file aside: index_disk runs from load_model, so every start would die
    on the same file while it is there."""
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
        text = wait_for_log(log, "could not be removed", 30.0)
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
# R3S-05: a release whose windows the packs already hold
# ---------------------------------------------------------------------------------------------------------

EXACT = 128   # whole windows of GROUP_TOKENS tokens, exactly: no rows past the last boundary


def test_a_release_whose_windows_are_all_in_the_store_still_writes_a_record(tmp_path):
    """Chunk passes put the rows in the packs and write no record. A release that finds every window covered
    must still write the record that names them, or the caller saves the whole state over those rows."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"][:EXACT]
        assert len(ids) == EXACT, f"precondition: the prompt does not hold {EXACT} tokens: {len(ids)}"
    finally:
        warm.stop()

    log = str(tmp_path / "write.log")
    server = make_server(cache_dir, log, record_tokens=4096)   # every pass a chunk: the release writes the record
    server.start()
    try:
        res = server.make_request("POST", "/completion", data={"prompt": ids, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        settle(cache_dir)
    finally:
        server.stop()

    found = records(cache_dir)
    assert found, \
        (f"the {EXACT}-token release wrote no record at all: the rows are in the packs and nothing names them. "
         f"{sorted(os.listdir(cache_dir))}")

    log2 = str(tmp_path / "restore.log")
    server = make_server(cache_dir, log2)
    server.start()
    try:
        res = server.make_request("POST", "/completion", data={"prompt": ids, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        timings = res.body["timings"]
        text = read_log(log2)
    finally:
        server.stop()

    assert timings["cache_n"] > 0, f"the record does not restore at all: {timings}"
    assert re.search(r"restored\s+\d+ tokens as \d+ row group", text), \
        (f"the {EXACT}-token release saved a whole state instead of naming the groups the packs hold: "
         f"{log_lines(text, 'restored', 'wrote through')[-6:]}")


# ---------------------------------------------------------------------------------------------------------
# R3S-11: a write that lands while the server is idle
# ---------------------------------------------------------------------------------------------------------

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
        text = wait_for_log(log, "wrote through", 25.0)
    finally:
        server.stop()

    applied = [l for l in log_lines(text, "wrote through") if "l2p-" in l and " ms " in l]
    assert applied, \
        (f"the write finished while the server was idle and was never applied: "
         f"{log_lines(text, 'L2:', 'wrote')[-8:]}")


# ---------------------------------------------------------------------------------------------------------
# R2S-04a: a record that landed over a failed chunk
# ---------------------------------------------------------------------------------------------------------

def test_a_record_that_lost_its_chunk_neither_supersedes_nor_matches(tmp_path):
    """A chunk that fails leaves the record behind it naming rows the store dropped, so that record cannot
    install. It must not release the shorter records that do read, nor be the match a request pays a prefill
    for."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        assert len(ids) >= 152, f"precondition: the prompt is too short: {len(ids)}"
        short, long_ = ids[:96], ids[:152]
    finally:
        warm.stop()

    def run(log: str, prompt, **kw):
        server = make_server(cache_dir, log, **kw)
        server.start()
        try:
            res = server.make_request("POST", "/completion",
                                      data={"prompt": prompt, "n_predict": 1, "cache_prompt": True})
            assert res.status_code == 200, res.body
            return res.body
        finally:
            server.stop()

    run(str(tmp_path / "short.log"), short)   # a conversation that reads back, on disk
    assert records(cache_dir), f"precondition: no record was written: {sorted(os.listdir(cache_dir))}"
    valid = set(records(cache_dir))

    # the longer one: its first chunk fails, and the record that follows it names what the chunk lost
    run(str(tmp_path / "long.log"), long_,
        record_tokens=4096, extra_env={"LLAMA_SERVER_L2_FAIL_GROUPS_ONCE": "1"})
    text = read_log(str(tmp_path / "long.log"))

    assert log_lines(text, "fewer group(s)"), \
        (f"precondition: no record landed over a lost chunk: {log_lines(text, 'group', 'L2:')[-8:]}")
    assert valid & set(records(cache_dir)), \
        (f"the unrestorable record released the records that read: {sorted(set(valid) - set(records(cache_dir)))}")

    timings = run(str(tmp_path / "back.log"), short)["timings"]
    assert timings["cache_n"] > 0, \
        (f"the conversation that was on the disk no longer restores: {timings}. "
         f"{log_lines(read_log(str(tmp_path / 'back.log')), 'L2:', 'restored')[-8:]}")


# ---------------------------------------------------------------------------------------------------------
# R3S-10 / R2S-02: a record is written beside its name, not into it
# ---------------------------------------------------------------------------------------------------------

def test_a_record_under_its_final_name_is_always_complete(tmp_path):
    """A record written in place is a file a reader can open while it is being written, and a write that fails
    unlinks the path that may hold another entry's good file. Written beside and renamed, the name is complete
    from the moment it exists."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    log = str(tmp_path / "write.log")
    server = make_server(cache_dir, log, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "3000"})
    server.start()
    try:
        complete(server, PROMPT, n_predict=1)
        during = records(cache_dir)   # the writer is still inside the record's own write
        text = wait_for_log(log, "wrote through", 25.0)
    finally:
        server.stop()

    assert not during, \
        (f"a record is visible under its final name while it is still being written: "
         f"{[(p, os.path.getsize(p)) for p in during]}")
    assert records(cache_dir), f"the record never landed: {log_lines(text, 'L2:', 'wrote')[-6:]}"
