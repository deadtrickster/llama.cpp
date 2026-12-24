import os
import threading
import time

import pytest
from utils import *

# The production crash: a restore holds a reference into a cache entry and runs the poll that drops that entry -
# release_superseded for a newer record of the same conversation, or the failed write-through's own erase. The
# guard is what keeps such an entry listed, and out of the LRU pickers, while a caller is inside it.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 9


def make_server(cache_dir: str, log: str, *, n_slots: int = 1, wt_tokens: int | None = WT_TOKENS,
                cache_tier_disk_mib: int = 256, cache_ram: int = 2, reap_seconds: int | None = None,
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
    sp.n_slots = n_slots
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


def complete(server: ServerProcess, prompt, n_predict: int = 1, id_slot: int | None = None) -> dict:
    data = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": True}
    if id_slot is not None:
        data["id_slot"] = id_slot
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read_log(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return ""


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def test_a_restore_waits_on_an_entry_whose_write_fails(tmp_path):
    """A restore can be waiting on a write-through entry whose own write is still queued, and that write can fail:
    poll_writes() erases the entry from under the wait. The request must survive that - the entry it was reading is
    gone, so the restore is a miss and the prompt is processed in full."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        assert len(ids) >= 128, f"precondition: the prompt is too short: {len(ids)}"
        first, second = ids[:128], ids[:64]
    finally:
        warm.stop()

    log = str(tmp_path / "storm.log")
    # every write takes 3 s after its bytes are on disk: the records of the prefill are still in flight when the
    # restore asks for one, which is what puts a caller inside the entry while the writer works through the queue
    server = make_server(cache_dir, log, n_slots=2, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "3000"})
    server.start()
    write_failed = False
    try:
        # slot 0 prefills 128 tokens, so a record is queued at each 32-token boundary and the seat's own prompt
        # covers the request: slot 1 is the one that has to come back from disk
        complete(server, first, id_slot=0)

        seen = {}

        def restore() -> None:
            try:
                seen["res"] = server.make_request("POST", "/completion", data={
                    "prompt": second, "n_predict": 1, "cache_prompt": True, "id_slot": 1})
            except Exception as err:   # a dead server: the crash this test is about
                seen["err"] = repr(err)

        # the 64-token record is the one a 64-token request from an empty seat restores, and its write is queued
        worker = threading.Thread(target=restore)
        worker.start()
        time.sleep(0.7)

        # from here every write still queued fails to open its file, so its job answers -1 and its entry is erased
        os.chmod(cache_dir, 0o500)
        write_failed = True

        worker.join(timeout=120)

        assert not worker.is_alive(), "the restore never returned"
        assert "err" not in seen, f"the server did not survive the failed write: {seen.get('err')}"
        assert seen["res"].status_code == 200, seen["res"].body

        health = server.make_request("GET", "/health")
        assert health.status_code == 200
    finally:
        if write_failed:
            os.chmod(cache_dir, 0o700)
        server.stop()

    text = read_log(log)
    assert log_lines(text, "the seat keeps its state"), \
        (f"precondition: no write-through failed, so no entry was erased under a wait: {log_lines(text, 'L2:')[-8:]}")
    assert "AddressSanitizer" not in text, log_lines(text, "AddressSanitizer", "SUMMARY:")
