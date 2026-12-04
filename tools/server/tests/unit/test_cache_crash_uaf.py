import os
import time

import pytest
from utils import *

# The production crash: a restore holds a reference into a cache entry, runs the poll that applies a newer record
# of the same conversation, and that record's release_superseded drops the entry under the reference. The guard is
# what keeps the entry listed and out of the LRU pickers while a caller is inside it.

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


def test_a_restore_waits_on_an_entry_a_newer_record_releases(tmp_path):
    """A write-through entry can be restored while its own write is still queued: the restore waits, and the poll
    it runs applies the newer record of the same conversation too - whose release_superseded drops the entry the
    restore is waiting on. The entry must not leave the list under that reference."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    warm = make_server(cache_dir, str(tmp_path / "warm.log"))
    warm.start()
    try:
        tok = warm.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"]
        assert len(ids) >= 152, f"precondition: the prompt is too short: {len(ids)}"
        a, b = ids[:128], ids[:152]
    finally:
        warm.stop()

    log = str(tmp_path / "storm.log")
    server = make_server(cache_dir, log, extra_env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "2000"})
    server.start()
    try:
        # two records of one conversation, both still in the writer, and then a request that restores the shorter
        for prompt in (a, b):
            res = server.make_request("POST", "/completion",
                                      data={"prompt": prompt, "n_predict": 1, "cache_prompt": True})
            assert res.status_code == 200, res.body
            time.sleep(0.2)
        res = server.make_request("POST", "/completion",
                                  data={"prompt": a, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        res = server.make_request("GET", "/health")
        assert res.status_code == 200
        text = wait_for_log(log, "releasing a superseded", 30.0)
    finally:
        server.stop()

    assert log_lines(text, "releasing a superseded"), \
        (f"precondition: nothing superseded anything, so nothing was released: {log_lines(text, 'L2:')[-8:]}")
    assert not log_lines(text, "cannot reopen"), \
        (f"a restore was left holding an entry that went: {log_lines(text, 'cannot reopen')[:3]}")
