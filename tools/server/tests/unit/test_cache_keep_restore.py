import os

from utils import *

# [keep] the save of the seat's outgoing conversation must not evict the entry the incoming conversation is about
# to restore (upstream #34873). One slot holds A; B sits in the RAM tier; A's save is the one that needs room, and
# the only entry it could take is B. Without `keep`, make_room erases B and the request prefills B from the top.

RESTORE = "__TEST_TAG_PROMPT_CACHE_RESTORE__"
EVICT = "cache size limit reached, removing oldest entry"

SENT_A = (
    "The old lighthouse keeper climbed the spiral stairs every evening at dusk to light the lamp, "
    "check the brass mechanism and write the weather in a ledger beside the window. "
)
SENT_B = (
    "A small fishing village on the northern coast kept its boats tied in the harbour behind a stone wall, "
    "and every morning the nets were mended on the quay before the tide turned. "
)
N_PROMPT = 64
N_PREDICT = 8


def _mk(log_path: str, cache_ram: int) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 4096
    sp.kv_unified = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.cache_ram = cache_ram
    sp.cache_wt_tokens = 0            # the eviction path: the entry is copied out at its release
    sp.cache_group_tokens = 0
    sp.cache_tier_disk_mib = 0        # RAM tier only: with a disk a spilled entry would restore, just slower
    sp.debug = True
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_STATE_BUF_POOL_MIB": "0"}
    return sp


def _prompt(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    text = sentence * (n_tokens // per + 1)
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    while len(r.body["tokens"]) > n_tokens:
        text = text[: -(len(text) // 20 + 1)]
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
    return text


def _completion(sp: ServerProcess, prompt: str, n_predict: int) -> None:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "temperature": 0.0}, timeout=240)
    assert r.status_code == 200, r.body


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_the_save_before_a_restore_does_not_evict_the_restore_target(tmp_path):
    log = str(tmp_path / "keep.log")
    server = _mk(log, cache_ram=2)      # one 2 MiB entry; the second save cannot fit beside it
    server.start(timeout_seconds=120)

    try:
        a = _prompt(server, SENT_A, N_PROMPT)
        b = _prompt(server, SENT_B, N_PROMPT)

        # B fills the slot, then A's arrival saves B into the RAM tier and fills the slot with A
        _completion(server, b, N_PREDICT)
        _completion(server, a, N_PREDICT)
        before = _log(log)
        assert before.count(RESTORE) == 0, "precondition: nothing restored yet"

        # B again: the slot's save of A is the save that precedes B's restore
        _completion(server, b, N_PREDICT)
        after = _log(log)
    finally:
        server.stop()

    log_text = after
    restores = log_text.count(RESTORE)
    evictions = log_text.count(EVICT)
    assert restores >= 1, (
        f"the save of the outgoing conversation evicted the entry the request was about to restore: "
        f"{restores} restore(s), {evictions} eviction(s) in the log\n"
        + "\n".join(line for line in log_text.splitlines() if "prompt cache" in line or "L2:" in line)[-4000:])
