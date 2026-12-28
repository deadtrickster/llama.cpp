import os

from utils import *

# [keep] the save of the seat's outgoing conversation must not evict the entry the incoming conversation is about
# to restore (upstream #34873). W and T share a prefix; the seat holds W when T comes back to its own cached
# entry, so the launch saves W and then restores T. The RAM tier fits one entry: E_T is the only victim of W's
# save. Without `keep`, make_room erases E_T and T prefills past the shared prefix.

RESTORE = "__TEST_TAG_PROMPT_CACHE_RESTORE__"
EVICT = "cache size limit reached, removing oldest entry"

SHARED = (
    "The old lighthouse keeper climbed the spiral stairs every evening at dusk to light the lamp, "
    "check the brass mechanism and write the weather in a ledger beside the window. "
)
TAIL_W = (
    "On the western side of the island the fishing boats came home one by one while the gulls followed them in. "
    "He counted them from the gallery and then trimmed the wick before the last light went down behind the head. "
)
TAIL_T = (
    "Inland a small clockmaker opened his shutters at seven and wound the long case clock beside the door, "
    "then swept the brass filings from the bench into a tin and set the kettle on the stove for tea. "
    "The bell over the street rang twice before the post arrived. "
)
N_SHARED = 40
N_PROMPT = 64
N_PREDICT = 1


def _mk(log_path: str, cache_ram: int) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 4096
    sp.kv_unified = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 2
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


def _tokens(sp: ServerProcess, text: str) -> list:
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    return r.body["tokens"]


def _fit(sp: ServerProcess, text: str, n_tokens: int) -> str:
    """`text` cut to at most n_tokens tokens, keeping its head."""
    while len(_tokens(sp, text)) > n_tokens:
        text = text[: -(len(text) // 40 + 1)]
    return text


def _completion(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "temperature": 0.0}, timeout=240)
    assert r.status_code == 200, r.body
    return r.body


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_the_save_before_a_restore_does_not_evict_the_restore_target(tmp_path):
    log = str(tmp_path / "keep.log")
    server = _mk(log, cache_ram=2)      # one 2 MiB entry: the second save cannot fit beside it
    server.start(timeout_seconds=120)

    try:
        shared = _fit(server, SHARED * 4, N_SHARED)
        n_shared = len(_tokens(server, shared))
        assert 8 < n_shared <= N_SHARED, f"precondition: {n_shared} shared tokens"

        w = _fit(server, shared + TAIL_W, N_PROMPT)
        t = _fit(server, shared + TAIL_T, N_PROMPT)
        assert n_shared < len(_tokens(server, w)) <= N_PROMPT
        assert n_shared < len(_tokens(server, t)) <= N_PROMPT

        # T fills the seat; W's arrival saves T into the RAM tier (T's entry, E_T) and fills the seat with W
        _completion(server, t, N_PREDICT)
        _completion(server, w, N_PREDICT)
        before = _log(log)
        assert before.count(RESTORE) == 0, "precondition: nothing restored yet"

        # T again: the seat's save of W is the save that precedes T's restore of its own entry
        res = _completion(server, t, N_PREDICT)
        after = _log(log)
    finally:
        server.stop()

    restores = after.count(RESTORE) - before.count(RESTORE)
    evictions = after.count(EVICT) - before.count(EVICT)
    assert restores >= 1, (
        f"the save of the outgoing conversation evicted the entry the request was about to restore: "
        f"{restores} restore(s), {evictions} eviction(s), cached {res['timings']['cache_n']} tokens, "
        f"{res['timings']['prompt_n']} prefilled\n"
        + "\n".join(line for line in after.splitlines() if "prompt cache" in line or "L2:" in line)[-4000:])
