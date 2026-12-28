import os
import re
import time

import pytest
from utils import *

# [restore-priced-exit] A grouped restore installed in slices has no wait of its own: it runs on the loop, one
# slice per pass, until every group is in. A slow tier or a read that stops landing leaves the seat out of the
# batch and its task deferred for as long as that takes, which is the same unbounded wait a restore refused for
# pool cells used to sit in (--pool-restore-wait-ms, 30 minutes). LLAMA_SERVER_RESTORE_PRICED_EXIT=1 gives the
# install the price of the prefill it replaces: past that price it stops, KEEPS the row groups that already
# landed, and hands the seat a prompt of exactly that length, so only the rest of the prompt is computed. A
# prefix of a conversation's own rows is that conversation's KV - the recomputed tail is exact.
#
# The install is priced from the server's own prompt rate, so one prompt has to be evaluated first: the warm-up
# below is it. The install is slowed with the existing per-group test delay, so which group the cut lands after
# is not a race with the disk's speed.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 4096
N_BATCH = 64
GROUP_TOKENS = 32          # a ~700-token conversation is ~21 row groups
SLICE_MS = 5               # --restore-install-slice-ms: the install runs across passes, one slice at a time
INSTALL_DELAY_US = 150000  # 150 ms on every group: the install outlasts the prefill it was saving
PRICED_CAP_MS = 600000     # the flat bound: ten minutes this case never waits for

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 40
END = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running."

WARM = ("The harbour bell rang twice for the fishing boats and the gulls came up from the pier in one long "
        "grey line over the water while the nets were laid out on the stones to dry in the sun. ")

PARTIAL = re.compile(
    r"the restore of (\d+) tokens stopped at the price of the prefill it replaces: (\d+) of (\d+) row groups "
    r"landed .* so (\d+) tokens stay in the sequence and the other (\d+) are prefilled")
WHOLE_RESTORE = re.compile(r"L2: restored +(\d+) tokens as (\d+) row group")


def make_server(cache_dir: str | None, log: str, slice_ms: int, delay_us: int, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 2
    sp.n_ctx = 2 * CTX
    sp.override_kv = f"qwen4exp.context_length=int:{2 * CTX}"
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 64
    sp.cache_ram = 64
    sp.cache_tier_disk_mib = -1
    sp.slot_save_path = cache_dir
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.spec_type = "none"
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "",
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(delay_us),
              "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": str(slice_ms),
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1"}
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def l2_lines(text: str, tail: int = 3000) -> str:
    return "\n".join(l for l in text.splitlines() if "L2" in l)[-tail:]


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def greedy(server: ServerProcess, prompt: list, *, n_predict: int = 8, cache_prompt: bool = True) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "return_tokens": True, "cache_prompt": cache_prompt}, timeout=600)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def test_a_sliced_restore_cut_at_its_price_keeps_the_groups_that_landed(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    # the record, written at the geometry the reader runs at
    server = make_server(cache, str(tmp_path / "write.log"), slice_ms=0, delay_us=0)
    server.start()
    try:
        rec = tok(server, HEAD, add_special=True) + tok(server, END)
        rec = rec + greedy(server, rec, n_predict=8)["tokens"]
        probe = rec + tok(server, TAIL)
        assert len(rec) >= 8 * GROUP_TOKENS, f"precondition: the record is only {len(rec)} tokens"
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = make_server(cache, log_r, slice_ms=SLICE_MS, delay_us=INSTALL_DELAY_US, debug=True,
                         pool_restore_wait_ms=PRICED_CAP_MS)
    server.start()
    try:
        # one prompt of its own, so the server has priced a prefill token before the restore is priced
        warm = tok(server, WARM * 12)
        greedy(server, warm, n_predict=4, cache_prompt=False)

        r = greedy(server, probe, n_predict=8)
        # the same request with the cache off: the whole prompt is computed, and it is the same answer
        ref = greedy(server, probe, n_predict=8, cache_prompt=False)
    finally:
        server.stop()

    text = read(log_r)

    m = PARTIAL.search(text)
    assert m is not None, "the install was not cut at its price:\n" + l2_lines(text)
    n_rec, landed, n_groups, stay, rest = (int(g) for g in m.groups())
    assert landed > 0, "the cut landed no group"
    assert stay == landed * GROUP_TOKENS or stay % GROUP_TOKENS == 0, (
        f"{stay} tokens restored is not a whole number of {GROUP_TOKENS}-token windows")
    assert 0 < stay < n_rec, f"the cut kept {stay} of {n_rec} tokens - nothing to prefill"
    assert stay + rest == n_rec, f"{stay} + {rest} != {n_rec}"

    assert "__TEST_TAG_POOL_RESTORE_PARTIAL__" in text, "the partial-restore tag never printed"
    assert WHOLE_RESTORE.search(text) is None, (
        "a whole-record restore also ran: this case proves nothing about the cut:\n" + l2_lines(text))

    assert r["tokens"] == ref["tokens"], (
        f"the prefilled tail is not the prefill it replaces: {r['tokens']} vs {ref['tokens']}")
    assert r.get("timings", {}).get("cache_n", 0) == stay, (
        f"the seat was handed {r.get('timings', {}).get('cache_n')} cached tokens, the cut kept {stay}")
