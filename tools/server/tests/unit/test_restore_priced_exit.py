import os
import re
import time

import pytest
from utils import *

# [restore-priced-exit] A grouped restore installed in slices has no wait of its own: it runs on the loop, one
# slice per pass, until every group is in. A slow tier, or a read that stops landing, leaves the seat out of the
# batch and its task deferred for as long as that takes - the same unbounded wait a restore refused for pool
# cells sat in (--pool-restore-wait-ms, 30 minutes). LLAMA_SERVER_RESTORE_PRICED_EXIT=1 gives the install the
# price of the prefill it replaces: past that price it stops, KEEPS the row groups that already landed, and hands
# the seat a prompt of exactly that length, so only the rest of the prompt is computed. A prefix of a
# conversation's own rows is that conversation's KV, so the recomputed tail is exact.
#
# The install is priced from the server's own prompt rate, so one prompt has to be evaluated first: the warm-up
# below is it. The install is slowed with the existing per-group test delay, so which group the cut lands after
# is not a race with the disk's speed.
#
# A recurrent or hybrid model is not cut: its state lives at the record's tip, one place, with no depth below it
# to resume from, so install_covered_tokens() answers 0 and the install runs whole as it always did. tinyllama-2
# here is plain attention, which is the shape the cut is for.

SENT = (
    "The lighthouse keeper climbed the spiral stairs each dusk and polished the great lens until its beam "
    "swept clear across the black water, and the ships found their way home along the coast. "
)
OTHER = (
    "The factory ran through the night while engineers monitored the pressure valves and logged every "
    "reading into the maintenance ledger beside the control desk near the loading bay doors. "
)

POOL = 3072
N_REC = 260                # the conversation: ~8 whole 32-token windows
GROUP_TOKENS = 32
SLICE_MS = 5               # --restore-install-slice-ms: the install runs across passes, one slice at a time
INSTALL_DELAY_US = 1000000  # a second on every group: the install outlasts the prefill it was saving
PRICED_CAP_MS = 600000     # the flat bound: ten minutes this case never waits for

PARTIAL = re.compile(
    r"the restore of (\d+) tokens stopped at the price of the prefill it replaces: (\d+) of (\d+) row groups "
    r"landed .* so (\d+) tokens stay in the sequence and the other (\d+) are prefilled")
WHOLE_RESTORE = re.compile(r"L2: restored +(\d+) tokens as (\d+) row group")


def _mk(log_path: str, delay_us: int, slice_ms: int) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.kv_unified = True
    sp.n_predict = None             # the preset's -n 64 caps every request's n_predict
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 0                # the disk tier alone: the record is read back off it
    sp.cache_tier_disk_mib = 256    # records must survive: the tier's default limit is n_ctx
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.spec_type = "none"
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "",
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(delay_us),
              "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": str(slice_ms),
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1"}
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _l2(text: str, tail: int = 3000) -> str:
    return "\n".join(l for l in text.splitlines() if "L2" in l)[-tail:]


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    text = sentence * (n_tokens // per + 1)
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    while len(r.body["tokens"]) > n_tokens:
        text = text[:-(len(text) // 20 + 1)]
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
    return text


def _gen(sp: ServerProcess, prompt: str, n_predict: int, cache_prompt: bool = True) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42, "top_k": 1,
        "cache_prompt": cache_prompt, "ignore_eos": True}, timeout=300)
    assert r.status_code == 200, r.body
    return r.body


def test_a_sliced_restore_cut_at_its_price_keeps_the_groups_that_landed(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    # the record: one conversation served and left to write its state to the disk tier
    sp = _mk(str(tmp_path / "write.log"), delay_us=0, slice_ms=0)
    sp.slot_save_path = cache
    sp.start()
    try:
        prompt = _prompt_of(sp, SENT, N_REC)
        r1 = _gen(sp, prompt, 8)
        n_rec = r1["tokens_evaluated"] + r1["tokens_predicted"]
        reply = r1["content"]
        assert n_rec >= 6 * GROUP_TOKENS, f"precondition: the record is only {n_rec} tokens"
        time.sleep(1.0)
    finally:
        sp.stop()

    log_r = str(tmp_path / "read.log")
    sp = _mk(log_r, delay_us=INSTALL_DELAY_US, slice_ms=SLICE_MS)
    sp.slot_save_path = cache
    sp.pool_restore_wait_ms = PRICED_CAP_MS
    sp.start()
    try:
        # one prompt of its own first: the install is priced from a measured prompt rate
        _gen(sp, _prompt_of(sp, OTHER, 200), 4, cache_prompt=False)

        probe = prompt + reply + " And in the morning? "
        r = _gen(sp, probe, 8)
        # the same request with the cache off: the whole prompt is computed, and it is the same answer
        ref = _gen(sp, probe, 8, cache_prompt=False)
    finally:
        sp.stop()

    text = _log(log_r)

    m = PARTIAL.search(text)
    assert m is not None, "the install was not cut at its price:\n" + _l2(text)
    n_cut, landed, n_groups, stay, rest = (int(g) for g in m.groups())
    assert landed > 0, "the cut landed no group"
    assert stay % GROUP_TOKENS == 0, f"{stay} tokens restored is not a whole number of {GROUP_TOKENS}-token windows"
    assert 0 < stay < n_cut, f"the cut kept {stay} of {n_cut} tokens - nothing to prefill"
    assert stay + rest == n_cut, f"{stay} + {rest} != {n_cut}"
    assert n_cut >= n_rec - 2, f"the cut priced {n_cut} tokens of a {n_rec}-token conversation"

    assert "__TEST_TAG_POOL_RESTORE_PARTIAL__" in text, "the partial-restore tag never printed"
    assert WHOLE_RESTORE.search(text) is None, (
        "a whole-record restore also ran: this case proves nothing about the cut:\n" + _l2(text))

    assert r["content"] == ref["content"], (
        f"the prefilled tail is not the prefill it replaces: {r['content']!r} vs {ref['content']!r}")
    assert r["timings"]["cache_n"] == stay, (
        f"the seat was handed {r['timings']['cache_n']} cached tokens, the cut kept {stay}")


# [restore-priced-exit] The draft is cut with the target, never behind it: a seat whose draft KV is shorter than
# its target drafts nothing the target accepts, and that acceptance 0.000 sticks to the seat until it is prefilled
# again (c15f27e6c). After a cut nothing decodes the kept prefix again, so the draft's own rows for those windows
# come out of the record with the target's - and a draft that cannot be built that way leaves the seat drafting
# nothing (loaded_no_draft), which is the rule for a restored state without a draft.
DRAFT_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"
N_DRAFT_REC = 220


def _mk_draft(log_path: str, delay_us: int, slice_ms: int) -> ServerProcess:
    sp = ServerPreset.stories15m_moe()
    sp.model_draft = download_file(DRAFT_URL)
    sp.spec_type       = "draft-simple"
    sp.spec_draft_n_min = 4
    sp.spec_draft_n_max = 8
    sp.fa = "off"
    sp.n_slots = 2
    sp.n_ctx = 2048
    sp.n_batch = 256
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 0
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "",
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(delay_us),
              "LLAMA_ARG_RESTORE_INSTALL_SLICE_MS": str(slice_ms),
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1"}
    sp.log_path = log_path
    return sp


def _draft_tally(body: dict) -> tuple:
    t = body.get("timings", {})
    return int(t.get("draft_n", 0) or 0), int(t.get("draft_n_accepted", 0) or 0)


def test_a_cut_restore_keeps_drafting_at_the_full_prefill_arms_rate(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    sp = _mk_draft(str(tmp_path / "write.log"), delay_us=0, slice_ms=0)
    sp.slot_save_path = cache
    sp.start()
    try:
        prompt = _prompt_of(sp, SENT, N_DRAFT_REC)
        r1 = _gen(sp, prompt, 8)
        reply = r1["content"]
        time.sleep(1.0)
    finally:
        sp.stop()

    log_r = str(tmp_path / "read.log")
    sp = _mk_draft(log_r, delay_us=INSTALL_DELAY_US, slice_ms=SLICE_MS)
    sp.slot_save_path = cache
    sp.start()
    try:
        _gen(sp, _prompt_of(sp, OTHER, 200), 4, cache_prompt=False)

        probe = prompt + reply + " And in the morning? "
        cut = _gen(sp, probe, 24)
        full = _gen(sp, probe, 24, cache_prompt=False)
    finally:
        sp.stop()

    text = _log(log_r)

    m = PARTIAL.search(text)
    assert m is not None, "the install was not cut at its price:\n" + _l2(text)
    assert "the draft's rows for the" not in text, (
        "the draft's rows for the kept windows did not install, so the seat drafted nothing:\n" + _l2(text))
    assert "the restored record left the draft with no rows" not in text, (
        "the seat was left drafting nothing after the cut:\n" + _l2(text))

    cd, ca = _draft_tally(cut)
    fd, fa = _draft_tally(full)
    assert fd > 0, f"precondition: the full-prefill arm did not draft at all: {full['timings']}"
    assert cd > 0, f"the cut arm drafted nothing: {cut['timings']}"
    assert ca > 0, f"the cut arm accepted none of {cd} drafted tokens: {cut['timings']}"
    assert ca / cd >= fa / fd, (
        f"the draft after a cut is shorter than its target: the cut arm accepted {ca} of {cd} drafted tokens where "
        f"the full-prefill arm accepted {fa} of {fd}")
    assert (ca, cd) == (fa, fd), (
        f"the cut arm drafted {cd} tokens and had {ca} accepted where the full-prefill arm drafted {fd} and had "
        f"{fa} - the draft after a cut is not the draft a full prefill builds")
    assert cut["content"] == full["content"], (
        f"the cut arm's answer differs: {cut['content']!r} vs {full['content']!r}")
