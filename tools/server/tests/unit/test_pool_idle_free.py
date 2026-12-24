import os
import re
import time

import pytest
from utils import *

# Two ways a conversation whose client is gone keeps the pool's cells, and the two fields they share.
#
# 1. --cache-tier-wt-tokens 0 is the production setting: no seat writes a record as it prefills. The idle walk hangs
#    off the same switch, so a finished conversation's group list never advanced. cache_idle_slots() then saw
#    N windows left for ever - production logged `sequence 3 keeps its cells: its walk has 155 window(s) left`
#    at every launch - and left it resident, which is the dead weight the pool then has to grow past.
# 2. At the device's wall a grow falls back to the exact need: 256 cells for a batch that wanted a few, and the
#    resize that takes them re-stages every live cell (seconds at 450k). While that crumb fits, rung 1 of the
#    ladder - evict a finished conversation - never runs.

WALKED = re.compile(r"sequence (\d+) wrote through (\d+) tokens .* while idle")


def _mk(log_path: str, **kw) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.kv_unified = True
    sp.n_predict = 4
    sp.temperature = 0.0
    sp.cache_ram = 16
    sp.spec_type = "none"
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, n_tokens: int, seed_text: str) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": seed_text})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return seed_text * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, n_predict: int = 4):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": True,
        "ignore_eos": True}, timeout=180)


SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def test_a_finished_conversation_walks_its_windows_with_write_through_off(tmp_path):
    """With --cache-tier-wt-tokens 0 nothing else drives the walk, so its group list stayed behind its windows for the
    life of the conversation and cache_idle_slots never gave its cells back. The walk is not a write-through
    cadence: it is what finishes the list so the record can land and the sequence can go.

    The reply-end write (--cache-tier-write-at-reply-end, on by default) is turned off for the same reason the
    cadence is: it writes the record at every reply, which finishes the list by itself and leaves the walk
    nothing to do. This is the walk's own test.
    """
    log = str(tmp_path / "server.log")
    sp = _mk(log, cache_wt_tokens=0, cache_group_tokens=32, cache_tier_disk_mib=64, slot_save_path=str(tmp_path / "cache"),
            cache_write_at_reply_end="off")
    os.makedirs(str(tmp_path / "cache"))
    sp.start(timeout_seconds=180)
    try:
        a = _complete(sp, _prompt_of(sp, 200, SENTENCE), n_predict=4)
        assert a.status_code == 200, a.body

        # the walk advances one chunk per pass, and a pass is a batch: keep the loop turning with other work
        for i in range(6):
            r = _complete(sp, _prompt_of(sp, 120, f"Sentence {i}. " + SENTENCE), n_predict=2)
            assert r.status_code == 200, r.body
        time.sleep(1.0)
        text = _log(log)
    finally:
        sp.stop()

    walked = WALKED.findall(text)
    assert walked, ("the finished conversation's windows never advanced: no `while idle` write in the log. "
                    f"windows-left lines: {[l for l in text.splitlines() if 'window(s) left' in l][-3:]}")
    # and what the walk is for: the sequence's group list caught up, so the next launch may free its cells
    assert max(int(n) for _, n in walked) >= 96, f"a walk chunk was far too short to catch up: {walked}"


def test_at_the_wall_a_finished_conversation_is_freed_before_a_crumb_grow(tmp_path):
    """The crumb: the quarter step does not fit, the exact need does, and the grow is taken. Rung 1 - evict a
    finished conversation - would have freed far more for a copy, so with --pool-free-idle-first it goes first.
    The wall is forced with LLAMA_SERVER_POOL_CRUMB_TEST, which drops the quarter candidate: a card's wall is
    what produces this in production and the CPU suite has no device to say no."""
    results = {}
    for flag in (False, True):
        d = tmp_path / ("on" if flag else "off")
        os.makedirs(d)
        log = str(d / "server.log")
        sp = _mk(log, cache_wt_tokens=0, cache_group_tokens=0, cache_ram=16,
                 no_cache_idle_slots=True,        # only the ladder may free cells here
                 pool_min_ctx=2048,               # the pool starts full, so nothing grows until B arrives
                 slot_save_path=str(d / "cache"),
                 pool_free_idle_first=flag)
        os.makedirs(str(d / "cache"))
        sp.env["LLAMA_SERVER_POOL_CRUMB_TEST"] = "1"
        sp.start(timeout_seconds=180)
        try:
            a = _complete(sp, _prompt_of(sp, 1800, SENTENCE), n_predict=4)
            assert a.status_code == 200, a.body
            b = _complete(sp, _prompt_of(sp, 300, "In a small village by the sea " + SENTENCE), n_predict=2)
            assert b.status_code == 200, b.body
            time.sleep(0.5)
            results[flag] = _log(log)
        finally:
            sp.stop()

    off, on = results[False], results[True]
    assert "[pool] grew for" in off, (
        "the flag was off and the pool did not take the crumb grow this test is about: "
        f"{[l for l in off.splitlines() if '[pool]' in l][-6:]}")
    assert "freed a finished conversation's cells instead of growing" not in off, \
        "the flag was off and the pool still freed a conversation instead of growing"
    assert "freed a finished conversation's cells instead of growing" in on, (
        "at the wall the pool grew by a crumb while a finished conversation held the cells: "
        f"{[l for l in on.splitlines() if '[pool]' in l][-6:]}")
    assert "purging sequence" in on and "saved to the prompt cache" in on, \
        f"the freed conversation's state was not saved: {[l for l in on.splitlines() if 'purging' in l][-2:]}"
