import re

import pytest
from utils import *

# [mem-plan] -c from memory: two dry runs price a cell, MemAvailable after the weights and the fixed buffers pays for
# the cells less the margin, and a -c given is a ceiling. [mem-static] the speed buffers are made at load. Neither may
# change what the model says.

PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 6

PLAN_C = re.compile(r"\[mem-plan\] -c (\d+) \(([^)]*\)?[^)]*) bound")


def _mk(log: str, extra: list[str], n_ctx: int = 65536) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = n_ctx
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.n_threads = 2
    sp.override_kv = "llama.context_length=int:4096"
    sp.seq_max = 2
    sp.extra_args = ["--kv-unified-per-slot", "4096", "--pool-static"] + extra
    sp.log_path = log
    sp.debug = True
    return sp


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def _greedy(sp: ServerProcess) -> list:
    r = sp.make_request("POST", "/completion", data={
        "prompt": PROMPT, "n_predict": 48, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": False, "return_tokens": True, "ignore_eos": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def _mem_available_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    pytest.skip("no MemAvailable")


def test_plan_ceiling_and_greedy_unchanged(tmp_path):
    """-c 65536 with room for far more: the plan stops at the ceiling, logs its block, and the tokens are the ones
    the same -c gives without the plan and without the static buffers"""
    runs = {}
    for name, extra in (("plain", []),
                        ("plan", ["--mem-plan", "--mem-plan-margin-mib", "1024", "--state-arena-mib", "64",
                                  "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.start(timeout_seconds=120)
        try:
            runs[name] = _greedy(sp)
        finally:
            sp.stop()
        text = _log(log)
        if name == "plan":
            m = PLAN_C.search(text)
            assert m, "no plan line"
            assert int(m.group(1)) == 65536 and "ceiling" in m.group(2), m.group(0)
            for item in ("MemAvailable after the weights", "margin (--mem-plan-margin-mib)", "per cell:",
                         "server buffers at their caps", "[mem-static] state arena 64 MiB (exact runs, strict)"):
                assert item in text, f"the plan block has no {item!r}"
    assert runs["plan"] == runs["plain"], "the plan or the static buffers changed the greedy tokens"


def test_plan_below_the_ceiling(tmp_path):
    """a margin that leaves room for fewer cells than -c: the plan takes what fits, in steps of 4096"""
    avail = _mem_available_mib()
    # a cell of this model costs a few KiB: leave about 2 GiB of room, far below a 10M-cell ceiling
    log = str(tmp_path / "below.log")
    probe = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(max(0, avail - 2048)), "--state-arena-mib", "16",
                      "--read-buf-mib", "8"], n_ctx=10_000_000)
    try:
        probe.start(timeout_seconds=120)
        _greedy(probe)
    finally:
        probe.stop()
    m = PLAN_C.search(_log(log))
    assert m, "no plan line"
    cells = int(m.group(1))
    assert cells % 4096 == 0 and 4096 <= cells < 10_000_000, m.group(0)
    assert "memory available" in m.group(2), m.group(0)


def test_plan_refuses_what_does_not_fit(tmp_path):
    """a margin larger than what is available: the plan holds no conversation and the server does not start"""
    log = str(tmp_path / "refused.log")
    sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(_mem_available_mib() + 65536),
                   "--state-arena-mib", "16", "--read-buf-mib", "8"])
    with pytest.raises(Exception):
        sp.start(timeout_seconds=60)
    sp.stop()
    text = _log(log)
    assert "REFUSED" in text and "refusing to start" in text, "the plan did not refuse"
