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
    """MemAvailable less CmaFree, as the plan reads it"""
    fields = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            fields[k] = int(v.split()[0])
    if "MemAvailable" not in fields:
        pytest.skip("no MemAvailable")
    return max(0, fields["MemAvailable"] - fields.get("CmaFree", 0)) // 1024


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
    # a cell of this model costs a few KiB: leave about 2 GiB of room past the fixed lines (the server buffers and the
    # request path's 512 MiB), far below a 10M-cell ceiling
    log = str(tmp_path / "below.log")
    probe = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(max(0, avail - 4096)), "--state-arena-mib", "16",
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


KEPT = re.compile(r"\[mem-plan\]  - kept graphs, host +([\d.]+) MiB \(target (\d+) x ([\d.]+) MiB")
PER_CELL = re.compile(r"\[mem-plan\] per cell: .* = (\d+) B of RAM")
AVAIL = re.compile(r"MemAvailable after the weights and the fixed buffers: +([\d.]+) MiB")
FLOOR = re.compile(r"\[mem-plan\] predicted MemAvailable floor: ([\d.]+) MiB")
AUDIT_FLOOR = re.compile(r"floor predicted ([\d.]+), lowest ([\d.]+) GiB \(([-+][\d.]+)\)")


def test_plan_counts_the_kept_graphs(tmp_path):
    """the graphs a context keeps by shape are a named line at the cap, and what they cost comes off -c: 8 graphs
    at 128 MiB each take 1 GiB of cells"""
    avail = _mem_available_mib()
    res = {}
    for name, mib in (("small", "0"), ("big", "128")):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(max(0, avail - 6144)), "--state-arena-mib", "16",
                       "--read-buf-mib", "8", "--mem-plan-kept-graph-mib", mib], n_ctx=10_000_000)
        sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8"}
        try:
            sp.start(timeout_seconds=120)
        finally:
            sp.stop()
        text = _log(log)
        k, c, pc = KEPT.search(text), PLAN_C.search(text), PER_CELL.search(text)
        assert k and c and pc, "no kept graphs line, plan line or per-cell line"
        assert int(k.group(2)) == 8 and float(k.group(3)) == float(mib), k.group(0)
        assert float(k.group(1)) == 8 * float(mib), k.group(0)
        assert FLOOR.search(text), "no predicted floor"
        res[name] = (int(c.group(1)), int(pc.group(1)), float(AVAIL.search(text).group(1)))
    # MemAvailable moves between the two starts on a shared box: each plan's own reading is taken out
    want = ((1 << 30) + (res["small"][2] - res["big"][2]) * 1048576) / res["big"][1]
    got = res["small"][0] - res["big"][0]
    assert abs(got - want) <= 2 * 4096 + 0.01 * want, f"-c fell by {got} cells, 1 GiB and the drift are {want:.0f}"


HEAP_LINE = re.compile(r"\[mem-plan\]  - request path growth \(arenas, stacks\) +([\d.]+) MiB")
CELLS_LINE = re.compile(r"\[mem-plan\]  - KV cells' bookkeeping, host +([\d.]+) MiB \((\d+) B per cell, ([\d.]+) fixed\)")


def test_plan_counts_the_cells_bookkeeping(tmp_path):
    """the heap the KV cells' bookkeeping holds (position, extra, shift, the sequence set and the position sets'
    chunks: tens of bytes per cell, the sequence set a byte while the pool holds at most 8 ids) is a line of the
    plan, measured by the dry runs with the cells they were given: so many bytes per cell and a fixed part, and the
    per-cell figure times the cells is what the line says"""
    avail = _mem_available_mib()
    log = str(tmp_path / "cells.log")
    sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(max(0, avail - 6144)), "--state-arena-mib", "16",
                   "--read-buf-mib", "8"], n_ctx=10_000_000)
    try:
        sp.start(timeout_seconds=120)
    finally:
        sp.stop()
    text = _log(log)
    c, line = PLAN_C.search(text), CELLS_LINE.search(text)
    assert c, "no plan line"
    assert line, "no line for the KV cells' bookkeeping"
    total, per_cell, fixed = float(line.group(1)), int(line.group(2)), float(line.group(3))
    cells = int(c.group(1))
    assert 20 <= per_cell <= 40, f"{per_cell} B per cell of bookkeeping: a position, the cell's extra and shift, a " \
        f"sequence byte and the position sets' chunks are about 29"
    assert abs(per_cell * cells / 1048576.0 + fixed - total) <= 1.0, line.group(0)


def test_plan_counts_the_request_path(tmp_path):
    """the host memory the request path grows into is a line of the plan (--mem-plan-heap-mib, 512 by default): 0
    against 512 moves -c by what 512 MiB of cells costs"""
    avail = _mem_available_mib()
    res = {}
    for name, mib in (("counted", "512"), ("off", "0")):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", str(max(0, avail - 6144)), "--state-arena-mib", "16",
                       "--read-buf-mib", "8", "--mem-plan-heap-mib", mib], n_ctx=10_000_000)
        try:
            sp.start(timeout_seconds=120)
        finally:
            sp.stop()
        text = _log(log)
        c, pc, line = PLAN_C.search(text), PER_CELL.search(text), HEAP_LINE.search(text)
        assert c and pc, "no plan line or per-cell line"
        assert (line is not None) == (mib != "0"), f"the heap line is {'absent' if line else 'printed'} with --mem-plan-heap-mib {mib}"
        res[name] = (int(c.group(1)), int(pc.group(1)), float(AVAIL.search(text).group(1)))
    # MemAvailable moves between the two starts on a shared box: each plan's own reading is taken out
    want = ((512 << 20) + (res["off"][2] - res["counted"][2]) * 1048576) / res["counted"][1]
    got = res["off"][0] - res["counted"][0]
    assert abs(got - want) <= 2 * 4096 + 0.01 * want, f"-c moved by {got} cells, 512 MiB and the drift are {want:.0f}"


def test_plan_kept_graph_default_is_the_meta_buffer(tmp_path):
    """without the override the line prices a kept graph from the context's own meta buffer and node count"""
    log = str(tmp_path / "meta.log")
    sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", "1024", "--state-arena-mib", "16", "--read-buf-mib", "8"])
    sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8"}
    try:
        sp.start(timeout_seconds=120)
    finally:
        sp.stop()
    k = KEPT.search(_log(log))
    assert k and int(k.group(2)) == 8 and float(k.group(3)) > 0.0, k and k.group(0)


def test_plan_audit_prints_the_floor(tmp_path):
    """the audit line puts the predicted floor beside the lowest MemAvailable seen"""
    log = str(tmp_path / "audit.log")
    sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", "1024", "--state-arena-mib", "16", "--read-buf-mib", "8"])
    sp.env = {"LLAMA_SERVER_MEM_LOG_MS": "200"}
    try:
        sp.start(timeout_seconds=120)
        for _ in range(3):
            _greedy(sp)
    finally:
        sp.stop()
    text = _log(log)
    f, a = FLOOR.search(text), AUDIT_FLOOR.search(text)
    assert f and a, "no predicted floor in the plan block or in the audit line"
    # the audit prints GiB to two places
    assert abs(float(a.group(1)) * 1024 - float(f.group(1))) < 6.0, (f.group(0), a.group(0))


KEPT_PER = re.compile(r"\[mem-plan\]  - kept graphs, host +([\d.]+) MiB \(target (\d+) x ([\d.]+) MiB( measured)?")
WARM_PER = re.compile(r"\[mem-plan\] per kept graph: host ([\d.]+) MiB measured")


def test_plan_prices_kept_graphs_from_the_last_warmup(tmp_path):
    """the warm-up's touched pages per kept graph go under --slot-save-path, and the next start of the same shape
    prices the kept graphs line from them instead of the meta buffer; CmaFree is left out of MemAvailable"""
    save = tmp_path / "slots"
    save.mkdir()
    seen = []
    for run in range(2):
        log = str(tmp_path / f"run{run}.log")
        sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", "1024", "--mem-static", "--state-arena-mib", "16",
                       "--read-buf-mib", "8", "--slot-save-path", str(save)])
        sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8"}
        try:
            sp.start(timeout_seconds=120)
        finally:
            sp.stop()
        text = _log(log)
        k, w, f = KEPT_PER.search(text), WARM_PER.search(text), FLOOR.search(text)
        assert k and w and f, "no kept graphs line, warm-up line or predicted floor"
        assert "CmaFree" in text, "the plan does not name CmaFree"
        seen.append((float(k.group(3)), k.group(4) is not None, float(w.group(1)), float(f.group(1))))
    (meta, meas0, warm0, floor0), (per1, meas1, _, floor1) = seen
    assert not meas0 and meas1, seen
    assert (save / "mem-plan-measured.txt").exists()
    # the file holds bytes, the lines print MiB to one place
    assert abs(per1 - warm0) <= 0.1, seen
    assert per1 < meta, f"the measured kept graph ({per1} MiB) is not below the meta buffer price ({meta} MiB)"


NEXT_START = re.compile(r"\[mem-plan\] for the next start: kept graph ([\d.]+) MiB( \(not measured\))?, "
                        r"runtime pools ([\d.]+) MiB, device graph ([\d.]+) MiB target / ([\d.]+) MiB draft"
                        r"( \(not measured\))?, kept in (.*)")
NO_MEAS = re.compile(r"\[mem-plan\] no measurements from a warm-up yet \((.*)\)")


def test_plan_measured_file_by_name(tmp_path):
    """--mem-plan-measured is the file the warm-up writes when there is no --slot-save-path: the first start says it
    has no measurements, the warm-up says where it kept them, and the next start prices the kept graphs from them.
    A CPU build has no device to measure, and the line says so instead of erasing anything"""
    meas = tmp_path / "warm.txt"
    seen = []
    for run in range(2):
        log = str(tmp_path / f"run{run}.log")
        sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", "1024", "--mem-static", "--state-arena-mib", "16",
                       "--read-buf-mib", "8", "--mem-plan-measured", str(meas)])
        sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8"}
        try:
            sp.start(timeout_seconds=120)
        finally:
            sp.stop()
        text = _log(log)
        k, n = KEPT_PER.search(text), NEXT_START.search(text)
        assert k and n, "no kept graphs line or no line for the next start"
        assert n.group(7) == str(meas), n.group(0)
        assert n.group(2) is None and float(n.group(1)) > 0.0, n.group(0)
        assert n.group(6) is not None, f"a CPU build measured device pools: {n.group(0)}"
        seen.append(k.group(4) is not None)
        assert (NO_MEAS.search(text) is not None) == (run == 0), "only the first start finds no measurements"
    assert seen == [False, True], seen
    assert meas.exists()


def test_plan_says_when_nothing_is_kept(tmp_path):
    """without --slot-save-path and without --mem-plan-measured the warm-up has nowhere to keep its measurements:
    both the plan and the warm-up say so"""
    log = str(tmp_path / "nowhere.log")
    sp = _mk(log, ["--mem-plan", "--mem-plan-margin-mib", "1024", "--mem-static", "--state-arena-mib", "16",
                   "--read-buf-mib", "8"])
    try:
        sp.start(timeout_seconds=120)
    finally:
        sp.stop()
    text = _log(log)
    assert "nowhere to keep a warm-up's measurements" in text, "the plan does not say it estimates at every start"
    n = NEXT_START.search(text)
    assert n and "kept in nowhere" in n.group(0), "the warm-up does not say where it kept its measurements"
