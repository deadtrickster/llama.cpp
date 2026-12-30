import re

import pytest
from utils import *

# [mem-static] the speed buffers are made once at load at their caps: the state arena (exact runs, strict), the
# group-read region, the row prefetch arena, and the device pools through a full-ubatch warmup. It may not change
# what the model says.

PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 6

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


def test_static_greedy_unchanged(tmp_path):
    """--mem-static against the same server without it: the buffers are made at load and the tokens are the same"""
    runs = {}
    for name, extra in (("plain", []),
                        ("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.start(timeout_seconds=120)
        try:
            runs[name] = _greedy(sp)
        finally:
            sp.stop()
        if name == "static":
            text = _log(log)
            assert "[mem-static] state arena 64 MiB (exact runs, strict), group-read region 16 MiB" in text
            assert "direct-write buffers 6 x 8 MiB" in text
            assert "[prefault] warmup decoded" in text, "the warmup did not run a full ubatch"
    assert runs["static"] == runs["plain"], "the static buffers changed the greedy tokens"


def test_static_needs_an_arena(tmp_path):
    """--mem-static without a state arena would map state buffers one by one: refused at start"""
    log = str(tmp_path / "noarena.log")
    sp = _mk(log, ["--mem-static"])
    sp.env = {"LLAMA_STATE_BUF_ARENA_MIB": ""}
    with pytest.raises(Exception):
        sp.start(timeout_seconds=60)
    sp.stop()
    assert "[mem-static] needs a state arena" in _log(log)


def test_static_needs_fixed_ids(tmp_path):
    """--mem-static without --seq-max: the ceiling could move and re-reserve the compute buffers while serving"""
    log = str(tmp_path / "noseq.log")
    sp = _mk(log, ["--mem-static", "--state-arena-mib", "16"])
    sp.seq_max = None
    with pytest.raises(Exception):
        sp.start(timeout_seconds=60)
    sp.stop()
    assert "[mem-static] needs --pool-static and --seq-max N" in _log(log)


WARMED = re.compile(r"\[mem-plan\] warmed (\d+) graphs: host (-?[\d.]+) MiB, device (-?[\d.]+) MiB in ([\d.]+) ms "
                    r"\((\d+) kept by shape, (\d+) of them new, (\d+) failed\)")


def _rss_anon_kib(pid: int) -> int:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1])
    pytest.skip("no RssAnon")


def test_static_warms_the_kept_graphs(tmp_path):
    """--mem-static with graphs kept by shape: the warm-up decodes the speculative widths and the prompt tails at
    load, up to the cap, logs one line, and the tokens are the same as without it"""
    runs = {}
    for name, extra in (("plain", []),
                        ("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8"}
        sp.start(timeout_seconds=120)
        try:
            runs[name] = _greedy(sp)
        finally:
            sp.stop()
        if name == "static":
            text = _log(log)
            m = WARMED.search(text)
            assert m, "no warm-up line"
            # widths up to 8 and a cap of 8: the verify of one token and the tails of 2 .. 8
            assert int(m.group(1)) == 8 and int(m.group(5)) == 8 and int(m.group(7)) == 0, m.group(0)
            assert "[mem-plan] per kept graph: host" in text
    assert runs["static"] == runs["plain"], "the warm-up changed the greedy tokens"


WIDEST = re.compile(r"the widest shapes before them, kept by nothing: (.*)")


def test_static_warms_the_widest_shapes(tmp_path):
    """--mem-static: before the kept graphs the warm-up runs the widest shapes of the context, a prefill ubatch and
    a decode batch of every seat's verify, kept by nothing. The line names them and the tokens are the same"""
    runs = {}
    for name, extra in (("plain", []),
                        ("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.n_batch = 128
        sp.n_ubatch = 128
        sp.start(timeout_seconds=120)
        try:
            runs[name] = _greedy(sp)
        finally:
            sp.stop()
        if name == "static":
            text = _log(log)
            m = WIDEST.search(text)
            assert m, "no widest-shapes line"
            # a prefill ubatch of 128 with one output, then a decode batch of the two seats' one token each
            assert m.group(1) == "target 128 tokens x 1 outputs, target 2 tokens x 2 outputs", m.group(0)
            w = WARMED.search(text)
            assert w and int(w.group(7)) == 0, w.group(0) if w else "no warm-up line"
    assert runs["static"] == runs["plain"], "the widest shapes changed the greedy tokens"


def test_static_rss_flat_after_warmup(tmp_path):
    """--mem-static: once the server is up, requests of many shapes leave RssAnon where the warm-up left it. Every
    prompt length ends in a different tail, which keeps a graph of its own"""
    log = str(tmp_path / "rss.log")
    sp = _mk(log, ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "48", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "48"}
    sp.start(timeout_seconds=180)
    try:
        def run(n_tail: int):
            # a prompt of 64 + n_tail tokens: one full ubatch, then a tail of n_tail
            r = sp.make_request("POST", "/completion", data={
                "prompt": [1] + [450 + (i % 50) for i in range(63 + n_tail)], "n_predict": 2, "temperature": 0.0,
                "cache_prompt": False, "ignore_eos": True}, timeout=120)
            assert r.status_code == 200, r.body

        # the first request makes what any request makes once (the sampler, the HTTP buffers)
        run(1)
        run(2)
        rss0 = _rss_anon_kib(sp.process.pid)
        for n_tail in range(3, 49):
            run(n_tail)
        rss1 = _rss_anon_kib(sp.process.pid)
    finally:
        sp.stop()
    grown = (rss1 - rss0) / 1024.0
    print(f"RssAnon {rss0 / 1024.0:.1f} -> {rss1 / 1024.0:.1f} MiB ({grown:+.1f})")
    # without kept graphs the same requests grow it by about 2 MiB; each graph made under them adds 0.3 MiB
    assert grown < 4.0, f"RssAnon grew {grown:.1f} MiB under 46 request shapes after the warm-up"
    assert WARMED.search(_log(log)), "no warm-up line"


def test_static_warms_the_mtp_context(tmp_path):
    """with an MTP drafter both contexts keep graphs: the warm-up decodes the verify widths 1 .. n_max + 1 on the
    target and the drafter's widths on the MTP context, none fails, and the drafted tokens are the same"""
    runs = {}
    for name, extra in (("plain", []),
                        ("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = ServerPreset.small_test()
        sp.n_ctx = 8192
        sp.n_slots = 1
        sp.n_predict = None
        sp.temperature = 0.0
        sp.kv_unified = True
        sp.no_mmproj = True
        sp.cache_ram = 0
        sp.spec_type = "draft-mtp"
        sp.spec_draft_n_max = 3
        sp.spec_draft_n_min = 3
        sp.n_threads = 2
        sp.seq_max = 2
        sp.extra_args = ["--kv-unified-per-slot", "4096", "--pool-static"] + extra
        sp.log_path = log
        sp.debug = True
        sp.env = {"LLAMA_GRAPH_WIDTH_CACHE": "1", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "8", "CUDA_VISIBLE_DEVICES": ""}
        sp.start(timeout_seconds=180)
        try:
            r = sp.make_request("POST", "/completion", data={
                "prompt": PROMPT, "n_predict": 32, "temperature": 0.0, "seed": 42, "cache_prompt": False,
                "return_tokens": True, "ignore_eos": True}, timeout=300)
            assert r.status_code == 200, r.body
            assert r.body["timings"]["draft_n"] > 0, "no draft: the MTP context never ran"
            runs[name] = r.body["tokens"]
        finally:
            sp.stop()
        if name == "static":
            m = WARMED.search(_log(log))
            assert m, "no warm-up line"
            # the target: 4 verify widths and 4 tails; the MTP context: up to 8 of its widths
            assert int(m.group(7)) == 0 and int(m.group(5)) > 8, m.group(0)
            w = WIDEST.search(_log(log))
            # the widest shapes ran on both contexts: a full ubatch each, then the widest decode batch
            assert w and w.group(1) == "target 512 tokens x 1 outputs, target 8 tokens x 8 outputs, " \
                "draft 512 tokens x 1 outputs, draft 8 tokens x 1 outputs", w.group(0) if w else "no widest-shapes line"
    assert runs["static"] == runs["plain"], "the warm-up changed the drafted greedy tokens"
