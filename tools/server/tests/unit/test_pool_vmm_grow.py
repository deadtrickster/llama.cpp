import os
import re

import pytest
from utils import *

# [pool] A grow that maps pages instead of carrying rows across.
#
# The resize that cost darwin@1 6435 ms on 2026-12-06 (~/logs/darwin-1.log, `path=host` with 477 cells held) moved
# every live row out and back through the host. The cost is proportional to what the pool HOLDS, not to what the
# grow asks for: the copy path builds a second set of KV tensors and walks every live row into it. A buffer whose
# address range was reserved up front needs neither - growing it maps more pages behind the same addresses, so the
# rows that are already there stay there and the resize stops depending on how full the cache was.
#
# Three things have to be true for that to be sound, and each is enforced where it is enforced:
#   - the buffer must have been reserved to grow into (a growable buffer type: ggml_backend_buffer_get_size_max)
#   - n_stream == 1: stream s of the cache starts at s*kv_size*ne0, so a longer kv_size would move every stream
#     after the first. n_ctx_resize already refuses a non-unified cache for the same reason
#   - !v_trans: a transposed V keeps kv_size elements per embedding row, so a longer kv_size inserts space inside
#     every row rather than appending past the last one (that is `-fa on`; see test_pool_elastic.py's transposed
#     resize test, which is the copy path this one replaces)
#
# --kv-vmm is off by default and CUDA-only. On a device that cannot reserve address space - a CPU build, a card
# without VMM - the cache logs `kv-vmm unavailable` and takes today's copy path. These tests report that as a skip
# carrying the server's own line: a machine that cannot run the feature must not look like a machine that ran it.

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

POOL_MIN = 1024       # the floor the pool starts at; the prompt below is past it
N_PROMPT = 1400       # so the prefill grows the pool with rows already written into it
N_GEN    = 16         # greedy tokens: a row left behind changes the continuation

POOL_RE   = re.compile(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held")
RESIZE_RE = re.compile(r"resize (\d+)->(\d+) (.*)$")


def _mk_vmm(log_path: str, vmm: bool) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 2048            # n_ctx_train of tinyllama2: the cap the pool grows up to
    sp.n_batch = 256
    sp.kv_unified = True       # n_stream == 1, the layout a grow can append to
    sp.fa = "on"               # V not transposed, for the same reason
    sp.n_gpu_layer = 99        # the cache on the device: the buffers this is about are device buffers
    sp.pool_min_ctx = POOL_MIN
    sp.temperature = 0.0
    sp.n_predict = N_GEN
    sp.spec_type = "none"
    sp.cache_ram = 0           # no RAM tier: the pool may give cells back and take them again freely
    sp.kv_vmm = vmm
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (N_PROMPT // per + 1)


def _answer(sp: ServerProcess) -> str:
    r = sp.make_request("POST", "/completion", data={
        "prompt": _prompt_of(sp), "n_predict": N_GEN, "temperature": 0.0, "cache_prompt": True})
    assert r.status_code == 200, r.body
    return r.body["content"]


def _grows(path: str):
    out = []
    for line in _log(path).splitlines():
        m_pool = POOL_RE.search(line)
        m_res  = RESIZE_RE.search(line)
        if not (m_pool and m_res):
            continue
        n_old, n_new, held = int(m_pool.group(1)), int(m_pool.group(2)), int(m_pool.group(3))
        if int(m_res.group(1)) != n_old or int(m_res.group(2)) != n_new:
            continue
        phases = dict(re.findall(r"(\w+)=(-?[\d.]+)(?:ms|MiB)?", m_res.group(3)))
        # path= is one of three words, so the number sweep above cannot see it
        m_path = re.search(r"path=(\w+)", m_res.group(3))
        phases["path"] = m_path.group(1) if m_path else ""
        out.append((n_old, n_new, held, phases))
    return out


def _skip_if_unavailable(text: str):
    # the cache's own words (llama_kv_cache's ctor): the device was asked for buffers it cannot reserve
    m = re.search(r"kv-vmm unavailable[^\n]*", text)
    if m:
        pytest.skip(m.group(0).strip())


def _why(path: str) -> str:
    """The lines that say why a grow did not go in place: what the cache was built on, and what it reported.
    A failing assertion carries them, because the harness removes the server log when the session ends."""
    keys = ("KV buffer", "kv-vmm", "kv_vmm", "[pool]", "flash",
            "cannot grow", "would not extend", "do not hold one tensor")
    keep = [l.rstrip() for l in _log(path).splitlines() if any(k in l for k in keys)]
    return "\n  " + "\n  ".join(keep[-10:])


def test_a_grow_with_kv_vmm_maps_pages_and_copies_no_row():
    """A pool that grows past its floor with rows in it must report `path=vmm` and move nothing: no second set of
    buffers (moved=0, free=0), no staging (stage=0, staged=0), no copies at all (copies=0). What it does pay is
    `alloc=` - the driver mapping pages - and that is the whole cost of the resize."""
    log = server_log_path()
    sp = _mk_vmm(log, vmm=True)
    sp.start(timeout_seconds=120)
    try:
        _skip_if_unavailable(_log(log))
        r = _answer(sp)
        assert r is not None
    finally:
        sp.stop()

    grows = _grows(log)
    assert grows, f"the pool never grew: {[l for l in _log(log).splitlines() if '[pool]' in l][-4:]}"
    moved = [g for g in grows if g[1] > g[0]]
    assert moved, f"no grow among the resizes: {grows}"

    with_rows = [g for g in moved if g[2] > 0]
    assert with_rows, (
        f"every grow had an empty cache ({[g[:3] for g in moved]}), so it proved nothing about rows staying put - "
        f"raise N_PROMPT past POOL_MIN{_why(log)}")

    for n_old, n_new, held, phases in with_rows:
        assert phases.get("path") == "vmm", (
            f"{n_old}->{n_new} with {held} held went {phases.get('path')}, not vmm{_why(log)}")
        assert int(phases["copies"]) == 0, (
            f"{n_old}->{n_new} made {phases['copies']} copies with {held} cells held{_why(log)}")
        assert float(phases["moved"]) == 0.0, f"{n_old}->{n_new} moved {phases['moved']}MiB of rows"
        assert float(phases["staged"]) == 0.0, f"{n_old}->{n_new} staged {phases['staged']}MiB through the host"
        assert float(phases["stage"]) == 0.0, f"{n_old}->{n_new} spent {phases['stage']}ms staging"
        # a grow frees no buffer: the ones it had are the ones it keeps. The old ggml_contexts go, and that is a
        # fraction of a millisecond, not the buffer free the copy path pays (which is what `free=` measures there)
        assert float(phases["free"]) < 1.0, f"{n_old}->{n_new} freed buffers for {phases['free']}ms"
        assert int(phases.get("vmm", 0)) == 1, f"the report did not say vmm=1: {phases}{_why(log)}"


def test_a_cache_grown_in_place_answers_like_one_that_copied():
    """The phase counts say nothing was copied; this says nothing was LOST. The same greedy conversation against
    the same checkpoint, once on a cache that grew in place and once on one that copied its rows, must come back
    with the same text - which is what a row that kept its address is supposed to buy."""
    with_rows = []
    for vmm in (True, False):
        log = server_log_path()
        sp = _mk_vmm(log, vmm=vmm)
        sp.start(timeout_seconds=120)
        try:
            text = _log(log)
            if vmm:
                _skip_if_unavailable(text)
            with_rows.append(_answer(sp))
        finally:
            sp.stop()

    assert with_rows[0] == with_rows[1], (
        f"a cache grown in place answered differently from one whose rows were copied:\n"
        f"  vmm   : {with_rows[0]!r}\n  copied: {with_rows[1]!r}")


# [grow] production's shape: the KV memory is a WRAPPER of two caches, not one cache - qwen4exp runs
# llama_memory_hybrid_idx, whose attention cache and whose QSA indexer key cache both grow with the pool and both
# report their own part of the resize (`attn[...] kidx[...]`). darwin@1 grew 184320 -> 230400 cells and reported
# `vmm=0` on both parts, with no "kv-vmm unavailable" line to say why.
#
# The other half of the shape is the first resize: an elastic pool is built at its ceiling and shrunk to its floor
# before it serves anything (`starting minimal` in darwin@1's log). A shrink takes the copy path, so it is the
# resize that decides what buffers the cache is left holding - a layout that came back one buffer per buffer type
# can never grow in place again, however the cache was constructed.

IDX_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# The ceiling has to be deep enough that a grow crosses the range a buffer reserves when it is rebuilt at the
# floor. That range is 4x the floor, and on a device it is never less than 4 allocation granules (2 MiB each):
# this dummy's KV row is 512 B/cell, so a floor of 256 cells reserves 8 MiB = ~16k cells whatever the pool did.
IDX_POOL_MIN = 256      # the floor the pool is shrunk to at startup
IDX_CTX      = 24576    # the ceiling -c sizes; the prompt below grows the pool most of the way up to it
IDX_PROMPT   = 20000    # tokens, so the prefill grows a pool that already holds rows, past that reservation

PART_RE = re.compile(r"(attn|kidx)\[([^\]]*)\]")


def _mk_vmm_idx(log_path: str, vmm: bool) -> ServerProcess:
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")

    sp = ServerProcess()
    sp.model_file = IDX_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_slots = 1
    sp.n_ctx = IDX_CTX
    # the dummy is trained at 256 tokens and the server caps a seat at that
    sp.override_kv = f"qwen4exp.context_length=int:{IDX_CTX}"
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_gpu_layer = 99
    sp.kv_unified = True       # n_stream == 1
    sp.fa = "on"               # V not transposed
    sp.pool_min_ctx = IDX_POOL_MIN
    sp.temperature = 0.0
    sp.n_predict = N_GEN
    sp.spec_type = "none"
    sp.cache_ram = 0
    sp.kv_vmm = vmm
    sp.log_path = log_path
    return sp


def _idx_prompt(sp: ServerProcess) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": FOX})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return FOX * (IDX_PROMPT // per + 1)


def _idx_answer(sp: ServerProcess) -> str:
    r = sp.make_request("POST", "/completion", data={
        "prompt": _idx_prompt(sp), "n_predict": N_GEN, "temperature": 0.0, "cache_prompt": True})
    assert r.status_code == 200, r.body
    return r.body["content"]


def _part_phases(text: str) -> dict:
    out = {}
    for name, body in PART_RE.findall(text):
        # the values carry their unit: `moved=0.000MiB`, `total=4.8ms`, and `path=`, which is a word
        out[name] = {k: re.sub(r"^(.*?)(ms|MiB)$", r"\1", v) for k, v in re.findall(r"(\w+)=([^\s\]]+)", body)}
    return out


def _idx_resizes(path: str):
    """every pool resize as (n_old, n_new, held, {part: {phase: value}}): the pool line the server logged, with
    both caches' parts as they reported them."""
    out = []
    for line in _log(path).splitlines():
        m_pool = POOL_RE.search(line)
        if not m_pool:
            continue
        out.append((int(m_pool.group(1)), int(m_pool.group(2)), int(m_pool.group(3)), _part_phases(line)))
    return out


def test_a_grow_past_the_startup_shrink_still_maps_pages_on_every_cache():
    """darwin@1's shape in miniature: a pool built at its ceiling, shrunk to its floor before it serves, then grown
    with rows in it. Every grow must report `path=vmm` and `vmm=1` for the attention cache AND for the indexer key
    cache, and move nothing. A wrapper that does not hand --kv-vmm to the caches it owns leaves both on the copy
    path and says nothing about it, which is 4-8 GiB of staging on every grow."""
    log = server_log_path()
    sp = _mk_vmm_idx(log, vmm=True)
    sp.start(timeout_seconds=120)
    try:
        _skip_if_unavailable(_log(log))
        assert _idx_answer(sp) is not None
    finally:
        sp.stop()

    rows = _idx_resizes(log)
    assert rows, f"the pool never resized: {_why(log)}"
    assert rows[0][1] < rows[0][0], (
        f"the first resize was not the startup shrink ({rows[0][:3]}), so this is not the production shape: "
        f"set IDX_CTX above IDX_POOL_MIN{_why(log)}")

    grows = [r for r in rows if r[1] > r[0]]
    assert grows, f"the pool never grew past its floor: {rows}{_why(log)}"
    with_rows = [r for r in grows if r[2] > 0]
    assert with_rows, (
        f"every grow had an empty cache ({[r[:3] for r in grows]}), so nothing was asked of the layout - raise "
        f"IDX_PROMPT past IDX_POOL_MIN{_why(log)}")

    for n_old, n_new, held, parts in with_rows:
        assert set(parts) == {"attn", "kidx"}, (
            f"{n_old}->{n_new} reported {sorted(parts)}, not the attention and indexer caches both{_why(log)}")
        for name, phases in parts.items():
            assert phases.get("path") == "vmm", (
                f"{name}: {n_old}->{n_new} with {held} held went {phases.get('path')}, not vmm{_why(log)}")
            assert int(phases.get("vmm", 0)) == 1, f"{name}: the report did not say vmm=1: {phases}{_why(log)}"
            assert int(phases["copies"]) == 0, f"{name}: {n_old}->{n_new} made {phases['copies']} copies{_why(log)}"
            assert float(phases["moved"]) == 0.0, f"{name}: {n_old}->{n_new} moved {phases['moved']}MiB of rows"


def test_a_hybrid_cache_grown_in_place_answers_like_one_that_copied():
    """The indexer cache mirrors the attention cache cell for cell, so a grow that moved one and not the other (or
    moved one and reported it as mapped) shows up as a different continuation: pooled keys are read by cell."""
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")

    answers = []
    for vmm in (True, False):
        log = server_log_path()
        sp = _mk_vmm_idx(log, vmm=vmm)
        sp.start(timeout_seconds=120)
        try:
            text = _log(log)
            if vmm:
                _skip_if_unavailable(text)
            answers.append(_idx_answer(sp))
        finally:
            sp.stop()

    assert answers[0] == answers[1], (
        f"a hybrid cache grown in place answered differently from one whose rows were copied:\n"
        f"  vmm   : {answers[0]!r}\n  copied: {answers[1]!r}")


# [grow] A grow is not only a buffer: it replaces every layer's tensors, and with them the per-stream views the
# cache writes itself out through. The ctor and build() give a layer one view slot per stream whether or not it has
# the tensor - a nullptr for a cache with no V, which is what the QSA indexer key cache is (MLA shape). grow() left
# no such slot, so after the SECOND grow `v_stream` is empty and `state_write_data`'s `v_stream[stream]` reads through
# a null vector: darwin@1 SIGSEGV at 60 s, in the size-only pass that prices a write-through window right after a
# 31.6k prefill that had grown the pool 10 times.
WROTE = re.compile(r"wrote through\s+(\d+) tokens")


def _mk_vmm_idx_wt(log_path: str, cache_dir: str) -> ServerProcess:
    sp = _mk_vmm_idx(log_path, vmm=True)
    sp.cache_ram = 0             # the disk tier on its own, as file unit/test_cache_writethrough.py does
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32      # a pass lands while the prompt is still arriving, so it follows the grows
    sp.cache_group_tokens = 64   # grouped: a pass prices a window with state_seq_get_size_span
    return sp


def test_a_cache_grown_in_place_can_still_write_itself_out(tmp_path):
    """The pass that prices a write-through window walks every layer's stream views; after a few grows those views
    have to be there, one per stream, for the caches that carry no V as well. The window is written, the reply
    arrives, and the server is still answerable afterwards."""
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = server_log_path()

    sp = _mk_vmm_idx_wt(log, cache_dir)
    sp.start(timeout_seconds=120)
    try:
        _skip_if_unavailable(_log(log))
        try:
            first = _idx_answer(sp)
        except Exception as err:  # a crashed server is a dead socket, not a status code
            pytest.fail(f"the server died writing a cache that grew in place: {err}{_why(log)}")

        text = _log(log)
        grows = [r for r in _idx_resizes(log) if r[1] > r[0] and r[2] > 0]
        assert len(grows) > 1, (
            f"the prompt grew the pool {len(grows)} time(s) with rows in it, so the views a grow replaces were "
            f"never replaced twice - raise IDX_PROMPT{_why(log)}")
        assert WROTE.search(text), (
            f"no write-through pass landed after {len(grows)} grows, so nothing priced a window{_why(log)}")

        # the second request is the same seat: the cache that wrote itself out is the one that serves it
        r = sp.make_request("POST", "/completion", data={
            "prompt": FOX * 4, "n_predict": 4, "temperature": 0.0, "cache_prompt": True})
        assert r.status_code == 200, f"the grown cache stopped serving: {r.body}{_why(log)}"
        assert r.body["content"] != ""
    finally:
        sp.stop()

    assert first is not None
