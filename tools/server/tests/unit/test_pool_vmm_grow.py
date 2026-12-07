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
