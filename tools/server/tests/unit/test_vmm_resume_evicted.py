import os
import re
import threading
import time

import pytest
from utils import *

# [seq][vmm] A suspended generation comes back onto an id the pool had just taken from another conversation, while
# two OTHER seats are still decoding. Production (~/logs/darwin-1.log, rel-36, lifetime from line 1259000):
#
#   111.52.644 seq_evict: evicting sequence 3 [id-bound]: 194477 tokens ... (resuming a suspended generation)
#   111.52.714 W purging slot 5 with 194477 tokens (saved to the prompt cache, ...)
#   111.54.687 seq_restore: restored task 113908 under sequence 3 (6428.5 MiB target + 10.8 MiB draft state)
#   111.55.058 seat_acquire: id 4 | task 113908 | resumed at 4096 generated tokens ... (sequence 3)
#   111.56.791 W slot id 2 | task 120204 | draft acceptance 0.000 over the last 64 drafted tokens ... never recovered
#
# The seat that breaks is neither of those: a THIRD seat, still decoding, loses its state. @0 (same trigger twice,
# NO --kv-vmm) had no low window; @1 runs --kv-vmm and grew in place 78 times since cold start. The discriminator
# is therefore the in-place grow: the resumed sequence's cells, and the QSA indexer's K-only rows, come back into a
# pool whose tensors were remapped underneath it.
#
# The fixture is the production arch in miniature: qwen4exp = recurrent + attention + k-pool indexer
# (llama_memory_hybrid_idx), whose two caches a resize reports as attn[...] kidx[...]. It carries no MTP head
# (nextn_predict_layers = 0 in every dummy on this box), so draft acceptance cannot be measured here; what can, and
# is the invariant the collapse breaks, is that a seat's greedy continuation depends on its OWN sequence only. Any
# write into cells another sequence reads changes the tokens.

IDX_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

POOL_CEIL  = 8192      # -c: the pool ceiling in cells. Three conversations do not fit in it, two do
POOL_FLOOR = 512       # the elastic floor: the pool starts here, so every step up is a grow with rows in it
PROMPT_N   = 2500      # tokens per conversation
N_LONG     = 1200      # the watched decoders
N_SHORT    = 80        # the conversation that finishes and becomes an evictable resident

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

OFFLOADED = re.compile(r"offloaded sequence (\d+) mid-flight")
RESUMED   = re.compile(r"resumed at (\d+) generated tokens after \d+ ms suspended \(sequence (\d+)\)")
PURGED    = re.compile(r"purging (?:slot|sequence) (\d+) with (\d+) tokens")
POOL_RE   = re.compile(r"\[pool\] (\d+) -> (\d+) cells \((\d+) held")
PATH_RE   = re.compile(r"(attn|kidx)\[([^\]]*)\]")


def _mk(log_path: str, vmm: bool, ceiling: int, gpu: bool) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = IDX_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.jinja = False
    sp.n_slots = 3
    sp.n_ctx = ceiling
    sp.override_kv = f"qwen4exp.context_length=int:{ceiling}"
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_gpu_layer = 99 if gpu else 0
    sp.kv_unified = True
    sp.kv_unified_per_slot = ceiling // 2      # one pool, a slice per seat, as production runs it
    sp.fa = "on"                               # V not transposed: the layout a grow can extend in place
    sp.pool_min_ctx = POOL_FLOOR
    sp.kv_vmm = vmm
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 0                           # each request carries its own cap
    sp.cache_ram = 0                           # no RAM tier: cells move back and forth freely
    sp.spec_type = "none"
    sp.log_path = log_path
    sp.env = {
        "LLAMA_ARG_THREADS": "4",
        "LLAMA_ARG_THREADS_BATCH": "4",
        "CUDA_VISIBLE_DEVICES": os.environ.get("ZERO_ACCEPT_GPU", "2") if gpu else "",
    }
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _wait_for(path: str, pattern: str, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if re.search(pattern, _log(path)):
            return True
        time.sleep(0.05)
    return False


def _prompt(sp: ServerProcess) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": FOX})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return FOX * (PROMPT_N // per + 1)


def _why(path: str) -> str:
    keys = ("[pool]", "seq_evict", "purging", "offloaded sequence", "restored task", "resumed at",
            "seat_acquire", "ceiling", "kv-vmm", "no room", "suspend")
    keep = [ln.rstrip() for ln in _log(path).splitlines() if any(k in ln for k in keys)]
    return "\n  " + "\n  ".join(keep[-24:])


def _talk(sp: ServerProcess, id_slot: int, prompt: str, n_predict: int, out: dict, key: str,
          tag: str = "") -> None:
    try:
        r = sp.make_request("POST", "/completion", data={
            "prompt": prompt, "id_slot": id_slot, "n_predict": n_predict,
            "temperature": 0.0, "ignore_eos": True, "cache_prompt": True}, timeout=1800)
        assert r.status_code == 200, f"{key}: {r.body}"
        out[key] = r.body["content"]
    except Exception as e:            # a died server is a failure, not a skip
        out.setdefault("err", e)
        print(f"[{tag}] {key} failed: {e!r}")


def _run(sp: ServerProcess, prompts: dict, tag: str) -> dict:
    """A and B decode; C finishes early and becomes an evictable resident; D arrives while a generation is
    suspended, so the suspended one's resume has to take an id - and two seats are still decoding under it."""
    out = {}

    ta = threading.Thread(target=_talk, args=(sp, 0, prompts["A"], N_LONG, out, "A", tag))
    ta.start()
    assert _wait_for(sp.log_path, r"\bid\s+0\s\|\s+task \d+ \| n_gen", 300), f"{tag}: A never generated{_why(sp.log_path)}"

    tb = threading.Thread(target=_talk, args=(sp, 1, prompts["B"], N_LONG, out, "B", tag))
    tb.start()
    assert _wait_for(sp.log_path, r"\bid\s+1\s\|\s+task \d+ \| n_gen", 300), f"{tag}: B never generated{_why(sp.log_path)}"

    tc = threading.Thread(target=_talk, args=(sp, 2, prompts["C"], N_SHORT, out, "C", tag))
    tc.start()

    # the wall: A + B + C are past the ceiling, so the ladder gives one of them back
    assert _wait_for(sp.log_path, OFFLOADED.pattern, 600), f"{tag}: the pool never suspended anyone{_why(sp.log_path)}"

    # D arrives: it wants the seat and the id the suspension gave up
    td = threading.Thread(target=_talk, args=(sp, 0, prompts["D"], N_SHORT, out, "D", tag))
    td.start()

    for t in (ta, tb, tc, td):
        t.join(timeout=1800)
        assert not t.is_alive(), f"{tag}: a conversation never finished{_why(sp.log_path)}"

    assert "err" not in out, f"{tag}: a request failed: {out.get('err')!r}"
    return out


@pytest.mark.parametrize("vmm", [True, False])
def test_a_resume_onto_a_reused_id_leaves_the_other_seats_alone(tmp_path, vmm):
    if not os.path.exists(IDX_MODEL):
        pytest.skip(f"test model not available: {IDX_MODEL}")

    prompts = {}
    probe = _mk(str(tmp_path / "probe.log"), vmm=False, ceiling=POOL_CEIL, gpu=False)
    probe.start(timeout_seconds=300)
    try:
        prompts["A"] = _prompt(probe) + " Alpha."
        prompts["B"] = _prompt(probe) + " Bravo."
        prompts["C"] = _prompt(probe) + " Charlie."
        prompts["D"] = _prompt(probe) + " Delta."
    finally:
        probe.stop()

    # control: the same four conversations on a pool that fits them all, so nothing is suspended
    ctl_log = str(tmp_path / "control.log")
    ctl = _mk(ctl_log, vmm=vmm, ceiling=3 * PROMPT_N + 8 * N_LONG, gpu=vmm)
    ctl.start(timeout_seconds=300)
    try:
        base = _run(ctl, prompts, "control")
        ctl_text = _log(ctl_log)
        assert not OFFLOADED.search(ctl_text), f"the control suspended someone: {_why(ctl_log)}"
    finally:
        ctl.stop()

    # pressure: the same four conversations on a pool three of them do not fit
    pre_log = str(tmp_path / f"pressure-{'vmm' if vmm else 'copy'}.log")
    pre = _mk(pre_log, vmm=vmm, ceiling=POOL_CEIL, gpu=vmm)
    pre.start(timeout_seconds=300)
    try:
        got = _run(pre, prompts, "pressure")
        text = _log(pre_log)
    finally:
        pre.stop()

    # PRECONDITIONS: a generation was copied out and came back, an id was taken from another conversation, and
    # the pool grew with rows in it (the vmm arm must show the in-place path, or it proved nothing about vmm)
    off = OFFLOADED.findall(text)
    res = RESUMED.findall(text)
    assert off, f"nothing was suspended{_why(pre_log)}"
    assert res, f"nothing was resumed after a suspension{_why(pre_log)}"

    if vmm:
        m = re.search(r"kv-vmm unavailable[^\n]*", text)
        if m:
            pytest.skip(m.group(0).strip())
        grows = []
        for ln in text.splitlines():
            mp = POOL_RE.search(ln)
            if not mp or int(mp.group(2)) <= int(mp.group(1)) or int(mp.group(3)) == 0:
                continue
            parts = {n: dict(re.findall(r"(\w+)=([^\s\]]+)", b)) for n, b in PATH_RE.findall(ln)}
            grows.append((int(mp.group(1)), int(mp.group(2)), int(mp.group(3)), parts))
        assert grows, f"the pool never grew with rows in it, so no grow happened under a live cache{_why(pre_log)}"
        assert any(
            p.get("path") == "vmm" for g in grows for part in g[3].values() for p in [dict(part)]), (
            f"no grow took the in-place path, so this arm did not exercise --kv-vmm at all: "
            f"{[(g[0], g[1], g[2], {k: v.get('path') for k, v in g[3].items()}) for g in grows]}{_why(pre_log)}")

    for k in "ABCD":
        assert got[k] == base[k], (
            f"seat {k} answered differently under pool pressure (suspensions {off}, resumes {res}, "
            f"purges {PURGED.findall(text)}):\n"
            f"  control : {base[k][:160]!r}\n"
            f"  pressure: {got[k][:160]!r}\n"
            f"  first difference at {next(i for i in range(min(len(base[k]), len(got[k])) + 1) if base[k][:i + 1] != got[k][:i + 1])}"
            f"{_why(pre_log)}")
