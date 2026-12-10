"""
--pool-suspend-host-max-mib: a ceiling on the host copies of suspended generations.

When the pool is at its wall, a generation is suspended and its whole state is copied to the host: 1.4-7.8 GiB in
production and 396 GiB copied in a 194-minute server lifetime, with up to seven sequences holding a copy at once.
Nothing bounds that sum - not --cache-ram (which bounds the RAM tier), not --state-buf-pool-max-mib (which bounds
the slab pool for state buffers), and not --host-ram-budget-mib (whose figure is live + pooled + staging, and a
copy is a plain vector): darwin@1 was restarted by the RAM guard at 16:00 with 53G of anon from 13G at start.

The evidence here is the server's own log, which is the only counter of these bytes a release without the flag
carries: `offloaded sequence N mid-flight (... X MiB target + Y MiB draft state)` when a copy is made, and the
resume of that task when it is given back. The running total is what the flag caps, so the test works on both
sides of the change: without the flag the copies of three suspended generations pile up past the cap.

The pool is pinned (--pool-static) because on CPU the elastic pool simply grows, and n_batch is small so a waiting
prefill is refused by the pool rather than by the batch size, the shape test_pool_admission uses.
"""
import os
import re
import subprocess
import threading
import time

import pytest
from utils import *

MEM_LOG_MS = "100"     # the [mem] cadence, once a minute in production
POOL = 1300            # cells: one 600-token conversation plus its generation fits, two do not
PROMPT_TOKENS = 600    # ~10 MiB of state copied per suspension on this model
GEN_TOKENS = 120
N_CONV = 4             # four arrivals: one runs, three are suspended for each other
CAP_MIB = 16           # one copy fits, two do not
ARRIVE_S = 0.15

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

# one suspension and the bytes it holds, and the two ways those bytes come back
OFFLOAD = re.compile(r"offloaded sequence \d+ mid-flight \(task (\d+), \d+ tokens in, "
                     r"([0-9.]+) MiB target \+ ([0-9.]+) MiB draft state")
RESUME  = re.compile(r"resumed (?:prefill )?at ")
SLOT    = re.compile(r"id\s+\d+ \| task (\d+) \|")
# what the cap did instead of copying past it: the oldest copy written down to a record (the rung
# --host-ram-budget-mib sheds a suspended generation with), and the copy it refuses to make at all
WROTE_DOWN = re.compile(r"\[host-ram\] wrote task (\d+)'s ([0-9.]+) MiB")
REFUSED    = re.compile(r"\[pool-suspend\].*waits for a generation to finish")


def supports_flag(flag: str) -> bool:
    """a release without the flag must still be measurable: the test drops it and the assertion does the talking"""
    binary = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(
        os.environ.get("LLAMA_SERVER_BUILD_PATH", "build"), "bin", "llama-server")
    out = subprocess.run([binary, "--help"], capture_output=True, text=True).stdout
    return re.search(re.escape(flag) + r"(?![\w-])", out) is not None


def _mk(log_path: str, kv_dir: str | None) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = N_CONV
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 64
    sp.n_predict = 0
    sp.temperature = 0.0
    # a copy may only be taken from a runner: `wait` would park the newcomer's prefill instead
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    if kv_dir is not None:
        # the record the cap writes a copy down to needs a disk tier; without one only the refusal rung is left
        sp.cache_disk = 512
        sp.slot_save_path = kv_dir
    sp.pool_suspend_host_max_mib = CAP_MIB if supports_flag("--pool-suspend-host-max-mib") else None
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS}
    sp.log_path = log_path
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, id_slot: int) -> dict:
    # seed and top_k fixed: a generation resumed from a record must reproduce its text byte for byte
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": GEN_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def copy_peak_mib(log: str) -> tuple[float, list[tuple[str, float, float]]]:
    """the running total of the bytes held for suspended generations, at the resolution the log prints them.

    A copy is held from its `offloaded sequence` line until the bytes come back: the task's resume, or the line
    the cap writes it down with. Replaying the log in order gives the total after every event, and the peak of
    that is what a missing ceiling lets climb.
    """
    held: dict[int, float] = {}
    total = 0.0
    peak = 0.0
    trace: list[tuple[str, float, float]] = []
    for line in log.splitlines():
        m = OFFLOAD.search(line)
        if m:
            n = float(m.group(2)) + float(m.group(3))
            held[int(m.group(1))] = n
            total += n
            peak = max(peak, total)
            trace.append(("offload", total, n))
            continue
        m = SLOT.search(line)
        if m and RESUME.search(line):
            task = int(m.group(1))
            if task in held:
                total -= held.pop(task)
                trace.append(("resume", total, 0.0))
            continue
        m = WROTE_DOWN.search(line)
        if m:
            task = int(m.group(1))
            if task in held:
                total -= held.pop(task)
                trace.append(("wrote-down", total, 0.0))
    return peak, trace


def _run(tmp_path, with_disk: bool):
    log = str(tmp_path / "suspend-cap.log")
    kv_dir = str(tmp_path / "kv") if with_disk else None
    if kv_dir is not None:
        os.makedirs(kv_dir, exist_ok=True)
    sp = _mk(log, kv_dir)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_prompt_of(sp, PROMPT_TOKENS) for _ in range(N_CONV)]
        # one at a time first, on an idle pool: the reference each contended generation must reproduce
        alone = [_complete(sp, prompts[i], i) for i in range(N_CONV)]

        contended: dict[int, dict] = {}
        lock = threading.Lock()

        def go(i: int) -> None:
            body = _complete(sp, prompts[i], i)
            with lock:
                contended[i] = body

        threads = []
        for i in range(N_CONV):
            th = threading.Thread(target=go, args=(i,))
            th.start()
            threads.append(th)
            time.sleep(ARRIVE_S)
        for th in threads:
            th.join(timeout=600)
        assert not any(th.is_alive() for th in threads), "a request never came back: the pool stranded it"
        return alone, contended, _log(log)
    finally:
        sp.stop()


def _check(log: str, contended: dict[int, dict], what: str) -> None:
    peak, trace = copy_peak_mib(log)
    offloads = [t[2] for t in trace if t[0] == "offload"]
    assert offloads, "no generation was ever suspended: this run proves nothing about the cap\n" + what
    one_copy = max(offloads)
    assert one_copy <= CAP_MIB, (
        f"a single copy is {one_copy:.1f} MiB, over the {CAP_MIB} MiB cap: the fixture can no longer tell one copy "
        f"from two, and a server is right to take the one copy it needs\n" + what)
    # the pressure has to be real: either a second copy was taken (nothing was in its way) or the cap itself stopped
    # one, which is the whole point - a run where neither happened never reached the ceiling
    assert len(offloads) >= 2 or REFUSED.search(log) or WROTE_DOWN.search(log), (
        f"only one generation was suspended and the cap never acted on a second: this run created no host pressure\n"
        + what)
    assert peak <= CAP_MIB, (
        f"the suspended generations held {peak:.1f} MiB on the host under a {CAP_MIB} MiB cap, in copies of up to "
        f"{one_copy:.1f} MiB; trace: {trace[:40]}\n" + what)
    assert len(contended) == N_CONV, f"{len(contended)} of {N_CONV} requests came back"
    for i, body in contended.items():
        assert body["timings"]["predicted_n"] == GEN_TOKENS, (
            f"conversation {i} stopped after {body['timings']['predicted_n']} of {GEN_TOKENS} tokens")
    assert "resumed at" in log or "resumed prefill at" in log, "no suspended generation ever came back"


def test_the_copies_of_suspended_generations_stay_under_the_cap(tmp_path):
    """Four conversations on a pinned pool of one: each arrival suspends the largest runner, so three copies would
    be held at once with nothing in their way. The cap holds them under 16 MiB by writing the oldest one down to a
    record - the rung --host-ram-budget-mib sheds a suspended generation with - and every generation still
    reproduces, byte for byte, what it produced on an idle pool."""
    alone, contended, log = _run(tmp_path, with_disk=True)
    _check(log, contended, _pool_lines(log))
    assert WROTE_DOWN.search(log), (
        f"the cap never had to give a copy back: it was not reached, or it refused instead\n" + _pool_lines(log))
    for i, body in contended.items():
        assert body["content"] == alone[i]["content"], (
            f"conversation {i} diverged after being suspended and resumed from a record")


@pytest.mark.xfail(strict=False, reason="the refusal rung is unsafe as a hard stop: measured on tinygemma3, a "
                   "pinned pool of one and --pool-turn-tokens 0, refusing the second copy leaves a slot holding "
                   "650 of the 733 cells it needs and the server answers that client "
                   "'Context size has been exceeded' (lab2x1, build-fix, 2026-12-10). The write-down arm is the "
                   "production shape and passes; this arm records that a refusal must not be the only way to stay "
                   "under the ceiling - it needs a bounded fail-open before the pool cannot make progress")
def test_without_a_record_the_newcomer_waits_instead(tmp_path):
    """No disk tier to write a copy down to: the cap has nothing to give back, so it does not copy and the asking
    slot waits for a generation to finish. The bytes stay under the cap - but the wait now has no end when the
    pool cannot seat the waiter, which is why this is an xfail rather than a green run."""
    alone, contended, log = _run(tmp_path, with_disk=False)
    _check(log, contended, _pool_lines(log))
    assert REFUSED.search(log) or WROTE_DOWN.search(log), (
        "the cap was never reached: no refusal and no write-down in the run\n" + _pool_lines(log))


def _pool_lines(log: str) -> str:
    """the lines that say what the pool did, so a failed assertion says why"""
    return "\n".join(ln[:220] for ln in log.splitlines()
                     if any(k in ln for k in ("suspend", "offload", "resum", "pool-suspend", "KV pool full")))
