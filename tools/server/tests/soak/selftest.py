#!/usr/bin/env python3
"""Self-test of the invariants: synthetic runs, no server.

A gate whose checks have never been seen to fail is not a gate. Each case here builds the smallest
Run that should trip one invariant - a log file with the line the server would have printed, and the
client-side numbers - and asserts that it does, plus a control case that must stay green. It runs in
a second and is the first thing to run after touching invariants.py.

    python3 selftest.py
"""

import os
import sys
import tempfile
import types

from logwatch import LogFile
from traffic import Turn

import invariants as I


class StubServer:
    t_stop = 0.0
    health = [(1.0, 200), (2.0, 200)]

    def __init__(self, health=None):
        self.health = health or [(1.0, 200)]

    def tail_out(self, n=600):
        return "[stub] no stdout"


def make_run(log_text: str, turns=(), lifetimes=1, probes=(), preamble=100, slice_ms=0,
             health=None):
    tmp = tempfile.mkdtemp(prefix="soak-selftest-")
    path = os.path.join(tmp, "l0.log")
    with open(path, "w") as f:
        f.write(log_text)
    run = types.SimpleNamespace()
    run.arm = "selftest"
    run.slice_ms = slice_ms
    run.preamble_tokens = preamble
    run.spin_rate = 5.0
    run.spin_seconds = 10.0
    run.log_cap_mib = 512
    run.rss_cap_mib = 4096
    run.rss_growth_mib = 1024
    run.request_timeout = 180
    run.probes = list(probes)
    run.turns = list(turns)
    run.notes = []
    lt = types.SimpleNamespace(index=0, log=LogFile(path), graceful=True, exit_code=0,
                               rss=[], server=StubServer(health))
    l1 = types.SimpleNamespace(index=1, log=LogFile(path), graceful=True, exit_code=0,
                               rss=[], server=StubServer(health))
    run.lifetimes = [lt, l1][:max(lifetimes, 2)]
    run.lifetime = lambda i: run.lifetimes[i]
    run.by_session = lambda: _by_session(run.turns)
    return run


def _by_session(turns):
    out = {}
    for t in turns:
        out.setdefault(t.session, []).append(t)
    for v in out.values():
        v.sort(key=lambda t: (t.lifetime, t.seq))
    return out


def turn(**kw):
    base = dict(seq=1, session=0, kind="tool", lifetime=0, t0=0.0, t1=1.0,
                prompt_n=10, cache_n=1000, predicted_n=20, prev_total=1000, prev_predicted=20,
                log_off0=0, log_off1=10 ** 9)
    base.update(kw)
    t = Turn(**base)
    for k, v in base.items():
        if k in ("expected_shared", "tool_calls"):
            setattr(t, k, v)
    return t


LOG_INFO = "0.00.001.000 I srv init_listene: The UI is disabled\n"


def check(name, run, fn, want: bool):
    got = fn(run)
    ok = bool(got) == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {len(got)} violation(s), wanted "
          f"{'some' if want else 'none'}")
    if not ok:
        for v in got[:2]:
            print("       " + str(v).replace("\n", "\n       "))
    return ok


def main() -> int:
    ok = True

    # 1. a restore that failed
    ok &= check("INV1 fires on 'cannot restore'", make_run(
        LOG_INFO + "0.00.002.000 W srv unspill_meta:  - L2: cannot restore 4000 tokens from 12 row groups: "
                   "a group of rows did not install - the prompt will be processed in full\n"), I.inv1_restore_integrity, True)
    ok &= check("INV1 quiet on a clean log", make_run(LOG_INFO), I.inv1_restore_integrity, False)

    # 2. the flush lost a suspended generation
    ok &= check("INV2 fires on offloaded != saved", make_run(
        LOG_INFO + "0.00.002.000 W srv flush_prompt: flush: suspended task 7 holds 6123 tokens but the cache "
                   "refused it (state over the cache size limit?)\n"
                   "0.00.003.000 I srv flush_prompt: flush: 2 sequence(s) with tokens, 1 saved, 0 already "
                   "cached, 1 offloaded (0 saved), cache now 4 entries / 300.0 MiB\n"), I.inv2_flush_completeness, True)
    ok &= check("INV2 quiet when offloaded == saved", make_run(
        LOG_INFO + "0.00.003.000 I srv flush_prompt: flush: 2 sequence(s) with tokens, 2 saved, 0 already "
                   "cached, 1 offloaded (1 saved), cache now 4 entries / 300.0 MiB\n"), I.inv2_flush_completeness, False)

    # 3. a session that came back short
    short = [turn(seq=1, lifetime=0, prompt_n=900, cache_n=5000, predicted_n=100),
             turn(seq=2, lifetime=1, prompt_n=800, cache_n=831,
                  prev_total=5900, prev_predicted=100)]
    ok &= check("INV3 fires when the session reused 831 of 6000", make_run(
        LOG_INFO, short), I.inv3_restart_continuity, True)
    whole = [turn(seq=1, lifetime=0, prompt_n=900, cache_n=5000, predicted_n=100),
             turn(seq=2, lifetime=1, prompt_n=800, cache_n=5950,
                  prev_total=5900, prev_predicted=100)]
    ok &= check("INV3 quiet when it came back whole", make_run(LOG_INFO, whole),
                I.inv3_restart_continuity, False)

    # 4. a re-sent reply that paid for itself
    refused = make_run(
        LOG_INFO + "0.00.002.000 D srv respell: [respell] no: the cached run holds a control token at 41\n")
    t = turn(kind="rawspell-render", prompt_n=400, cache_n=4200, prev_total=4200, prev_predicted=250)
    ok &= check("INV4 fires on the control-token refusal", refused.__class__ and make_run(
        LOG_INFO + "0.00.002.000 D srv respell: [respell] no: the cached run holds a control token at 41\n",
        [t]), I.inv4_resend_economy, True)
    far = make_run(LOG_INFO, [turn(kind="grow", prompt_n=5000, cache_n=600,
                                  prev_total=5500, prev_predicted=100)])
    ok &= check("INV4 fires on a resume past 4k below the divergence", far, I.inv4_resend_economy, True)
    cheap = make_run(LOG_INFO, [turn(kind="grow", prompt_n=40, cache_n=5460,
                                    prev_total=5500, prev_predicted=100)])
    ok &= check("INV4 quiet when only the tail was prefilled", cheap, I.inv4_resend_economy, False)

    # 5. a compaction that resumed from 0 (the first fold of a conversation is the documented cost,
    #    so the assertion is on the second)
    def fold(seq, cache_n, shared=1100):
        t = turn(seq=seq, kind="compact", prompt_n=4000 - cache_n, cache_n=cache_n,
                 prev_total=5000, prev_predicted=100)
        t.expected_shared = shared
        return t

    first = fold(1, 0)
    ok &= check("INV5 quiet on a conversation's first fold", make_run(LOG_INFO, [first]),
                I.inv5_compaction_rung, False)
    ok &= check("INV5 fires when a fold of a folded conversation re-prefilled from 0", make_run(
        LOG_INFO, [first, fold(2, 0)]), I.inv5_compaction_rung, True)
    ok &= check("INV5 quiet when it resumed at the rung", make_run(
        LOG_INFO, [first, fold(2, 1080)]), I.inv5_compaction_rung, False)

    # 6. a spin, and the pass heartbeat that is not one
    # 100 lines a second for 12 seconds: stamps are MM.SS.mmm.uuu
    spin = "".join(f"0.{n // 100:02d}.{(n % 100) * 10:03d}.000 I srv spill:  - L2: 4000 tokens of this "
                   f"conversation are already on disk, not writing the state again\n" for n in range(1200))
    ok &= check("INV6 fires on a template at 100/s for 12 s", make_run(spin), I.inv6_spin, True)
    quiet = "".join(f"0.00.000.{i:03d} D que start_loop: waiting for new tasks\n" for i in range(0, 900))
    ok &= check("INV6 quiet on the per-pass heartbeat", make_run(quiet), I.inv6_spin, False)

    # 7. host memory
    grow = types.SimpleNamespace(index=0, log=LogFile(os.devnull), graceful=True, exit_code=0,
                                 rss=[(t, 1000 + 40 * t) for t in range(40)], server=StubServer())
    r = make_run(LOG_INFO)
    r.lifetimes = [grow, grow]
    r.lifetime = lambda i: grow
    ok &= check("INV7 fires on monotonic anon growth", r, I.inv7_rss_bounded, True)

    # 8. identity
    probe_bad = {"name": "p", "reference": {"replies": [{"tokens": [1, 2], "content": "a",
                                                         "logprobs": [{"id": 1, "logprob": -0.1},
                                                                      {"id": 2, "logprob": -0.2}]}]},
                  "post": {"replies": [{"tokens": [1, 3], "content": "b", "cache_n": 100, "prompt_n": 5,
                                        "logprobs": [{"id": 1, "logprob": -0.1},
                                                     {"id": 3, "logprob": -9.0}]}]}}
    ok &= check("INV8 fires when the logits moved", make_run(LOG_INFO, probes=[probe_bad]),
                I.inv8_identity, True)
    probe_ok = {"name": "p", "reference": {"replies": [{"tokens": [1, 2], "content": "a",
                                                         "logprobs": [{"id": 1, "logprob": -0.1},
                                                                      {"id": 2, "logprob": -0.2}]}]},
                 "post": {"replies": [{"tokens": [1, 2], "content": "a", "cache_n": 100, "prompt_n": 5,
                                       "logprobs": [{"id": 1, "logprob": -0.1},
                                                    {"id": 2, "logprob": -0.2005}]}]}}
    ok &= check("INV8 quiet when the tokens and logprobs match", make_run(LOG_INFO, probes=[probe_ok]),
                I.inv8_identity, False)

    # 9. the process
    ok &= check("INV9 fires on GGML_ASSERT", make_run(
        LOG_INFO + "0.00.002.000 E srv ggml_abort: GGML_ASSERT(cells > 0) failed\n"), I.inv9_process, True)
    ok &= check("INV9 fires on a stranded client", make_run(
        LOG_INFO, [turn(kind="grow", error="ReadTimeout: no answer")]), I.inv9_process, True)
    ok &= check("INV9 quiet on a clean run", make_run(LOG_INFO, [turn()]), I.inv9_process, False)

    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
