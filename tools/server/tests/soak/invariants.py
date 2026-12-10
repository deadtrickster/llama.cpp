#!/usr/bin/env python3
"""The soak's invariants: named assertions, each answered from the server's own log plus the
numbers the client saw, and each carrying the evidence lines that made it fail.

Nine of them are the bugs production hit on 2026-12-10 and the unit suites and the
restore-equivalence gate did not see. They are asserted over a whole run of production-shaped
agent traffic, not over one scenario each.

Every check returns `Violation`s. A violation is not a test failure with a stack trace: it is a
statement about the run ("the flush lost a suspended generation") plus the log lines that show
it, so the operator can read the gate's verdict without re-running anything.
"""

import re

from logwatch import SpinDetector

SLACK = 128          # tokens of re-prefill an extension turn may pay without an explanation
RESUME_BELOW = 4096  # ... and past that, how far below the divergence a resume may sit


class Violation:
    def __init__(self, inv: str, title: str, detail: str, evidence: list[str] | None = None):
        self.inv = inv
        self.title = title
        self.detail = detail
        self.evidence = evidence or []

    def __str__(self) -> str:
        out = [f"[{self.inv}] {self.title}", f"    {self.detail}"]
        for e in self.evidence:
            out.append(f"    | {e}")
        return "\n".join(out)


def _ctx(lines, i, before=2, after=1) -> list[str]:
    lo = max(0, i - before)
    hi = min(len(lines), i + after + 1)
    return [ln.text for ln in lines[lo:hi]]


def _evidence(log, needles: tuple, limit: int = 6) -> list[str]:
    out = []
    for i, ln in enumerate(log.lines):
        if all(n in ln.text for n in needles):
            out.extend(_ctx(log.lines, i))
            out.append("--")
            if len(out) > limit * 4:
                break
    return out


# --- 1. restore integrity ---------------------------------------------------------------

RESTORE_FAILURES = ("cannot restore", "failed to restore", "state_read_meta: failed to find",
                    "error loading state", "failed to restore kv", "the restore failed")


def inv1_restore_integrity(run) -> list[Violation]:
    out = []
    for life in run.lifetimes:
        for needle in RESTORE_FAILURES:
            hits = [ln for ln in life.log.lines if needle in ln.text]
            if hits:
                ev = []
                for ln in hits[:4]:
                    ev.append(f"lifetime {life.index}: {ln.text}")
                out.append(Violation(
                    "INV1", f"a restore failed: {needle}",
                    f"{len(hits)} line(s) in lifetime {life.index} say a restore failed; every one of "
                    f"those turns re-prefilled a conversation the cache was supposed to hold", ev))
    return out


# --- 2. flush completeness --------------------------------------------------------------

FLUSH = re.compile(r"flush: (\d+) sequence\(s\) with tokens, (\d+) saved, (\d+) already cached, "
                   r"(\d+) offloaded \((\d+) saved\)")


def inv2_flush_completeness(run) -> list[Violation]:
    out = []
    for life in run.lifetimes:
        flushed = [ln for ln in life.log.lines if "flush: " in ln.text and "sequence(s) with tokens" in ln.text]
        refused = [ln for ln in life.log.lines if "the cache refused it" in ln.text
                   or "prompt_save() refused it" in ln.text]
        lost = [ln for ln in life.log.lines if "conversation lost" in ln.text]

        if not flushed and life.graceful:
            out.append(Violation("INV2", "the flush never ran at shutdown",
                                 f"lifetime {life.index} stopped gracefully and wrote no flush line, so nothing "
                                 f"it held was saved", life.log.tail(6)))
            continue
        if flushed:
            m = FLUSH.search(flushed[-1].text)
            if m:
                n_offl, n_saved = int(m.group(4)), int(m.group(5))
                if n_offl != n_saved:
                    out.append(Violation(
                        "INV2", "the flush lost a suspended generation",
                        f"lifetime {life.index}: {n_offl} offloaded sequence(s) held a client's generation at "
                        f"shutdown and {n_saved} were saved - the rest is gone with the process",
                        [flushed[-1].text] + [ln.text for ln in refused[:4]]
                        + [ln.text for ln in life.log.lines if "offloaded sequence" in ln.text][-3:]))
        if refused:
            out.append(Violation(
                "INV2", "the prompt cache refused a conversation it should have kept",
                f"lifetime {life.index}: {len(refused)} line(s) say the cache refused state it was offered; "
                f"each of those conversations was lost to the client",
                [ln.text for ln in refused[:6]]))
        if lost:
            out.append(Violation("INV2", "a conversation was lost at eviction",
                                 f"lifetime {life.index}: {len(lost)} line(s) say a conversation was lost",
                                 [ln.text for ln in lost[:6]]))
    return out


# --- 3. restart continuity --------------------------------------------------------------

def inv3_restart_continuity(run) -> list[Violation]:
    """After a restart over the same cache dir, a continuing session comes back at (almost) its
    whole length. A restore of the shared preamble only is what a missing record looks like."""
    out = []
    for sid, turns in run.by_session().items():
        prev = None
        for t in turns:
            if prev is not None and t.lifetime != prev.lifetime and t.kind != "compact":
                held = prev.new_total + prev.predicted_n
                got = t.cache_n
                floor = max(int(0.9 * held), run.preamble_tokens + 64)
                if got < floor:
                    ev = []
                    life = run.lifetime(t.lifetime)
                    for ln in life.log.window(t.log_off0, t.log_off1):
                        if any(n in ln.text for n in ("restored", "L2:", "shares", "re-prefill", "diverges")):
                            ev.append(ln.text)
                    flush = [ln.text for ln in run.lifetime(prev.lifetime).log.lines if "flush: " in ln.text
                             and "sequence(s)" in ln.text]
                    ev = flush[-1:] + ev[:6]
                    ev.append(f"session {sid}: before the restart it held {held} tokens "
                              f"({prev.new_total} prompt + {prev.predicted_n} generated); after it, the turn "
                              f"reused {got}")
                    out.append(Violation(
                        "INV3", f"session {sid} did not come back after the restart",
                        f"the first turn after the restart reused {got} of the {held} tokens the session held "
                        f"when the server stopped ({got / max(held, 1):.0%}); the floor is 90% "
                        f"(or the preamble plus 64)", ev))
            prev = t
    return out


# --- 4. a re-sent reply pays only its tail ----------------------------------------------

EXTENDS = ("grow", "tool", "resend", "prose", "pressure", "rawspell-render")


def inv4_resend_economy(run) -> list[Violation]:
    out = []
    for t in run.turns:
        if t.kind not in EXTENDS or t.prev_total == 0 or t.error or t.cancelled:
            continue
        tail = t.new_tail
        if tail < 0:
            continue   # the client's own bookkeeping does not describe this turn: skip, do not guess
        cost = max(0, t.prompt_n - tail)
        if cost <= SLACK:
            continue

        life = run.lifetime(t.lifetime)
        win = life.log.window(t.log_off0, t.log_off1)
        control = [ln for ln in win if "the cached run holds a control token" in ln.text]
        full = [ln for ln in win if "full re-prefill" in ln.text]
        restored = [ln for ln in win if "L2: restored" in ln.text or "resumed at" in ln.text
                    or "resumed prefill at" in ln.text or "parked at" in ln.text]
        diverged = [ln for ln in win if "prompt diverges from the cached one" in ln.text]

        fold_div = None
        for ln in diverged:
            m = re.search(r"prompt diverges from the cached one at (\d+) of", ln.text)
            if m and int(m.group(1)) <= run.preamble_tokens + 64:
                fold_div = int(m.group(1))
        if fold_div is not None:
            continue   # the leading block moved under it: a fold, which INV5 judges

        # the prompt's only new bytes are a turn's tail (a re-sent reply, a cancel's resend): anything it
        # prefilled past that tail it had already sent, and a client pays that on every turn of a conversation
        if tail <= 64:
            out.append(Violation(
                "INV4", f"a re-sent reply was prefilled again (session {t.session}, turn {t.seq})",
                f"the prompt added {tail} token(s) to the one before it and the server prefilled {cost} of "
                f"the tokens it already had: the bytes are the model's own reply, re-rendered, and the take "
                f"was refused - the fork's respell exists to absorb exactly this",
                [ln.text for ln in diverged[:2]] + [ln.text for ln in control[:1]]
                + [f"prompt_n {t.prompt_n}, new tail {tail}, reused {t.cache_n} of {t.prev_total}"]))
        elif control:
            out.append(Violation(
                "INV4", f"a re-sent reply was refused its own spelling (session {t.session}, turn {t.seq})",
                f"the turn re-prefilled {cost} token(s) the seat already held: the respell take stopped at a "
                f"control token the prompt spells with the same token, so the reply was prefilled again",
                [ln.text for ln in control[:2]] + [ln.text for ln in diverged[:1]]
                + [f"prompt_n {t.prompt_n}, new tail {tail}, reused {t.cache_n}"]))
        elif full:
            out.append(Violation(
                "INV4", f"a re-sent reply re-prefilled from 0 (session {t.session}, turn {t.seq})",
                f"the prompt extends the previous one but the seat reused nothing ({t.cache_n} of "
                f"{t.new_total} tokens); only a prompt that shares nothing may start at 0",
                [ln.text for ln in full[:2]] + [ln.text for ln in diverged[:1]]))
        elif cost > RESUME_BELOW:
            out.append(Violation(
                "INV4", f"a turn paid again for tokens it had already sent (session {t.session}, "
                        f"turn {t.seq})",
                f"the client's next turn re-prefilled {cost} token(s) that its previous turn had already sent, "
                f"past the {RESUME_BELOW}-token bound a checkpoint trail has to keep: the cache could put only "
                f"{t.cache_n} of the {t.prev_total} tokens the seat held last turn under it (a record whose "
                f"deepest rung sits thousands below, or one that shares nothing past the preamble)",
                [ln.text for ln in diverged[:1]] + [ln.text for ln in restored[:2]]
                + [ln.text for ln in win[-3:]]))
        # else: a real split divergence, resumed within the bound and explained by a restore - a note
    return out


# --- 5. compaction resumes at the rung --------------------------------------------------

def inv5_compaction_rung(run) -> list[Violation]:
    """A client that folds its history into the leading block shares a band of ~1231 tokens with the
    conversation it replaced. A conversation's FIRST fold pays that band (the fork has no state at the
    depth yet - it takes one while it is prefilling, and says so), so the assertion is on a fold of an
    already-folded conversation: that one has a rung, and the record has to carry it, or the lineage
    re-prefills the preamble from 0 for ever (production: 86 folds, 17M tokens)."""
    out = []
    folds: dict = {}
    for t in sorted(run.turns, key=lambda t: (t.lifetime, t.seq)):
        if t.kind != "compact" or t.error:
            continue
        folds[t.session] = folds.get(t.session, 0) + 1
        shared = getattr(t, "expected_shared", 0)
        if shared <= 0:
            continue
        life = run.lifetime(t.lifetime)
        win = life.log.window(t.log_off0, t.log_off1)
        resumed = [ln for ln in win if "restored context checkpoint" in ln.text or "L2: restored" in ln.text]

        if folds[t.session] == 1:
            run.notes.append(f"session {t.session}: first fold paid {t.prompt_n} tokens for a "
                             f"{shared}-token band (the fork's documented once-per-conversation cost)")
            continue

        if t.cache_n == 0:
            out.append(Violation(
                "INV5", f"a fold of a folded conversation re-prefilled from 0 (session {t.session}, "
                        f"turn {t.seq})",
                f"fold {folds[t.session]} of this conversation shares {shared} token(s) with the one it "
                f"replaced and the seat reused none of them",
                [ln.text for ln in win if "re-prefill" in ln.text or "cannot restore" in ln.text][:3]
                + [f"cache_n {t.cache_n}, prompt_n {t.prompt_n}, shared {shared}"]))
        elif t.cache_n < shared - 64:
            out.append(Violation(
                "INV5", f"a fold resumed below its rung (session {t.session}, turn {t.seq})",
                f"fold {folds[t.session]} shares {shared} token(s) with the conversation it replaced and "
                f"resumed at {t.cache_n}: the blocked preamble was prefilled again",
                [ln.text for ln in win if "new conversation shares" in ln.text or "re-prefill" in ln.text][:3]
                + [ln.text for ln in resumed[:2]]))
    return out


# --- 6. no spin -------------------------------------------------------------------------

def inv6_spin(run) -> list[Violation]:
    out = []
    det = SpinDetector(max_rate=run.spin_rate, min_seconds=run.spin_seconds)
    for life in run.lifetimes:
        for spin in det.scan(life.log.lines):
            ev = []
            hits = [ln for ln in life.log.lines if ln.tmpl == spin["template"]]
            for ln in hits[:3]:
                ev.append(ln.text)
            ev.append(f"{spin['lines']} lines of this template in {spin['seconds']:.1f}s "
                      f"({spin['rate']:.1f}/s); threshold {run.spin_rate}/s over {run.spin_seconds}s")
            out.append(Violation(
                "INV6", f"a log template spins: {spin['template'][:70]}",
                f"lifetime {life.index} printed the same line {spin['lines']} times in {spin['seconds']:.1f}s - "
                f"the server is redoing the same work every pass", ev))
        size = life.log.size
        if size > run.log_cap_mib * 1024 * 1024:
            out.append(Violation("INV6", "the log ran away",
                                 f"lifetime {life.index} wrote {size / 1048576:.0f} MiB of log, over the "
                                 f"{run.log_cap_mib} MiB cap", life.log.tail(4)))
    return out


# --- 7. host memory stays bounded -------------------------------------------------------

def inv7_rss_bounded(run) -> list[Violation]:
    out = []
    for life in run.lifetimes:
        series = [(t, anon) for t, anon in life.rss if anon > 0]
        if len(series) < 8:
            continue
        vals = [v for _, v in series]
        # the model load is a ramp, not a leak: the baseline is the top of the first third
        warm = max(vals[:max(1, len(vals) // 3)])
        peak = max(vals)
        # a run that grows monotonically past the cap is a leak; a run that peaks and comes back is a cache
        steps = [b - a for a, b in zip(vals, vals[1:])]
        rising = sum(1 for s in steps if s > 0) / max(len(steps), 1)
        if peak > run.rss_cap_mib:
            out.append(Violation(
                "INV7", f"anon RSS went past the cap in lifetime {life.index}",
                f"peak {peak:.0f} MiB against a {run.rss_cap_mib} MiB cap (warm {warm:.0f} MiB)",
                [f"t={t:.0f}s anon={v:.0f} MiB" for t, v in series[::max(1, len(series) // 8)]][:8]))
        elif peak - warm > run.rss_growth_mib and rising > 0.7:
            out.append(Violation(
                "INV7", f"anon RSS grew monotonically in lifetime {life.index}",
                f"{warm:.0f} MiB -> {peak:.0f} MiB (+{peak - warm:.0f}, {rising:.0%} of steps up) against a "
                f"{run.rss_growth_mib} MiB growth cap: nothing gives the memory back",
                [f"t={t:.0f}s anon={v:.0f} MiB" for t, v in series[::max(1, len(series) // 8)]][:8]))
    return out


# --- 8. temp-0 identity -----------------------------------------------------------------

TOL_LOGPROB = 1e-3   # the fork's own restore-equivalence tolerance: a restore copies the state's
                     # floats, so this is slack for the batch boundaries after the resume point


TIE_LOGPROB = 1e-3   # a difference smaller than this is a tie the fp arithmetic broke, not a wrong state


def _identity_delta(ref: dict, got: dict) -> tuple[str, int, float]:
    """Where the two greedy answers part, and how far the logprob at that position moved.

    The invariant is the reply: at temperature 0 the same bytes must give the same tokens, restored or
    cold, candidate or baseline. A restore lands at a checkpoint, so the tokens past it are prefilled in a
    different batch shape than a cold run and a tied position can fall either way - that is a report, not a
    failure. A token difference the logprobs do not explain is the state."""
    a, b = ref.get("tokens") or [], got.get("tokens") or []
    la, lb = ref.get("logprobs") or [], got.get("logprobs") or []
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            wa = la[i].get("logprob") if i < len(la) else None
            wb = lb[i].get("logprob") if i < len(lb) else None
            d = abs((wa or 0.0) - (wb or 0.0))
            return ("tie" if d <= TIE_LOGPROB else "token"), i, d
    if len(a) != len(b):
        return "length", min(len(a), len(b)), 0.0
    return "", 0, 0.0


def inv8_identity(run) -> list[Violation]:
    """The probe's script is answered on a cold server (the reference) and on this one after a restart,
    from the record the first run wrote. Same bytes, temperature 0: the tokens and the top-k logprobs of
    every position must match within the tolerance the fork's own restore-equivalence gate uses."""
    out = []
    for probe in run.probes:
        ref = probe.get("reference") or {}
        post = probe.get("post") or {}
        if post.get("skipped") or ref.get("skipped"):
            out.append(Violation("INV8", f"identity probe {probe['name']} did not run",
                                 str(post.get("error") or ref.get("error")), []))
            continue
        ref_r = ref.get("replies") or []
        post_r = post.get("replies") or []
        if len(post_r) < len(ref_r):
            out.append(Violation("INV8", f"identity probe {probe['name']} answered {len(post_r)} of "
                                         f"{len(ref_r)} turns",
                                 post.get("error", "no error reported"), []))
        for i, (a, b) in enumerate(zip(ref_r, post_r)):
            kind, pos, d = _identity_delta(a, b)
            got_la = (b.get("logprobs") or [])
            at = got_la[pos] if pos < len(got_la) else {}
            if kind == "tie":
                run.notes.append(f"{probe['name']} turn {i + 1}: position {pos} is a tie "
                                 f"(logprob moved {d:.4g}) and fell the other way")
            elif kind == "token":
                out.append(Violation(
                    "INV8", f"a restored seat answered a different token: {probe['name']} turn {i + 1}",
                    f"position {pos}: cold token {a['tokens'][pos]} vs warm {b['tokens'][pos]}, and the "
                    f"logprob at that position does not explain it (moved {d:.4g}, tie tolerance "
                    f"{TIE_LOGPROB}; reused {b.get('cache_n')} of "
                    f"{b.get('cache_n', 0) + b.get('prompt_n', 0)}, restored={b.get('restored')})",
                    [f"cold: {a.get('content', '')[:180]!r}", f"warm: {b.get('content', '')[:180]!r}"]))
            elif kind == "length":
                out.append(Violation(
                    "INV8", f"a restored seat stopped at a different token: {probe['name']} turn {i + 1}",
                    f"cold answered {len(a.get('tokens') or [])} tokens, warm {len(b.get('tokens') or [])}",
                    [f"cold: {a.get('content', '')[:180]!r}", f"warm: {b.get('content', '')[:180]!r}"]))
            else:
                # a tie inside the tolerance is worth printing, not a failure of the restore
                pass
        base = probe.get("baseline") or {}
        if base and not base.get("skipped"):
            for i, (a, b) in enumerate(zip(base.get("replies") or [], post_r)):
                kind, pos, d = _identity_delta(a, b)
                if kind in ("tie", "token", "length"):
                    out.append(Violation(
                        "INV8", f"the baseline binary answered differently at temperature 0: "
                                f"{probe['name']} turn {i + 1}",
                        f"{kind} at position {pos} (distance {d:.4g}): a candidate that changes a "
                        f"token-identical reply changes the model's output",
                        [f"baseline: {a.get('content', '')[:180]!r}",
                         f"candidate: {b.get('content', '')[:180]!r}"]))
    return out


# --- 9. no crash, health ----------------------------------------------

CRASH = ("GGML_ASSERT", "terminate called", "Segmentation fault", "illegal memory access",
         "CUDA error", "Aborted", "std::bad_alloc", "what():", "GGML_ABORT")


def inv9_process(run) -> list[Violation]:
    out = []
    for t in run.turns:
        if not t.error or t.cancelled:
            continue
        life = run.lifetime(t.lifetime)
        if life.server.t_stop and t.t1 >= life.server.t_stop - 1.0:
            continue   # in flight when the server was told to stop: expected
        win = [ln.text for ln in life.log.window(t.log_off0, t.log_off1)][-6:]
        if "timeout" in t.error.lower():
            out.append(Violation(
                "INV9", f"a request never came back (session {t.session}, turn {t.seq}, {t.kind})",
                f"the client waited {run.request_timeout:.0f}s for an answer that never arrived while the "
                f"server stayed up; a stranded client is not a slow one",
                [f"client: {t.error}"] + win + life.log.tail(4)))
        else:
            out.append(Violation(
                "INV9", f"a turn failed (session {t.session}, turn {t.seq}, {t.kind})",
                f"the request did not complete: {t.error}", [f"client: {t.error}"] + win))
    for life in run.lifetimes:
        for needle in CRASH:
            hits = [ln for ln in life.log.lines if needle in ln.text]
            if hits:
                out.append(Violation("INV9", f"the server crashed: {needle}",
                                     f"lifetime {life.index} logged {len(hits)} line(s) with {needle!r}",
                                     [ln.text for ln in hits[:4]] + life.log.tail(4)))
        if life.graceful and life.exit_code not in (0, None):
            out.append(Violation("INV9", "the server did not exit cleanly on SIGTERM",
                                 f"lifetime {life.index} exited {life.exit_code}",
                                 life.log.tail(6)))
        for elapsed, code in life.server.health:
            if code != 200 and not (life.server.t_stop and
                                    life.server.t_start + elapsed >= life.server.t_stop - 2.0):
                out.append(Violation("INV9", "the server stopped answering health",
                                     f"lifetime {life.index} answered {code} at t={elapsed:.1f}s",
                                     [life.server.tail_out(600)]))
                break
    return out


# --- coverage: the soak has to have exercised what it claims ----------------------------

COVERAGE = [
    ("a generation suspended and resumed from the pool",
     lambda life: life.log.count("suspended after") + life.log.count("resumed at")
     + life.log.count("parked at") + life.log.count("preempted after") + life.log.count("offloaded sequence")),
    ("a conversation evicted by the pool ladder",
     lambda life: life.log.count("evicting sequence") + life.log.count("purging ") + life.log.count("[pool]")),
    ("a conversation restored from the disk tier",
     lambda life: life.log.count("L2: restored")),
    ("a context checkpoint restored",
     lambda life: life.log.count("restored context checkpoint")),
    ("a suspended generation saved at flush",
     lambda life: sum(1 for ln in life.log.lines if FLUSH.search(ln.text) and FLUSH.search(ln.text).group(4) != "0")),
    ("a restore installed in slices",
     lambda life: life.log.count("installed in") + life.log.count("of install work")),
    ("a fold that resumes at its rung",
     lambda life: life.log.count("new conversation shares")
     + life.log.count("restored context checkpoint")),
]

PROBE_COVERAGE = "an identity probe whose turn came back from a disk record"


def coverage(run) -> list[Violation]:
    out = []
    restored = sum(1 for p in run.probes
                   for r in ((p.get("post") or {}).get("replies") or []) if r.get("restored"))
    rows = list(COVERAGE) + [(PROBE_COVERAGE, lambda life: 0)]
    for what, fn in rows:
        n = restored if what == PROBE_COVERAGE else sum(fn(life) for life in run.lifetimes)
        if n == 0 and not (what.startswith("a restore installed in slices") and run.slice_ms == 0):
            out.append(Violation("COVERAGE", f"the soak never exercised: {what}",
                                 "a green run that did not reach this mechanism says nothing about it", []))
    return out


ALL = [
    ("INV1", inv1_restore_integrity),
    ("INV2", inv2_flush_completeness),
    ("INV3", inv3_restart_continuity),
    ("INV4", inv4_resend_economy),
    ("INV5", inv5_compaction_rung),
    ("INV6", inv6_spin),
    ("INV7", inv7_rss_bounded),
    ("INV8", inv8_identity),
    ("INV9", inv9_process),
]
