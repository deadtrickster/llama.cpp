#!/usr/bin/env python3
"""agent soak: production-shaped agent traffic against a candidate llama-server, failing on
invariant violations read from the server's own log.

    python3 soak.py --binary <llama-server> [--model ...] [--arms 0,5] [--minutes 6]

Exit status is 0 only when every invariant held and the run actually exercised the mechanisms
it asserts (see invariants.py, `coverage`). Every violation is printed with the log lines and
the client-side numbers behind it.

The phases are the traffic model of traffic.py: first contact, growth by tool results, long prose
replies re-sent by the client, compaction (a summary into the leading block), a cancel and immediate
re-send of a long prefill, pool pressure, a SIGTERM and a restart over the same cache dir, more turns,
a second compaction, the identity probe, the raw-spelling leg (the respell path), then a quiet window
and a long generation that leave covered entries idle under a busy pass loop - and a SIGTERM with those
generations still on their seats, so the flush has a suspended one to save.
"""

import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field

import invariants
from logwatch import LogFile
from server import Server
from traffic import (PROBE_SYSTEM, RAWS_REPLY, TASKS, TOOLS, Client, Session, find_split,
                     tool_response)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "/build/tmp/mtp-round/models/Qwen3.5-4B-MTP-Q4_K_M.gguf"
DEFAULT_TEMPLATE = "/build/models/POCKET-Darwin-180B/chat_template.lab2x1.jinja"


# ---------------------------------------------------------------------------------------------
# the run's record
# ---------------------------------------------------------------------------------------------

@dataclass
class Lifetime:
    index: int
    server: Server
    log: LogFile
    graceful: bool = True
    exit_code: int | None = None
    rss: list = field(default_factory=list)      # (elapsed seconds, anon MiB)


class Run:
    def __init__(self, arm: str, binary: str, model: str, flags: list, slice_ms: int, workdir: str,
                 spin_rate: float, spin_seconds: float, log_cap_mib: int, rss_cap_mib: int,
                 rss_growth_mib: int, request_timeout: float, preamble_tokens: int = 0):
        self.arm = arm
        self.binary = binary
        self.model = model
        self.flags = flags
        self.slice_ms = slice_ms
        self.workdir = workdir
        self.spin_rate = spin_rate
        self.spin_seconds = spin_seconds
        self.log_cap_mib = log_cap_mib
        self.rss_cap_mib = rss_cap_mib
        self.rss_growth_mib = rss_growth_mib
        self.request_timeout = request_timeout
        self.preamble_tokens = preamble_tokens
        self.lifetimes: list[Lifetime] = []
        self.turns: list = []
        self.sessions: list[Session] = []
        self.probes: list[dict] = []
        self.notes: list[str] = []
        self._lock = threading.Lock()

    def add(self, turn) -> None:
        with self._lock:
            self.turns.append(turn)

    def lifetime(self, i: int) -> Lifetime:
        return self.lifetimes[i]

    def by_session(self) -> dict:
        out: dict[int, list] = {}
        for t in self.turns:
            out.setdefault(t.session, []).append(t)
        for v in out.values():
            v.sort(key=lambda t: (t.lifetime, t.seq))
        return out

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"  . {text}", flush=True)


# ---------------------------------------------------------------------------------------------
# flags
# ---------------------------------------------------------------------------------------------

def build_flags(o, cache_ram_mib: int) -> list:
    f = [
        "-c", str(o.ctx), "--parallel", str(o.parallel), "--pool-static", "--kv-unified",
        "-ngl", "99", "-t", "4", "--no-ui", "--jinja",
        "--chat-template-file", o.template,
        "--cache-ram", str(cache_ram_mib), "--cache-disk", str(o.cache_disk),
        "--slot-save-path", "{cache}",
        # production-like knobs, the ones the gate is about
        "--cache-hold-tip", "--cache-respell", "--pool-restore-evict",
        "--prefill-fair", "--prefill-priority",
        "--cache-state-dtype", "bf16",
        # the cache tier: a record at a turn's end, on demand, with checkpoints on a coarse grid
        "--cache-wt-tokens", "0", "--cache-write-at-reply-end", "on",
        "--cache-idle-write-seconds", str(o.idle_write_seconds),
        "--cache-group-tokens", "64", "--checkpoint-grid", str(o.grid),
        "--ctx-checkpoints", str(o.ctx_checkpoints), "--cache-ckpt-tokens", "512",
        "--cache-spill-checkpoint-mib", str(o.spill_ckpt_mib),
        "--restore-install-slice-ms", "{slice}",
        "-n", "256", "--temp", "0", "--top-k", "1", "--seed", "42",
        "-lv", str(o.log_level),
    ]
    # a fix's own knob, straight through: the gate is the same and the binary differs
    return f + list(o.server_flag)


# ---------------------------------------------------------------------------------------------
# the phases
# ---------------------------------------------------------------------------------------------

class Soak:
    def __init__(self, o, arm: str, slice_ms: int):
        self.o = o
        self.arm = arm
        self.slice_ms = slice_ms
        self.workdir = os.path.join(o.workdir, arm)
        os.makedirs(self.workdir, exist_ok=True)
        cache = os.path.join(self.workdir, "cache")
        os.makedirs(cache, exist_ok=True)
        # the RAM tier is sized per lifetime: a 1/5-scale tier cannot be both generous enough to keep
        # conversations resident (what a spin needs) and tight enough for the flush to refuse a suspended
        # generation's state (what the shutdown invariant needs). Lifetime 0 is the generous one, the
        # restart's lifetime is the tight one, and both are the same knob a deployment sets.
        self.cache_dir = cache
        self.flags = self.make_flags(o.cache_ram)
        if not o.rss_growth_mib:
            o.rss_growth_mib = max(o.cache_ram, o.cache_ram_tight) + 1536
        self.run = Run(arm, o.binary, o.model, self.flags, slice_ms, self.workdir,
                       o.spin_rate, o.spin_seconds, o.log_cap_mib, o.rss_cap_mib, o.rss_growth_mib,
                       o.request_timeout)
        self.server: Server | None = None
        self.lifetime = 0
        self.sessions = [Session(i, TASKS[i % len(TASKS)]) for i in range(o.sessions)]
        self.clients: dict[int, Client] = {}
        self.rss_thread = None
        self.rss_stop = threading.Event()
        self.cur_samples: list = []
        self.pending: list = []

    def make_flags(self, cache_ram_mib: int) -> list:
        return [x.replace("{cache}", self.cache_dir).replace("{slice}", str(self.slice_ms))
                for x in build_flags(self.o, cache_ram_mib)]

    # --- server lifetime -------------------------------------------------

    def start(self, name: str, cache_ram_mib: int | None = None) -> None:
        if cache_ram_mib is not None:
            self.flags = self.make_flags(cache_ram_mib)
        srv = Server(self.o.binary, self.o.model, self.flags, self.workdir, name, device=self.o.device)
        srv.start(timeout=self.o.start_timeout)
        self.server = srv
        self.run.note(f"{name} up on port {srv.port} in {srv.startup_seconds:.1f}s")
        for s in self.sessions:
            self.clients[s.sid] = Client(srv, s.sid, s.key, timeout=self.o.request_timeout)
        self.rss_stop.clear()
        self.cur_samples = []
        self.rss_thread = threading.Thread(target=self._sample, args=(srv,), daemon=True)
        self.rss_thread.start()

    def _sample(self, srv: Server) -> None:
        while not self.rss_stop.is_set():
            srv.poll_health()
            r = srv.rss_mib()
            if r:
                self.cur_samples.append((time.time() - srv.t_start, r[1]))
            self.rss_stop.wait(self.o.sample_seconds)

    def stop(self, graceful: bool = True) -> None:
        assert self.server is not None
        # health is sampled right before the signal, so a stop that never answers is on the record
        self.server.poll_health()
        # the signal goes first: joining the sampler can take seconds, and a generation the flush is
        # supposed to find suspended must still be suspended when the flush runs
        self.server.stop() if graceful else self.server.kill()
        self.rss_stop.set()
        if self.rss_thread:
            self.rss_thread.join(timeout=10)
        code = self.server.exit_code
        life = Lifetime(self.lifetime, self.server, LogFile(self.server.log_path),
                        graceful=graceful, exit_code=code, rss=list(self.cur_samples))
        self.run.lifetimes.append(life)
        self.run.note(f"{self.server.name} stopped (exit {code}, "
                      f"{life.log.size / 1048576:.1f} MiB of log, {len(life.log.lines)} lines)")

    def next_lifetime(self) -> None:
        self.lifetime += 1

    # --- one turn ---------------------------------------------------------

    def turn(self, s: Session, kind: str, n_predict: int = 256, user: str | None = None,
             cancel_after: float | None = None) -> object:
        cl = self.clients[s.sid]
        if user is not None:
            s.history.append({"role": "user", "content": user})
        t = cl.chat(s.messages(), TOOLS, kind, self.lifetime, s.last, n_predict=n_predict,
                    cancel_after=cancel_after)
        self.run.add(t)
        if t.error:
            if user is not None:
                s.history.pop()   # the turn never happened: leaving it would grow every later prompt
            self.run.note(f"session {s.sid} {kind}: {t.error}")
        elif not t.cancelled:
            s.append_reply(t)
            s.last = t
            s.turns += 1
        return t

    def held(self, s: Session) -> int:
        """how many tokens the session's conversation holds now, as the last turn left it"""
        return (s.last.new_total + s.last.predicted_n) if s.last else 0

    def compact_and_turn(self, s: Session, kind: str, n_predict: int, payload: int) -> None:
        """a client whose conversation is approaching the seat's context folds it into the leading block
        and carries on: the alternative is a 400, which measures the harness and not the server"""
        cl = self.clients[s.sid]
        before = s.messages()
        s.compact()
        after = s.messages()
        try:
            a = cl.tokenize(cl.apply_template(before, TOOLS), add_special=True)
            b = cl.tokenize(cl.apply_template(after, TOOLS), add_special=True)
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
        except Exception:
            n = 0
        t = self.turn(s, "compact", n_predict=n_predict, user=tool_response(s.sid + 5, payload))
        t.expected_shared = n
        return t

    def grow_turn(self, s: Session, kind: str, n_predict: int, payload: int, keep: float = 0.7) -> None:
        if self.held(s) > int(self.o.ctx * keep):
            return self.compact_and_turn(s, kind, n_predict, payload)
        return self.turn(s, kind, n_predict=n_predict, user=tool_response(s.sid + 5, payload))

    def parallel(self, sessions, fn) -> list:
        """one turn per session, together, with a deadline: a gate that can hang is not a gate"""
        pool = ThreadPoolExecutor(max_workers=len(sessions))
        futs = [pool.submit(fn, s) for s in sessions]
        out, done = [], set()
        try:
            for f in as_completed(futs, timeout=self.o.phase_deadline):
                out.append(f.result())
                done.add(f)
        except FuturesTimeout:
            stuck = [f"{sessions[i].sid}" for i, f in enumerate(futs) if f not in done]
            self.run.note(f"phase deadline {self.o.phase_deadline:.0f}s: session(s) {','.join(stuck)} "
                          f"had not answered")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return out

    def spawn(self, sessions, fn) -> None:
        """start turns that are still in flight when the harness does something else - the final
        SIGTERM must arrive with a generation on a seat, not after every reply landed"""
        def wrap(s):
            try:
                fn(s)
            except Exception as err:  # a request killed by the SIGTERM is expected here
                self.run.note(f"session {s.sid} in flight at shutdown: {type(err).__name__}")
        for s in sessions:
            th = threading.Thread(target=wrap, args=(s,), daemon=True)
            th.start()
            self.pending.append(th)

    def join_pending(self, timeout: float = 120) -> None:
        for th in self.pending:
            th.join(timeout=timeout)
        self.pending = []

    # --- the phases -------------------------------------------------------

    def phase_first(self) -> None:
        def one(s):
            return self.turn(s, "first", n_predict=192, user=s.user_turn(0) + " Start by reading it.")
        self.parallel(self.sessions, one)

    def phase_grow(self, rounds: int) -> None:
        for r in range(rounds):
            def one(s, r=r):
                return self.grow_turn(s, "tool", 256, 500 + 90 * r)
            self.parallel(self.sessions, one)

    def phase_prose(self) -> None:
        def one(s):
            return self.turn(s, "prose", n_predict=320,
                             user="In one dense paragraph, explain what the last tool result means "
                                  "and which line of the code it came from.")
        self.parallel(self.sessions, one)

    def phase_compact(self, which: list[int]) -> None:
        def one(s):
            if s.sid not in which:
                return self.turn(s, "tool", n_predict=192, user=tool_response(s.sid, 400))
            cl = self.clients[s.sid]
            before = s.messages()
            s.compact()
            after = s.messages()
            try:
                a = cl.tokenize(cl.apply_template(before, TOOLS), add_special=True)
                b = cl.tokenize(cl.apply_template(after, TOOLS), add_special=True)
                n = 0
                for x, y in zip(a, b):
                    if x != y:
                        break
                    n += 1
            except Exception:
                n = 0
            t = self.turn(s, "compact", n_predict=192)
            t.expected_shared = n
            return t
        self.parallel(self.sessions, one)

    def phase_cancel(self) -> None:
        def one(s):
            big = tool_response(7, 2200)
            cl = self.clients[s.sid]
            s.history.append({"role": "user", "content": big})
            t = cl.chat(s.messages(), TOOLS, "cancel", self.lifetime, s.last, n_predict=256,
                        cancel_after=self.o.cancel_after)
            self.run.add(t)
            time.sleep(0.15)
            # the client resends at once: the prompt the server was mid-way through
            t2 = cl.chat(s.messages(), TOOLS, "resend", self.lifetime, s.last, n_predict=192)
            self.run.add(t2)
            if not t2.error:
                s.append_reply(t2)
                s.last = t2
                s.turns += 1
            return t2
        self.parallel(self.sessions[:max(2, len(self.sessions) // 2)], one)

    def phase_pressure(self, big: int = 2400, n_predict: int = 480) -> None:
        """every session asks at once, half of them for a long generation: the pool has to suspend,
        offload, evict and restore to answer any of them."""
        def one(s):
            long_gen = (s.sid % 2 == 0)
            return self.grow_turn(s, "pressure", n_predict if long_gen else 96, big, keep=0.6)
        self.parallel(self.sessions, one)

    def phase_idle_spin(self) -> None:
        """The covered-entry spin needs three things at once: a conversation whose record the disk already
        holds, an entry the tier keeps resident, and a server busy enough to run a pass. So: a few turns to
        leave covered entries behind, a quiet window longer than --cache-idle-write-seconds, then long
        generations that keep the pass loop busy while those entries sit idle and covered."""
        def one(s):
            return self.grow_turn(s, "grow", 64, 300)
        self.parallel(self.sessions, one)
        self.run.note(f"idle window: {self.o.idle_write_seconds + 4}s with no traffic")
        time.sleep(self.o.idle_write_seconds + 4)
        self.spawn(self.sessions, lambda s: self.grow_turn(
            s, "pressure", self.o.spin_generation, 900, keep=0.55))

    def phase_rawspell(self) -> None:
        """The raw-spelling leg: a client that manages its own tokens sends the model's own stream once
        (ids, with one token split the way a sampler splits it), then re-renders the same bytes as text.

        The prompt is written here rather than through the template, so the leg is byte-exact and does not
        depend on what the template does with an assistant message whose content is a tool call. It ends with
        the reply and its end marker, which is what a record holds, so the run a respell would take crosses
        `<|im_end|>` - the refusal this leg exists for. The fork's own respell test has the same shape."""
        cl = self.clients[0]
        try:
            head = ("<|im_start|>system\nYou write code into a source tree.<|im_end|>\n"
                    "<|im_start|>user\nWrite the reader into the pack store module.<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            tail = ("<|im_start|>user\nNow add a test for the reader.<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            full = head + RAWS_REPLY + "<|im_end|>\n"
            base = cl.tokenize(full, add_special=True, parse_special=True)
            reply_ids = cl.tokenize(RAWS_REPLY, add_special=False, parse_special=True)
            at = len(base) - 1 - base[::-1].index(reply_ids[0]) if reply_ids and reply_ids[0] in base else -1
            if at < 0:
                self.run.note("rawspell: the reply's first token is not in the prompt")
                return
            found = find_split(cl, base, at + 2, min(at + len(reply_ids), at + 60))
            if found is None:
                found = find_split(cl, base, at + 60, min(at + len(reply_ids), at + 220))
            if found is None:
                self.run.note("rawspell: this vocabulary spells the reply with no token a cut re-spells")
                return
            i, halves = found
            raw = base[:i] + halves + base[i + 1:]

            first = cl.complete(raw, 2, "rawspell", self.lifetime, None)
            self.run.add(first)
            off0 = self.server.log_size()
            second = cl.complete(full + tail, 32, "rawspell-render", self.lifetime, first)
            second.log_off0, second.log_off1 = off0, self.server.log_size()
            self.run.add(second)
            self.run.note(f"rawspell: split at {i} of {len(raw)}, {len(base) - i} cached tokens past it; "
                          f"the re-render paid {second.prompt_n - second.new_tail:.0f} it already held")
        except Exception as err:
            self.run.note(f"rawspell leg skipped: {type(err).__name__}: {err}")

    def phase_after_restart(self) -> None:
        def one(s):
            return self.grow_turn(s, "grow", 192, 480)
        self.parallel(self.sessions, one)

    # --- the identity probes ---------------------------------------------

    def probe_turns(self) -> list:
        """a fixed 3-turn conversation: the same bytes on a cold server, on a restored seat, and on
        the baseline binary. Long enough to carry a checkpoint at the grid, so the turn after a restart
        has somewhere below its tip to resume at - a same-prompt replay would be refused by design."""
        return [
            "Read build.rs and say in one sentence what it does.",
            "Now say in one sentence what a pack store is.",
            "And in one sentence, what does a cache record hold?",
        ]

    def probe_script(self, srv: Server, upto: int, n_predict: int = 24) -> dict:
        """run the script's first `upto` turns on `srv`: the prompt is the template's render, and what is
        compared is the greedy tokens with the top-k logprobs at each of them"""
        cl = Client(srv, 99, "soak-probe", timeout=self.o.request_timeout)
        msgs = [{"role": "system", "content": PROBE_SYSTEM}]
        replies = []
        try:
            for u in self.probe_turns()[:upto]:
                msgs = msgs + [{"role": "user", "content": u}]
                prompt = cl.apply_template(msgs, None, add_generation_prompt=True)
                off0 = srv.log_size()
                r = cl.complete_greedy(prompt, n_predict=n_predict)
                off1 = srv.log_size()
                log = LogFile(srv.log_path)
                r["restored"] = any("L2: restored" in ln.text or "restored context checkpoint" in ln.text
                                    for ln in log.window(off0, off1))
                replies.append(r)
                msgs = msgs + [{"role": "assistant", "content": r["content"]}]
        except Exception as err:
            return {"skipped": True, "error": f"{type(err).__name__}: {err}", "replies": replies}
        return {"replies": replies}

    def fresh_probe(self, binary: str, tag: str, upto: int) -> dict:
        """the script on a server of its own with an empty cache: the reference a restore is
        compared against, and (with --baseline-binary) the build the candidate is compared against"""
        d = os.path.join(self.workdir, tag)
        cache = os.path.join(d, "cache")
        os.makedirs(cache, exist_ok=True)
        flags = [x.replace(os.path.join(self.workdir, "cache"), cache) for x in self.flags]
        srv = Server(binary, self.o.model, flags, d, tag, device=self.o.device)
        try:
            srv.start(timeout=self.o.start_timeout)
            return self.probe_script(srv, upto)
        except Exception as err:
            return {"skipped": True, "error": f"{type(err).__name__}: {err}", "replies": []}
        finally:
            srv.stop()
            srv.kill()

    def identity(self, pre: dict) -> None:
        """the third probe turn, asked again after a restart: it must come back from the record the
        first run wrote and answer exactly what a cold seat answered"""
        post = self.probe_script(self.server, 3)
        ref = self.fresh_probe(self.o.binary, "ref", 3)
        entry = {"name": f"{self.arm}/probe", "pre": pre, "post": post, "reference": ref}
        if self.o.baseline_binary:
            entry["baseline"] = self.fresh_probe(self.o.baseline_binary, "baseline", 3)
        self.run.probes.append(entry)

    # --- the whole arm ----------------------------------------------------

    def run_arm(self) -> Run:
        t0 = time.time()
        print(f"\n=== arm {self.arm}: slice {self.slice_ms} ms, port block, cache {self.workdir}/cache",
              flush=True)
        print(f"    {self.o.sessions} sessions, -c {self.o.ctx} --parallel {self.o.parallel}, "
              f"RAM tier {self.o.cache_ram}/{self.o.cache_ram_tight} MiB, disk {self.o.cache_disk} MiB, "
              f"grid {self.o.grid}, growth {self.o.minutes} min, profile {self.o.profile or 'custom'}, "
              f"extra {self.o.server_flag or 'none'}",
              flush=True)
        self.start("l0")
        try:
            cl = self.clients[0]
            self.run.preamble_tokens = self.sessions[0].preamble_tokens(cl)
            self.run.note(f"the leading block is {self.run.preamble_tokens} tokens")
            pre = self.probe_script(self.server, 2)
            self.run.note("the identity probe ran its first two turns: "
                          + ", ".join(f"prompt_n {r['prompt_n']}" for r in pre.get("replies", [])))

            self.phase_first()
            deadline = time.time() + self.o.minutes * 60 * 0.55
            rounds = 0
            while time.time() < deadline and rounds < self.o.max_grow_rounds:
                self.phase_grow(1)
                rounds += 1
            self.run.note(f"{rounds} growth round(s)")

            self.phase_prose()
            self.phase_compact([0, 1, 2])
            self.phase_cancel()
            self.phase_pressure()

            # the restart: SIGTERM, then the same cache dir again
            self.stop(graceful=True)
            self.next_lifetime()
            self.start("l1", cache_ram_mib=self.o.cache_ram_tight)
            self.phase_after_restart()
            self.phase_compact([0, 3, 5])
            self.phase_rawspell()
            self.identity(pre)

            # a covered, idle conversation plus a busy pass loop: the spin window - and the generations
            # it starts are still on the seats at the final SIGTERM, so the flush has a suspended
            # generation to save (or refuse)
            self.phase_idle_spin()
            self.run.note("waiting for a suspended generation before the final SIGTERM")
            want = time.time() + self.o.flush_wait
            seen_suspend = False
            while time.time() < want:
                # a suspension that is still in force: the last word on the subject is an offload, not a
                # resume. The flush only counts a sequence that is offloaded when it runs.
                log = LogFile(self.server.log_path)
                marks = [ln.text for ln in log.lines
                         if "offloaded sequence" in ln.text or "resumed at" in ln.text
                         or "resumed prefill at" in ln.text or "parked at" in ln.text
                         or "purging slot" in ln.text or "evicting sequence" in ln.text]
                if marks and ("offloaded sequence" in marks[-1] or "suspended after" in marks[-1]):
                    seen_suspend = True
                    break
                time.sleep(1.0)
            self.run.note("a generation is suspended at the final SIGTERM" if seen_suspend
                          else "no generation was suspended before the final SIGTERM")
            self.stop(graceful=True)
            self.join_pending(timeout=60)
        except Exception:
            traceback.print_exc()
            if self.server is not None and self.server.alive():
                self.server.kill()
                self.run.note("KILLED the server after a harness exception")
            raise
        self.run.note(f"arm took {time.time() - t0:.0f}s")
        return self.run


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------

# the shapes a device needs: a CPU build cannot prefills as fast, so the same pressure at the pool's wall
# is reached with fewer sessions, a smaller pool and a shorter growth budget
PROFILES = {
    "gpu": {},
    "cpu": {"sessions": 3, "ctx": 8192, "minutes": 1.0, "spin_generation": 1200, "flush_wait": 60,
            "request_timeout": 600, "phase_deadline": 900, "arms": "5"},
    "quick": {"arms": "5", "minutes": 1.5},
    "quick": {"arms": "5", "minutes": 1.5},
}


def hottest(log, n: int = 5) -> list:
    """the templates the server printed fastest, so a reader can see what a busy pass looks like even
    when nothing crossed the spin threshold"""
    from logwatch import is_pass_rate
    by: dict = {}
    for ln in log.lines:
        if ln.stamp < 0 or is_pass_rate(ln.tmpl):
            continue
        by.setdefault(ln.tmpl, []).append(ln.stamp)
    rows = []
    for tmpl, stamps in by.items():
        span = max(stamps) - min(stamps)
        rows.append((tmpl, len(stamps), span, len(stamps) / span if span > 0 else float(len(stamps))))
    rows.sort(key=lambda r: -r[3])
    return rows[:n]


TITLES = {
    "INV1": "no restore failed",
    "INV2": "the flush saved every sequence",
    "INV3": "a restarted session came back whole",
    "INV4": "a re-sent reply paid only its tail",
    "INV5": "a fold resumed at its rung",
    "INV6": "no log template spins",
    "INV7": "host RSS stayed bounded",
    "INV8": "temp-0 replies are identical",
    "INV9": "no crash, health, a clean stop, no stranded client",
}


def report(run: Run, violations: list, covered: list, verdicts: list) -> None:
    print(f"\n=== {run.arm}: {len(run.turns)} turns, {len(run.lifetimes)} lifetime(s), "
          f"{sum(l.log.size for l in run.lifetimes) / 1048576:.1f} MiB of log")
    ok = [t for t in run.turns if not t.error]
    print(f"    turns ok {len(ok)}/{len(run.turns)}, cancelled {sum(1 for t in run.turns if t.cancelled)}, "
          f"max prompt_n {max((t.prompt_n for t in ok), default=0)}, "
          f"max cache_n {max((t.cache_n for t in ok), default=0)}")
    for life in run.lifetimes:
        fl = [ln.text for ln in life.log.lines if "flush: " in ln.text and "sequence(s)" in ln.text]
        print(f"    lifetime {life.index}: {len(life.log.lines)} lines, exit {life.exit_code}")
        for f in fl[-1:]:
            print(f"      {f}")
    for n in run.notes:
        print(f"    . {n}")
    print(f"\n=== invariants on {run.arm}")
    for name, got in verdicts:
        mark = "ok " if not got else "FIRED"
        print(f"    {mark} {name:5s} {TITLES.get(name, ''):52s} "
              f"{'' if not got else str(len(got)) + ' violation(s)'}")
    print("\n=== busiest log templates (rate over each lifetime, pass heartbeat excluded)")
    for life in run.lifetimes:
        hot = hottest(life.log, 5)
        for tmpl, n, span, rate in hot:
            print(f"    L{life.index} {rate:6.1f}/s {n:6d} in {span:5.0f}s  {tmpl[:90]}")
    print(f"\n=== coverage ({len(covered)} checked)")
    for what, n in covered:
        print(f"    {'ok ' if n else 'MISSING'} {n:6d}  {what}")
    if violations:
        print(f"\n=== {len(violations)} VIOLATION(S) on {run.arm}")
        for v in violations:
            print(str(v))
    else:
        print(f"\n=== no violation on {run.arm}")


def coverage_rows(run: Run) -> list:
    rows = []
    restored = sum(1 for p in run.probes
                   for r in ((p.get("post") or {}).get("replies") or []) if r.get("restored"))
    for what, fn in list(invariants.COVERAGE) + [(invariants.PROBE_COVERAGE, None)]:
        n = restored if fn is None else sum(fn(life) for life in run.lifetimes)
        if what.startswith("a restore installed in slices") and run.slice_ms == 0:
            continue
        rows.append((what, n))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="production-shaped agent soak for llama-server")
    ap.add_argument("--binary", required=True, help="llama-server to gate")
    ap.add_argument("--baseline-binary", default=None,
                    help="a second build: temp-0 replies must be identical to it (INV8)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--template", default=DEFAULT_TEMPLATE)
    ap.add_argument("--workdir", default="/build/tmp/soak")
    ap.add_argument("--arms", default="0,5", help="comma-separated --restore-install-slice-ms values")
    ap.add_argument("--minutes", type=float, default=2.5, help="growth budget per arm")
    ap.add_argument("--max-grow-rounds", type=int, default=40)
    ap.add_argument("--sessions", type=int, default=6)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--cache-ram", type=int, default=1024,
                    help="the RAM tier of the first lifetime: generous, so conversations stay resident")
    ap.add_argument("--cache-ram-tight", type=int, default=192,
                    help="the RAM tier after the restart: tight, so the shutdown flush has to refuse a "
                         "suspended generation's state (the production loss this gate is for)")
    ap.add_argument("--cache-disk", type=int, default=4096)
    ap.add_argument("--grid", type=int, default=2048, help="--checkpoint-grid")
    ap.add_argument("--ctx-checkpoints", type=int, default=2)
    ap.add_argument("--spill-ckpt-mib", type=int, default=256)
    ap.add_argument("--idle-write-seconds", type=int, default=10,
                    help="--cache-idle-write-seconds: production runs 60 s; a 5-minute arm scales it")
    ap.add_argument("--spin-generation", type=int, default=4000,
                    help="tokens each session generates in the idle/spin window: the pass loop has to run")
    ap.add_argument("--device", default="2")
    ap.add_argument("--log-level", type=int, default=3,
                    help="server -lv: 3 (INFO, production) keeps the log small and still carries every line the "
                         "invariants read; 5 adds the debug reasons (respell refusals) at ~25 MB/min")
    ap.add_argument("--cancel-after", type=float, default=0.4)
    ap.add_argument("--phase-deadline", type=float, default=240,
                    help="how long one phase of concurrent turns may take before the harness moves on")
    ap.add_argument("--request-timeout", type=float, default=180,
                    help="a turn that has not answered in this long is a stranded client, not a slow one")
    ap.add_argument("--flush-wait", type=float, default=60)
    ap.add_argument("--start-timeout", type=float, default=600)
    ap.add_argument("--sample-seconds", type=float, default=2.0)
    ap.add_argument("--spin-rate", type=float, default=5.0)
    ap.add_argument("--spin-seconds", type=float, default=10.0)
    ap.add_argument("--log-cap-mib", type=int, default=512)
    ap.add_argument("--rss-cap-mib", type=int, default=8192,
                    help="the model, the pool and the RAM tier live in anon RSS: give them room, or every "
                         "green run of a real model reads as a leak")
    ap.add_argument("--rss-growth-mib", type=int, default=0,
                    help="default: the RAM tier's own limit plus 1536 MiB - a tier filling up is not a leak")
    ap.add_argument("--allow-coverage-gaps", action="store_true",
                    help="report coverage gaps without failing the gate")
    ap.add_argument("--report", default=None, help="write the verdict as JSON here")
    ap.add_argument("--server-flags-file", default=None,
                    help="a file of extra llama-server flags, one per line (a release's own production "
                         "command line, so nothing is retyped and a flag cannot be lost)")
    ap.add_argument("--server-flag", action="append", default=[],
                    help="an extra llama-server flag for this candidate (repeatable), e.g. "
                         "--server-flag=--cache-respell-control")
    ap.add_argument("--profile", choices=["gpu", "cpu", "quick"], default=None,
                    help="a shape for a slower device, applied to the stems still at their default: "
                         "cpu = fewer sessions, a smaller pool and a shorter arm, because a CPU build "
                         "prefills 5-10x slower and the pressure phases have to still fit")
    o = ap.parse_args()
    if o.server_flags_file:
        with open(o.server_flags_file) as f:
            extra = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
        o.server_flag = extra + list(o.server_flag)
    if o.profile:
        # whatever the caller set on the command line wins; only the untouched knobs move
        for name, val in PROFILES[o.profile].items():
            if getattr(o, name) == ap.get_default(name):
                setattr(o, name, val)

    all_runs, all_viol, all_cov = [], [], []
    for arm in [a.strip() for a in o.arms.split(",") if a.strip()]:
        sod = Soak(o, f"slice{arm}", int(arm))
        run = sod.run_arm()
        viol, verdicts = [], []
        for name, fn in invariants.ALL:
            got = fn(run)
            verdicts.append((name, got))
            viol.extend(got)
        cov = coverage_rows(run)
        if not o.allow_coverage_gaps:
            viol.extend(invariants.coverage(run))
        report(run, viol, cov, verdicts)
        all_runs.append(run)
        all_viol.extend(viol)
        all_cov.append((run.arm, cov))

    if o.report:
        os.makedirs(os.path.dirname(os.path.abspath(o.report)), exist_ok=True)
        with open(o.report, "w") as f:
            json.dump({"violations": [{"inv": v.inv, "title": v.title, "detail": v.detail,
                                       "evidence": v.evidence} for v in all_viol],
                       "coverage": {arm: cov for arm, cov in all_cov},
                       "arms": [r.arm for r in all_runs],
                       "turns": sum(len(r.turns) for r in all_runs)}, f, indent=1)

    if all_viol:
        print(f"\nGATE FAILED: {len(all_viol)} violation(s): "
              + ", ".join(sorted({v.inv for v in all_viol})))
        return 1
    print("\nGATE PASSED: no invariant violated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
