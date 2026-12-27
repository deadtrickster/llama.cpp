"""A fluid, fixed-tick model of one llama-server box replaying a trace's arrivals under a scheduling policy.

Seats, KV cells (darwin: one unified pool; DeepSeek: the seat is the KV), restores, prefill and decode at the
measured rates of the trace (rates.py), parks and suspensions as synchronous copies of the victim's cells. Policies:

  legacy     today's rules: (class, FIFO); DeepSeek --seat-priority parks a batch prefill for an interactive asker
             (fewest parks, then most left, never near done, at most 2); darwin pool ladder parks the largest prefill
             and suspends the largest generation, --slot-resume-after puts a victim back after 30 s, the head waiting
             for cells blocks later arrivals ([hol])
  easy       EASY backfilling: aged / interactive / batch head order, a reservation for the head over seats and
             cells, later arrivals only as SPARE / FINISHES / MOVABLE; parks only when an interactive head's
             reservation lies past its TTFT target; victims by today's order (H2); a victim returns by its own
             reservation, never by a timer
  easy+cost  easy, with each victim chosen by measured cost: write + read of its record and the stall of the write,
             against the head's benefit, with hysteresis; generations are legal victims; R10 minimum quantum
"""

import random

from rates import pct

AGING_S = 120.0  # H9 batch aging bound
TTFT_TARGET_S = 2.0  # interactive reservation target that triggers a park (2.8 event 3)
P_MAX = 2  # parks per request
K_QUANTUM = 4.0  # R10: a resumed job is not a victim before k x its own park + resume cost
HYSTERESIS = 1.3
MOVE_BUDGET_S = 5.0
RESTORE_WAIT_S = 1800.0
PREFILL_MAX_PASSES = 16  # darwin --pool-restore-wait-ms


def _fresh(j):
    import copy

    k = copy.copy(j)
    k.cached = 0
    k.restored = 0
    return k


class JS:
    __slots__ = (
        "j", "phase", "seat", "rem_restore", "pf_left", "pf_total", "gen_left", "gen_done", "cells", "resv",
        "t_seat", "t_first", "t_end", "parks", "t_parked", "parked", "t_resumed", "bf", "bf_head", "pf_noise",
        "dec_noise", "t_noise", "depth0", "stall_cells", "launched", "cell_wait", "cells_rec", "t_lastpass", "t_arr", "t_cellwait", "passed", "t_ready",
    )

    def __init__(self, j):
        self.j = j
        self.phase = "q"
        self.seat = -1
        self.rem_restore = 0.0
        self.pf_total = max(1, j.prompt - j.cached)
        self.pf_left = float(self.pf_total)
        self.gen_left = float(max(1, j.gen))
        self.gen_done = 0.0
        self.cells = 0
        self.resv = 0
        self.t_seat = -1.0
        self.t_first = -1.0
        self.t_end = -1.0
        self.parks = 0
        self.t_parked = -1.0
        self.parked = False
        self.t_resumed = -1e18
        self.bf = None
        self.bf_head = None
        self.pf_noise = 1.0
        self.dec_noise = 1.0
        self.t_noise = -1e18
        self.depth0 = j.cached
        self.stall_cells = False
        self.launched = False
        self.cell_wait = False
        self.cells_rec = 0
        self.t_lastpass = -1e18
        self.t_arr = j.arrival
        self.t_cellwait = 0.0
        self.passed = 0
        self.t_ready = -1.0

    @property
    def depth(self):
        return self.depth0 + (self.pf_total - self.pf_left) + self.gen_done

    @property
    def cls(self):
        return self.j.cls


class Box:
    def __init__(self, kind, seats, pool_cells, slot_cells, bpt, seat_prio=False, hol=False, resume_after_s=30.0,
                 dt=0.1, disk_bps=2.2e9, chunk=4096, prefill_short=0, write_bps=0.0,
                 write_bytes_turn=0.0):
        # darwin: a finished conversation stays resident in the pool until its record is written; one writer at the
        # window's measured write rate, the measured bytes per turn
        self.write_bps = write_bps
        self.serial_restore = False  # measured restore times already carry their queueing
        self.write_bytes_turn = write_bytes_turn
        self.prefill_short = prefill_short
        self.disk_bps = disk_bps
        self.chunk = chunk
        self.kind = kind
        self.seats = seats
        self.pool_cells = pool_cells  # None: per-seat KV, never shared
        self.slot_cells = slot_cells
        self.bpt = bpt
        self.seat_prio = seat_prio
        self.hol = hol
        self.resume_after_s = resume_after_s
        self.dt = dt


class Sim:
    def __init__(self, trace, rates, box, policy, seed=1):
        self.tr = trace
        self.rates = rates
        self.box = box
        self.policy = policy
        self.rng = random.Random(seed)
        rates.rng.seed(seed)
        self.jobs = [JS(j) for j in sorted(trace.jobs, key=lambda j: j.arrival)]
        self.queue = []
        self.seat = [None] * box.seats
        self.t = 0.0
        self.stall_until = 0.0
        self.parks = 0
        self.suspends = 0
        self.overruns = 0
        self.backfills = 0
        self.idle_seat_s = 0.0
        self.busy_s = 0.0
        self.tokens = 0.0
        self.deadlock_s = 0.0
        self.deadlocks = 0
        self._noprog = 0.0
        self.bf_overrun = [0.0, 0.0]  # per class EWMA share
        gens = {0: [], 1: []}
        for j in trace.jobs:
            gens[j.cls].append(j.gen)
        allg = gens[0] + gens[1]
        self.L50 = {c: (pct(gens[c], 50) if len(gens[c]) >= 10 else pct(allg, 50)) for c in (0, 1)}
        self.L90 = {c: (pct(gens[c], 90) if len(gens[c]) >= 10 else pct(allg, 90)) for c in (0, 1)}
        self.restore_rates = [b / s for b, s in trace.restore_samples if s > 0] or [2.2e9]
        # DeepSeek: a restore's time barely follows its size (a fixed install cost dominates), so it is drawn
        # from the measured restore times; parks write at the disk's rate
        self.restore_secs = [s for _, s in trace.restore_samples] or [0.0]
        self.launch_s = trace.launch_samples or [0.0]
        self.pass_holder = None
        self.pass_done = 0.0
        self.res = {}  # conv -> [cells, t_evictable, t_end]
        self.writer_free = 0.0
        self.evictions = 0

    # ------------------------------------------------------------------ costs and predictions
    def io_s(self, tokens):
        if self.box.kind == "ds":
            return tokens * self.box.bpt / self.box.disk_bps
        return tokens * self.box.bpt / self.rng.choice(self.restore_rates)

    def io_mean_s(self, tokens):
        if self.box.kind == "ds":
            return tokens * self.box.bpt / self.box.disk_bps
        rs = sorted(self.restore_rates)
        return tokens * self.box.bpt / rs[len(rs) // 2]

    def resume_s(self, tokens):
        if self.box.kind == "ds":
            return self.rng.choice(self.restore_secs)
        return self.io_s(tokens)

    def resume_mean_s(self, tokens):
        if self.box.kind == "ds":
            return pct(self.restore_secs, 50)
        return self.io_mean_s(tokens)

    def k_dec(self):
        return sum(1 for s in self.seat if s is not None and s.phase == "d")

    def n_active(self):
        return sum(1 for s in self.seat if s is not None)

    def pf_rate_est(self, js):
        if self.box.kind == "ds":
            return self.rates.prefill_tps(self.k_dec(), js.depth) / max(1, self.n_prefill())
        return self.rates.prefill_tps(max(0, self.n_active() - 1), js.depth)

    def n_prefill(self):
        return sum(1 for s in self.seat if s is not None and s.phase == "p")

    def predict_end(self, js, upper=False):
        """seconds from now until js releases its seat and cells"""
        k = max(1, self.k_dec())
        r = js.rem_restore
        if js.pf_left > 0:
            r += js.pf_left / max(1.0, self.pf_rate_est(js))
        L = self.L90[js.cls] if upper else self.L50[js.cls]
        left = max(L - js.gen_done, 0.1 * L if js.gen_done > L else 0.0)
        r += left / max(0.5, self.rates.decode_tps(k, self.n_prefill() > 0))
        return r

    # ------------------------------------------------------------------ cells
    def cells_used(self):
        if self.box.pool_cells is None:
            return 0
        tot = 0
        for s in self.seat:
            if s is not None:
                tot += max(s.cells, s.resv)
        for r in self.res.values():
            tot += r[0]
        return tot

    def evictable(self, horizon=0.0):
        return sum(r[0] for r in self.res.values() if r[1] <= self.t + horizon)

    def evict_for(self, need, keep_conv=-1):
        """evict written residents, least recently used first, until `need` cells are free"""
        if self.cells_free() >= need:
            return True
        for conv, r in sorted(self.res.items(), key=lambda kv: kv[1][2]):
            if r[1] > self.t or conv == keep_conv:
                continue
            del self.res[conv]
            self.evictions += 1
            if self.cells_free() >= need:
                return True
        return self.cells_free() >= need

    def launch_need(self, js):
        if self.box.pool_cells is None:
            return 0
        if js.parked:
            return js.cells_rec
        if js.j.conv in self.res:
            return 0
        return js.j.cached

    def cells_free(self):
        if self.box.pool_cells is None:
            return 1 << 60
        return self.box.pool_cells - self.cells_used()

    def need_cells(self, js):
        if self.box.pool_cells is None:
            return 0
        return min(self.box.slot_cells, js.j.cached + js.pf_total + int(self.L90[js.cls]))

    # ------------------------------------------------------------------ seat moves
    def free_seat(self):
        for i, s in enumerate(self.seat):
            if s is None:
                return i
        return -1

    def launch(self, js, seat):
        self.seat[seat] = js
        js.seat = seat
        js.cell_wait = False
        if js.t_seat < 0:
            js.t_seat = self.t
        if js.parked:
            js.rem_restore = self.resume_s(js.cells_rec)
            js.parked = False
            js.t_resumed = self.t
            js.cells = js.depth if self.box.pool_cells is not None else 0
        elif not js.launched:
            j = js.j
            if self.box.kind == "ds":
                if j.restored > 0:
                    js.rem_restore = self.rng.choice(self.restore_secs)
                elif j.cached > 0:
                    js.rem_restore = self.rng.choice(self.launch_s)  # resident: the launch's measured cost
            elif j.conv in self.res:
                js.cells = self.res.pop(j.conv)[0]  # re-seated resident, zero copy
            elif j.cached > 0:
                js.rem_restore = self.io_s(j.cached)
            if self.box.kind == "ds" or not js.cells:
                js.cells = j.cached if self.box.pool_cells is not None else 0
            js.launched = True
        js.t_ready = self.t
        js.phase = "r" if js.rem_restore > 0 else ("p" if js.pf_left > 0 else "d")
        if self.policy != "legacy":
            js.resv = self.need_cells(js) if self.box.pool_cells is not None else 0

    def park(self, js, gen):
        """move js out: synchronous copy of its cells (the loop stalls), seat and cells freed, back in the queue"""
        tokens = js.depth
        w = self.io_s(tokens)
        self.stall_until = max(self.stall_until, self.t) + w
        self.seat[js.seat] = None
        js.seat = -1
        js.cells_rec = tokens
        js.cells = 0
        js.resv = 0
        js.parked = True
        js.parks += 1
        js.t_parked = self.t
        js.phase = "q"
        if gen:
            self.suspends += 1
        else:
            self.parks += 1
        self.queue.append(js)
        return w

    # ------------------------------------------------------------------ the loop
    def run(self):
        """closed loop: a conversation's next turn is released by the end of its previous turn plus the client's
        measured think time, not at its recorded arrival; turns with no predecessor arrive as recorded"""
        import heapq

        dt = self.box.dt
        jobs = self.jobs
        n = len(jobs)
        by_id = {s.j.jid: s for s in jobs}
        self.succ = {}
        heap = []
        for s in jobs:
            if s.j.prev >= 0 and s.j.prev in by_id:
                self.succ.setdefault(s.j.prev, []).append(s)
            else:
                heapq.heappush(heap, (s.j.arrival, s.j.jid))
        self._heap = heap
        self._by_id = by_id
        done = 0
        horizon = max(j.arrival for j in self.tr.jobs) + 48 * 3600.0
        while done < n and self.t < horizon:
            if not self.queue and self.n_active() == 0 and heap and heap[0][0] > self.t:
                self.t = heap[0][0]
            while heap and heap[0][0] <= self.t:
                ta, jid = heapq.heappop(heap)
                s = by_id[jid]
                s.t_arr = ta
                self.queue.append(s)
            if not heap and not self.queue and self.n_active() == 0:
                break
            self.schedule()
            done += self.advance(dt)
            self.t += dt
        return self.results(done == n)

    def finished(self, s):
        import heapq

        for nx in self.succ.get(s.j.jid, []):
            heapq.heappush(self._heap, (s.t_end + nx.j.gap, nx.j.jid))

    def schedule(self):
        if self.policy == "legacy":
            self.schedule_legacy()
        else:
            self.schedule_easy()

    # ------------------------------------------------------------------ legacy
    def order_legacy(self):
        # A6 without --slot-defer-rank: (class, FIFO); pure FIFO for the builds without --seat-priority replayed
        # worse on both of them
        self.queue.sort(key=lambda s: (s.cls, s.t_arr))

    def schedule_legacy(self):
        box = self.box
        self.order_legacy()
        # RULE 1 (darwin): a victim past --slot-resume-after goes first, ahead of all new work
        if box.kind == "darwin":
            due = [s for s in self.queue if s.parked and self.t - s.t_parked >= box.resume_after_s]
            rest = [s for s in self.queue if s not in due]
            # RULE 2: an idle seat goes to a victim before its deadline only if nothing new waits
            new = [s for s in rest if not s.parked]
            early = [s for s in rest if s.parked]
            self.queue = due + new + early
        k = 0
        while k < len(self.queue):
            seat = self.free_seat()
            if seat < 0:
                break
            js = self.queue[k]
            if box.pool_cells is not None:
                need = self.launch_need(js)
                self.evict_for(need)
                if need > self.cells_free() and js.cell_wait and self.t - js.t_cellwait >= RESTORE_WAIT_S:
                    js.cell_wait = False  # D4: the 30-min restore wait expired: prefill from the start
                    js.depth0 = 0
                    js.pf_total = max(1, js.j.prompt)
                    js.pf_left = float(js.pf_total)
                    js.j = _fresh(js.j)
                    need = 0
                if need > self.cells_free():
                    # --pool-admit wait: a restore refused for cells waits (the journal's "[pool-admit] ... refused,
                    # no running generation is suspended"); only a parked victim's own resume parks the largest
                    # prefill to come back
                    while js.parked and need > self.cells_free() and self.legacy_park_prefill(keep=None):
                        pass
                    if need > self.cells_free():
                        if not js.cell_wait:
                            js.t_cellwait = self.t
                        js.cell_wait = True
                        if box.hol:
                            break  # [hol] later arrivals wait behind the head waiting for cells
                        k += 1
                        continue
            self.queue.pop(k)
            self.launch(js, seat)
        if box.seat_prio:
            self.legacy_seat_priority()

    def legacy_park_prefill(self, keep):
        prot = self.protected()
        cand = [s for s in self.seat if s is not None and s.phase == "p" and s is not keep and s is not prot]
        if not cand:
            return False
        v = max(cand, key=lambda s: s.j.prompt)
        self.park(v, gen=False)
        return True

    def legacy_suspend_runner(self, keep):
        prot = self.protected()
        cand = [s for s in self.seat if s is not None and s.phase == "d" and s is not keep and s is not prot]
        if not cand:
            return False
        v = max(cand, key=lambda s: s.depth)
        self.park(v, gen=True)
        return True

    def protected(self):
        """R1 / C7: the generation with the fewest cells to finish, else the prefill closest to done"""
        gens = [s for s in self.seat if s is not None and s.phase == "d"]
        if gens:
            return min(gens, key=lambda s: s.gen_left)
        pfs = [s for s in self.seat if s is not None and s.phase == "p"]
        if pfs:
            return min(pfs, key=lambda s: s.pf_left)
        return None

    def legacy_seat_priority(self):
        asker = next((s for s in self.queue if s.cls == 0), None)
        if asker is None or self.free_seat() >= 0:
            return
        cand = [s for s in self.seat if s is not None and s.cls == 1 and s.phase == "p" and
                s.pf_left * 4 >= s.pf_total and s.parks < P_MAX]
        if not cand:
            return
        v = min(cand, key=lambda s: (s.parks, -s.pf_left))
        self.park(v, gen=False)
        seat = self.free_seat()
        self.queue.remove(asker)
        self.launch(asker, seat)  # A9: the emptied seat is the asker's

    # ------------------------------------------------------------------ EASY
    def order_easy(self):
        def key(s):
            aged = s.cls == 1 and self.t - s.t_arr >= AGING_S
            return (0 if aged else (1 if s.cls == 0 else 2), s.t_arr)

        self.queue.sort(key=key)

    def need_new(self, js):
        """cells a launch adds to the pool: its reservation, less what its resident conversation already holds"""
        if self.box.pool_cells is None:
            return 0
        own = self.res[js.j.conv][0] if js.j.conv in self.res and not js.parked else 0
        return max(0, self.need_cells(js) - own)

    def fits(self, js):
        if self.free_seat() < 0:
            return False
        need = self.need_new(js)
        if need <= self.cells_free():
            return True
        return self.evict_for(need, keep_conv=js.j.conv)

    def reservation(self, head):
        """(t_r seconds from now, spare cells at t_r) from the running jobs' predicted releases"""
        rel = []
        for s in self.seat:
            if s is not None:
                rel.append((self.predict_end(s, upper=True), max(s.cells, s.resv), 1))
        rel.sort()
        for conv, r in self.res.items():
            if conv != head.j.conv:
                rel.append((max(0.0, r[1] - self.t), r[0], 0))
        rel.sort()
        seats = self.box.seats - sum(1 for s in self.seat if s is not None)
        free = self.cells_free()
        need = self.need_new(head)
        if seats >= 1 and free >= need:
            return 0.0, free - need
        for t_rel, c, seat_inc in rel:
            seats += seat_inc
            free += c
            if seats >= 1 and free >= need:
                return t_rel, free - need
        return float("inf"), 0

    def schedule_easy(self):
        self.order_easy()
        # start heads while they fit
        while self.queue and self.fits(self.queue[0]):
            js = self.queue.pop(0)
            self.launch(js, self.free_seat())
        if not self.queue:
            self.easy_cells_overrun()
            return
        head = self.queue[0]
        t_r, spare = self.reservation(head)
        # backfill: later arrivals that cannot delay the head
        k = 1
        while k < len(self.queue):
            js = self.queue[k]
            if not self.fits(js):
                k += 1
                continue
            need = self.need_new(js)
            verdict = None
            if self.box.pool_cells is not None and need <= spare:
                verdict = "spare"
            elif self.box.pool_cells is None and self.box.seats - self.n_active() - 1 >= 1:
                verdict = "spare"
            else:
                share = self.bf_overrun[js.cls]
                end_up = self.predict_end_new(js, upper=True)
                if end_up * (1.0 + share) <= t_r:
                    verdict = "finishes"
                else:
                    mv = self.io_mean_s(need)
                    if share * (mv + self.resume_mean_s(need)) <= MOVE_BUDGET_S and mv <= MOVE_BUDGET_S:
                        verdict = "movable"
            if verdict is None:
                k += 1
                continue
            self.queue.pop(k)
            self.launch(js, self.free_seat())
            js.bf = verdict
            js.bf_head = head
            self.backfills += 1
            if verdict == "spare":
                spare -= need
        # the reservation came due: backfills still holding what the head needs leave
        if t_r <= 0.0 or not self.fits(head):
            self.easy_take_backfills(head)
        # an interactive head whose reservation lies past its target: preempt a batch job (2.8 event 3)
        if head.cls == 0 and not self.fits(head):
            t_r, _ = self.reservation(head)
            if t_r > TTFT_TARGET_S:
                self.easy_preempt(head, t_r)
        self.easy_cells_overrun()

    def predict_end_new(self, js, upper):
        r = 0.0
        if js.j.restored > 0 or (self.box.kind == "darwin" and js.j.cached > 0):
            r += self.resume_mean_s(js.j.restored or js.j.cached)
        k = max(1, self.k_dec())
        r += js.pf_left / max(1.0, self.pf_rate_est(js))
        L = self.L90[js.cls] if upper else self.L50[js.cls]
        r += L / max(0.5, self.rates.decode_tps(k, True))
        return r

    def easy_take_backfills(self, head):
        bfs = [s for s in self.seat if s is not None and s.bf in ("finishes", "movable") and s.bf_head is head]
        if not bfs:
            return
        t_r, _ = self.reservation(head)
        if t_r > 0.0 and self.free_seat() >= 0 and self.need_cells(head) <= self.cells_free():
            return
        # the head's reservation is due now only if the predicted time has passed for every holder
        if any(self.predict_end(s, upper=True) > 0 for s in bfs) and t_r > 0.0:
            # not due yet unless a backfill overran its own estimate
            over = [s for s in bfs if s.gen_done > self.L90[s.cls]]
            if not over:
                return
            bfs = over
        while bfs and not self.fits(head):
            v = self.choose_victim(bfs, head, benefit=float("inf"))
            if v is None:
                break
            bfs.remove(v)
            self.overruns += 1
            self.bf_overrun[v.cls] = 0.9 * self.bf_overrun[v.cls] + 0.1
            self.park(v, gen=v.phase == "d")

    def legal_victim(self, s):
        if s.parks >= P_MAX:
            return False
        q = K_QUANTUM * (self.io_mean_s(s.depth) + self.resume_mean_s(s.depth))
        if self.t - s.t_resumed < q:
            return False  # R10
        return s is not self.protected()

    def choose_victim(self, cand, head, benefit):
        cand = [s for s in cand if self.legal_victim(s)]
        if not cand:
            return None
        if self.policy == "easy":
            pfs = [s for s in cand if s.phase in ("p", "r")]
            if pfs:
                return min(pfs, key=lambda s: (s.parks, -s.pf_left))  # H2
            if self.box.pool_cells is not None:
                need = self.need_cells(head) - self.cells_free()
                big = [s for s in cand if max(s.cells, s.resv) >= need]
                if big:
                    return min(big, key=lambda s: max(s.cells, s.resv))
            return max(cand, key=lambda s: s.j.prompt)
        best, bc = None, float("inf")
        for s in cand:
            w = self.io_mean_s(s.depth)
            cost = w + self.resume_mean_s(s.depth) + w  # write + read + the loop stalled while it writes
            if self.box.pool_cells is not None:
                need = self.need_cells(head) - self.cells_free()
                if max(s.cells, s.resv) < need:
                    cost += 1e6  # frees too little on its own
            if cost < bc:
                best, bc = s, cost
        if best is None or HYSTERESIS * bc >= benefit:
            return None
        return best

    def easy_preempt(self, head, t_r):
        cand = [s for s in self.seat if s is not None and s.cls == 1]
        if self.policy == "easy":
            cand = [s for s in cand if s.phase == "p" and s.pf_left * 4 >= s.pf_total]
        v = self.choose_victim(cand, head, benefit=t_r)
        if v is None:
            return
        self.park(v, gen=v.phase == "d")
        if self.fits(head):
            self.queue.remove(head)
            self.launch(head, self.free_seat())

    def easy_cells_overrun(self):
        """a running job past its reserved cells while the pool is full: the cheapest legal victim leaves"""
        if self.box.pool_cells is None:
            return
        while self.cells_free() < 0:
            prot = self.protected()
            cand = [s for s in self.seat if s is not None and s is not prot]
            v = self.choose_victim(cand, prot or cand[0], benefit=float("inf")) if cand else None
            if v is None:
                break
            self.park(v, gen=v.phase == "d")

    # ------------------------------------------------------------------ progress
    def refresh_noise(self, s):
        if self.t - s.t_noise >= 2.0:
            s.t_noise = self.t
            b = self.rates
            kp = self.k_dec() if self.box.kind == "ds" else max(0, self.n_active() - 1)
            s.pf_noise = b.prefill_tps(kp, s.depth, noise=True) / max(1.0, b.prefill_tps(kp, s.depth))
            s.dec_noise = b.decode_tps(max(1, self.k_dec()), self.n_prefill() > 0, noise=True) / max(
                0.5, b.decode_tps(max(1, self.k_dec()), self.n_prefill() > 0))

    def grow_cells(self, s, add):
        """cells for `add` more tokens; legacy makes room through its ladder, EASY spends its reservation"""
        if self.box.pool_cells is None:
            return add
        if self.policy != "legacy":
            room = self.cells_free() + max(0, s.resv - s.cells)
            if room >= add:
                s.cells += add
                return add
            self.evict_for(add - max(0, s.resv - s.cells))
            self.easy_cells_overrun()
            room = self.cells_free() + max(0, s.resv - s.cells)
            got = max(0.0, min(add, room))
            s.cells += got
            return got
        if self.cells_free() >= add or self.evict_for(add):
            s.cells += add
            return add
        prot = self.protected()
        while self.cells_free() < add:
            if self.legacy_park_prefill(keep=s):
                continue
            if s is prot and self.legacy_suspend_runner(keep=s):
                continue
            break
        if s.seat < 0:
            return 0
        got = max(0.0, min(add, self.cells_free()))
        s.cells += got
        return got

    def advance(self, dt):
        done = 0
        active = [s for s in self.seat if s is not None]
        if active:
            self.busy_s += dt
        if self.queue:
            self.idle_seat_s += dt * sum(1 for s in self.seat if s is None)
        if self.t < self.stall_until:
            return 0
        progressed = False
        kdec = self.k_dec()
        pfs = [s for s in active if s.phase == "p"]
        pending = len(pfs) > 0
        # restores (I/O, off the GPU) share one read path: the oldest in-flight restore reads, the others wait behind it
        rs = [s for s in active if s.phase == "r"]
        if rs:
            if self.box.serial_restore:
                rs = [min(rs, key=lambda s: s.t_seat)]
            for s in rs:
                left = s.rem_restore
                s.rem_restore -= dt
                progressed = True
                if s.rem_restore <= 0:
                    s.rem_restore = 0.0
                    s.t_ready = self.t + max(0.0, left)  # inside the tick, not at its end
                    s.phase = "p" if s.pf_left > 0 else "d"
        # prefill
        if pfs and self.box.kind == "ds" and self.box.prefill_short > 0:
            short = [s for s in pfs if s.pf_total <= self.box.prefill_short]
            for s in short:
                self._prefill(s, s.pf_left)  # rides in the batch beside the decode rows
                if s.phase == "d":
                    k = max(1, self.k_dec())
                    s.t_first = max(self.t, s.t_ready) + 1.0 / max(1.0, self.rates.decode_tps(k, False))
                progressed = True
            pfs = [s for s in pfs if s.phase == "p" and s.seat >= 0]
        if pfs:
            if self.box.kind == "ds":
                # one pass holder at a time; it keeps the pass for a chunk, then the next prefill takes it
                # (rotate; interactive first under --seat-priority's prefill priority and under EASY)
                prio = self.box.seat_prio or self.policy != "legacy"

                def pclass(x):
                    # --prefill-priority-max-passes 16: a batch prefill passed over 16 times outranks the rest
                    return (-1 if x.passed >= PREFILL_MAX_PASSES else x.cls) if prio else 0

                h = self.pass_holder
                top = min(pclass(s) for s in pfs)
                if h is None or h.phase != "p" or h.seat < 0 or self.pass_done >= self.box.chunk or (
                        pclass(h) > top):
                    if h is not None:
                        h.t_lastpass = self.t
                    h = min(pfs, key=lambda s: (pclass(s), s.t_lastpass, s.t_arr))
                    for x in pfs:
                        if x is not h and pclass(x) > pclass(h):
                            x.passed += 1
                    h.passed = 0
                    self.pass_holder = h
                    self.pass_done = 0.0
                self.refresh_noise(h)
                agg = self.rates.prefill_tps(kdec, h.depth) * h.pf_noise * dt
                used = 0.0
                while True:
                    got = self._prefill(h, agg - used, frac0=used / agg if agg > 0 else 0.0)
                    used += got
                    self.pass_done += got
                    progressed = True
                    rest = [x for x in pfs if x.phase == "p" and x.seat >= 0 and x is not h]
                    if h.phase == "p" or not rest or used >= agg - 1e-6:
                        break
                    h.t_lastpass = self.t
                    h = min(rest, key=lambda x: (pclass(x), x.t_lastpass, x.t_arr))
                    self.pass_holder = h
                    self.pass_done = 0.0
            else:
                k_other = max(0, len(active) - 1)
                for s in pfs:
                    self.refresh_noise(s)
                    tok = self.rates.prefill_tps(k_other, s.depth) * s.pf_noise * dt
                    if self._prefill(s, tok) > 0:
                        progressed = True
        # decode
        for s in active:
            if s.phase != "d" or s.seat < 0:
                continue
            self.refresh_noise(s)
            tok = self.rates.decode_tps(max(1, kdec), pending) * s.dec_noise * dt
            tok = self.grow_cells(s, tok) if self.box.pool_cells is not None else tok
            if tok <= 0:
                continue
            progressed = True
            if s.t_first < 0:
                s.t_first = self.t + dt * min(1.0, 1.0 / max(tok, 1e-9))
            s.gen_left -= tok
            s.gen_done += tok
            self.tokens += tok
            if s.gen_left <= 0:
                s.t_end = self.t + dt
                s.phase = "x"
                self.seat[s.seat] = None
                s.seat = -1
                if self.box.pool_cells is not None and self.box.write_bps > 0:
                    w0 = max(self.writer_free, s.t_end)
                    self.writer_free = w0 + self.box.write_bytes_turn / self.box.write_bps
                    self.res[s.j.conv] = [int(s.cells), self.writer_free, s.t_end]
                s.cells = 0
                s.resv = 0
                if s.bf in ("finishes", "movable"):
                    self.bf_overrun[s.cls] *= 0.9
                self.finished(s)
                done += 1
        holding = any(s is not None for s in self.seat)
        if holding and not progressed:
            self._noprog += dt
            if self._noprog >= 5.0 and self._noprog - dt < 5.0:
                self.deadlocks += 1
        else:
            self._noprog = 0.0
        return done

    def _prefill(self, s, tok, frac0=0.0):
        """`tok` tokens offered over what is left of this tick after `frac0` of it; the first token's time is
        interpolated inside the tick instead of rounded to its end"""
        offered = max(tok, 1e-9)
        tok = min(tok, s.pf_left)
        if self.box.pool_cells is not None:
            tok = self.grow_cells(s, tok)
            if s.seat < 0:
                return 0
        s.pf_left -= tok
        self.tokens += tok
        if s.pf_left <= 0.5:
            s.pf_left = 0.0
            s.phase = "d"
            f = frac0 + (1.0 - frac0) * min(1.0, tok / offered)
            k = max(1, self.k_dec())
            s.t_first = self.t + self.box.dt * f + 1.0 / max(1.0, self.rates.decode_tps(k, False))
        return tok

    # ------------------------------------------------------------------ readout
    def results(self, complete):
        out = {"complete": complete, "policy": self.policy}
        for c, name in ((0, "int"), (1, "bat")):
            t = [s.t_first - s.t_arr for s in self.jobs if s.cls == c and s.t_first >= 0]
            w = [s.t_seat - s.t_arr for s in self.jobs if s.cls == c and s.t_seat >= 0]
            out[name + "_n"] = len(t)
            out[name + "_ttft_p50"] = pct(t, 50)
            out[name + "_ttft_p90"] = pct(t, 90)
            out[name + "_ttft_p99"] = pct(t, 99)
            out[name + "_wait_max"] = max(w) if w else float("nan")
            out[name + "_wait_over_aging"] = sum(1 for x in w if x > AGING_S)
        hours = max(1e-9, (max((s.t_end for s in self.jobs), default=0.0) - self.jobs[0].j.arrival) / 3600.0)
        span_h = max(1e-9, self.tr.span_s / 3600.0)
        out["tok_s_busy"] = self.tokens / max(1e-9, self.busy_s)
        out["makespan_h"] = hours
        out["parks_h"] = self.parks / span_h
        out["susp_h"] = self.suspends / span_h
        out["overruns"] = self.overruns
        out["backfills"] = self.backfills
        out["idle_seat_s"] = self.idle_seat_s
        out["deadlocks"] = self.deadlocks
        return out
