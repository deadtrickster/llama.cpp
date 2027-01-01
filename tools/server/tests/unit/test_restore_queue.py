import os
import re
import threading
import time

import pytest
from utils import *

from test_cache_serve_sidecar import make_server, records

# [row-prefetch] Several restores deferred at once each read their rows into the fixed arena. One read-ahead may
# take only a share of the arena and only what is free: a prefetch that has no room does not start, a prefetch
# whose task was cancelled gives its bytes back at once, and a restore reads its rows while it waits instead of
# queueing behind another restore's read-ahead with the disk idle. The shared read pool splits its cap the same
# way, so concurrent installs do not wait on one another's rings. /health counts restore reads and installs as
# progress, so a box that is restoring is not reported stalled.

POOL = 4096
GROUP = 32
PREFETCH_MAX = 8
RING_BYTES = 256 << 10
RINGS = 2
STALL_MS = 4000
IDLE_STALL_MS = 5000

SENT = ("The factory ran through the night while engineers monitored the pressure valves and logged every "
        "reading into the maintenance ledger beside the control desk near the loading bay doors. ")
BIG = SENT * 80      # ~2961 tokens, 92 row groups: cannot fit beside the generation
GEN = ("The harbour pilot watched the grey swell break over the eastern mole and counted the fishing boats "
       "home one by one as the lamp above the customs house turned in the wet air. ") * 80
GEN_PREDICT = 200      # 1.2 s at the 6 ms step: the generation holds most of the pool while the restores arrive
TAIL = " And then?"


def small(i: int) -> str:
    # a distinct conversation: a record whose row groups are its own, not a prefix another record also holds
    return (SENT + f" case {i}: ") * 40

PHASES = re.compile(r"phases: rows read ([\d.]+) ms \(disk ([\d.]+), verify ([\d.]+)\), installed ([\d.]+) ms, "
                    r"record ([\d.]+) ms, total ([\d.]+) ms")


def mk(cache: str, log: str, extra: list[str], slots: int = 2) -> ServerProcess:
    sp = make_server(cache, log, ["--override-kv", f"qwen4exp.context_length=int:{POOL}"] + extra)
    sp.n_slots = slots
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.kv_unified = True
    sp.pool_admit = "wait"
    sp.pool_static = True
    sp.pool_restore_wait_ms = 60000
    sp.cache_group_tokens = GROUP
    sp.cache_wt_tokens = None
    sp.cache_ram = 0
    sp.cache_record_shape = "grouped"
    sp.n_predict = None
    sp.server_metrics = True
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_ANTI_CHURN": "0",
        "LLAMA_SERVER_RESTORE_PRICED_EXIT": "0",
        "LLAMA_SERVER_ROW_PREFETCH_MAX": str(PREFETCH_MAX),
        "LLAMA_SERVER_HEALTH_STALL_MS": str(STALL_MS),
        "LLAMA_SERVER_HEALTH_IDLE_STALL_MS": str(IDLE_STALL_MS),
        "LLAMA_SERVER_L2_RING_BYTES": str(RING_BYTES),
        "LLAMA_SERVER_L2_RINGS": str(RINGS),
    }
    return sp


def gen(sp: ServerProcess, prompt: str, n_predict: int, timeout: float = 600) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": True, "ignore_eos": True}, timeout=timeout)
    assert r.status_code == 200, r.body
    return r.body


def write_records(cache: str, log: str, texts: list[str]) -> None:
    # the same geometry as the reader: the pool size and the slot count are part of the record key
    w = mk(cache, log, [])
    w.start()
    try:
        for t in texts:
            gen(w, t, 2)
    finally:
        w.stop()
    got = records(cache)
    assert len(got) >= len(texts), f"precondition: {len(got)} records written, {len(texts)} asked for"


def scrape(sp: ServerProcess) -> dict:
    r = sp.make_request("GET", "/metrics")
    assert r.status_code == 200
    out = {}
    for line in r.body.splitlines():
        if line.startswith("llamacpp:") and "{" not in line:
            name, value = line.split(" ", 1)
            out[name] = float(value)
    return out


class HealthWatch:
    """poll /health through the run and keep every stalled answer"""

    def __init__(self, sp: ServerProcess):
        self.sp = sp
        self.stop = threading.Event()
        self.stalled = []
        self.errors = []
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            try:
                r = self.sp.make_request("GET", "/health", timeout=5)
                if r.status_code != 200 or "stalled" in str(r.body):
                    self.stalled.append((time.time(), r.status_code, str(r.body)[:200]))
            except Exception as e:
                self.errors.append(str(e))
            time.sleep(0.1)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)


def log_text(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_deferred_restores_share_the_arena_and_the_read_pool(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    texts = [small(i) for i in range(6)]
    write_records(cache, str(tmp_path / "write.log"), texts)

    log = str(tmp_path / "read.log")
    sp = mk(cache, log, ["--restore-install-slice-ms", "5", "--restore-prefetch-mib", "2"])
    sp.env["LLAMA_SERVER_TEST_STEP_DELAY_US"] = "6000"
    sp.start()
    watch = HealthWatch(sp)
    watch.start()
    got = {}
    threads = []
    try:
        # the generation holds most of the pool while the restores arrive and wait for cells
        def run_gen():
            got["gen"] = gen(sp, GEN, GEN_PREDICT)

        tg = threading.Thread(target=run_gen, daemon=True)
        tg.start()
        time.sleep(1.0)   # past the generation's prefill, so it holds its cells while decoding

        def run(name, prompt):
            got[name] = gen(sp, prompt, 4)

        for i, text in enumerate(texts):
            t = threading.Thread(target=run, args=(f"r{i}", text + TAIL), daemon=True)
            t.start()
            threads.append(t)

        # every restore is deferred for cells now: the read-aheads in flight at once are bounded by the arena
        time.sleep(0.5)
        mid = scrape(sp)

        for t in threads:
            t.join(timeout=600)
        tg.join(timeout=600)
    finally:
        watch.close()
        m = scrape(sp)
        sp.stop()

    text = log_text(log)
    assert len(got) == len(texts) + 1, f"{len(got)} answers, {len(texts) + 1} requests"
    assert all(k == "gen" or k.startswith("r") for k in got), f"a request never answered: {sorted(got)}"
    assert "restore waiting for pool cells" in text, "precondition: no restore waited for cells"
    starts = text.count("[row-prefetch] reading the")
    assert starts >= 2, "precondition: the deferred restores did not read ahead"
    assert "[row-prefetch] the install starts on rows read ahead" in text

    # the arena and the read pool stay inside their caps, and the prefetches in flight stay inside their bound:
    # several deferred restores read ahead at once, each holding a share of the arena, not one holding all of it
    assert mid["llamacpp:row_prefetch_in_flight_peak"] <= PREFETCH_MAX, \
        f"{mid['llamacpp:row_prefetch_in_flight_peak']:.0f} read-aheads in flight at once, at most {PREFETCH_MAX} share the arena"
    assert mid["llamacpp:row_prefetch_in_flight_peak"] >= 2, \
        f"{mid['llamacpp:row_prefetch_in_flight_peak']:.0f} read-ahead in flight for {len(texts)} deferred restores"
    assert m["llamacpp:row_prefetch_peak_bytes"] <= m["llamacpp:row_prefetch_cap_bytes"] + 1
    assert m["llamacpp:l2_read_ring_peak_bytes"] <= m["llamacpp:l2_read_ring_cap_bytes"] + 1
    assert starts <= 4 * len(texts), f"{starts} read-aheads started for {len(texts)} records"

    # no restore waited minutes on a buffer: every install is done within a bounded time
    phases = [tuple(float(v) for v in g) for g in PHASES.findall(text)]
    assert phases, "no restore phase line"
    assert all(total <= 30000 for *_, total in phases), f"a restore install took minutes: {phases}"

    assert not watch.stalled, f"/health reported stalled while the restores ran: {watch.stalled[:4]}"


def test_a_cancelled_restore_gives_its_read_ahead_back(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    write_records(cache, str(tmp_path / "write.log"), [BIG, small(0), small(1)])

    log = str(tmp_path / "read.log")
    sp = mk(cache, log, ["--restore-install-slice-ms", "5", "--restore-prefetch-mib", "2"])
    sp.env["LLAMA_SERVER_TEST_STEP_DELAY_US"] = "6000"
    sp.start()
    try:
        def run_gen():
            gen(sp, GEN, GEN_PREDICT)

        tg = threading.Thread(target=run_gen, daemon=True)
        tg.start()
        time.sleep(1.0)   # past the generation's prefill, so it holds its cells while decoding

        # the pool is full, so the restore is deferred for cells and reads its rows ahead; the client gives up
        try:
            sp.make_request("POST", "/completion", data={
                "prompt": BIG + TAIL, "n_predict": 4, "temperature": 0.0, "top_k": 1,
                "cache_prompt": True, "ignore_eos": True}, timeout=0.5)
        except Exception:
            pass

        deadline = time.time() + 10
        while time.time() < deadline and "[row-prefetch] reading the" not in log_text(log):
            time.sleep(0.05)
        assert "[row-prefetch] reading the" in log_text(log), "precondition: the cancelled restore never read ahead"

        # the read-ahead is dropped with its task, not held until the generation gives the cells back
        m = scrape(sp)
        deadline = time.time() + 1.5
        while time.time() < deadline:
            m = scrape(sp)
            if m["llamacpp:row_prefetch_in_flight"] == 0:
                break
            time.sleep(0.05)
        tg.join(timeout=600)
    finally:
        sp.stop()

    assert m["llamacpp:row_prefetch_in_flight"] == 0, \
        "the read-ahead of a cancelled restore still holds the arena"
