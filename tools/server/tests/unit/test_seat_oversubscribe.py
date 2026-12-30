import os
import random
import re
import threading
import time

import pytest
from utils import *

from test_seat_priority import find_model, text

# [seat-priority] the oversubscription bar on DeepSeek's production shape (4 fixed seats, per-sequence KV): 20
# conversations of mixed depth, two turns each, sent at once as batch work, and interactive short turns arriving
# all through it. Slower is fine. Every request completes, the interactive turns are answered within a bound that
# does not grow with the batch backlog, host memory stays under a bound computed from the configured budgets, and
# the log holds no assert or failed request.

SEATS = 4
SEAT_CTX = 8192
N_CONV = 20
N_INTER = 12               # interactive turns, one every INTER_GAP_S
INTER_GAP_S = 4.0
CACHE_RAM_MIB = 256
INTER_BOUND_S = 30.0       # a short turn waits for at most one ubatch per seat and a park, not for a prefill


def rss_mib(pid: int) -> float:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


@pytest.mark.parametrize("flag", [True, False], ids=["seat-priority", "control"])
def test_twenty_conversations_on_four_seats(flag: bool):
    log = server_log_path()
    sp = ServerProcess()
    sp.model_file = find_model()
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.override_kv = "deepseek41.context_length=int:65536"
    sp.n_slots = SEATS
    sp.n_ctx = SEATS * SEAT_CTX
    sp.kv_unified = False
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.server_slots = True
    sp.cache_ram = CACHE_RAM_MIB
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = ["--parallel-max", str(SEATS), "--pool-static"] + (["--seat-priority"] if flag else []) + [
                     "--prefill-chunk", "512", "--rt-sched", "--rt-itl-ms", "20", "--rt-bg-share", "0.2",
                     "--rt-bg-chunk", "512",
                     "--pool-suspend-host-max-mib", "64"]
    sp.start()

    rng = random.Random(1227)
    out: dict = {}
    errors: list = []
    lock = threading.Lock()
    rss: list = []
    stop = threading.Event()

    def req(key: str, prompt: str, n: int, prio: str | None) -> dict | None:
        headers = {"X-Llama-Priority": prio} if prio else None
        t0 = time.time()
        r = sp.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": True},
            headers=headers, timeout=3600)
        with lock:
            out[key] = dict(status=r.status_code, t0=t0, t1=time.time())
            if r.status_code != 200:
                errors.append((key, r.body))
        return r.body if r.status_code == 200 else None

    def conversation(i: int) -> None:
        depth = rng.choice([30, 60, 120, 250, 400])   # ~450 to ~6000 tokens
        p = text(f"c{i}", depth)
        b = req(f"c{i}.1", p, 24, "batch")
        if b is not None:
            req(f"c{i}.2", p + b["content"] + " And then?", 24, "batch")

    def interactive() -> None:
        hist = "User: tell me a story about a fox."
        for j in range(N_INTER):
            time.sleep(INTER_GAP_S)
            b = req(f"i{j}", hist, 8, None)
            if b is not None:
                hist += b["content"] + f" User: and then {j}?"

    def sample() -> None:
        while not stop.is_set():
            try:
                rss.append(rss_mib(sp.process.pid))
            except OSError:
                pass
            time.sleep(0.5)

    sampler = threading.Thread(target=sample)
    sampler.start()
    th = [threading.Thread(target=conversation, args=(i,)) for i in range(N_CONV)]
    th.append(threading.Thread(target=interactive))
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        stop.set()
        sampler.join()
        sp.stop()

    text_log = open(log).read()
    assert not errors, errors[:3]
    assert len(out) == 2 * N_CONV + N_INTER, sorted(out)
    waits = sorted(out[f"i{j}"]["t1"] - out[f"i{j}"]["t0"] for j in range(N_INTER))
    print(f"interactive turn latency s: p50 {waits[len(waits) // 2]:.1f} max {waits[-1]:.1f}")
    batch_end = max(v["t1"] for k, v in out.items() if k.startswith("c")) - min(v["t0"] for v in out.values())
    print(f"batch drained in {batch_end:.0f} s")
    parks = re.findall(r"\[seat-priority\] batch task (\d+) parked at .*\(park (\d+) of (\d+)\)", text_log)
    print(f"parks {len(parks)}, not now {text_log.count('cannot leave the pool now')}, "
          f"bounded {text_log.count('has been parked')}")
    print(f"rss MiB: start {rss[0]:.0f} peak {max(rss):.0f} end {rss[-1]:.0f}")
    assert all(int(n) <= int(m) for _, n, m in parks), parks
    for bad in ("GGML_ASSERT", "failed to resume", "Context size has been exceeded", "error: "):
        assert bad not in text_log, bad
    # the configured budgets: the RAM prompt cache, the suspended copies' ceiling, and a 256 MiB allowance for
    # the per-request and per-seat working set on top of what the loaded model held
    assert max(rss) < rss[0] + CACHE_RAM_MIB + 64 + 256, (rss[0], max(rss))
    if flag:
        assert waits[-1] < INTER_BOUND_S, waits
    else:
        assert not parks
