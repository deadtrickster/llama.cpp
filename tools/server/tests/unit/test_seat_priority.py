import os
import re
import threading
import time

import pytest
from utils import *

# [seat-priority] DeepSeek's production shape on CPU: four fixed seats (--parallel 4 --parallel-max 4 --pool-static,
# per-sequence KV), every seat held by a deep batch prefill, and an interactive request that needs only a few tokens.
# Two claims, tested apart:
#   ORDER  a freed seat goes to the waiting interactive request, not to the batch request deferred before it
#   PARK   with no seat free, the interactive request takes the seat of the batch prefill with the most prompt left;
#          that prefill is moved out of the pool and resumes where it stopped, and its answer (greedy tokens and
#          top-k logprobs) is the answer of a run that was never parked
# The control arm of each is the same traffic without the flag: the interactive request waits for a batch prefill.

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIRS = [d for d in (os.environ.get("DSV4_TINY_MODEL") and os.path.dirname(os.environ["DSV4_TINY_MODEL"]),
                          "/build/tmp/hostram-models/test-models",
                          os.path.expanduser("~/port3/p2-models")) if d]

SEATS = 4
SEAT_CTX = 8192
LONG = 420           # sentences: ~6300 tokens, the batch prefills
SHORT = 100          # ~1500 tokens, the batch prefill that finishes first in the ORDER test
N_BATCH_PREDICT = 8


def find_model() -> str:
    for d in MODEL_DIRS:
        p = os.path.join(d, "deepseek41-moe.gguf")
        if os.path.exists(p):
            return p
    pytest.skip("test model not available: deepseek41-moe.gguf")


def text(tag: str, n: int) -> str:
    return " ".join(f"Conversation {tag} line {i}: the quick brown fox jumps over the lazy dog." for i in range(n))


def mk(log: str, extra: list[str], env: dict | None = None) -> ServerProcess:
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
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
    sp.extra_args = ["--parallel-max", str(SEATS), "--pool-static", "--prefill-chunk", "512"] + extra
    return sp


def complete(sp: ServerProcess, prompt: str, n: int, priority: str | None, out: dict, key: str) -> None:
    headers = {"X-Llama-Priority": priority} if priority else None
    t0 = time.time()
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": True, "n_probs": 5},
        headers=headers, timeout=1800)
    out[key] = dict(status=r.status_code, body=r.body, t0=t0, t1=time.time())


def busy_seats(sp: ServerProcess) -> int:
    body = sp.make_request("GET", "/slots").body
    slots = body["slots"] if isinstance(body, dict) else body
    return sum(1 for s in slots if s.get("is_processing"))


def wait_seats(sp: ServerProcess, n: int, timeout: float = 120) -> None:
    t0 = time.time()
    while busy_seats(sp) < n:
        assert time.time() - t0 < timeout, f"{n} seats never got busy"
        time.sleep(0.1)


def same_answer(a: dict, b: dict) -> None:
    assert a["content"] == b["content"]
    pa, pb = a["completion_probabilities"], b["completion_probabilities"]
    assert len(pa) == len(pb)
    for i, (x, y) in enumerate(zip(pa, pb)):
        assert [t["id"] for t in x["top_logprobs"]] == [t["id"] for t in y["top_logprobs"]], f"position {i}"
        assert [t["logprob"] for t in x["top_logprobs"]] == [t["logprob"] for t in y["top_logprobs"]], f"position {i}"


def run_order(flag: bool) -> dict:
    """four deep batch prefills on the seats, two more batch requests deferred, then an interactive one"""
    log = server_log_path()
    sp = mk(log, (["--seat-priority", "--seat-priority-max-parks", "0"] if flag else []))
    sp.start()
    out: dict = {}
    th = []
    try:
        def go(key, prompt, n, prio):
            t = threading.Thread(target=complete, args=(sp, prompt, n, prio, out, key))
            t.start()
            th.append(t)
        for i in range(SEATS):
            go(f"h{i}", text(f"h{i}", LONG), N_BATCH_PREDICT, "batch")
        wait_seats(sp, SEATS)
        time.sleep(0.5)
        go("q0", text("q0", LONG), N_BATCH_PREDICT, "batch")
        go("q1", text("q1", LONG), N_BATCH_PREDICT, "batch")
        time.sleep(0.5)
        go("i", "Once upon a time", 4, None)
        for t in th:
            t.join()
    finally:
        sp.stop()
    for k, v in out.items():
        assert v["status"] == 200, (k, v["body"])
    out["log"] = open(log).read()
    out["ends"] = sorted(out[f"h{i}"]["t1"] for i in range(SEATS))
    return out


def test_freed_seat_goes_to_the_interactive_request():
    r = run_order(True)
    # the first seat a holder frees goes to the interactive request, ahead of q0 and q1 deferred before it
    assert r["i"]["t1"] < r["ends"][1], "the interactive request waited for a second seat"
    assert "[seat-priority] batch task" not in r["log"]   # max-parks 0: the order alone


def test_control_freed_seat_goes_in_arrival_order():
    r = run_order(False)
    # arrival order: the first two freed seats go to q0 and q1, the interactive request gets the third
    assert r["i"]["t1"] > r["ends"][1]


def run_park(extra: list[str], env: dict | None = None, inter: int = 1, delay: float = 3.0) -> dict:
    """four deep batch prefills on the seats, then `inter` interactive requests one after another"""
    log = server_log_path()
    sp = mk(log, extra, env)
    sp.start()
    out: dict = {}
    th = []
    try:
        for i in range(SEATS):
            t = threading.Thread(target=complete, args=(sp, text(f"p{i}", LONG), N_BATCH_PREDICT, "batch", out, f"b{i}"))
            t.start()
            th.append(t)
        if inter > 0:
            wait_seats(sp, SEATS)
            time.sleep(delay)   # the prefill holding the pass has prompt in the KV
            for j in range(inter):
                complete(sp, f"Once upon a time {j}", 4, None, out, f"i{j}")
        for t in th:
            t.join()
    finally:
        sp.stop()
    for k, v in out.items():
        assert v["status"] == 200, (k, v["body"])
    out["log"] = open(log).read()
    return out


PARKED = re.compile(r"\[seat-priority\] batch task (\d+) parked at (\d+) of (\d+) prompt tokens \(park (\d+) of (\d+)\)")
RESUMED = re.compile(r"resumed prefill at (\d+) of (\d+) prompt tokens")


@pytest.fixture(scope="module")
def unparked() -> dict:
    return run_park(["--seat-priority"], inter=0)


def close_answer(a: dict, b: dict, tol: float = 1e-4) -> None:
    """four prefills share ubatches by arrival timing, so two unparked runs differ by ~1e-6 in logprob (A/A):
    greedy tokens and candidate ids must match, logprobs within that noise"""
    assert a["content"] == b["content"]
    for i, (x, y) in enumerate(zip(a["completion_probabilities"], b["completion_probabilities"])):
        assert [t["id"] for t in x["top_logprobs"]] == [t["id"] for t in y["top_logprobs"]], f"position {i}"
        for u, v in zip(x["top_logprobs"], y["top_logprobs"]):
            assert abs(u["logprob"] - v["logprob"]) < tol, f"position {i}"


def test_interactive_takes_a_batch_prefill_seat(unparked):
    r = run_park(["--seat-priority"])
    ttft = r["i0"]["t1"] - r["i0"]["t0"]
    first_batch = min(r[f"b{i}"]["t1"] for i in range(SEATS))
    # without the flag it waits for the first batch prefill to finish; with it, for a park and its own prefill
    assert r["i0"]["t1"] < first_batch, f"interactive waited {ttft:.1f} s, for a batch prefill to finish"
    assert ttft < 15.0, f"interactive waited {ttft:.1f} s"
    parks = PARKED.findall(r["log"])
    assert len(parks) == 1, parks
    _, done, total, _, _ = parks[0]
    assert 0 <= int(done) < int(total)
    # it resumes from what it had
    assert (done, total) in RESUMED.findall(r["log"]), RESUMED.findall(r["log"])
    for i in range(SEATS):
        close_answer(r[f"b{i}"]["body"], unparked[f"b{i}"]["body"])


def test_control_interactive_waits_for_a_batch_prefill(unparked):
    r = run_park([])
    first_batch = min(r[f"b{i}"]["t1"] for i in range(SEATS))
    assert r["i0"]["t1"] >= first_batch - 0.5, "interactive answered before any batch finished"


def prompt_done(sp: ServerProcess) -> int:
    body = sp.make_request("GET", "/slots").body
    slots = body["slots"] if isinstance(body, dict) else body
    return max((s.get("n_prompt_tokens", 0) for s in slots if s.get("is_processing")), default=0)


def run_one_seat(flag: bool, env: dict | None = None, depth: int = 0) -> dict:
    """one seat: a deep batch prefill, and with `flag` an interactive request that parks it half way"""
    log = server_log_path()
    sp = mk(log, [], env)
    sp.n_slots = 1
    sp.n_ctx = SEAT_CTX
    sp.extra_args = ["--parallel-max", "1", "--pool-static", "--prefill-chunk", "512"] + (["--seat-priority"] if flag else [])
    sp.start()
    out: dict = {}
    try:
        t = threading.Thread(target=complete, args=(sp, text("p0", LONG), N_BATCH_PREDICT, "batch", out, "b0"))
        t.start()
        if flag:
            wait_seats(sp, 1)
            time.sleep(3.0)
            t0 = time.time()
            while prompt_done(sp) < depth:
                assert time.time() - t0 < 300, "the prefill never got deep enough"
                time.sleep(0.05)
            complete(sp, "Once upon a time", 4, None, out, "i0")
        t.join()
    finally:
        sp.stop()
    out["log"] = open(log).read()
    return out


def test_parked_prefill_resumes_where_it_stopped():
    # one prefill alone has the same ubatch cuts parked or not (a park lands on a chunk boundary). Greedy tokens and
    # candidates are equal; logprobs differ by 1-2 ulp, as a resumed prefix does on e0ada7f22e with no park at all
    # (prefix reuse at 4096 against cold: 9.5e-7), so the bound is that class, not a new drift
    ref = run_one_seat(False)
    r = run_one_seat(True)
    parks = PARKED.findall(r["log"])
    assert len(parks) == 1, parks
    assert int(parks[0][1]) > 0
    assert (parks[0][1], parks[0][2]) in RESUMED.findall(r["log"])
    close_answer(r["b0"]["body"], ref["b0"]["body"], tol=1e-5)


def test_park_count_is_bounded(unparked):
    # max-parks 1 and six interactive requests in a row: each batch prefill gives its seat at most once, the rest wait
    r = run_park(["--seat-priority", "--seat-priority-max-parks", "1"], inter=6)
    parks = PARKED.findall(r["log"])
    per_task: dict = {}
    for tid, _, _, n, _ in parks:
        per_task[tid] = max(per_task.get(tid, 0), int(n))
    assert parks and all(n == 1 for n in per_task.values()), per_task
    assert len(per_task) == len(parks)
    for i in range(SEATS):
        close_answer(r[f"b{i}"]["body"], unparked[f"b{i}"]["body"])


def test_a_full_arena_says_not_now():
    # the host copy of a deep prefill is refused by a 2 MiB strict arena: nothing moves, the prefill keeps its seat
    # and continues, the interactive request waits for it, and the answer is the unparked one exactly
    env = {"LLAMA_STATE_BUF_ARENA_MIB": "2", "LLAMA_STATE_BUF_ARENA_STRICT": "1"}   # one 2 MiB granule
    ref = run_one_seat(False, env)
    r = run_one_seat(True, env, depth=4096)   # ~2.4 MiB of state
    assert "cannot leave the pool now" in r["log"]
    assert not PARKED.findall(r["log"])
    assert r["i0"]["status"] == 200
    same_answer(r["b0"]["body"], ref["b0"]["body"])


PREAMBLE = ("You are a careful assistant. Effort: 75 (range 1-100, the higher the value, the more thorough the "
            "reasoning). Answer in one short sentence. ") * 4


def run_burst(extra: list[str]) -> dict:
    """the production shape of the re-take: four deep batch prefills hold the seats, then three interactive requests
    in a burst whose shared preamble sits only on disk, so each launch first waits for a read off the loop"""
    log = server_log_path()
    sp = mk(log, extra)
    sp.cache_ram = 2
    sp.slot_save_path = take_tmpdir("seat-l2-")
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = 0
    sp.start()
    out: dict = {}
    th = []
    try:
        # the preamble's record, pushed out of the 2 MiB RAM tier to disk by neighbours
        complete(sp, PREAMBLE, 1, "batch", out, "warm")
        for k in range(8):
            complete(sp, text(f"n{k}", 25), 1, "batch", out, f"n{k}")
        for i in range(SEATS):
            t = threading.Thread(target=complete, args=(sp, text(f"p{i}", LONG), N_BATCH_PREDICT, "batch", out, f"b{i}"))
            t.start()
            th.append(t)
        wait_seats(sp, SEATS)
        time.sleep(3.0)
        burst = [threading.Thread(target=complete, args=(sp, PREAMBLE + f"Question {j}: what is {j} plus {j}?", 4,
                                                          None, out, f"i{j}")) for j in range(3)]
        for t in burst:
            t.start()
        for t in burst + th:
            t.join()
    finally:
        sp.stop()
    for k, v in out.items():
        assert v["status"] == 200, (k, v["body"])
    out["log"] = open(log).read()
    return out


def test_a_park_seats_the_request_that_asked_for_it():
    # the seat a park frees is the asker's: it is not retaken by a parked batch prefill while the asker's read
    # completes, so each interactive request parks at most one batch prefill and is answered within one park
    r = run_burst(["--seat-priority"])
    assert "off the loop" in r["log"], "precondition: no interactive launch waited for a disk read"
    parks = PARKED.findall(r["log"])
    askers = re.findall(r"\(park \d+ of \d+\) for interactive task (\d+)", r["log"])
    assert len(askers) == len(set(askers)), f"an interactive request parked twice: {askers}"
    # and the seat its park emptied is not retaken by a parked batch prefill before the asker is seated
    held: dict = {}
    for line in r["log"].splitlines():
        m = re.search(r"slot seat_priorit: id +(\d+) .*\) for interactive task (\d+)", line)
        if m:
            held[m.group(1)] = m.group(2)
            continue
        m = re.search(r"launch_slot_: id +\d+ \| task (\d+) \| processing task", line)
        if m:
            held = {k: v for k, v in held.items() if v != m.group(1)}
            continue
        m = re.search(r"seat_acquire: id +(\d+) \| task (\d+) \| resumed prefill", line)
        if m:
            assert m.group(1) not in held, f"batch {m.group(2)} retook seat {m.group(1)} emptied for {held[m.group(1)]}"
    assert len(parks) <= 3, parks
    first_batch = min(r[f"b{i}"]["t1"] for i in range(SEATS))
    for j in range(3):
        assert r[f"i{j}"]["t1"] < first_batch, f"interactive {j} waited for a batch prefill"
