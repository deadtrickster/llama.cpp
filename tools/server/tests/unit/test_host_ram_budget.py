"""
--host-ram-budget-mib is one ceiling over everything the server maps for state: live + pooled + staging,
the same figure the [mem] line prints. The class with no budget of its own is a suspended generation's
copy, so over the budget the server writes the oldest one down to a record of its own, drops its bytes,
and reads them back when the resume comes - the conversation pays a read, never a loss.

Flag off (the default): no [host-ram] line at all, nothing is written down. The two tests below are the
same workload with the flag on and off.
"""
import os
import re
import threading
import time

from utils import *

POOL = 1536           # cells: both conversations together oversubscribe it, so one is suspended mid-flight,
                      # while each alone still fits - a generation the pool can never hold to its full ask
N_PREDICT = 768
BUDGET_MIB = 1        # far below what two conversations' state buffers map, so the pass must act

HOST_BUDGET = re.compile(r"\[host-ram\] mapped ([0-9.]+) MiB of a (\d+) MiB budget \(live ([0-9.]+), "
                         r"pooled ([0-9.]+), staging ([0-9.]+)\): answering ([0-9.]+) MiB")
WRITTEN = re.compile(r"\[host-ram\] wrote task (\d+)'s ([0-9.]+) MiB suspended state down")
RESTORED = re.compile(r"restored task (\d+) under sequence \d+")

# one pass of a resume that could not be given room. On a busy box this is printed once per loop iteration per
# suspended generation, which is how one production lifetime came to hold half a million of them
NO_ROOM = re.compile(r"more do not fit \(resuming a suspended generation\)")

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def budget_server(cache_dir: str, log: str, *, budget_mib) -> ServerProcess:
    # tinygemma3's state copy is megabytes, so a 1 MiB ceiling is far below it and the pass must act;
    # a stories260K-sized model maps too little state for any MiB-valued ceiling to ever be crossed
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 4
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.kv_unified = True
    sp.pool_static = True          # the elastic pool would grow instead of suspending
    sp.pool_admit = "quantum"      # the policy that takes a running generation for room
    sp.n_predict = N_PREDICT
    sp.temperature = 0.0
    sp.cache_ram = 100             # a tier the suspended state can be written into
    sp.cache_tier_disk_mib = 512
    sp.cache_wt_tokens = 0         # the eviction path: an entry is born spilled, so rung 1 has no candidate
    sp.slot_save_path = cache_dir
    sp.host_ram_budget_mib = budget_mib
    sp.log_path = log
    sp.env = {
        "CUDA_VISIBLE_DEVICES": "",
        "LLAMA_SERVER_MEM_LOG_MS": "200",
        "LLAMA_SERVER_HOST_BUDGET_MS": "100",   # the pass, once a second in production
        "LLAMA_STATE_BUF_POOL_MIB": "0",        # nothing pooled: the budget is only what is in use
    }
    return sp


def prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data = {"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data = {
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def two_deep(server: ServerProcess) -> tuple[dict, dict]:
    """A ~300-token generation on slot 0 and a ~20-token one on slot 1, both asked for more than the pool
    holds: the ladder suspends one of them mid-flight with a copy, which is the state the budget sheds."""
    out = {}

    def run(name: str, prompt: str, id_slot: int) -> None:
        out[name] = server.make_request("POST", "/completion", data = {
            "prompt": prompt, "n_predict": N_PREDICT, "temperature": 0.0,
            "ignore_eos": True, "cache_prompt": True, "id_slot": id_slot})

    ta = threading.Thread(target = run, args = ("a", prompt_of(server, 300), 0))
    tb = threading.Thread(target = run, args = ("b", prompt_of(server, 20), 1))
    ta.start()
    tb.start()
    ta.join(timeout = 300)
    tb.join(timeout = 300)
    assert not ta.is_alive() and not tb.is_alive(), "a request never returned"
    return out["a"], out["b"]


def run_arm(tmp_path, name: str, budget_mib) -> tuple[str, dict, dict]:
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / f"{name}.log")
    server = budget_server(cache_dir, log, budget_mib = budget_mib)
    server.start(timeout_seconds = 120)
    try:
        wait_ready(server)
        a, b = two_deep(server)
        time.sleep(0.5)   # let the log worker catch up before the file is read
        with open(log, errors = "replace") as f:
            text = f.read()
    finally:
        server.stop()
    return text, a, b


def test_the_host_budget_writes_the_oldest_suspended_generation_down(tmp_path):
    """With the flag on and a budget far below what two conversations map, the pass writes the suspended
    generation down and gives its bytes back - and the generation is still resumed, from its record."""
    text, a, b = run_arm(tmp_path, "on", BUDGET_MIB)

    assert a.status_code == 200 and b.status_code == 200, (
        f"a request failed: A {a.status_code}, B {b.status_code}")

    # precondition: something really was suspended mid-flight, or there was nothing for rung 2 to write down
    assert "offloaded sequence" in text, (
        "the pool never suspended a generation, so the budget had no copy to shed: " +
        "\n".join(l for l in text.splitlines() if "pool" in l or "suspend" in l)[-2000:])

    budgets = HOST_BUDGET.findall(text)
    assert budgets, "the budget pass never reported itself over the ceiling"

    written = WRITTEN.findall(text)
    assert written, "no suspended generation was written down: rung 2 never ran" + (
        "\n[host-ram] lines: " + "\n".join(l for l in text.splitlines() if "[host-ram]" in l))

    # and the state the shed took came back for the resume: the bytes were gone, so it can only have been read
    task_id, mib = written[0]
    assert mib and float(mib) > 0, f"the write-down named no bytes: {written[0]}"
    assert re.search(rf"restored task {task_id} under sequence \d+", text), (
        f"task {task_id} was written down and never resumed from its record")

    # both conversations completed in full: a budget may cost a read, never a generation
    for arm, body in (("A", a), ("B", b)):
        assert body.body["timings"]["predicted_n"] == N_PREDICT, (
            f"{arm} was cut short at {body.body['timings']['predicted_n']} of {N_PREDICT} tokens: {body.body['timings']}")


def test_with_the_flag_off_nothing_is_written_down_and_nothing_changes(tmp_path):
    """The default path does not move: no pass, no line, no write-down. Same workload, same two answers."""
    text, a, b = run_arm(tmp_path, "off", None)

    assert a.status_code == 200 and b.status_code == 200, (
        f"a request failed: A {a.status_code}, B {b.status_code}")

    assert "offloaded sequence" in text, "the pool never suspended a generation: the control proves nothing"
    assert not HOST_BUDGET.findall(text), "the budget pass ran with --host-ram-budget-mib unset"
    assert not WRITTEN.findall(text), "a suspended generation was written down with the flag off"

    for arm, body in (("A", a), ("B", b)):
        assert body.body["timings"]["predicted_n"] == N_PREDICT, (
            f"{arm} was cut short at {body.body['timings']['predicted_n']} of {N_PREDICT} tokens")


def test_a_resume_that_cannot_be_given_room_waits_instead_of_spinning(tmp_path):
    """A suspended generation is retried until the pool can hold it, and while anything else runs the wait is a
    legitimate one. What it must not be is one attempt per loop iteration: production prints about one refusal a
    second per replica at idle, a stretch of one replica's log holds 560814 of them from a build with nothing
    between the tries, and the requests that could have run compete with the retry for the same passes. The wait
    backs off.

    The wall is faked with LLAMA_SERVER_POOL_SELFTEST, which prices the device-less CPU buffer type as a device of
    a given size (the same hook test_pool_elastic.py uses): tinygemma3 costs ~16 KiB per cell, so a 24 MiB device
    holds the 1536-cell pool the server starts with and refuses every grow past it - the resume asks for room, the
    device says no, forever. Without the fake, a CPU resize always succeeds and the case never arises."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "spin.log")

    sp = budget_server(cache_dir, log, budget_mib = None)
    sp.pool_static = False              # an elastic pool that is asked to grow, and told no
    sp.env["LLAMA_SERVER_POOL_SELFTEST"] = "24:0"
    sp.start(timeout_seconds = 120)
    try:
        wait_ready(sp)
        a, b = two_deep(sp)
        time.sleep(0.5)
        with open(log, errors = "replace") as f:
            text = f.read()
    finally:
        sp.stop()

    waits = NO_ROOM.findall(text)
    assert waits, "the pool never refused a resume, so the wait is not being exercised: " + "\n".join(
        l for l in text.splitlines() if "stays at" in l)[-1500:]

    # one generation waiting for room is worth a handful of attempts over the minutes it waits, not one per pass
    assert len(waits) < 100, (
        f"{len(waits)} refused resume attempts in one wait: the retry is not backing off")

    # and nothing is left waiting forever: both requests are answered, whether or not the room ever appeared
    assert a.status_code in (200, 503) and b.status_code in (200, 503), (
        f"a request was not answered: A {a.status_code}, B {b.status_code}")
    ok = [body for resp, body in ((a, a.body), (b, b.body)) if resp.status_code == 200]
    assert ok, "neither conversation was served: " + "\n".join(
        l for l in text.splitlines() if "resume" in l or "giving up" in l)[-1500:]
    assert max(body["timings"]["predicted_n"] for body in ok) == N_PREDICT, (
        "the generation that could be seated was cut short: " +
        str([body["timings"] for body in ok]))
