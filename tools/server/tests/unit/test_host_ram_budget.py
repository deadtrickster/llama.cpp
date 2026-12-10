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

import pytest

from utils import *

POOL = 1536           # cells: both conversations together oversubscribe it, so one is suspended mid-flight,
                      # while each alone still fits - a generation the pool can never hold to its full ask
N_PREDICT = 768
BUDGET_MIB = 1        # far below what two conversations' state buffers map, so the pass must act

HOST_BUDGET = re.compile(r"\[host-ram\] mapped ([0-9.]+) MiB of a (\d+) MiB budget \(live ([0-9.]+), "
                         r"pooled ([0-9.]+), staging ([0-9.]+)\): answering ([0-9.]+) MiB")
WRITTEN = re.compile(r"\[host-ram\] wrote task (\d+)'s ([0-9.]+) MiB suspended state down")
RESTORED = re.compile(r"restored task (\d+) under sequence \d+")

# what the tier says after a write whose rows went to the packs: N of M groups new, the rest already there
ROW_GROUPS = re.compile(r"\+ (\d+) of (\d+) row groups new")

# the resume that reads a grouped record's payload as if it were a whole state: the section table of a partial
# names cells that are not there, and the install of that blob is what fails
AGNOSTIC_CELL = re.compile(r"invalid seq_id-agnostic kv cell")
RESTORE_FAIL  = re.compile(r"restore: failed to restore (target|draft) KV state")

# one pass of a resume that could not be given room. On a busy box this is printed once per loop iteration per
# suspended generation, which is how one production lifetime came to hold half a million of them
NO_ROOM = re.compile(r"more do not fit \(resuming a suspended generation\)")

# the budget naming the deficit it could not pay, and why
UNPAID = re.compile(r"\[host-ram\] ([0-9.]+) MiB of that is left unpaid")

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


# The grouped arm (test_a_record_split_into_row_groups_comes_back...) is opt-in and needs a model of its own:
# the row-group splitter needs a KV that *has* row groups, tinygemma3 has none, and the 256-token qwen4exp-moe
# that does cannot be oversubscribed. See that test for the geometry it expects; GROUP_* are its ask.
GROUP_POOL    = 512
GROUP_PREDICT = 200
GROUP_TOKENS  = 32


def budget_server(cache_dir: str, log: str, *, budget_mib, shed: bool = True, model_file: str | None = None,
                  n_ctx: int | None = None, **flags) -> ServerProcess:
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
    sp.cache_disk = 512
    sp.cache_wt_tokens = 0         # the eviction path: an entry is born spilled, so rung 1 has no candidate
    sp.slot_save_path = cache_dir
    sp.host_ram_budget_mib = budget_mib
    sp.host_ram_shed_generation = shed
    if model_file is not None:
        # a model the tier can split into row groups (see the grouped test): a local file, not a hub pull
        sp.model_file = model_file
        sp.model_hf_repo = None
        sp.model_hf_file = None
        sp.model_alias = os.path.basename(model_file)
    if n_ctx is not None:
        sp.n_ctx = n_ctx
    if os.environ.get("LLAMA_TESTS_NO_SHED_ARG") == "1":
        # a server with no --host-ram-shed-generation yet: the same workload, rung 2 unconditionally, which is what
        # the red arm of the flag's test needs
        sp.host_ram_shed_generation = None
    for k, v in flags.items():
        setattr(sp, k, v)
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


def run_arm(tmp_path, name: str, budget_mib, *, shed: bool = True, **flags) -> tuple[str, dict, dict]:
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / f"{name}.log")
    server = budget_server(cache_dir, log, budget_mib = budget_mib, shed = shed, **flags)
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


def test_the_budget_leaves_the_suspended_generations_alone_without_the_flag(tmp_path):
    """Rung 2 is the only rung that can cost a conversation, so --host-ram-budget-mib alone must not take it: the
    pass reports the ceiling, gives back what the records hold, and says what it could not pay and why."""
    text, a, b = run_arm(tmp_path, "no_shed", BUDGET_MIB, shed = False)

    assert a.status_code == 200 and b.status_code == 200, (
        f"a request failed: A {a.status_code}, B {b.status_code}")

    assert "offloaded sequence" in text, "the pool never suspended a generation: the control proves nothing"
    assert HOST_BUDGET.findall(text), "the budget pass never reported itself over the ceiling"
    assert not WRITTEN.findall(text), (
        "a suspended generation was written down without --host-ram-shed-generation: " + "\n".join(
            l for l in text.splitlines() if "[host-ram]" in l)[-1500:])
    assert UNPAID.findall(text), "the pass said nothing about the deficit it left unpaid"

    for arm, body in (("A", a), ("B", b)):
        assert body.body["timings"]["predicted_n"] == N_PREDICT, (
            f"{arm} was cut short at {body.body['timings']['predicted_n']} of {N_PREDICT} tokens")


def test_a_record_split_into_row_groups_comes_back_through_its_rows(tmp_path):
    """Production's shape: --cache-record-shape grouped (the default) with --cache-group-tokens set, so spill()
    puts the state's rows in the packs and keeps only what a span cannot carry in the record's payload. The resume
    of a generation the budget wrote down must install that record the way a cached prompt's restore does - through
    the row groups. It does not: it hands the partial payload to the whole-state reader, which reads cell ids out of
    the framing and refuses (darwin-0, 2026-12-09: 8 write-downs, 1090 failed restores of the same 68777192 bytes,
    846 'invalid seq_id-agnostic kv cell').

    This needs a model whose KV has row groups AND whose context is long enough that two conversations overflow the
    KV pool, because the case only exists once the budget has a suspended generation to write down. The one model
    here that has row groups, .test-models/qwen4exp-moe.gguf (it logs "+ 7 of 7 row groups new"), is trained on 256
    tokens, so the server clamps the context there and no conversation can oversubscribe the pool - rung 2 never
    runs, and the test would assert about nothing. So it is opt-in: point LLAMA_TESTS_GROUPED_MODEL at a real
    row-group model (any production-shaped one) and it runs both arms."""
    model = os.environ.get("LLAMA_TESTS_GROUPED_MODEL")
    if not model:
        pytest.skip("needs a row-group model with a context long enough to oversubscribe the pool; "
                    "set LLAMA_TESTS_GROUPED_MODEL=/path/to/model.gguf")
    if not os.path.exists(model):
        pytest.skip(f"test model with row groups not available: {model}")

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "grouped.log")

    server = budget_server(cache_dir, log, budget_mib = BUDGET_MIB, model_file = model, n_ctx = GROUP_POOL,
                           cache_dirs = [str(tmp_path / "packs")], cache_group_tokens = GROUP_TOKENS,
                           n_batch = 32, n_ubatch = 32, n_predict = GROUP_PREDICT)
    server.start(timeout_seconds = 180)
    try:
        wait_ready(server)
        out = {}

        def run(name: str, prompt: str, id_slot: int) -> None:
            out[name] = server.make_request("POST", "/completion", data = {
                "prompt": prompt, "n_predict": GROUP_PREDICT, "temperature": 0.0,
                "ignore_eos": True, "cache_prompt": True, "id_slot": id_slot})

        ta = threading.Thread(target = run, args = ("a", prompt_of(server, 200), 0))
        tb = threading.Thread(target = run, args = ("b", prompt_of(server, 40), 1))
        ta.start()
        tb.start()
        ta.join(timeout = 300)
        tb.join(timeout = 300)
        assert not ta.is_alive() and not tb.is_alive(), "a request never returned"
        time.sleep(0.5)
        with open(log, errors = "replace") as f:
            text = f.read()
    finally:
        server.stop()

    a, b = out["a"], out["b"]
    assert a.status_code == 200 and b.status_code == 200, (
        f"a request failed: A {a.status_code}, B {b.status_code}")

    written = WRITTEN.findall(text)
    assert written, "rung 2 never ran, so this proves nothing: " + (
        "\n".join(l for l in text.splitlines() if "[host-ram]" in l)[-1500:])

    # precondition: the record the write-down landed is really the grouped shape, or the case is the one above
    groups = ROW_GROUPS.findall(text)
    assert groups, "the tier wrote no row groups, so the write-down's record is a whole state: " + (
        "\n".join(l for l in text.splitlines() if "row group" in l or "written whole" in l)[-1500:])

    task_id = written[0][0]

    # the two lines the wrong reader produces, in that order: the garbage cell ids, then the refused install
    assert not AGNOSTIC_CELL.findall(text), (
        f"task {task_id}'s record was parsed as a whole state: " + "\n".join(
            l for l in text.splitlines() if "agnostic" in l)[:600])
    assert not RESTORE_FAIL.findall(text), (
        f"task {task_id} was written down and its record would not install: " + "\n".join(
            l for l in text.splitlines() if "failed to restore" in l)[:600])

    assert re.search(rf"restored task {task_id} under sequence \d+", text), (
        f"task {task_id} was written down and never resumed from its grouped record")

    for arm, body in (("A", a), ("B", b)):
        assert body.body["timings"]["predicted_n"] == GROUP_PREDICT, (
            f"{arm} was cut short at {body.body['timings']['predicted_n']} of {GROUP_PREDICT} tokens")


def test_a_resume_that_cannot_ever_get_room_answers_its_client_with_the_server_quiet(tmp_path):
    """A resume that can never get room still answers its client, with the server quiet.

    When nothing is processing and no other sequence is mid-flight, a refused resume takes the branch that says
    "will retry once" and then, on the next attempt, answers the client with an error. The case worth pinning is
    that the client IS answered: no second request is sent here, so the answer can only come from a pass the
    server ran for its own reasons.

    It passes on the pre-backoff build too - checked, same shape, same markers - so it is a guard and not a red
    test for anything in this branch. The reason it passes on both: the refused sequence's task stays in the
    queue's deferred set, and a non-empty queue is what the wait predicate tests, so passes keep arriving and
    the retry lands. What would make this go red is a change to that - the deferral allowed to sleep, or the
    retry moved behind a timer nothing rings.

    The wall is the same fake as the spin test (LLAMA_SERVER_POOL_SELFTEST prices the device-less CPU buffer type
    as a device of a given size): it holds the pool the server starts with and leaves nothing free, so the
    suspended state never fits an empty pool either. B is the only thing running; when it finishes the server is
    quiet, and A must still be answered - by a pass of the server's own, not by a request this test does not
    send."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "strand.log")

    sp = budget_server(cache_dir, log, budget_mib = None)
    sp.pool_static = False              # an elastic pool that is asked to grow, and told no
    # The wall goes BETWEEN B's ask and A's. tinygemma3 costs ~16 KiB per cell, so 14 MiB is ~896 cells: B
    # (20 tokens + 768 generated, ~788) fits and runs to its end, A (300 + 768, ~1068) never fits - not even in an
    # empty pool. That is what makes the resume fail while nothing else runs. A wall above both asks, which is what
    # I had first, just lets the pool shrink when B lets go and A's resume succeeds: no strand, no case, nothing
    # proven
    sp.env["LLAMA_SERVER_POOL_SELFTEST"] = "14:0"
    sp.start(timeout_seconds = 120)
    try:
        wait_ready(sp)

        out = {}

        def run(name: str, prompt: str, id_slot: int, n_predict: int) -> None:
            out[name] = sp.make_request("POST", "/completion", data = {
                "prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                "ignore_eos": True, "cache_prompt": True, "id_slot": id_slot})

        ta = threading.Thread(target = run, args = ("a", prompt_of(sp, 300), 0, N_PREDICT))
        # the two_deep shape, which is the one that really suspends someone: A's 300-token prompt plus a full
        # generation and B's own full generation together exceed what the fake lets the pool reach, so one of them is
        # pushed off mid-decode. B started generating first, so B is the one that finishes first - and once it has,
        # nothing is running, while under the fake the pool's free figure never recovers (it is the budget minus what
        # the pool SIZE costs, not minus what anyone is holding). A's resume therefore goes on failing with nobody
        # running, which is exactly the branch that had no wake
        tb = threading.Thread(target = run, args = ("b", prompt_of(sp, 20), 1, N_PREDICT))
        ta.start()
        tb.start()

        tb.join(timeout = 240)
        assert not tb.is_alive(), "the short-prompt request never returned: the fixture is not the one the test needs"

        time.sleep(1.0)
        with open(log, errors = "replace") as f:
            warm = f.read()
        # precondition: something really was suspended, or there is no resume here to strand
        assert "offloaded sequence" in warm, (
            "the pool never suspended a generation, so there is no resume to strand: " + "\n".join(
                l for l in warm.splitlines() if "pool" in l or "suspend" in l)[-1500:])

        # B is done and nothing else was sent: the server is quiet, and A's resume is the only work there is
        ta.join(timeout = 30)
        assert not ta.is_alive(), (
            "A was never answered with the server quiet: its retry is waiting for a request that does not come. "
            "The strand is the !may_wait branch arming nothing - see resume_backoff_due().")

        time.sleep(0.5)
        with open(log, errors = "replace") as f:
            text = f.read()
    finally:
        sp.stop()

    a = out["a"]
    # an answer is the point; which answer depends on whether any room ever appeared
    assert a.status_code in (200, 500, 503), f"A got {a.status_code}, not an answer"
    assert "will retry once" in text, (
        "the branch under test never ran, so this proves nothing: " + "\n".join(
            l for l in text.splitlines() if "resume" in l or "stays at" in l)[-1500:])
    assert "giving up" in text or a.status_code == 200, (
        "the retry never landed: the client was answered by something other than the pass the wake is supposed "
        "to run: " + "\n".join(l for l in text.splitlines() if "resume" in l)[-1500:])
