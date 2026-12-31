import os
import re
import threading
import time

import pytest
from utils import *

# Returning turns that re-prefilled under load: a sequence handed over before it was on disk, a tip record staged
# past --cache-tier-wt-stage-mib and refused by the strict arena, a rewritten record that lost its checkpoint states.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

SYSTEM = "You are a careful assistant with a long and detailed set of instructions. " * 4
OTHER_SYSTEM = "Completely unrelated rules about gardening, soil, and the watering of tomatoes. " * 4
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
SNOW = "Snow fell on the mountain pass and the road closed for the night before the trucks came. "

DEPTHS = re.compile(r"restored \d+ checkpoint states? with the entry \((\d+) tokens\).*record depths:(.*)")
PUNCHED = re.compile(r"punched ([0-9.]+) MiB of checkpoint states no record names")
WAITED = re.compile(r"tokens that are not on disk yet: the task waits while they are written")
NOT_NOW = re.compile(r"are not on disk yet and a seat is busy: written in pieces")
RECORD_LANDED = re.compile(r"poll_writes:  - L2: wrote through\s+(\d+) tokens")

# a decode step of this model on CPU is a few ms: a gap past this is the server thread doing something else
STEP_BUDGET_S = 0.1

# small enough that a whole conversation's rows do not fit one stage, large enough for its pieces
ARENA = {"LLAMA_STATE_BUF_ARENA_MIB": "16", "LLAMA_STATE_BUF_ARENA_STRICT": "1"}


def make_server(cache_dir: str, log: str, *args: str, env: dict | None = None, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    # what these cases measure is a state that is not on disk when its seat is wanted: the turn's id is handed out at
    # once, without the durable tip record that would put it there
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_DELTA_DURABLE_MS": "0", **(env or {})}
    sp.extra_args = list(args)
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def deep_server(cache_dir: str, log: str, *args: str, env: dict | None = None, **kw) -> ServerProcess:
    """A seat deep enough that its rows are several stages of --cache-tier-wt-stage-mib, and no RAM tier to hold a
    released state: what is not on disk is lost"""
    kw = {"n_ctx": 4096, "override_kv": "qwen4exp.context_length=int:4096", "cache_ram": 0,
          "cache_wt_tokens": 0, "cache_wt_stage_mib": 1, "n_ctx_checkpoints": 4, "checkpoint_min_step": 1024, **kw}
    return make_server(cache_dir, log, *args, env=env, **kw)


def chat(server: ServerProcess, messages: list[dict]) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "n_predict": 8, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def n_tokens(server: ServerProcess, messages: list[dict]) -> int:
    res = server.make_request("POST", "/apply-template", data={"messages": messages})
    assert res.status_code == 200
    res = server.make_request("POST", "/tokenize", data={"content": res.body["prompt"], "parse_special": True})
    assert res.status_code == 200
    return len(res.body["tokens"])


def kill(server: ServerProcess) -> None:
    """no flush at exit: what is on disk is what the serving path wrote"""
    server.process.kill()
    server.process.wait()
    server.stop()


def test_a_released_sequence_reaches_the_disk_before_its_cells_change_hands(tmp_path):
    """A deep conversation leaves its only seat to a new one that shares its preamble. Nothing of it is on disk (no
    reply-end write), and its save is over the stage cap: the new conversation waits while it is written in pieces,
    and the first conversation's next turn restores instead of re-prefilling from the preamble."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", env=ARENA)
    server.start()
    try:
        first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 200}]
        r = chat(server, first)
        n_first = n_tokens(server, first)
        # shares the preamble with the first and nothing past it: it takes the first's sequence
        chat(server, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW}])
        n_pre = n_tokens(server, [{"role": "system", "content": SYSTEM}])

        again = first + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                         {"role": "user", "content": "And then?"}]
        out = chat(server, again)
    finally:
        server.stop()

    text = open(log).read()
    assert n_first > 3000, n_first
    assert out["timings"]["cache_n"] >= n_first - 64, (out["timings"], n_first, n_pre)
    assert WAITED.search(text), "the takeover did not wait for the released sequence"


def test_a_tip_record_over_the_stage_cap_is_written_in_pieces(tmp_path):
    """The reply-end record at the conversation's tip covers every window the seat has not written. Over
    --cache-tier-wt-stage-mib it goes in pieces the strict arena can place; one stage of all of them is refused, and
    a restart without a flush then finds no record."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 200}]

    server = deep_server(cache_dir, log, "--cache-tier-record-at-tip", env=ARENA)
    server.start()
    try:
        r = chat(server, first)
        n_first = n_tokens(server, first)
        time.sleep(1.5)   # the pieces land one after another, each waking the loop for the next
    finally:
        kill(server)

    text = open(log).read()
    assert "rows only" in text, "the tip record was not split at the stage cap"

    log2 = str(tmp_path / "again.log")
    server = deep_server(cache_dir, log2)
    server.start()
    try:
        again = first + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                         {"role": "user", "content": "And then?"}]
        out = chat(server, again)
    finally:
        server.stop()

    assert out["timings"]["cache_n"] >= n_first - 64, (out["timings"], n_first)


def test_a_record_rewritten_after_a_restore_keeps_its_checkpoint_states(tmp_path):
    """A record with several checkpoint states is restored after a restart, reading two of them; the turn's own record
    rewrites it. It must still name every state, or the next start punches them and the lookup skips the record."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    turns = ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]

    server = make_server(cache_dir, str(tmp_path / "seed.log"))
    server.start()
    try:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX}]
        for t in turns:
            r = chat(server, messages)
            messages = messages + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                                   {"role": "user", "content": t}]
        chat(server, messages)
        chat(server, [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Weeds? " + FOX}])
    finally:
        server.stop()

    depths = []
    punched = []
    for i in range(2):
        log = str(tmp_path / f"restart{i}.log")
        server = make_server(cache_dir, log)
        server.start()
        try:
            chat(server, messages)
            time.sleep(0.5)
        finally:
            server.stop()
        text = open(log).read()
        depths.append(DEPTHS.findall(text))
        punched.append(PUNCHED.findall(text))

    assert depths[0] and len(depths[0][0][1].split("[n=")) - 1 >= 3, depths
    assert depths[1] == depths[0], depths
    assert not punched[1], punched




def test_a_forced_eviction_over_the_stage_cap_keeps_the_conversation_and_the_cadence(tmp_path):
    """A new conversation needs the id of a deep one that is not on disk, its record is over --cache-tier-wt-stage-mib
    and the strict arena is busy with writes in flight, while the other seat generates. The forced eviction is told
    "not now": the deep conversation is written in pieces as the writes land, the new one waits for that, and the
    generating seat keeps its cadence - no piece is waited for on the server thread, and nothing is dropped."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # every write takes 500 ms, so the arena stays full of staged pieces for seconds; two seats and two ids, so the
    # new conversation can only have the deep one's
    env = {**ARENA, "LLAMA_SERVER_L2_WRITE_DELAY_MS": "500"}
    server = deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", env=env, n_slots=2, seq_max=2,
                         n_predict=None)
    server.start()

    window = threading.Event()
    gaps: list[float] = []

    def generate() -> None:
        last = None
        for _ in server.make_stream_request("POST", "/completion", data={
                "prompt": "Once upon a time", "n_predict": 1200, "ignore_eos": True, "stream": True,
                "temperature": 0.0, "cache_prompt": False, "id_slot": 0}):
            now = time.time()
            if last is not None and window.is_set():
                gaps.append(now - last)
            last = now

    deep = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 100}]
    other = [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW}]
    th = None
    try:
        r = server.make_request("POST", "/v1/chat/completions", data={
            "messages": deep, "n_predict": 8, "cache_prompt": True, "id_slot": 1})
        assert r.status_code == 200, r.body
        n_deep = n_tokens(server, deep)

        th = threading.Thread(target=generate)
        th.start()
        time.sleep(0.3)

        window.set()
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": other, "n_predict": 8, "cache_prompt": True, "id_slot": 1}, timeout=120)
        window.clear()
        assert res.status_code == 200, res.body
        th.join(timeout=120)

        # the next turn reads the record through the same 16 MiB arena the writes in flight hold: let them land, or
        # the read is refused for room and this case measures the arena instead of the eviction
        deadline = time.time() + 30
        while time.time() < deadline and any(f.endswith(".tmp") for f in os.listdir(cache_dir)):
            time.sleep(0.05)

        again = deep + [{"role": "assistant", "content": r.body["choices"][0]["message"]["content"]},
                        {"role": "user", "content": "And then?"}]
        out = server.make_request("POST", "/v1/chat/completions", data={
            "messages": again, "n_predict": 8, "cache_prompt": True}, timeout=120)
        assert out.status_code == 200, out.body
    finally:
        window.clear()
        if th is not None:
            th.join(timeout=120)
        server.stop()

    text = open(log).read()
    assert "conversation lost" not in text, "the forced eviction dropped the deep conversation"
    assert out.body["timings"]["cache_n"] >= n_deep - 64, (out.body["timings"], n_deep)
    assert gaps, "the generating seat produced nothing while the new conversation took the id"
    assert max(gaps) < STEP_BUDGET_S, (
        f"the generating seat stood still {max(gaps) * 1000:.0f} ms while the evicted record was written "
        f"(budget {STEP_BUDGET_S * 1000:.0f} ms, {len(gaps)} steps)")
    assert NOT_NOW.search(text), "the eviction did not meet a busy seat with its record unwritten: nothing is proven"


def arena_held_turn(tmp_path, extra_env: dict | None = None, **kw) -> tuple[dict, int, str]:
    """A returning conversation's record is on disk, and the state arena has no room to read it while another
    conversation's write is in flight (LLAMA_SERVER_L2_READ_ARENA_HELD makes a write in flight hold it)"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    env = {"LLAMA_SERVER_L2_READ_ARENA_HELD": "1", "LLAMA_SERVER_L2_WRITE_DELAY_MS": "1500"}
    env.update(extra_env or {})
    # the record a conversation writes is its release's: a reply-end record is adopted (and waited for) by that
    # release, and a write already landed leaves the arena free for the returning conversation's read, which is
    # the read this hook is about
    server = deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", env=env, seq_max=1, **kw)
    server.start()

    def writes_settled() -> None:
        deadline = time.time() + 30
        while time.time() < deadline and any(f.endswith(".tmp") for f in os.listdir(cache_dir)):
            time.sleep(0.05)

    try:
        first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 15}]
        r = chat(server, first)
        n_first = n_tokens(server, first)
        writes_settled()

        # another conversation takes the only seat; its reply-end record is still being written when the first returns
        chat(server, [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW}])

        again = first + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                         {"role": "user", "content": "And then?"}]
        out = chat(server, again)
    finally:
        server.stop()

    text = open(log).read()
    assert "no room in the state arena for this restore now" in text, \
        "precondition: the read never met a full arena, nothing is proven"
    return out, n_first, text


def test_a_restore_without_arena_room_waits_instead_of_prefilling(tmp_path):
    """The turn waits for the landing that gives the arena back, and restores."""
    out, n_first, _ = arena_held_turn(tmp_path)
    assert out["timings"]["cache_n"] >= n_first - 64, (
        f"the turn prefilled instead of waiting for arena room: {out['timings']}, conversation {n_first} tokens")


def test_a_restore_without_arena_room_prefills_when_the_wait_runs_out(tmp_path):
    """The restore wait's bound still holds: past it the turn prefills, and says so."""
    out, _, text = arena_held_turn(tmp_path, pool_restore_wait_ms=300)
    assert "the state arena had no room for the record" in text, "the bound passed without the fallback saying so"
    assert out["timings"]["cache_n"] < 64, f"the turn restored although the arena never had room: {out['timings']}"


def test_an_arena_wait_is_priced_by_the_prefill_it_replaces(tmp_path):
    """[restore-priced-exit] The arena wait is priced too: the flat bound is the ceiling, and the price is the
    prefill of the same tokens. Here the write holding the arena lands after 8 s: a ten-minute bound would have
    the turn restore when it lands, and a bound of its own prefill has it compute the prompt instead.
    LLAMA_SERVER_RESTORE_RATE_MIN_TOKENS=0: the price comes from a prefill this test's size, below the
    32768-token floor a measured rate must pass before it prices a wait (397b97cfa2); the other priced tests set
    it the same way."""
    out, _, text = arena_held_turn(tmp_path, extra_env={"LLAMA_SERVER_RESTORE_PRICED_EXIT": "1",
                                                       "LLAMA_SERVER_RESTORE_RATE_MIN_TOKENS": "0",
                                                       "LLAMA_SERVER_L2_WRITE_DELAY_MS": "8000"},
                                   pool_restore_wait_ms=600000)
    m = re.search(r"the task waits for it up to (\d+) ms - the price of the prefill it replaces", text)
    assert m is not None, (
        "the arena wait was armed at the flat cap, not at the price of the prefill it replaces")
    assert int(m.group(1)) < 600000, "the bound was the cap"
    assert out["timings"]["cache_n"] < 64, (
        f"the turn waited for the arena past the price of its own prefill: {out['timings']}")


def test_an_eviction_covered_by_a_landed_record_writes_nothing(tmp_path):
    """The idle walk writes a finished conversation whole while the other seat generates, and its record lands.
    A new conversation then takes its id: the eviction finds every token on disk already and writes no second
    record of the same tokens."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", n_slots=2, seq_max=2,
                         n_predict=None)
    server.start()

    stop = threading.Event()

    def generate() -> None:
        while not stop.is_set():
            server.make_request("POST", "/completion", data={
                "prompt": "Once upon a time", "n_predict": 64, "ignore_eos": True, "temperature": 0.0,
                "cache_prompt": False, "id_slot": 0}, timeout=60)

    th = None
    try:
        deep = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 60}]
        r = server.make_request("POST", "/v1/chat/completions", data={
            "messages": deep, "n_predict": 8, "cache_prompt": True, "id_slot": 1})
        assert r.status_code == 200, r.body

        th = threading.Thread(target=generate)
        th.start()

        # the walk runs while seat 0 keeps the loop turning; wait until its record has landed
        deadline = time.time() + 30
        while time.time() < deadline and not RECORD_LANDED.search(open(log).read()):
            time.sleep(0.05)
        assert RECORD_LANDED.search(open(log).read()), "precondition: the idle walk's record never landed"

        mark = len(open(log).read())
        other = [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW}]
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": other, "n_predict": 8, "cache_prompt": True, "id_slot": 1}, timeout=120)
        assert res.status_code == 200, res.body
        time.sleep(0.5)   # a second record, if one was staged, lands well inside this
    finally:
        stop.set()
        if th is not None:
            th.join(timeout=60)
        server.stop()

    text = open(log).read()
    n_rec = int(RECORD_LANDED.search(text).group(1))
    after = text[mark:]
    assert "purging slot 1" in after, "precondition: the deep conversation was not evicted"
    again = [l for l in after.splitlines() if re.search(rf"L2: wrote through\s+{n_rec} tokens", l)]
    assert not again, f"the eviction wrote the covered conversation's record again: {again}"


def test_a_move_to_disk_does_not_stall_the_server_loop(tmp_path):
    """The pool is full: one generation is suspended, and the other's next steps need its cells, so the suspended one
    moves to disk. Every write takes 500 ms. The move is staged and completes when its record lands, and the server
    loop keeps turning meanwhile: the /slots reads it answers are not left waiting for the write."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # the fake device caps the elastic pool near 1024 cells for this model
    env = {"LLAMA_SERVER_POOL_SELFTEST": "1.8:0", "LLAMA_SERVER_L2_WRITE_DELAY_MS": "500"}
    server = deep_server(cache_dir, log, env=env, n_slots=2, n_predict=None, server_slots=True, debug=True)
    server.start()

    done = threading.Event()

    def stream(prompt: str, n_predict: int, slot: int) -> None:
        for _ in server.make_stream_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "stream": True,
                "temperature": 0.0, "cache_prompt": True, "id_slot": slot}):
            pass

    def poll() -> None:
        while not done.is_set():
            server.make_request("GET", "/slots", timeout=30)
            time.sleep(0.02)

    # each fits the pool alone, both do not: one is suspended and then moved for the other one's steps
    big = threading.Thread(target=stream, args=("Q. " + FOX * 25, 450, 0))
    small = threading.Thread(target=stream, args=("Once upon a time", 700, 1))
    poller = threading.Thread(target=poll)
    try:
        big.start()
        poller.start()
        time.sleep(0.3)
        small.start()
        small.join(timeout=180)
        big.join(timeout=180)
    finally:
        done.set()
        poller.join(timeout=60)
        server.stop()

    lines = open(log, errors="replace").read().splitlines()
    first = next((i for i, l in enumerate(lines) if "suspending the largest running generation" in l), None)
    last = max((i for i, l in enumerate(lines) if "[move]" in l), default=None)
    assert first is not None and last is not None and last > first, \
        "precondition: no generation was suspended and moved to disk"

    # a /slots read the loop does not take within 25 ms is cancelled and answered from the last published state. Reads
    # go out every ~45 ms, so a loop that stands still for ~100 ms cancels two of them in a row
    cancelled = [l for l in lines[first:last + 1] if "stop: cancel task" in l]
    assert len(cancelled) < 2, (
        f"the server loop left {len(cancelled)} /slots reads unanswered while a suspended generation moved to disk: "
        f"{cancelled[:3]}")


def test_a_drain_that_cannot_progress_keeps_the_cells_and_says_so(tmp_path):
    """One sequence id for two conversations. The first one's pieces cannot be staged: one piece in flight fills
    the permit and the writer is stuck on it. With the bound on a stalled drain off, it reports the stall, loudly
    and again each interval, and the cells stay"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # one sequence id: the second conversation can only have the first one's cells
    env = {**ARENA, "LLAMA_SERVER_L2_WRITE_DELAY_MS": "120000", "LLAMA_SERVER_RELEASE_STALL_MS": "1500",
           "LLAMA_SERVER_RELEASE_DROP_MAX_MS": "0"}
    server = deep_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", "--cache-tier-wt-permit-mib", "1",
                         "--seq-max", "1", env=env)
    server.start()
    try:
        chat(server, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 36}])
        taker = threading.Thread(target=lambda: server.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Another topic. " + SNOW * 30}],
            "n_predict": 8, "cache_prompt": True}, timeout=120), daemon=True)
        taker.start()
        # past the minute the drain used to give up at
        deadline = time.time() + 80
        text = ""
        while time.time() < deadline:
            text = open(log, errors="replace").read()
            if "the cells are let go" in text or text.count("cells are kept") >= 2:
                break
            time.sleep(0.2)
        time.sleep(2)
        text = open(log, errors="replace").read()
    finally:
        kill(server)

    assert "not on disk yet" in text, "precondition: nothing waited for the first conversation's cells"
    assert "the cells are let go" not in text and "conversation lost" not in text, "the stalled drain gave the cells away"
    assert "its cells are kept and the eviction stays not now" in text, "the stall was not reported"
