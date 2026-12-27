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
RECORD_LANDED = re.compile(r"poll_writes:  - L2: wrote through\s+(\d+) tokens")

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
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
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


def test_a_drain_that_cannot_progress_keeps_the_cells_and_says_so(tmp_path):
    """One sequence id for two conversations. The first one's pieces cannot be staged: one piece in flight fills
    the permit and the writer is stuck on it. The drain used to give up after a minute and hand the cells over with
    the state on no disk. Now it reports the stall, loudly and again each interval, and the cells stay"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # one sequence id: the second conversation can only have the first one's cells
    env = {**ARENA, "LLAMA_SERVER_L2_WRITE_DELAY_MS": "120000", "LLAMA_SERVER_RELEASE_STALL_MS": "1500"}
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
