"""A shutdown keeps a suspended generation.

An offloaded sequence has no seat and no id: the only thing that can carry it across a restart is a record on
the disk tier, and the flush's way there was the RAM tier. A tier that refuses the entry - over its own limit,
or full of entries already waiting for the disk - left the conversation with nothing on disk at all, and the
client re-prefilled it: darwin@1 lost three suspended generations at one restart (4.6-8.2 GiB each) and one
235k-token conversation came back as a 24.9k shared prefix plus ~183k tokens of prefill.

The flush now shares a suspended generation's own bytes into an index entry when the tier will not take them
whole, and the spill writes the record a live sequence gets: rows, checkpoint states, the preamble rung, the
draft.

The later cases are the shutdown of a generation the tier already moved to disk (no host copy: its record must
survive the tier's reap and the flush must confirm it on disk, not report "cannot be written down") and the
write gates LLAMA_SERVER_SPILL_COST puts on the flush (a shutdown write is the last chance, not a choice).
"""
import os
import re
import threading
import time

import pytest
from utils import *

MODEL = os.environ.get("FLUSH_SUSPENDED_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# the pool is the wall: two conversations together oversubscribe it, so one generation is suspended mid-flight
# while the other runs - a generation the pool cannot hold to its full ask. A sits on a long generation, B's
# prefill needs its cells, A leaves the pool and stays out while B decodes, and the server is stopped there
POOL = 1536
CONV_A = 700         # A's prompt tokens: it generates, then B's prefill needs the cells it holds
CONV_B = 900         # B's prompt tokens: alone it fits, beside A it does not
CONV = CONV_A
N_PRED_A = 1200      # A stays mid-generation (its ctx is 1536) while B arrives
N_PRED_B = 600       # B keeps decoding long enough that A is still suspended when the server stops
TAIL = " And in the morning the river was still running. "

OFFLOADED = re.compile(r"(offloaded sequence \d+ mid-flight|\[move\] sequence \d+ mid-flight)")
OFFLOADED_TOKENS = re.compile(r"(?:offloaded sequence \d+ mid-flight|\[move\] sequence \d+ mid-flight) "
                               r"\(task \d+, (\d+) tokens")
RESUMED = re.compile(r"restored task \d+ under sequence \d+")
REFUSED = re.compile(r"flush: suspended task \d+ holds \d+ tokens")
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens")
# the grouped record a live sequence writes at the shutdown (wrote through) or a whole-state spill
WRITTEN = re.compile(r"L2: (?:spilled|wrote through)\s+(\d+) tokens")
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SENTENCE_B = (
    "In a small village by the sea an old fisherman mended his nets every morning "
    "and told stories to the children who gathered on the harbor wall at dusk. "
)


def cache_server(cache_dir: str, log: str, cache_ram: int, reap_seconds=None, env=None) -> ServerProcess:
    """one seat, the disk tier behind the cache directory, and a checkpoint trail below the tip so a recurrent
    state has somewhere under the conversation to come back to"""
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 1             # slow enough that B decodes for seconds while A waits suspended
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = 128
    sp.n_ubatch = 128
    sp.kv_unified = True
    sp.pool_static = True          # the elastic pool would grow past the wall instead of suspending
    sp.pool_admit = "quantum"      # the policy that takes a running generation for room
    sp.server_slots = True         # POST/GET /slots: the test waits for the first conversation's first token
    sp.n_predict = None
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 32
    sp.cache_record_shape = "grouped"
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 8
    if reap_seconds is not None:
        sp.cache_reap_seconds = reap_seconds
    sp.log_path = log
    # the basic cases exercise the host-copy path (a plain seq_offload): the move to disk has its own case
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MOVE_TO_DISK": "0"}
    if env:
        sp.env.update(env)
    return sp


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def wait_for(path: str, pattern, timeout_s: float) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if pattern.search(read(path)):
            return True
        time.sleep(0.05)
    return False


def conversation(sp: ServerProcess, n_tokens: int, which: int = 0) -> list:
    sent = SENTENCE if which == 0 else SENTENCE_B
    r = sp.make_request("POST", "/tokenize", data={"content": sent})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    prompt = sp.make_request("POST", "/tokenize", data={"content": sent * (n_tokens // per + 1)})
    assert prompt.status_code == 200
    return prompt.body["tokens"][:n_tokens]


def wait_generating(sp: ServerProcess, timeout_s: float = 60) -> None:
    """the first conversation is past its prefill and decoding: the prefill chunk of the second one is what then
    has to suspend it"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("GET", "/slots")
        if r.status_code == 200 and isinstance(r.body, dict):
            for slot in r.body.get("slots") or []:
                nt = (slot.get("next_token") or [{}])[0]
                if slot.get("is_processing") and nt.get("n_decoded", 0) >= 2:
                    return
        time.sleep(0.02)
    raise AssertionError("precondition: the first conversation never reached generation")


def check_suspended_is_a(text: str) -> None:
    """the suspended generation must be A (the one the test restores), not B: B is the longer prompt and a B
    suspended at its own wall would make the restore run out of pool cells and prefill"""
    m = OFFLOADED_TOKENS.search(text)
    assert m, f"nothing was suspended mid-flight:\n{text[-3000:]}"
    assert int(m.group(1)) < CONV_B, (
        f"the suspended generation holds {m.group(1)} tokens (B's prompt is {CONV_B}): B was suspended, not the "
        f"generation this test restores:\n" +
        "\n".join(l for l in text.splitlines() if "suspend" in l or "[move]" in l or "offload" in l)[-3000:])


def suspend_and_stop(tmp_path, tag: str, cache_ram: int, reap_seconds=None, env=None,
                     after_s: float = 0.15) -> tuple[str, list, list]:
    """A generates on slot 0, B's prefill on slot 1 needs the cells A holds and A is suspended mid-flight, and
    the server is stopped while B still decodes so A is still suspended: the shutdown is the moment under test"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    log = str(tmp_path / f"{tag}.log")

    sp = cache_server(cache_dir, log, cache_ram, reap_seconds=reap_seconds, env=env)
    sp.start(timeout_seconds=180)
    prompt_a = conversation(sp, CONV_A, which=0)
    prompt_b = conversation(sp, CONV_B, which=1)
    failed = {}

    def generate(key: str, prompt: list, n_predict: int) -> None:
        try:
            sp.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
                "ignore_eos": True, "cache_prompt": True})
        except Exception as e:   # the seat is never given back: the request dies with the server, which is the point
            failed[key] = e

    ta = threading.Thread(target=generate, args=("a", prompt_a, N_PRED_A))
    tb = None
    try:
        ta.start()
        wait_generating(sp)      # A is mid-generation, so B's prefill is what suspends A
        tb = threading.Thread(target=generate, args=("b", prompt_b, N_PRED_B))
        tb.start()
        assert wait_for(log, OFFLOADED, 120), (
            "precondition: no generation was suspended mid-flight, so nothing was suspended to keep:\n" +
            "\n".join(l for l in read(log).splitlines() if "pool" in l or "suspend" in l or "[move]" in l)[-3000:])
        time.sleep(after_s)      # B is still decoding: A stays suspended
    finally:
        sp.stop()
        ta.join(timeout=60)
        if tb is not None:
            tb.join(timeout=60)
        time.sleep(0.5)   # the log worker is the last thing to write

    return log, prompt_a, prompt_b


def restore(tmp_path, tag: str, cache_ram: int, prompt: list, reap_seconds=None, env=None) -> tuple[dict, str]:
    """the same conversation again, in a fresh process over the same cache directory"""
    cache_dir = str(tmp_path / "cache")
    log = str(tmp_path / f"{tag}-read.log")

    sp = cache_server(cache_dir, log, cache_ram, reap_seconds=reap_seconds, env=env)
    sp.start(timeout_seconds=180)
    try:
        body = sp.make_request("POST", "/completion", data={
            "prompt": prompt + sp.make_request("POST", "/tokenize", data={"content": TAIL}).body["tokens"],
            "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42, "ignore_eos": True, "cache_prompt": True})
        assert body.status_code == 200, body.body
        time.sleep(0.5)
    finally:
        sp.stop()
    return body.body, read(log)


def test_a_suspended_generation_the_ram_tier_refuses_still_reaches_the_disk(tmp_path):
    """The RAM tier is 1 MiB and the suspended conversation's state is megabytes: the flush cannot put it in the
    cache, so it must write it down. What is checked is the record (the write server's own log) and what a restart
    makes of it (the read server's restored depth), not that a spill call was made."""
    log, prompt, _ = suspend_and_stop(tmp_path, "refused", cache_ram=1)
    text = read(log)

    # precondition: the state really was suspended and really was refused, or this case proves nothing
    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    check_suspended_is_a(text)
    assert not RESUMED.search(text), (
        "the suspended conversation was resumed before the shutdown, so the flush saw a live sequence and not the "
        f"offloaded one this case is about:\n{text[-3000:]}")

    assert not REFUSED.search(text), (
        "the flush left a suspended generation with nothing on disk: the RAM tier refused it and no record was "
        "written. That is the whole defect - the conversation is lost at the next restart:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])

    spilled = [int(n) for n in SPILLED.findall(text)]
    assert any(n >= CONV for n in spilled), (
        f"no record of the suspended conversation reached the disk (records written: {spilled}, conversation in the "
        f"KV: {CONV} tokens):\n" + "\n".join(l for l in text.splitlines() if "L2:" in l)[-3000:])

    body, read_log = restore(tmp_path, "refused", cache_ram=1, prompt=prompt)
    cache_n = body["timings"]["cache_n"]
    assert cache_n >= 0.8 * len(prompt), (
        f"the conversation came back as {cache_n} of its {len(prompt)} tokens: it was re-prefilled instead of "
        f"restored from the record this shutdown wrote. Read server:\n" +
        "\n".join(l for l in read_log.splitlines() if "L2:" in l or "restored" in l)[-3000:])
    assert RESTORED.search(read_log), f"no restore of any record:\n{read_log[-3000:]}"


def test_a_tier_that_takes_the_entry_still_leaves_a_record(tmp_path):
    """The control: the same workload with a RAM tier big enough to hold the entry. This path was never broken,
    and it must stay the one that answers - a resident entry at the flush, written out by the same spill."""
    log, prompt, _ = suspend_and_stop(tmp_path, "kept", cache_ram=256)
    text = read(log)

    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    check_suspended_is_a(text)
    assert not RESUMED.search(text), f"the suspended conversation was resumed before the shutdown:\n{text[-3000:]}"
    assert not REFUSED.search(text), (
        "the RAM tier took the entry, so nothing may read as a refusal:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "alloc" in l)[-3000:])

    body, read_log = restore(tmp_path, "kept", cache_ram=256, prompt=prompt)
    cache_n = body["timings"]["cache_n"]
    assert cache_n >= 0.8 * len(prompt), (
        f"the conversation came back as {cache_n} of its {len(prompt)} tokens on the path that always worked. "
        f"Read server:\n" + "\n".join(l for l in read_log.splitlines() if "L2:" in l or "restored" in l)[-3000:])


def test_a_suspended_generation_whose_record_the_tier_would_reap_is_confirmed_and_kept(tmp_path):
    """A generation suspended to the disk tier holds its record by uid (no host copy). The tier's reap must not
    take an entry a live sequence depends on (darwin lost a 215,762-token suspended task at a restart this way),
    and the shutdown must confirm the record on disk instead of reporting "cannot be written down (no disk
    tier?)" with the disk tier on."""
    # reap the write server only: the read server must not reap the record before the request it restores
    log, prompt, _ = suspend_and_stop(tmp_path, "reap", cache_ram=256, reap_seconds=1,
                                      env={"LLAMA_SERVER_MOVE_TO_DISK": "1"}, after_s=1.3)
    text = read(log)

    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    check_suspended_is_a(text)
    assert not RESUMED.search(text), (
        "the suspended conversation was resumed before the shutdown, so the flush saw a live sequence and not the "
        f"offloaded one this case is about:\n{text[-3000:]}")
    assert "[move]" in text, (
        "precondition: the suspended generation kept a host copy instead of a record on the disk tier:\n" +
        "\n".join(l for l in text.splitlines() if "[move]" in l or "offload" in l)[-3000:])
    assert "cannot be written down" not in text, (
        "the flush claimed there was no disk tier with the disk tier on:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])
    assert "is on disk as record" in text, (
        "the flush did not confirm the suspended generation's record on disk:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])
    assert not re.search(r"reaping spilled entry idle", text), (
        "the tier reaped an entry a suspended sequence's only copy is:\n" +
        "\n".join(l for l in text.splitlines() if "reap" in l or "L2:" in l)[-3000:])

    body, read_log = restore(tmp_path, "reap", cache_ram=256, prompt=prompt)
    cache_n = body["timings"]["cache_n"]
    assert cache_n >= 0.8 * len(prompt), (
        f"the conversation came back as {cache_n} of its {len(prompt)} tokens: the suspended generation's record "
        f"was gone at the restart and the prompt was re-prefilled. Read server:\n" +
        "\n".join(l for l in read_log.splitlines() if "L2:" in l or "restored" in l)[-3000:])
    assert RESTORED.search(read_log), f"no restore of any record:\n{read_log[-3000:]}"


def test_a_shutdown_write_the_spill_gates_would_refuse_still_lands(tmp_path):
    """LLAMA_SERVER_SPILL_COST=1 refuses a first-touch conversation's disk write during the run (retention below
    the offload threshold). The shutdown write is the last chance, not a choice between writes: with the disk
    tier on and room enough, the flush writes the live conversation the tier refused for size or price."""
    env = {"LLAMA_SERVER_SPILL_COST": "1"}
    log, prompt_a, prompt = suspend_and_stop(tmp_path, "gated", cache_ram=1, env=env)
    text = read(log)

    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    check_suspended_is_a(text)
    assert not RESUMED.search(text), (
        "the suspended conversation was resumed before the shutdown:\n" + text[-3000:])
    assert not REFUSED.search(text), (
        "the flush left the suspended generation with nothing on disk:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])
    assert "prompt_save() refused" not in text, (
        "the shutdown left the live conversation unwritten behind the spill gates:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])

    spilled = [int(n) for n in WRITTEN.findall(text)]
    assert any(n >= CONV_B for n in spilled), (
        f"no record of the live conversation reached the disk (records written: {spilled}, conversation in the "
        f"KV: {CONV_B} tokens):\n" + "\n".join(l for l in text.splitlines() if "L2:" in l)[-3000:])

    body, read_log = restore(tmp_path, "gated", cache_ram=1, prompt=prompt, env=env)
    cache_n = body["timings"]["cache_n"]
    assert cache_n >= 0.8 * len(prompt), (
        f"the conversation came back as {cache_n} of its {len(prompt)} tokens: it was re-prefilled instead of "
        f"restored from the record this shutdown wrote. Read server:\n" +
        "\n".join(l for l in read_log.splitlines() if "L2:" in l or "restored" in l)[-3000:])
    assert RESTORED.search(read_log), f"no restore of any record:\n{read_log[-3000:]}"


def test_a_stop_past_its_time_budget_stops_writing(tmp_path):
    """The shutdown flush may not keep the supervisor waiting: with a write slower than the budget, the next
    sequence is left unwritten and the log says so, instead of the stop overrunning its timeout."""
    env = {"LLAMA_SERVER_L2_WRITE_DELAY_MS": "1500", "LLAMA_SERVER_SHUTDOWN_FLUSH_SECONDS": "1"}
    log, prompt, _ = suspend_and_stop(tmp_path, "budget", cache_ram=256, env=env)
    text = read(log)

    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    assert "shutdown time budget" in text, (
        "the shutdown flush had a 1 s budget and a 1.5 s write, and never reported reaching the budget:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "L2:" in l)[-3000:])
