"""A shutdown keeps a suspended generation.

An offloaded sequence has no seat and no id: the only thing that can carry it across a restart is a record on
the disk tier, and the flush's way there was the RAM tier. A tier that refuses the entry - over its own limit,
or full of entries already waiting for the disk - left the conversation with nothing on disk at all, and the
client re-prefilled it: darwin@1 lost three suspended generations at one restart (4.6-8.2 GiB each) and one
235k-token conversation came back as a 24.9k shared prefix plus ~183k tokens of prefill.

The flush now shares a suspended generation's own bytes into an index entry when the tier will not take them
whole, and the spill writes the record a live sequence gets: rows, checkpoint states, the preamble rung, the
draft. The second case is the control: a tier large enough to hold the entry, unchanged.
"""
import os
import re
import threading
import time

import pytest
from utils import *

MODEL = os.environ.get("FLUSH_SUSPENDED_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# the pool is the wall: a conversation alone that grows past it suspends ITSELF (pool_make_room's last rung), and
# its state then names more cells than the pool has, so it can never be resumed. That is the shape a shutdown has
# to keep, and it is why the case does not race a second conversation for the wall
POOL = 1024
CONV = 900           # prompt tokens: alone in the pool, this conversation reaches the wall in a few hundred tokens
N_PREDICT = 400      # and stops there: not enough left to run out of its own generation before the wall
TAIL = " And in the morning the river was still running. "

OFFLOADED = re.compile(r"offloaded sequence \d+ mid-flight .*?, \d+ tokens in")
RESUMED = re.compile(r"restored task \d+ under sequence \d+")
REFUSED = re.compile(r"flush: suspended task \d+ holds \d+ tokens")
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens")
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)


def cache_server(cache_dir: str, log: str, cache_ram: int) -> ServerProcess:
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
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = POOL
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = 128
    sp.n_ubatch = 128
    sp.kv_unified = True
    sp.pool_static = True          # the elastic pool would grow past the wall instead of suspending
    sp.n_predict = N_PREDICT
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
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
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


def conversation(sp: ServerProcess, n_tokens: int) -> list:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    prompt = sp.make_request("POST", "/tokenize", data={"content": SENTENCE * (n_tokens // per + 1)})
    assert prompt.status_code == 200
    return prompt.body["tokens"][:n_tokens]


def suspend_and_stop(tmp_path, tag: str, cache_ram: int) -> tuple[str, list]:
    """the conversation runs into the pool's wall, is suspended with a copy, and the server is stopped while it
    waits for cells its own state no longer fits in: the shutdown is the moment under test"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    log = str(tmp_path / f"{tag}.log")

    sp = cache_server(cache_dir, log, cache_ram)
    sp.start(timeout_seconds=180)
    prompt = conversation(sp, CONV)
    failed = {}

    def generate() -> None:
        try:
            sp.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": N_PREDICT, "temperature": 0.0, "top_k": 1, "seed": 42,
                "ignore_eos": True, "cache_prompt": True})
        except Exception as e:   # the seat is never given back: the request dies with the server, which is the point
            failed["err"] = e

    t = threading.Thread(target=generate)
    try:
        t.start()
        assert wait_for(log, OFFLOADED, 180), (
            "precondition: the conversation never reached the pool's wall, so nothing was suspended to keep:\n" +
            "\n".join(l for l in read(log).splitlines() if "pool" in l or "suspend" in l)[-3000:])
        time.sleep(0.2)   # let a resume attempt log itself, if the pool would take one
    finally:
        sp.stop()
        t.join(timeout=60)
        time.sleep(0.5)   # the log worker is the last thing to write

    return log, prompt


def restore(tmp_path, tag: str, cache_ram: int, prompt: list) -> tuple[dict, str]:
    """the same conversation again, in a fresh process over the same cache directory"""
    cache_dir = str(tmp_path / "cache")
    log = str(tmp_path / f"{tag}-read.log")

    sp = cache_server(cache_dir, log, cache_ram)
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
    log, prompt = suspend_and_stop(tmp_path, "refused", cache_ram=1)
    text = read(log)

    # precondition: the state really was suspended and really was refused, or this case proves nothing
    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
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
    log, prompt = suspend_and_stop(tmp_path, "kept", cache_ram=256)
    text = read(log)

    assert OFFLOADED.search(text), f"nothing was suspended:\n{text[-3000:]}"
    assert not RESUMED.search(text), f"the suspended conversation was resumed before the shutdown:\n{text[-3000:]}"
    assert not REFUSED.search(text), (
        "the RAM tier took the entry, so nothing may read as a refusal:\n" +
        "\n".join(l for l in text.splitlines() if "flush" in l or "alloc" in l)[-3000:])

    body, read_log = restore(tmp_path, "kept", cache_ram=256, prompt=prompt)
    cache_n = body["timings"]["cache_n"]
    assert cache_n >= 0.8 * len(prompt), (
        f"the conversation came back as {cache_n} of its {len(prompt)} tokens on the path that always worked. "
        f"Read server:\n" + "\n".join(l for l in read_log.splitlines() if "L2:" in l or "restored" in l)[-3000:])
