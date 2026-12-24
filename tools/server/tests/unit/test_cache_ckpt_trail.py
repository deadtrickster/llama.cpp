import os
import re

import pytest
from utils import *

# A conversation's resume points must survive the hop between replicas. Each replica keeps its own checkpoint
# store, and a record used to carry the newest state's bytes and only NAME the older ones its own store already
# held - which a replica that restored from a peer never has. So the next hop found one state, sitting above
# where the client rewrote the tail of its last turn, and re-prefilled the whole conversation: production logged
# `full re-prefill: shared prefix 207204, cached 211427, ..., 1 checkpoint(s)` and 207k tokens of prefill.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 8

# what a record says it carries: the MiB of checkpoint state and how many states were named
RECORD = re.compile(r"L2: wrote through\s+\d+ tokens \((.*?)checkpoints ([0-9.]+) in (\d+)")
# and what the store gained: states the record named, and how many of those it had to write
NAMED_NEW = re.compile(r"\+\s+(\d+) checkpoint state\(s\) named, (\d+) new")
RESTORED_CKPT = re.compile(r"L2: restored (\d+) checkpoint state")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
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
    sp.checkpoint_min_step = 64
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 8) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def run(cache_dir: str, log: str, prompts: list[str], **kw) -> list[dict]:
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        out = [complete(server, p) for p in prompts]
        time.sleep(0.6)   # the write lands on its own thread and the loop applies it
    finally:
        server.stop()
    return out


def records(log: str) -> list[tuple[float, int]]:
    """every record the process wrote, as (MiB of checkpoint state, states named)"""
    with open(log) as f:
        text = f.read()
    return [(float(m[1]), int(m[2])) for m in RECORD.findall(text)]


@pytest.fixture(scope="function")
def trail(tmp_path):
    """a conversation of two turns on one replica, and the prompt a client sends when it rewrites the tail of
    the last reply - which is what makes the divergence land below the newest state"""
    a = str(tmp_path / "a")
    os.makedirs(a)
    first = run(a, str(tmp_path / "a1.log"), [PROMPT])
    r1 = first[0]["content"]
    second = run(a, str(tmp_path / "a2.log"), [PROMPT + r1 + " And then the fox said: "])
    r2 = second[0]["content"]
    return a, PROMPT + r1 + r2[:-20] + " So the fox went home. "


def test_a_peer_record_carries_the_checkpoint_trail_its_store_lacks(tmp_path, trail):
    """The states a record brings from a peer are not in this replica's store, so a record that only names what
    its own store holds writes the newest state and drops the rest: the trail collapses by one state per hop."""
    a, rewritten = trail
    b = str(tmp_path / "b")
    os.makedirs(b)
    log = str(tmp_path / "b.log")

    # no flag: this is the default a replica runs with, and the behaviour the fix is about
    got = run(b, log, [rewritten], cache_disk_peer=[a])
    assert got[0]["timings"]["cache_n"] > 0, \
        f"precondition: this replica restored nothing from the peer, so it has no trail to carry: {got[0]}"

    named = records(log)
    assert named, f"the replica wrote no record: {[l for l in open(log).read().splitlines() if 'L2:' in l][-4:]}"

    # the trail the peer's record brought is in no pack here, so a record that names the newest state alone leaves
    # the older ones behind: `checkpoints 0.0 in 1` on every pass, one state per record, and the next hop starts
    # above where its client diverged
    written = [(int(m[0]), int(m[1])) for m in NAMED_NEW.findall(open(log).read())]
    assert written, f"no checkpoint state reached the store: {named}"
    assert any(new >= 2 for _, new in written), (
        f"every record wrote one state's bytes: the trail the peer brought stayed out of this replica's store "
        f"({written}, record counts {named})")


def test_the_newest_state_alone_is_what_a_record_carries_without_the_flag(tmp_path, trail):
    """The wear rule the flag turns back on: a state costs its bytes when the store does not hold it, and a
    conversation's record was measured at 481 MiB for four of them at 200k tokens."""
    a, rewritten = trail
    b = str(tmp_path / "b")
    os.makedirs(b)
    log = str(tmp_path / "b.log")

    run(b, log, [rewritten], cache_disk_peer=[a], cache_carry_ckpt_trail=False)

    named = records(log)
    assert named, f"the replica wrote no record: {[l for l in open(log).read().splitlines() if 'L2:' in l][-4:]}"
    written = [(int(m[0]), int(m[1])) for m in NAMED_NEW.findall(open(log).read())]
    assert all(new <= 1 for _, new in written), \
        f"with the carry off a record wrote more than the newest state's bytes: {written} ({named})"


def test_the_trail_survives_one_more_hop(tmp_path, trail):
    """A guard on the restore side: a third replica reading the second one's record gets its states back, so a
    rewrite that diverges below the newest state still finds one above it."""
    a, rewritten = trail
    b = str(tmp_path / "b")
    c = str(tmp_path / "c")
    os.makedirs(b)
    os.makedirs(c)

    run(b, str(tmp_path / "b.log"), [rewritten], cache_disk_peer=[a], cache_carry_ckpt_trail=True)
    run(c, str(tmp_path / "c.log"), [rewritten], cache_disk_peer=[b], cache_carry_ckpt_trail=True)

    text = open(str(tmp_path / "c.log")).read()
    restored = RESTORED_CKPT.search(text)
    assert restored is not None, \
        f"nothing came back with the entry: {[l for l in text.splitlines() if 'L2:' in l][-6:]}"
    assert int(restored.group(1)) >= 2, (
        f"the second hop's record left {restored.group(1)} checkpoint state(s): the conversation's resume points "
        f"below its tip were lost on the way")


# a checkpoint the seat creates, with its depth: the count after a restore is the question below
CREATED = re.compile(r"created context checkpoint \d+ of \d+ \(pos_min = (\d+), pos_max = (\d+), n_tokens = (\d+)")


def test_a_restored_conversation_keeps_making_checkpoints(tmp_path):
    """A seat that came back from disk resumed from its newest state and then grew 17k tokens over six hours
    without creating one of its own: darwin logged `cached 125613 ... 1 checkpoint(s): [n=108401]` - still the
    state it resumed from. create_checkpoint() is gated on `pos_min >= 0` from the memory, and on the min-step
    spacing measured from the newest state, so a restore that leaves either wrong stops it for good."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)

    # one conversation, whole-state records (no row groups): this is the path darwin's 15.36 restore took
    first = run(cache, str(tmp_path / "a.log"), [PROMPT], cache_group_tokens=0)
    r1 = first[0]["content"]
    prompt = PROMPT + r1 + " And then the fox said: "
    run(cache, str(tmp_path / "a2.log"), [prompt], cache_group_tokens=0)

    # the restored process: several turns, each one a chance to checkpoint
    log = str(tmp_path / "b.log")
    server = make_server(cache, log, cache_group_tokens=0, debug=True, checkpoint_min_step=64)
    server.start()
    try:
        got = complete(server, prompt)
        assert got["timings"]["cache_n"] > 0, \
            f"precondition: nothing was restored, so there is nothing to grow from: {got['timings']}"
        for turn in ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]:
            prompt = prompt + " " + turn
            assert complete(server, prompt)["timings"] is not None
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    made = [(int(m[2])) for m in CREATED.findall(text)]
    assert made, ("the restored seat created no context checkpoint while it grew: "
                  f"{[l for l in text.splitlines() if 'checkpoint' in l][-6:]}")


THINNED = re.compile(r"thinned (\d+) context checkpoint\(s\) as too close, tip (\d+), kept (\d+):(.*?) thinned:")


def test_the_thinning_never_leaves_only_the_state_nearest_the_tip(tmp_path):
    """A restored trail sits packed near the tip (darwin: 178408/178620/179106/179132 at a tip of 179136). The
    thinning measured its floor from --checkpoint-min-step, so every state within one step of the newest went -
    `thinned 3 ... kept 1:[n=179106, dist 30]` - and the next rewrite below the tip re-prefilled the whole
    conversation. Retention is log-spaced from the tip now, and the deepest state is never taken."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "server.log")

    server = make_server(cache, log, cache_group_tokens=0, checkpoint_min_step=64, n_ctx=1024)
    server.debug = True
    server.start()
    try:
        prompt = PROMPT
        # several turns; each one checkpoints near the tip, so the states pile up within a turn of each other
        for turn in ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up.",
                     "A bird sang.", "The road went on."]:
            prompt = prompt + " " + turn
            complete(server, prompt)
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    passes = []
    deepest_ever = None
    for line in text.splitlines():
        m = CREATED.search(line)
        if m:
            d = int(m.group(3))
            deepest_ever = d if deepest_ever is None else min(deepest_ever, d)
            continue
        m = THINNED.search(line)
        if m:
            passes.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)))

    assert passes, ("the thinning never ran, so nothing was measured: "
                    f"{[l for l in text.splitlines() if 'checkpoint' in l][-6:]}")
    # every pass left more than the state nearest the tip, and the deepest state the seat ever had is still there
    for n_thinned, tip, kept, depths in passes:
        assert kept >= 2, f"the thinning left {kept} state(s) of {kept + n_thinned} at tip {tip}: {depths}"
        kept_depths = [int(d.split("n=")[1].split(",")[0]) for d in depths.split("[") if "n=" in d]
        assert deepest_ever in kept_depths, (
            f"the deepest state the seat had ({deepest_ever}) was thinned at tip {tip}: kept {kept_depths}")
