import glob
import os
import re
import signal
import time

import pytest
from utils import *

# A recurrent (hybrid) model resumes from ONE position: the last position its memory holds. A record cut at the
# last whole row-group window sits below that position, while the non-row state the record carries is the live
# sequence's - so the record's tokens end below the state it holds, and the seat it is restored into has a state
# that has already seen the tokens the cut leaves out. Nothing can roll that state back (no checkpoint sits at the
# cut), so the seat re-prefills everything it had just read. Production, five lines in one evening: `L2: restored
# 59392 tokens as 232 row groups` then `full re-prefill: shared prefix 59392, cached 59392, pos_min 59492,
# pos_next 59392, has_new 1, n_swa 0, 0 checkpoint(s)` and 94 s to the first token.
#
# The claim: a record of a recurrent model states where its state is, so a restore of it resumes from what it
# installed instead of re-prefilling it.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 48
WT_TOKENS = 32
N_BATCH = 32

SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
REPREFILL = re.compile(r"full re-prefill: shared prefix (\d+), cached (\d+), pos_min (-?\d+), pos_next (-?\d+)")
# a record that landed: the writer's completion line, not the server thread's submit line
WROTE = re.compile(r"L2: wrote through\s+(\d+) tokens")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.checkpoint_min_step = 64
    # the tip state stays in RAM, so the only record on the disk is the one this test is about: the snapshot the
    # write-through takes mid-prefill, which is where production's 59392-token record came from
    sp.cache_hold_tip = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def lines(text: str, *needles: str) -> str:
    return "\n".join(l for l in text.splitlines() if any(n in l for n in needles))


def records(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "*.spill")))


def wait_records(cache_dir: str, seconds: float = 30.0) -> list[str]:
    deadline = time.time() + seconds
    while time.time() < deadline:
        found = records(cache_dir)
        if found:
            return found
        time.sleep(0.05)
    return records(cache_dir)


def test_a_record_of_a_recurrent_model_states_where_its_state_is(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    # a prompt whose token count is not a whole number of row-group windows: the record is cut at the last whole
    # window, below the position the seat's recurrent state is at
    prompt = SENTENCE * 5
    log1 = str(tmp_path / "write.log")
    server = make_server(cache_dir, log1)
    server.start()
    try:
        first = complete(server, prompt)
        n_prompt = first["timings"]["prompt_n"] + first["timings"]["cache_n"]
        while n_prompt % GROUP_TOKENS == 0:
            prompt += SENTENCE
            first = complete(server, prompt)
            n_prompt = first["timings"]["prompt_n"] + first["timings"]["cache_n"]
        spills = wait_records(cache_dir)
    finally:
        # the process dies with the prefill's own record on disk and no tip record: the state in RAM is not
        # written, which is the shape a conversation that leaves a peer or a crashed box is found in
        if server.process is not None:
            os.kill(server.process.pid, signal.SIGKILL)
            server.process.wait(timeout=10)

    assert n_prompt % GROUP_TOKENS != 0, \
        f"precondition: {n_prompt} prompt tokens is a whole number of {GROUP_TOKENS}-token windows"
    assert spills, f"no record landed:\n{lines(read_log(log1), 'L2:', 'wrote through')}"

    # a fresh server over the same cache: its seat is empty, so the record is what the turn resumes from
    log2 = str(tmp_path / "read.log")
    server = make_server(cache_dir, log2)
    server.start()
    try:
        second = complete(server, prompt)
        text = read_log(log2)
    finally:
        server.stop()

    restored = RESTORED.search(text)
    assert restored, f"nothing was restored:\n{lines(text, 'L2:', 're-prefill')}"
    n_restored = int(restored.group(1))

    refill = REPREFILL.search(text)
    assert not refill, (
        f"the record of {n_restored} tokens carries a state past its own cut (pos_min {refill.group(3)} over "
        f"pos_next {refill.group(4)}), so the seat re-prefilled the {refill.group(1)} tokens it had just "
        f"installed:\n{lines(text, 'L2:', 're-prefill', 'checkpoint', 'pos_min')}")

    # everything the record carried was reused: the seat computed only what the record did not hold
    assert second["timings"]["cache_n"] == n_restored, \
        f"restored {n_restored} tokens but reused {second['timings']['cache_n']}: {second['timings']}"
    assert second["timings"]["prompt_n"] == n_prompt - n_restored, \
        f"the seat prefilled {second['timings']['prompt_n']} of {n_prompt} tokens it had restored {n_restored} " \
        f"of: {second['timings']}"
    assert second["content"] == first["content"], \
        f"a conversation resumed from its own record answers differently: {second['content']!r} != {first['content']!r}"


def test_a_hybrid_writes_one_record_a_turn(tmp_path):
    """The record a reply ends with is the record the release adopts, not one it writes again.

    A hybrid's reply-end record covers the tip, so the release a second later saved the same state a second
    time under the same name - 0.17 MiB a turn of a 38-minute production write budget. The claim is the count:
    one landed record per turn. Before, a window-aligned reply-end record and a tip record from the release were
    two.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "turns.log")

    # no mid-prefill snapshot (--cache-tier-wt-tokens 0): the reply-end record and the release's save are the
    # only two writers in play, which is what makes the count a count of this
    server = make_server(cache_dir, log, cache_hold_tip=False, cache_wt_tokens=0, cache_ram=2, n_predict=16)
    server.start()
    turns = 4
    prompt = SENTENCE * 5
    tips = []
    try:
        for turn in range(turns):
            body = complete(server, prompt, n_predict=16)
            tips.append(body["tokens_cached"])   # the seat's tip when the reply ended
            prompt = prompt + body["content"] + f" Filler for turn {turn}, the river went on and a boat passed by."
        time.sleep(0.8)
        text = read_log(log)
    finally:
        server.stop()

    wrote = sorted(int(x) for x in WROTE.findall(text))
    assert len(wrote) == turns, \
        f"{len(wrote)} records landed over {turns} turns, one a turn is the claim: {wrote}\n" \
        f"{lines(text, 'L2: wrote through', 'adopted', 'superseded')}"
    # and each of them is at the tip the turn ended at, not at the last whole window below it
    assert wrote == sorted(tips), \
        f"the records do not sit where the turns' tips were: records {wrote}, tips {sorted(tips)}\n" \
        f"{lines(text, 'L2: wrote through', 'adopted', 'superseded')}"
