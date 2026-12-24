import os
import re
import tempfile
import pytest
from utils import *

# Checkpoints sit at user-message boundaries with --checkpoint-min-step as a floor, so a prompt whose
# boundaries all fall near its end - or that has none, as with a raw /completion - gets them only in its last
# n_ubatch tokens, and a rollback earlier than that reprocesses the whole prefix. This test pins the fallback:
# no user boundary for checkpoint_min_step tokens means one is taken on that schedule anyway. From the log.

server: ServerProcess


class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content


MIN_STEP = 64
N_BATCH  = 32

CREATED = re.compile(r"created context checkpoint \d+ of \d+ \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+)")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerProcess()
    server.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
    server.model_hf_file = "mamba-130m-hf.Q8_0.gguf"
    server.model_alias = "mamba-130m"
    server.n_ctx = 1024
    server.n_batch = N_BATCH
    server.n_ubatch = N_BATCH
    server.n_slots = 1
    server.n_predict = 4
    server.seed = 42
    server.temperature = 0.0
    server.n_ctx_checkpoints = 16
    server.checkpoint_min_step = MIN_STEP
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)


def test_checkpoints_follow_min_step_without_user_boundaries():
    global server
    server.start(timeout_seconds=300)
    log = LogReader(server.log_path)
    log.drain()

    # a raw completion prompt carries no message spans, so there is no user boundary anywhere
    prompt = ("The quick brown fox jumps over the lazy dog. " * 40).strip()
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 2,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    prompt_n = res.body["timings"]["prompt_n"]
    assert prompt_n > 4 * MIN_STEP, f"prompt too short to exercise the schedule: {prompt_n}"

    placements = [int(m) for m in CREATED.findall(log.drain())]
    print(f"prompt_n = {prompt_n}, checkpoints at n_tokens = {placements}")

    # the fallback must cover the whole prefix: from 0 and between consecutive checkpoints the
    # uncovered span may not exceed one schedule step plus one batch of slack
    edges = [0] + sorted(placements)
    gaps = [b - a for a, b in zip(edges, edges[1:])]
    assert placements, "no checkpoints were created at all"
    assert max(gaps) <= MIN_STEP + N_BATCH, \
        f"a rollback into a {max(gaps)}-token hole would reprocess it all; placements = {placements}, prompt_n = {prompt_n}"
    assert min(placements) <= MIN_STEP + N_BATCH, \
        f"first checkpoint only at {min(placements)} of {prompt_n}; nothing below covers an early rollback"


BATCH = re.compile(r"prompt batch: n_tokens_start = (\d+), n_tokens_cur = (\d+)")


def _grid_run(no_sliver: bool, n_batch: int = N_BATCH, tip_ubatch: bool = False, short_turn: int = 0):
    global server
    server.checkpoint_grid = MIN_STEP
    server.checkpoint_no_sliver = no_sliver
    server.n_batch = n_batch
    server.checkpoint_tip_ubatch = tip_ubatch
    # the n_ubatch-deep tip cut is what these cases move; with the grid on it is kept only under this switch
    server.env = {**(server.env or {}), "LLAMA_SERVER_CKPT_UB_TAIL": "1"}
    # these cases move the near-end cuts, which LLAMA_SERVER_CKPT_SHORT_TURN drops for a prompt this short
    server.env["LLAMA_SERVER_CKPT_SHORT_TURN"] = str(short_turn)
    server.start(timeout_seconds=300)
    log = LogReader(server.log_path)
    log.drain()
    prompt = ("The quick brown fox jumps over the lazy dog. " * 40).strip()
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 4, "cache_prompt": True})
    assert res.status_code == 200
    text = log.drain()
    server.stop()
    batches = [(int(a), int(b)) for a, b in BATCH.findall(text)]
    return res.body["content"], [int(m) for m in CREATED.findall(text)], batches, res.body["timings"]["prompt_n"]


def test_no_sliver_keeps_placements_and_drops_one_token_batches():
    # the grid point is due again one token after the checkpoint at the batch start: without the flag that
    # token is a batch of its own, with it the batch runs full and the checkpoints sit where they did
    content_off, placed_off, batches_off, n = _grid_run(False)
    content_on, placed_on, batches_on, _ = _grid_run(True)
    print(f"prompt_n = {n}\n off: {placed_off} {batches_off}\n on:  {placed_on} {batches_on}")
    assert placed_on == placed_off
    assert content_on == content_off
    assert sum(c for _, c in batches_on) == sum(c for _, c in batches_off)
    assert any(c == 1 and s % MIN_STEP == 0 and s < n - 8 for s, c in batches_off), "the case no longer cuts a sliver"
    assert not any(c == 1 and s < n - 8 for s, c in batches_on), batches_on
    assert len(batches_on) < len(batches_off)



def test_tip_ubatch_keeps_the_partition_of_one_ubatch_batches():
    # -b 2x -ub: the tip offsets are capped by n_batch, so 4 + n_ubatch moves the tip cut and the ubatch
    # partition. With the flag every batch is a run of the -b = -ub batches and the checkpoints sit where they did
    content_ref, placed_ref, batches_ref, n = _grid_run(True)
    _, placed_off, _, _ = _grid_run(True, 2 * N_BATCH)
    content_on, placed_on, batches_on, _ = _grid_run(True, 2 * N_BATCH, True)
    print(f"prompt_n = {n}\n ref: {placed_ref} {batches_ref}\n off: {placed_off}\n on:  {placed_on} {batches_on}")
    assert placed_off != placed_ref, "the case no longer moves the tip cut"
    assert placed_on == placed_ref
    assert content_on == content_ref
    assert {s for s, _ in batches_on} <= {s for s, _ in batches_ref}
    assert any(c > N_BATCH for _, c in batches_on), "no batch of two ubatches"

def test_short_turn_takes_no_near_end_checkpoints():
    # LLAMA_SERVER_CKPT_SHORT_TURN: a prompt with fewer uncached tokens than N gets no near-end cuts, so it runs in
    # fewer batches; the grid checkpoints below the tip and the answer stay the same
    content_ref, placed_ref, batches_ref, n = _grid_run(True)
    content_on, placed_on, batches_on, _ = _grid_run(True, short_turn=4 * n)
    print(f"prompt_n = {n}\n ref: {placed_ref} {batches_ref}\n on:  {placed_on} {batches_on}")
    assert content_on == content_ref
    assert len(batches_on) < len(batches_ref)
    assert [p for p in placed_on if p % MIN_STEP == 0] == [p for p in placed_ref if p % MIN_STEP == 0]
    assert any(n - 31 <= p < n and p % MIN_STEP for p in placed_ref), "the case no longer has near-end checkpoints"
    assert not any(n - 31 <= p < n and p % MIN_STEP for p in placed_on), f"a near-end checkpoint under the flag: {placed_on}"


CACHE_RAM_MIB = 56   # calibrated: big enough for this 4-turn entry alone, small enough that saving the newcomer
                     # puts the tier over its limit and our entry goes to the disk tier
RESTORED = re.compile(r"restored context checkpoint \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+)")
DELIMS   = [{"role": "user", "delimiter": "USER:"}, {"role": "assistant", "delimiter": "ASSISTANT:"}]


def _turn(prompt: str, n_predict: int):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "temperature": 0.0,
        "message_delimiters": DELIMS,
    })
    assert res.status_code == 200, res.body
    return res.body["content"], res.body["timings"]


def test_turn_start_checkpoints_survive_pressure():
    """A client whose request failed recorded nothing and re-sends the conversation without its last exchange,
    so its prompt diverges at the start of the PREVIOUS reply - and the checkpoint created at the start of that
    user message sits below the tip, where only a checkpoint state can serve it.

    Asked across a spill: pressure takes the entry out of RAM whole and the spill file carries the checkpoint
    states with it, so after the conversation comes back the retry still has to land inside its own turn and
    cost that turn's user message rather than the conversation."""
    global server
    server.n_ctx = 2048
    server.checkpoint_min_step = 16   # frequent schedule checkpoints, so a rollback anywhere has a state to land on
    server.n_ctx_checkpoints = 32
    server.cache_ram = CACHE_RAM_MIB
    # the disk tier is the point: with nothing left to thin, pressure spills, and the file is what the retry
    # has to restore from
    server.slot_save_path = take_tmpdir("llama-ckpt-")
    server.cache_tier_disk_mib = 1024
    server.start(timeout_seconds=300)
    log = LogReader(server.log_path)
    log.drain()

    filler = "The quick brown fox jumps over the lazy dog. " * 6
    t1 = f"USER: {filler}\nASSISTANT:"
    r1, _ = _turn(t1, 48)
    t2 = f"{t1}{r1}\nUSER: Tell me more. {filler}\nASSISTANT:"
    r2, _ = _turn(t2, 96)                 # the reply the client will lose
    t3 = f"{t2}{r2}\nUSER: And then? {filler}\nASSISTANT:"
    r3, _ = _turn(t3, 96)                  # the reply the client will lose
    t4 = f"{t3}{r3}\nUSER: Go on. {filler}\nASSISTANT:"
    _, _ = _turn(t4, 48)                   # the turn after it, so turn 3's checkpoints sit mid-list
    log.drain()

    # another conversation takes the slot: ours goes to the prompt cache, whose room is tight
    # enough (cache_ram) that saving the newcomer spills our entry to the disk tier
    _, _ = _turn(f"USER: Something else entirely. {filler * 2}\nASSISTANT:", 8)
    mid = log.drain()

    # the retry: the conversation without the last exchange, i.e. turn 3 sent again. Saving the
    # newcomer to make room for ours is what runs the cache ladder on our entry.
    _, timings = _turn(t3, 8)
    text = log.drain()
    assert "L2: spilled" in mid + text, \
        "precondition: the cache never came under pressure, so nothing had to survive anything"
    assert "cache ladder: degraded" not in mid + text, \
        "the ladder shed fidelity from the entry - its checkpoint rungs are retired, and a degraded entry " \
        "loses the resume points this retry is about"

    n_t2 = server.make_request("POST", "/tokenize", data={"content": t2}).body["tokens"]
    n_t3 = server.make_request("POST", "/tokenize", data={"content": t3}).body["tokens"]
    turn3_user_len = len(n_t3) - len(n_t2) - len(server.make_request("POST", "/tokenize", data={"content": r2}).body["tokens"])
    turn3_start = len(n_t2) + len(server.make_request("POST", "/tokenize", data={"content": r2}).body["tokens"])

    restored = [int(m) for m in RESTORED.findall(text)]
    assert restored, f"the retry did not restore any checkpoint: {timings}"
    # An identical retry lands on the deepest checkpoint the entry carries, which need not be the turn start: the
    # tail checkpoints of turn 3's own prompt are deeper, and for a request sharing the whole of turn 3 a deeper
    # one is the better answer. What is guarded here is that the resume stays *inside* turn 3.
    assert turn3_start <= restored[0] <= len(n_t3), (
        f"the retry restored from {restored[0]}, outside turn 3 ({turn3_start}..{len(n_t3)}): it resumed "
        f"above where its own prompt ends, or below the previous exchange")
    assert timings["prompt_n"] <= turn3_user_len + N_BATCH + 8, (
        f"the retry re-prefilled {timings['prompt_n']} tokens; turn 3's user message is {turn3_user_len}")

    # An *edit* of turn 3 finds nothing and re-prefills the conversation, and not because of the ranking: the
    # retry above took the cached entry into the slot, so what would have to answer is the slot's own state, and
    # a request diverging a few tokens into the slot's prompt is not offered the states the slot arrived with.
    t3_edit = t3.replace("And then?", "And then!!", 1)
    _, timings_edit = _turn(t3_edit, 8)
    edit_text = log.drain()
    restored_edit = [int(m) for m in RESTORED.findall(edit_text)]
    print(f"turn3_start = {turn3_start}, len(n_t3) = {len(n_t3)}, edit restored = {restored_edit}, "
          f"edit prompt_n = {timings_edit['prompt_n']} (turn 3's user message is {turn3_user_len})")
    if restored_edit:
        assert restored_edit[0] >= turn3_start, (
            f"the edit restored from {restored_edit[0]}, below turn 3's start at {turn3_start}: it resumed "
            f"into the previous exchange, whose reply the edit does not share")
