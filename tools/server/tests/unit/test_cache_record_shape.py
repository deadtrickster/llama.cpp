import os
import re
import time

import pytest
from utils import *

# Write amplification in the write-through: every pass rewrote a whole record - the state a span cannot
# carry, the draft context's whole state, the carried checkpoint states and the tail - to add a few windows of
# rows, then deleted the record it superseded. These tests pin the record's shape, section by section, and what
# a pass writes. The recurrent test model is the small analogue of the production hybrid: a fixed non-row state,
# checkpoints of the same size, and a record per boundary.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

WT_TOKENS = 32
N_BATCH = 32
MIN_STEP = 64

# the record as it lands, section by section: the MiB it holds of each
RECORD = re.compile(
    r"L2: wrote through\s+(\d+) tokens \(([0-9.]+) MiB: "
    r"main ([0-9.]+), draft ([0-9.]+), checkpoints ([0-9.]+) in (\d+), tail ([0-9.]+)\)")

PROMPT_A = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10


def record_server(cache_dir: str, log: str) -> ServerProcess:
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
    sp.n_ctx = 512
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = 0     # the whole-state form: the record carries everything, which is what is measured
    sp.checkpoint_min_step = MIN_STEP
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def settle(server: ServerProcess, log: str, done, seconds: float = 60.0) -> str:
    """the writer lands a record after the response, and the server only applies a write's result while a
    request runs: keep the loop turning until `done(text)` holds, and return the text. The turn is a tokenize, which
    needs no seat: a one-token completion takes the seat's conversation away from it, and the release that makes
    writes a record at the tip, inside the cadence this file is about"""
    deadline = time.time() + seconds
    text = read_log(log)
    while not done(text) and time.time() < deadline:
        res = server.make_request("POST", "/tokenize", data={"content": "tick"})
        assert res.status_code == 200, f"tokenize failed: {res.body}"
        time.sleep(0.1)
        text = read_log(log)
    return text


def last_record_at_least(text: str, tokens: float) -> bool:
    recs = records(text)
    return bool(recs) and max(r[0] for r in recs) >= tokens


def records(text: str) -> list[tuple[float, float, float, float, int, float, float]]:
    """(tokens, total, main, draft, checkpoints MiB, n checkpoints, tail) for every record that landed"""
    return [(float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), int(m[5]), float(m[6]))
            for m in RECORD.findall(text)]


def test_the_record_line_says_what_it_is_made_of(tmp_path):
    """The record's completion line names its sections and their MiB: the sum is the payload. Without it a
    reader cannot tell a conversation's rows from the state every pass rewrites, which is the number the
    write-through is tuned on."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "shape.log")
    server = record_server(cache_dir, log)
    server.start()

    try:
        complete(server, PROMPT_A)
        text = settle(server, log, lambda t: any(r[5] >= 2 for r in records(t)))
    finally:
        server.stop()

    recs = records(text)
    assert recs, f"no record line carries a section breakdown: {[l for l in text.splitlines() if 'wrote through' in l][-3:]}"

    # the last record covers the whole prompt, and the checkpoints every MIN_STEP tokens put two or more of
    # their states into it
    tokens, total, main, draft, ckpt, n_ckpt, tail = max(recs, key=lambda r: r[0])
    assert tokens >= 2 * MIN_STEP, f"precondition: the record covers only {tokens} tokens, too few for two checkpoints"
    assert n_ckpt >= 2, f"the record carries {n_ckpt} checkpoint state(s) where the checkpoints every {MIN_STEP} tokens promise two: {recs}"
    assert main > 0, f"the recurrent model's non-row state is missing from the record: {recs}"
    assert abs(total - (main + draft + ckpt + tail)) <= 0.1, \
        f"the sections do not add up to the record: {total} against {main} + {draft} + {ckpt} + {tail}"


# a record naming its checkpoint states: how many it names, how many of those the store wrote for the first
# time, and how many MiB that was
NAMED = re.compile(r"\+ (\d+) checkpoint state\(s\) named, (\d+) new, ([0-9.]+) MiB written")
RESTORED_CKPT = re.compile(r"restored (\d+) checkpoint state")


def test_checkpoint_states_land_in_the_store_once(tmp_path):
    """Every pass rewrote the carried checkpoint states with the record, though a state never changes once
    captured. A record now names them in the checkpoint store and carries none of their bytes; the store
    writes each state once, however many records name it, and a restart restores them from there. The wear
    rule below is what --no-cache-tier-carry-ckpt-trail selects: one state's bytes per record, at most."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "named.log")
    server = record_server(cache_dir, log)
    server.cache_carry_ckpt_trail = False
    server.start()

    try:
        complete(server, PROMPT_A)
        text = settle(server, log, lambda t: any(int(m[0]) >= 2 for m in NAMED.findall(t)))
    finally:
        server.stop()

    recs = records(text)
    assert recs, f"no record line carries a section breakdown: {[l for l in text.splitlines() if 'wrote through' in l][-3:]}"

    # every record past the first checkpoint names its states: the inline section is empty from the first
    # checkpoint on, where the checkpoints used to ride in every record
    with_ckpt = [r for r in recs if r[0] >= MIN_STEP]
    assert with_ckpt, f"precondition: no record covers a checkpoint: {recs}"
    inline = [(r[0], r[4], r[5]) for r in with_ckpt if r[4] > 0.0]
    assert not inline, \
        (f"{len(inline)} record(s) carry their checkpoint states inline, {sum(m for _, m, _ in inline):.3f} MiB "
         f"rewritten across the run where each state is written once: {inline}")

    named = [(int(m[0]), int(m[1]), float(m[2])) for m in NAMED.findall(text)]
    assert named, f"no record named a checkpoint state: {[l for l in text.splitlines() if 'checkpoint' in l][-3:]}"
    assert all(n >= 1 for n, _, _ in named), f"a record named no state although it carries checkpoints: {named}"

    # the states are written once: a record carries its newest state - the resume point a restore wants - and
    # names an older one only where the store already holds it. So a record writes at most one state's bytes,
    # and across the run the store holds one copy of each depth and nothing more. (It used to carry up to four
    # states, and a pass that moved the grid found all four new; that is what this now rules out.)
    per_state = named[0][2] / max(1, named[0][1]) if named[0][1] > 0 else 0.0
    if per_state == 0:
        per_state = next((mib / new for _, new, mib in named if new > 0), 0.0)
    assert per_state > 0, f"no record wrote a checkpoint state, so there is nothing to measure: {named}"

    for n, new, mib in named:
        assert new <= 1, \
            (f"a record naming {n} state(s) wrote {new} new: a record carries its newest state and names the "
             f"rest from the store, so at most one is new. {named}")
        assert mib <= per_state * 1.05, \
            f"a record wrote {mib:.3f} MiB of checkpoint states where one state is {per_state:.3f} MiB: {named}"

    written = sum(m for _, _, m in named)
    assert written <= per_state * len(named) + 0.05, \
        f"{written:.3f} MiB of checkpoint states written across {len(named)} records, more than one state each: {named}"

    # a restart reads the record back: its states come from the store, and the conversation is served from
    # the cache with a resume point below its tip
    log2 = str(tmp_path / "restart.log")
    server = record_server(cache_dir, log2)
    server.start()
    try:
        timings = complete(server, PROMPT_A + "And then the fox went home. ", n_predict=4)
        text2 = read_log(log2)
    finally:
        server.stop()

    assert timings["cache_n"] > 0, f"the record did not restore after the restart: {[l for l in text2.splitlines() if 'L2:' in l][-4:]}"
    restored = RESTORED_CKPT.search(text2)
    assert restored and int(restored.group(1)) >= 1, \
        f"no checkpoint state came back from the store with the entry: {[l for l in text2.splitlines() if 'checkpoint' in l][-4:]}"


def test_a_record_carries_only_the_newest_checkpoint_state(tmp_path):
    """The checkpoint grid moves with every pass, so a record that carried up to four states found all of them
    new: at 200k tokens that is 481 MiB of the record, every record. --no-cache-tier-carry-ckpt-trail keeps that
    rule: the newest state's bytes and an older one only where the store already has it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "newest.log")
    server = record_server(cache_dir, log)
    server.cache_carry_ckpt_trail = False
    server.start()

    try:
        complete(server, PROMPT_A)
        complete(server, PROMPT_A + "And then the fox went home. ", n_predict=2)
        text = settle(server, log, lambda t: len(NAMED.findall(t)) >= 2)
    finally:
        server.stop()

    named = [(int(m[0]), int(m[1]), float(m[2])) for m in NAMED.findall(text)]
    assert len(named) >= 2, \
        f"precondition: {len(named)} record(s) named checkpoint states: {[l for l in text.splitlines() if 'checkpoint' in l][-4:]}"

    # one state's bytes per record: what the store already holds is named, not carried, so the count of named
    # states may be higher than one while the bytes are not
    assert all(new <= 1 for _, new, _ in named), \
        (f"a record wrote more than one checkpoint state's bytes: {named}")
    assert sum(new for _, new, _ in named) <= len(named), \
        (f"{sum(new for _, new, _ in named)} checkpoint states were written across {len(named)} records: a record "
         f"carries the newest one's bytes and no more. {named}")

    # and the resume point survives: a restart finds a state below its tip
    log2 = str(tmp_path / "restart.log")
    server = record_server(cache_dir, log2)
    server.start()
    try:
        timings = complete(server, PROMPT_A + "And then the fox went home. ", n_predict=4)
        text2 = read_log(log2)
    finally:
        server.stop()

    assert timings["cache_n"] > 0, f"the record did not restore after the restart: {[l for l in text2.splitlines() if 'L2:' in l][-4:]}"
    restored = RESTORED_CKPT.search(text2)
    assert restored and int(restored.group(1)) >= 1, \
        f"the newest state did not come back with the entry: {[l for l in text2.splitlines() if 'checkpoint' in l][-4:]}"


def test_an_inline_record_still_loads(tmp_path):
    """A record written the v7 way, checkpoint states inline, by a build that had no checkpoint store or by
    the version pin, restores under this build unchanged."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "inline.log")
    server = record_server(cache_dir, log)
    server.env["LLAMA_SERVER_L2_RECORD_VERSION"] = "7"
    server.start()

    try:
        complete(server, PROMPT_A)
        text = settle(server, log, lambda t: last_record_at_least(t, 2 * MIN_STEP))
    finally:
        server.stop()

    recs = [r for r in records(text) if r[0] >= MIN_STEP]
    assert recs and sum(r[4] for r in recs) > 0, f"precondition: the pinned layout did not put the states inline: {recs}"

    server = record_server(cache_dir, str(tmp_path / "restart.log"))
    server.start()
    try:
        timings = complete(server, PROMPT_A + "And then the fox went home. ", n_predict=4)
        text2 = read_log(server.log_path)
    finally:
        server.stop()

    assert timings["cache_n"] > 0, f"the inline record did not restore: {[l for l in text2.splitlines() if 'L2:' in l][-4:]}"
    assert RESTORED_CKPT.search(text2), \
        f"the inline checkpoint states did not come back with the entry: {[l for l in text2.splitlines() if 'checkpoint' in l][-4:]}"


def test_an_inline_record_restores_into_a_strict_arena(tmp_path):
    """[l2-arena] The inline states of a v7 record land in their own arena buffers as the section is read, in small
    units, with the arena strict: the record restores, its states come back, and the answers match a server that
    never had a cache. A second request that leaves the record below its tip skips states, which are read past."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "inline.log")
    server = record_server(cache_dir, log)
    server.env["LLAMA_SERVER_L2_RECORD_VERSION"] = "7"
    server.start()
    try:
        complete(server, PROMPT_A)
        text = settle(server, log, lambda t: last_record_at_least(t, 2 * MIN_STEP))
    finally:
        server.stop()

    recs = [r for r in records(text) if r[0] >= MIN_STEP]
    assert recs and sum(r[4] for r in recs) > 0, f"precondition: the pinned layout did not put the states inline: {recs}"

    cont = PROMPT_A + "And then the fox went home. "
    early = PROMPT_A[: len(PROMPT_A) // 2] + "A different ending. "

    def answers(sp: ServerProcess) -> list:
        out = []
        for p in (cont, early):
            res = sp.make_request("POST", "/completion", data={"prompt": p, "n_predict": 8, "cache_prompt": True,
                                                              "temperature": 0.0, "top_k": 1})
            assert res.status_code == 200, res.body
            out.append((res.body["content"], res.body["timings"]["cache_n"]))
        return out

    server = record_server(cache_dir, str(tmp_path / "restart.log"))
    server.env.update({"LLAMA_STATE_BUF_ARENA_MIB": "16", "LLAMA_STATE_BUF_ARENA_STRICT": "1",
                       "LLAMA_SERVER_RESTORE_UNIT_BYTES": "4096"})
    server.start()
    try:
        got = answers(server)
        text2 = read_log(server.log_path)
    finally:
        server.stop()

    assert got[0][1] > 0, f"the inline record did not restore: {[l for l in text2.splitlines() if 'L2:' in l][-4:]}"
    assert RESTORED_CKPT.search(text2), \
        f"the inline states did not come back: {[l for l in text2.splitlines() if 'checkpoint' in l][-4:]}"
    assert "does not match its checksum" not in text2 and "truncated checkpoint" not in text2

    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    server = record_server(cold_dir, str(tmp_path / "cold.log"))
    server.start()
    try:
        ref = answers(server)
    finally:
        server.stop()

    assert [a for a, _ in got] == [a for a, _ in ref], (got, ref)


# the draft's rows as their own groups: how many of its window list the store wrote for the first time, and their MiB
DRAFT_GROUPS = re.compile(r"\+ (\d+) of (\d+) draft row groups new, ([0-9.]+) MiB written")

DRAFT_MODEL = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M-q4_0.gguf"))


def draft_server(cache_dir: str, log: str) -> ServerProcess:
    if not os.path.exists(DRAFT_MODEL):
        pytest.skip(f"draft test model not available: {DRAFT_MODEL}")

    # the draft is the stories15M q4_0 these tests already draft with, and the target is the model it shares a
    # vocab with; 256 tokens is all that model trains for, so the prompts stay short
    sp = ServerPreset.stories15m_moe()
    sp.model_draft = DRAFT_MODEL
    sp.spec_type = "draft-simple"
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_predict = 8
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = WT_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def test_the_draft_rows_are_written_once_not_with_every_record(tmp_path):
    """The draft context's KV went into every record whole, and it grows with the conversation: a pass rewrote
    it to add a few windows of rows. With a group list of its own the pass stores the new rows once, and the
    record keeps only the draft state a span cannot carry."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "draft.log")
    server = draft_server(cache_dir, log)
    server.start()

    try:
        complete(server, PROMPT_A[:PROMPT_A.index(". ") + 2] * 4)
        settle(server, log, lambda t: len(records(t)) >= 1)

        # a second, longer turn on the same conversation: this pass adds windows, it does not rewrite them
        complete(server, PROMPT_A[:PROMPT_A.index(". ") + 2] * 8)
        text = settle(server, log, lambda t: len(records(t)) >= 2)
    finally:
        server.stop()

    recs = records(text)
    assert len(recs) >= 2, f"two passes made {len(recs)} record(s): {[l for l in text.splitlines() if 'wrote through' in l][-3:]}"

    tokens, total, main, draft, ckpt, n_ckpt, tail = max(recs, key=lambda r: r[0])
    assert tokens >= 2 * WT_TOKENS, f"precondition: the record covers only {tokens} tokens"

    groups = DRAFT_GROUPS.findall(text)
    assert groups, (f"the draft's rows went into the record again ({draft} MiB at {tokens} tokens): no line says "
                    f"the store wrote any of them: {[l for l in text.splitlines() if 'L2:' in l][-6:]}")
    assert float(draft) < 0.2, \
        f"the record still carries {draft} MiB of draft state at {tokens} tokens, rows the store already has: {recs}"


# a pass that put new rows in the store, whether or not it named them
ROWS_NEW = re.compile(r"\+ (\d+) of (\d+) row groups new")



def cadence_server(cache_dir: str, log: str, record_tokens: int) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 1024
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = WT_TOKENS
    sp.cache_record_tokens = record_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def run_cadence(cache_dir: str, log: str, record_tokens: int, prompt: str) -> str:
    os.makedirs(cache_dir)
    server = cadence_server(cache_dir, log, record_tokens)
    server.start()

    try:
        timings = complete(server, prompt)
        # the records land after the reply: wait for the one at the prompt's last cadence boundary
        n = timings["prompt_n"] + timings.get("cache_n", 0)
        cadence = record_tokens if record_tokens > 0 else WT_TOKENS
        text = settle(server, log, lambda t: last_record_at_least(t, n // cadence * cadence))
    finally:
        server.stop()

    return text


def test_a_record_lags_its_rows_by_the_cadence(tmp_path):
    """The rows of a snapshot are written once and never again; its record - the state a span cannot carry -
    is rewritten whole by every pass. With a cadence the passes in between stage their rows and name nothing,
    so the same conversation is named 4 times instead of 17."""
    prompt = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 12

    every = run_cadence(str(tmp_path / "every"), str(tmp_path / "every.log"), 0, prompt)
    lagged = run_cadence(str(tmp_path / "lagged"), str(tmp_path / "lagged.log"), 4 * WT_TOKENS, prompt)

    rec_every = records(every)
    rec_lagged = records(lagged)

    assert rec_every, f"precondition: no record landed at all: {[l for l in every.splitlines() if 'L2:' in l][-4:]}"
    assert int(max(r[0] for r in rec_every)) >= 4 * WT_TOKENS, \
        f"precondition: the every-pass run made no record past the cadence: {rec_every}"

    # every pass names the list, so its records sit one window apart; the cadence puts them a cadence apart,
    # and the rows of the passes in between are in the store all the same
    def gaps(recs: list) -> set:
        lens = sorted(int(r[0]) for r in recs)
        return {b - a for a, b in zip(lens, lens[1:])}

    assert gaps(rec_lagged) == {4 * WT_TOKENS}, \
        (f"the records of the lagged run came {sorted(gaps(rec_lagged))} tokens apart, not one per cadence of "
         f"{4 * WT_TOKENS}: {rec_lagged}")
    assert 4 * WT_TOKENS not in gaps(rec_every), \
        f"the every-pass run skipped records it should have written: {rec_every}"

    assert len(rec_lagged) * 2 <= len(rec_every), \
        (f"the cadence barely moved the record count: {len(rec_lagged)} against {len(rec_every)} records for "
         f"the same rows")
