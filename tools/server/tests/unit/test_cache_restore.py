import glob
import os
import re
import shutil
import struct
import threading
import time

import pytest
from utils import *

# [cache-restore] Bringing a spilled conversation back. Four properties, none of them visible in a response
# body on its own, all read out of the server log next to the timings that carry the reuse:
#
#   - a conversation the previous run left on disk comes back as state, not as a prefill
#   - a restore the KV pool cannot host is refused before its file is opened: the refusal costs a log line,
#     the entry stays for the next turn, and the request is served by prefilling
#   - the read is a series of units with the task queue drained between them, so a long restore does not hold
#     the server thread for its whole length
#   - a model that keeps recurrent state has that state at the tip of the entry, so an entry of one is refused
#     (not read) for a request that does not go past the tip - see the last test for all three shapes
#
# Same tiny qwen4exp as the write-through tests (recurrent state, so one whole sequence is the unit of a
# snapshot), CPU only, and the model is a test input rather than a download, so the tests skip when it is not
# there.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

RAM_MIB = 2

# the pool is sized from --ctx-size and a sequence is capped at the model's train ctx (256 here). one
# conversation that filled the context is then longer than the pool can host: its entry needs its own length
# plus a token and a seat. at a larger --ctx-size nothing this model can produce is big enough to be refused
N_CTX = 256

PROMPT_A = (
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10
)

# server A's reply is long on purpose: the entry it leaves is prompt + reply, longer than the prompt the next
# turn sends, which is what makes an entry the pool cannot host
N_REPLY = 64

# the deep-reuse window the requests ask for (see make_server: a recurrent state is reused from a checkpoint)
N_CACHE_REUSE = 32

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens \(([\d.]+) MiB\) in (\d+) ms")
REFUSED = re.compile(r"restore refused")
SPILL_NAME = re.compile(r"-(\d+)-[0-9a-f]{16}\.spill$")


def spill_files(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def spill_token_ids(path: str) -> list[int]:
    """the token list a spill file carries. the layout is the writer's: u32 magic, u32 version, u64
    header_bytes, then the header section - u64 length and that many bytes of packed tokens, u32 checkpoint
    count and the checkpoints, then the deep_reuse flag. the packed tokens are server_tokens::serialize():
    a LLAMA_TOKEN_NULL marker, a state version, a count and that many u32 ids, then the media-key count and
    any media chunks (0 here - a text prompt).

    A test cannot hold a conversation by its text: the entry on disk ends with the tokens the model
    generated, and their text re-tokenizes to a different number of ids. The file's own list is the exact
    handle, and the server takes a prompt as a list of token ids. What the request then reuses depends on the
    model class: an attention sequence matches its cached rows and reuses whatever the request's length is, a
    recurrent one keeps its state at the tip the entry was written at and resumes only for a request that goes
    past it (the last test measures all three shapes)."""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 spill file (magic {magic:#x}, expected 0x4C325350 'L2SP')"
        assert version in (2, 3, 4), f"{path}: spill format version {version}, expected 2, 3 or 4"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)

    (packed_len,) = struct.unpack("<Q", hdr[:8])
    assert 8 + packed_len <= len(hdr), f"{path}: token section of {packed_len} bytes past a {len(hdr)}-byte header"
    words = struct.unpack(f"<{packed_len // 4}I", hdr[8:8 + packed_len])
    assert words and words[0] == 0xFFFFFFFF, f"{path}: packed tokens start with {words[0]:#x}, not the LLAMA_TOKEN_NULL marker"
    assert len(words) > 2, f"{path}: packed tokens hold no count"
    n_tokens = words[2]
    assert 3 + n_tokens <= len(words), f"{path}: the state claims {n_tokens} tokens, {len(words) - 3} ids follow"
    return list(words[3:3 + n_tokens])


def spill_checkpoints(path: str) -> list[tuple[int, int]]:
    """the context checkpoints a spill file carries, as (n_tokens, state_bytes) in the order the writer stored
    them. after the packed tokens the header holds a u32 count and then, per checkpoint, an i64 n_tokens, an i32
    id_task and two i32 positions - and since v4, a u64 saying how many bytes of that checkpoint's state follow
    the payload.

    This is the only way a test can ask where a conversation's resume points sit: the depths are what the grid
    decides and what a request that diverges is measured against, and neither of those appears in a response."""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 spill file (magic {magic:#x}, expected 0x4C325350 'L2SP')"
        assert version == 4, f"{path}: spill format version {version}, expected 4 - the one that carries checkpoint states"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)

    (packed_len,) = struct.unpack("<Q", hdr[:8])
    off = 8 + packed_len
    assert off + 4 <= len(hdr), f"{path}: header of {len(hdr)} bytes ends before the checkpoint count"
    (n_ckpt,) = struct.unpack("<I", hdr[off:off + 4])
    off += 4

    out = []
    for i in range(n_ckpt):
        assert off + 28 <= len(hdr), f"{path}: checkpoint {i} of {n_ckpt} runs past the {len(hdr)}-byte header"
        n_tokens, _id_task, _pos_min, _pos_max, state_bytes = struct.unpack("<qiiiq", hdr[off:off + 28])
        out.append((n_tokens, state_bytes))
        off += 28
    assert off + 1 <= len(hdr), f"{path}: no deep_reuse flag after {n_ckpt} checkpoints"
    return out


def make_server(cache_dir: str, log: str, *, attention: bool = False, n_ctx: int = N_CTX,
                n_predict: int = 4, pool_static: bool = False,
                spill_ckpt_mib: int | None = None, checkpoint_grid: int | None = None,
                env: dict | None = None) -> ServerProcess:
    if attention:
        # an attention-only model, already in the test cache. the difference is not the size of the state but
        # what a restored state can be resumed at: an attention sequence matches its cached rows directly, so
        # the reuse a restart earned shows up in the timings for any request length. a recurrent sequence keeps
        # its state at one position - the tip the entry was written at - and resumes only for a request past it
        sp = ServerPreset.tinyllama2()
        sp.n_ctx = n_ctx
    else:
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
    sp.kv_unified = True      # the restore ladder prices cells only with a unified pool, and the pool
                              # fingerprint is part of the spill file name: the same flag on both servers
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = n_predict
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.cache_wt_tokens = 32   # so the conversation is on disk before any eviction happens
    sp.cache_group_tokens = 0  # [cache-pack] this file reads the whole-state spill header (its versions, its
                               # checkpoint list, the resume point it carries); row groups are on by default now
                               # and write a record of a different shape. the grouped restore is
                               # unit/test_cache_groups.py::test_grouped_server_restores_from_row_groups
    if not attention:
        # the checkpoint machinery a recurrent conversation needs to be offered reuse at all (the same trio
        # unit/test_recurrent_cache_reuse.py sets). it is what lets a regeneration reuse 164 of 168 inside a
        # live slot; the disk tier carries only the checkpoints' metadata, so an entry that comes back from a
        # file has nothing below its tip - that is the gap the last test measures
        sp.n_cache_reuse = N_CACHE_REUSE
        sp.n_ctx_checkpoints = 64
        sp.checkpoint_min_step = 64
    sp.pool_static = pool_static
    if spill_ckpt_mib is not None:
        # 0 = a spill file carries the checkpoints' metadata only, which is all a v3 file ever held
        sp.cache_spill_checkpoint_mib = spill_ckpt_mib
    if checkpoint_grid is not None:
        sp.checkpoint_grid = checkpoint_grid
    sp.server_metrics = True  # /metrics is the probe that asks the queue, and it needs the flag
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
    return sp


def complete_turn(server: ServerProcess, prompt, n_predict: int = 4, cache_prompt: bool = True) -> tuple[dict, str]:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": cache_prompt,
        "n_cache_reuse": N_CACHE_REUSE,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"], res.body.get("content", "")


def complete(server: ServerProcess, prompt, n_predict: int = 4) -> dict:
    return complete_turn(server, prompt, n_predict)[0]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def only_the_tip_entry(cache_dir: str) -> None:
    """leave one spill file in the directory: the longest. Write-through leaves a snapshot at every boundary, and
    a shorter one is a *better* match for a request that starts with it (f_keep 1.0 beats 168/231), so with them
    present a request is served from a state shorter than itself - a different question, and one whose answer
    depends on which snapshots the writer happened to release before it stopped."""
    files = spill_files(cache_dir)
    assert files, f"nothing reached the disk tier: {os.listdir(cache_dir)}"
    tip = max(files, key=lambda p: int(SPILL_NAME.search(p).group(1)))
    for path in files:
        if path != tip:
            os.remove(path)


def leave_a_conversation_on_disk(tmp_path, n_predict: int = N_REPLY, attention: bool = False,
                                 spill_ckpt_mib: int | None = None,
                                 checkpoint_grid: int | None = None) -> tuple[str, int, list[int]]:
    """run one conversation on a server that writes it through, then shut that server down. the cache
    directory is left holding the state; with it, the token count of the prompt and the token ids of the
    conversation as the disk holds it - the follow-up turn re-sends those, which is the shape a restore can
    actually serve (see spill_token_ids)"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    log = str(tmp_path / "server_a.log")

    server = make_server(cache_dir, log, n_predict=n_predict, attention=attention, spill_ckpt_mib=spill_ckpt_mib,
                         checkpoint_grid=checkpoint_grid)
    server.start()
    try:
        timings, _ = complete_turn(server, PROMPT_A, n_predict=n_predict)
    finally:
        server.stop()

    assert timings["cache_n"] == 0, "precondition: the first turn had nothing cached"
    n_prompt = timings["prompt_n"]
    files = spill_files(cache_dir)
    assert files, f"nothing reached the disk tier: {os.listdir(cache_dir)}"
    tip = max(files, key=lambda p: int(SPILL_NAME.search(p).group(1)))
    ids = spill_token_ids(tip)
    assert len(ids) >= n_prompt, f"the entry on disk ({len(ids)} ids) is shorter than the prompt ({n_prompt})"
    return cache_dir, n_prompt, ids


def test_a_conversation_left_on_disk_comes_back_after_restart(tmp_path):
    """The point of the disk tier: a restart costs the process, not the conversation.

    On the attention model, where a restored state is something a turn can be served from."""
    cache_dir, n_prompt, conversation = leave_a_conversation_on_disk(tmp_path, attention=True)
    log = str(tmp_path / "server_b.log")

    server = make_server(cache_dir, log, attention=True)
    server.start()
    try:
        timings = complete(server, conversation)
        text = read_log(log)
    finally:
        server.stop()

    restored = RESTORED.findall(text)
    evidence = log_lines(text, "L2:", "prompt cache", "cache_n", "[pool]")
    assert restored, \
        f"the conversation was prefilled instead of read from the disk tier:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] > 0, \
        f"the state was read but nothing was reused ({timings}):\n" + "\n".join(evidence[-25:])
    # the reuse is the conversation, not a token or two: the state came back and only the tail is processed
    assert timings["prompt_n"] < len(conversation) // 4, \
        f"only {timings['cache_n']} of {len(conversation)} tokens were reused after the restore: {timings}"


def test_a_restore_the_pool_cannot_host_is_refused_without_reading(tmp_path):
    """An entry that cannot get the cells no matter who gives theirs up is refused before its file is opened,
    and the refusal says what it compared.

    A conversation that filled the context needs its own length plus a token and a seat - more than a static
    pool of that same size holds. Nothing is in the way to evict, the entry simply does not fit, so this is
    the pass-0 answer: give up nothing, read nothing, keep the entry, serve the turn by prefilling what does
    fit."""
    cache_dir, _, _ = leave_a_conversation_on_disk(tmp_path, n_predict=200)

    # leave exactly one entry, the one the conversation ended at (see only_the_tip_entry for why)
    only_the_tip_entry(cache_dir)

    log = str(tmp_path / "server_b.log")
    server = make_server(cache_dir, log, pool_static=True)
    server.start()
    try:
        timings = complete(server, PROMPT_A)
    finally:
        server.stop()

    text = read_log(log)
    evidence = log_lines(text, "L2:", "[pool]", "prompt cache")
    assert REFUSED.search(text), \
        "the restore was attempted instead of refused up front:\n" + "\n".join(evidence[-25:])
    assert not RESTORED.search(text), \
        f"a refused restore still read {RESTORED.findall(text)} in for nothing:\n" \
        + "\n".join(evidence[-25:])
    # the plan says both prices, so the refusal can be reviewed without re-running it
    refused = [line for line in text.splitlines() if REFUSED.search(line) and "vs prefilling" in line]
    assert refused, f"no refusal line comparing the costs:\n" + "\n".join(evidence[-25:])
    refused_line = refused[0]
    assert "reading" in refused_line and "vs prefilling" in refused_line, \
        f"the refusal does not compare the costs: {refused_line}"
    assert timings["cache_n"] == 0, f"the turn claims reuse it did not get: {timings}"
    assert timings["predicted_n"] >= 1, f"the refused restore broke the request: {timings}"


def test_a_long_restore_leaves_the_queue_moving(tmp_path):
    """The read is cut into units and each one runs with the queue drained around it, so a metrics scrape is
    answered while a restore is in flight instead of after it.

    The disk is made slow and the units small (the pair of LLAMA_SERVER_L2_WRITE_DELAY_MS): with the state
    read in 64 KiB units at 60 ms each, a restore is a few hundred milliseconds of queue-yielding windows.

    This one runs on the recurrent model, with the request one token past the entry: a recurrent state resumes
    for a request that goes past its tip (cache_n 199 of 200, measured) and that is the shape where a restore
    - and therefore a read worth yielding between - exists. the shapes that are refused before the file is
    opened are the last test's."""
    cache_dir, _, conversation = leave_a_conversation_on_disk(tmp_path)
    log = str(tmp_path / "server_b.log")

    delay_ms = 60
    server = make_server(cache_dir, log, env={
        "LLAMA_SERVER_RESTORE_UNIT_BYTES": "65536",
        "LLAMA_SERVER_RESTORE_DELAY_MS": str(delay_ms),
    })
    server.start()

    timings: dict = {}
    done_at: list[float] = []

    def run_request():
        # one token past the entry: a recurrent state resumes for a request that goes past its tip, and this
        # test needs the read to actually happen (see the last test for the shapes that are refused instead)
        timings.update(complete(server, conversation + [conversation[-1]]))
        done_at.append(time.monotonic())

    thread = threading.Thread(target=run_request, daemon=True)
    started_at = time.monotonic()
    thread.start()

    # wait for the restore to be under way, then scrape while it runs
    time.sleep(0.15)
    t0 = time.monotonic()
    res = server.make_request("GET", "/metrics")
    scrape_at = time.monotonic()

    thread.join(timeout=60)
    try:
        text = read_log(log)
    finally:
        server.stop()

    restored = RESTORED.findall(text)
    evidence = log_lines(text, "L2:", "[pool]", "prompt cache")
    assert restored, f"nothing was restored, the test proves nothing:\n" + "\n".join(evidence[-25:])

    # the delays were paid: the read happened in units, not in one go
    restore_ms = int(restored[-1][2])
    assert restore_ms >= 3 * delay_ms, \
        f"the restore took {restore_ms} ms, fewer than three units of {delay_ms} ms: {restored}"

    assert timings and done_at, f"the completion never returned:\n" + "\n".join(evidence[-25:])
    assert res.status_code == 200, f"the scrape failed: {res.body}"
    assert scrape_at < done_at[0], \
        f"the scrape waited for the whole restore ({scrape_at - t0:.3f} s), the queue was not drained"
    assert scrape_at - t0 < 0.5 * restore_ms / 1000.0, \
        f"the scrape waited {scrape_at - t0:.3f} s of a {restore_ms} ms restore: no yield between units"
    assert done_at[0] - started_at > 0.1, "the request finished before the scrape could be mid-restore"


def test_a_restored_recurrent_state_is_not_read_for_a_request_that_cannot_resume(tmp_path):
    """A recurrent or hybrid model keeps its sequence state in ONE position: the tip the entry was written at.
    So an entry of one resumes only for a request that goes past that tip - and reading it for a request that
    does not is a file opened for a full prefill.

    Measured on the pristine pre-write-through HEAD with an entry of 199 tokens, three shapes:

      conversation + one new token : restored, cache_n 199 / prompt_n 1   <- a real next turn
      the identical conversation   : restored, cache_n 0 / prompt_n 199   <- the read bought nothing
      a regeneration (first 168)   : restored, cache_n 0 / prompt_n 168   <- same

    The last two also answered exactly what a server with an empty cache answered, so nothing was served wrong -
    the state was just never usable: re-evaluating an earlier token on a state that already consumed the tip
    would consume the tip twice. In a live slot the same regeneration reuses 164 of 168, because the slot holds
    context checkpoints - states below the tip. What this pins is the refusal for a file that carries their
    metadata and not their state; what the states buy is the test after this one.

    Pinned with --cache-spill-checkpoint-mib 0: that is a file carrying checkpoint metadata and no checkpoint
    state, which is every file written before phase 3 and every file written with the budget switched off. With
    the states carried, the same two shapes reuse - see the test after this one."""
    cache_dir, n_prompt, conversation = leave_a_conversation_on_disk(tmp_path, spill_ckpt_mib=0)
    n_entry = len(conversation)

    def shape(dir_name: str) -> str:
        # each shape gets its own copy of the cache, holding only the entry the conversation ended at: the
        # shorter write-through snapshots of the same conversation are prefixes of the request and would be
        # matched instead, which is a different question from the one this test asks
        dst = str(tmp_path / dir_name)
        shutil.copytree(cache_dir, dst)
        only_the_tip_entry(dst)
        return dst

    def run(dir_name: str, prompt, log_name: str) -> tuple[dict, str]:
        log = str(tmp_path / log_name)
        server = make_server(dir_name, log, spill_ckpt_mib=0)
        server.start()
        try:
            timings = complete(server, prompt)
            text = read_log(log)
        finally:
            server.stop()
        return timings, text

    # 1. one token past the tip: read, and the whole conversation reused
    timings, text = run(shape("cache_extend"), conversation + [conversation[-1]], "extend.log")
    evidence = log_lines(text, "L2:", "[pool]")
    assert RESTORED.search(text), \
        f"a request past the tip should read the entry and resume from it:\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] == n_entry, \
        f"the resume should cover the whole entry of {n_entry} tokens: {timings}"
    assert timings["prompt_n"] == 1, f"only the new token should be processed: {timings}"

    # 2 and 3. the identical conversation, and a regeneration of its first n_prompt tokens: no read, and the
    # refusal says what it compared. the entry is kept - a later turn that does go past the tip wants it
    for name, prompt in (("exact", conversation), ("prefix", conversation[:n_prompt])):
        timings, text = run(shape(f"cache_{name}"), prompt, f"{name}.log")
        evidence = log_lines(text, "L2:", "[pool]")
        assert not RESTORED.search(text), \
            f"the {name} shape read a state it cannot resume: {RESTORED.findall(text)}"
        refused = [line for line in text.splitlines() if REFUSED.search(line)]
        assert refused, \
            f"the {name} shape prefilled without saying why the entry was not read:\n" + "\n".join(evidence[-25:])
        assert "recurrent" in refused[0] and "below the tip" in refused[0], \
            f"the refusal does not name the reason: {refused[0]}"
        assert timings["cache_n"] == 0, f"the {name} shape claims reuse it cannot have had: {timings}"
        assert timings["prompt_n"] == len(prompt), f"the {name} shape did not process its own prompt: {timings}"
        assert spill_files(str(tmp_path / f"cache_{name}")), \
            f"the refused {name} shape left the disk tier without an entry for the next turn"


CKPT_STATES = re.compile(r"restored (\d+) checkpoint state")


def test_a_regeneration_after_a_restart_resumes_below_the_tip(tmp_path):
    """A conversation that comes back from a file resumes where a live slot would: below its tip.

    The gap the test above pins is that a spill file carried the entry's state at one position and the metadata
    of its context checkpoints without their state. A live slot has those states, which is why the same
    regeneration reuses there and prefills here. So the file now carries the newest checkpoints' states with
    the entry (--cache-spill-checkpoint-mib, 512 MiB per entry by default, at most 8 checkpoints), index_disk
    keeps their metadata from the header, and unspill turns them back into checkpoints the reuse loop can pick.

    Same two shapes, same entry, the states carried:

      the identical conversation   : restored, cache_n > 0  <- was 0 with prompt_n 199
      a regeneration (first 168)   : restored, cache_n > 0  <- was 0 with prompt_n 168

    What a resumed turn answers is the check that matters more than the count: a checkpoint state is a state at
    a depth, and if the bytes restored were the wrong depth the turn would still return 200 and text. So each
    shape's answer is compared with the same turn on a server that cached nothing."""
    cache_dir, n_prompt, conversation = leave_a_conversation_on_disk(tmp_path)

    def run(dir_name: str, prompt, log_name: str):
        src = str(tmp_path / dir_name)
        if not os.path.isdir(src):
            shutil.copytree(cache_dir, src)
            # the request must be served from the entry the conversation ended at, not from one of the shorter
            # snapshots of it - those are a resume point the disk tier earned without the checkpoint states
            only_the_tip_entry(src)
        log = str(tmp_path / log_name)
        server = make_server(src, log)
        server.start()
        try:
            timings, answer = complete_turn(server, prompt, n_predict=8)
            text = read_log(log)
        finally:
            server.stop()
        return timings, answer, text

    shapes = (("exact", conversation), ("prefix", conversation[:n_prompt]))

    # what each turn says when nothing was cached: the answer a resume has to reproduce. cache_prompt=false
    # takes the whole lookup out (server-context.cpp:7192), so the reference server prefills both prompts and
    # the second one cannot be served off what the first left in a seat
    empty_dir = str(tmp_path / "cache_empty")
    os.makedirs(empty_dir, exist_ok=True)
    empty_log = str(tmp_path / "empty.log")
    answer_empty = {}
    server = make_server(empty_dir, empty_log)
    server.start()
    try:
        for name, prompt in shapes:
            _, answer_empty[name] = complete_turn(server, prompt, n_predict=8, cache_prompt=False)
    finally:
        server.stop()

    for name, prompt in shapes:
        timings, answer, text = run(f"cache_carry_{name}", prompt, f"{name}-carry.log")
        evidence = log_lines(text, "L2:", "[pool]", "checkpoint")

        states = CKPT_STATES.search(text)
        assert states, \
            f"the {name} shape came back without any checkpoint state, so it had nothing to resume at:\n" \
            + "\n".join(evidence[-25:])
        assert timings["cache_n"] > 0, \
            f"the {name} shape prefilled all {len(prompt)} tokens although the entry carries checkpoints: {timings}"
        assert timings["cache_n"] + timings["prompt_n"] == len(prompt), \
            f"the {name} shape accounts its tokens wrong (cache_n {timings['cache_n']} + prompt_n " \
            f"{timings['prompt_n']} != {len(prompt)}): {timings}"
        assert timings["predicted_n"] >= 1, f"the {name} shape produced nothing: {timings}"
        assert answer == answer_empty[name], \
            f"the {name} shape answered differently from an empty cache - a resumed state at the wrong depth " \
            f"looks exactly like a working one:\n  resumed: {answer!r}\n  empty:   {answer_empty[name]!r}"


GRID = 64  # the test conversation is 231 tokens, so a production grid would never be reached by it


def test_a_restored_conversation_has_a_resume_point_on_the_grid(tmp_path):
    """Where a conversation's resume points sit is a property of the file, not of what the slot happened to do.

    Placement before the grid measured from the last checkpoint (break when `n > last + min_step`), so a chain of
    them drifted one token per step - measured on this model at 65, 130, 164 - and nothing about a conversation
    read back from disk said how far below the point a request diverged the nearest state happened to be. On a
    260k conversation that is the difference between re-prefilling 8k and re-prefilling everything below wherever
    the chain landed.

    `--checkpoint-grid N` (8192 by default) takes the mid-prompt checkpoints at absolute multiples of N, and with
    the grid on adds the tail checkpoint at prompt end minus 30: the tip checkpoint sits above a request that
    diverges inside the last few tokens of the prompt, so without that one the deepest thing such a request can
    resume at is the last grid point. The states carried are the newest under --cache-spill-checkpoint-mib (the
    test above), newest first, so the grid is what decides how deep a restored conversation reaches: one carried
    checkpoint per grid span.

    Read out of the file the conversation left, because the depths are the whole claim - and a request that
    resumed from a shallower point than the grid promises still answers 200."""
    cache_dir, n_prompt, _ = leave_a_conversation_on_disk(tmp_path, checkpoint_grid=GRID)
    only_the_tip_entry(cache_dir)
    tip = max(spill_files(cache_dir), key=lambda p: int(SPILL_NAME.search(p).group(1)))

    carried = spill_checkpoints(tip)
    depths = [n for n, state_bytes in carried if state_bytes > 0]
    assert depths, f"{tip} carries no checkpoint state at all: {carried}"

    on_grid = [d for d in depths if d % GRID == 0]
    assert len(on_grid) >= 2, \
        f"no absolute resume points: {tip} carries {carried} and only {on_grid} of those are multiples of the " \
        f"grid ({GRID}). the relative chain lands one token past each multiple (65, 130, ...), which is a depth " \
        f"no reader can price in advance"

    spans = [b - a for a, b in zip(on_grid, on_grid[1:])]
    assert GRID in spans, \
        f"the grid points {tip} carries are {on_grid}, none two of them one grid span apart ({spans}) - a " \
        f"divergence between two re-prefills more than the grid promises"

    assert n_prompt - 30 in depths, \
        f"no tail checkpoint 30 tokens before the end of the {n_prompt}-token prompt: {depths}. the tip " \
        f"checkpoint sits above a request that diverges inside the last few tokens, so such a request has " \
        f"nothing below it but the last grid point"

    # and the tail checkpoint the fork already had is still there. the grid adds a resume point, it does not
    # take one away - a third offset written over the second instead of beside it is exactly how this went
    # missing the first time this ran: 64, 128, 136, 138 and nothing at the end of the prompt
    assert n_prompt - 4 in depths, \
        f"the checkpoint 4 tokens before the end of the {n_prompt}-token prompt is gone: {depths}. a request " \
        f"that continues the prompt exactly now re-prefills a tail it used to resume above"


def test_the_deepest_resume_point_wins_over_a_shorter_entry_of_the_same_conversation(tmp_path):
    """Which entry a request is served from decides how much of it is re-prefilled, and the ranking was decided
    by a fraction that measures something else.

    `find_better` ordered the candidates with `f_keep = lcp / entry_len`: an entry had to preserve a larger
    fraction of *itself* than the incumbent to be considered at all. That is the trap the plan records for the
    shorter write-through snapshots, and a disk tier that outlives a change makes it expensive: an entry of 175
    tokens written before checkpoint states were carried (a v3 file, or one written with
    --cache-spill-checkpoint-mib 0) is 96% of itself against a 168-token request, so it wins the match from the
    entry of 231 tokens that carries a checkpoint state at 164 - and then load() refuses it, because it holds
    nothing below its tip. Measured on the tier this builds, before the change:

        L2: restore refused: the entry holds a recurrent state at the end of 175 tokens and the request is 168
        cache_n 0, prompt_n 168

    The floor that keeps a large entry from being consumed by an unrelated short prompt (`f_keep < 0.25`) still
    applies; what changed is that clearing it is enough, and what ranks is the depth the entry can serve this
    request from - its tip when the request goes past it, otherwise its deepest checkpoint whose state is really
    there, at or below where the request diverges.

    The two entries are written by two servers with two different budgets over two directories and put in one,
    because that is what a tier that survived the upgrade looks like - and because the write-through snapshots
    of a single run are all released once its final entry lands, leaving one file and no ranking to test.
    """
    old_dir, n_prompt, _ = leave_a_conversation_on_disk(tmp_path / "old", n_predict=8,
                                                        spill_ckpt_mib=0, checkpoint_grid=GRID)
    new_dir, _, conversation = leave_a_conversation_on_disk(tmp_path / "new", n_predict=64,
                                                            checkpoint_grid=GRID)

    tier = str(tmp_path / "tier")
    os.makedirs(tier, exist_ok=True)
    for src in (new_dir, old_dir):  # the state-carrying files win a name collision
        for name in os.listdir(src):
            if name.endswith(".spill") and not os.path.exists(os.path.join(tier, name)):
                shutil.copy(os.path.join(src, name), tier)

    files      = spill_files(tier)
    entries    = {int(SPILL_NAME.search(p).group(1)): p for p in files}
    carried    = {int(SPILL_NAME.search(p).group(1)):
                  [n for n, state_bytes in spill_checkpoints(p) if state_bytes > 0] for p in files}

    # the request regenerates the prompt: below the tip of every entry of this conversation, so nothing but a
    # checkpoint state can serve it
    cut = n_prompt

    shorter = max((n for n in entries if n < max(entries)), default=None)
    assert shorter and shorter > cut, \
        f"the tier needs an entry longer than the {cut}-token request and shorter than the tip: {sorted(entries)}"
    assert not carried[shorter], \
        f"the shorter entry of {shorter} tokens carries checkpoint states {carried[shorter]}, so it can resume " \
        f"this request and the ranking question is gone"

    deep = max((d for n, ds in carried.items() for d in ds if d <= cut), default=0)
    assert deep > 0, f"no entry carries a state at or below {cut} tokens: {carried}"

    log = str(tmp_path / "server_b.log")
    server = make_server(tier, log)
    server.start()
    try:
        timings, answer = complete_turn(server, conversation[:cut], n_predict=8)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "[pool]", "prompt cache", "checkpoint")
    assert timings["cache_n"] == deep, \
        f"a {cut}-token request should be served by the entry that carries a state at {deep} tokens, and got " \
        f"cache_n {timings['cache_n']}. the entry of {shorter} tokens preserves {cut}/{shorter} of itself, so " \
        f"f_keep put it first and it carries no state at all - the shallower resume point beat the deeper one. " \
        f"entries {sorted(entries)}, carried states {carried}\n" + "\n".join(evidence[-25:])
    assert timings["cache_n"] + timings["prompt_n"] == cut, \
        f"the resume and the prefill do not account for the request: {timings}"
    assert timings["predicted_n"] >= 1, f"the request produced nothing: {timings}"

    # the entry that could not serve the turn is skipped, not dropped: a later turn past its tip wants it
    assert spill_files(tier) == files, \
        f"the entry that lost the ranking is gone from the tier: {sorted(os.listdir(tier))}"

    # the depth has to be the right depth, not merely a deeper one: a state restored from the wrong position
    # answers 200 with plausible text. compare against the same turn on a server that cached nothing
    empty_dir = str(tmp_path / "cache_empty")
    os.makedirs(empty_dir, exist_ok=True)
    empty_log = str(tmp_path / "empty.log")
    server = make_server(empty_dir, empty_log)
    server.start()
    try:
        _, answer_empty = complete_turn(server, conversation[:cut], n_predict=8, cache_prompt=False)
    finally:
        server.stop()

    assert answer == answer_empty, \
        f"resuming at {deep} answered differently from a full prefill of the same {cut} tokens - a state at the " \
        f"wrong depth looks exactly like a working one:\n  resumed: {answer!r}\n  empty:   {answer_empty!r}"


def test_a_replaced_model_file_starts_a_new_cache_namespace(tmp_path):
    """[cache-index] The disk cache is keyed by what the model file *is*, not only by where it is and what shape
    it has.

    Two GGUFs of the same architecture, geometry and quantization - a rebuild, a re-download, a different
    fine-tune of the same base - produce state buffers that are the same size and unrelated in meaning. The
    fingerprint that names the cache carried everything about the model except the file itself, and a foreign
    state blob passes the size checks in llama_state_seq_set_data_ext and then decodes as garbage with no error.
    So the key now carries the file's size and modification time, and it errs in the only direction that is free
    to err in: a model that was re-copied rather than changed loses its cache and prefills again.

    Three servers, one directory: the second must not read what the first wrote, and the third - with the
    original stamp put back - must. That third run is what makes the second's refusal a fingerprint and not a
    broken cache.
    """
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    model_copy = str(tmp_path / "model.gguf")
    shutil.copyfile(MODEL, model_copy)

    def serve(log: str) -> ServerProcess:
        server = make_server(cache_dir, log)
        server.model_file = model_copy   # the same path every time: only the file's own stamp moves
        server.start()
        return server

    def keys() -> set:
        # l2p-<alias>-<fingerprint>-<n_tokens>-<hash>.spill: the fingerprint is the namespace
        return {"-".join(os.path.basename(p).split("-")[1:3]) for p in spill_files(cache_dir)}

    server = serve(str(tmp_path / "server_a.log"))
    try:
        first = complete(server, PROMPT_A)
    finally:
        server.stop()

    assert first["cache_n"] == 0, "precondition: the first turn had nothing cached"
    written = keys()
    assert len(written) == 1, f"one server wrote records under more than one key: {written}"

    # a request a restore can actually serve: this model keeps its recurrent state at the entry's tip, so a
    # re-send of the same prompt is refused (see the header of this file) and only a turn that goes past the tip
    # reads the state back. both servers ask for the same thing, so the fingerprint is the only difference
    tip = max(spill_files(cache_dir), key=lambda p: int(SPILL_NAME.search(p).group(1)))
    ids = spill_token_ids(tip)
    follow_up = ids + ids[-8:]

    # the bytes are untouched; only what the filesystem says about the file changes. Nanoseconds, both ways: the
    # fingerprint carries the timestamp at the resolution the filesystem reports, so a float-seconds round trip
    # here would move it by itself and the "same stamp again" run below would look like a different model
    st = os.stat(model_copy)
    os.utime(model_copy, ns=(st.st_atime_ns, st.st_mtime_ns + 3_600_000_000_000))

    server = serve(str(tmp_path / "server_b.log"))
    try:
        second = complete(server, follow_up)
        text_b = read_log(str(tmp_path / "server_b.log"))
    finally:
        server.stop()

    assert not RESTORED.search(text_b), \
        "a server read the cache of a model file it is not keyed to:\n" \
        + "\n".join(log_lines(text_b, "L2:")[-20:])
    assert second["cache_n"] == 0, f"the turn was served from a foreign namespace: {second}"
    assert keys() - written, \
        f"the second server wrote under the first one's key ({written}) although the file's stamp moved"

    os.utime(model_copy, ns=(st.st_atime_ns, st.st_mtime_ns))

    server = serve(str(tmp_path / "server_c.log"))
    try:
        third = complete(server, follow_up)
        text_c = read_log(str(tmp_path / "server_c.log"))
    finally:
        server.stop()

    assert RESTORED.search(text_c), \
        "with the original stamp back the records are still unreadable, so the miss above was not the " \
        "fingerprint doing it:\n" + "\n".join(log_lines(text_c, "L2:")[-20:])
    assert third["cache_n"] > 0, f"nothing was reused after the restore: {third}"


def test_a_truncated_record_is_a_miss_and_not_a_wrong_answer(tmp_path):
    """[cache-index] A record whose bytes run out is a miss: the conversation prefills and answers as itself.

    The header is read at scan and the payload only at restore, so a file that lost its tail is indexed as
    though it were whole and the failure surfaces in the middle of a read - the worst place for it, with the
    seat already committed. What must not happen is a short state being installed: a state of the right shape and
    the wrong length decodes as garbage with no error, which is the same failure a foreign model's blob is (see
    the fingerprint test above).

    Salvaging the record's valid prefix - the phase's other claim - is not available to this form: the payload of
    a whole-state record is one opaque blob, and only a grouped record's parts verify by hash. So the property
    asserted here is the one the format can actually offer, and it is the one nothing covered before: refuse,
    prefill, answer.
    """
    cache_dir, n_prompt, ids = leave_a_conversation_on_disk(tmp_path)
    only_the_tip_entry(cache_dir)
    tip = spill_files(cache_dir)[0]
    whole = os.path.getsize(tip)

    # half of it, so the shortfall is in the main payload and not in whatever section happens to be last
    with open(tip, "r+b") as f:
        f.truncate(whole // 2)

    log = str(tmp_path / "server_b.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        timings, answer = complete_turn(server, ids + ids[-8:], n_predict=8)
        text = read_log(log)
    finally:
        server.stop()

    evidence = log_lines(text, "L2:", "prompt cache")
    assert not RESTORED.search(text), \
        f"a record truncated to {whole // 2} of its {whole} bytes was restored anyway:\n" \
        + "\n".join(evidence[-20:])
    assert timings["cache_n"] == 0, \
        f"the turn reused {timings['cache_n']} tokens of a record that is half a record:\n" \
        + "\n".join(evidence[-20:])
    assert log_lines(text, "truncated"), \
        f"the read gave up without saying what it found:\n" + "\n".join(evidence[-20:])

    # and the answer is the answer: the same turn against an empty cache, which is what a miss means
    empty_dir = str(tmp_path / "empty")
    os.makedirs(empty_dir)
    server = make_server(empty_dir, str(tmp_path / "server_empty.log"))
    server.start()
    try:
        _, answer_empty = complete_turn(server, ids + ids[-8:], n_predict=8, cache_prompt=False)
    finally:
        server.stop()

    assert answer == answer_empty, \
        f"a prefilled turn after the refused restore says something else than the same turn with nothing " \
        f"cached:\n  refused: {answer!r}\n  empty:   {answer_empty!r}"
