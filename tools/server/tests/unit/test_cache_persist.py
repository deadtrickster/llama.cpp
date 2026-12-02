import glob
import re
import os
import time

import pytest
from utils import *

# The prompt cache spills to disk when the server shuts down and indexes what it
# finds there when it starts. These tests are about the seam between two server
# processes, so each one starts a server, stops it, and starts another on the
# same --slot-save-path.

PROMPT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers."
)

PROMPT_B = (
    "In a small village by the sea, an old fisherman mended his nets "
    "every morning and told the children stories about the storms he "
    "had survived and the islands he had never quite managed to reach."
)


def make_server(cache_dir: str, n_ctx: int = 512) -> ServerProcess:
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.n_ctx = n_ctx
    server.n_predict = 4
    server.temperature = 0.0
    server.cache_ram = 100
    server.slot_save_path = cache_dir
    return server


def spill_files(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def complete(server: ServerProcess, prompt: str) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    return res.body["timings"]


def test_prompt_cache_hit_after_restart(tmp_path):
    cache_dir = str(tmp_path)

    server = make_server(cache_dir)
    server.start()
    try:
        # PROMPT_A is processed in full, then pushed out of the slot by PROMPT_B,
        # which is what puts it into the prompt cache
        t_a = complete(server, PROMPT_A)
        n_prompt_a = t_a["prompt_n"] + t_a["cache_n"]
        assert t_a["cache_n"] == 0

        complete(server, PROMPT_B)
    finally:
        server.stop()

    # a clean shutdown must leave the cache on disk, not delete it
    files = spill_files(cache_dir)
    assert len(files) > 0, f"no spill files in {cache_dir}: {os.listdir(cache_dir)}"

    server2 = make_server(cache_dir)
    server2.start()
    try:
        t_a2 = complete(server2, PROMPT_A)
    finally:
        server2.stop()

    # the whole point: the new process reused the old process's KV instead of
    # reprocessing the prompt. The final token is always reprocessed.
    assert t_a2["cache_n"] == n_prompt_a - 1
    assert t_a2["prompt_n"] == 1


def test_prompt_cache_not_shared_between_model_configs(tmp_path):
    cache_dir = str(tmp_path)

    server = make_server(cache_dir)
    server.start()
    try:
        t_a = complete(server, PROMPT_A)
        n_prompt_a = t_a["prompt_n"] + t_a["cache_n"]
        complete(server, PROMPT_B)
    finally:
        server.stop()

    assert len(spill_files(cache_dir)) > 0

    # a different context size means a differently shaped sequence state. The
    # bytes on disk would still load; they would just be wrong. The model key in
    # the file name is what stops that, so the entries must not even be indexed.
    server2 = make_server(cache_dir, n_ctx=256)
    server2.start()
    try:
        t_a2 = complete(server2, PROMPT_A)
    finally:
        server2.stop()

    assert t_a2["cache_n"] == 0
    assert t_a2["prompt_n"] == n_prompt_a

    # and the other config's files are still there, untouched
    assert len(spill_files(cache_dir)) > 0


def test_prompt_cache_survives_sleep_wake(tmp_path):
    # the motivating case: --sleep-idle-seconds unloads the model between two
    # models sharing one box, and that goes through the same destroy() path as
    # shutting down. Before this, every conversation lost its KV on every swap.
    cache_dir = str(tmp_path)

    server = make_server(cache_dir)
    server.sleep_idle_seconds = 1
    server.start()
    try:
        t_a = complete(server, PROMPT_A)
        n_prompt_a = t_a["prompt_n"] + t_a["cache_n"]
        complete(server, PROMPT_B)

        start = time.time()
        while time.time() - start < 30.0:
            res = server.make_request("GET", "/props")
            assert res.status_code == 200
            if res.body["is_sleeping"]:
                break
            time.sleep(0.1)
        else:
            pytest.fail("server did not go to sleep")

        assert len(spill_files(cache_dir)) > 0

        # this request wakes the model back up
        t_a2 = complete(server, PROMPT_A)
    finally:
        server.stop()

    assert t_a2["cache_n"] == n_prompt_a - 1


def test_restored_conversation_survives_a_crash(tmp_path):
    """A conversation restored from disk lived only in its slot: the restore
    was a move and the file was unlinked. Measured 2026-09-17 on GLM: a
    144,700-token conversation came back from disk at 22:42, the server
    crashed at 22:46, and its next turn found an 88k-token snapshot - the
    60-second mirror writes cache entries, never live slots. The file stays
    now: a restore is a copy, and the disk-only index entry that names the
    file is released only once a longer snapshot of the conversation is on
    disk (a later mirror, an eviction, a clean stop)."""
    cache_dir = str(tmp_path)

    server = make_server(cache_dir)
    server.start()
    try:
        t_a = complete(server, PROMPT_A)
        n_prompt_a = t_a["prompt_n"] + t_a["cache_n"]
        complete(server, PROMPT_B)          # pushes A into the prompt cache
    finally:
        server.stop()                       # a clean stop spills A to disk
    assert spill_files(cache_dir), "precondition: nothing on disk"

    # A comes back from disk and keeps generating in its slot ...
    server2 = make_server(cache_dir)
    server2.start()
    t_a2 = complete(server2, PROMPT_A)
    assert t_a2["cache_n"] == n_prompt_a - 1, "precondition: A did not come back from disk"
    # ... and the server dies with A live in the slot: no flush, no spill, no mirror
    server2.process.kill()
    server2.process.wait(timeout=10)
    server2.process = None

    assert spill_files(cache_dir), "the restore consumed the only copy of the conversation on disk"

    server3 = make_server(cache_dir)
    server3.start()
    try:
        t_a3 = complete(server3, PROMPT_A)
    finally:
        server3.stop()

    assert t_a3["cache_n"] == n_prompt_a - 1, \
        f"A was prefilled from scratch after the crash: prompt_n={t_a3['prompt_n']}, cache_n={t_a3['cache_n']}"


# [draft-state] The cache ladder's one rung drops an entry's draft state (test_cache_ladder.py). When such an
# entry comes back into a seat whose draft KV still holds the previous conversation, the target is restored
# to the entry's N tokens, the draft KV stays at the old conversation's positions, and every speculative
# batch on that sequence fails llama_batch_allocr's position check.
#
# Measured 2026-10-08 01:36+37 on GLM, the first hour of the rebased build: sequence 0 was re-seated
# resident at 3489 tokens, the prompt cache then unspilled a longer degraded entry (3511 tokens, draft
# state dropped the day before) over it, and the request ran with "the tokens of sequence 0 in the input
# batch have inconsistent sequence positions", "llama_decode: failed to decode, ret = -1" and "failed to
# process speculative batch - continuing without speculation" on every step. The draft is a copy of the
# target's context, so a load that brings none must drop the stale one - as the speculative layer already
# does for a skipped media span.

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


def make_spec_server(cache_dir: str, log_path: str, cache_ram_mib: int) -> ServerProcess:
    server = ServerPreset.stories15m_moe()
    server.n_slots = 1
    server.n_ctx = 256            # stories15M trains at 256; the server refuses more
    server.n_predict = 8
    server.temperature = 0.0
    server.cache_ram = cache_ram_mib
    server.slot_save_path = cache_dir
    server.cache_disk = 1024
    server.fa = "off"
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.log_path = log_path
    return server


def _distinct_prompt(i: int, n_words: int = 30) -> str:
    # no conversation is a prefix of another, or saving one erases the others
    return f"Conversation {i} about topic {i}. " + " ".join(f"w{i}x{j}" for j in range(n_words))


def _tok(server: ServerProcess, text: str, add_special: bool) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def test_entry_without_draft_state_loaded_over_a_stale_draft_kv(tmp_path):
    cache_dir = str(tmp_path)
    log_path = server_log_path()
    # a RAM tier that holds a conversation or two at full fidelity and not six (an entry here is ~1 MiB of
    # target KV plus about as much draft KV): the first one takes the ladder's rung (draft state dropped)
    # and goes on to disk before its next turn
    server = make_spec_server(cache_dir, log_path, cache_ram_mib=6)
    server.start(timeout_seconds=120)
    try:
        # prompts as token arrays: the generated tail must be appended as the ids the server produced, a
        # re-tokenized string of it is a different sequence
        first = _tok(server, _distinct_prompt(0), add_special=True)

        # turn 1: the conversation, prompt plus 8 generated tokens; it is pushed out by five others and
        # takes the ladder's rung and goes to disk
        r1 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True,
            "return_tokens": True})
        assert r1.status_code == 200, r1.body
        tail_1 = r1.body["tokens"]
        assert len(tail_1) == 8, r1.body
        n_entry = len(first) + len(tail_1)
        for i in range(1, 6):
            complete(server, _distinct_prompt(i))

        # turn 2: the same conversation, SHORTER than the entry on disk, prefilled fresh (cache_prompt off,
        # so the longer entry is not consumed into the seat). The seat now holds a prefix of the entry and
        # the draft KV tracks the seat (production: a client re-sent a 3489-token transcript of a
        # conversation whose disk entry, written the day before, held 3511)
        r2 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        assert r2.status_code == 200, r2.body
        n_seat = len(first) + 1

        # turn 3: the conversation exactly as the disk entry has it, and beyond. The longer entry matches
        # better than the seated prefix and is loaded over it: the target is at n_entry, the draft KV still
        # at the seat's length
        r3 = server.make_request("POST", "/completion", data={
            "prompt": first + tail_1 + _tok(server, " And one more thing.", add_special=False),
            "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True})
        assert r3.status_code == 200, r3.body
        timings = r3.body["timings"]
    finally:
        server.stop()

    with open(log_path, errors="replace") as f:
        text = f.read()

    # PRECONDITIONS: the entry lost its draft state on the ladder, and turn 3 loaded it over the shorter seat
    # (else the draft KV was never a stale prefix under a longer loaded target)
    assert re.search(r"degraded entry \(\d+ tokens\) level 0 -> 1", text), (
        "precondition: no entry shed its draft state on the ladder, nothing was loaded without draft state")
    assert n_seat < n_entry, f"precondition: the seat ({n_seat}) was not shorter than the entry ({n_entry})"
    assert timings["cache_n"] >= n_entry - 1, (
        f"precondition: turn 3 did not load the longer entry over the seat: cache_n={timings['cache_n']}, entry={n_entry}, seat={n_seat}")

    assert "inconsistent sequence positions" not in text, (
        "the draft KV kept the seat's shorter positions under the longer loaded target")
    assert "failed to decode, ret = -1" not in text, "a speculative batch failed on the loaded sequence"
    assert "continuing without speculation" not in text, "speculation was switched off on the loaded sequence"
    assert timings.get("draft_n", 0) > 0, f"no tokens were drafted after the load: {timings}"
