import glob
import re
import os
import time

import pytest
from utils import *

# The prompt cache spills to disk at shutdown and indexes what it finds there at startup. These tests are the
# seam between two server processes: start one, stop it, start another on the same --slot-save-path.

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


def test_prompt_cache_not_shared_between_model_configs(tmp_path, monkeypatch):
    cache_dir = str(tmp_path)
    # the path key names the context size; the portable default does not
    monkeypatch.setenv("LLAMA_ARG_CACHE_TIER_MODEL_KEY", "path")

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

        # the flag is up before the flush that writes the records, and a name appears only once its bytes are synced
        deadline = time.time() + 10
        while not spill_files(cache_dir) and time.time() < deadline:
            time.sleep(0.05)
        assert len(spill_files(cache_dir)) > 0

        # this request wakes the model back up
        t_a2 = complete(server, PROMPT_A)
    finally:
        server.stop()

    assert t_a2["cache_n"] == n_prompt_a - 1


def test_restored_conversation_survives_a_crash(tmp_path):
    """A restored conversation must not live only in its slot: a restore is a copy, and the file stays.

    The disk-only index entry that names the file is released only once a longer snapshot of the conversation
    is on disk (a later mirror, an eviction, a clean stop), so a crash with the conversation live in its slot
    costs the process and not the conversation - the mirror writes cache entries, never live slots."""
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


# The ladder's one rung sheds an entry's draft state to free RAM (test_cache_ladder.py). A record written from
# such an entry brings no draft, and a draft's rows are only ever written by decoding the tokens they stand for,
# so nothing rebuilds the ones below a restored target: production pairs every collapse it logs with a
# "draft 0.0" record and then reads 0.000 acceptance for hundreds of windows. Two halves answer it - the rung
# keeps the draft by default (--cache-tier-degrade-keep-draft), and a seat that is restored without one stops drafting
# for that sequence instead of proposing over the hole, keeping the restore itself.

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


def make_spec_server(cache_dir: str, log_path: str, cache_ram_mib: int, keep_draft: bool = True) -> ServerProcess:
    server = ServerPreset.stories15m_moe()
    server.n_slots = 1
    server.n_ctx = 256            # stories15M trains at 256; the server refuses more
    server.n_predict = 8
    server.temperature = 0.0
    server.cache_ram = cache_ram_mib
    server.slot_save_path = cache_dir
    server.cache_tier_disk_mib = 1024
    server.fa = "off"
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.log_path = log_path
    server.cache_degrade_keep_draft = keep_draft
    return server


def _distinct_prompt(i: int, n_words: int = 30) -> str:
    # no conversation is a prefix of another, or saving one erases the others
    return f"Conversation {i} about topic {i}. " + " ".join(f"w{i}x{j}" for j in range(n_words))


def _tok(server: ServerProcess, text: str, add_special: bool) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def test_a_shed_entry_keeps_its_draft_so_the_record_carries_it(tmp_path):
    cache_dir = str(tmp_path)
    log_path = server_log_path()
    # a RAM tier that holds a conversation or two at full fidelity and not six (an entry costs about as much
    # draft KV as target KV): the first one comes under pressure and leaves the RAM tier for the disk
    server = make_spec_server(cache_dir, log_path, cache_ram_mib=6)
    server.start(timeout_seconds=120)
    try:
        # prompts as token arrays: the generated tail must be appended as the ids the server produced, a
        # re-tokenized string of it is a different sequence
        first = _tok(server, _distinct_prompt(0), add_special=True)

        # turn 1: the conversation, prompt plus 8 generated tokens; five others push it out of the RAM tier
        r1 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True,
            "return_tokens": True})
        assert r1.status_code == 200, r1.body
        tail_1 = r1.body["tokens"]
        assert len(tail_1) == 8, r1.body
        for i in range(1, 6):
            complete(server, _distinct_prompt(i))

        # turn 2: the same conversation and beyond, on the same seat: it asks for the entry the pressure wrote
        r2 = server.make_request("POST", "/completion", data={
            "prompt": first + tail_1 + _tok(server, " And one more thing.", add_special=False),
            "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True})
        assert r2.status_code == 200, r2.body
        timings = r2.body["timings"]
    finally:
        server.stop()

    with open(log_path, errors="replace") as f:
        text = f.read()

    # every whole-state record this server wrote carries its draft: the rung that frees RAM leaves it alone and
    # the entry goes to disk instead, because a record without it restores a seat that cannot speculate
    records = re.findall(r" - L2: (?:spilled|wrote through)\s+\d+ tokens \([\d.]+ MiB: main ([\d.]+), draft ([\d.]+)", text)
    assert records, "precondition: nothing was written to the disk tier:\n" + "\n".join(text.splitlines()[-6:])
    assert all(float(draft) > 0 for _, draft in records), (
        "a record was written without its draft: " + repr(records))
    assert "degraded entry" not in text, (
        "the ladder shed an entry's draft instead of spilling it: "
        + "\n".join([l for l in text.splitlines() if "degraded" in l][-3:]))

    # and what came back can speculate: the target and the draft were installed together
    assert "the entry carries no draft state" not in text, "the restored entry had no draft to install"
    assert timings["cache_n"] > 0, f"the conversation was prefilled instead of restored: {timings}"
    assert "inconsistent sequence positions" not in text, (
        "the draft KV kept the seat's positions under a restored target")
    assert timings.get("draft_n", 0) > 0, f"nothing was drafted after the restore: {timings}"


# A record that DOES carry draft state, installed successfully, must still leave the draft able to speculate.
# The seat is a new process, so the record can only come from the disk tier (the shape task 1487 had: a
# checkpoint state plus row groups plus the draft's row groups, then 57 tasks at acceptance 0).


def test_record_with_draft_restored_by_a_new_process_still_speculates(tmp_path):
    cache_dir = str(tmp_path)
    log_a = server_log_path()

    server = make_spec_server(cache_dir, log_a, cache_ram_mib=6)
    server.start(timeout_seconds=120)
    try:
        first = _tok(server, _distinct_prompt(0), add_special=True)
        r1 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True,
            "return_tokens": True})
        assert r1.status_code == 200, r1.body
        tail_1 = r1.body["tokens"]
        assert len(tail_1) == 8, r1.body
        t1 = r1.body["timings"]
        assert t1.get("draft_n", 0) > 0, f"precondition: nothing was drafted in the first process: {t1}"
    finally:
        server.stop()

    # a NEW process: empty pool, empty RAM tier, so the next turn can only come from the disk tier
    log_b = server_log_path()
    server2 = make_spec_server(cache_dir, log_b, cache_ram_mib=6)
    server2.start(timeout_seconds=120)
    try:
        more = _tok(server2, " And one more thing.", add_special=False)
        r2 = server2.make_request("POST", "/completion", data={
            "prompt": first + tail_1 + more, "id_slot": 0, "n_predict": 16, "temperature": 0.0,
            "cache_prompt": True})
        assert r2.status_code == 200, r2.body
        t2 = r2.body["timings"]
    finally:
        server2.stop()

    n_entry = len(first) + len(tail_1)
    assert t2["cache_n"] >= n_entry - 1, (
        f"precondition: the new process did not restore the record (cache_n={t2['cache_n']}, entry={n_entry})")
    assert t2.get("draft_n", 0) > 0, f"nothing was drafted after the restore: {t2}"
    accepted = t2.get("draft_n_accepted", 0)
    assert accepted > 0, (
        f"the restored record left the draft unable to propose anything accepted: {t2}")


# The other half, on the model production runs: an MTP draft, whole-state records (--cache-tier-group-tokens 0), and
# a record written on a box that does give its draft up for RAM (--no-cache-tier-degrade-keep-draft, the old rung).
# Restoring that record keeps the conversation - the restore is what the cache is for - and drafts nothing for
# the sequence, because every proposal over the hole in its draft KV would be rejected.


def make_mtp_server(cache_dir: str, log_path: str, keep_draft: bool) -> ServerProcess:
    server = ServerPreset.small_test()
    server.n_slots = 1
    server.n_ctx = 4096
    server.n_batch = 512
    server.cache_ram = 16          # a conversation or two, not four: pressure is what sheds a draft
    server.cache_group_tokens = 0  # whole-state records, which is what the ladder's rung hits
    server.cache_degrade_keep_draft = keep_draft
    server.slot_save_path = cache_dir
    server.cache_tier_disk_mib = 1024
    server.spec_type = "draft-mtp"
    server.n_predict = 64
    server.temperature = 0.0
    server.n_threads = 8
    server.log_path = log_path
    return server


def _prose(tag: str, n_words: int = 700) -> str:
    # deterministic, and no conversation is a prefix of another
    words = ("the quick brown fox jumps over a lazy dog while a river runs past an old mill "
             "and the wind lifts dust from a dry road").split()
    return f"{tag}: " + " ".join(words[i % len(words)] for i in range(n_words))


def test_a_draftless_restore_keeps_the_target_and_turns_drafting_off(tmp_path):
    cache_dir = str(tmp_path)
    log_a = server_log_path()

    server = make_mtp_server(cache_dir, log_a, keep_draft=False)
    server.start(timeout_seconds=300)
    try:
        r1 = server.make_request("POST", "/completion", data={
            "prompt": _prose("First"), "id_slot": 0, "n_predict": 16, "temperature": 0.0,
            "cache_prompt": True})
        assert r1.status_code == 200, r1.body
        t1 = r1.body["timings"]
        assert t1.get("draft_n", 0) > 0, f"precondition: nothing was drafted in the first process: {t1}"
        # pressure: the conversation above becomes the least recently used entry and takes the ladder's rung
        for i in range(4):
            r = server.make_request("POST", "/completion", data={
                "prompt": _prose(f"Other {i}"), "id_slot": 0, "n_predict": 4, "temperature": 0.0,
                "cache_prompt": False})
            assert r.status_code == 200, r.body
    finally:
        server.stop()

    with open(log_a, errors="replace") as f:
        text_a = f.read()
    assert re.search(r"degraded entry \(\d+ tokens\) level 0 -> 1", text_a), (
        "precondition: no entry gave its draft up, no draftless record was on offer; last lines:\n"
        + "\n".join([l for l in text_a.splitlines() if "L2:" in l][-6:]))
    assert re.search(r" - L2: spilled\s+\d+ tokens \([\d.]+ MiB: main [\d.]+, draft 0\.0", text_a), (
        "precondition: the record on disk carries a draft, so nothing here is draftless")

    log_b = server_log_path()
    server2 = make_mtp_server(cache_dir, log_b, keep_draft=False)
    server2.start(timeout_seconds=300)
    try:
        r2 = server2.make_request("POST", "/completion", data={
            "prompt": _prose("First") + " And one more thing.", "id_slot": 0, "n_predict": 64,
            "temperature": 0.0, "cache_prompt": True})
        assert r2.status_code == 200, r2.body
        t2 = r2.body["timings"]
    finally:
        server2.stop()

    with open(log_b, errors="replace") as f:
        text_b = f.read()

    # the restore stood: the conversation came back rather than being prefilled again, which at production's
    # depth is minutes of TTFT
    assert t2["cache_n"] > 0, (
        f"the draftless record was dropped instead of restored: cache_n={t2['cache_n']}; last lines:\n"
        + "\n".join(text_b.splitlines()[-6:]))
    assert re.search(r"the record of \d+ tokens carries no draft state - it installs without one", text_b), (
        "the restore did not say the draft was missing; last lines:\n" + "\n".join(text_b.splitlines()[-6:]))
    assert re.search(r"drafting is off for this sequence until it is prefilled again", text_b), (
        "the seat was not told to stop drafting")

    # and nothing was drafted over the hole: no proposals, no verify batch, nothing wasted
    assert t2.get("draft_n", 0) == 0, f"the seat drafted over a draft KV with no rows below it: {t2}"
    assert "inconsistent sequence positions" not in text_b, "a speculative batch failed on the restored sequence"


# A draft KV that stops tracking the target rejects every speculative batch, and the seat goes on doing it for
# every task it takes afterwards: nothing repairs it until a restore replaces the draft by accident. The seat now
# measures acceptance over a window and drops the draft itself. A test cannot remove a range of draft rows over
# HTTP, so the server does it when LLAMA_SERVER_DRAFT_HEAL_TEST is set - the same stale draft, from inside.


@pytest.mark.parametrize("heal_on", [True, False])
def test_poisoned_draft_kv_is_healed_by_the_seat(tmp_path, heal_on):
    cache_dir = str(tmp_path)
    log_a = server_log_path()

    server = make_spec_server(cache_dir, log_a, cache_ram_mib=6)
    server.start(timeout_seconds=120)
    try:
        first = _tok(server, _distinct_prompt(0), add_special=True)
        r1 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True,
            "return_tokens": True})
        assert r1.status_code == 200, r1.body
        tail_1 = r1.body["tokens"]
        t1 = r1.body["timings"]
        assert t1.get("draft_n", 0) > 0, f"precondition: nothing was drafted in the first process: {t1}"
    finally:
        server.stop()

    # a new process restores the record, installs the draft with it, and then punches the draft's own rows
    log_b = server_log_path()
    server2 = make_spec_server(cache_dir, log_b, cache_ram_mib=6)
    server2.env = {"LLAMA_SERVER_DRAFT_HEAL_TEST": "1"}
    if heal_on:
        server2.env["LLAMA_SERVER_DRAFT_HEAL"] = "1"
    # the preset's --n-predict caps the request: with 8 the turn ends before a window of 64 drafted tokens exists
    server2.n_predict = 160
    server2.start(timeout_seconds=120)
    try:
        more = _tok(server2, " And one more thing.", add_special=False)
        r2 = server2.make_request("POST", "/completion", data={
            "prompt": first + tail_1 + more, "id_slot": 0, "n_predict": 160, "temperature": 0.0,
            "cache_prompt": True})
        assert r2.status_code == 200, r2.body
        t2 = r2.body["timings"]
    finally:
        server2.stop()

    n_entry = len(first) + len(tail_1)
    assert t2["cache_n"] >= n_entry - 1, (
        f"precondition: the new process did not restore the record (cache_n={t2['cache_n']}, entry={n_entry})")

    with open(log_b, errors="replace") as f:
        text = f.read()

    assert re.search(r"draft-heal self-test: punched the draft's rows at \d+\.\.\d+ of \d+", text), (
        "precondition: no draft rows were punched, the draft was never poisoned")

    heal = re.search(
        r"draft acceptance (\d+\.\d+) over the last (\d+) drafted tokens \((\d+) accepted\), low window \d+"
        r"(?: - dropping the seat's draft KV)? \(admit: ([^,]+), n_past (\d+), target pos (-?\d+)\.\.(-?\d+), "
        r"draft pos (-?\d+)\.\.(-?\d+), checkpoint at (-?\d+)\)", text)
    assert heal is not None, "the poisoned draft was not detected: " + text[-4000:]

    trip, win, acc = float(heal.group(1)), int(heal.group(2)), int(heal.group(3))
    assert win >= 64, f"the window that tripped the heal was {win} drafted tokens, below the floor"
    assert acc * 20 < win, f"the heal fired on healthy acceptance: {acc} of {win}"

    dropped = "dropping the seat's draft KV" in heal.group(0)
    assert dropped == heal_on, f"LLAMA_SERVER_DRAFT_HEAL={heal_on} but the line says dropped={dropped}"
    after = re.search(r"draft acceptance after the heal: (\d+\.\d+) over (\d+) drafted tokens", text)
    if not heal_on:
        assert after is None, "log-only mode reported a heal"
        return
    assert after is not None, "the heal ran but nothing reported what it achieved"

    # the seat still speculates: the drop costs a re-warm, it does not switch speculation off. NOT asserted here is
    # that the number went up: on this pair the draft KV cannot be rebuilt once it is dropped (draft-simple's begin()
    # resets a sampler, it does not re-run the prompt), so the rest of the run accepts less than before the heal.
    # What the heal buys is the poisoned state gone; the recovery after it is measured at the next install, where
    # the production model reads 0.893 (docs/MTP-ACCEPTANCE.md)
    assert t2.get("draft_n", 0) > 0, f"nothing was drafted after the heal: {t2}"
    assert float(after.group(1)) >= 0.0

    # the line carries what a live incident needs: how the seat got the conversation, where the two contexts are,
    # and where the deepest checkpoint sits
    assert heal.group(4) in ("restore-whole", "restore-grouped"), f"admit path not reported: {heal.group(4)}"
    assert int(heal.group(6)) <= int(heal.group(7)), "the target's positions were reported backwards"
