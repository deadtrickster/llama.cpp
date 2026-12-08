#!/usr/bin/env python3
"""A covered release that lands on a WHOLE record must still leave the conversation restorable.

--cache-record-shape whole is the write shape: it names no windows, the whole KV is one payload. A covered release
reads the covering record to find the shared prefix, and a whole record answers with an EMPTY group list. The
failure this pins is a release that works from that tail-only list: the record it lands names only the group past
the covered point (main 0.0), release_superseded erases the whole record underneath it because the new one is
longer, and the conversation is gone - the next process re-prefills it in full, forever.

The invariant: a record that supersedes another carries every row the conversation needs on its own. The base is
erased on the strength of the new record's length, so a record that leans on rows it did not write is a hole.

A release only runs when the seat changes hands: with write-through off the end of a reply writes nothing, and it
is the pool taking the seat for another conversation that puts the state on disk. Each turn below is therefore
followed by a throwaway conversation - that is what lands the record, and then what covers it. The first turn
generates nothing: a reply would put generated tokens in the base record, and the text a client sends back is not
guaranteed to re-tokenize to the ids that produced it, which is the exact-prefix relation the release leans on.
"""

import os
import re
import time

from utils import *  # noqa: F401,F403


GROUP_TOKENS = 256
N_CTX        = 1024
TAIL         = "\nWhat happened next?"

# 14 sentences: 744 tokens, two whole windows of 256 plus a tail. The depth matters - at one window a tail-only
# list and a full one are the same length, so the test could not tell them apart.
PROMPT = ("Alice and Bob walked through the market, looking at all of the stalls. "
          "The sun was warm and the day was calm. ") * 14
GROWN  = PROMPT + TAIL

# two unrelated conversations: each is what takes the seat from the conversation under test
OTHER_A = "A passing remark, and the seat has to change hands. " * 3
OTHER_B = "Another conversation entirely, so the seat moves on again. " * 3

COVERED       = re.compile(r"the release wrote (?:only the rows|every row of \d+ tokens,) past the record of "
                           r"(\d+) tokens")
SUPERSEDED    = re.compile(r"releasing a superseded snapshot of (\d+) tokens")
ROWGROUPS_NEW = re.compile(r"\+ (\d+) of (\d+) row groups new")
ROWGROUP_RESTORE = re.compile(r"L2: restored\s+(\d+) tokens as (\d+) row group")
SPILL_NAME    = re.compile(r"-(\d+)-[0-9a-f]{16,}\.spill$")
# what the store says when a record names groups it no longer holds, when it names fewer windows than its own
# length needs, and when an install comes back short: any one of them means the conversation is not on disk
BROKEN        = re.compile(r"cannot restore \d+ tokens from \d+ row group|will not restore|"
                           r"fewer group\(s\) than this record names|"
                           r"names \d+ of the \d+ row group\(s\) its \d+ tokens need")


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if all(n in line for n in needles)]


def make_server(cache_dir: str, log: str) -> ServerProcess:
    """the shape the bug is about: whole records, the covered release on (the default), no RAM tier so every
    release writes, and write-through off so the records on disk are the releases and nothing else"""
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = N_CTX
    sp.override_kv = f"llama.context_length=int:{N_CTX}"
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_slots = 1
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.cache_wt_tokens = 0
    sp.cache_record_shape = "whole"
    sp.cache_group_tokens = GROUP_TOKENS
    sp.slot_save_path = cache_dir
    sp.cache_disk = -1
    # not kv-unified: one sequence at a time is what makes the seat change hands, and the seat that hands its rows
    # to a record is the one under test
    sp.kv_unified = False
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def reply_of(server: ServerProcess, prompt: str, n_predict: int = 8) -> dict:
    """one turn, and its timings. cache_prompt so the seat is kept, n_predict 0 for a turn that only prefills"""
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"]


def tokenize(server: ServerProcess, text: str) -> list:
    res = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False})
    assert res.status_code == 200, f"tokenize failed: {res.body}"
    return res.body["tokens"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def wait_for_log(path: str, needle: str, timeout_s: float = 30.0) -> str:
    """the log once it holds the line: a release is written from a worker thread, so a line lands in the file
    some time after the event that logged it"""
    deadline = time.time() + timeout_s
    text = read_log(path)
    while needle not in text and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)
    return text


def records(cache_dir: str) -> dict:
    """the records on disk, keyed by the token count in their name"""
    out = {}
    for f in sorted(os.listdir(cache_dir)) if os.path.isdir(cache_dir) else []:
        m = SPILL_NAME.search(f)
        if m:
            out[int(m.group(1))] = f
    return out


def wait_for_records(cache_dir: str, gone: int = -1, timeout_s: float = 20.0) -> dict:
    """the records once `gone` is off the disk: the unlink of a superseded record happens in the writer's pass, a
    few ms after the line that says it is going, so a listing taken beside that line still shows the file"""
    deadline = time.time() + timeout_s
    out = records(cache_dir)
    while gone in out and time.time() < deadline:
        time.sleep(0.05)
        out = records(cache_dir)
    return out


def covered_release_over_a_whole_record(cache_dir: str, first_log: str):
    """turn 1 leaves a whole record; turn 2 extends exactly those tokens, so the covered release lands on it and
    the base is released as superseded. Returns (whole_tokens, new_tokens, the log up to the release)."""
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, first_log)
    server.start()
    try:
        base_tokens = tokenize(server, PROMPT)
        # the release of a superseded record is an exact-prefix relation, so the extension has to be one at the
        # token level too - checked here rather than assumed, because BPE merges across a boundary
        assert tokenize(server, GROWN)[:len(base_tokens)] == base_tokens, \
            f"turn 2 does not extend turn 1's tokens: {len(base_tokens)} vs {len(tokenize(server, GROWN))}"

        reply_of(server, PROMPT, n_predict=0)
        reply_of(server, OTHER_A)           # the seat changes hands: turn 1's state goes to a whole record
        log = wait_for_log(first_log, "wrote through")
        on_disk = records(cache_dir)
        assert len(on_disk) == 1, "the whole record is missing:\n" + \
            "\n".join(log_lines(log, "L2:", "purg", "evict")[-25:])
        whole_tokens = max(on_disk)
        # the record holds exactly the tokens of turn 1 (a prefill-only turn adds no reply of its own), give or
        # take the special token the seat is seeded with
        assert abs(whole_tokens - len(base_tokens)) <= 1, f"{on_disk} vs {len(base_tokens)} tokens"

        reply_of(server, GROWN)
        reply_of(server, OTHER_B)           # and again: that second release is the covered one
        log = wait_for_log(first_log, "past the record of")
        assert str(whole_tokens) in COVERED.findall(log), \
            "the covered release did not fire over the whole record:\n" + \
            "\n".join(log_lines(log, "L2:", "release", "record")[-30:])
        assert not BROKEN.findall(log), \
            "the covered release over a whole record was refused:\n" + \
            "\n".join(log_lines(log, "L2:")[-25:])
        # the unlink of the base is in the same writer's pass as the line above: wait for it, do not race it
        log = wait_for_log(first_log, f"releasing a superseded snapshot of {whole_tokens} tokens")
        assert str(whole_tokens) in SUPERSEDED.findall(log), \
            "the base whole record was not released:\n" + \
            "\n".join(log_lines(log, "L2:", "releas")[-30:])
        new = wait_for_records(cache_dir, gone=whole_tokens)
        assert new, "no record on disk after the covered release:\n" + \
            "\n".join(log_lines(log, "L2:")[-25:])
        new_tokens = max(new)
        assert new_tokens > whole_tokens, f"the release must supersede the base: {new}"
        assert whole_tokens not in new, \
            f"the whole record survived, so the assertions below are vacuous: {new}"
    finally:
        server.stop()

    return whole_tokens, new_tokens, log


def test_covered_release_over_a_whole_record_restores_after_a_restart(tmp_path):
    """The next process must find the conversation the covered release left. A record naming only the tail group
    restores one window's depth at best, which is the data loss this pins."""
    cache_dir = str(tmp_path / "cache")
    whole_tokens, new_tokens, log = covered_release_over_a_whole_record(cache_dir, str(tmp_path / "p0.log"))

    log2 = str(tmp_path / "p1.log")
    server = make_server(cache_dir, log2)
    server.start()
    try:
        timings = reply_of(server, GROWN)
        text = wait_for_log(log2, "restored")
        assert not BROKEN.findall(text), \
            "the store refused the record the covered release left:\n" + \
            "\n".join(log_lines(text, "L2:", "restore")[-25:])
        # measured against the prompt asked for, not the record's depth: a record carries the reply that followed
        # the prompt it was written for, and none of those tokens can be reused by a request that stops at the tip
        grown_tokens = len(tokenize(server, GROWN))
        cache_n = timings["cache_n"]
        print(f"\n[covered-whole] whole {whole_tokens} -> covered {new_tokens}, "
              f"{grown_tokens} tokens asked for, restart cache_n {cache_n}")
        assert cache_n >= grown_tokens - 2, (
            f"the conversation was not restored: cache_n {cache_n} of {grown_tokens} tokens asked for, while the "
            f"only record on disk names {new_tokens} ({records(cache_dir)})\n" +
            "\n".join(log_lines(text, "L2:", "restore")[-25:]))
    finally:
        server.stop()


def test_the_superseding_record_names_every_whole_window(tmp_path):
    """The record that supersedes a whole one names every whole window of the conversation, not only the one past
    the covered point: that is what makes erasing the base safe."""
    cache_dir = str(tmp_path / "cache")
    whole_tokens, new_tokens, log = covered_release_over_a_whole_record(cache_dir, str(tmp_path / "p0.log"))
    # the release re-extracted every window the conversation needs, so the base it erased was redundant
    staged = ROWGROUPS_NEW.findall(log)
    assert staged, "the covered release named no row groups at all:\n" + \
        "\n".join(log_lines(log, "row group")[-25:])
    assert int(staged[-1][1]) >= new_tokens // GROUP_TOKENS, (
        f"the record names {staged[-1][1]} row group(s); a conversation of {new_tokens} tokens needs "
        f"{new_tokens // GROUP_TOKENS}\n" + "\n".join(log_lines(log, "row group")[-25:]))

    log2 = str(tmp_path / "p1.log")
    server = make_server(cache_dir, log2)
    server.start()
    try:
        reply_of(server, GROWN)
        text = wait_for_log(log2, "restored")
        restored = ROWGROUP_RESTORE.findall(text)
        assert restored, "the restart did not restore through row groups:\n" + \
            "\n".join(log_lines(text, "L2:", "restore")[-25:])
        got_tokens, got_groups = int(restored[-1][0]), int(restored[-1][1])
        assert got_groups >= new_tokens // GROUP_TOKENS, (
            f"the record restored {got_groups} row group(s) for a conversation of {new_tokens} tokens")
        assert got_tokens >= new_tokens - 8, f"restored {got_tokens} of {new_tokens}"
    finally:
        server.stop()
