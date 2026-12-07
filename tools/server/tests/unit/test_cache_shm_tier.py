import os
import re

import pytest
from utils import *
from test_cache_restore import spill_files, spill_token_ids

# One shared RAM region, two server processes. A serves a conversation, writes it to the disk tier and parks the
# same bytes in the region; B - another process that has never held them - finds the entry from the disk index and
# restores it out of RAM instead of reading the file.
#
# The tier changes what a restore costs and never what it returns, so the test runs B twice over the same cache
# directory: once with the region and once without. With it, B's log says how many MiB came from no file; without
# it, the same conversation still comes back and no such line appears. The two answers must be the same text.

N_CTX = 512
RAM_MIB = 8            # big enough that a restore is hostable; the spill is driven by write-through, not pressure
REGION_MIB = 256
N_REPLY = 8

PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 6

# the line the read path prints when the region answered: the same restore, with the file never read for these bytes
SHM_RESTORE = re.compile(r"L2:\s+\+ ([\d.]+) MiB of it came out of the shared RAM tier")
# the same claim for a grouped record, whose state is row groups in the packs and not sections in the record
SHM_ROWS = re.compile(r"L2:\s+\+ ([\d.]+) MiB of the row groups came out of the shared RAM tier")
SHM_ATTACHED = re.compile(r"\[shm\] \S+ (created|attached) of")


def region_name(tag: str) -> str:
    # a bare name is /dev/shm/llama-<name>: test-prefixed as the box asks, and the pid keeps a second run of this
    # file from attaching to the leftovers of the last one (the region is deliberately not unlinked on exit). The
    # tag is so that a second test here does not attach the first one's region, with its budget and its entries
    return "test-shm-tier-%d-%s" % (os.getpid(), tag)


def region_path(name: str) -> str:
    return "/dev/shm/llama-%s" % name


def make_server(cache_dir: str, log: str, region: str | None, shape: str = "whole") -> ServerProcess:
    # an attention-only model: a restored state is something a turn is served from at any depth, which is the
    # claim here. (A recurrent one resumes only at its tip, and would be measuring something else.)
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = N_CTX
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 2
    sp.n_slots = 1
    sp.kv_unified = True          # part of the spill record's fingerprint: the same flag on every server here
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    # write-through is off here, as it is on the production replicas: write-through always puts its rows in the
    # packs, and a record whose rows are in the packs carries no sections for the region. The record this test
    # needs is the one written when the reply ends, in `whole` shape - one file whose sections the manifest names
    sp.cache_write_at_reply_end = "on"
    sp.cache_record_shape = shape
    if region is not None:
        sp.cache_ram_shared = region
        sp.cache_ram_shared_mib = REGION_MIB
        # the tier also sheds to the host's MemAvailable floor, and a test must not have its region emptied by
        # another process's work on this box: 0 says this tier is not the one that gives way here
        sp.cache_ram_host_floor_mib = 0
    sp.log_path = log
    # the [shm] line rides the [mem] cadence, so a short one is how the test sees the region's counters
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "2000"}
    return sp


def complete_turn(server: ServerProcess, prompt, n_predict: int = N_REPLY) -> tuple[dict, str]:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"], res.body.get("content", "")


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    """the lines a verdict rests on, for the assertion message"""
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def tier_tokens(body: dict, tier: str) -> int:
    for t in body.get("per_tier", []):
        if t["tier"] == tier:
            return t["tokens"]
    return 0


def test_a_parked_record_restores_in_another_process_with_the_same_result(tmp_path):
    region = region_name("restore")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_a = str(tmp_path / "a.log")

    try:
        # A: the replica that serves the conversation and leaves it in both tiers
        a = make_server(cache_dir, log_a, region)
        a.start()
        try:
            timings_a, answer_a = complete_turn(a, PROMPT)
        finally:
            a.stop()

        text_a = read_log(log_a)
        assert timings_a["cache_n"] == 0, f"precondition: the first turn had nothing cached ({timings_a})"
        assert SHM_ATTACHED.search(text_a), \
            "the server never attached a region:\n" + "\n".join(log_lines(text_a, "[shm]", "SHM"))
        # The record goes out when the slot stops, so A's own [shm] line predates the publish. What A can prove is
        # that it wrote a record with sections in it; that those sections reached the region is B's line to prove.
        written = re.search(r"L2:\s+spilled\s+\d+ tokens \(\d+\.\d+ MiB: main ([\d.]+)", text_a)
        assert written and float(written.group(1)) > 0, \
            "A wrote a record whose main section the region could not hold:\n" + \
            "\n".join(log_lines(text_a, "L2:")[-10:])
        # the file is not unlinked when the last replica leaves: a restart finds what was parked before it
        assert os.path.exists(path), f"{path} went away with the process that created it"
        assert os.path.getsize(path) == REGION_MIB << 20, \
            f"{path} is {os.path.getsize(path)} bytes, not the {REGION_MIB} MiB asked for"

        files = spill_files(cache_dir)
        assert files, f"nothing reached the disk tier: {os.listdir(cache_dir)}"
        # the ids the disk holds, reply included: the exact prefix a follow-up can send
        conversation = spill_token_ids(max(files, key=lambda p: os.path.getsize(p)))

        # B with the region: the same disk index, and the bytes it names are already in RAM
        b1_log = str(tmp_path / "b1.log")
        b1 = make_server(cache_dir, b1_log, region)
        b1.start()
        try:
            # the probe is the read that happens before a request is placed, so ask it first
            probe = b1.make_request("POST", "/v1/cache/probe", data={"tokens": conversation})
            assert probe.status_code == 200, (probe.status_code, probe.body)
            parked = tier_tokens(probe.body, "shm")
            timings_b1, answer_b1 = complete_turn(b1, conversation)
        finally:
            b1.stop()

        text_b1 = read_log(b1_log)
        evidence_b1 = log_lines(text_b1, "[shm]", "L2:", "restored", "cache_n")
        # the probe is B asking the region - a region another process laid out - whether A's record is parked there,
        # so a non-zero `shm` count is the cross-process half of the claim. The [shm] line's counters are each
        # process's own (what it parked, what it hit), so neither server's line proves the other's
        assert parked > 0, \
            f"the probe saw the disk entry but no shared RAM tier for it: {probe.body}"
        hit = SHM_RESTORE.search(text_b1)
        assert hit, \
            "B read the record from the file instead of the region:\n" + "\n".join(evidence_b1[-25:])
        assert float(hit.group(1)) > 0, f"the region answered 0 MiB: {hit.group(0)}"
        assert timings_b1["cache_n"] > 0, \
            f"the state came back and nothing was reused ({timings_b1}):\n" + "\n".join(evidence_b1[-25:])
        assert timings_b1["prompt_n"] < len(conversation) // 4, \
            f"only {timings_b1['cache_n']} of {len(conversation)} tokens were reused: {timings_b1}"

        # B without the region: the same conversation, the same disk tier, read the slow way. This is the control -
        # the tier is allowed to change the cost of a restore and not its answer
        b2_log = str(tmp_path / "b2.log")
        b2 = make_server(cache_dir, b2_log, None)
        b2.start()
        try:
            timings_b2, answer_b2 = complete_turn(b2, conversation)
        finally:
            b2.stop()

        text_b2 = read_log(b2_log)
        assert timings_b2["cache_n"] > 0, \
            f"the restore without a region did not reuse anything ({timings_b2}):\n" + \
            "\n".join(log_lines(text_b2, "L2:", "restored")[-25:])
        assert not SHM_RESTORE.search(text_b2), \
            "a server with no region claimed one:\n" + "\n".join(log_lines(text_b2, "L2:", "[shm]"))
        assert answer_b2 == answer_b1, \
            f"the region changed the answer it only prices: {answer_b1!r} vs {answer_b2!r}"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_a_region_that_cannot_be_sized_still_starts_and_serves(tmp_path):
    """A region that will not attach is not a reason to refuse to load a model: the disk tier is the fallback, and
    the only thing lost is the copy that would have replaced the read. This is the red/green half of the flag: with
    the option off (or failing), every path above behaves exactly as it did before it existed."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_a = str(tmp_path / "a.log")

    # a path whose parent does not exist: open() cannot create it, so the attach fails here and now
    bad = str(tmp_path / "no-such-dir" / "test-shm-tier-region")

    server = make_server(cache_dir, log_a, bad)
    server.start()
    try:
        timings, answer = complete_turn(server, PROMPT)
    finally:
        server.stop()

    text = read_log(log_a)
    assert timings["prompt_n"] > 0 and answer, "the conversation was not served: " + \
        "\n".join(log_lines(text, "SHM", "error")[-10:])
    assert "running with a private RAM tier" in text, \
        "a region that failed to attach was not said out loud:\n" + "\n".join(log_lines(text, "SHM", "[shm]"))
    assert spill_files(cache_dir), "the disk tier did not get the conversation either"


def test_a_grouped_record_parks_its_row_groups_in_the_region(tmp_path):
    """The shape production runs: write-through off, so the record is `grouped` and names its rows instead of
    carrying them. A grouped record has no sections, so nothing of it reaches the region today and the tier is
    invisible to the replicas that need it most. The rows are keyed by their content hash, which every replica
    computes the same way - so B, having written nothing, must restore from A's copy and say the bytes cost no
    pack read."""
    region = region_name("grouped")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_a = str(tmp_path / "a.log")

    try:
        a = make_server(cache_dir, log_a, region, shape="grouped")
        a.start()
        try:
            complete_turn(a, PROMPT)
        finally:
            a.stop()

        text_a = read_log(log_a)
        # the precondition, asserted on its own: if the record this server wrote has no row groups in it, the test
        # is measuring nothing and the shape flag is not doing what the production config does
        groups = re.search(r"(\d+) of (\d+) row groups new", text_a)
        assert groups and int(groups.group(2)) > 0, \
            "the record carried no row groups, so there was nothing for the tier to park:\n" + \
            "\n".join(log_lines(text_a, "L2:")[-12:])

        files = spill_files(cache_dir)
        assert files, f"nothing reached the disk tier: {os.listdir(cache_dir)}"
        conversation = spill_token_ids(max(files, key=lambda p: os.path.getsize(p)))

        b1_log = str(tmp_path / "b1.log")
        b1 = make_server(cache_dir, b1_log, region, shape="grouped")
        b1.start()
        try:
            probe = b1.make_request("POST", "/v1/cache/probe", data={"tokens": conversation})
            assert probe.status_code == 200, (probe.status_code, probe.body)
            parked = tier_tokens(probe.body, "shm")

            timings_b1, answer_b1 = complete_turn(b1, conversation)
        finally:
            b1.stop()

        text_b1 = read_log(b1_log)
        evidence = log_lines(text_b1, "[shm]", "L2:", "restored", "cache_n")

        assert parked > 0, \
            f"the probe did not see A's row groups in the shared RAM tier: {probe.body}\n" + \
            "\n".join(evidence[-10:])

        hit = SHM_ROWS.search(text_b1)
        assert hit and float(hit.group(1)) > 0, \
            "B read the row groups out of the packs instead of the region:\n" + "\n".join(evidence[-25:])

        assert timings_b1["cache_n"] > 0, \
            f"the state came back and nothing was reused ({timings_b1}):\n" + "\n".join(evidence[-25:])
    finally:
        if os.path.exists(path):
            os.unlink(path)
