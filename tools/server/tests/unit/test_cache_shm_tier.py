import os
import re
import threading
import time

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
PROMPT2 = "In a small village by the sea an old fisherman mended his nets every morning before dawn. " * 6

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
    # rel-31+ turns the reply-end record into a tail-only record when an older record already covers the prefix,
    # and release_superseded then drops that older record - which leaves a record only its covered predecessor
    # could restore (reproduced with no region at all, so it is the base's covered release, tested in its own
    # suite). These tests are about what the region costs and returns, so the disk control is measured against
    # self-contained records.
    sp.cache_covered_release = False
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


# ---------------------------------------------------------------------------------------------------------------
# A suspended generation's state: the one copy no other process can see.
#
# A yielded generation's KV leaves the pool as a plain vector. On production that was 27.3 GiB of darwin@1's RAM
# against darwin@0's 0.7 the same minute, and nothing in the region knew the bytes existed, so no budget covered
# them and no deficit could name them. Parked in the region under a lease they count against the host's one
# budget, and the lease is what keeps the keeper off them while the generation waits for a seat.
#
# The wall here is a real one, not a hook: --pool-static 1024 cells with two sequences entitled to all of it, so
# llama_decode() fails and the ladder must suspend one of them. --pool-admit quantum decides who pays: the running
# generation is suspended for the newcomer, and it comes back when the newcomer is done.
# ---------------------------------------------------------------------------------------------------------------

SUSPEND_GEN = 600          # each of the two generations; together they need more cells than the pool has
SUSPEND_REGION_MIB = 64

PARKED = "parked in the shared RAM tier under a lease"
RESUME_PARKED = re.compile(r"restored task \d+ under sequence \d+ \([^)]*read out of the shared RAM tier")
# rung 1 and rung 2 of the deficit ladder: what the server gave back when the region could not cover it
SHED_ENTRIES = re.compile(r"\[shm\] deficit [\d.]+ MiB: let go of ([\d.]+) MiB of resident cache entries")
WROTE_DOWN = re.compile(r"wrote task \d+'s ([\d.]+) MiB suspended state down to a record of its own")


def host_total_mib() -> int:
    """a floor the box never has: MemAvailable is always below MemTotal, so the deficit is on from the first keeper
    pass and does not depend on what else this machine is doing"""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    raise AssertionError("no MemTotal in /proc/meminfo")


def suspend_server(cache_dir: str, log: str, region: str | None, deficit: bool = False) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 2
    sp.n_ctx = 2048
    sp.n_batch = 256
    sp.kv_unified = True          # one pool every slot is entitled to all of: how two sequences oversubscribe
    sp.pool_static = True         # a CPU device never says no, so an elastic pool would just grow instead
    sp.pool_admit = "quantum"     # who pays for room: the running generation is suspended for the newcomer
    sp.n_predict = 0              # the preset's own value is a CAP on the request's n_predict
    sp.temperature = 0.0
    sp.cache_ram = 8
    sp.cache_disk = 256
    sp.slot_save_path = cache_dir
    sp.cache_write_at_reply_end = "on"
    sp.cache_record_shape = "whole"
    if region is not None:
        sp.cache_ram_shared = region
        sp.cache_ram_shared_mib = SUSPEND_REGION_MIB
        # the tier also sheds to the host's MemAvailable floor, and this test is not about that
        sp.cache_ram_host_floor_mib = host_total_mib() if deficit else 0
        if deficit:
            # a resident entry keeps its RAM only when its write was a mirror: the periodic one is what gives the
            # ladder an entry that is both resident and already on disk, which is the one rung 1 may drop
            sp.cache_spill_seconds = 1
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def deficit_server(cache_dir: str, log: str, region: str) -> ServerProcess:
    """two seats on one pinned pool and a host floor the box never has: the tier is over its budget from the keeper's
    first reading, and two conversations that do not fit together force one of them into the RAM tier"""
    sp = suspend_server(cache_dir, log, region, deficit=True)
    sp.n_ctx = 1024               # the room the two conversations below must not have between them
    sp.no_cache_idle_slots = True # else the launch-time save of the idle slot masks the purge path
    # from rel-31 on, a purge that does not hold its tip writes its record itself, and a file-backed entry gives
    # rung 1 nothing to drop. Hold-tip keeps the purged state a resident entry, and the mirror above is what puts
    # its record on disk: the resident-and-on-disk pair is exactly what rung 1 may give back.
    sp.cache_hold_tip = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "1000"}
    return sp


def prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": PROMPT})
    assert r.status_code == 200, r.body
    per = len(r.body["tokens"])
    assert per > 0
    return PROMPT * (n_tokens // per + 1)


def two_generations(sp: ServerProcess) -> dict:
    """A long prompt and a short one, both generating, on two seats of one pinned pool: the pool runs out with
    both of them mid-flight, which is the only way a generation is yielded."""
    res = {}
    prompt_a = prompt_of(sp, 300)
    prompt_b = prompt_of(sp, 20)

    def go(name: str, prompt: str, slot: int):
        res[name] = sp.make_request("POST", "/completion", data={
            "prompt": prompt, "id_slot": slot, "n_predict": SUSPEND_GEN, "temperature": 0.0,
            "top_k": 1, "seed": 42, "ignore_eos": True, "cache_prompt": True}, timeout=300)

    threads = [threading.Thread(target=go, args=("A", prompt_a, 0)),
               threading.Thread(target=go, args=("B", prompt_b, 1))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=300)

    return res


def run_suspended(cache_dir: str, log: str, region: str | None, deficit: bool = False, wait_pressure: bool = False) -> dict:
    sp = suspend_server(cache_dir, log, region, deficit=deficit)
    sp.start(timeout_seconds=180)
    try:
        if wait_pressure:
            # the keeper reads the host once a second, and until it has, the deficit the ladder answers is zero: a
            # run that suspends someone before that proves nothing about the ladder
            wait_for_line(log, r"pressure: MemAvailable", what="the keeper's first pressure reading")
        res = two_generations(sp)
    finally:
        sp.stop()

    for name in ("A", "B"):
        r = res.get(name)
        assert r is not None, f"{name}: the request never came back"
        assert r.status_code == 200, f"{name}: {r.status_code} {r.body}"

    text = read_log(log)
    return {"text": text, "a": res["A"].body.get("content", ""), "b": res["B"].body.get("content", ""),
            "a_n": res["A"].body["timings"]["predicted_n"], "b_n": res["B"].body["timings"]["predicted_n"]}


def test_a_suspended_generation_parks_its_state_in_the_region(tmp_path):
    """The state leaves the pool as a vector and comes back out of the region. Two claims, and neither is visible
    from the answer alone: the offload line says the bytes were parked under a lease, and the resume line says
    they were read back from it. The answer is the control's - the tier is allowed to change what a resume costs
    and not what it generates."""
    # the control: the same two generations on the same wall with no region at all
    ctrl_dir = str(tmp_path / "ctrl")
    os.makedirs(ctrl_dir)
    ctrl = run_suspended(ctrl_dir, str(tmp_path / "ctrl.log"), None)
    assert ctrl["a_n"] == SUSPEND_GEN and ctrl["b_n"] == SUSPEND_GEN, \
        f"the control did not generate its tokens: {ctrl['a_n']} {ctrl['b_n']}"

    region = region_name("suspend")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    log = str(tmp_path / "region.log")

    try:
        # the wall is met where the two generations happen to grow past each other, so a run that never suspended
        # anyone proves nothing and is not a verdict: retry on a fresh server and a fresh cache directory
        run = {}
        for i in range(3):
            d = cache_dir if i == 0 else "%s-%d" % (cache_dir, i)
            os.makedirs(d)
            run = run_suspended(d, log if i == 0 else "%s.%d" % (log, i), region)
            if PARKED in run["text"]:
                break

        assert PARKED in run["text"], \
            "no generation was suspended for the room, so nothing was parked:\n" + \
            "\n".join(log_lines(run["text"], "offloaded", "pool", "SHM")[-20:])

        text = run["text"]
        assert RESUME_PARKED.search(text), \
            "the parked state was not the one the resume installed:\n" + \
            "\n".join(log_lines(text, "restored task", "offloaded", "SHM")[-20:])

        # the conversation, not half of it: the tier may serve a resume from RAM and may not shorten it
        assert run["a_n"] == SUSPEND_GEN, f"A came back short: {run['a_n']} of {SUSPEND_GEN}"
        assert run["b_n"] == SUSPEND_GEN, f"B came back short: {run['b_n']} of {SUSPEND_GEN}"
        assert run["a"] == ctrl["a"], \
            "the parked state did not come back as it went in: A's completion differs from the run with no region"

        # and the bytes really are the region's: nothing else counts a parked generation's state
        assert os.path.getsize(path) == SUSPEND_REGION_MIB << 20, \
            f"{path} is {os.path.getsize(path)} bytes, not the {SUSPEND_REGION_MIB} MiB asked for"
    finally:
        if os.path.exists(path):
            os.unlink(path)


# ---------------------------------------------------------------------------------------------------------------
# The deficit ladder: what the region cannot shed, and the server must.
#
# A region that is over its host budget sheds what it indexes - empty slabs, then published entries by LRU. It
# cannot reach state a process holds, and that is where the memory actually is: a resident cache entry, a
# suspended generation's copy. So the keeper reports how far short it fell and the server answers, in the
# operator's order - first the entries whose record is already on disk (a copy of a file), then the oldest
# suspended generation, written to a record of its own before its lease goes, so nothing is lost or re-sampled.
#
# The deficit here is a floor the box never has (MemTotal as the MemAvailable the tier sheds to), so it does not
# depend on what else this machine is doing and does not stop until the ladder has given everything it can.
# ---------------------------------------------------------------------------------------------------------------

def wait_for_line(path: str, pattern: str, timeout_s: float = 60.0, what: str = "line"):
    """the first match of a log line that may only appear once the keeper has read the host"""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        text = read_log(path)
        m = re.search(pattern, text)
        if m:
            return m
        time.sleep(0.2)
    raise AssertionError(f"no {what} within {timeout_s} s:\n" + "\n".join(log_lines(read_log(path), "[shm]", "L2:")[-20:]))


def turn(sp: ServerProcess, prompt: str, slot: int, n_predict: int = 8) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": slot, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
        "seed": 42, "ignore_eos": True, "cache_prompt": True}, timeout=300)
    assert r.status_code == 200, f"slot {slot}: {r.status_code} {r.body}"
    return r.body


def test_a_resident_entry_gives_its_ram_back_under_a_deficit(tmp_path):
    """Rung 1. The host budget is short and the region has nothing left to evict. A conversation that lost its seat
    lives in the RAM tier as a resident entry; once its record is on disk it is a copy of a file, so the ladder drops
    its buffers - and the conversation still comes back, out of the record."""
    region = region_name("rung1")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "srv.log")

    try:
        sp = deficit_server(cache_dir, log, region)
        sp.start(timeout_seconds=180)
        try:
            # the keeper reads the host once a second, and until it has, the deficit the ladder answers is zero
            wait_for_line(log, r"pressure: MemAvailable", what="the keeper's first pressure reading")

            # A finishes on its seat and its cells stay there. B wants a prompt that does not fit beside it, so the
            # server purges A into the RAM tier - a resident entry, which the periodic mirror then writes through
            # without giving the RAM back
            a_prompt = prompt_of(sp, 300)
            turn(sp, a_prompt, 0)

            b_prompt = prompt_of(sp, 800)
            turn(sp, b_prompt, 1)

            wait_for_line(log, r"purging (slot|sequence) \d+ with \d+ tokens \(saved to the prompt cache",
                          what="purge into the RAM tier")

            # the loop calls update_slots() only when there is something to do, and both the periodic mirror and the
            # ladder live on it: a two-token request every 100 ms is what keeps the server working while the deficit
            # is answered. A's entry is the oldest, so it is the first one rung 1 takes
            shed = None
            for _ in range(300):
                turn(sp, "Hello.", 1, n_predict=2)
                shed = SHED_ENTRIES.search(read_log(log))
                if shed:
                    break
                time.sleep(0.05)

            assert shed and float(shed.group(1)) > 0, \
                "the deficit never reached the RAM tier:\n" + \
                "\n".join(log_lines(read_log(log), "[shm]", "[mem]", "purge")[-10:])

            # the conversation is not lost: whatever the ladder dropped was a copy, so its record serves the turn
            restored = turn(sp, a_prompt, 0)
            assert restored["timings"]["cache_n"] > 0, \
                f"the entry the ladder dropped was the only copy ({restored['timings']}):\n" + \
                "\n".join(log_lines(read_log(log), "L2:", "restored")[-15:])
        finally:
            sp.stop()
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_a_suspended_generation_goes_to_disk_before_its_lease_does(tmp_path):
    """Rung 2. The same wall as the parking case, with the host budget short: the parked generation is written to a
    record of its own, its lease goes, and the resume reads the record back. The completion is the control's - a
    generation under pressure is neither lost nor sampled a second time."""
    ctrl_dir = str(tmp_path / "ctrl")
    os.makedirs(ctrl_dir)
    ctrl = run_suspended(ctrl_dir, str(tmp_path / "ctrl.log"), None)

    region = region_name("rung2")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    log = str(tmp_path / "srv.log")

    try:
        run = {}
        for i in range(3):
            d = cache_dir if i == 0 else "%s-%d" % (cache_dir, i)
            os.makedirs(d)
            path_i = log if i == 0 else "%s.%d" % (log, i)
            sp = suspend_server(d, path_i, region, deficit=True)
            sp.start(timeout_seconds=180)
            try:
                # the deficit is measured once a second, and a generation suspended before the first reading is one
                # the ladder never had a deficit to answer with
                wait_for_line(path_i, r"pressure: MemAvailable", what="the keeper's first pressure reading")
                res = two_generations(sp)
            finally:
                sp.stop()

            for name in ("A", "B"):
                r = res.get(name)
                assert r is not None and r.status_code == 200, f"{name}: {r}"
            run = {"text": read_log(path_i),
                   "a": res["A"].body.get("content", ""), "a_n": res["A"].body["timings"]["predicted_n"]}

            if WROTE_DOWN.search(run["text"]):
                break

        # the generation was parked first and written down after: a rung 2 that fired without a rung 1 would be
        # answering a deficit it never measured
        assert PARKED in run["text"], \
            "nothing was parked, so the ladder had nothing of the suspended kind to answer:\n" + \
            "\n".join(log_lines(run["text"], "offloaded", "pool", "shm")[-20:])

        wrote = WROTE_DOWN.search(run["text"])
        assert wrote and float(wrote.group(1)) > 0, \
            "the deficit never reached the suspended generation:\n" + \
            "\n".join(log_lines(run["text"], "[shm]", "offloaded", "wrote")[-20:])

        # the state came back from the record, not from a lease it no longer holds
        assert re.search(r"restored task \d+ under sequence \d+", run["text"]), \
            "the generation was written down and never resumed:\n" + \
            "\n".join(log_lines(run["text"], "restore", "resum")[-20:])
        assert not RESUME_PARKED.search(run["text"].split(WROTE_DOWN.pattern)[-1]), \
            "the resume read a lease the ladder had already let go of"

        assert run["a_n"] == SUSPEND_GEN, f"A came back short: {run['a_n']} of {SUSPEND_GEN}"
        assert run["a"] == ctrl["a"], \
            "the state that went through a record did not come back as it went in: A's completion differs"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_a_writer_killed_mid_publish_costs_the_disk_nothing(tmp_path):
    """Crash safety at server level, where the seqlock is only half the story: the record must already be on its
    name before the region sees it, so a process killed by the publish fault hook leaves a complete file and
    nothing readable in the region. The next replica restores that file and answers exactly as one with no region
    at all - the crash costs speed and nothing else."""
    region = region_name("killed")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    try:
        # A dies inside its first publish, which is the record's MAIN section - and a publish only starts after
        # the rename onto the record's name, so the file is complete when the process is not
        log_a = str(tmp_path / "a.log")
        sp = make_server(cache_dir, log_a, region)
        sp.env = {**sp.env, "LLAMA_SERVER_SHM_FAULT": "publish", "LLAMA_SERVER_SHM_FAULT_MIB": "0"}
        sp.start()
        try:
            complete_turn(sp, PROMPT)
            # a health round-trip before the signal: one run caught a SIGTERM landing inside the reply's tail
            # never reaching the handler (no "cleaning up" line, no spill, for the whole wait). The settle puts
            # the loop back at accept - the state a real shutdown lands in - and the fault is deterministic there.
            try:
                sp.make_request("GET", "/health")
            except Exception:
                pass
        finally:
            # write-through off and a tier that fits keep the reply-end save resident, so the record - and its
            # publish - leave with the shutdown spill: terminate the server and let the fault catch that publish.
            # The exit code is the claim here, and ServerProcess.stop() discards it, so the wait is done directly.
            sp.process.terminate()
            try:
                rc = sp.process.wait(30)
            except Exception:
                rc = None
        assert rc == 70, f"the faulted writer exited {rc}, expected 70 (the fault hook's _exit)\n" + \
            "\n".join(log_lines(read_log(log_a), "L2:", "SHM", "[shm]")[-15:])

        files = spill_files(cache_dir)
        assert files, \
            "the killed writer took its record with it: the rename is supposed to precede the publish, not follow it\n" + \
            "\n".join(log_lines(read_log(log_a), "L2:", "SHM", "[shm]")[-15:])
        conversation = spill_token_ids(max(files, key=lambda p: os.path.getsize(p)))

        # B on the same region: the torn publish is invisible (no shm-restore line), the disk tier answers, and
        # the region itself is still usable - B's own next record publishes over the reaped run without trouble
        b_log = str(tmp_path / "b.log")
        b = make_server(cache_dir, b_log, region)
        b.start()
        try:
            timings_b, answer_b = complete_turn(b, conversation)
            timings_b2, _ = complete_turn(b, PROMPT2)
        finally:
            b.stop()

        text_b = read_log(b_log)
        assert timings_b["cache_n"] > 0, \
            "the record the killed writer left did not restore:\n" + "\n".join(log_lines(text_b, "L2:", "restored")[-15:])
        assert not SHM_RESTORE.search(text_b), \
            "a half-published entry answered as if it were one:\n" + "\n".join(log_lines(text_b, "[shm]", "L2:")[-15:])
        assert timings_b2["cache_n"] == 0 and timings_b2["prompt_n"] > 0, \
            f"a second conversation did not serve on the region the crash touched: {timings_b2}"

        # control: no region at all, same disk tier - the crash may cost a restore's speed, never its answer
        c_log = str(tmp_path / "c.log")
        c = make_server(cache_dir, c_log, None)
        c.start()
        try:
            timings_c, answer_c = complete_turn(c, conversation)
        finally:
            c.stop()

        assert timings_c["cache_n"] > 0, "the control restore found nothing either"
        assert answer_b == answer_c, \
            f"the killed writer changed what the tier returns: {answer_b!r} vs {answer_c!r}"
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_a_foreign_model_on_one_region_sees_none_of_its_entries(tmp_path):
    """The geometry key is in the shared index because the named key is the record's own name, and that name
    carries the model key. A second, different model pointed at the same region and the same cache dir must find
    nothing parked for it, restore nothing, and answer exactly as it would with an empty region - a foreign
    entry has no key it can be asked under."""
    region = region_name("foreign")
    path = region_path(region)
    if os.path.exists(path):
        os.unlink(path)

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    try:
        a_log = str(tmp_path / "a.log")
        a = make_server(cache_dir, a_log, region)
        a.start()
        try:
            complete_turn(a, PROMPT)
        finally:
            a.stop()

        assert spill_files(cache_dir), "the owner parked nothing for the foreign model to be tempted by"

        def foreign(log: str, with_region: bool):
            # a different architecture over the same region and cache dir: nothing of A's is keyed for it
            sp = ServerPreset.stories15m_moe()
            sp.n_gpu_layer = 0
            sp.n_slots = 1
            sp.temperature = 0.0
            sp.cache_ram = RAM_MIB
            sp.slot_save_path = cache_dir
            sp.cache_disk = 256
            sp.cache_write_at_reply_end = "on"
            sp.cache_record_shape = "whole"
            if with_region:
                sp.cache_ram_shared = region
                sp.cache_ram_shared_mib = REGION_MIB
                sp.cache_ram_host_floor_mib = 0
            sp.log_path = log
            sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "2000"}
            return sp

        b_log = str(tmp_path / "b.log")
        b = foreign(b_log, True)
        b.start()
        try:
            probe = b.make_request("POST", "/v1/cache/probe", data={"prompt": PROMPT})
            timings_b, answer_b = complete_turn(b, PROMPT)
        finally:
            b.stop()

        text_b = read_log(b_log)
        assert SHM_ATTACHED.search(text_b), \
            "the foreign server never attached the region, so this proves nothing:\n" + \
            "\n".join(log_lines(text_b, "[shm]", "SHM"))
        if probe.status_code == 200:
            assert tier_tokens(probe.body, "shm") == 0, \
                f"a foreign model was offered another model's entries: {probe.body}"
        assert timings_b["cache_n"] == 0, \
            "the foreign model restored a record whose geometry key is not its own:\n" + \
            "\n".join(log_lines(text_b, "L2:", "restored")[-15:])
        assert not SHM_RESTORE.search(text_b), \
            "a restore claimed shared-RAM bytes for a model that parked none:\n" + \
            "\n".join(log_lines(text_b, "[shm]", "L2:")[-15:])

        c_log = str(tmp_path / "c.log")
        c = foreign(c_log, False)
        c.start()
        try:
            _, answer_c = complete_turn(c, PROMPT)
        finally:
            c.stop()

        assert answer_b == answer_c, \
            f"a region of foreign entries changed the answer: {answer_b!r} vs {answer_c!r}"
    finally:
        if os.path.exists(path):
            os.unlink(path)
