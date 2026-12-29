import glob
import os
import re
import time

import pytest
from utils import *

# Two ways the cache tier puts its own work in front of a request: a load that waits for a spill of the very entry it
# wants, and a seat that loses its write cursor and pulls its whole prefix out of the KV again on the server thread.
# Neither shows in the response - only in the log, and in the time the request took.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

N_BATCH = 32

# the writer parks this long after a spill's file is closed: it keeps a spill in flight long enough for a load to
# arrive while it is running, which is the state the request under test must not pay for
WRITE_DELAY_MS = 8000
REQUEST_BUDGET_S = 3.0

GROUP_TOKENS = 32
WT_TOKENS = 32

SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

# one entry each, ~1.2 MiB of state on this model (the recurrent dummy caps its slot at the 256-token training
# context, so these are near the longest prompt it takes): one fits a 2 MiB tier, two do not - which is what makes
# the second conversation's save evict the first, a request before the load that wants it back
PROMPT_A = SENTENCE * 13
PROMPT_B = "In a small village by the sea an old fisherman mended his nets every morning and told stories. " * 13
PROMPT_C = "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. " * 13

# the attention model tokenizes this at ~48 tokens a sentence and its entries carry rows and almost nothing
# else: a snapshot's size is the windows it extracted, which is the number this test reads
PROMPT_LONG = SENTENCE * 14

# the seat's re-hash walk is capped at this many windows per writer submission by
# LLAMA_SERVER_L2_WT_CHUNK_WINDOWS; the test pins it so the chunk count does not depend on the model's sizes
CHUNK_WINDOWS = 4

# one turn of the same conversation, long enough to cross a row-group boundary past the tip
EXTRA = ("Later the same fox returned to the bank and counted the boats going out. "
         "A heron watched from the pile of nets by the jetty. ")

# the submit line, logged on the server thread when a snapshot is queued. the MiB it prints is what that call
# pulled out of the KV, which is the work a stall is made of
SUBMITTED = re.compile(r"wrote through\s+(\d+) tokens \(([0-9.]+) MiB\) to the disk cache")
# the read-back of a spilled entry: proof the bytes came off the disk rather than out of the writer's job. A record
# that names its groups logs a different line, so this one is also the sign of a whole-state restore
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens \(([0-9.]+) MiB\)")
# the completion of a spill, logged when the writer's result is applied
SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens")
# the seat's conversation going into the cache: its length is the length of the entry the tier then spills
SAVED = re.compile(r"purging slot \d+ with (\d+) tokens \(saved to the prompt cache")


def _tune(sp: ServerProcess, cache_dir: str, log: str, *, group_tokens: int, wt_tokens: int,
          cache_ram: int, env: dict | None) -> ServerProcess:
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = group_tokens
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if env:
        sp.env.update(env)
    return sp


def recurrent_server(cache_dir: str, log: str, *, env: dict | None = None) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_ctx = 512
    return _tune(sp, cache_dir, log, group_tokens=0, wt_tokens=0, cache_ram=2, env=env)


def attention_server(cache_dir: str, log: str) -> ServerProcess:
    # stories260K, already in the test cache: attention-only, so a saved state is rows plus a handful of bytes
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 512
    sp.kv_unified = True
    return _tune(sp, cache_dir, log, group_tokens=GROUP_TOKENS, wt_tokens=WT_TOKENS, cache_ram=8, env=None)


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["timings"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def wait_for_spill(cache_dir: str, log: str, n_tokens: int, timeout_s: float = 5.0) -> list[str]:
    """the file a spill of `n_tokens` has written while none of its results has been applied - that entry is
    mid-spill right now, which is the state the next request has to survive"""
    needle = f"-{n_tokens}-"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        files = [f for f in sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))
                 if needle in os.path.basename(f)]
        if files and not SPILLED.search(read_log(log)):
            return files
        time.sleep(0.05)
    return []


@pytest.mark.skip(reason="since ee447b2d46 an idle server's admission waits for the in-flight spill, so the entry is "
                         "never mid-spill when the load comes; the busy-server case is test_cache_ladder")
def test_a_load_does_not_wait_for_an_in_flight_spill(tmp_path):
    """An entry whose spill is still running is not on disk yet - but its bytes are still in RAM, in the writer's
    job, which holds a shared view of the same buffer. A load that wants that entry has to take them back, not
    block the server loop until the file lands and then read those same bytes off the disk."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = recurrent_server(cache_dir, log, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": str(WRITE_DELAY_MS)})
    server.start()

    n_first = complete(server, PROMPT_A)["prompt_n"]

    # the two later conversations are what make the tier evict the first: its spill goes to the writer, which
    # parks in it (and in everything queued behind it) for WRITE_DELAY_MS
    complete(server, PROMPT_B)

    # the entry the tier will spill is the seat's conversation as it goes into the cache, generated tokens included
    saved = SAVED.findall(read_log(log))
    assert saved, f"precondition: the first conversation never went into the cache; log: {log_lines(read_log(log), 'seq_evict')}"
    n_entry = int(saved[0])

    complete(server, PROMPT_C)

    in_flight = wait_for_spill(cache_dir, log, n_entry)
    assert in_flight, \
        (f"precondition: the {n_entry}-token entry was not mid-spill after three ~{n_first}-token conversations "
         f"in a {server.cache_ram} MiB tier, so there was nothing for the load to wait for; "
         f"log: {log_lines(read_log(log), 'L2:', 'alloc', 'seq_evict')}")

    mark = len(read_log(log))
    t0 = time.time()
    timings = complete(server, PROMPT_A)
    dt = time.time() - t0
    text = read_log(log)[mark:]

    server.stop()

    assert timings["cache_n"] > 0, \
        (f"precondition: the re-request had to be served from the cache, not prefilled; "
         f"log: {log_lines(text, 'L2:', 'prompt cache')}")

    # the read-back line is the proof the entry was taken off the disk. its bytes were in RAM the whole time
    reads = [line for line in text.splitlines() if RESTORED.search(line)]
    assert not reads, \
        f"a load of an entry mid-spill read it back from disk instead of taking its RAM copy back: {reads}"

    # and the request must not have paid for the write it did not need
    assert dt < REQUEST_BUDGET_S, \
        (f"the request waited {dt:.2f} s for a spill of the entry it wanted, parked {WRITE_DELAY_MS} ms in the "
         f"writer: {log_lines(text, 'L2:', 'prompt cache')}")


def test_a_continuation_does_not_recover_a_written_prefix(tmp_path):
    """A seat that keeps its KV also keeps the list of row groups it has already written. A cache load that
    installs nothing - a continuation on its own seat ranks nothing better - has to leave that cursor alone, or
    the next boundary re-extracts and re-hashes the whole conversation on the server thread to write nothing new."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = attention_server(cache_dir, log)
    server.start()

    n_first = complete(server, PROMPT_LONG)["prompt_n"]
    text = read_log(log)

    snapshots = [(int(n), float(mib)) for n, mib in SUBMITTED.findall(text)]
    assert len(snapshots) >= 8, \
        (f"precondition: a {n_first}-token prompt had to cross several {GROUP_TOKENS}-token boundaries, got "
         f"{[n for n, _ in snapshots]}; log: {log_lines(text, 'prompt_write', 'row groups')}")

    # one boundary's worth of rows is the yardstick: the cadence writes one window per snapshot
    unit      = min(mib for _, mib in snapshots)
    n_written = max(n for n, _ in snapshots)

    mark = len(text)
    complete(server, PROMPT_LONG + EXTRA)
    text = read_log(log)[mark:]

    server.stop()

    after = [(int(n), float(mib)) for n, mib in SUBMITTED.findall(text)]
    assert after, f"the continuation should still write its own new window, log: {log_lines(text, 'prompt_write')}"
    assert max(n for n, _ in after) > n_written, \
        (f"precondition: the continuation had to pass the {n_written}-token boundary the first conversation "
         f"stopped at, wrote {[n for n, _ in after]}")

    n_worst, mib_worst = max(after, key=lambda x: x[1])
    assert mib_worst <= 2.0 * unit, \
        (f"a snapshot after the continuation pulled {mib_worst:.3f} MiB out of the KV to cover {n_worst} tokens, "
         f"where one boundary of {WT_TOKENS} tokens costs {unit:.3f} MiB: the seat re-covered a prefix it had "
         f"already written. log: {log_lines(text, 'prompt_write', 'row groups', 'prompt cache')}")


def walk_server(cache_dir: str, log: str, *, group_tokens: int, wt_tokens: int, cache_ram: int) -> ServerProcess:
    """The attention model, CPU-only. With group_tokens 0 it is the shape that produces a whole-state record - no
    window is ever named; with the window set it is the shape that has to walk one."""
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 1024
    sp.kv_unified = True
    return _tune(sp, cache_dir, log, group_tokens=group_tokens, wt_tokens=wt_tokens, cache_ram=cache_ram,
                 env={"LLAMA_SERVER_L2_WT_CHUNK_WINDOWS": str(CHUNK_WINDOWS)})


# the completion of a chunk: how many of its windows the store had never seen, and what is still charged to the
# write-through permit after this job's bytes were given back
CHUNK_DONE = re.compile(r"chunk row group\(s\), [0-9.]+ MiB written, ([0-9.]+) MiB still staged")


def test_a_restored_seat_walks_its_windows_a_chunk_at_a_time(tmp_path):
    """A conversation that comes back as a whole state - a slot save, or an eviction from before row groups were on -
    names no windows, so its seat has every window of the conversation left to re-hash. That copy is the size of the
    conversation and it ran on the server thread in one call; it walks a chunk of windows per pass instead."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_whole = str(tmp_path / "whole-state.log")
    log_walk = str(tmp_path / "walk.log")

    # first server: no row groups, so every snapshot it writes is a whole-state record - no window is ever named.
    # That is the shape a conversation arrives in from a slot save, or from a tier written before groups were on
    writer = walk_server(cache_dir, log_whole, group_tokens=0, wt_tokens=WT_TOKENS, cache_ram=16)
    writer.start()

    n_long = complete(writer, PROMPT_LONG)["prompt_n"]

    text = read_log(log_whole)
    writer.stop()

    whole = [float(mib) for _, mib in SUBMITTED.findall(text)]
    assert whole, \
        (f"precondition: the {n_long}-token conversation never reached the disk tier as a whole state; "
         f"log: {log_lines(text, 'L2:', 'alloc', 'seq_evict')}")

    # second server: the window is on, the tier already holds that record. the seat it restores has 21 windows of KV
    # and no list to say so. the new turn adds sentences, so the request prefills them one ubatch at a time and the
    # walk has a pass per ubatch to spread itself over
    server = walk_server(cache_dir, log_walk, group_tokens=GROUP_TOKENS, wt_tokens=WT_TOKENS, cache_ram=16)
    server.start()

    timings = complete(server, PROMPT_LONG + SENTENCE * 5, n_predict=4)
    text = read_log(log_walk)

    server.stop()

    assert timings["cache_n"] > 0, \
        f"precondition: the request was not served from the cache at all: {log_lines(text, 'prompt cache')}"

    installed = RESTORED.findall(text)
    assert installed, \
        (f"precondition: the request was not served by a whole-state read-back, so there was no walk to measure; "
         f"log: {log_lines(text, 'L2:', 'prompt cache')}")

    n_state, mib_state = int(installed[-1][0]), float(installed[-1][1])
    n_groups = n_state // GROUP_TOKENS
    assert n_groups >= 3 * CHUNK_WINDOWS, \
        (f"precondition: the restored state covered only {n_groups} window(s) of rows, not enough for the walk to "
         f"be seen split up at {CHUNK_WINDOWS} per submission")

    # what one window's rows cost on this model: the restored state divided by the windows it covers
    unit = mib_state / n_groups
    assert max(whole) >= 10 * unit, \
        (f"precondition: the whole-state records were at most {max(whole):.3f} MiB, not a conversation's worth of "
         f"rows at {unit:.3f} MiB a window: {[round(m, 3) for m in whole]}")

    after = [(int(n), float(mib)) for n, mib in SUBMITTED.findall(text)]
    assert after, f"the restored seat wrote nothing through at all: {log_lines(text, 'prompt_write', 'L2:')}"

    assert len(after) >= 3, \
        (f"the restored seat re-hashed {n_groups} windows in {len(after)} submission(s) of "
         f"{[round(m, 3) for _, m in after]} MiB, where one submission covers {CHUNK_WINDOWS} windows "
         f"({CHUNK_WINDOWS * unit:.3f} MiB): {log_lines(text, 'prompt_write', 'row groups')}")

    n_worst, mib_worst = max(after, key=lambda x: x[1])
    assert mib_worst <= (CHUNK_WINDOWS + 2) * unit, \
        (f"one submission pulled {mib_worst:.3f} MiB out of the KV to cover {n_worst} tokens, where "
         f"{CHUNK_WINDOWS} windows cost {CHUNK_WINDOWS * unit:.3f} MiB and one costs {unit:.3f} MiB: a whole "
         f"conversation's windows went through the server thread in one call. log: "
         f"{log_lines(text, 'prompt_write', 'row groups', 'prompt cache')}")

    assert max(n for n, _ in after) >= n_groups * GROUP_TOKENS, \
        (f"the walk stopped at {max(n for n, _ in after)} tokens, short of the {n_groups * GROUP_TOKENS} the "
         f"conversation already had: {[n for n, _ in after]}")

    # a chunk is charged against the write-through permit when it is staged and given back when it lands. A chunk
    # that keeps its charge leaves the permit reading fuller with every chunk until write-through stops: the walk
    # holds at most the chunk in flight and the one submitted after it, so staged stays flat instead of climbing
    staged = [float(s) for s in CHUNK_DONE.findall(text)]
    assert staged, f"the walk reported no chunk completion: {log_lines(text, 'chunk row group')}"
    assert max(staged) <= 2 * CHUNK_WINDOWS * unit, \
        (f"{max(staged):.3f} MiB was still charged to the write-through permit while the walk ran, where a chunk is "
         f"{CHUNK_WINDOWS * unit:.3f} MiB: the chunks took their bytes and did not give them back, so the permit "
         f"fills and write-through stops. staged: {staged}")


# a record as it lands: its length, and how many of its windows the store had never seen
RECORD = re.compile(r"L2: wrote through\s+(\d+) tokens")
GROUPS_NEW = re.compile(r"\+ (\d+) of (\d+) row groups new")


def landed_records(lines: list[str]) -> list[tuple[int, int, int]]:
    """(tokens, windows new, windows named) for every record that landed, in order"""
    res = []
    for i, line in enumerate(lines):
        m = RECORD.search(line)
        if m and i + 1 < len(lines):
            g = GROUPS_NEW.search(lines[i + 1])
            if g:
                res.append((int(m.group(1)), int(g.group(1)), int(g.group(2))))
    return res


def test_a_cold_prefill_keeps_the_cadence_under_a_small_chunk(tmp_path):
    """A fresh conversation prefilled in several ubatches, the chunk pinned below the windows a pass makes whole.
    The cap is for the backlog behind the list, never for the windows the pass itself made whole: the walk reaches
    the tip with the prefill, and the release record carries no more than the tail window."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "cadence.log")
    server = walk_server(cache_dir, log, group_tokens=GROUP_TOKENS, wt_tokens=WT_TOKENS, cache_ram=16)
    server.n_ctx = 2048
    server.n_batch = 128          # four windows a pass, twice the pinned chunk
    server.n_ubatch = 128
    chunk = CHUNK_WINDOWS // 2
    server.env["LLAMA_SERVER_L2_WT_CHUNK_WINDOWS"] = str(chunk)
    server.start()

    res = server.make_request("POST", "/completion", data={"prompt": SENTENCE * 17, "n_predict": 1,
                                                              "cache_prompt": True})
    assert res.status_code == 200, res.body
    n_prompt = res.body["timings"]["prompt_n"] + res.body["timings"]["cache_n"]
    n_whole = n_prompt // GROUP_TOKENS

    # two unrelated requests: the first one's launch saves the finished conversation - the release record - and
    # the second one's passes let it land
    for prompt in (PROMPT_B, PROMPT_C):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": 8,
                                                                "cache_prompt": True})
        assert res.status_code == 200, res.body
    text = read_log(log)
    server.stop()

    assert n_whole >= 6 * chunk, \
        f"precondition: the prompt is {n_whole} window(s), too few for a pass to make more than the {chunk}-window chunk"

    submitted = [int(n) for n, _ in SUBMITTED.findall(text)]
    assert submitted, f"the seat wrote nothing through during the prefill: {log_lines(text, 'prompt_write')}"
    assert max(submitted) >= n_whole * GROUP_TOKENS, \
        (f"the walk stood at {max(submitted)} tokens when the prefill ended, {n_whole} windows whole and a chunk of "
         f"{chunk}: the cap was applied to the windows the passes made whole, not to a backlog behind the list. "
         f"submissions: {submitted}")

    # the records as they landed: A's is the one that names every window of the prompt. The follow-up requests
    # write their own, so the last record in the log is not necessarily A's
    records = landed_records(text.splitlines())
    assert records, f"no record landed during the run: {log_lines(text, 'L2: wrote through')}"
    a_records = [r for r in records if r[2] >= n_whole]
    assert a_records, f"no record names the {n_whole} windows of the prompt: {records}"
    n_last, k_last, m_last = a_records[-1]
    assert k_last <= 1, \
        (f"the release record covered {k_last} of {m_last} windows as new: the prefill left the windows it made "
         f"whole for the release to write in one call, where the tail is at most one window. records: {records}")


def test_a_seat_mid_walk_does_not_pay_the_rest_at_release(tmp_path):
    """A conversation restored as a whole state, whose request ends before its walk reaches the tip. The eviction
    at the next launch used to write every window still unwritten in one call on the server thread; now the
    conversation keeps its cells and the walk goes a chunk per pass while the next request runs."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_whole = str(tmp_path / "whole-state.log")
    log_walk = str(tmp_path / "walk.log")

    writer = walk_server(cache_dir, log_whole, group_tokens=0, wt_tokens=WT_TOKENS, cache_ram=16)
    writer.start()
    complete(writer, PROMPT_LONG)
    writer.stop()

    server = walk_server(cache_dir, log_walk, group_tokens=GROUP_TOKENS, wt_tokens=WT_TOKENS, cache_ram=16)
    server.start()

    # one short turn: a pass or two of prefill, so the walk is a few chunks in when the request ends
    timings = complete(server, PROMPT_LONG + SENTENCE, n_predict=1)
    n_state = int(RESTORED.findall(read_log(log_walk))[-1][0])
    n_groups = n_state // GROUP_TOKENS

    # an unrelated request on the same seat: its launch is where the finished conversation used to be evicted,
    # and its decode passes are what the walk now spreads over
    complete(server, PROMPT_B, n_predict=24)
    text = read_log(log_walk)
    server.stop()

    assert timings["cache_n"] > 0, \
        f"precondition: the request was not served from the cache at all: {log_lines(text, 'prompt cache')}"
    assert n_groups >= 4 * CHUNK_WINDOWS, \
        (f"precondition: the restored state covered only {n_groups} window(s), not enough for a walk to be left "
         f"unfinished after a short turn")

    kept = log_lines(text, "keeps its cells")
    assert kept, (
        f"the finished conversation was evicted with its walk unfinished: nothing kept its cells for the walk to "
         f"finish, so its remaining windows went through the server thread in one call. log: "
         f"{log_lines(text, 'purging', 'saving idle', 'L2: wrote through')[-4:]}")

    # what landed, in order: no write may cover more windows than a chunk, the walk's last stretch included
    landed = landed_records(text.splitlines())
    landed += [(0, CHUNK_WINDOWS, CHUNK_WINDOWS) for _ in CHUNK_DONE.findall(text)]
    assert landed, f"nothing landed after the restore: {log_lines(text, 'L2:')}"
    worst = max(k for _, k, _ in landed)
    assert worst <= CHUNK_WINDOWS, (
        f"one write covered {worst} windows where a chunk is {CHUNK_WINDOWS}: the rest of the walk went through "
         f"the server thread in one call at the conversation's eviction. writes: {landed}")

    # the walk finished while the other request ran: its record names every window of the conversation
    records = [r for r in landed if r[2] >= n_groups and r[0] > 0]
    assert records, (
        f"no record names the {n_groups} windows of the restored conversation: the walk did not finish while the "
         f"next request ran. writes: {landed}")


def test_a_walk_keeps_writing_through_past_the_permit(tmp_path):
    """A restored seat's walk longer than the write-through permit, with a writer slow enough for the permit to
    fill. A chunk that is skipped for a full permit is retried at a later pass and the record still lands: the
    permit is given back as chunks land, it does not leak into a permanent 'full'."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log_whole = str(tmp_path / "whole-state.log")
    log_walk = str(tmp_path / "walk.log")
    long_prompt = SENTENCE * 34
    chunk = 12
    # the record has to name every window of the restored conversation; the restore's own length is read back
    # below, this is what the wait loop knows before that
    n_groups_target = (34 * 48) // GROUP_TOKENS

    def server_for(log: str, *, group_tokens: int, env: dict | None = None) -> ServerProcess:
        sp = walk_server(cache_dir, log, group_tokens=group_tokens, wt_tokens=WT_TOKENS, cache_ram=16)
        sp.n_ctx = 2048            # the model's training context; the window rows are what has to exceed the permit
        sp.cache_wt_permit_mib = 1
        sp.env["LLAMA_SERVER_L2_WT_CHUNK_WINDOWS"] = str(chunk)
        if env:
            sp.env.update(env)
        return sp

    writer = server_for(log_whole, group_tokens=0)
    writer.start()
    complete(writer, long_prompt)
    writer.stop()

    # the writer parks on every write, so chunks staged faster than they land fill the one-MiB permit; the turn
    # is long enough in passes for the walk to be skipped, waited for and finished
    server = server_for(log_walk, group_tokens=GROUP_TOKENS, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "50"})
    server.start()
    complete(server, long_prompt + SENTENCE * 7, n_predict=4)

    # the writer lands the last writes long after the response, and the server only applies a write's result
    # while a request runs: keep the loop turning until the walk's record is in the log
    deadline = time.time() + 15
    while time.time() < deadline:
        text = read_log(log_walk)
        if any(m >= n_groups_target for _, _, m in landed_records(text.splitlines())):
            break
        complete(server, "tick", n_predict=1)
        time.sleep(0.2)
    server.stop()

    installed = RESTORED.findall(text)
    assert installed, \
        f"precondition: the request was not served by a whole-state read-back: {log_lines(text, 'L2:', 'prompt cache')}"
    n_groups = int(installed[-1][0]) // GROUP_TOKENS
    assert n_groups >= 4 * chunk, \
        f"precondition: {n_groups} window(s) restored, under the {4 * chunk} a walk past the permit needs"

    full = [i for i, line in enumerate(text.splitlines()) if "permit full" in line]
    assert full, (
        f"the permit never filled: the walk was not longer than the writer could keep up with, so nothing here "
         f"shows it recovers. log: {log_lines(text, 'permit', 'chunk row group', 'L2: wrote through')[-6:]}")

    # after the last skip, the walk went on and its record landed
    tail = text.splitlines()[full[-1] + 1:]
    assert log_lines("\n".join(tail), "chunk row group(s)", "L2: wrote through"), (
        f"nothing landed after the permit filled: the chunks kept their charge and the permit stayed full. "
         f"log: {log_lines(text, 'permit full', 'still staged')[-6:]}")
    records = landed_records(tail)
    assert any(m >= n_groups for _, _, m in records), \
        f"no record naming the {n_groups} windows landed after the permit filled: {records}"

