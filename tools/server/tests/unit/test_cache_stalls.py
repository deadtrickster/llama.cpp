import glob
import os
import re
import time

import pytest
from utils import *

# A spill can put its own work in front of a request that wants the entry being spilled: in production a load waited
# 11.9 s for the spill of the very entry it asked for, then read those same bytes back off the disk. It shows in the
# log and in the time the request took, not in the response.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

N_BATCH = 32

# the writer parks this long after a spill's file is closed: it keeps a spill in flight long enough for a load to
# arrive while it is running, which is the state the request under test must not pay for
WRITE_DELAY_MS = 8000
REQUEST_BUDGET_S = 3.0

SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

# one entry each, ~1.2 MiB of state on this model (the recurrent dummy caps its slot at the 256-token training
# context, so these are near the longest prompt it takes): one fits a 2 MiB tier, two do not - which is what makes
# the second conversation's save evict the first, a request before the load that wants it back
PROMPT_A = SENTENCE * 13
PROMPT_B = "In a small village by the sea an old fisherman mended his nets every morning and told stories. " * 13
PROMPT_C = "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. " * 13

# the read-back of a spilled entry: proof the bytes came off the disk rather than out of the writer's job
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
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
    sp.cache_disk = 256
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
