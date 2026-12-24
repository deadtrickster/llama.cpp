import os
import re
import time

import pytest
from utils import *

# [l2-wear] the disk tier's cumulative write accounting: what the bytes are (a record's header, its non-row
# state, rows in a pack, checkpoint states, chunk rows) and what made the write happen (this turn, the idle
# walk, an eviction, a shutdown, a mirror). Two properties the operator tunes from: the figures are cumulative
# from process start and identical in the log line and in /metrics, and a record that was written and then
# superseded without a restore is counted as bytes that bought nothing.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# the test model's train context is 256 tokens, so the server caps n_ctx there and both prompts must fit
CTX = 256
WT_TOKENS = 32
N_BATCH = 32
# row groups on: the form production writes, and the only one a hybrid model has - its whole-state write-through
# has no state to copy (llama_state_seq_get_size_ext answers 0) and quietly does nothing
GROUP_TOKENS = 32
RAM_MIB = 64

PROMPT = (
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 10
)

# the same conversation one turn further: a prefix of it, longer, so the second record supersedes the first
PROMPT_LONGER = PROMPT + "Then it slept."

WEAR_LINE = re.compile(r"\[l2-wear\] (.*)")
WRITTEN = re.compile(r"written ([0-9.]+) MiB")


def make_server(cache_dir: str, log: str) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = CTX
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.server_metrics = True
    sp.log_path = log
    # the [l2-wear] line is printed once per update pass at this cadence: a test wants it as fast as it can be
    # written, production wants once a minute
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "1"}
    return sp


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


def wait_for(path: str, pred, timeout_s: float = 30.0) -> str:
    deadline = time.time() + timeout_s
    text = read_log(path)
    while not pred(text) and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)
    return text


def wear_bodies(text: str) -> list[str]:
    return [m.group(1) for m in (WEAR_LINE.search(l) for l in text.splitlines()) if m]


def wrote_something(text: str) -> bool:
    for body in wear_bodies(text):
        m = WRITTEN.search(body)
        if m and float(m.group(1)) > 0.0:
            return True
    return False


def metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"

    out = {}
    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def sum_kinds(m: dict) -> float:
    return sum(v for k, v in m.items() if k.startswith("llamacpp:cache_write_bytes_total"))


def sum_triggers(m: dict) -> float:
    return sum(v for k, v in m.items() if k.startswith("llamacpp:cache_write_trigger_bytes_total"))


def test_wear_counters_are_cumulative_and_agree(tmp_path):
    """The log line and /metrics carry the same cumulative figures, and the two axes agree with each other:
    every byte written has one kind and one trigger, so the two sums are equal and neither shrinks."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, PROMPT)
        complete(server, PROMPT_LONGER)

        # the [l2-wear] line is printed by the update loop, and the loop stops passing when there is nothing to
        # do: a longer request after the writes is what keeps it running while the figures are read
        complete(server, "A different conversation entirely, so that this one writes too.", n_predict=24)

        text = wait_for(log, wrote_something)

        bodies = wear_bodies(text)
        assert bodies, f"no [l2-wear] line with a non-zero total in the log:\n{text[-4000:]}"

        written = [float(WRITTEN.search(b).group(1)) for b in bodies if WRITTEN.search(b)]
        assert written and written[-1] > 0.0, f"the tier wrote nothing: {bodies[-1]}"
        assert written[-1] >= written[0], f"the figure went backwards: {written}"

        last = bodies[-1]
        assert "per-turn" in last and "evict" in last, last
        for kind in ("header", "main", "draft", "ckpt", "rows", "chunk rows", "tail"):
            assert kind in last, f"the line does not account for {kind}: {last}"

        m = metrics(server)
        assert sum_kinds(m) > 0, f"no bytes in /metrics: {m}"
        assert sum_kinds(m) == pytest.approx(sum_triggers(m), rel=1e-6), \
            f"the kind and trigger axes disagree: {sum_kinds(m)} vs {sum_triggers(m)}"
        assert m.get("llamacpp:cache_records_total", 0) > 0, m
        # the scrape is taken after the line was written, so it may only have grown: the tier never forgets bytes
        # it wrote, which is what makes a missed log line harmless
        assert sum_kinds(m) / (1024.0 * 1024.0) >= written[-1] - 0.05, \
            f"the line says {written[-1]} MiB, /metrics says less: {sum_kinds(m) / (1024.0 * 1024.0)}"

        # the checkpoint depth series is present even at zero: an operator tunes from it before it moves
        for depth in ('newest', 'second', 'third', 'deeper'):
            assert f'llamacpp:cache_checkpoint_uses_total{{depth="{depth}"}}' in m, m
    finally:
        server.stop()


def test_a_superseded_record_that_nobody_read_is_counted(tmp_path):
    """Write-through writes a record per boundary and the next one releases the last. Nothing restores these, so
    the tier wrote bytes that bought nothing - the figure the wear decisions are made from."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        complete(server, PROMPT)
        complete(server, PROMPT_LONGER)

        text = wait_for(log, lambda t: "releasing a superseded snapshot" in t)
        assert "releasing a superseded snapshot" in text, \
            f"no record was superseded, so the test cannot measure anything:\n{text[-4000:]}"

        # the erase line is where the never-read figure is counted, and it is written in the same pass
        text = wait_for(log, lambda t: "dropping the file of" in t)

        m = metrics(server)

        assert m.get("llamacpp:cache_records_total", 0) >= 2, m
        assert m.get("llamacpp:cache_records_never_read_total", 0) >= 1, \
            f"no record was counted as never read: {m}"
        assert m.get("llamacpp:cache_records_never_read_bytes_total", 0) > 0, m
    finally:
        server.stop()
