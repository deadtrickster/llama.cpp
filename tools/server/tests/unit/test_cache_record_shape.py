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
    sp.cache_disk = 256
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


def settle(server: ServerProcess, log: str, done, seconds: float = 15.0) -> str:
    """the writer lands a record after the response, and the server only applies a write's result while a
    request runs: keep the loop turning with one-token turns until `done(text)` holds, and return the text"""
    deadline = time.time() + seconds
    text = read_log(log)
    while not done(text) and time.time() < deadline:
        complete(server, "tick", n_predict=1)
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
