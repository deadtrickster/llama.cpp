"""A record's header names the row groups its rows live in, and the header is not checksummed: a file whose
group list names rows the store does not hold reads as a sound record and cannot install. What such an entry
must not do is win the match - the conversation is then prefilled after an eviction for room - and the records
under it must keep restoring."""
import glob
import os
import shutil
import re
import struct
import time

import pytest
from utils import *

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 9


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
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 2
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.cache_wt_tokens = GROUP_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def tokenize(cache_dir: str, log: str) -> list[int]:
    server = make_server(cache_dir, log)
    server.start()
    try:
        res = server.make_request("POST", "/tokenize", data={"content": PROMPT})
        assert res.status_code == 200, res.body
        return res.body["tokens"]
    finally:
        server.stop()


def write(cache_dir: str, log: str, ids: list[int]) -> dict:
    server = make_server(cache_dir, log)
    server.start()
    try:
        res = server.make_request("POST", "/completion",
                                  data={"prompt": ids, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        return res.body["timings"]
    finally:
        server.stop()


def records(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def first_group_hash_offset(hdr: bytes, version: int) -> int:
    """where the first group entry's hash_hi sits in the header: the walk is the writer's own layout"""
    off = 8 + struct.unpack("<Q", hdr[:8])[0]      # past magic+version, then the packed tokens
    (n_ckpt,) = struct.unpack("<I", hdr[off:off + 4])
    off += 4
    for _ in range(n_ckpt):
        off += 28                                  # n_tokens (i64), id_task, pos_min, pos_max, state size (u64)
        if version >= 8:
            off += 1 + (20 if hdr[off] == 1 else 0)
    off += 1                                       # the deep_reuse flag
    (n_groups,) = struct.unpack("<I", hdr[off:off + 4])
    assert n_groups > 0, "precondition: the record names no groups"
    off += 4
    return off + 8                                 # pos_lo, n_window


def name_rows_the_store_lacks(path: str) -> None:
    """flip one bit of the first group's hash: the record now names rows nothing holds, and its own bytes are
    untouched - the header carries no checksum"""
    with open(path, "r+b") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 record"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)
        at = first_group_hash_offset(hdr, version)
        f.seek(8 + 8 + at)
        (hash_hi,) = struct.unpack("<Q", f.read(8))
        f.seek(8 + 8 + at)
        f.write(struct.pack("<Q", hash_hi ^ 0x1))


def test_a_record_that_names_rows_the_store_lacks_is_not_a_match(tmp_path):
    """The header of a record names its rows and is not checksummed: a record naming rows the store does not
    hold cannot install, so the match must pass it by - otherwise the request evicts a resident for room, fails
    the install and prefills in full - and it must not release the deeper record that does read."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    ids = tokenize(cache_dir, str(tmp_path / "tok.log"))
    assert len(ids) >= 128, f"precondition: the prompt is too short: {len(ids)}"
    short, long_ = ids[:96], ids[:128]

    write(cache_dir, str(tmp_path / "short.log"), short)
    short_files = set(records(cache_dir))
    assert short_files, f"precondition: the short record is not on disk: {sorted(os.listdir(cache_dir))}"

    # the longer conversation, written in a directory of its own: its record is moved beside the short one, and
    # the crate it names stays behind - a record whose rows nothing holds
    other = str(tmp_path / "other")
    os.makedirs(other)
    write(other, str(tmp_path / "long.log"), long_)
    long_files = [p for p in records(other) if os.path.basename(p).split("-")[-2] == str(len(long_))]
    assert long_files, f"precondition: no record was written for the longer conversation: {sorted(os.listdir(other))}"

    moved = os.path.join(cache_dir, os.path.basename(long_files[0]))
    shutil.copy2(long_files[0], moved)
    name_rows_the_store_lacks(moved)

    log = str(tmp_path / "read.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        res = server.make_request("POST", "/completion",
                                  data={"prompt": long_, "n_predict": 1, "cache_prompt": True})
        assert res.status_code == 200, res.body
        timings = res.body["timings"]
        text = read_log(log)
    finally:
        server.stop()

    assert log_lines(text, "fewer group(s)"), \
        (f"precondition: the damaged record was not indexed at all: {log_lines(text, 'L2:')[-8:]}")
    assert timings["cache_n"] > 0, \
        (f"the record that cannot install won the match: the request prefilled {timings['prompt_n']} tokens and "
         f"the record under it did not restore. {log_lines(text, 'restored', 'L2:')[-8:]}")
    assert timings["cache_n"] < len(long_), \
        f"the damaged record was installed anyway: {timings}"


def read_log(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return ""


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]
