"""--cache-tier-state-dtype: the dtype a stored state's recurrent half is kept in.

A hybrid model's recurrent state is f32 in memory and it is most of what its records write (production darwin-0:
checkpoint states 39% + per-record partial states 32% of the disk tier's bytes, rows 26%). bf16 halves exactly that
stream and f8_e4m3 quarters it (one absmax float scale in front of each row); the attention rows are left alone.
Every state blob names its own dtype per section, so a record written in any of them restores under any setting -
the flag only decides what a write produces - and a record whose state is narrow carries a version of its own (v10
for bf16, v11 for f8) so an older build leaves it alone instead of failing the restore.
"""

import glob
import os
import re
import struct
import time

import pytest
from utils import *

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 12

# the record's completion line: the state sections of the record it just wrote
WROTE = re.compile(r"L2: (?:wrote through|spilled|mirrored)\s+(\d+) tokens \(([0-9.]+) MiB: main ([0-9.]+), "
                   r"draft ([0-9.]+), checkpoints ([0-9.]+) in (\d+)")
# a restore: the record's length, and the non-row state it installed
RESTORED = re.compile(r"L2: restored\s+(\d+) tokens \(([0-9.]+) MiB\)")
INSTALLED = re.compile(r"plus ([0-9.]+) MiB of non-row state")
# the checkpoint states a record carries, one size each: "record depths:[n=19, 177212 B] [n=21, 177212 B]"
CKPT_SIZES = re.compile(r"\[n=(\d+), (\d+) B\]")

RECORD_VERSION_F32      = 9
RECORD_VERSION_STATE16  = 10
RECORD_VERSION_F8       = 11


def make_server(cache_dir: str, log: str, dtype: str | None) -> ServerProcess:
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
    sp.n_ctx = 1024
    sp.override_kv = "qwen4exp.context_length=int:1024"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.slot_save_path = cache_dir
    sp.cache_ram = 8
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = 32
    sp.cache_wt_tokens = 0        # no write-through: the record is written when the reply ends
    sp.cache_state_dtype = dtype
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def complete(server: ServerProcess, prompt: str) -> str:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": 8, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body["content"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def spill_files(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def wait_for_records(cache_dir: str, timeout_s: float = 10.0) -> list[str]:
    """a shutdown's record lands as the process goes: wait for the file rather than race it"""
    deadline = time.time() + timeout_s
    files = spill_files(cache_dir)
    while not files and time.time() < deadline:
        time.sleep(0.1)
        files = spill_files(cache_dir)
    return files


def record_version(path: str) -> int:
    """the version a record was written with: the second u32 of its header"""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
    assert magic == 0x4C325350, f"{path} is not a record"
    return version


def write_conversation(cache_dir: str, log: str, dtype: str | None) -> str:
    """one lifetime: a conversation, written down when its reply ends and flushed at shutdown"""
    server = make_server(cache_dir, log, dtype)
    server.start()
    try:
        content = complete(server, PROMPT)
    finally:
        server.stop()
    return content


def restore_conversation(cache_dir: str, log: str, dtype: str | None) -> tuple[str, str]:
    """one lifetime over a directory that already holds a record of this conversation"""
    server = make_server(cache_dir, log, dtype)
    server.start()
    try:
        content = complete(server, PROMPT)
        time.sleep(0.5)   # the restore line is written by the seat's launch, before the reply
    finally:
        server.stop()
    return content, read_log(log)


def state_of(log_text: str) -> tuple[int, float, float]:
    """(tokens, total MiB, main MiB) of the last record the log says landed"""
    hits = WROTE.findall(log_text)
    assert hits, "no record line in the log"
    tokens, total, main = hits[-1][0], hits[-1][1], hits[-1][2]
    return int(tokens), float(total), float(main)


def test_the_record_says_which_dtype_its_state_carries(tmp_path):
    """v9 holds an f32 state, v10 a bf16 one and v11 an f8 one: an older build meets the version and leaves the file
    alone rather than failing a restore half way through it"""
    for dtype, want in (("f32", RECORD_VERSION_F32), ("bf16", RECORD_VERSION_STATE16),
                        ("f8", RECORD_VERSION_F8)):
        cache_dir = str(tmp_path / f"cache-{dtype}")
        os.makedirs(cache_dir)
        log = str(tmp_path / f"{dtype}.log")

        write_conversation(cache_dir, log, dtype)

        files = wait_for_records(cache_dir)
        assert files, f"the {dtype} session wrote no record:\n{read_log(log)[-2000:]}"
        for path in files:
            assert record_version(path) == want, f"{path} is v{record_version(path)}, wanted v{want}"


def test_a_bf16_state_halves_the_record_and_restores_it(tmp_path):
    """the same conversation written f32 and bf16: the state sections are the difference, the restored one answers
    the same tokens, and the checkpoint states it carries are the same depths at about half the bytes"""
    out = {}

    for dtype in ("f32", "bf16"):
        cache_dir = str(tmp_path / f"cache-{dtype}")
        os.makedirs(cache_dir)
        wlog = str(tmp_path / f"{dtype}-write.log")

        content = write_conversation(cache_dir, wlog, dtype)
        files = wait_for_records(cache_dir)
        assert files, f"the {dtype} session wrote no record:\n{read_log(wlog)[-2000:]}"

        tokens, total_mib, main_mib = state_of(read_log(wlog))

        rlog = str(tmp_path / f"{dtype}-read.log")
        restored_content, rtext = restore_conversation(cache_dir, rlog, dtype)

        assert RESTORED.search(rtext), (f"a {dtype} record did not restore:\n"
                                        + "\n".join(line for line in rtext.splitlines() if "L2:" in line)[-2000:])

        sizes = [int(n) for _, n in CKPT_SIZES.findall(rtext)]
        assert sizes, "the restore named no checkpoint state sizes"

        out[dtype] = {
            "tokens":       tokens,
            "total_mib":    total_mib,
            "main_mib":     main_mib,
            "file_bytes":   sum(os.path.getsize(p) for p in files),
            "ckpt_bytes":   max(sizes),
            "content":      restored_content,
            "processed":    int(RESTORED.search(rtext).group(1)),
        }

    f32, bf16 = out["f32"], out["bf16"]

    assert f32["tokens"] == bf16["tokens"], f"the two sessions wrote different conversations: {out}"

    # the state is most of a record's bytes for a hybrid at this scale, so the whole file must shrink too
    assert bf16["main_mib"] < f32["main_mib"] * 0.85, f"the bf16 main section did not shrink: {out}"
    assert bf16["file_bytes"] < f32["file_bytes"] * 0.9, f"the bf16 record is not smaller: {out}"

    # a checkpoint state is the same state at half the dtype: the rest of its bytes (cell metadata, section
    # framing) do not narrow, so the bound is loose but it must be well clear of 1.0
    assert bf16["ckpt_bytes"] < f32["ckpt_bytes"] * 0.8, f"the bf16 checkpoint state did not halve: {out}"

    # the widened state is the state: the same conversation, the same greedy continuation
    assert bf16["content"] == f32["content"], f"the bf16 restore answered differently: {out}"


def test_an_f32_record_still_restores_under_bf16(tmp_path):
    """old f32 records must keep loading: the reader takes the dtype from the state's own type tags, so the flag a
    record was written under does not have to be the flag it is read under"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    wrote = write_conversation(cache_dir, str(tmp_path / "write.log"), "f32")
    files = wait_for_records(cache_dir)
    assert files, "the f32 session wrote no record"
    assert record_version(files[0]) == RECORD_VERSION_F32

    content, text = restore_conversation(cache_dir, str(tmp_path / "read.log"), "bf16")

    assert RESTORED.search(text), "an f32 record did not restore under --cache-tier-state-dtype bf16:\n" + \
        "\n".join(line for line in text.splitlines() if "L2:" in line)[-2000:]
    assert content == wrote, "the conversation came back as different tokens"


def test_a_bf16_record_still_restores_under_f32(tmp_path):
    """and the other way: rolling the flag back does not cost the conversations already on disk"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    wrote = write_conversation(cache_dir, str(tmp_path / "write.log"), "bf16")
    files = wait_for_records(cache_dir)
    assert files, "the bf16 session wrote no record"
    assert record_version(files[0]) == RECORD_VERSION_STATE16

    content, text = restore_conversation(cache_dir, str(tmp_path / "read.log"), "f32")

    assert RESTORED.search(text), "a bf16 record did not restore under --cache-tier-state-dtype f32:\n" + \
        "\n".join(line for line in text.splitlines() if "L2:" in line)[-2000:]
    assert content == wrote, "the conversation came back as different tokens"


def test_an_f8_state_quarters_the_stream_and_comes_back(tmp_path):
    """the same conversation written f32 and f8: each row of the recurrent half is one absmax scale and one byte per
    element, so the state sections come out at about a quarter - and the widened state restores the conversation"""
    out = {}

    for dtype in ("f32", "f8"):
        cache_dir = str(tmp_path / f"cache-{dtype}")
        os.makedirs(cache_dir)
        wlog = str(tmp_path / f"{dtype}-write.log")

        write_conversation(cache_dir, wlog, dtype)
        files = wait_for_records(cache_dir)
        assert files, f"the {dtype} session wrote no record:\n{read_log(wlog)[-2000:]}"

        tokens, total_mib, main_mib = state_of(read_log(wlog))

        rlog = str(tmp_path / f"{dtype}-read.log")
        restored_content, rtext = restore_conversation(cache_dir, rlog, dtype)

        assert RESTORED.search(rtext), (f"a {dtype} record did not restore:\n"
                                        + "\n".join(line for line in rtext.splitlines() if "L2:" in line)[-2000:])

        sizes = [int(n) for _, n in CKPT_SIZES.findall(rtext)]
        assert sizes, "the restore named no checkpoint state sizes"

        out[dtype] = {
            "tokens":     tokens,
            "main_mib":   main_mib,
            "file_bytes": sum(os.path.getsize(p) for p in files),
            "ckpt_bytes": max(sizes),
            "content":    restored_content,
            "processed":  int(RESTORED.search(rtext).group(1)),
        }

    f32, f8 = out["f32"], out["f8"]

    assert f32["tokens"] == f8["tokens"], f"the two sessions wrote different conversations: {out}"
    assert f8["processed"] == f32["processed"], f"the f8 restore covered a different depth: {out}"

    # a quarter of the r, s and PLE rows plus the scale byte of each row and the framing, which does not narrow
    assert f8["main_mib"] < f32["main_mib"] * 0.45, f"the f8 main section did not quarter: {out}"
    assert f8["ckpt_bytes"] < f32["ckpt_bytes"] * 0.45, f"the f8 checkpoint state did not quarter: {out}"


def test_an_f32_record_still_restores_under_f8(tmp_path):
    """a record whose sections are tagged f32 is read as f32 whatever this build would have written: the flag is a
    write-time choice, so turning it on does not cost the records already on disk"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    wrote = write_conversation(cache_dir, str(tmp_path / "write.log"), "f32")
    files = wait_for_records(cache_dir)
    assert files, "the f32 session wrote no record"
    assert record_version(files[0]) == RECORD_VERSION_F32

    content, text = restore_conversation(cache_dir, str(tmp_path / "read.log"), "f8")

    assert RESTORED.search(text), "an f32 record did not restore under --cache-tier-state-dtype f8:\n" + \
        "\n".join(line for line in text.splitlines() if "L2:" in line)[-2000:]
    assert content == wrote, "an f32 state read under the f8 flag answered differently"


def test_an_f8_record_restores_under_either_flag(tmp_path):
    """the read side takes the dtype from the section's tag, so an f8 record installs the same widened floats under
    either flag. That is the equality this can assert exactly: the quantization error is the same in both readers,
    so the two lifetimes have to agree token for token even where the f32 one need not"""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    write_conversation(cache_dir, str(tmp_path / "write.log"), "f8")
    files = wait_for_records(cache_dir)
    assert files, "the f8 session wrote no record"
    assert record_version(files[0]) == RECORD_VERSION_F8

    under_f8, text_f8 = restore_conversation(cache_dir, str(tmp_path / "read-f8.log"), "f8")
    under_f32, text_f32 = restore_conversation(cache_dir, str(tmp_path / "read-f32.log"), "f32")

    for label, text in (("f8", text_f8), ("f32", text_f32)):
        assert RESTORED.search(text), f"an f8 record did not restore under {label}:\n" + \
            "\n".join(line for line in text.splitlines() if "L2:" in line)[-2000:]

    assert under_f8 == under_f32, "an f8 record read under the two flags gave different answers"
