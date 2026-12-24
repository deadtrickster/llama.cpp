import os
import re
import struct
import time

import pytest
from utils import *

# The deepest state a conversation holds is the one at the end of its preamble, and a client that folds resumes
# from it: everything before the first user turn is re-sent unchanged. sushi hands that point from a dying record
# to the survivor; ours reaches the same result by naming a checkpoint state by (depth, hash of its bytes), so a
# fold writes one only if it does not already hold it. These hold that up - and the hash is only as good as the
# bytes being reproducible, which is what the last two tests pin down.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

SYS = "You are a careful assistant with a long and detailed set of instructions. " * 3
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
USER_A = "First question about the river. " + FOX * 4
USER_B = "A different question entirely, about a mountain path and the snow on it. " + FOX * 2
USER_C = "A third question, this one about a lighthouse and the keeper. " + FOX * 2

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")

# the writer's account of what reached the checkpoint store, and how big the store is behind it
CKPT_WRITE = re.compile(
    r"\+ (\d+) checkpoint state\(s\) named, (\d+) new, ([\d.]+) MiB written "
    r"\((\d+) pack\(s\), (\d+) group\(s\) \((\d+) referenced\), ([\d.]+) MiB of payloads\)")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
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
    sp.n_ctx = 2048
    # the dummy ships a 256-token training context and the server clamps n_ctx to it. Raise the model's own figure
    # so a conversation is several times its preamble, which is the shape production runs
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 32
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32        # a record per chunk, so what a conversation names is on disk by turn end
    sp.cache_group_tokens = 0
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def record_checkpoints(path: str) -> list[tuple[int, int, int, int]]:
    """The checkpoints a record carries, as (n_tokens, state_bytes, hash_hi, hash_lo) in header order. A named
    state lives in the checkpoint store under (depth, hash) and its bytes are not in the record; an unnamed one
    (hash 0) is carried inline. The hash is what says whether two records at one depth name the SAME state or two
    copies of it."""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        assert magic == 0x4C325350, f"{path}: not an L2 spill file"
        assert version in (4, 8, 9), f"{path}: spill version {version}"
        (header_bytes,) = struct.unpack("<Q", f.read(8))
        hdr = f.read(header_bytes)

    (packed_len,) = struct.unpack("<Q", hdr[:8])
    off = 8 + packed_len
    assert off + 4 <= len(hdr), f"{path}: header ends before the checkpoint count"
    (n_ckpt,) = struct.unpack("<I", hdr[off:off + 4])
    off += 4

    out = []
    for _ in range(n_ckpt):
        n_tokens, _id_task, _pos_min, _pos_max, state_bytes = struct.unpack("<qiiiq", hdr[off:off + 28])
        off += 28
        hash_hi = hash_lo = 0
        if version >= 8:
            (where,) = struct.unpack("<B", hdr[off:off + 1])
            assert where in (0, 1), f"{path}: checkpoint state location {where}"
            off += 1
            if where == 1:
                _pos, hash_hi, hash_lo = struct.unpack("<iQQ", hdr[off:off + 20])
                off += 20
        if state_bytes > 0 or hash_hi or hash_lo:
            out.append((int(n_tokens), int(state_bytes), int(hash_hi), int(hash_lo)))
    return out


def snapshot(cache_dir: str) -> dict[str, list[tuple[int, int, int, int]]]:
    """Every record in the cache, by file name, with its checkpoints."""
    return {name: record_checkpoints(os.path.join(cache_dir, name))
            for name in sorted(os.listdir(cache_dir)) if name.endswith(".spill")}


def run_lifetime(cache_dir: str, log: str, chats: list[list[dict]], before: dict, **kw) -> dict:
    """One server process over `cache_dir`, one chat per element. Returns the log, the reused length of each turn,
    the records this process wrote or changed since `before`, and what the checkpoint store gained."""
    sp = make_server(cache_dir, log, **kw)
    sp.start(timeout_seconds=180)
    try:
        used = []
        for messages in chats:
            res = sp.make_request("POST", "/v1/chat/completions",
                                  data={"messages": messages, "n_predict": 4, "cache_prompt": True})
            assert res.status_code == 200, res.body
            used.append(res.body["timings"]["cache_n"])
        time.sleep(0.5)
        text = open(log).read()
        after = snapshot(cache_dir)
    finally:
        sp.stop()

    writes = [m for m in CKPT_WRITE.findall(text)]
    new = {name: cps for name, cps in after.items() if before.get(name) != cps}

    return {"log": text, "cache_n": used, "records": after, "new": new, "writes": writes,
            "pinned": [int(m) for m in PINNED.findall(text)],
            "states": sum(int(m[1]) for m in writes),
            "mib": sum(float(m[2]) for m in writes),
            "store_mib": float(writes[-1][6]) if writes else 0.0,
            "store_groups": int(writes[-1][4]) if writes else 0}


def depth_of(out: dict) -> int:
    assert out["pinned"], f"no preamble checkpoint was pinned: {out['log'][-4000:]}"
    return out["pinned"][0]


def hashes_at(out: dict, depth: int, new_only: bool = True) -> set[int]:
    src = out["new"] if new_only else out["records"]
    return {h for cps in src.values() for d, _sz, _hi, h in cps if d == depth and h}


def describe(name: str, out: dict, depth: int) -> str:
    named = sorted({(d, h >> 32) for cps in out["new"].values() for d, _sz, _hi, h in cps if h})
    return (f"{name:>12}: reused {out['cache_n']}, states written {out['states']} ({out['mib']:.3f} MiB), "
            f"new hashes at {depth}: {sorted(hashes_at(out, depth)) or '-'}\n"
            f"              states named by what it wrote (depth, hash): {named or '-'}\n"
            f"              store: {out['store_mib']:.1f} MiB in {out['store_groups']} groups")


def test_a_fold_names_the_stored_preamble_state_rather_than_writing_a_copy(tmp_path):
    """One conversation, then the same preamble with everything after it replaced - once in the same process, twice
    in fresh ones over the same cache directory. A fold resumes at the state at the end of the preamble, so the one
    thing it must not do is put a second copy of that state in the store: the depth is the same, and a second copy
    would be a second state of the model's whole preamble size per compaction."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    first = run_lifetime(cache_dir, str(tmp_path / "a.log"),
                         [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_A}]], {})
    at = depth_of(first)

    same_proc = run_lifetime(cache_dir, str(tmp_path / "b.log"), [
        [{"role": "system", "content": SYS}, {"role": "user", "content": USER_B}]], first["records"])

    fold1 = run_lifetime(cache_dir, str(tmp_path / "c.log"),
                         [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_C}]],
                         same_proc["records"])
    fold2 = run_lifetime(cache_dir, str(tmp_path / "d.log"),
                         [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_A}]],
                         fold1["records"])

    print()
    for name, out in (("conversation", first), ("same process", same_proc), ("fold 1", fold1), ("fold 2", fold2)):
        print(describe(name, out, at))

    sizes = sorted({sz for cps in fold2["records"].values() for _d, sz, _hi, _lo in cps if sz > 0})
    print(f"preamble depth {at}; checkpoint state sizes seen in the records: {sizes}")

    assert at > 0, "the pinned preamble depth is 0"
    assert first["states"] >= 1, "precondition: the conversation wrote no checkpoint state at all"
    assert first["cache_n"][0] == 0, "precondition: the conversation did not start cold"
    for name, out in (("fold in the same process", same_proc), ("fold 1", fold1), ("fold 2", fold2)):
        assert out["cache_n"][0] >= at - 2, (
            f"precondition: {name} did not resume at the preamble state at {at}: {out['cache_n']}")

    # one state can only be stored twice under two hashes, since the hash of its bytes is part of its name
    stored = {h for cps in fold2["records"].values() for d, _sz, _hi, h in cps if d == at and h}
    assert len(stored) == 1, (
        f"the checkpoint store holds {len(stored)} copies of the preamble state at depth {at} "
        f"({sorted(stored)}) after the same preamble was folded three times")


def test_a_recomputed_preamble_state_is_the_same_state(tmp_path):
    """The other way a fold reaches its preamble: computing it again instead of resuming from the stored state, as
    a full re-prefill does. The records are removed so the second process has nowhere to resume from, and it runs
    the same preamble with a conversation of a different length after it. What is measured is the bytes: a state
    that comes out differently the second time is a second copy in the store at the same depth, whatever the store
    still happened to be holding."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    first = run_lifetime(cache_dir, str(tmp_path / "a.log"),
                         [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_A}]], {})
    at = depth_of(first)
    stored = set(hashes_at(first, at))
    assert stored, f"precondition: nothing named a state at the preamble depth {at}"

    for name in list(snapshot(cache_dir)):
        os.remove(os.path.join(cache_dir, name))

    # the same preamble, a conversation after it of a different length: the prefill chunks differently, so the
    # state at the preamble depth is computed by a different sequence of matmuls
    recompute = run_lifetime(cache_dir, str(tmp_path / "b.log"), [[
        {"role": "system", "content": SYS},
        {"role": "user", "content": USER_B + " And a long tail of extra words to move the chunk boundaries. " * 6},
    ]], {})

    print()
    print(describe("computed", first, at))
    print(describe("recomputed", recompute, at))
    again = set(hashes_at(recompute, at))
    print(f"preamble depth {at}: stored {sorted(stored)}, recomputed {sorted(again)}, "
          f"same bytes: {bool(again) and again == stored}")

    assert recompute["cache_n"][0] == 0, (
        f"precondition: the second process resumed ({recompute['cache_n']}) instead of computing the preamble")
    assert again, "precondition: the recomputed conversation named no state at the preamble depth"
    assert again == stored, (
        f"recomputing the same preamble produced a different state at depth {at}: stored {sorted(stored)}, "
        f"recomputed {sorted(again)} - the store would hold two copies of one preamble state")


def test_a_preamble_state_does_not_depend_on_the_chunking_that_made_it(tmp_path):
    """The same question with the chunk boundaries moved on purpose: one process prefills in batches of 32, the
    next in batches of 128, and both take the state at the end of the preamble. If the state were an artefact of
    the chunking it went through, the second process would write a second copy of it under a different hash."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    narrow = run_lifetime(cache_dir, str(tmp_path / "a.log"),
                          [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_A}]], {},
                          n_batch=32, n_ubatch=32)
    at = depth_of(narrow)
    stored = set(hashes_at(narrow, at))
    assert stored, f"precondition: nothing named a state at the preamble depth {at}"

    for name in list(snapshot(cache_dir)):
        os.remove(os.path.join(cache_dir, name))

    wide = run_lifetime(cache_dir, str(tmp_path / "b.log"),
                        [[{"role": "system", "content": SYS}, {"role": "user", "content": USER_A}]], {},
                        n_batch=128, n_ubatch=128)
    other = set(hashes_at(wide, at))

    print()
    print(describe("ubatch 32", narrow, at))
    print(describe("ubatch 128", wide, at))
    print(f"preamble depth {at}: {sorted(stored)} vs {sorted(other)}, same bytes: {other == stored}")

    assert other == stored, (
        f"the state at the preamble depth {at} depends on the chunking ({sorted(stored)} vs {sorted(other)}), so "
        f"a conversation that recomputes it writes a second copy of it")
