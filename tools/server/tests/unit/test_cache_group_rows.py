import base64
import glob
import os
import struct
import time
import zlib

import pytest
import requests

from utils import *

# An image's tokens share one position, so a window of positions holding an image held every one of its rows: groups
# of 241 MiB in production, where a text window is 7.5 MiB. A window now holds at most --cache-group-tokens rows per
# group, an image window in several groups, and the record that names them restores to the same logits.

PREAMBLE = ("You are a careful assistant. Read everything before answering and keep the answer short. " * 8).rstrip()
FILLER = "The lighthouse keeper counted the ships that passed the rocky shore each night and wrote them down. " * 30
GT = 32

JOURNAL_REC = struct.Struct("<IIiiQQQQQQ")
JOURNAL_MAGIC = 0x4C4A5043


def png(seed: int, w: int = 384, h: int = 384) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13 + seed) % 256, (x * y + seed * 5) % 256, (x + y * 3) % 256))
                                       for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


IMG = png(1)


def make_server(cache_dir: str, log: str, rows_cap: int | None = None, mtp: bool = False, **kw) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.spec_type = "draft-mtp" if mtp else "none"
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = GT
    sp.cache_wt_tokens = 0
    # no RAM tier: the record is the only copy a conversation that loses its seat keeps
    sp.cache_ram = 0
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if rows_cap is not None:
        sp.env["LLAMA_SERVER_L2_ROWS_CAP"] = str(rows_cap)
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def first_turn() -> list:
    return [{"role": "user", "content": [{"type": "text", "text": PREAMBLE},
                                         {"type": "image_url", "image_url": {"url": IMG}},
                                         {"type": "text", "text": "Describe the picture. " + FILLER}]}]


def second_turn(reply: str) -> list:
    return first_turn() + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And then?"}]


def chat(server: ServerProcess, messages: list, cache: bool = True) -> dict:
    res = requests.post(server.make_url("/v1/chat/completions"), timeout=300, json={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, "top_k": 1, "cache_prompt": cache,
        "logprobs": True, "top_logprobs": 5})
    assert res.status_code == 200, res.text
    return res.json()


def write(cache_dir: str, log: str, rows_cap: int | None = None, mtp: bool = False) -> str:
    """turn 1, then another conversation takes the only seat: the first one's record goes to the disk. Returns the
    reply of turn 1, which turn 2 carries"""
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, log, rows_cap, mtp)
    server.start()
    try:
        r1 = chat(server, first_turn())
        assert r1["timings"]["prompt_n"] > 300, r1["timings"]
        chat(server, [{"role": "user", "content": PREAMBLE + " Another topic entirely."}])
        time.sleep(0.5)
    finally:
        server.stop()
    return r1["choices"][0]["message"]["content"]


def restore(cache_dir: str, log: str, reply: str, rows_cap: int | None = None, mtp: bool = False) -> dict:
    server = make_server(cache_dir, log, rows_cap, mtp)
    server.start()
    try:
        r2 = chat(server, second_turn(reply))
    finally:
        server.stop()
    assert r2["timings"]["cache_n"] > 300, f"turn 2 did not come back from the disk: {r2['timings']}"
    return r2


def cold(tmp_path, reply: str) -> dict:
    d = str(tmp_path / "cold")
    os.makedirs(d, exist_ok=True)
    server = make_server(d, str(tmp_path / "cold.log"), cache_tier_disk_mib=None, slot_save_path=None)
    server.start()
    try:
        return chat(server, second_turn(reply), cache=False)
    finally:
        server.stop()


def journal_groups(cache_dir: str) -> list:
    """(pos_lo, n_window, bytes) of every group the packs hold, target and draft alike"""
    out = []
    for path in glob.glob(os.path.join(cache_dir, "pkp-*.log")):
        data = open(path, "rb").read()
        for off in range(0, len(data) - JOURNAL_REC.size + 1, JOURNAL_REC.size):
            magic, typ, pos_lo, n_window, _m, _hi, _lo, _off, size, _crc = JOURNAL_REC.unpack_from(data, off)
            if magic == JOURNAL_MAGIC and typ == 1:
                out.append((pos_lo, n_window, size))
    return out


def record_lists(cache_dir: str) -> list:
    """(version, target ids, draft ids) of every record, each id as (pos_lo, n_window, hash_hi, hash_lo)"""
    out = []
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        with open(path, "rb") as f:
            magic, version = struct.unpack("<II", f.read(8))
            assert magic == 0x4C325350
            (header_bytes,) = struct.unpack("<Q", f.read(8))
            hdr = f.read(header_bytes)
        if version < 9:
            continue
        off = 8 + struct.unpack_from("<Q", hdr, 0)[0]
        (n_ckpt,) = struct.unpack_from("<I", hdr, off)
        off += 4
        for _ in range(n_ckpt):
            off += 8 + 4 + 4 + 4 + 8
            named = hdr[off]
            off += 1 + (20 if named == 1 else 0)
        off += 1  # deep_reuse
        lists = []
        for _ in range(2):
            (n,) = struct.unpack_from("<I", hdr, off)
            off += 4
            ids = [struct.unpack_from("<iiQQ", hdr, off + 24 * i) for i in range(n)]
            off += 24 * n
            lists.append(ids)
        assert off == len(hdr), f"{path}: the header walk ended at {off} of {len(hdr)}"
        out.append((version, lists[0], lists[1]))
    return out


def split_windows(ids: list) -> set:
    seen, split = set(), set()
    for pos_lo, _n, _hi, _lo in ids:
        (split if pos_lo in seen else seen).add(pos_lo)
    return split


def sizes(cache_dir: str, image: set | None = None) -> tuple[int, int]:
    """the largest group, and the largest group of a text window. The image's window is the one a record splits,
    or, written whole, the one with the largest group"""
    groups = journal_groups(cache_dir)
    assert groups, "no group reached the packs"
    if image is None:
        image = set()
        for _v, tgt, _dft in record_lists(cache_dir):
            image |= split_windows(tgt)
    if not image:
        image = {max(groups, key=lambda g: g[2])[0]}
    text = [size for pos_lo, _n, size in groups if pos_lo not in image]
    return max(size for _p, _n, size in groups), max(text)


@pytest.mark.parametrize("mtp", [False, True])
def test_an_image_window_is_written_in_groups_of_at_most_a_window_of_rows(tmp_path, mtp):
    cache = str(tmp_path / "rows")
    write(cache, str(tmp_path / "w.log"), mtp=mtp)

    recs = record_lists(cache)
    assert recs, "no record was written"
    version, tgt, dft = max(recs, key=lambda r: len(r[1]))
    assert split_windows(tgt), f"no window of the record is in more than one group: {tgt}"
    assert version == 12, f"a record with a split window is version {version}, not 12"
    if mtp:
        assert [i[0] for i in dft] == [i[0] for i in tgt], f"the draft list is not id for id with the target's: {dft} {tgt}"
    else:
        assert not dft

    largest, text = sizes(cache)
    assert largest <= text, f"a group of {largest} bytes is larger than a text window's {text}"


def test_with_the_cap_off_the_image_window_is_one_oversized_group(tmp_path):
    """the check above can fail: written whole, the image window's group is several text windows large"""
    cache = str(tmp_path / "whole")
    write(cache, str(tmp_path / "w.log"), rows_cap=0)

    for version, tgt, _dft in record_lists(cache):
        assert not split_windows(tgt)
        assert version < 12, version

    largest, text = sizes(cache)
    assert largest > 3 * text, f"the image window's group is {largest} bytes, a text window's {text}"


@pytest.mark.parametrize("mtp", [False, True])
def test_a_split_record_restores_to_the_logits_of_a_whole_one(tmp_path, mtp):
    split_dir = str(tmp_path / "split")
    whole_dir = str(tmp_path / "whole")

    reply = write(split_dir, str(tmp_path / "ws.log"), mtp=mtp)
    reply_w = write(whole_dir, str(tmp_path / "ww.log"), rows_cap=0, mtp=mtp)
    assert reply == reply_w

    a = restore(split_dir, str(tmp_path / "rs.log"), reply, mtp=mtp)
    b = restore(whole_dir, str(tmp_path / "rw.log"), reply, rows_cap=0, mtp=mtp)
    ref = cold(tmp_path, reply)

    for log in ("rs.log", "rw.log"):
        assert "cannot restore the draft" not in open(tmp_path / log).read(), f"{log}: the draft's rows did not install"
    assert a["timings"]["cache_n"] == b["timings"]["cache_n"], (a["timings"], b["timings"])
    assert a["choices"][0]["logprobs"] == b["choices"][0]["logprobs"], "split and whole restores differ in their logits"
    assert a["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (a, ref)


def test_a_record_written_whole_restores_on_a_build_that_splits(tmp_path):
    """the record of a build before v12: one group for the image window, read by this one"""
    cache = str(tmp_path / "old")
    reply = write(cache, str(tmp_path / "w.log"), rows_cap=0)
    assert all(v < 12 for v, _t, _d in record_lists(cache))

    a = restore(cache, str(tmp_path / "r.log"), reply)
    ref = cold(tmp_path, reply)

    assert a["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (a, ref)
