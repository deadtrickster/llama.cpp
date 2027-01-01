import base64
import glob
import os
import struct
import time
import zlib

import pytest
import requests

from utils import *

from test_ingest_mtmd import IMAGE, SYSTEM, _delta_body, _post

# [media-embd] a delta turn keeps the prefix of the previous turn, and that prefix may hold an image. The record
# keeps the chunk as metadata only - no pixels, no file - so a prefill that reaches it has nothing to encode. The
# vision tower's rows for each image are kept on disk beside the cache tier, keyed by the image's bytes under the
# projector that made them, and written the first time the image is encoded: a later prompt that needs the image
# decodes those rows and the tower runs once per image ever. Below the depth a tier restores the chunk is in the
# KV and nothing is encoded at all.

SESSION = "mtmd-delta-media"

# an image of its own per test run: the store is keyed by the image's bytes, so a second test's image is a second
# entry and its own eviction
def _png(seed: int, w: int = 32, h: int = 32) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes([(seed * 37) % 256, (seed * 11) % 256, (seed * 53) % 256]) * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def image_of(seed: int) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(seed)).decode()


def _server(cache_dir: str | None = None, reply_end: str | None = None, groups: bool = False,
            embd_mib: int = 64):
    s = ServerPreset.tinygemma3()
    s.offline = False
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_predict = 1
    s.n_threads = 4
    s.jinja = True
    # the delta render starts at a window of the history: gemma's template refuses one that opens on an assistant
    s.chat_template_file = "../../../models/templates/Qwen4-35B-A3B.jinja"
    s.extra_args = ["--delta-turns"]
    s.server_metrics = True
    s.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_INGEST": "1", "LLAMA_DELTA_VERIFY": "1",
             "LLAMA_SERVER_TOKEN_CACHE_MIB": "64",
             # production: finals are not held for their record, the crash window is open
             "LLAMA_ARG_DELTA_DURABLE_MS": "0",
             "LLAMA_ARG_MEDIA_EMBD_MIB": str(embd_mib)}
    if cache_dir is not None:
        s.slot_save_path = cache_dir
        s.cache_tier_disk_mib = 256
    if reply_end is not None:
        s.cache_write_at_reply_end = reply_end
    if groups:
        s.cache_wt_tokens = 256
        s.cache_group_tokens = 256
    return s


def _draft_server(cache_dir: str | None = None, reply_end: str | None = None, groups: bool = False,
                  embd_mib: int = 64):
    s = ServerPreset.small_test()
    s.n_gpu_layer = 0
    s.n_slots = 1
    s.n_ctx = 4096
    s.n_batch = 2048
    s.n_ubatch = 512
    s.n_predict = 24
    s.n_threads = 2
    s.temperature = 0.0
    s.seed = 42
    s.server_metrics = True
    s.spec_type = "draft-mtp"
    s.spec_draft_n_max = 3
    s.extra_args = ["--delta-turns"]
    s.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_INGEST": "1", "LLAMA_DELTA_VERIFY": "1",
             "LLAMA_SERVER_TOKEN_CACHE_MIB": "64",
             "LLAMA_ARG_DELTA_DURABLE_MS": "0",
             "LLAMA_ARG_MEDIA_EMBD_MIB": str(embd_mib)}
    if cache_dir is not None:
        s.slot_save_path = cache_dir
        s.cache_tier_disk_mib = 256
    if reply_end is not None:
        s.cache_write_at_reply_end = reply_end
    if groups:
        s.cache_wt_tokens = 256
        s.cache_group_tokens = 256
    return s


def text_history() -> list:
    return [SYSTEM, {"role": "user", "content": "Name three rivers."}]


def image_history(seed: int) -> list:
    """the image in the history, the last message text: a record's seam is the end of the prompt, which the server
    reads as text"""
    return text_history() + [
        {"role": "assistant", "content": "Nile, Amazon, Danube."},
        {"role": "user", "content": [{"type": "text", "text": "What colour is this?"},
                                     {"type": "image_url", "image_url": {"url": image_of(seed)}}]},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "And the sky?"},
    ]


def draft_text_history() -> list:
    """small-test's template takes no system turn: a long user turn makes the group write land before the image"""
    return [{"role": "user", "content": "Rivers run to the sea and the sea is never full. " * 40 + "Name three rivers."}]


def draft_image_history(seed: int) -> list:
    return draft_text_history() + [
        {"role": "assistant", "content": "Nile, Amazon, Danube."},
        {"role": "user", "content": [{"type": "text", "text": "What colour is this?"},
                                     {"type": "image_url", "image_url": {"url": image_of(seed)}}]},
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": "And the sky?"},
    ]


def two_image_history(seed1: int, seed2: int) -> list:
    """the first image is in the state a restart restores; the second is past it"""
    return image_history(seed1) + [
        {"role": "assistant", "content": "Blue."},
        {"role": "user", "content": [{"type": "text", "text": "What colour is this?"},
                                     {"type": "image_url", "image_url": {"url": image_of(seed2)}}]},
        {"role": "assistant", "content": "Red."},
        {"role": "user", "content": "And the sea?"},
    ]


def ending_image_history(seed: int, with_text: bool = False) -> list:
    """the last message carries the image: the prompt ends in its media chunk (a visual session's screenshot)"""
    content = [{"type": "image_url", "image_url": {"url": image_of(seed)}}]
    if with_text:
        content.insert(0, {"type": "text", "text": "What colour is this?"})
    return text_history() + [
        {"role": "assistant", "content": "Nile, Amazon, Danube."},
        {"role": "user", "content": content},
    ]


TAIL = [{"role": "assistant", "content": "Red."}, {"role": "user", "content": "And the sea?"}]


def metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, res.body
    out = {}
    for line in res.body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.rpartition(" ")
        out[name.replace("llamacpp:", "")] = float(value)
    return out


def stubs(cache_dir: str) -> list:
    return sorted(glob.glob(os.path.join(cache_dir, "dls-*.bin")))


def kill(srv: ServerProcess) -> None:
    srv.process.kill()
    srv.process.wait()


def test_a_delta_on_an_image_history_runs_and_never_encodes_the_image_again(tmp_path):
    """the state is on the seat, past the image: the tail is all the prefill does, and the tower ran once"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache)
    s.start(timeout_seconds=300)
    try:
        b1, h1 = _delta_body(image_history(1))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], st1
        m1 = metrics(s)
        assert m1["media_tower_runs_total"] == 1, m1
        assert m1["media_embd_puts_total"] == 1, m1

        b2, _ = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        assert r2.headers["x-llama-delta-hit"] in ("seat", "ram"), r2.headers
        m2 = metrics(s)
        assert m2["media_tower_runs_total"] == 1, f"the tower ran again for an image it had: {m2}"
    finally:
        s.stop()


def test_a_delta_after_a_restart_decodes_the_rows_the_tower_made(tmp_path):
    """the box restarts, the delta resolves from the stub, and the state the disk holds stops before the image: the
    gap is prefilled from the rows the tower stored, not by running it again"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        # turn 1 is text only: its write-through record on the disk stops at a group boundary, before the image
        b1, _ = _delta_body(text_history())
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        # turn 2 adds the image: the tower runs, the rows are stored. A media record is cut at its tip only and the
        # reply-end write is off, so this state never reaches the disk
        b2, h2 = _delta_body(image_history(2))
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_puts_total"] == 1, m
        # PRECONDITION: the id's stub is on the disk and its image's rows are too
        assert stubs(cache), f"no stub for the image turn: {os.listdir(cache)}"
        assert m["media_embd_entries"] == 1, m
    finally:
        kill(s)

    s = _server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        b3, _ = _delta_body(TAIL, previous_response_id=st2["response_id"], conversation_hash=h2)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text[:400]
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, f"the tower ran for an image whose rows were on the disk: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the stored rows were not decoded: {m}"
    finally:
        s.stop()


def test_an_eviction_between_admission_and_prefill_keeps_the_pinned_rows(tmp_path):
    """the rows a delta will prefill from are pinned at admission: an eviction that runs between the lookup and the
    prefill skips them, the turn answers 200 and the tower does not run again"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        b1, _ = _delta_body(text_history())
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        b2, h2 = _delta_body(image_history(51))
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_puts_total"] == 1, m
        assert m["media_embd_entries"] == 1, m
    finally:
        kill(s)

    s = _server(cache, reply_end="off", groups=True)
    s.env["LLAMA_SERVER_TEST_EMBD_EVICT_ADMIT"] = "1"
    s.start(timeout_seconds=300)
    try:
        b3, _ = _delta_body(TAIL, previous_response_id=st2["response_id"], conversation_hash=h2)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text[:400]
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, f"the tower ran for an image whose pinned rows were held: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the pinned rows were not decoded: {m}"
        assert m["media_embd_pins_total"] >= 1, f"the admission did not pin the rows: {m}"
        assert m["media_embd_pin_skips_total"] >= 1, f"the test eviction did not meet the pin: {m}"
        assert m["media_embd_evicted_total"] == 0, f"the pinned rows were evicted: {m}"
    finally:
        s.stop()


def test_a_lost_chunk_below_the_restore_does_not_leave_the_chunks_past_it_unpinned(tmp_path):
    """the first image is below the restored depth and has no rows or bytes; the second is past it and has rows.
    Admission must pin the second even though the first has no supply, or the eviction takes its rows"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="on", embd_mib=0)
    s.start(timeout_seconds=300)
    try:
        b1, _ = _delta_body(image_history(61))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_entries"] == 0, m
    finally:
        s.stop()

    s = _server(cache, reply_end="off", embd_mib=1)
    s.start(timeout_seconds=300)
    try:
        b2, h2 = _delta_body(two_image_history(61, 62))
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1, f"only the second image should be encoded: {m}"
        assert m["media_embd_entries"] == 1, f"only the second image's rows should be stored: {m}"
        assert m["media_embd_evicted_total"] == 0, f"the second image's rows were evicted: {m}"
        assert stubs(cache), f"no stub for the two-image turn: {os.listdir(cache)}"
    finally:
        kill(s)

    s = _server(cache, reply_end="off", embd_mib=1)
    s.env["LLAMA_SERVER_TEST_EMBD_EVICT_ADMIT"] = "1"
    s.start(timeout_seconds=300)
    try:
        tail = [{"role": "assistant", "content": "Red."}, {"role": "user", "content": "And the mountains?"}]
        b3, _ = _delta_body(tail, previous_response_id=st2["response_id"], conversation_hash=h2)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text[:400]
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, f"the tower ran for the second image whose pinned rows were held: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the second image's pinned rows were not decoded: {m}"
        assert m["media_embd_pins_total"] >= 1, f"the admission did not pin the second image: {m}"
        assert m["media_embd_pin_skips_total"] >= 1, f"the test eviction did not meet the pin: {m}"
        assert m["media_embd_evicted_total"] == 0, f"the pinned rows were evicted: {m}"
    finally:
        s.stop()


def test_a_delta_with_a_draft_decodes_the_stored_rows_like_the_bytes_path(tmp_path):
    """stored rows beside an MTP draft: no tower run, no bytes, the draft mirrors the same rows, and the greedy
    tokens match the bytes path"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _draft_server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        b1, _ = _delta_body(draft_text_history())
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        b2, h2 = _delta_body(draft_image_history(71))
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_entries"] == 1, m
        assert stubs(cache), f"no stub for the image turn: {os.listdir(cache)}"
    finally:
        kill(s)

    s = _draft_server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        b3, _ = _delta_body(TAIL, previous_response_id=st2["response_id"], conversation_hash=h2,
                            max_tokens=24, logprobs=True, top_logprobs=1)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text[:400]
        stored = [t["token"] for t in r3.json()["choices"][0]["logprobs"]["content"]]
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, f"the tower ran for stored rows: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the stored rows were not decoded: {m}"
        assert m["spec_decode_num_draft_tokens_total"] > 0 and m["spec_decode_num_accepted_tokens_total"] > 0, m
    finally:
        s.stop()

    bytes_cache = str(tmp_path / "bytes")
    os.makedirs(bytes_cache)
    s = _draft_server(bytes_cache, reply_end="off", groups=True, embd_mib=0)
    s.start(timeout_seconds=300)
    try:
        b4, _ = _delta_body(draft_image_history(71) + TAIL, max_tokens=24, logprobs=True, top_logprobs=1)
        r4 = _post(s, b4, "mtmd-delta-bytes")
        assert r4.status_code == 200, r4.text[:400]
        bytes_tokens = [t["token"] for t in r4.json()["choices"][0]["logprobs"]["content"]]
        m = metrics(s)
        assert m["spec_decode_num_draft_tokens_total"] > 0 and m["spec_decode_num_accepted_tokens_total"] > 0, m
    finally:
        s.stop()

    assert stored == bytes_tokens, f"the stored rows changed the greedy tokens: {stored} != {bytes_tokens}"


def test_rows_are_evicted_with_the_stub_that_names_them(tmp_path):
    """the store is capped: a further image's rows push the first's out, and the stub that named them goes with them"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    # 1 MiB holds a handful of these images' rows (135 KiB an entry): eight of them fill it and the oldest goes
    s = _server(cache, embd_mib=1)
    s.start(timeout_seconds=300)
    try:
        first = None
        for seed in range(3, 11):
            b, _ = _delta_body(image_history(seed))
            r = _post(s, b, SESSION)
            assert r.status_code == 200, r.text
            if first is None:
                first = stubs(cache)
            m = metrics(s)
            if m["media_embd_evicted_total"] >= 1:
                break
        assert first, f"no stub on the disk: {os.listdir(cache)}"
        m = metrics(s)
        assert m["media_embd_evicted_total"] >= 1, f"the cap took nothing: {m}"
        assert m["media_embd_evicted_records_total"] >= 1, f"no record was evicted with the rows it named: {m}"
        now = stubs(cache)
        assert set(now) != set(first), f"the stub that named the evicted rows is still there: {now}"
    finally:
        s.stop()


def test_a_turn_ending_with_an_image_is_recorded_and_the_next_delta_hits(tmp_path):
    """a turn whose last message is the screenshot is recorded; a text delta and a delta ending in another image hit"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache)
    s.start(timeout_seconds=300)
    try:
        b1, h1 = _delta_body(ending_image_history(11))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], f"no record for a turn ending with an image: {st1}"
        m1 = metrics(s)
        assert m1["media_tower_runs_total"] == 1 and m1["media_embd_puts_total"] == 1, m1
        assert stubs(cache), f"no stub for the image turn: {os.listdir(cache)}"

        b2, h2 = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        assert r2.headers["x-llama-delta-hit"] in ("seat", "ram"), r2.headers
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m2 = metrics(s)
        assert m2["media_tower_runs_total"] == 1, f"the tower ran again for an image it had: {m2}"

        tail = [{"role": "assistant", "content": "Red."},
                {"role": "user", "content": [{"type": "text", "text": "And this one?"},
                                              {"type": "image_url", "image_url": {"url": image_of(12)}}]}]
        b3, h3 = _delta_body(tail, previous_response_id=st2["response_id"], conversation_hash=h2)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text
        assert r3.headers["x-llama-delta-hit"] in ("seat", "ram"), r3.headers
        st3 = r3.json()["delta_state"]
        assert st3["response_id"], st3
        m3 = metrics(s)
        assert m3["media_tower_runs_total"] == 2, f"the new image's tower run is missing: {m3}"

        # the chain goes on from a record that itself ends in an image
        b4, _ = _delta_body(TAIL, previous_response_id=st3["response_id"], conversation_hash=h3)
        r4 = _post(s, b4, SESSION)
        assert r4.status_code == 200, r4.text
        assert r4.headers["x-llama-delta-hit"] in ("seat", "ram"), r4.headers
        assert metrics(s)["media_tower_runs_total"] == 2, metrics(s)
    finally:
        s.stop()


def test_a_cut_below_the_last_image_rebuilds_from_stored_rows(tmp_path):
    """the box restarts, the delta resolves from the stub, and the state the disk holds stops before the image: the
    gap is prefilled from the rows the tower stored, not by running it again"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        # turn 1 is text only: its write-through record on the disk stops at a group boundary, before the image
        b1, _ = _delta_body(text_history())
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        # turn 2 ends with the image: the tower runs, the rows are stored. A media record is cut at its tip only and
        # the reply-end write is off, so this state never reaches the disk
        b2, h2 = _delta_body(ending_image_history(21))
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_puts_total"] == 1, m
        assert stubs(cache), f"no stub for the image turn: {os.listdir(cache)}"
        assert m["media_embd_entries"] == 1, m
    finally:
        kill(s)

    s = _server(cache, reply_end="off", groups=True)
    s.start(timeout_seconds=300)
    try:
        b3, _ = _delta_body(TAIL, previous_response_id=st2["response_id"], conversation_hash=h2)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text[:400]
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, f"the tower ran for an image whose rows were on the disk: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the stored rows were not decoded: {m}"
    finally:
        s.stop()


def test_a_delta_on_a_turn_ending_with_an_image_matches_a_full_resend(tmp_path):
    """the composed prompt is the full render token for token: greedy output of a text tail and of an image tail
    equals the full body of the same conversation"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache)
    s.n_predict = 4
    s.start(timeout_seconds=300)
    try:
        history = ending_image_history(31, with_text=True)
        b1, h1 = _delta_body(history)
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], st1

        b2, h2 = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text
        assert r2.headers["x-llama-delta-hit"] in ("seat", "ram"), r2.headers
        got_text = r2.json()["choices"][0]["message"]["content"]
        st2 = r2.json()["delta_state"]
        assert st2["response_id"], st2

        b3, _ = _delta_body(history + TAIL)
        r3 = _post(s, b3, SESSION)
        assert r3.status_code == 200, r3.text
        want_text = r3.json()["choices"][0]["message"]["content"]
        assert got_text == want_text, f"delta {got_text!r} != full {want_text!r}"

        tail = [{"role": "assistant", "content": "Red."},
                {"role": "user", "content": [{"type": "text", "text": "And this one?"},
                                              {"type": "image_url", "image_url": {"url": image_of(32)}}]}]
        b4, h4 = _delta_body(tail, previous_response_id=st2["response_id"], conversation_hash=h2)
        r4 = _post(s, b4, SESSION)
        assert r4.status_code == 200, r4.text
        assert r4.headers["x-llama-delta-hit"] in ("seat", "ram"), r4.headers
        got_image = r4.json()["choices"][0]["message"]["content"]

        b5, _ = _delta_body(history + TAIL + tail)
        r5 = _post(s, b5, SESSION)
        assert r5.status_code == 200, r5.text
        want_image = r5.json()["choices"][0]["message"]["content"]
        assert got_image == want_image, f"delta {got_image!r} != full {want_image!r}"
        assert metrics(s)["media_tower_runs_total"] == 2, metrics(s)
    finally:
        s.stop()


def test_rows_of_the_last_turns_image_are_evicted_with_its_stub(tmp_path):
    """rows the record names go with the stub that named them when the cap evicts them, the turn's image last"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, embd_mib=1)
    s.start(timeout_seconds=300)
    try:
        first = None
        for seed in range(41, 49):
            b, _ = _delta_body(ending_image_history(seed))
            r = _post(s, b, SESSION)
            assert r.status_code == 200, r.text
            assert r.json()["delta_state"]["response_id"], r.text
            if first is None:
                first = stubs(cache)
            m = metrics(s)
            if m["media_embd_evicted_total"] >= 1:
                break
        assert first, f"no stub on the disk: {os.listdir(cache)}"
        m = metrics(s)
        assert m["media_embd_evicted_total"] >= 1, f"the cap took nothing: {m}"
        assert m["media_embd_evicted_records_total"] >= 1, f"no record was evicted with the rows it named: {m}"
        now = stubs(cache)
        assert set(now) != set(first), f"the stub that named the evicted rows is still there: {now}"
    finally:
        s.stop()
