import os
import threading
import time

from utils import *

from test_ingest_mtmd import _delta_body, _post
from test_delta_media import SESSION, TAIL, _server, image_history, metrics
from test_delta_peer import Pool

# [delta-media] a delta turn whose prompt holds a media chunk this box has no supply for (no bytes, no tower rows, no
# file) is served from the record's state: the restore wait for it never switches to a prefill - the price of the
# prefill it would replace does not apply - it waits for room (a generation paused for it, an arena write landing) and
# restores. A chunk with no supply is never a reason to fail the turn: the rows travel in the record, so the prefill
# can run from them.
#
# [media-embd] the rows the tower made for an image are the projector's output: a restart on another build decodes the
# rows the previous build stored (LLAMA_CACHE_KEY_BUILD names records, not the tower's floats).

OTHER = [{"role": "system", "content": "Another."},
         {"role": "user", "content": "Tell me about a different subject altogether."}]
OTHER_LONG = [{"role": "system", "content": "Another."},
              {"role": "user", "content": "Tell me about a different subject altogether. " * 60}]


def test_a_delta_whose_image_has_no_supply_waits_for_its_restore(tmp_path):
    """the state arena is held by another conversation's write and the price of the prefill would end the wait: the
    prefill cannot run (the image has no supply), so the wait goes on and the record is restored"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "server.log")
    s = _server(cache, reply_end="on", embd_mib=0)
    s.env = {**s.env,
             "LLAMA_SERVER_L2_READ_ARENA_HELD": "1",
             "LLAMA_SERVER_L2_WRITE_DELAY_MS": "1500",
             "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1",
             "LLAMA_SERVER_RESTORE_RATE_MIN_TOKENS": "0"}
    s.pool_restore_wait_ms = 600000
    s.log_path = log
    s.start(timeout_seconds=300)
    try:
        b1, h1 = _delta_body(image_history(71))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], st1
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_entries"] == 0, m
        assert any(f.startswith("l2p-") or f.startswith("pkc-") for f in os.listdir(cache)), \
            f"precondition: the image turn wrote no record: {os.listdir(cache)}"

        # another conversation takes the only seat; its reply-end record is still being written when the first returns
        bo, _ = _delta_body(OTHER)
        ro = _post(s, bo, SESSION + "-other")
        assert ro.status_code == 200, ro.text

        b2, _ = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text[:600]
        text = open(log, errors="replace").read()
        assert "has no supply at admission" in text, \
            "precondition: the delta turn was not taken for one that cannot be prefilled:\n" + text[-3000:]
        assert "restoring it, the chunks with no supply end at" in text, \
            "the restore did not land above the image it has no supply for:\n" + text[-3000:]
        assert "falling back to prefill" not in text and "prefilling now" not in text, \
            "the turn switched to a prefill its prompt cannot run:\n" + text[-3000:]
    finally:
        s.stop()


def test_the_rows_of_an_image_are_written_once_across_records(tmp_path):
    """[wear] the rows are named by the image's content and the projector's identity: the same image in a later
    record is not written again, so a record set that covers one image holds one copy of its rows"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="on", groups=True)
    s.start(timeout_seconds=300)
    try:
        b1, h1 = _delta_body(image_history(75))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        m1 = metrics(s)
        assert m1["media_embd_entries"] == 1 and m1["media_embd_puts_total"] == 1, m1

        # a second record over the same image: its rows are already in the store
        b2, _ = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 200, r2.text[:600]
        m2 = metrics(s)
        assert m2["media_embd_entries"] == 1, m2
        assert m2["media_embd_puts_total"] == 1, \
            f"the rows of one image were written again for a second record: {m2}"
        assert m2["media_tower_runs_total"] == 1, f"the tower ran again for the same image: {m2}"
    finally:
        s.stop()


def test_the_rows_of_a_record_come_from_the_peer_that_holds_them(tmp_path):
    """[media-embd] box x encodes the image and keeps its rows; y holds neither the image's bytes nor its rows, and
    its delta turn gets the record from x: the rows are read from x's tier directory, beside the records, so y's
    tower does not run"""
    pool = Pool(tmp_path, ["x", "y"], factory=lambda tmp, env: _server(str(tmp / "cache"), reply_end="off", groups=True))
    try:
        b1, h1 = _delta_body(image_history(74))
        r1 = _post(pool.srv("x"), b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], st1
        mx = metrics(pool.srv("x"))
        assert mx["media_tower_runs_total"] == 1 and mx["media_embd_entries"] == 1, mx

        # a prefill on y: the record's restore is not used, so y's prompt has to encode the image from the rows
        b2, _ = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1, cache_prompt=False)
        r2 = _post(pool.srv("y"), b2, SESSION)
        assert r2.status_code == 200, r2.text[:600]
        my = metrics(pool.srv("y"))
        assert my["media_tower_runs_total"] == 0, f"y ran the tower for rows x holds: {my}"
        assert my["media_embd_entries"] == 1, f"x's rows did not land on y: {my}"
    finally:
        pool.stop()


def test_the_stored_rows_are_read_under_a_new_build_identity(tmp_path):
    """the rows the tower made are the projector's output, not the build's: a restart on another build decodes them
    and the tower does not run again for the same image"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    s = _server(cache, reply_end="off", groups=True)
    s.env = {**s.env, "LLAMA_CACHE_KEY_BUILD": "build-a"}
    s.start(timeout_seconds=300)
    try:
        b1, _ = _delta_body(image_history(72))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        m = metrics(s)
        assert m["media_tower_runs_total"] == 1 and m["media_embd_entries"] == 1, m
    finally:
        s.stop()

    s = _server(cache, reply_end="off", groups=True)
    s.env = {**s.env, "LLAMA_CACHE_KEY_BUILD": "build-b"}
    s.start(timeout_seconds=300)
    try:
        b1, _ = _delta_body(image_history(72))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        m = metrics(s)
        assert m["media_tower_runs_total"] == 0, \
            f"the tower ran again under another build for rows this box already had: {m}"
        assert m["media_embd_hits_total"] >= 1, f"the stored rows were not decoded under the new build: {m}"
    finally:
        s.stop()
