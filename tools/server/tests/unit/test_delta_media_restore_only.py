import os
import threading
import time

from utils import *

from test_ingest_mtmd import _delta_body, _post
from test_delta_media import SESSION, TAIL, _server, image_history, metrics

# [delta-media] a delta turn whose prompt holds a media chunk this box has no supply for (no bytes, no tower rows, no
# file) cannot be prefilled: the record's state is the only way to serve it. The restore wait for it therefore never
# switches to a prefill - the price of the prefill it would replace does not apply - it waits for room (a generation
# paused for it, an arena write landing) and restores.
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


def test_a_delta_that_cannot_reach_its_image_answers_resend_not_a_failed_prefill(tmp_path):
    """the pool cannot hold the restore and no wait is armed: the prefill the refusal would fall back to cannot
    encode the image, so the turn answers the resend a delta miss gives instead of a 500 from the prefill"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "server.log")
    s = _server(cache, reply_end="on", embd_mib=0)
    s.n_slots = 2
    s.kv_unified = True
    s.pool_static = True
    s.n_ctx = 1200
    s.n_predict = 200
    s.pool_restore_wait_ms = 0
    s.log_path = log
    s.start(timeout_seconds=300)
    try:
        b1, h1 = _delta_body(image_history(73))
        r1 = _post(s, b1, SESSION)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]

        # another conversation holds the pool's cells while the delta turn asks for the record's
        holder = threading.Thread(target=lambda: _post(s, _delta_body(OTHER_LONG, max_tokens=400)[0], SESSION + "-other"),
                                   daemon=True)
        holder.start()
        time.sleep(0.5)

        b2, _ = _delta_body(TAIL, previous_response_id=st1["response_id"], conversation_hash=h1)
        r2 = _post(s, b2, SESSION)
        assert r2.status_code == 409, f"expected the resend a delta miss gives, got {r2.status_code}: {r2.text[:600]}"
        err = r2.json()["error"]
        assert err["code"] == "resend_full" and err["reason"] == "no_restore", err
        text = open(log, errors="replace").read()
        assert "cannot be served" in text, text[-3000:]
        assert "failed to process mtmd chunk" not in text, "the turn fell into a prefill it cannot run:\n" + text[-3000:]
    finally:
        s.stop()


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
