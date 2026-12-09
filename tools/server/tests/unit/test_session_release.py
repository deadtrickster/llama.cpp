import threading
import time

from utils import *

# POST /session/release: a session that ended hands its cells back to the pool and keeps its record.
#
# The key is the one letibot already sends: X-Session-Id on the request, prompt_cache_key = the session
# id (side calls carry "<id>-<caller>", so a release by exact id never frees a side call's seq). The
# endpoint is behind --session-release, default off: off, the route is not registered at all, which is
# the only way "zero behaviour change" is checkable from the outside.

PROSE = (
    "The cartographer drew the coastline from a borrowed boat, marking each inlet twice because the "
    "light changed and the shadows lied about the depth. Her notebook filled with soundings, coffee "
    "rings, and one long argument with a gull about a sandwich. The port authority wanted measurements "
    "in fathoms; she trusted her arms more than their charts, and so the survey became a record of her "
    "temper as much as of the seabed. "
)
PROMPT = PROSE * 2

SESSION = "sess-0123456789abcdef"


def _server(tmp_path, name, *, session_release, cache_dir=None):
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 128
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 64
    sp.spec_type = "none"
    sp.n_threads = 4
    sp.server_slots = True
    sp.session_release = session_release
    if cache_dir is not None:
        sp.slot_save_path = cache_dir
        sp.cache_disk = 256
        # the release is the writer in this test: no snapshot lands during the turn itself
        sp.cache_wt_tokens = 0
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.log_path = str(tmp_path / f"{name}.log")
    return sp


def _turn(sp, prompt, n_predict, *, session=None):
    headers = {"X-Session-Id": session} if session else {}
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": True,
    }
    if session:
        body["prompt_cache_key"] = session
    res = sp.make_request("POST", "/completion", data=body, headers=headers)
    assert res.status_code == 200, f"completion failed: {res.body}"
    return res.body["timings"], res.body.get("content", "")


def _pool_cells_held(sp):
    res = sp.make_request("GET", "/slots")
    assert res.status_code == 200, f"/slots failed: {res.body}"
    return int(res.body["pool_cells_held"])


def _release(sp, body):
    return sp.make_request("POST", "/session/release", data=body)


def _wait_for_spill(cache_dir, timeout_s=15.0):
    # the spill writer renames into place and the index lands a few ms after its line: a listing taken
    # beside the release answer races the writer, not the release
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if payload_bytes(cache_dir) > 0:
            return payload_bytes(cache_dir)
        time.sleep(0.25)
    raise AssertionError(f"no record reached {cache_dir}: {os.listdir(cache_dir)}")


def test_a_release_without_the_flag_is_a_route_that_does_not_exist(tmp_path):
    sp = _server(tmp_path, "off", session_release=False)
    sp.start()
    try:
        assert _pool_cells_held(sp) >= 0  # the server is up and /slots answers
        res = _release(sp, {"x_session": SESSION, "keep": "disk"})
        assert res.status_code == 404, \
            f"the route answered without --session-release: {res.status_code} {res.body}"
        health = sp.make_request("GET", "/health")
        assert health.status_code == 200
    finally:
        sp.stop()


def test_a_release_frees_the_cells_keeps_the_record_and_the_next_turn_restores(tmp_path):
    # arm W (control): the flag is on but nothing is released, so the next turn reuses its warm seat.
    # arm R: the same conversation, released between the turns. The released turn must still restore
    # from the cache and answer exactly what the warm one answered - release moves the state between
    # tiers, it does not change what the next token is.
    def run(name, release):
        cache_dir = str(tmp_path / f"cache-{name}")
        os.makedirs(cache_dir, exist_ok=True)
        sp = _server(tmp_path, name, session_release=True, cache_dir=cache_dir)
        sp.start()
        try:
            t1, _ = _turn(sp, PROMPT, 8, session=SESSION)
            assert t1["cache_n"] == 0, f"the first turn found a cache it should not have: {t1}"
            held_before = _pool_cells_held(sp)
            out = {"t1": t1, "held_before": held_before}

            if release:
                assert held_before > 0, "the conversation holds no cells to free"
                res = _release(sp, {"x_session": SESSION, "keep": "disk"})
                assert res.status_code == 200, f"release failed: {res.status_code} {res.body}"
                body = res.body
                assert body["released"] == 1, f"one session, one seq: {body}"
                assert body["cells_freed"] > 0, f"the release freed no cells: {body}"
                assert body["kept"] == "disk"
                out["release"] = body
                held_after = _pool_cells_held(sp)
                assert held_after <= held_before - body["cells_freed"], \
                    f"/slots still holds what the release said it freed: {held_before} -> {held_after}"
                out["spill_bytes"] = _wait_for_spill(cache_dir)

                # and once more, before the next turn: the id names no sequence now, so the retry is a 404.
                # No byte-comparison of the cache dir here: the tier's own idle pass lands records for idle
                # conversations in the background, so only the cells answer "the retry moved nothing"
                again = _release(sp, {"x_session": SESSION, "keep": "disk"})
                assert again.status_code == 404, \
                    f"a second release of a released id answered {again.status_code} {again.body}"
                assert _pool_cells_held(sp) == held_after, "the refused retry freed cells"

            t2, answer = _turn(sp, PROMPT, 16, session=SESSION)
            out["t2"] = t2
            out["answer"] = answer
            return out
        finally:
            sp.stop()

    w = run("warm", release=False)
    r = run("released", release=True)

    assert r["t2"]["cache_n"] > 0, \
        f"after a release the next turn re-prefilled instead of restoring: {r['t2']}"
    assert r["t2"]["cache_n"] >= int(0.6 * w["t1"]["prompt_n"]), \
        f"the released turn restored a shallow prefix: {r['t2']} vs prompt_n {w['t1']['prompt_n']}"
    assert r["answer"] == w["answer"], \
        f"a released conversation answers differently:\n warm: {w['answer']!r}\n released: {r['answer']!r}"


def test_an_unknown_session_answers_404_and_moves_nothing(tmp_path):
    # a release is a command to free, not a poll: an id the server holds no sequence for answers 404, and
    # nothing about the server changes because of it. This is also the shape of a release that arrives twice
    # after the sequences are gone: the conversation that is held stays held, and stays warm
    cache_dir = str(tmp_path / "cache-unknown")
    os.makedirs(cache_dir, exist_ok=True)
    sp = _server(tmp_path, "unknown", session_release=True, cache_dir=cache_dir)
    sp.start()
    try:
        # hold something real beside the unknown id, so the no-op cannot pass by having emptied nothing
        _turn(sp, PROMPT, 8, session=SESSION)
        held = _pool_cells_held(sp)
        assert held > 0, "the control conversation holds no cells"

        for _ in range(2):
            res = _release(sp, {"x_session": "nobody-home", "keep": "disk"})
            assert res.status_code == 404, f"an unknown id must answer 404: {res.status_code} {res.body}"
            assert _pool_cells_held(sp) == held, "the refused release freed cells it was not asked about"

        # the real conversation is untouched: its next turn still reuses its own warm seat
        t2, _ = _turn(sp, PROMPT, 8, session=SESSION)
        assert t2["cache_n"] > 0, f"the refused 404 cost the held conversation its warmth: {t2}"
    finally:
        sp.stop()


def test_only_keep_disk_is_accepted(tmp_path):
    sp = _server(tmp_path, "keep", session_release=True)
    sp.start()
    try:
        for body in (
            {"x_session": SESSION, "keep": "none"},
            {"x_session": SESSION, "keep": "memory"},
            {"x_session": SESSION},
            {"keep": "disk"},
            {"x_session": "", "keep": "disk"},
            {"x_session": 17, "keep": "disk"},
        ):
            res = _release(sp, body)
            assert res.status_code == 400, f"{body} answered {res.status_code} {res.body}"
    finally:
        sp.stop()


def test_a_release_during_a_running_generation_is_refused_and_the_stream_completes(tmp_path):
    # 409, not a defer: a release that waited could fire into the session's own next turn and free a
    # live conversation; refused, the caller retries after the stream ends, and a retry is a no-op at
    # worst. The generation itself must not notice: the stream runs to its limit.
    #
    # N_PREDICT is a measurement, not a guess. This model on four CPU threads generates at ~7.5k tok/s,
    # so 320 tokens is a 41 ms turn and a release round trip (~2 ms) lands on either side of it - the
    # assertion was a coin flip. 1024 tokens is ~175 ms, which a round trip reliably lands inside, and
    # 1486 cells, which is under the 2048-cell context this server grows to (a 4096-token request is
    # stopped at 1586 tokens, so the window cannot be widened that way).
    N_PREDICT = 1024

    sp = _server(tmp_path, "busy", session_release=True)
    sp.start()
    chunks = []
    error = []

    def stream_turn():
        try:
            for chunk in sp.make_stream_request("POST", "/completion", data={
                "prompt": PROMPT,
                "n_predict": N_PREDICT,
                "temperature": 0.0,
                "seed": 42,
                "ignore_eos": True,
                "cache_prompt": True,
                "prompt_cache_key": SESSION,
                "stream": True,
            }, headers={"X-Session-Id": SESSION}):
                chunks.append(chunk)
        except Exception as e:  # noqa: BLE001 - the thread's failure is the assertion below
            error.append(e)

    th = threading.Thread(target=stream_turn)
    th.start()
    try:
        # ask until one release is answered while the session is still generating. The first chunk is what
        # proves the sequence exists - a release before it would be a 404 about a session that has not
        # started - and a 200 means the window was missed (the generation had already ended, and the
        # release did what a release does), which is a failure of THIS test, not of the endpoint
        answers = []
        deadline = time.time() + 30
        while time.time() < deadline:
            while not chunks and time.time() < deadline:
                time.sleep(0.005)
            assert chunks, "the stream never delivered a chunk"

            res = _release(sp, {"x_session": SESSION, "keep": "disk"})
            answers.append(res.status_code)
            if res.status_code == 409 or not th.is_alive():
                break

        assert answers and answers[-1] == 409, \
            f"no release during the generation was refused: answers {answers}, " \
            f"{len(chunks)} chunks received, stream thread alive: {th.is_alive()}"

        th.join(timeout=300)
        assert not th.is_alive(), "the stream never finished after the refused release"
        assert not error, f"the stream died: {error}"
        assert chunks, "the stream delivered nothing"
        # the fork's last SSE event is a summary, not a token: empty content, no "token" key, stop: true.
        # What the refused release must not have done is cut the generation short, so the last event is
        # read for its stop and its count, and the content is read across the whole stream
        last = chunks[-1]
        assert any(c.get("content") for c in chunks), \
            f"the stream delivered no content at all: {chunks[:3]}"
        assert last.get("stop"), f"the stream ended without a stop: {last}"
        assert last.get("tokens_predicted") == N_PREDICT and last.get("stop_type") == "limit", \
            f"the refused release cut the generation short: {last.get('tokens_predicted')} tokens, " \
            f"stop_type {last.get('stop_type')}"

        # the session is still releasable: the retry after the stream is what 409 asks for
        res = _release(sp, {"x_session": SESSION, "keep": "disk"})
        assert res.status_code == 200, f"the retry answered {res.status_code} {res.body}"
        assert res.body["released"] == 1, res.body
    finally:
        if th.is_alive():
            th.join(timeout=60)
        sp.stop()
