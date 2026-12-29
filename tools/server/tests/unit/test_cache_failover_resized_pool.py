import glob
import json
import os
import time

import pytest
from utils import *
from test_cache_serve_sidecar import FOX, MORE, Sidecar, complete, key_of, make_server, records

# [failover] box A serves a conversation and is restarted; its last turn is written by the stop's flush and its
# sidecar serves the directory while A is down. Box B, started before the stop with A's sidecar as its peer, gets
# the next turn and must restore it at depth from A's record.
#
# Production ran B with a larger unified pool than A (-c 569344 against 528384, the same 262144 per seat). The
# content key named the pool size, so B listed A's records, took none of them ("0 new records indexed") and
# re-prefilled every moved conversation from its preamble.

SEAT = 256


def unified(cache_dir: str, log: str, pool: int, extra: list[str] | None = None) -> ServerProcess:
    sp = make_server(cache_dir, log, ["--cache-tier-model-key", "content"] + list(extra or []))
    sp.n_ctx = pool
    sp.kv_unified = True
    sp.kv_unified_per_slot = SEAT
    return sp


def n_tokens(server: ServerProcess, text: str) -> int:
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200, res.body
    return len(res.body["tokens"])


@pytest.fixture
def started():
    procs = []
    yield procs
    for p in reversed(procs):
        p.stop()


@pytest.mark.parametrize("pool_b", [SEAT, 2 * SEAT], ids=["same-pool", "resized-pool"])
def test_a_turn_flushed_at_stop_is_restored_at_depth_by_the_peer(tmp_path, started, pool_b):
    da = str(tmp_path / "a")
    db = str(tmp_path / "b")

    turn1 = FOX * 6

    a = unified(da, str(tmp_path / "a.log"), SEAT)
    a.cache_wt_tokens = None   # no write-through: the last turn lives on the seat until the stop flushes it
    a.start()
    started.append(a)

    side = Sidecar([da], str(tmp_path / "sidecar.log")).start()
    started.append(side)

    b = unified(db, str(tmp_path / "b.log"), pool_b, ["--cache-tier-peer-url", side.base])
    b.start()
    started.append(b)

    r1 = complete(a, turn1)
    turn2 = turn1 + r1["content"] + MORE
    r2 = complete(a, turn2)
    turn3 = turn2 + r2["content"] + " The fish swam away."
    depth = n_tokens(a, turn2)
    shallow = n_tokens(a, turn1)

    # what the stop is asked to write: the turn-end records are the same conversation, so without them the only
    # record of the last turn is the one the flush writes
    for r in records(da):
        os.unlink(r)
    assert not records(da), f"precondition: a record is on disk: {records(da)}"

    a.stop()
    flushed = records(da)
    assert flushed, f"the stop wrote no record of the conversation on the seat: {sorted(os.listdir(da))}"
    assert not glob.glob(os.path.join(da, "*.spill.tmp")), "the flush left a record unfinished"

    time.sleep(2.2)   # the peer refresh is rate limited to the default 2000 ms
    got = complete(b, turn3)

    cold_sp = unified(str(tmp_path / "cold"), str(tmp_path / "cold.log"), pool_b)
    cold_sp.start()
    started.append(cold_sp)
    cold = complete(cold_sp, turn3)

    # deeper than the first turn: the restore came from the last turn, the one only the flush wrote
    assert got["timings"]["cache_n"] > shallow, \
        (f"the peer did not restore the flushed turn at depth: cache_n {got['timings']['cache_n']}, first turn "
         f"{shallow} tokens, last turn {depth}, pool {SEAT} on A and {pool_b} on B. A flushed "
         f"{[os.path.basename(p) for p in flushed]}")
    assert got["content"] == cold["content"], "the restore from the peer answered something else"


def test_a_peer_whose_records_are_on_another_key_is_named_in_the_log(tmp_path, started):
    """A key that still differs (here the path key against the content key) is a geometry this box cannot read. A
    record that lands on the peer after this box started is seen by a refresh, and the log says so instead of
    "0 new records indexed"."""
    da = str(tmp_path / "a")
    os.makedirs(da, exist_ok=True)
    side = Sidecar([da], str(tmp_path / "sidecar.log")).start()
    started.append(side)

    b = make_server(str(tmp_path / "b"), str(tmp_path / "b.log"), ["--cache-tier-peer-url", side.base])
    b.n_ctx = SEAT
    b.kv_unified = True
    b.kv_unified_per_slot = SEAT
    b.start()
    started.append(b)

    a = unified(da, str(tmp_path / "a.log"), SEAT)
    a.start()
    complete(a, FOX * 6)
    a.stop()
    assert records(da), f"precondition: no record in {da}"
    theirs = key_of(da)

    for turn in (FOX * 6, FOX * 7):
        time.sleep(2.2)   # past the refresh rate limit
        complete(b, turn)
    b.stop()

    with open(str(tmp_path / "b.log"), errors="replace") as f:
        said = [l for l in f.read().splitlines() if "peer records under another model or geometry" in l]
    assert said and theirs in said[0], f"B did not name the key of the records it skipped ({theirs}): {said}"
    assert len(said) == 1, f"said on every refresh, not once: {said}"


def test_a_record_restored_into_a_larger_pool_answers_byte_identically(tmp_path, started):
    """The key no longer names the pool size, so a record written at one pool size installs into another. Nothing
    of a sequence's state depends on the pool: the same record restored into a pool of SEAT and of 3 * SEAT gives
    the same tokens and the same top-5 log-probabilities, byte for byte."""
    da = str(tmp_path / "a")
    a = unified(da, str(tmp_path / "a.log"), SEAT)
    a.start()
    started.append(a)
    turn1 = FOX * 6
    r1 = complete(a, turn1)
    turn2 = turn1 + r1["content"] + MORE
    complete(a, turn2)
    a.stop()
    assert records(da), f"precondition: no record in {da}"

    side = Sidecar([da], str(tmp_path / "sidecar.log")).start()
    started.append(side)

    got = {}
    for name, pool in (("same", SEAT), ("larger", 3 * SEAT)):
        sp = unified(str(tmp_path / name), str(tmp_path / f"{name}.log"), pool, ["--cache-tier-peer-url", side.base])
        sp.start()
        started.append(sp)
        res = sp.make_request("POST", "/completion", data={
            "prompt": turn2 + " Then", "n_predict": 8, "cache_prompt": True, "n_probs": 5, "temperature": 0.0})
        assert res.status_code == 200, res.body
        got[name] = res.body
        sp.stop()

    same, larger = got["same"], got["larger"]
    assert same["timings"]["cache_n"] > 0, f"precondition: the same-size reader restored nothing: {same['timings']}"
    assert larger["timings"]["cache_n"] == same["timings"]["cache_n"], \
        f"the larger pool restored another depth: {larger['timings']} against {same['timings']}"
    assert larger["content"] == same["content"]
    assert json.dumps(larger["completion_probabilities"], sort_keys=True) == \
        json.dumps(same["completion_probabilities"], sort_keys=True), "the log-probabilities differ"
