import os
import random
import time

import pytest
from utils import *
from test_cache_serve_sidecar import Sidecar, complete, make_server, records

# [trim] --cache-tier-disk-mib is one budget for every key of the model, the old keys read as aliases included.
# Records go by last use (a restore, a peer's read through the serve), never one used recently, at a bounded rate,
# and never at shutdown. The new flags go in by environment so the same test runs against a build without them

MIB = 1 << 20
WORDS = "fox owl boat river stone barn tide light sky roof dog sun bank grey red flat".split()


def dir_bytes(d: str) -> int:
    return sum(os.stat(os.path.join(d, n)).st_blocks * 512 for n in os.listdir(d)
               if os.path.isfile(os.path.join(d, n)))


def story(i: int) -> str:
    rng = random.Random(1000 + i)
    return f"Story {i}: " + " ".join(rng.choice(WORDS) for _ in range(150))


def write_records(d: str, log: str, n: int, extra: list[str] | None = None, env: dict | None = None,
                  disk_mib: int = 256) -> None:
    server = make_server(d, log, extra)
    server.cache_tier_disk_mib = disk_mib
    server.env.update(env or {})
    server.start()
    try:
        for i in range(n):
            complete(server, story(i))
    finally:
        server.stop()


def age_records(d: str) -> list[str]:
    """records oldest first, written two hours ago a minute apart: older than any recent window"""
    recs = sorted(records(d), key=os.path.getmtime)
    t0 = time.time() - 7200
    for i, r in enumerate(recs):
        os.utime(r, (t0 + 60 * i, t0 + 60 * i))
    return recs


def trim_env(mib_per_min: int, recent_min: int = 30) -> dict:
    return {"LLAMA_ARG_CACHE_TIER_TRIM_MIB_PER_MIN": str(mib_per_min),
            "LLAMA_ARG_CACHE_TIER_TRIM_RECENT_MIN": str(recent_min),
            "LLAMA_ARG_CACHE_TIER_TRIM_FREE_GIB": "0"}


def peer_read(side: Sidecar, path: str) -> None:
    """what a peer's restore asks first: the use of the record, then its bytes"""
    name = os.path.basename(path)
    # an older serve answers 404 to the use, as a peer's restore finds it during a rolling deploy
    side.get(f"/cache/v1/use/0/{name}")
    res = side.get(f"/cache/v1/file/0/{name}", params={"off": 0, "len": 64})
    assert res.status_code == 200, res.text


@pytest.fixture
def old_key_dir(tmp_path):
    """a directory of records under the path key, which a content-key server reads as an alias"""
    d = str(tmp_path / "cache")
    write_records(d, str(tmp_path / "write.log"), 10)
    recs = age_records(d)
    assert len(recs) >= 8, recs
    return d, recs


def test_restart_over_budget_through_alias_records_trims_lazily_by_use(tmp_path, old_key_dir):
    d, recs = old_key_dir
    total = dir_bytes(d)
    budget_mib = max(1, total // 2 // MIB)
    excess = total - budget_mib * MIB
    # the excess in about 15 s
    rate_mib = max(1, int(excess * 4 / MIB) + 1)

    side = Sidecar([d], str(tmp_path / "side.log")).start()
    try:
        # the oldest record, read by a peer while this box restarts
        peer_read(side, recs[0])
    finally:
        side.stop()

    biggest = max(os.stat(r).st_blocks * 512 for r in recs)
    server = make_server(d, str(tmp_path / "trim.log"), ["--cache-tier-model-key", "content"])
    server.cache_tier_disk_mib = budget_mib
    server.env.update(trim_env(rate_mib))
    t_start = time.time()
    server.start()
    try:
        # traffic, as on a box that restarts into its clients: a request runs the trim
        complete(server, story(50))
        time.sleep(max(0.0, 3.0 - (time.time() - t_start)))
        early = total - dir_bytes(d)
        elapsed = time.time() - t_start
        bound = rate_mib * MIB * elapsed / 60 + total / len(recs) + biggest
        deadline = time.time() + 90
        while time.time() < deadline and dir_bytes(d) > budget_mib * MIB:
            time.sleep(0.5)
        time.sleep(2)
        final = dir_bytes(d)
    finally:
        server.stop()

    print(f"total {total / MIB:.2f} MiB, budget {budget_mib} MiB, rate {rate_mib} MiB/min, "
          f"removed {early / MIB:.2f} MiB in {elapsed:.1f} s (bound {bound / MIB:.2f}), final {final / MIB:.2f} MiB")
    assert os.path.exists(recs[0]), "the record a peer read was trimmed"
    assert early <= bound, f"{early / MIB:.2f} MiB trimmed in {elapsed:.1f} s, over the rate bound {bound / MIB:.2f}"
    # near the budget: one record of it at most, not the whole directory
    assert final >= budget_mib * MIB - 2 * total / len(recs), f"trimmed to {final / MIB:.2f} MiB, far under {budget_mib}"
    assert final <= budget_mib * MIB + 2 * total / len(recs), f"{final / MIB:.2f} MiB, still over {budget_mib}"


def test_a_record_a_peer_reads_survives_the_trim(tmp_path, old_key_dir):
    d, recs = old_key_dir
    total = dir_bytes(d)
    budget_mib = max(1, total // 3 // MIB)
    excess = total - budget_mib * MIB
    # the excess in about 25 s, a record every few seconds
    rate_mib = max(1, int(excess * 60 / 25 / MIB) + 1)

    server = make_server(d, str(tmp_path / "trim.log"), ["--cache-tier-model-key", "content"])
    server.cache_tier_disk_mib = budget_mib
    server.env.update(trim_env(rate_mib))
    side = Sidecar([d], str(tmp_path / "side.log")).start()
    server.start()
    try:
        complete(server, story(50))
        # the first eviction, then the record next in line is read by a peer before its turn comes
        deadline = time.time() + 30
        while time.time() < deadline and all(os.path.exists(r) for r in recs):
            time.sleep(0.05)
        left = [r for r in recs if os.path.exists(r)]
        assert 0 < len(left) < len(recs), f"{len(recs) - len(left)} of {len(recs)} records trimmed at once"
        read = left[0]
        peer_read(side, read)
        younger = left[1:]
        deadline = time.time() + 60
        while time.time() < deadline and all(os.path.exists(r) for r in younger[:2]):
            time.sleep(0.1)
    finally:
        server.stop()
        side.stop()

    assert not all(os.path.exists(r) for r in younger[:2]), "no trim pass ran after the read"
    assert os.path.exists(read), "the record a peer was reading was trimmed"


def test_shutdown_flush_over_the_budget_erases_nothing(tmp_path):
    d = str(tmp_path / "cache")
    write_records(d, str(tmp_path / "w0.log"), 4)
    before = records(d)
    assert len(before) >= 3, before
    budget_mib = dir_bytes(d) // MIB + 4

    # under the budget while it runs; the file planted after the start is seen by the rescan a minute later, which the
    # exit flush's pass is the first to run. Nothing but the shutdown rule stops that pass: no rate bound, no window
    server = make_server(d, str(tmp_path / "w1.log"))
    server.cache_tier_disk_mib = budget_mib
    server.env.update(trim_env(0, recent_min=0))
    server.start()
    try:
        complete(server, story(10))
        with open(os.path.join(d, "zz-planted.bin"), "wb") as f:
            f.write(os.urandom(budget_mib * MIB))
        time.sleep(62)
        assert all(os.path.exists(r) for r in before), "trimmed before the shutdown"
    finally:
        server.stop()

    text = open(str(tmp_path / "w1.log"), errors="replace").read()
    flush = text.find("flush:")
    assert flush >= 0, "no exit flush in the log"
    gone = [r for r in before if not os.path.exists(r)]
    assert not gone, f"the shutdown erased {len(gone)} record(s)"
    assert "disk limit reached" not in text[flush:], "a trim ran during the shutdown"
