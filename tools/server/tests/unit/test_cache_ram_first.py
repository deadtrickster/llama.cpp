import os
import re
import signal
import time

import pytest
from utils import *

# --cache-tier-ram-first: the RAM tier serves restores and keeps its entries, and the disk is written only by the
# periodic checkpointer, before a RAM eviction and at shutdown. Batch-class conversations stay in RAM unless asked.
# Every assertion reads a fact the server reports (/metrics, the record files, the log), never a timing.

SENT = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. ",
    "In a small village by the sea an old fisherman mended his nets every morning and told stories. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that never froze. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a hurry. ",
    "On the harbor wall a cat watched the fishing boats come home one by one at dusk. ",
]

BATCH = {"X-Llama-Priority": "batch"}


def conversation(i: int, passes: int = 2) -> str:
    rot = SENT[i % len(SENT):] + SENT[:i % len(SENT)]
    return f"#{i}# " + "".join(rot) * passes


def ram_first_server(cache_dir: str, log: str, *args: str, ram_first: bool = True) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 8192
    sp.kv_unified = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.cache_ram = 256
    sp.cache_tier_disk_mib = 512
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.slot_save_path = cache_dir
    sp.log_path = log
    sp.server_metrics = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "500"}
    sp.extra_args = (["--cache-tier-ram-first"] if ram_first else []) + list(args)
    return sp


def complete(server: ServerProcess, prompt: str, headers: dict | None = None, n_predict: int = 8) -> dict:
    res = server.make_request("POST", "/completion", headers=headers, data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, res.body
    return res.body


def metrics(server: ServerProcess) -> dict[str, float]:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    out: dict[str, float] = {}
    for line in res.body.splitlines() if isinstance(res.body, str) else []:
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.rpartition(" ")
        out[name.replace("llamacpp:", "")] = float(value)
    return out


def records(cache_dir: str) -> list[str]:
    return sorted(f for f in os.listdir(cache_dir) if f.endswith(".spill"))


def record_tokens(cache_dir: str) -> list[int]:
    # l2p-<alias>-<model key>-<n_tokens>-<hash>.spill
    return sorted(int(f.split("-")[-2]) for f in records(cache_dir))


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def n_tokens(server: ServerProcess, text: str) -> int:
    res = server.make_request("POST", "/tokenize", data={"content": text})
    assert res.status_code == 200
    return len(res.body["tokens"])


def wait_for(pred, timeout: float, step: float = 0.25) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


@pytest.mark.parametrize("ram_first", [True, False])
def test_restore_comes_from_ram_after_the_seat_is_taken(tmp_path, ram_first):
    """Three conversations through one seat, then a pause past the idle clock: the first one's return is installed
    from the RAM tier, and nothing was written while the checkpoint interval had not run out. Without the flag the
    idle clock writes the entries and lets their RAM go, so the same return reads the disk."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = ram_first_server(cache_dir, log, "--cache-tier-disk-interval-s", "600", "--cache-tier-idle-write-seconds", "1",
                              ram_first=ram_first)
    server.start(timeout_seconds=120)
    try:
        for i in range(3):
            complete(server, conversation(i))
        time.sleep(3)
        # a pass of the loop: the idle clock runs only while something does
        complete(server, conversation(5))
        time.sleep(1)
        complete(server, conversation(5) + "A gull.")  # the next pass applies the writes that landed
        again = complete(server, conversation(0) + "And then the tide came in.")
        m = metrics(server)
    finally:
        server.stop()

    assert again["timings"]["cache_n"] > 0, f"the first conversation was not restored: {again['timings']}"
    if not ram_first:
        assert m["cache_restores_total{source=\"disk\"}"] >= 1, m
        assert m["cache_write_trigger_bytes_total{trigger=\"idle\"}"] > 0, m
        return
    assert m["cache_restores_total{source=\"ram\"}"] >= 1, m
    assert m["cache_restores_total{source=\"disk\"}"] == 0, m
    assert m["cache_periodic_writes_total"] == 0, m
    # the stop flushes; before it the tier wrote nothing (the trigger counters exclude the shutdown)
    for trig in ("periodic", "evict", "idle", "per_turn"):
        assert m[f"cache_write_trigger_bytes_total{{trigger=\"{trig}\"}}"] == 0, m


def test_batch_waits_and_interactive_is_written_within_its_interval(tmp_path):
    """An interactive conversation unsaved for its interval is written - from its seat and from the RAM tier - and
    keeps its RAM copy; a batch conversation of the same age is not written at all."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = ram_first_server(cache_dir, log, "--cache-tier-disk-interval-s", "2", "--cache-tier-disk-mib-per-s", "0")
    server.start(timeout_seconds=120)
    try:
        complete(server, conversation(10, 1), headers=BATCH)
        complete(server, conversation(11, 1), headers=BATCH)
        # interactive: one goes to the RAM tier when the next takes the seat, the last stays seated
        complete(server, conversation(0))
        complete(server, conversation(1))
        n0 = n_tokens(server, conversation(0))
        n1 = n_tokens(server, conversation(1))
        n10 = n_tokens(server, conversation(10, 1))
        n11 = n_tokens(server, conversation(11, 1))

        def both_written() -> bool:
            got = record_tokens(cache_dir)
            return any(abs(t - n0) <= 16 for t in got) and any(abs(t - n1) <= 16 for t in got)

        assert wait_for(both_written, 20), f"interactive conversations not written: {record_tokens(cache_dir)}"
        time.sleep(3)  # past the interval once more: a batch entry would have been due by now
        got = record_tokens(cache_dir)
        m = metrics(server)
        again = complete(server, conversation(0) + "And then the tide came in.")
        m2 = metrics(server)
    finally:
        server.stop()

    assert not any(abs(t - n10) <= 16 or abs(t - n11) <= 16 for t in got), \
        f"a batch conversation reached the disk: {got} (batch {n10}, {n11})"
    assert m["cache_class_write_bytes_total{class=\"batch\"}"] == 0, m
    assert m["cache_class_write_bytes_total{class=\"interactive\"}"] > 0, m
    assert m["cache_periodic_writes_total"] >= 2, m
    # the written entry kept its RAM copy: the return restores from RAM, not from its record
    assert again["timings"]["cache_n"] > 0
    assert m2["cache_restores_total{source=\"ram\"}"] >= 1, m2
    assert m2["cache_restores_total{source=\"disk\"}"] == 0, m2
    text = read_log(log)
    assert "checkpoint of interactive sequence" in text, "the seated conversation was not written from its seat"
    assert "checkpoint of an interactive conversation" in text, "the RAM-tier entry was not written"


@pytest.mark.parametrize("drop", [False, True])
def test_batch_is_evicted_first_and_written(tmp_path, drop):
    """A RAM tier too small for every conversation evicts the idle batch ones before any interactive one. Each is
    written before its RAM goes, so the session's return restores it from disk instead of re-prefilling; with
    --cache-tier-batch-drop it is dropped and the return re-prefills."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    args = ["--cache-tier-disk-interval-s", "600", "--cache-tier-batch-active-s", "1"] + (["--cache-tier-batch-drop"] if drop else [])
    server = ram_first_server(cache_dir, log, *args)
    server.cache_ram = 6
    server.start(timeout_seconds=120)
    try:
        complete(server, conversation(0))
        for i in range(10, 16):
            complete(server, conversation(i), headers=BATCH)
        time.sleep(1.5)
        for i in range(1, 4):
            complete(server, conversation(i))
        m = metrics(server)
        again = complete(server, conversation(0) + "And then the tide came in.")
        back = complete(server, conversation(10) + "And then the tide came in.", headers=BATCH)
        m2 = metrics(server)
    finally:
        server.stop()

    assert again["timings"]["cache_n"] > 0, f"the interactive conversation was evicted before the batch ones: {again['timings']}"
    if drop:
        assert m["cache_ram_dropped_total"] >= 1, m
        assert m["cache_class_write_bytes_total{class=\"batch\"}"] == 0, m
        assert back["timings"]["cache_n"] == 0, f"a dropped batch conversation was restored: {back['timings']}"
        return
    assert m["cache_ram_dropped_total"] == 0, m
    assert m["cache_ram_evicted_written_total"] >= 1, m
    assert m["cache_class_write_bytes_total{class=\"batch\"}"] > 0, m
    assert back["timings"]["cache_n"] > 0, f"the evicted batch conversation re-prefilled: {back['timings']}"
    assert m2["cache_restores_total{source=\"disk\"}"] > m["cache_restores_total{source=\"disk\"}"], m2
    assert "batch conversation of" in read_log(log)


def test_the_budget_follows_free_memory(tmp_path):
    """MemAvailable under --cache-tier-ram-min-free-mib shrinks the tier a step a second, writing what it evicts; when
    memory returns the budget grows back to --cache-ram."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    avail = str(tmp_path / "memavailable")
    with open(avail, "w") as f:
        f.write("1000000")
    server = ram_first_server(cache_dir, log, "--cache-tier-disk-interval-s", "600", "--cache-tier-ram-min-free-mib", "20480")
    server.cache_ram = 64
    server.env["LLAMA_SERVER_MEMAVAILABLE_FILE"] = avail
    server.start(timeout_seconds=120)
    try:
        for i in range(24):
            complete(server, conversation(i, 1))
        full = metrics(server)
        with open(avail, "w") as f:
            f.write("4096")

        def shrunk() -> bool:
            m = metrics(server)
            return m["cache_ram_budget_bytes{kind=\"now\"}"] <= 0.5 * m["cache_ram_budget_bytes{kind=\"configured\"}"]

        assert wait_for(shrunk, 30, 0.5), metrics(server)
        low = metrics(server)
        with open(avail, "w") as f:
            f.write("1000000")

        def grown() -> bool:
            m = metrics(server)
            return m["cache_ram_budget_bytes{kind=\"now\"}"] == m["cache_ram_budget_bytes{kind=\"configured\"}"]

        assert wait_for(grown, 30, 0.5), metrics(server)
        again = complete(server, conversation(0, 1) + "And then the tide came in.")
    finally:
        server.stop()

    assert full["cache_ram_bytes"] > low["cache_ram_bytes"], (full, low)
    assert low["cache_write_trigger_bytes_total{trigger=\"evict\"}"] > 0, low
    assert again["timings"]["cache_n"] > 0, "a conversation the shrink evicted was not written"
    text = read_log(log)
    assert "under a 20480 MiB floor" in text


@pytest.mark.parametrize("batch_shutdown", [False, True])
def test_graceful_stop_writes_what_ram_holds(tmp_path, batch_shutdown):
    """A stop writes every conversation in RAM and in its seat, batch unless told not to. A restart restores them
    from the disk."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    args = ["--cache-tier-disk-interval-s", "600"] + ([] if batch_shutdown else ["--no-cache-tier-disk-batch-shutdown"])
    server = ram_first_server(cache_dir, log, *args)
    server.start(timeout_seconds=120)
    try:
        complete(server, conversation(20, 1), headers=BATCH)
        for i in range(3):
            complete(server, conversation(i))
        lens = [n_tokens(server, conversation(i)) for i in range(3)]
        n_batch = n_tokens(server, conversation(20, 1))
        assert records(cache_dir) == [], "written before the stop"
    finally:
        server.stop()

    got = record_tokens(cache_dir)
    for n in lens:
        assert any(abs(t - n) <= 16 for t in got), f"conversation of {n} tokens not written at stop: {got}"
    assert any(abs(t - n_batch) <= 16 for t in got) == batch_shutdown, f"batch at stop: {got}"
    assert not [f for f in os.listdir(cache_dir) if f.endswith(".tmp")]

    log2 = str(tmp_path / "server2.log")
    server = ram_first_server(cache_dir, log2, "--cache-tier-disk-interval-s", "600")
    server.start(timeout_seconds=120)
    try:
        again = complete(server, conversation(1) + "And then the tide came in.")
        m = metrics(server)
    finally:
        server.stop()
    assert again["timings"]["cache_n"] > 0
    assert m["cache_restores_total{source=\"disk\"}"] >= 1, m


def test_sigkill_loses_only_the_unwritten_tail(tmp_path):
    """A kill after the interval keeps the checkpointed depth; the turn after it is lost, a record caught mid-write
    is never read, and a truncated record is rejected. The restored answers match a cold server's."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    turn1 = conversation(0)
    turn2 = turn1 + "The keeper lit the lamp and wrote the hour in his book. " * 4
    probe = turn2 + "And then the tide came in."

    server = ram_first_server(cache_dir, log, "--cache-tier-disk-interval-s", "2", "--cache-tier-disk-mib-per-s", "0")
    server.start(timeout_seconds=120)
    try:
        complete(server, turn1)
        n1 = n_tokens(server, turn1)
        assert wait_for(lambda: any(abs(t - n1) <= 16 for t in record_tokens(cache_dir)), 20), "turn 1 not written"
        complete(server, turn2)
        n2 = n_tokens(server, turn2)
        server.process.send_signal(signal.SIGKILL)
        server.process.wait()
        server.process = None
    finally:
        server.stop()

    got = record_tokens(cache_dir)
    assert not any(t >= n2 - 8 for t in got), f"turn 2 reached the disk inside its interval: {got}"

    # a torn record: the newest one cut in half, under a name a scan will look at
    spills = records(cache_dir)
    src = os.path.join(cache_dir, spills[-1])
    torn = os.path.join(cache_dir, os.path.basename(src).rsplit("-", 2)[0] + f"-{n2}-deadbeefdeadbeef.spill")
    with open(src, "rb") as f:
        data = f.read()
    with open(torn, "wb") as f:
        f.write(data[: len(data) // 2])
    with open(os.path.join(cache_dir, spills[-1] + ".tmp"), "wb") as f:
        f.write(data[: len(data) // 3])

    log2 = str(tmp_path / "server2.log")
    server = ram_first_server(cache_dir, log2, "--cache-tier-disk-interval-s", "600")
    server.start(timeout_seconds=120)
    try:
        warm = complete(server, probe, n_predict=24)
    finally:
        server.stop()

    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    server = ram_first_server(cold_dir, str(tmp_path / "cold.log"), ram_first=False)
    server.start(timeout_seconds=120)
    try:
        cold = complete(server, probe, n_predict=24)
    finally:
        server.stop()

    assert warm["timings"]["cache_n"] > 0, f"the checkpointed turn did not restore: {warm['timings']}"
    assert warm["timings"]["cache_n"] <= n1 + 8, f"restored deeper than anything written: {warm['timings']}"
    assert warm["content"] == cold["content"], "the restore produced a different answer"
    text = read_log(log2)
    assert re.search(r"no manifest trailer in \S*-%d-deadbeefdeadbeef\.spill" % n2, text), \
        "the torn record was not rejected"
