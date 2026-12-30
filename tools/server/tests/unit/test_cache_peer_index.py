import glob
import os
import re
import socket
import struct
import time

import pytest
import requests
from utils import *

# [peer-index] a peer's records are an index this replica holds in RAM, and nothing of the cache tier's budget
# saw it: every record a peer wrote was kept as its whole token list (~0.68 MiB at 140k tokens) for the process
# life. What a view keeps now is a hash per block of tokens and the record's length, and the whole index is held
# under a byte cap. The tokens are read back from the record's header when a restore picks the view.
#
# [ingest-shrink] the staging and record buffers of POST /cache/v1/ingest took the size of the largest frame this
# server ever staged and kept it. They belong to the body they were sized for and go back when it is done.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

# distinct conversations of ~185 tokens each: n_ctx is 256, and every one leaves a record of its own on the peer's
# disk. Long enough that a record's token list is the bigger part of what an index entry would cost
PROMPTS = [FOX * 9 + f"Note {i}. " for i in range(8)]

# L2_FWD_MAGIC and the frame header of a forwarded body (server-slot-sched.cpp)
FWD_MAGIC = 0x31464A4C
FWD_RECORD = 3


def make_server(cache_dir: str, log: str, alias: str = "qwen4exp") -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = alias
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256               # the model's training context, and the server refuses more
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def write_records(cache_dir: str, log: str, prompts: list[str]) -> list[dict]:
    """one writer run over the directory, one record per conversation: they land on the release and on the clean
    shutdown's flush, so a second pass makes the count deterministic"""
    os.makedirs(cache_dir, exist_ok=True)

    server = make_server(cache_dir, log)
    server.start()
    try:
        bodies = [complete(server, p) for p in prompts]
    finally:
        server.stop()

    for _ in range(3):
        if len(records(cache_dir)) >= len(prompts):
            break
        server = make_server(cache_dir, log + ".again")
        server.start()
        try:
            for p in prompts:
                complete(server, p, n_predict=1)
        finally:
            server.stop()

    return bodies


def reader(cache_dir: str, log: str, peers: list[str], env: dict | None = None) -> ServerProcess:
    os.makedirs(cache_dir, exist_ok=True)
    server = make_server(cache_dir, log)
    server.cache_disk_peer = list(peers)
    if env:
        server.env = {**server.env, **env}

    try:
        server.start()
    except RuntimeError as err:
        pytest.fail(f"the server does not take --cache-tier-disk-peer {peers}: a peer's cache cannot be read at all. {err}")

    return server


def peer_index_kib(text: str) -> list[int]:
    """the peer-index figure of every [mem] line, in KiB: what the views of the peers' records cost, in bytes"""
    return [int(m.group(1)) for m in re.finditer(r"\[mem\] rss .*peer index (\d+),", text)]


def test_a_peers_records_are_a_hash_index_under_a_byte_cap(tmp_path):
    """A peer with many records cannot make this replica's index grow without bound: what a view keeps is a hash
    per block of tokens, and the index is held under a byte cap with the least recently used views evicted."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")

    write_records(peer, str(tmp_path / "peer.log"), PROMPTS)
    before = len(records(peer))
    assert before >= 4, f"precondition: the peer wrote {before} record(s): {sorted(os.listdir(peer))}"

    cap_kib = 4
    log = str(tmp_path / "mine.log")
    server = reader(mine, log, [peer], env={
        "LLAMA_CACHE_PEER_INDEX_BYTES": str(cap_kib * 1024),
        "LLAMA_SERVER_MEM_LOG_MS": "200",
    })
    server.start()
    try:
        # the loop prints the [mem] line, and a request that matches nothing on the peer makes sure it runs: no view
        # is materialized, so what is counted is the index itself
        complete(server, "Hi.", n_predict=1)
        time.sleep(1.5)
    finally:
        server.stop()

    text = open(log).read()
    figures = peer_index_kib(text)

    assert figures, f"the [mem] line carries no peer index figure: the views of a peer's records are not counted:\n{text[-3000:]}"
    assert max(figures) <= cap_kib, (
        f"the views of the peer's records held {max(figures)} KiB against a {cap_kib} KiB cap:\n" +
        "\n".join(l for l in text.splitlines() if "peer index" in l or "peer refresh" in l))

    assert "peer index over its cap" in text, (
        f"{before} records of a peer were indexed under a {cap_kib} KiB cap and no view was evicted:\n" +
        "\n".join(l for l in text.splitlines() if "peer" in l))
    assert "indexed" in text and "cache entries from disk" in text, "precondition: the peer's records were never indexed"

    # the views are counted, and the count is of a hash index: a record of this size costs its block hashes and the
    # groups it names, not its token list (which alone would be 4 bytes a token)
    m = re.search(r"indexed (\d+) cache entries from disk \((\d+) tokens", text)
    assert m is not None, f"precondition: no index line:\n{text[-3000:]}"
    n_views, n_tokens = int(m.group(1)), int(m.group(2))
    assert n_views >= 4 and n_tokens >= 500, f"precondition: {n_views} views of {n_tokens} tokens"


def test_a_peer_record_still_restores_when_the_index_holds_no_tokens(tmp_path):
    """The index is a match, not the state: a conversation on the peer's disk restores from it and answers what a
    cold server answers, and the index says what it costs"""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")

    cold = write_records(str(tmp_path / "cold"), str(tmp_path / "cold.log"), PROMPTS[:1])[0]
    write_records(peer, str(tmp_path / "peer.log"), PROMPTS[:2])

    log = str(tmp_path / "mine.log")
    server = reader(mine, log, [peer], env={"LLAMA_SERVER_MEM_LOG_MS": "200"})
    server.start()
    try:
        first = complete(server, PROMPTS[0])
        second = complete(server, PROMPTS[0])
        time.sleep(1.0)
    finally:
        server.stop()

    text = open(log).read()
    assert peer_index_kib(text), f"the [mem] line carries no peer index figure:\n{text[-3000:]}"

    assert first["timings"]["cache_n"] > 0, (
        f"a conversation on the peer's disk was not restored: {first['timings']}")
    assert first["content"] == cold["content"], (
        f"the restore from a peer answered something else than a cold prefill: {first['content']!r} != {cold['content']!r}")
    assert second["content"] == cold["content"], (
        f"the second turn answered something else: {second['content']!r} != {cold['content']!r}")
    assert "could not be read back for its tokens" not in text, (
        "the record's tokens were read back and refused:\n" + "\n".join(
            l for l in text.splitlines() if "tokens" in l and "read back" in l))


def test_a_peer_pack_the_peer_removed_leaves_the_store(tmp_path):
    """A peer reaps its packs while this replica runs. A group whose pack is gone is a miss, and the store stops
    holding the pack, its index entries and the dead locations a failed read marked in it."""
    peer = str(tmp_path / "peer")
    mine = str(tmp_path / "mine")

    write_records(peer, str(tmp_path / "peer.log"), PROMPTS[:1])
    packs = glob.glob(os.path.join(peer, "pkp-*.pack"))
    assert packs, f"precondition: the peer wrote no rows: {sorted(os.listdir(peer))}"

    log = str(tmp_path / "mine.log")
    server = reader(mine, log, [peer], env={"LLAMA_ARG_CACHE_TIER_PEER_REFRESH_MS": "1"})
    server.start()
    try:
        first = complete(server, PROMPTS[0])
        assert first["timings"]["cache_n"] > 0, f"precondition: nothing was restored from the peer: {first['timings']}"

        # a read of a group whose bytes are gone marks the location and gives up the restore
        for path in packs:
            with open(path, "r+b") as f:
                f.truncate(0)
        complete(server, PROMPTS[0])

        # and the peer reaps the pack itself: the next listing of that directory no longer holds it
        for path in packs:
            os.remove(path)
            journal = path[:-len(".pack")] + ".log"
            if os.path.exists(journal):
                os.remove(journal)

        # a request the peer's records share nothing with is a miss, and a miss lists the peer again
        complete(server, "A red boat rocked at its mooring while the tide came in.", n_predict=1)
        time.sleep(0.5)
    finally:
        server.stop()

    text = open(log).read()
    gone = [l for l in text.splitlines() if "is gone from its peer" in l]
    assert gone, (
        "the peer removed its pack and the store kept it, its groups and the dead location of the failed read:\n" +
        "\n".join(l for l in text.splitlines() if "cache pack" in l or "peer refresh" in l))
    m = re.search(r"is gone from its peer: (\d+) group\(s\) left the index, (\d+) dead location\(s\) forgotten", gone[0])
    assert m is not None, f"the vanish line carries no counts: {gone[0]}"
    assert int(m.group(1)) > 0, f"a pack the peer removed left its groups in the index: {gone[0]}"


def vmsize_kib(pid: int) -> int:
    """VmSize, not VmRSS: a staged frame is allocated and only written as its bytes arrive, so a buffer held for a
    body that declared 96 MiB is 96 MiB of address space the kernel never faulted in - RSS sees none of it"""
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmSize:"):
                return int(line.split()[1])
    raise AssertionError(f"no VmSize for pid {pid}")


def test_an_ingest_body_does_not_pin_its_record_buffer(tmp_path):
    """A forwarded record's staging buffer takes the size of the frame it is reading, and a body that declared
    100 MiB must not leave 100 MiB of this process behind when it is done."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    serve_port = sock.getsockname()[1]
    sock.close()

    log = str(tmp_path / "mine.log")
    server = make_server(cache, log)
    server.extra_args = ["--cache-tier-serve", f"127.0.0.1:{serve_port}", "--cache-tier-serve-ingest"]
    server.start()
    try:
        assert server.process is not None
        # settle the process's own allocations first: the delta of the request below is what is measured
        complete(server, PROMPTS[0], n_predict=1)
        time.sleep(0.5)
        before = vmsize_kib(server.process.pid)

        # a record frame that declares 96 MiB and delivers none of it: the staging buffer is made for the frame
        # before a byte of it is read, and the body then ends short
        meta = b"l2p-qwen4exp-1-0000000000000000.spill"
        body = struct.pack("<I", FWD_MAGIC) + struct.pack("<IIQ", FWD_RECORD, len(meta), 96 << 20) + meta
        res = requests.post(f"http://127.0.0.1:{serve_port}/cache/v1/ingest", data=body, timeout=120)
        assert res.status_code == 400, f"a short frame was answered {res.status_code}: {res.text}"

        time.sleep(0.5)
        after = vmsize_kib(server.process.pid)
        restarted = complete(server, PROMPTS[0], n_predict=1)
    finally:
        server.stop()

    assert restarted["timings"]["prompt_n"] > 0, "precondition: the server did not work after the short body"
    assert after - before < 48 * 1024, (
        f"a 96 MiB frame that never arrived left {after - before} KiB of address space held (VmSize {before} -> {after} "
        f"KiB): the staging buffer of a forwarded record is held past the body it was sized for")
