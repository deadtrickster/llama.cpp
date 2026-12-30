import glob
import os
import re
import time

import pytest

from utils import *
from test_delta_turns import Conversation, body_bytes, make_server as delta_server, post

# [index-view] the prompt cache's index of disk records kept the whole token list of every record this replica wrote
# (~491 MB for 4,876 records of a halo), charged to no budget, and parsed every record's delta windows into JSON DOMs.
# An own record is now a view like a peer's - a hash per block of tokens and the length - under its own byte cap, and
# a delta record's window stays in the header until its id is used.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

# distinct conversations of ~185 tokens each: n_ctx is 256, and every one leaves a record of its own on the disk
PROMPTS = [FOX * 9 + f"Note {i}. " for i in range(8)]


def make_completion_server(cache_dir: str, log: str, env: dict | None = None) -> ServerProcess:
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
    if env:
        sp.env = {**sp.env, **env}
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

    server = make_completion_server(cache_dir, log)
    server.start()
    try:
        bodies = [complete(server, p) for p in prompts]
    finally:
        server.stop()

    for _ in range(3):
        if len(records(cache_dir)) >= len(prompts):
            break
        server = make_completion_server(cache_dir, log + ".again")
        server.start()
        try:
            for p in prompts:
                complete(server, p, n_predict=1)
        finally:
            server.stop()

    return bodies


def mem_figure_kib(text: str, name: str) -> list[int]:
    """one figure of the [mem] line's MiB tail, in KiB: what a cap is held against"""
    return [int(m.group(1)) for m in re.finditer(r"\[mem\] rss .*\b" + name + r" (\d+),", text)]


def test_own_records_are_a_hash_index_under_a_byte_cap(tmp_path):
    """A replica with many records of its own cannot make the index grow without bound: what a view keeps is a hash
    per block of tokens and the groups it names, and the whole index is held under a byte cap, least recently used
    views evicted past it."""
    cache = str(tmp_path / "cache")
    write_records(cache, str(tmp_path / "writer.log"), PROMPTS)
    before = len(records(cache))
    assert before >= 4, f"precondition: the writer wrote {before} record(s): {sorted(os.listdir(cache))}"

    cap_kib = 4
    log = str(tmp_path / "reader.log")
    server = make_completion_server(cache, log, env={
        "LLAMA_CACHE_OWN_INDEX_BYTES": str(cap_kib * 1024),
        "LLAMA_SERVER_MEM_LOG_MS": "200",
    })
    server.start()
    try:
        # a request that matches nothing makes the loop run; no view is materialized, so what is counted is the index
        complete(server, "Hi.", n_predict=1)
        time.sleep(1.5)
    finally:
        server.stop()

    text = open(log).read()
    figures = mem_figure_kib(text, "own index")

    assert figures, f"the [mem] line carries no own index figure: the views of the box's own records are not counted:\n{text[-3000:]}"
    assert max(figures) <= cap_kib, (
        f"the views of the box's own records held {max(figures)} KiB against a {cap_kib} KiB cap:\n" +
        "\n".join(l for l in text.splitlines() if "own index" in l or "indexed" in l))

    assert "own index over its cap" in text, (
        f"{before} own records were indexed under a {cap_kib} KiB cap and no view was evicted:\n" +
        "\n".join(l for l in text.splitlines() if "index" in l or "record" in l))
    assert "indexed" in text and "cache entries from disk" in text, "precondition: the records were never indexed"

    m = re.search(r"indexed (\d+) cache entries from disk \((\d+) tokens", text)
    assert m is not None, f"precondition: no index line:\n{text[-3000:]}"
    n_views, n_tokens = int(m.group(1)), int(m.group(2))
    assert n_views >= 4 and n_tokens >= 500, f"precondition: {n_views} views of {n_tokens} tokens"


def test_an_own_view_still_restores(tmp_path):
    """The index is a match, not the state: a conversation the box wrote restores from its own record through the
    view and answers what a cold prefill answers"""
    cache = str(tmp_path / "cache")
    cold = write_records(cache, str(tmp_path / "writer.log"), PROMPTS[:2])[0]
    assert len(records(cache)) >= 1, f"precondition: no record on disk: {sorted(os.listdir(cache))}"

    log = str(tmp_path / "reader.log")
    server = make_completion_server(cache, log, env={
        "LLAMA_SERVER_MEM_LOG_MS": "200",
        "LLAMA_CACHE_OWN_INDEX_BYTES": str(4 << 20),
    })
    server.start()
    try:
        first = complete(server, PROMPTS[0])
        second = complete(server, PROMPTS[0])
        time.sleep(1.0)
    finally:
        server.stop()

    text = open(log).read()
    assert mem_figure_kib(text, "own index"), f"the [mem] line carries no own index figure:\n{text[-3000:]}"
    assert "could not be read back" not in text, (
        "the own record's tokens were read back and refused:\n" +
        "\n".join(l for l in text.splitlines() if "read back" in l))

    assert first["timings"]["cache_n"] > 0, (
        f"a conversation the box wrote was not restored: {first['timings']}")
    assert first["content"] == cold["content"], (
        f"the restore from an own view answered something else than a cold prefill: {first['content']!r} != {cold['content']!r}")
    assert second["content"] == cold["content"], (
        f"the second turn answered something else: {second['content']!r} != {cold['content']!r}")


def test_a_delta_record_of_an_own_view_resolves_after_a_restart(tmp_path):
    """A record's delta window is not parsed into the index: the index keeps its id, and the window is read back out
    of the record when a delta turn comes in for it after a restart. The delta answers what the full conversation
    answers."""
    env = {"LLAMA_SERVER_MEM_LOG_MS": "200", "LLAMA_CACHE_OWN_INDEX_BYTES": str(4 << 20)}
    cache_a = str(tmp_path / "a")
    server_a = delta_server(tmp_path / "a", disk=True, disk_mib=256, extra_env=env)
    server_a.start()
    try:
        conv = Conversation(server_a, "own-index")
        full = conv.turn(delta=False)
        assert full.status_code == 200, f"precondition: full turn failed: {full.text}"
        conv.add_user("Tell me a little more.")
        second = conv.turn(delta=True)
        assert second.status_code == 200, f"precondition: delta turn failed: {second.text}"
        time.sleep(0.3)
    finally:
        server_a.stop()

    cache_dir = os.path.join(cache_a, "cache")
    spills = glob.glob(os.path.join(cache_dir, "l2p-*.spill"))
    assert spills, f"precondition: the writer wrote no record: {sorted(os.listdir(cache_dir))}"

    server_b = delta_server(tmp_path / "b", disk=False, extra_env=env)
    server_b.slot_save_path = cache_dir
    server_b.cache_tier_disk_mib = 256
    server_b.start()
    try:
        # the delta names an id the previous process handed out: its record is only in this box's disk index
        conv.server = server_b
        conv.add_user("And one more, please.")
        full_history = list(conv.history)
        delta = conv.turn(delta=True)
        assert delta.status_code == 200, f"a delta on a disk record did not resolve: {delta.text}"
        state = delta.json().get("delta_state") or {}
        assert state.get("tier") not in (None, "gone"), f"a delta on a disk record did not resolve: {delta.text}"
        delta_content = delta.json()["choices"][0]["message"].get("content") or ""

        # the same conversation answered in full, on a cold server: the delta's output is that output
        cold = delta_server(tmp_path / "cold", disk=False, extra_env=env)
        cold.start()
        try:
            res = post(cold, body_bytes(full_history)[0])
            assert res.status_code == 200, f"the full request failed: {res.text}"
            full_content = res.json()["choices"][0]["message"].get("content") or ""
        finally:
            cold.stop()
        time.sleep(0.5)
        log = open(server_b.log_path).read()
    finally:
        server_b.stop()

    assert delta_content == full_content, (
        f"the delta from a disk view answered something else than the full request: {delta_content!r} != {full_content!r}")
    assert mem_figure_kib(log, "own index"), f"the [mem] line carries no own index figure:\n{log[-3000:]}"
    assert mem_figure_kib(log, "delta"), (
        f"the [mem] line counts no delta record bytes: the record's size is not measured:\n{log[-3000:]}")
