import glob
import json
import os
import re
import socket
import time

import pytest
from utils import *

# [pipeline-memory] the scheduler's long-lived structures are bounded by construction: the peer-forward dedup sets
# (fwd_sent/fwd_records), the per-entry session id lists and their log, the inline checkpoint copies an l2_write_job
# holds when the checkpoint store is absent, and the ETA dataset files. Every bound is read off /metrics or the disk,
# never a timing, and the answers are the same as with no bound at all.

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    HERE, "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
MORE = " Then the fox ran into the woods and found a small stream full of fish."


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def make_server(cache_dir: str, log: str, extra: list[str] | None = None, env: dict | None = None,
                cache_ram: int = 16) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 4
    sp.cache_ram = cache_ram
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
    sp.extra_args = list(extra or [])
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4, headers: dict | None = None) -> dict:
    res = server.make_request("POST", "/completion", headers=headers, data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "temperature": 0.0, "seed": 42})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def metrics(server: ServerProcess) -> dict[str, float]:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    out: dict[str, float] = {}
    for line in res.body.splitlines() if isinstance(res.body, str) else []:
        if line.startswith("#") or not line.strip():
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name.replace("llamacpp:", "")] = float(value)
        except ValueError:
            pass
    return out


def log_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def write_record(cache_dir: str, log: str) -> None:
    """a conversation on the owner's disk, written by the reply end and flushed by a clean stop"""
    os.makedirs(cache_dir, exist_ok=True)
    for i in range(4):
        server = make_server(cache_dir, f"{log}.{i}")
        server.start()
        try:
            complete(server, PROMPT)
            complete(server, "Hi.", n_predict=1)
        finally:
            server.stop()
        if glob.glob(os.path.join(cache_dir, "l2p-*.spill")):
            return
    pytest.fail(f"no record in {cache_dir}")


def test_the_forward_dedup_sets_are_bounded_and_outputs_match(tmp_path):
    owner_dir = str(tmp_path / "owner")
    reader_dir = str(tmp_path / "reader")
    # one conversation per turn of the loop: each restores from the owner's record, so its own later record is
    # forwarded to the owner (--cache-tier-peer-forward)
    prompts = [FOX * 2 + f" Story {i} by the river. " + MORE for i in range(10)]
    os.makedirs(owner_dir, exist_ok=True)
    seed = make_server(owner_dir, str(tmp_path / "w.log"))
    seed.start()
    try:
        for p in prompts:
            complete(seed, p, n_predict=1)
            complete(seed, "Hi.", n_predict=1)
    finally:
        seed.stop()
    assert len(glob.glob(os.path.join(owner_dir, "l2p-*.spill"))) >= 3, os.listdir(owner_dir)

    port = free_port()
    owner = make_server(owner_dir, str(tmp_path / "owner.log"),
                        ["--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    owner.start()
    reader = make_server(reader_dir, str(tmp_path / "reader.log"),
                         ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"],
                         env={"LLAMA_CACHE_FWD_BYTES": "512"})
    reader.start()
    outputs = []
    last = prompts[-1]
    try:
        ref = complete(owner, prompts[0])
        for i, base in enumerate(prompts):
            first = complete(reader, base)
            if i == 0:
                assert first["timings"]["cache_n"] > 0, f"no restore from the owner: {first['timings']}"
                assert first["content"] == ref["content"], "the reader's restored answer differs from the owner's"
            last = base + MORE
            got = complete(reader, last, n_predict=8)
            outputs.append(got["content"])

        deadline = time.time() + 20
        while time.time() < deadline and " - L2: forwarded " not in log_text(str(tmp_path / "reader.log")):
            time.sleep(0.05)
        assert " - L2: forwarded " in log_text(str(tmp_path / "reader.log")), "the reader forwarded nothing"

        m = metrics(reader)
        assert m.get("cache_fwd_records_entries", 0) > 0, f"the record dedup set is not reported: {m}"
        assert 0 < m["cache_fwd_records_bytes"] <= 512, f"record dedup set not bounded: {m['cache_fwd_records_bytes']}"
        assert 0 < m["cache_fwd_sent_bytes"] <= 512, f"window dedup set not bounded: {m['cache_fwd_sent_bytes']}"
    finally:
        reader.stop()
        owner.stop()

    # the forwarded records are whole: the owner restores the last one and answers as the reader did
    owner2 = make_server(owner_dir, str(tmp_path / "owner2.log"))
    owner2.start()
    try:
        again = complete(owner2, last, n_predict=8)
        assert again["timings"]["cache_n"] > 0, f"the forwarded record did not restore: {again['timings']}"
        assert again["content"] == outputs[-1]
    finally:
        owner2.stop()


def test_the_session_lists_and_the_sessions_log_stay_bounded(tmp_path):
    cache_dir = str(tmp_path / "cache")
    server = make_server(cache_dir, str(tmp_path / "s.log"), env={
        "LLAMA_CACHE_SESSIONS_ENTRY_BYTES": "256",
        "LLAMA_CACHE_SESSIONS_BYTES": "512",
        "LLAMA_CACHE_SESSIONS_LOG_BYTES": "1024",
        "LLAMA_CACHE_SIDE_LOG_BYTES": "1024",
    })
    server.start()
    try:
        # distinct conversations: each lands a record whose session log line grows the file past its cap
        last = None
        for i in range(80):
            prompt = FOX * 2 + f" Conversation number {i} about the river and the fox."
            last = complete(server, prompt, n_predict=1, headers={"X-Session-Id": f"session-{i:04d}"})
        m = metrics(server)
        assert "cache_sessions_entries" in m, f"the session caps are not reported: {m}"
        assert m["cache_sessions_max_entry_bytes"] <= 256, m
        assert m["cache_sessions_bytes"] <= 512, m
    finally:
        server.stop()

    logs = glob.glob(os.path.join(cache_dir, "sessions-*.log"))
    assert logs, f"no sessions log: {os.listdir(cache_dir)}"
    size = sum(os.path.getsize(p) for p in logs)
    # the log is rewritten from the live, capped entries: its size is the cap plus at most what the writer had queued
    assert size <= 1024 + 1024 + 512, f"the sessions log is {size} bytes, past its cap"


def test_the_session_lists_of_a_shared_preamble_are_capped(tmp_path):
    import test_cache_preamble_entry as pre

    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    server = pre.make_server(cache, str(tmp_path / "p.log"))
    server.server_metrics = True
    server.env = {**server.env,
                  "LLAMA_CACHE_SESSIONS_ENTRY_BYTES": "256",
                  "LLAMA_CACHE_SESSIONS_BYTES": "512",
                  "LLAMA_CACHE_SESSIONS_LOG_BYTES": "1024",
                  "LLAMA_CACHE_SIDE_LOG_BYTES": "1024"}
    server.start()
    try:
        x = pre.long_conversation(9, 4)
        pre.chat(server, x)
        pre.chat(server, pre.session(10))   # the first session pays the shared preamble
        x = pre.more(x, 901)
        pre.chat(server, x)
        for i in range(60):
            msgs = [{"role": "system", "content": pre.PREAMBLE}, {"role": "user", "content": f"question {i}"}]
            r = server.make_request("POST", "/v1/chat/completions", headers={"X-Session-Id": f"reader-{i:04d}"}, data={
                "messages": msgs, "tools": pre.TOOLS, "max_tokens": 2, "temperature": 0.0, "top_k": 1,
                "seed": 42, "ignore_eos": True, "cache_prompt": True,
            })
            assert r.status_code == 200, f"request {i} failed: {r.body}"
        m = metrics(server)
        assert m.get("cache_sessions_entries", 0) > 0, f"the preamble entry holds no session: {m}"
        assert m["cache_sessions_max_entry_bytes"] <= 256, f"one entry past its cap: {m}"
        assert m["cache_sessions_bytes"] <= 512, f"the entries' session lists past the global cap: {m}"
    finally:
        server.stop()


def test_the_inline_checkpoint_copies_of_a_write_job_are_counted(tmp_path):
    cache_dir = str(tmp_path / "cache")
    env = {
        "LLAMA_SERVER_CKPT_STORE": "0",          # the checkpoint store failed to open: states ride inline in the job
        "LLAMA_SERVER_L2_WRITE_STALL_MS": "250",  # a slow writer lets evictions pile up behind the one it is writing
    }
    server = make_server(cache_dir, str(tmp_path / "s.log"), env=env, cache_ram=1)
    server.start()
    peak = 0
    try:
        for i in range(8):
            complete(server, FOX * 2 + f" River scene {i} " + MORE, n_predict=1)
            time.sleep(0.05)
        m = metrics(server)
        peak = m.get("cache_ckpt_inline_peak_bytes", 0)
        assert peak > 0, f"inline checkpoint copies not counted: {m}"
    finally:
        server.stop()
    spills = glob.glob(os.path.join(cache_dir, "l2p-*.spill"))
    assert spills, "no record written"
    largest = max(os.path.getsize(p) for p in spills)
    # the RAM tier (1 MiB) plus one snapshot larger than the whole tier: spill() admits one such job when nothing
    # else is staged, so the bound is the tier plus the largest single copy, not the size of the backlog
    assert peak <= 1024 * 1024 + largest, f"inline copies {peak} past the tier plus one record ({largest})"



def test_the_eta_dataset_rotates_and_stays_under_its_total_cap(tmp_path):
    cache_dir = str(tmp_path / "cache")
    server = make_server(cache_dir, str(tmp_path / "e.log"), env={
        "LLAMA_SERVER_ETA_DATASET_FILE_BYTES": "2048",
        "LLAMA_SERVER_ETA_DATASET_TOTAL_BYTES": "8192",
    })
    server.start()
    try:
        for i in range(40):
            complete(server, FOX * 2 + f" eta question {i} about the river.", n_predict=1)
        time.sleep(0.5)
    finally:
        server.stop()

    files = sorted(glob.glob(os.path.join(cache_dir, "eta-dataset", "eta-*.jsonl")))
    assert len(files) >= 2, f"the dataset did not rotate: {[os.path.basename(f) for f in files]}"
    lines = []
    for f in files:
        with open(f) as fh:
            lines += [l for l in fh if l.strip()]
    assert lines, "the dataset is empty"
    biggest_line = max(len(l) for l in lines)
    sizes = [os.path.getsize(f) for f in files]
    assert max(sizes) <= 2048 + biggest_line, f"a dataset file grew past its rotation size: {sizes}"
    assert sum(sizes) <= 8192 + 2048 + biggest_line, f"the dataset grew past its total cap: {sizes}"
    recs = [json.loads(l) for l in lines]
    assert any(r.get("ev") == "act" for r in recs), "the dataset holds no act record"
