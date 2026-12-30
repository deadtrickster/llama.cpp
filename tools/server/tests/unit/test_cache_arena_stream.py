import os
import re
import threading
import time

import pytest
import requests
from utils import *
from unit.test_cache_release_reprefill import make_server, kill, SYSTEM, FOX, SNOW

# A strict state arena full of checkpoint states. A write-through that stages its record there waits for room that
# only a landed record gives back: the sequences it would release keep their cells and a new conversation never
# gets one. The write goes to the disk through the direct-write buffers instead, so it lands with the arena full.

CANNOT_STAGE = re.compile(r"cannot stage [0-9.]+ MiB")
STREAMED = re.compile(r"\[stream\] no room in the state arena for [0-9.]+ MiB of a grouped write-through: (\d+) tokens")
KEPT = "its cells are kept and the eviction stays not now"
TOPICS = [FOX, SNOW, "A red kite circled over the barley field while the tractor turned at the hedge. ",
          "The tide went out past the harbour wall and left the boats leaning on the mud. "]


def _server(tmp_path, args: list[str], env: dict | None = None, **kw) -> tuple[ServerProcess, str]:
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)   # a case may restart the server on a tier an earlier one wrote
    log = str(tmp_path / "server.log")
    env = {"LLAMA_SERVER_RELEASE_STALL_MS": "1500", "LLAMA_SERVER_MEM_LOG_MS": "1000", **(env or {})}
    sp = make_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", "--seq-max", "4", *args, env=env,
                     n_slots=4, n_ctx=8192, override_kv="qwen4exp.context_length=int:4096", cache_ram=0,
                     cache_wt_tokens=0, n_ctx_checkpoints=4, checkpoint_min_step=128)
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp, log


def _conv(sp: ServerProcess, i: int) -> dict:
    r = sp.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "system", "content": f"Rules {i}. " + SYSTEM},
                     {"role": "user", "content": f"Q{i}. " + TOPICS[i % 4] * 40}],
        "n_predict": 8, "cache_prompt": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body


def _fill_and_take_over(sp: ServerProcess, log: str) -> tuple[bool, str, int]:
    """four conversations fill the four sequences and the arena with their checkpoint states; a fifth needs one of
    their sequences, whose record has to land before its cells change hands"""
    def conv(i: int):
        _conv(sp, i)

    ts = [threading.Thread(target=conv, args=(i,), daemon=True) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    mark = len(open(log, errors="replace").read())

    done = []
    taker = threading.Thread(target=lambda: done.append(sp.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "system", "content": "Other rules entirely. " + SYSTEM},
                     {"role": "user", "content": "Another topic. " + SNOW * 30}],
        "n_predict": 8, "cache_prompt": True}, timeout=60)), daemon=True)
    taker.start()
    taker.join(timeout=30)
    time.sleep(1)
    text = open(log, errors="replace").read()[mark:]
    ok = bool(done) and done[0].status_code == 200
    return ok, text, mark


@pytest.mark.parametrize("mode", ["strict", "mem_static"])
def test_a_full_arena_still_lands_the_record_that_frees_it(tmp_path, mode):
    if mode == "strict":
        sp, log = _server(tmp_path, [], {"LLAMA_STATE_BUF_ARENA_MIB": "16", "LLAMA_STATE_BUF_ARENA_STRICT": "1"})
    else:
        sp, log = _server(tmp_path, ["--mem-static", "--state-arena-mib", "16", "--pool-static",
                                     "--kv-unified-per-slot", "4096"])
    sp.start()
    again = []
    try:
        ok, text, _ = _fill_and_take_over(sp, log)
        if ok:
            # each of the four again: the one whose sequence went is read back from what was streamed to the disk
            again = [_conv(sp, i)["timings"] for i in range(4)]
    finally:
        kill(sp)
    full = open(log, errors="replace").read()

    # precondition: the arena was full when the records were wanted
    assert CANNOT_STAGE.search(full) or STREAMED.search(full), "the arena never ran out: nothing was tested"
    assert ok, "the new conversation never got a sequence"
    assert KEPT not in text, "a released sequence kept its cells: its record could not be staged"
    n_skip = len(CANNOT_STAGE.findall(text))
    assert n_skip < 20, f"{n_skip} write-throughs skipped for the arena after the takeover began"
    for t in again:
        assert t["cache_n"] >= 0.9 * (t["cache_n"] + t["prompt_n"]), f"a conversation was prefilled again: {t}"


def _files(d: str) -> dict:
    out = {}
    for root, _, names in os.walk(d):
        for n in names:
            # the tier's own files; delta stubs and the eta dataset carry ids and times of their own
            if not n.startswith(("l2p-", "pkp-", "pkc-")):
                continue
            p = os.path.join(root, n)
            with open(p, "rb") as f:
                # the delta header names the turn by its response id, which is random per run
                out[os.path.relpath(p, d)] = re.sub(rb"chatcmpl-[A-Za-z0-9]{32}", b"chatcmpl-" + b"x" * 32, f.read())
    return out


def _mtp_server(cache_dir: str, log: str, env: dict) -> ServerProcess:
    """a hybrid with an MTP drafter: the draft's own rows and tail go in the record beside the target's"""
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_slots = 1
    sp.n_predict = 8
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 3
    sp.n_threads = 2
    sp.cache_ram = 0
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 32
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_min_step = 128
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_ARG_DELTA_DURABLE_MS": "0", **env}
    sp.extra_args = ["--cache-tier-write-at-reply-end", "off", "--seq-max", "1"]
    return sp


@pytest.mark.parametrize("model", ["hybrid", "mtp"])
def test_a_streamed_write_through_writes_the_staged_bytes(tmp_path, model):
    """the same conversation written twice, staged and streamed (LLAMA_SERVER_L2_WT_STREAM=1), when a new one takes
    its only sequence: the records, the row packs and the checkpoint states are the same files, byte for byte"""
    files = {}
    for name, env in (("staged", {}), ("streamed", {"LLAMA_SERVER_L2_WT_STREAM": "1"})):
        cache_dir = str(tmp_path / name)
        os.makedirs(cache_dir)
        log = str(tmp_path / f"{name}.log")
        if model == "mtp":
            sp = _mtp_server(cache_dir, log, env)
        else:
            sp = make_server(cache_dir, log, "--cache-tier-write-at-reply-end", "off", "--seq-max", "1", env=env, n_ctx=4096,
                             override_kv="qwen4exp.context_length=int:4096", cache_ram=0, n_ctx_checkpoints=4,
                             checkpoint_min_step=128, cache_wt_tokens=0)
        if name == "staged" and os.environ.get("LLAMA_ARENA_STAGED_BIN"):
            sp.server_path = os.environ["LLAMA_ARENA_STAGED_BIN"]   # another build's staged files, for an A/B
        sp.start()
        try:
            if model == "mtp":
                p1 = SYSTEM + "Q. " + FOX * 30
                r = sp.make_request("POST", "/completion", data={"prompt": p1, "n_predict": 8, "cache_prompt": True,
                                                                  "temperature": 0.0})
                assert r.status_code == 200, r.body
                r = sp.make_request("POST", "/completion", data={"prompt": p1 + r.body["content"] + " And then? " + SNOW * 5,
                                                                  "n_predict": 8, "cache_prompt": True, "temperature": 0.0})
                assert r.status_code == 200, r.body
                assert r.body["timings"].get("draft_n", 0) > 0, "no draft: the MTP context never ran"
                r = sp.make_request("POST", "/completion", data={"prompt": "Another topic. " + SNOW * 8,
                                                                  "n_predict": 4, "cache_prompt": True, "temperature": 0.0})
                assert r.status_code == 200, r.body
            else:
                # one turn: a second launch saves the first while its seat is busy, which only the staged path writes
                first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 30 + SNOW * 5}]
                r = sp.make_request("POST", "/v1/chat/completions", data={"messages": first, "n_predict": 8,
                                                                           "cache_prompt": True})
                assert r.status_code == 200
                # the only sequence goes to another conversation: the first is written as it leaves
                r = sp.make_request("POST", "/v1/chat/completions", data={"messages": [
                    {"role": "user", "content": "Another topic. " + SNOW * 8}], "n_predict": 4, "cache_prompt": True})
                assert r.status_code == 200
            time.sleep(1)
        finally:
            kill(sp)
        text = open(log, errors="replace").read()
        assert ("[stream]" in text) == (name == "streamed"), f"{name}: the write path was not the one asked for"
        files[name] = _files(cache_dir)

    staged, streamed = files["staged"], files["streamed"]
    assert any(n.endswith(".spill") for n in staged), "nothing was written"
    assert any(n.startswith("pkp-") for n in staged) and any(n.startswith("pkc-") for n in staged), sorted(staged)
    assert sorted(staged) == sorted(streamed), (sorted(staged), sorted(streamed))
    for n in staged:
        assert staged[n] == streamed[n], f"{n} differs ({len(staged[n])} vs {len(streamed[n])} bytes)"


GAP_BUDGET_S = 0.5   # a CPU decode step is a few ms; a streamed pass of 200 ms per group held on the loop is seconds


def test_a_streamed_pass_leaves_the_decode_loop_running(tmp_path):
    """the arena fills while a generation decodes, and every streamed group takes 200 ms to land. Conversations
    that need the generation's neighbours' sequences have their records streamed: no gap between its tokens near
    the length of those writes"""
    sp, log = _server(tmp_path, [], {"LLAMA_STATE_BUF_ARENA_MIB": "16", "LLAMA_STATE_BUF_ARENA_STRICT": "1",
                                     "LLAMA_SERVER_L2_GROUP_DELAY_MS": "200"}, n_predict=None)
    sp.start()
    stamps = []
    try:
        def generate():
            # every event stamped as it arrives: iter_lines' default 512-byte chunks would batch them
            res = requests.post(sp.make_url("/completion"), json={
                "prompt": "Rules 0. " + SYSTEM + "Q0. " + TOPICS[0] * 40, "n_predict": 6000, "ignore_eos": True,
                "stream": True, "cache_prompt": True}, stream=True, timeout=600)
            for line in res.iter_lines(chunk_size=1):
                if line.startswith(b"data: "):
                    stamps.append(time.time())

        gen = threading.Thread(target=generate, daemon=True)
        gen.start()
        deadline = time.time() + 60
        while len(stamps) < 20 and time.time() < deadline:
            time.sleep(0.01)
        t0 = time.time()
        # three neighbours fill the other sequences and the arena; two more take their sequences
        for i in range(1, 6):
            _conv(sp, i)
        t1 = time.time()
    finally:
        kill(sp)
    text = open(log, errors="replace").read()

    assert "[stream]" in text, "precondition: no pass was streamed past the full arena"
    window = [t for t in stamps if t0 <= t <= t1]
    assert len(window) > 5, f"precondition: the generation did not run across the takeovers ({len(window)} tokens)"
    gaps = [b - a for a, b in zip(window, window[1:])]
    assert max(gaps) < GAP_BUDGET_S, f"the decode loop stood still {max(gaps) * 1000:.0f} ms while a pass was streamed"


def test_a_forwarded_record_lands_past_the_full_arena(tmp_path):
    """four conversations a peer owns, continued here with the arena full of their checkpoint states. A fifth needs
    one of their sequences: its record goes to the owner without staging, and the cells change hands"""
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    owner_dir = str(tmp_path / "owner")
    os.makedirs(owner_dir)

    def owner_server(log: str, extra: list[str]) -> ServerProcess:
        o = make_server(owner_dir, log, *extra, n_slots=4, n_ctx=8192, override_kv="qwen4exp.context_length=int:4096",
                        cache_ram=0, cache_wt_tokens=0, n_ctx_checkpoints=4, checkpoint_min_step=128)
        return o

    # the owner writes the four conversations and stops: its records are what the reader restores from
    o = owner_server(str(tmp_path / "w.log"), ["--seq-max", "4"])
    o.start()
    try:
        for i in range(4):
            _conv(o, i)
    finally:
        o.stop()

    o = owner_server(str(tmp_path / "owner.log"),
                     ["--seq-max", "4", "--cache-tier-serve", f"127.0.0.1:{port}", "--cache-tier-serve-ingest"])
    o.start()
    try:
        reader_dir = tmp_path / "reader"
        sp, log = _server(reader_dir, ["--cache-tier-peer-url", f"http://127.0.0.1:{port}", "--cache-tier-peer-forward"],
                          {"LLAMA_STATE_BUF_ARENA_MIB": "8", "LLAMA_STATE_BUF_ARENA_STRICT": "1"})
        sp.start()
        try:
            restored = []
            for i in range(4):
                # restored from the owner, then a long next turn: the owner's conversation, its checkpoints here
                first = _conv(sp, i)
                restored.append(first["timings"])
                r = sp.make_request("POST", "/v1/chat/completions", data={
                    "messages": [{"role": "system", "content": f"Rules {i}. " + SYSTEM},
                                 {"role": "user", "content": f"Q{i}. " + TOPICS[i % 4] * 40},
                                 {"role": "assistant", "content": first["choices"][0]["message"]["content"]},
                                 {"role": "user", "content": "More. " + TOPICS[(i + 1) % 4] * 25}],
                    "n_predict": 8, "cache_prompt": True}, timeout=120)
                assert r.status_code == 200, r.body
            mark = len(open(log, errors="replace").read())
            try:
                r = sp.make_request("POST", "/v1/chat/completions", data={
                    "messages": [{"role": "system", "content": "Other rules entirely. " + SYSTEM},
                                 {"role": "user", "content": "Another topic. " + SNOW * 30}],
                    "n_predict": 8, "cache_prompt": True}, timeout=30)
                ok = r.status_code == 200
            except requests.exceptions.ReadTimeout:
                ok = False
            time.sleep(1)
            text = open(log, errors="replace").read()[mark:]
        finally:
            kill(sp)
    finally:
        o.stop()

    full = open(log, errors="replace").read()
    owner_text = open(str(tmp_path / "owner.log"), errors="replace").read()
    assert any(t["cache_n"] > 0 for t in restored), f"precondition: nothing came from the owner: {restored}"
    assert CANNOT_STAGE.search(full) or "[stream]" in full, "precondition: the arena never ran out"
    assert ok, "the new conversation never got a sequence"
    assert KEPT not in text, "a released sequence kept its cells: its forwarded record could not be staged"
    assert "took a forwarded record" in owner_text, "no record reached the owner"
