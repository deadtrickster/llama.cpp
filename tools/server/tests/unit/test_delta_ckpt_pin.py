import hashlib
import json
import os
import re
import threading
import time

import pytest
import requests

from utils import *

# [delta] a delta turn's probe finds a checkpoint state at a depth; the turn is admitted and may wait for a seat.
# While it waits, checkpoint tiering and seat reuse must leave that checkpoint alone, and the restore must land at
# or above the probed depth rather than fall to an older checkpoint.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

PROBED = re.compile(r"\[delta\] \S+ -> \S+: hit (\S+) depth (\d+) gap \d+")
PINNED = re.compile(r"\[delta\] pinned the state at (\d+) tokens \(pin \d+\): (\d+) prompt\(s\), (\d+) checkpoint\(s\)")
RESTORED = re.compile(r"\[delta\] restore landed at (\d+) tokens, at or above the probed depth (\d+)")
CKPT_RESTORE = re.compile(r"restored context checkpoint \(pos_min = -?\d+, pos_max = -?\d+, n_tokens = (\d+), n_past = (\d+)")
RECORD_DEPTH = re.compile(r"\[n=(\d+), \d+ B\]")
STAMP = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def stamp(line: str) -> float:
    m = STAMP.match(line)
    assert m, line
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000 + int(m.group(4)) / 1000000


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 2
    sp.n_ctx = 32768
    sp.override_kv = "qwen4exp.context_length=int:32768"
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = -1
    sp.jinja = True
    sp.chat_template = TEMPLATE
    # production's cache-tier flags (darwin-fork): cache-tier-dir, key-legacy-ctx, read-workers; the rest are defaults
    sp.slot_save_path = cache_dir
    sp.cache_dirs = [cache_dir]
    sp.extra_args = ["--cache-tier-key-legacy-ctx", "528384", "--cache-tier-read-workers", "8"]
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "100000",
               "LLAMA_ARG_CACHE_TIER_WT_PERMIT_MIB": "1024", "LLAMA_ARG_CACHE_TIER_WT_STAGE_MIB": "256"}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def delta_body(messages: list, **after):
    s = '{"model":"x","messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 2, "temperature": 0, **after}
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    b = s.encode()
    return b, hashlib.sha256(b[:end]).hexdigest()


def post(s: ServerProcess, body: bytes, session: str, timeout: float = 120):
    return requests.post(s.make_url("/v1/chat/completions"), data=body, timeout=timeout,
                         headers={"Content-Type": "application/json", "X-Session-Id": session})


def run_delta(tmp_path, **server_kw) -> str:
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "server.log")
    s = make_server(cache, log, **server_kw)
    s.start(timeout_seconds=300)
    try:
        history = [
            {"role": "system", "content": "You are a careful assistant. " * 24},
            {"role": "user", "content": "A. " + FOX * 560},
        ]
        b1, h1 = delta_body(history, max_tokens=2, id_slot=0)
        r1 = post(s, b1, "delta-pin-a", timeout=300)
        assert r1.status_code == 200, r1.text
        st1 = r1.json()["delta_state"]
        assert st1["response_id"], st1

        # B takes seat 1: A's next delta is forced onto seat 1 and waits there while its probe hits seat 0's state
        b_prompt = "B. " + FOX * 40
        b_body = json.dumps({"model": "x", "messages": [{"role": "user", "content": b_prompt}],
                             "n_predict": 24, "temperature": 0, "ignore_eos": True,
                             "cache_prompt": True, "id_slot": 1}).encode()
        out = {}

        def run_b():
            out["r"] = post(s, b_body, "delta-pin-b", timeout=300)

        t = threading.Thread(target=run_b)
        t.start()
        time.sleep(0.6)

        # the tail's assistant text is not the generated reply: the delta prompt diverges where the reply starts,
        # so the probe resumes from a checkpoint below the seat's tip instead of the live prefix
        tail = [{"role": "assistant", "content": "Short."}, {"role": "user", "content": "And then?"}]
        b2, _ = delta_body(tail, previous_response_id=st1["response_id"], conversation_hash=h1, id_slot=1)
        r2 = post(s, b2, "delta-pin-a", timeout=300)
        t.join(timeout=300)
        assert out["r"].status_code == 200, out["r"].text
        assert r2.status_code == 200, r2.text
    finally:
        s.stop()

    return open(log, errors="replace").read()


def check_wait_and_restore(text: str) -> int:
    probed = PROBED.findall(text)
    pinned = PINNED.findall(text)
    restored = RESTORED.findall(text)
    ckpts = CKPT_RESTORE.findall(text)
    assert probed, f"no delta probe line in the log:\n{text[-4000:]}"
    assert pinned, f"no delta pin line in the log:\n{text[-4000:]}"
    depth = int(pinned[-1][0])
    assert int(pinned[-1][2]) >= 1, f"the probed depth {depth} was not a checkpoint: {pinned[-1]}"
    assert probed[-1][0] == "seat", f"the probe did not hit a seat: {probed[-1]}"
    assert int(probed[-1][1]) == depth, f"probe depth {probed[-1][1]} != pinned depth {depth}"
    assert restored, f"no restore landed line; log tail:\n{text[-5000:]}"
    landed, want = int(restored[-1][0]), int(restored[-1][1])
    assert landed == want == depth, f"restore landed at {landed}, probed {want}, pinned {depth}"
    assert any(int(n) >= depth and int(n_past) >= depth for n, n_past in ckpts), (
        f"no context checkpoint restore at or above the pinned depth {depth}: {ckpts[-6:]}")
    lines = text.splitlines()
    pin_at = next((i for i, line in enumerate(lines) if "[delta] pinned the state" in line), None)
    restore_at = next((i for i, line in enumerate(lines) if "[delta] restore landed" in line), None)
    assert pin_at is not None and restore_at is not None and pin_at < restore_at, (pin_at, restore_at)
    assert stamp(lines[restore_at]) - stamp(lines[pin_at]) >= 1.0, (
        "the delta did not wait for B's seat while pinned:\n" + "\n".join(lines[pin_at:restore_at]))
    assert any("restored context checkpoint" in line for line in lines[pin_at:restore_at]), (
        "the restore did not wait for a seat while the delta was pinned:\n" + "\n".join(lines[pin_at:restore_at]))
    assert any("selected slot by id (1)" in line for line in lines), "the delta was not forced onto seat 1"
    return depth


def test_a_seat_held_delta_copies_the_pinned_checkpoint(tmp_path):
    """the probed state stays resident on seat 0 while the delta waits on seat 1: the restore must use the copied
    pinned checkpoint, not a record"""
    text = run_delta(tmp_path, seq_max=3)
    depth = check_wait_and_restore(text)
    lines = text.splitlines()
    assert any(f"[delta] using the pinned checkpoint at n_tokens = {depth} " in line for line in lines), (
        f"the pinned checkpoint at {depth} was not copied to the task's seat:\n" + "\n".join(
            line for line in lines if "[delta]" in line))
    assert "seq_evict" not in text, "seat 0 was evicted before the restore; this case is the seat-held one"


def test_an_evicted_seat_delta_carries_the_checkpoint_in_the_record(tmp_path):
    """seat 0 is evicted before the restore, so its last RAM copy leaves; the record must carry the end-of-turn
    checkpoint and the restore must still land at the probed depth"""
    text = run_delta(tmp_path)
    depth = check_wait_and_restore(text)
    lines = text.splitlines()
    assert any("seq_evict" in line and "saved to the prompt cache" in line for line in lines), (
        "seat 0 was not evicted before the restore:\n" + "\n".join(line for line in lines if "seq_evict" in line))
    assert depth in {int(n) for n in RECORD_DEPTH.findall(text)}, (
        f"the end-of-turn checkpoint {depth} is not in any record's depths:\n" + "\n".join(
            line for line in lines if "record depths" in line))
