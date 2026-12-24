import os
import re
import time

import pytest
from utils import *

# A hybrid model resumes only where a state was taken. Three restore costs that buy nothing:
# a match a few tokens deep that reads whole states (--cache-tier-restore-min-tokens), a restore below the tip that
# reads every state the record names when one is used (--cache-tier-restore-ckpt-lcp), and a cache_prompt:false request
# that restores and writes although it prefills from the top.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

SYSTEM = "You are a careful assistant with a long and detailed set of instructions. " * 4
OTHER_SYSTEM = "Completely unrelated rules about gardening, soil, and the watering of tomatoes. " * 4
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

RESTORED = re.compile(r"restored (\d+) checkpoint states? with the entry")
LEAVES = re.compile(r"the request leaves this \d+-token record at \d+: reading the checkpoint states at (-?\d+) and (-?\d+) only")


def make_server(cache_dir: str, log: str, *args: str, **kw) -> ServerProcess:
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
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(args)
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def chat(server: ServerProcess, messages: list[dict], cache_prompt: bool = True) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "n_predict": 8, "cache_prompt": cache_prompt})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def tokens(server: ServerProcess, messages: list[dict]) -> int:
    res = server.make_request("POST", "/apply-template", data={"messages": messages})
    assert res.status_code == 200
    res = server.make_request("POST", "/tokenize", data={"content": res.body["prompt"], "parse_special": True})
    assert res.status_code == 200
    return len(res.body["tokens"])


def shared_preamble(cache_dir: str, log: str, *args: str) -> tuple[dict, int, str]:
    """A conversation under SYSTEM, one under OTHER_SYSTEM that takes the only seat, then a new conversation
    under SYSTEM: it shares the preamble with the first and nothing past it."""
    server = make_server(cache_dir, log, *args)
    server.start()
    try:
        first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "First question. " + FOX}]
        chat(server, first)
        chat(server, [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Weeds? " + FOX}])
        third = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Another topic: snow on a pass."}]
        n_pre = tokens(server, [{"role": "system", "content": SYSTEM}])
        out = chat(server, third)
        time.sleep(0.3)
    finally:
        server.stop()
    return out, n_pre, open(log).read()


def test_restore_min_tokens_zero_restores_the_preamble(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    out, n_pre, _ = shared_preamble(cache_dir, str(tmp_path / "server.log"))
    assert out["timings"]["cache_n"] >= n_pre - 4, (out["timings"], n_pre)


def test_restore_min_tokens_above_the_shared_depth_prefills(tmp_path):
    """The only match is the preamble; a threshold above its depth turns the restore into a prefill."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    out, n_pre, text = shared_preamble(cache_dir, str(tmp_path / "server.log"),
                                       "--cache-tier-restore-min-tokens", "400")
    assert out["timings"]["cache_n"] < n_pre // 2, (out["timings"], n_pre)


def test_restore_min_tokens_below_the_shared_depth_still_restores(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    out, n_pre, _ = shared_preamble(cache_dir, str(tmp_path / "server.log"),
                                    "--cache-tier-restore-min-tokens", "16")
    assert n_pre > 16
    assert out["timings"]["cache_n"] >= n_pre - 4, (out["timings"], n_pre)


def run_branch(cache_dir: str, log: str, *args: str) -> tuple[list[dict], str]:
    """A conversation that grows over several turns (a state per turn), pushed to the disk tier by another
    conversation and a restart, then a branch off its second turn: the request leaves the record below its tip."""
    turns = ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]
    server = make_server(cache_dir, log, *args)
    server.start()
    try:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX}]
        for t in turns:
            r = chat(server, messages)
            messages = messages + [{"role": "assistant", "content": r["choices"][0]["message"]["content"]},
                                   {"role": "user", "content": t}]
        chat(server, messages)
        chat(server, [{"role": "system", "content": OTHER_SYSTEM}, {"role": "user", "content": "Weeds? " + FOX}])
    finally:
        server.stop()

    server = make_server(cache_dir, log, *args)
    server.start()
    try:
        branch = messages[:4] + [{"role": "user", "content": "A different second question about the hills."}]
        out = [chat(server, branch)]
        time.sleep(0.3)
    finally:
        server.stop()
    return out, open(log).read()


def test_a_restore_below_the_tip_reads_two_states(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    out_one, text_one = run_branch(cache_dir, str(tmp_path / "one.log"))

    cache_dir2 = str(tmp_path / "cache2")
    os.makedirs(cache_dir2)
    out_all, text_all = run_branch(cache_dir2, str(tmp_path / "all.log"), "--no-cache-tier-restore-ckpt-lcp")

    all_counts = [int(n) for n in RESTORED.findall(text_all)]
    one_counts = [int(n) for n in RESTORED.findall(text_one)]
    if not all_counts or max(all_counts) < 2:
        pytest.skip(f"no multi-state disk restore happened on this fixture: {all_counts}")

    assert LEAVES.search(text_one), "the single-state read was not taken"
    # the resume point and the preamble's state, of the record's several
    assert one_counts and max(one_counts) <= 2 < max(all_counts), (one_counts, all_counts)
    # the same resume depth and the same reply either way
    assert out_one[0]["timings"]["cache_n"] == out_all[0]["timings"]["cache_n"]
    assert out_one[0]["choices"][0]["message"]["content"] == out_all[0]["choices"][0]["message"]["content"]


def test_cache_prompt_false_neither_restores_nor_writes(tmp_path):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Q. " + FOX * 2}]
        chat(server, messages)  # cached: a record exists for the next request to find
        time.sleep(2.0)  # its writes land before the window this test reads
        before = open(log).read()
        n_written = before.count("wrote through")
        out = chat(server, messages, cache_prompt=False)
        out2 = chat(server, messages, cache_prompt=False)
        time.sleep(0.5)
        text = open(log).read()[len(before):]
    finally:
        server.stop()
    assert out["timings"]["cache_n"] == 0, out["timings"]
    assert out2["timings"]["cache_n"] == 0, out2["timings"]
    assert " - L2: reading" not in text, text[-2000:]
    assert not RESTORED.search(text), text[-2000:]
    # the seat's earlier conversation is saved once when the first of them takes the seat; their own state is not
    assert "prompt_write:" not in text, text[-2000:]
    assert text.count("wrote through") <= 1, text[-2000:]
    assert n_written > 0
