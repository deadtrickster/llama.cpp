import json
import os
import re
import pytest
from utils import *

# [ingest] the ring changes how a chat body becomes tokens, never which cached state serves it. A's record is on the
# disk tier and the only seat holds B, which shares A's preamble: A's next turn restores the same depth with
# ingest on and off, keyed or not, after a restart or through a byte-match hit

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "../../../models/templates/Qwen4-35B-A3B.jinja"
N_PREDICT = 4

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
MILL = "A keeper mended the lock on the old mill gate while the river ran high and cold. "
SNOW = "The mountain path was buried under fresh snow and the climbers turned back at noon. "

SYSTEM = "You are a careful assistant. " + FOX * 12

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")


def make_server(cache_dir: str, log: str, ingest: bool) -> ServerProcess:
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
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = N_PREDICT
    sp.jinja = True
    sp.chat_template_file = TEMPLATE
    sp.kv_unified = True
    sp.log_path = log
    sp.cache_ram = 64
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_record_shape = "grouped"
    sp.cache_group_tokens = 32
    sp.cache_wt_tokens = 32
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_INGEST": "1" if ingest else "0"}
    return sp


TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def chat(server: ServerProcess, messages: list[dict], key: str | None) -> dict:
    headers = {"X-Session-Id": key} if key is not None else None
    # an agent's layout: fixed fields, then the messages, so a keyed next turn extends the previous body's bytes
    r = server.make_request("POST", "/v1/chat/completions", data={
        "tools": TOOLS, "messages": messages, "max_tokens": N_PREDICT, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "cache_prompt": True,
    }, headers=headers)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def conv(user: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def run(tmp_path, tag: str, ingest: bool, keyed: bool, restart: bool = True) -> tuple[int, int, str]:
    cache = str(tmp_path / f"cache-{tag}")
    os.makedirs(cache, exist_ok=True)
    log = str(tmp_path / f"server-{tag}.log")

    a_msgs = conv("Summarise the river report. " + MILL * 40)
    b_msgs = conv("Describe the mountain. " + SNOW * 8)

    server = make_server(cache, log, ingest)
    if not restart:
        # no RAM tier: A's state leaves the seat for the disk tier only, and the byte match keeps A's tokens. The
        # test vocab has no template tokens, so only a prompt tokenized per part lets the tail path hit
        server.cache_ram = 0
        server.chat_input_special = False
    server.start()
    try:
        a1 = chat(server, a_msgs, "conv-a" if keyed else None)
        time.sleep(1.0)
        # A's next turn is a tool round, which the byte match takes as a tail
        a_msgs2 = a_msgs + [{"role": "assistant", "reasoning_content": "", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "read", "arguments": json.dumps({"path": "mill.txt"})}}]},
                            {"role": "tool", "tool_call_id": "call_1", "content": "And the mill? " + MILL * 2}]
        if restart:
            server.stop()
            server = make_server(cache, log + ".2", ingest)
            server.start()
        # B shares A's preamble and takes the only seat
        chat(server, b_msgs, "conv-b" if keyed else None)
        time.sleep(1.0)
        a2 = chat(server, a_msgs2, "conv-a" if keyed else None)
        stats = server.make_request("GET", "/ingest/stats").body if ingest else {}
    finally:
        server.stop()

    text = open(log + (".2" if restart else ""), encoding="utf-8", errors="replace").read()
    if ingest:
        assert stats.get("requests", 0) >= 2, "precondition: the requests did not go through the ingest ring"
        if keyed and not restart:
            assert stats.get("hits", 0) >= 1, "precondition: A's next turn was not a byte-match hit"
    return a1["usage"]["prompt_tokens"], a2["timings"]["cache_n"], text


@pytest.mark.parametrize("keyed,restart", [(True, True), (False, True), (True, False)])
def test_ingest_restores_the_disk_record_like_the_full_path(tmp_path, keyed, restart):
    n_a1, off_cache_n, off_log = run(tmp_path, "off", ingest=False, keyed=keyed, restart=restart)
    _, on_cache_n, on_log = run(tmp_path, "on", ingest=True, keyed=keyed, restart=restart)
    print(f"A's first prompt {n_a1} tokens; A's next turn reused {off_cache_n} without ingest, {on_cache_n} with it")

    assert RESTORED.search(off_log), "precondition: without ingest A's next turn restored nothing from the disk tier"
    assert off_cache_n >= n_a1 - 64, f"precondition: without ingest A reused only {off_cache_n} of {n_a1} tokens"
    assert RESTORED.search(on_log), "with ingest A's next turn never restored its disk record"
    assert on_cache_n == off_cache_n, f"with ingest A's next turn reused {on_cache_n} tokens, without it {off_cache_n}"
