import os
import re
import time

import pytest
from utils import *

# A template that renders its own head before the first message - a reasoning-effort line and the tools block -
# gives every conversation with the same tools a shared prefix that ends inside no message. Production (qwen4,
# letibot): the head ended at 25,621 tokens, the first system message differed right after it, and a new session
# resumed from 0 or 8,192 because no state sat at the head's end.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# tools first, then the messages: the shape of the qwen4 template letibot's prompts go through
TEMPLATE = ("{% if tools %}head: {% for t in tools %}{{ t | tojson }}\n{% endfor %}end of tools\n{% endif %}"
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:")
# the same without a head: the boundary must not appear
TEMPLATE_NO_HEAD = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

TOOLS = [{"type": "function", "function": {
    "name": f"tool_{i}", "description": "Look up the weather and the river level for a town. ",
    "parameters": {"type": "object", "properties": {"town": {"type": "string"}}}}} for i in range(2)]

SYS_A = "You are assistant A. Session alpha, scratch path /tmp/alpha. "
SYS_B = "You are assistant B. Session bravo, scratch path /tmp/bravo. "
OTHER = "Unrelated rules about gardening and the watering of tomatoes. "
USER = "What is the weather by the river today?"

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")
SNAPSHOT_SLOTS = re.compile(
    r"\[in-pass checkpoint\] (\d+) column\(s\) asked, snapshot planes ([\d.]+) MiB \((\d+) slot\(s\) the model allows\)")
SNAP_MAX = re.compile(r"in-pass checkpoints: (\d+) snapshot\(s\) per decode")


def make_server(cache_dir: str, log: str, template: str) -> ServerProcess:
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
    sp.n_batch = 16
    sp.n_ubatch = 16
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 64
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 4096
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = template
    sp.log_path = log
    # the fixture's context is 256 tokens: a head of this size stands in for production's 25k
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_CHAT_HEAD_MIN": "48"}
    return sp


def chat(server: ServerProcess, system: str, tools: list | None) -> dict:
    data = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": USER}],
            "n_predict": 4, "cache_prompt": True}
    if tools:
        data["tools"] = tools
    res = server.make_request("POST", "/v1/chat/completions", data=data)
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def head_tokens(server: ServerProcess) -> int:
    res = server.make_request("POST", "/apply-template", data={
        "messages": [{"role": "system", "content": SYS_A}, {"role": "user", "content": USER}], "tools": TOOLS})
    assert res.status_code == 200
    prompt = res.body["prompt"]
    head = prompt[:prompt.index("system: ")]
    res = server.make_request("POST", "/tokenize", data={"content": head, "parse_special": True})
    return len(res.body["tokens"])


def run(tmp_path, template: str) -> tuple[dict, int, str]:
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log, template)
    server.start()
    try:
        n_head = head_tokens(server)
        chat(server, SYS_A, TOOLS)
        chat(server, OTHER, None)  # takes the only seat
        out = chat(server, SYS_B, TOOLS)  # a new session: same tools, its own system prompt
        time.sleep(0.3)
    finally:
        server.stop()
    return out, n_head, open(log).read()


def test_a_new_session_resumes_at_the_end_of_the_template_head(tmp_path):
    out, n_head, text = run(tmp_path, TEMPLATE)
    assert n_head >= 48, f"fixture head too short to be taken: {n_head}"
    pins = [int(n) for n in PINNED.findall(text)]
    assert any(abs(p - n_head) <= 2 for p in pins), (n_head, pins)
    # it resumes at the head, not from the top
    assert out["timings"]["cache_n"] >= n_head - 2, (out["timings"], n_head)


def test_no_head_no_head_boundary(tmp_path):
    out, n_head, text = run(tmp_path, TEMPLATE_NO_HEAD)
    pins = [int(n) for n in PINNED.findall(text)]
    # only the preamble's end is pinned: nothing sits before the first message
    assert all(p > 0 for p in pins)
    assert out["timings"]["cache_n"] < 16, out["timings"]


def test_in_pass_checkpoint_snapshot_planes_take_only_the_columns_asked_for(tmp_path):
    """A checkpoint break inside a prompt batch is filled from the snapshot its decode takes. The planes behind those
    snapshots are lazy: a decode that asks for one column gets one, not every slot the model allows."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    sp = make_server(cache_dir, log, TEMPLATE)
    sp.n_ctx = 256
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.cache_ram = 8
    # a short prompt ends with one break inside its only batch (the 4-token tip offset), so the decode asks for one
    # column where the model allows four
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_CHAT_HEAD_MIN": "48"}
    sp.start()
    try:
        res = sp.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": USER + " " + OTHER}],
            "n_predict": 4, "cache_prompt": True})
        assert res.status_code == 200, res.body
        time.sleep(0.3)
    finally:
        sp.stop()
    text = open(log).read()
    snap_max = [int(n) for n in SNAP_MAX.findall(text)]
    assert snap_max and max(snap_max) > 1, f"snapshots were off: {snap_max}"
    planes = SNAPSHOT_SLOTS.findall(text)
    assert planes, f"no snapshot planes were logged; log tail: {text[-3000:]}"
    columns = max(int(c) for c, _mib, _n in planes)
    allowed = int(planes[0][2])
    assert columns == 1, f"the planes took {planes}, more columns than the decode asked for"
    assert columns < allowed, f"the planes were sized to what the model allows: {planes}"
