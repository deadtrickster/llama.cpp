import os
import re
import pytest
from utils import *

# Two conversations share a long preamble and part ways at a session id inside it. The second restores the first's
# record, rewinds to the state pinned at the shared prefix, and prefills its own tail. Nothing of the first
# conversation may reach the second's answer, on that turn or on the next one served from its own record.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"
N_PREDICT = 12
TOP = 5
TOL = 1e-3

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
MILL = "A keeper mended the lock on the old mill gate while the river ran high and cold. "
FERRY = "A ferryman stacked his oars in the shed by the lock house while the rain came down. "
SNOW = "The mountain path was buried under fresh snow and the climbers turned back at noon. "

SHARED = "You are a careful assistant. " + FOX * 20
REST = " Put working files there and nowhere else. " + MILL * 6


def system(sid: str) -> str:
    return SHARED + f"Your scratch directory is /cache/s-{sid}/tmp/spill." + REST


RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
CKPT_RESUME = re.compile(r"restored context checkpoint \(pos_min = (-?\d+), pos_max = (-?\d+), n_tokens = (\d+)")


def make_server(cache_dir: str | None, log: str, **kw) -> ServerProcess:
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
    sp.n_batch = int(os.environ.get("LEAK_N_BATCH", "64"))
    sp.n_ubatch = int(os.environ.get("LEAK_N_UBATCH", "64"))
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = N_PREDICT
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.kv_unified = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if cache_dir is None:
        sp.cache_ram = 0
        sp.cache_tier_disk_mib = 0
    else:
        sp.cache_ram = 64
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = -1
        sp.cache_record_shape = "grouped"
        sp.cache_group_tokens = 32
        sp.cache_wt_tokens = 32
        sp.n_ctx_checkpoints = 8
        sp.checkpoint_min_step = 32
        sp.checkpoint_grid = 64
    for item in filter(None, os.environ.get("RESTORE_EQ_KNOBS", "").split(",")):
        k, v = item.split("=", 1)
        kw.setdefault(k, {"true": True, "false": False}.get(v, v))
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def chat(server: ServerProcess, messages: list[dict], cache_prompt: bool = True) -> dict:
    r = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "max_tokens": N_PREDICT, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "logprobs": True, "top_logprobs": TOP, "cache_prompt": cache_prompt,
    })
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def answer(body: dict) -> tuple[str, list]:
    c = body["choices"][0]
    return c["message"]["content"], c["logprobs"]["content"]


def fresh(tmp_path, tag: str, messages: list[dict]) -> dict:
    srv = make_server(None, str(tmp_path / f"fresh-{tag}.log"))
    srv.start()
    try:
        return chat(srv, messages, cache_prompt=False)
    finally:
        srv.stop()


def assert_same(got: dict, want: dict, label: str) -> None:
    gt, gl = answer(got)
    wt, wl = answer(want)
    assert gt == wt, f"{label}: restored answered {gt!r}, a fresh prefill answers {wt!r}"
    for i, (g, w) in enumerate(zip(gl, wl)):
        gm = {t["token"]: t["logprob"] for t in g["top_logprobs"]}
        for t in w["top_logprobs"]:
            if t["token"] in gm:
                d = abs(gm[t["token"]] - t["logprob"])
                assert d <= TOL, f"{label}: token {i} {t['token']!r} logprob moved {d:.4g}"


def wait_idle(server: ServerProcess) -> None:
    time.sleep(1.0)


def conv(sid: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system(sid)}, {"role": "user", "content": user}]


def test_a_conversation_that_restores_anothers_record_answers_like_a_fresh_prefill(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    log = str(tmp_path / "server.log")

    # C seeds a sibling so A pins its state at the shared prefix; A is long; B restores A and outgrows it
    c_msgs = conv("1111111", "Tell me about the ferry. " + FERRY * 4)
    a_msgs = conv("2222222", "Summarise the river report. " + MILL * 30)
    b_msgs = conv("3333333", "Describe the mountain. " + SNOW * 40)

    server = make_server(cache, log)
    server.start()
    try:
        chat(server, c_msgs)
        wait_idle(server)
        a1 = chat(server, a_msgs)
        a_msgs2 = a_msgs + [{"role": "assistant", "content": answer(a1)[0]},
                            {"role": "user", "content": "And the mill? " + MILL * 8}]
        chat(server, a_msgs2)
        wait_idle(server)
        # restart so B's seat comes back through the disk record, as on a replica that never served A
        server.stop()
        server = make_server(cache, log + ".2")
        server.start()
        b1 = chat(server, b_msgs)
        b_msgs2 = b_msgs + [{"role": "assistant", "content": answer(b1)[0]},
                            {"role": "user", "content": "What did the climbers carry? " + SNOW * 4}]
        wait_idle(server)
        server.stop()
        server = make_server(cache, log + ".3")
        server.start()
        b2 = chat(server, b_msgs2)
    finally:
        server.stop()

    text2 = open(log + ".2", encoding="utf-8", errors="replace").read()
    assert RESTORED.search(text2), "precondition: B restored nothing"
    assert CKPT_RESUME.search(text2), "precondition: B never rewound to a checkpoint inside A's record"

    assert_same(b1, fresh(tmp_path, "b1", b_msgs), "B's first turn over A's record")
    assert_same(b2, fresh(tmp_path, "b2", b_msgs2), "B's second turn from its own record")


def test_a_seat_handed_to_another_conversation_records_only_its_own_rows(tmp_path):
    """the same leak with no disk restore: one seat serves A, then B, which shares A's preamble and parts from it
    inside. B's record must not name A's windows above the split, which the next restore would read back as B's"""
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    log = str(tmp_path / "server.log")

    a_msgs = conv("4444444", "Summarise the river report. " + MILL * 30)
    b_msgs = conv("5555555", "Describe the mountain. " + SNOW * 40)

    server = make_server(cache, log)
    server.start()
    try:
        chat(server, a_msgs)
        wait_idle(server)
        b1 = chat(server, b_msgs)
        b_msgs2 = b_msgs + [{"role": "assistant", "content": answer(b1)[0]},
                            {"role": "user", "content": "What did the climbers carry? " + SNOW * 4}]
        wait_idle(server)
        server.stop()
        server = make_server(cache, log + ".2")
        server.start()
        b2 = chat(server, b_msgs2)
    finally:
        server.stop()

    text2 = open(log + ".2", encoding="utf-8", errors="replace").read()
    assert RESTORED.search(text2), "precondition: B's second turn restored nothing"

    assert_same(b1, fresh(tmp_path, "b1", b_msgs), "B's first turn on A's seat")
    assert_same(b2, fresh(tmp_path, "b2", b_msgs2), "B's second turn from its own record")
