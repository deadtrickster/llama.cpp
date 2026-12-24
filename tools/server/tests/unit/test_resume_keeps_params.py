import os
import re
import shutil
import threading
import time

import pytest
from utils import *

# [resume-params] The restore-equivalence gate reported that a seat restoring a record while another seat was
# generating answered on the server's defaults: 4 of the 64 tokens it asked for, stop_type "limit". That single
# symptom mixes two rules, so each is pinned on its own here: what a launched task carries (its own params, on any
# launch path) and the server's --n-predict ceiling, which applies to every launch, restore or not.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 2048
N_BATCH = 64
OVERRIDE_KV = "qwen4exp.context_length=int:4096"

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
HEAD = FOX * 40
END = " The boat passed the old mill before the light failed."
TAIL = " And in the morning the river was still running. "

N_PROBE = 24        # what the restoring request asks to generate
N_OTHER = 96        # the concurrent seat's generation: still running when the probe is launched
BIASED_TOKEN = 100  # any id in range: a large positive bias makes it the argmax at every step


def make_server(cache_dir: str | None, log: str, **kw) -> ServerProcess:
    """the gate's cache fixture (whole records, a checkpoint trail, no per-turn write-through) minus one thing: no
    --n-predict, so the server sets no ceiling and the request's own n_predict is the limit under test"""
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
    sp.n_ctx = 2 * CTX
    sp.override_kv = OVERRIDE_KV
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.cache_ram = 64
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.cache_record_shape = "whole"
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 8
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def post(server: ServerProcess, prompt: list, **over) -> dict:
    """one completion, greedy unless the case says otherwise, so answers compare id for id"""
    data = {
        "prompt": prompt,
        "n_predict": N_PROBE,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "return_tokens": True,
        "cache_prompt": True,
    }
    data.update(over)
    r = server.make_request("POST", "/completion", data=data)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def other_seat_is_generating(server: ServerProcess, prompt: list) -> threading.Thread:
    """the shape the gate reported: one seat decoding healthy while the probe below is launched on the other"""
    box: dict = {}

    def run():
        box["body"] = post(server, prompt, n_predict=N_OTHER, id_slot=0, ignore_eos=True, seed=7)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    time.sleep(0.15)
    t.box = box  # type: ignore[attr-defined]
    return t


def read(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


@pytest.fixture(scope="module")
def written(tmp_path_factory) -> tuple:
    """the record, written by a process that is then gone, and the answer the probe prompt gets with no cache at
    all. The cache dir is copied per case so every case restores the same bytes and nothing a case writes can
    change what the next one finds."""
    root = tmp_path_factory.mktemp("resume-params")
    cache = str(root / "written")
    os.makedirs(cache, exist_ok=True)

    sp = make_server(cache, str(root / "write.log"))
    sp.start()
    try:
        head = tok(sp, HEAD, add_special=True) + tok(sp, END)
        probe = head + tok(sp, TAIL)
        r = post(sp, head, n_predict=8, id_slot=0)
        assert r["timings"]["prompt_n"] == len(head), r["timings"]
    finally:
        sp.stop()

    ref = make_server(None, str(root / "ref.log"), cache_ram=0, cache_tier_disk_mib=0, slot_save_path=None)
    ref.start()
    try:
        ref_body = post(ref, probe, n_predict=12, cache_prompt=False)
        assert len(ref_body["tokens"]) == 12, ref_body
    finally:
        ref.stop()

    return root, cache, probe, ref_body


def read_server(root, cache: str, tag: str, **kw) -> ServerProcess:
    """a fresh process over a private copy of the written record: what it answers must come out of a restore"""
    d = str(root / f"read-{tag}")
    shutil.copytree(cache, d)
    return make_server(d, str(root / f"read-{tag}.log"), **kw)


def assert_restored(body: dict, log: str) -> None:
    assert re.search(r"L2: restored\s+\d+ tokens", log), f"nothing was restored:\n{log[-4000:]}"
    assert body["timings"]["cache_n"] > 0, f"the answer did not come out of a cache hit: {body['timings']}"


def test_a_restored_launch_under_a_concurrent_generation_keeps_n_predict(written) -> None:
    """the gate's symptom, with the ceiling out of the way: the restoring seat generates what was asked for"""
    root, cache, probe, _ = written
    sp = read_server(root, cache, "n-predict")
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            body = post(sp, probe, n_predict=N_PROBE, id_slot=1, ignore_eos=True)
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(body, read(sp.log_path))
    assert len(body["tokens"]) == N_PROBE, (
        f"the restoring seat stopped after {len(body['tokens'])} of the {N_PROBE} tokens it asked for "
        f"(stop_type {body.get('stop_type')}, truncated {body.get('truncated')})")
    assert body["stop_type"] == "limit", body["stop_type"]
    assert body["generation_settings"]["n_predict"] == N_PROBE, body["generation_settings"]
    assert other.box["body"]["tokens_predicted"] == N_OTHER, other.box["body"].get("stop_type")


def test_a_restored_launch_under_a_concurrent_generation_applies_the_requests_sampler(written) -> None:
    """a bias large enough to win every step: if the launched task sampled with anything but its own chain, the
    answer would not be the biased token at every position"""
    root, cache, probe, _ = written
    sp = read_server(root, cache, "sampler")
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            body = post(sp, probe, n_predict=6, id_slot=1,
                        temperature=0.7, top_k=40, top_p=0.95, seed=1234,
                        logit_bias={str(BIASED_TOKEN): 50.0})
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(body, read(sp.log_path))
    assert body["tokens"] == [BIASED_TOKEN] * 6, (
        f"the request's logit bias did not reach the sampler of the restoring launch: {body['tokens']}")
    gs = body["generation_settings"]
    assert (gs["top_k"], gs["seed"]) == (40, 1234), gs
    assert gs["temperature"] == pytest.approx(0.7), gs  # the request's float, held as float32


def test_a_seeded_answer_under_a_generation_matches_one_without(written) -> None:
    """non-greedy, so a dropped chain would show: the same seeded request with a seat generating next to it and
    with nothing on the server, compared against each other"""
    root, cache, probe, _ = written

    bare = make_server(None, str(root / "seeded-bare.log"), cache_ram=0, cache_tier_disk_mib=0, slot_save_path=None)
    bare.start()
    try:
        want = post(bare, probe, n_predict=16, cache_prompt=False, temperature=0.7, top_k=40, top_p=0.95,
                    seed=1234, ignore_eos=True)
    finally:
        bare.stop()

    sp = read_server(root, cache, "seeded")
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            got = post(sp, probe, n_predict=16, id_slot=1, temperature=0.7, top_k=40, top_p=0.95, seed=1234,
                       ignore_eos=True)
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(got, read(sp.log_path))
    assert got["tokens"] == want["tokens"], (
        f"a seeded answer changed because another seat was generating\n  alone:  {want['tokens']}\n"
        f"  beside: {got['tokens']}")


def test_a_stop_string_cuts_a_restored_launch_under_a_concurrent_generation(written) -> None:
    """the request's stop strings on the restoring launch: they cut it early, where the same text appears"""
    root, cache, probe, ref = written
    stop = ref["content"][:6]
    assert stop, "the reference answer is empty, so there is nothing to stop on"

    sp = read_server(root, cache, "stop")
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            body = post(sp, probe, n_predict=N_PROBE, id_slot=1, stop=[stop], ignore_eos=True)
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(body, read(sp.log_path))
    assert body["stop_type"] == "word", (
        f"the request's stop string {stop!r} did not stop the restoring launch (stop_type "
        f"{body.get('stop_type')}, {len(body['tokens'])} of {N_PROBE} tokens, content {body['content'][:80]!r})")
    assert body["stopping_word"] == stop, body["stopping_word"]
    assert len(body["tokens"]) < N_PROBE, body["tokens"]


def test_the_servers_own_n_predict_is_a_ceiling_on_a_launch_with_or_without_a_restore(written) -> None:
    """why the gate read this as a params bug: --n-predict 4 is a ceiling on every launch (be967b240), so a request
    for more is cut to 4 with no cache, no restore and no second seat involved at all"""
    root, cache, probe, _ = written
    CAP = 4

    bare = make_server(None, str(root / "cap-bare.log"), cache_ram=0, cache_tier_disk_mib=0, slot_save_path=None,
                       n_predict=CAP)
    bare.start()
    try:
        plain = post(bare, probe, n_predict=N_PROBE, cache_prompt=False, ignore_eos=True)
    finally:
        bare.stop()
    assert len(plain["tokens"]) == CAP and plain["stop_type"] == "limit", (
        f"a server with --n-predict {CAP} did not cap a plain request: {len(plain['tokens'])} tokens, "
        f"stop_type {plain.get('stop_type')}")
    assert plain["generation_settings"]["n_predict"] == N_PROBE, plain["generation_settings"]

    sp = read_server(root, cache, "cap-restore", n_predict=CAP)
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            body = post(sp, probe, n_predict=N_PROBE, id_slot=1, ignore_eos=True)
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(body, read(sp.log_path))
    assert len(body["tokens"]) == CAP and body["stop_type"] == "limit", (
        f"the restoring seat was not capped the same way a plain request is: {len(body['tokens'])} tokens, "
        f"stop_type {body.get('stop_type')}")
    assert body["generation_settings"]["n_predict"] == N_PROBE, body["generation_settings"]


@pytest.mark.skip(reason="no /completion field opens a reasoning section on this release: the budget sampler is "
                         "prefilled only from sampling.generation_prompt, which the schema does not accept as a "
                         "request field, and the qwen4exp dummy has no chat template to place one")
def test_a_reasoning_budget_reaches_a_restored_launch(written) -> None:
    """the knob exists (reasoning_budget_tokens), so the case is here for the release that can drive it: a budget
    of 6 forces its end tag inside a 24-token answer"""
    root, cache, probe, _ = written
    sp = read_server(root, cache, "budget")
    sp.start()
    try:
        other = other_seat_is_generating(sp, probe)
        try:
            body = post(sp, probe, n_predict=24, id_slot=1, ignore_eos=True,
                        reasoning_budget_tokens=6, reasoning_budget_start_tag="<|", reasoning_budget_end_tags=["|>"])
        finally:
            other.join(timeout=300)
    finally:
        sp.stop()

    assert_restored(body, read(sp.log_path))
    assert "|>" in body["content"], body["content"][:200]
