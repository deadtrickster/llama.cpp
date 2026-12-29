import glob
import os
import subprocess
import sys
import time
import types

import pytest
import requests
from utils import *

# [lora-id] a state is the adapter config it was computed under. Base and every adapter config are separate key
# spaces, in RAM, on disk, on a peer and behind a delta turn, and a request without a "lora" field is base when the
# server runs with --lora-init-without-apply.

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.join(ROOT, ".test-models", "qwen4exp-moe.gguf")
DATA = os.environ.get("DELTA_TEST_DATA", "/build/tmp/delta-turns-data")
DELTA_MODEL = os.environ.get("DELTA_TEST_MODEL") or os.path.join(DATA, "stories15M-q4_0.gguf")
DELTA_TEMPLATE = os.environ.get("DELTA_TEST_TEMPLATE") or os.path.join(DATA, "darwin-prod.jinja")

PROMPT = list(range(5, 120))
RANK = 4


def gguf_module():
    # gguf-py imports yaml for model cards only; the test venv need not have it
    sys.modules.setdefault("yaml", types.ModuleType("yaml"))
    sys.path.insert(0, os.path.join(ROOT, "gguf-py"))
    import gguf
    return gguf


def write_adapter(model: str, path: str, pattern: str, seed: int = 7) -> str:
    """a random LoRA for every tensor of `model` whose name matches `pattern`: big enough to move every logit"""
    import re
    import numpy as np
    gguf = gguf_module()
    reader = gguf.GGUFReader(model)
    arch = str(bytes(reader.fields["general.architecture"].parts[-1]), "utf-8")
    want = re.compile(pattern)
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(path, arch)
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(RANK))
    n = 0
    for t in reader.tensors:
        if not want.search(t.name):
            continue
        s = [int(x) for x in t.shape]
        if len(s) == 2:
            a = rng.normal(0, 0.5, (RANK, s[0])).astype(np.float32)
            b = rng.normal(0, 0.5, (s[1], RANK)).astype(np.float32)
        else:
            a = rng.normal(0, 0.5, (s[2], RANK, s[0])).astype(np.float32)
            b = rng.normal(0, 0.5, (s[2], s[1], RANK)).astype(np.float32)
        w.add_tensor(t.name + ".lora_a", a)
        w.add_tensor(t.name + ".lora_b", b)
        n += 1
    assert n > 0, f"no tensor of {model} matches {pattern}"
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.fixture(scope="module")
def adapter(tmp_path_factory) -> str:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")
    d = tmp_path_factory.mktemp("adapter")
    return write_adapter(MODEL, str(d / "all.gguf"),
                         r"(attn_q|attn_k|attn_v|attn_output|attn_qkv|attn_gate|ssm_out|ffn_gate_shexp|ffn_up_shexp|"
                         r"ffn_down_shexp)\.weight$")


def make_server(cache_dir: str | None, log: str, adapter: str | None = None, init_without_apply: bool = False,
                peers: list[str] | None = None, extra: list[str] | None = None) -> ServerProcess:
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
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
        sp.cache_wt_tokens = 32
        sp.cache_group_tokens = 32
    if peers:
        sp.cache_disk_peer = list(peers)
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = ["--checkpoint-min-step", "64"] + list(extra or [])
    if adapter is not None:
        sp.lora_files = [adapter]
        if init_without_apply:
            sp.extra_args.append("--lora-init-without-apply")
    return sp


def ask(server: ServerProcess, scale: float | None) -> tuple[list, dict]:
    """greedy top-8 logprobs of 4 tokens, and the timings. scale None sends no "lora" field"""
    body = {"prompt": PROMPT, "n_predict": 4, "n_probs": 8, "temperature": 0, "cache_prompt": True}
    if scale is not None:
        body["lora"] = [{"id": 0, "scale": scale}]
    res = server.make_request("POST", "/completion", data=body)
    assert res.status_code == 200, f"request failed: {res.body}"
    probs = [[(t["id"], t["logprob"]) for t in s["top_logprobs"]] for s in res.body["completion_probabilities"]]
    return probs, res.body["timings"]


def once(server: ServerProcess, scale: float | None) -> tuple[list, dict]:
    """one request on a fresh server, then a clean stop: the stop flushes what the request left to disk"""
    server.start()
    try:
        out = ask(server, scale)
        time.sleep(1.0)
    finally:
        server.stop()
    return out


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def write_records(d: str, log: str, adapter: str | None, scale: float | None, init_without_apply: bool = False):
    """the conversation written to `d` by a server of this config; records are written at the reply end and
    flushed by a clean stop, so a second pass makes their presence deterministic"""
    out = None
    for i in range(3):
        got = once(make_server(d, f"{log}.{i}", adapter, init_without_apply), scale)
        out = out or got
        if records(d):
            break
    return out


@pytest.fixture(scope="module")
def refs(adapter, tmp_path_factory) -> dict:
    """the logprobs of a fresh prefill: base, and the adapter at 1.0"""
    d = tmp_path_factory.mktemp("refs")
    base, t = once(make_server(None, str(d / "base.log")), None)
    lora, _ = once(make_server(None, str(d / "lora.log"), adapter, init_without_apply=True), 1.0)
    assert t["cache_n"] == 0
    assert lora != base, "precondition: the adapter does not change the logits"
    return {"base": base, "lora": lora}


def test_no_lora_field_is_base_under_init_without_apply(tmp_path, adapter, refs):
    """--lora-init-without-apply: the default scale is 0, so a request that names no adapter runs base, bit for bit
    the output of a server without the adapter. GET /lora-adapters says so"""
    server = make_server(None, str(tmp_path / "s.log"), adapter, init_without_apply=True)
    server.start()
    try:
        info = server.make_request("GET", "/lora-adapters").body
        nofield, _ = ask(server, None)
        zero, _ = ask(server, 0.0)
        one, _ = ask(server, 1.0)
    finally:
        server.stop()
    assert [a["scale"] for a in info] == [0.0], f"the default scale is not 0: {info}"
    assert nofield == refs["base"], "a request without a lora field did not run base"
    assert zero == refs["base"], "an adapter at scale 0 is not base"
    assert one == refs["lora"]


def test_no_lora_field_without_the_flag_runs_the_adapter(tmp_path, adapter, refs):
    """without --lora-init-without-apply upstream's default stands: the adapters at their file scales. The log
    says so at startup"""
    log = str(tmp_path / "s.log")
    server = make_server(None, log, adapter)
    server.start()
    try:
        nofield, _ = ask(server, None)
    finally:
        server.stop()
    assert nofield == refs["lora"], "a request without a lora field did not run the adapter at its file scale"
    text = open(log, errors="replace").read()
    assert 'a request without a "lora" field runs' in text and "--lora-init-without-apply makes it base" in text


def test_ram_tier_keeps_adapter_and_base_apart(tmp_path, adapter, refs):
    server = make_server(None, str(tmp_path / "s.log"), adapter, init_without_apply=True)
    server.cache_ram = 256   # both entries resident: a 16 MiB budget evicts one for the other's slab
    server.start()
    try:
        a1, _ = ask(server, 1.0)
        b1, tb1 = ask(server, None)
        b2, tb2 = ask(server, 0.0)
        a2, ta2 = ask(server, 1.0)
    finally:
        server.stop()
    assert a1 == refs["lora"]
    assert tb1["cache_n"] == 0 and b1 == refs["base"], f"a base request reused adapter state: {tb1}"
    assert tb2["cache_n"] > 0 and b2 == refs["base"], f"base did not reuse its own state: {tb2}"
    assert ta2["cache_n"] > 0 and a2 == refs["lora"], f"the adapter did not get its own state back: {ta2}"


def test_base_records_restore_under_a_loaded_adapter(tmp_path, adapter, refs):
    """stubtest case 1: a server with an adapter loaded restored nothing from disk for a base request"""
    d = str(tmp_path / "base")
    write_records(d, str(tmp_path / "w"), None, None)
    assert records(d), "precondition: the writer left no record"

    ctl, tc = once(make_server(d, str(tmp_path / "ctl.log")), None)
    assert tc["cache_n"] > 0 and ctl == refs["base"], f"control: a plain server restored nothing: {tc}"

    zero, tz = once(make_server(d, str(tmp_path / "zero.log"), adapter, init_without_apply=True), 0.0)
    assert tz["cache_n"] > 0, f"adapter@0 restored nothing from base records: {tz}"
    assert zero == refs["base"]

    nofield, tn = once(make_server(d, str(tmp_path / "nofield.log"), adapter, init_without_apply=True), None)
    assert tn["cache_n"] > 0 and nofield == refs["base"], f"a request without a lora field: {tn}"

    one, t1 = once(make_server(d, str(tmp_path / "one.log"), adapter, init_without_apply=True), 1.0)
    assert t1["cache_n"] == 0, f"an adapter request restored base records: {t1}"
    assert one == refs["lora"]


def test_adapter_records_never_restore_as_base(tmp_path, adapter, refs):
    """stubtest case 2: a plain server restored 111 tokens of an adapter server's records into a base request"""
    d = str(tmp_path / "lora")
    w, _ = write_records(d, str(tmp_path / "w"), adapter, 1.0)
    assert w == refs["lora"]
    assert records(d), "precondition: the adapter server left no record"

    plain, tp = once(make_server(d, str(tmp_path / "plain.log")), None)
    assert tp["cache_n"] == 0, f"a plain server restored adapter records: {tp}"
    assert plain == refs["base"]

    zero, tz = once(make_server(d, str(tmp_path / "zero.log"), adapter), 0.0)
    assert tz["cache_n"] == 0, f"a base request restored adapter records: {tz}"
    assert zero == refs["base"]

    # the same config reads its own records back, through the index stub and the record header
    own, to = once(make_server(d, str(tmp_path / "own.log"), adapter), 1.0)
    assert to["cache_n"] > 0, f"the adapter server did not restore its own records: {to}"
    assert own == refs["lora"]


def test_adapter_states_of_a_base_server_stay_off_the_disk(tmp_path, adapter, refs):
    """an adapter request on a server whose default is base: its state is RAM only, the disk holds base"""
    d = str(tmp_path / "mixed")
    log = str(tmp_path / "w.log")
    for i in range(2):
        once(make_server(d, f"{log}.{i}", adapter, init_without_apply=True), 1.0)
    text = "".join(open(p, errors="replace").read() for p in glob.glob(log + ".*"))
    assert "stay in RAM" in text, "the refusal to write an adapter state was not logged"

    plain, tp = once(make_server(d, str(tmp_path / "plain.log")), None)
    assert tp["cache_n"] == 0, f"a plain server restored an adapter state: {tp}"
    assert plain == refs["base"]


def test_peer_dir_keeps_adapter_and_base_apart(tmp_path, adapter, refs):
    peer_lora = str(tmp_path / "peer-lora")
    write_records(peer_lora, str(tmp_path / "wl"), adapter, 1.0)
    assert records(peer_lora), "precondition: no adapter record on the peer"
    plain, tp = once(make_server(str(tmp_path / "m1"), str(tmp_path / "r1.log"), peers=[peer_lora]), None)
    assert tp["cache_n"] == 0 and plain == refs["base"], f"a plain server restored a peer's adapter records: {tp}"

    peer_base = str(tmp_path / "peer-base")
    write_records(peer_base, str(tmp_path / "wb"), None, None)
    assert records(peer_base), "precondition: no base record on the peer"
    base, tb = once(make_server(str(tmp_path / "m2"), str(tmp_path / "r2.log"), adapter, True, [peer_base]), None)
    assert tb["cache_n"] > 0 and base == refs["base"], f"adapter@0 restored nothing from a base peer: {tb}"
    one, t1 = once(make_server(str(tmp_path / "m3"), str(tmp_path / "r3.log"), adapter, True, [peer_base]), 1.0)
    assert t1["cache_n"] == 0 and one == refs["lora"], f"an adapter request restored a base peer's records: {t1}"


def sidecar_bin() -> str:
    path = os.environ.get("LLAMA_CACHE_SERVE_BIN_PATH")
    if path:
        return path
    server = os.environ.get("LLAMA_SERVER_BIN_PATH")
    return os.path.join(os.path.dirname(server), "llama-cache-serve") if server else "../../../build/bin/llama-cache-serve"


def with_sidecar(d: str, log: str, fn):
    binary = sidecar_bin()
    if not os.path.exists(binary):
        pytest.skip(f"llama-cache-serve is not built: {binary}")
    port = claim_port()
    base = f"http://127.0.0.1:{port}"
    with open(log, "w") as f:
        proc = subprocess.Popen([binary, "--dir", d, "--listen", f"127.0.0.1:{port}"], stdout=f, stderr=f)
        try:
            deadline = time.time() + 20
            while time.time() < deadline:
                try:
                    if requests.get(base + "/cache/v1/dirs", timeout=2).status_code == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.05)
            return fn(base)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
            release_port(port)


def test_sidecar_peer_keeps_adapter_and_base_apart(tmp_path, adapter, refs):
    d = str(tmp_path / "owner-lora")
    write_records(d, str(tmp_path / "w"), adapter, 1.0)
    assert records(d), "precondition: no adapter record"
    plain, tp = with_sidecar(d, str(tmp_path / "side.log"), lambda url: once(
        make_server(str(tmp_path / "m1"), str(tmp_path / "r1.log"), extra=["--cache-tier-peer-url", url]), None))
    assert tp["cache_n"] == 0 and plain == refs["base"], f"a plain server restored adapter records via a sidecar: {tp}"

    own, to = with_sidecar(d, str(tmp_path / "side2.log"), lambda url: once(
        make_server(str(tmp_path / "m2"), str(tmp_path / "r2.log"), adapter,
                    extra=["--cache-tier-peer-url", url]), 1.0))
    assert to["cache_n"] > 0 and own == refs["lora"], f"the same adapter config restored nothing via a sidecar: {to}"


# [delta] a turn that names a response whose state was made under another adapter config is a 409, never a reuse

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
SYSTEM = {"role": "system", "content": "You are a careful assistant. " * 20}


@pytest.fixture(scope="module")
def delta_adapter(tmp_path_factory) -> str:
    if not os.path.exists(DELTA_MODEL) or not os.path.exists(DELTA_TEMPLATE):
        pytest.skip(f"delta test model or template not available: {DELTA_MODEL} {DELTA_TEMPLATE}")
    d = tmp_path_factory.mktemp("delta-adapter")
    return write_adapter(DELTA_MODEL, str(d / "attn.gguf"), r"(attn_q|attn_k|attn_v|attn_output)\.weight$")


def delta_server(tmp_path, adapter: str, durable_ms: int | None = None) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = DELTA_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "stories"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = 8192
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.jinja = True
    sp.chat_template_file = DELTA_TEMPLATE
    sp.cache_ram = 256
    sp.lora_files = [adapter]
    sp.extra_args = ["--override-kv", "llama.context_length=int:8192", "--delta-turns", "--lora-init-without-apply"]
    if durable_ms is not None:
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir, exist_ok=True)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
        sp.extra_args += ["--delta-durable-ms", str(durable_ms)]
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_DELTA_VERIFY": "1"}
    return sp


def chat(server: ServerProcess, messages: list, lora: list | None, **delta) -> tuple[requests.Response, str]:
    import hashlib
    import json
    head = {"model": "stories", "tools": TOOLS}
    s = "{" + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in head.items())
    s += ',"messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 8, "temperature": 0.0, **delta}
    if lora is not None:
        tail["lora"] = lora
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    b = s.encode()
    res = requests.post(server.make_url("/v1/chat/completions"), data=b,
                        headers={"Content-Type": "application/json"}, timeout=600)
    return res, hashlib.sha256(b[:end]).hexdigest()


@pytest.mark.parametrize("first,then", [
    ([{"id": 0, "scale": 1.0}], None),
    (None, [{"id": 0, "scale": 1.0}]),
    ([{"id": 0, "scale": 1.0}], [{"id": 0, "scale": 0.5}]),
])
def test_delta_across_adapter_configs_is_a_409(tmp_path, delta_adapter, first, then):
    server = delta_server(tmp_path, delta_adapter)
    server.start()
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a long story about a fox."}]
        res, h = chat(server, history, first)
        assert res.status_code == 200, res.text[:500]
        prev = res.json()["delta_state"]["response_id"]
        assert prev
        tail = [{"role": "assistant", "content": res.json()["choices"][0]["message"].get("content") or ""},
                {"role": "user", "content": "And then?"}]

        res2, _ = chat(server, tail, then, previous_response_id=prev, conversation_hash=h)
        assert res2.status_code == 409, f"a delta across adapter configs was served: {res2.status_code} {res2.text[:500]}"
        err = res2.json()["error"]
        assert err["code"] == "resend_full" and err["reason"] == "lora_changed", err

        # the same config continues the conversation from its seat
        res3, _ = chat(server, tail, first, previous_response_id=prev, conversation_hash=h)
        assert res3.status_code == 200, res3.text[:500]
        assert res3.json()["delta_state"]["hit"] == "seat", res3.json()["delta_state"]
    finally:
        server.stop()


def test_durable_final_of_an_adapter_turn_goes_without_the_id(tmp_path, delta_adapter):
    """--delta-durable-ms: a final is held until its record is on a disk. A state of a config the disk tier does not
    hold never gets there, so its final goes at once without the id, and the next turn is a full request"""
    server = delta_server(tmp_path, delta_adapter, durable_ms=30000)
    server.start()
    try:
        history = [SYSTEM, {"role": "user", "content": "Tell me a long story about a fox."}]
        t0 = time.time()
        res, _ = chat(server, history, [{"id": 0, "scale": 1.0}])
        took = time.time() - t0
        assert res.status_code == 200, res.text[:500]
        st = res.json()["delta_state"]
        assert st["response_id"] is None and st.get("reason") == "not_durable", st
        assert took < 20, f"the adapter final waited for a write that cannot happen: {took:.1f} s"

        res, _ = chat(server, history, None)
        assert res.status_code == 200, res.text[:500]
        assert res.json()["delta_state"]["response_id"], "a base turn on a base disk tier lost its id"
    finally:
        server.stop()
