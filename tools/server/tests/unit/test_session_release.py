import glob
import json
import os
import re
import threading
import time

import pytest
import requests
from utils import *

# [session-release] DELETE /v1/sessions/<id>: the client says a session is done for good, and the server drops the
# session's seats, its RAM entries, its records and its delta lineage instead of leaving them to the LRU. Always 200;
# a turn in flight is not cut, its release waits for it to end.

DATA = os.environ.get("DELTA_TEST_DATA", "/build/tmp/delta-turns-data")
MODEL = os.environ.get("DELTA_TEST_MODEL") or os.path.join(DATA, "stories15M-q4_0.gguf")
TEMPLATE = os.environ.get("DELTA_TEST_TEMPLATE") or os.path.join(DATA, "darwin-prod.jinja")

ZERO = {"seats": 0, "ram_entries": 0, "disk_records": 0, "lineage": 0, "bytes_freed": 0, "deferred": False}


def make_server(tmp_path, *, slots: int = 1, cache_ram: int = 256, disk: bool = False, n_ctx: int = 8192,
                n_threads: int = 4, tag: str = "server", n_predict: int = 8) -> ServerProcess:
    if not os.path.exists(MODEL) or not os.path.exists(TEMPLATE):
        pytest.skip(f"test model or template not available: {MODEL} {TEMPLATE}")
    os.makedirs(tmp_path, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "stories"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = n_threads
    sp.n_slots = slots
    sp.n_ctx = n_ctx
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.n_predict = n_predict
    sp.jinja = True
    sp.chat_template_file = TEMPLATE
    sp.cache_ram = cache_ram
    if disk:
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir, exist_ok=True)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
    sp.extra_args = ["--override-kv", f"llama.context_length=int:{n_ctx}", "--delta-turns"]
    sp.log_path = str(tmp_path / f"{tag}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def history(tag: str) -> list[dict]:
    # each session its own system message: nothing but the template's head is shared between two of them
    return [{"role": "system", "content": f"You are assistant {tag}. " + f"Session {tag} keeps its own notes. " * 30},
            {"role": "user", "content": f"Tell me a long story about {tag}."}]


def chat(server: ServerProcess, sid: str | None, messages: list[dict], **extra) -> dict:
    headers = {"X-Session-Id": sid} if sid is not None else {}
    r = server.make_request("POST", "/v1/chat/completions", headers=headers, data={
        "messages": messages, "max_tokens": 8, "temperature": 0.0, **extra})
    assert r.status_code == 200, f"chat failed: {r.status_code} {r.body}"
    return r.body


def cached(body: dict) -> int:
    return body["timings"]["cache_n"]


def release(server: ServerProcess, sid: str, query: str = "") -> dict:
    r = server.make_request("DELETE", f"/v1/sessions/{sid}{query}")
    assert r.status_code == 200, f"release failed: {r.status_code} {r.body}"
    for k in ZERO:
        assert k in r.body, f"{k} missing from {r.body}"
    return r.body


def records(cache_dir: str) -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "l2p-*.spill")))


def test_release_of_an_idle_session_frees_it_and_its_next_turn_prefills(tmp_path):
    server = make_server(tmp_path, slots=1)
    server.start()
    try:
        a, b, c = history("alpha"), history("bravo"), history("charlie")

        # control: a session that is not released comes back warm from the RAM tier
        chat(server, "c", c)
        chat(server, "b", b)
        warm = cached(chat(server, "c", c))

        chat(server, "a", a)
        chat(server, "b", b)                  # a leaves the seat for the RAM tier
        got = release(server, "a")
        assert got["deferred"] is False
        assert got["ram_entries"] + got["seats"] >= 1, got
        assert got["bytes_freed"] > 0, got

        cold = cached(chat(server, "a", a))
        assert warm > 100, f"precondition: the control came back with {warm} cached tokens"
        assert cold < warm // 4, f"the released session reused {cold} tokens (control {warm})"
    finally:
        server.stop()


def test_release_of_a_seated_session_frees_its_cells(tmp_path):
    server = make_server(tmp_path, slots=1)
    server.start()
    try:
        a = history("alpha")
        n_prompt = chat(server, "a", a)["timings"]["prompt_n"]
        got = release(server, "a")
        assert got["seats"] == 1, got
        assert got["cells"] >= n_prompt, got
        assert cached(chat(server, "a", a)) < n_prompt // 4
    finally:
        server.stop()


def test_release_of_an_unknown_id_is_zeros(tmp_path):
    server = make_server(tmp_path)
    server.start()
    try:
        chat(server, "a", history("alpha"))
        got = release(server, "nobody-ever-sent-this")
        assert {k: got[k] for k in ZERO} == ZERO, got
    finally:
        server.stop()


def test_a_repeated_release_is_a_noop(tmp_path):
    server = make_server(tmp_path, disk=True)
    server.start()
    try:
        a, b = history("alpha"), history("bravo")
        chat(server, "a", a)
        chat(server, "b", b)
        first = release(server, "a")
        assert first["seats"] + first["ram_entries"] + first["disk_records"] >= 1, first
        again = release(server, "a")
        assert {k: again[k] for k in ZERO} == ZERO, again
        # the other session was not touched
        assert cached(chat(server, "b", b)) > 100
    finally:
        server.stop()


def test_release_while_generating_defers_and_the_reply_completes(tmp_path):
    server = make_server(tmp_path, slots=1, n_threads=1, n_predict=-1)
    server.start()
    try:
        a = history("alpha")
        started = threading.Event()
        result: dict = {}

        def stream():
            try:
                r = requests.post(server.make_url("/v1/chat/completions"), stream=True, timeout=600,
                                  headers={"X-Session-Id": "a"},
                                  json={"messages": a, "max_tokens": 3000, "temperature": 0.0, "ignore_eos": True,
                                        "stream": True})
                n, finish = 0, None
                for line in r.iter_lines():
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    ev = json.loads(line[6:])
                    for ch in ev.get("choices", []):
                        d = ch.get("delta", {})
                        if d.get("content") or d.get("reasoning_content"):
                            n += 1
                            started.set()
                        finish = ch.get("finish_reason") or finish
                result.update(n=n, finish=finish, status=r.status_code)
            except Exception as e:  # noqa: BLE001 - reported below
                result["error"] = repr(e)
            finally:
                started.set()

        t = threading.Thread(target=stream)
        t.start()
        assert started.wait(120), "the stream never started"
        got = release(server, "a")
        t.join(600)

        assert "error" not in result, result
        assert got["deferred"] is True, got
        assert result["finish"] == "length", f"the turn was cut: {result}"
        assert result["n"] > 100, result

        # the release ran when the turn ended: the session's next turn prefills
        deadline = time.time() + 30
        while time.time() < deadline:
            if "deferred release done" in open(server.log_path, encoding="utf-8", errors="replace").read():
                break
            time.sleep(0.2)
        log = open(server.log_path, encoding="utf-8", errors="replace").read()
        assert "session-release: a - deferred release done" in log
        n_prompt = chat(server, "a", a)
        assert cached(n_prompt) < 32, n_prompt["timings"]
    finally:
        server.stop()


def test_disk_records_are_gone_after_release_and_stay_gone_after_a_restart(tmp_path):
    cache_dir = str(tmp_path / "cache")
    a, b = history("alpha"), history("bravo")

    server = make_server(tmp_path, disk=True, tag="s1")
    server.start()
    try:
        chat(server, "a", a)
        chat(server, "b", b)
    finally:
        server.stop()                      # a clean stop writes every conversation to disk

    on_disk = records(cache_dir)
    assert len(on_disk) >= 2, f"precondition: {on_disk}"
    log_path = glob.glob(os.path.join(cache_dir, "sessions-*.log"))
    assert log_path, "no sessions log beside the records"

    server = make_server(tmp_path, disk=True, tag="s2")
    server.start()
    try:
        got = release(server, "a")
        assert got["disk_records"] >= 1, got
        assert got["bytes_freed"] > 0, got
        deadline = time.time() + 20
        while time.time() < deadline and len(records(cache_dir)) > len(on_disk) - got["disk_records"]:
            time.sleep(0.1)
        left = records(cache_dir)
        assert len(left) == len(on_disk) - got["disk_records"], f"{on_disk} -> {left}"
    finally:
        server.stop()

    server = make_server(tmp_path, disk=True, tag="s3")
    server.start()
    try:
        assert cached(chat(server, "a", a)) < 32, "the released session came back from disk"
        assert cached(chat(server, "b", b)) > 100, "the other session's record went too"
    finally:
        server.stop()


def test_a_released_lineage_answers_unknown_id_and_a_full_resend_works(tmp_path):
    server = make_server(tmp_path, disk=True)
    server.start()
    try:
        msgs = history("delta")
        first = chat(server, "d", msgs)
        rid = first["delta_state"]["response_id"]
        assert rid, first.get("delta_state")
        assert server.make_request("GET", f"/v1/delta/{rid}").status_code == 200

        got = release(server, "d")
        assert got["lineage"] >= 1, got

        assert server.make_request("GET", f"/v1/delta/{rid}").status_code == 404
        tail = [{"role": "assistant", "content": first["choices"][0]["message"]["content"] or ""},
                {"role": "user", "content": "And then?"}]
        r = server.make_request("POST", "/v1/chat/completions", headers={"X-Session-Id": "d"}, data={
            "messages": tail, "max_tokens": 8, "temperature": 0.0,
            "previous_response_id": rid, "conversation_hash": "0" * 64})
        assert r.status_code == 409, r.body
        assert r.body["error"]["code"] == "resend_full"
        assert r.body["error"]["reason"] == "unknown_id", r.body

        full = chat(server, "d", msgs + tail)
        assert full["delta_state"]["response_id"], full["delta_state"]
    finally:
        server.stop()


# a shared preamble: the system/tools block several sessions start with, kept as a prompt-cache entry of its own
PREAMBLE_MODEL = os.environ.get("PREAMBLE_ENTRY_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))
PREAMBLE_ARCH = os.environ.get("PREAMBLE_ENTRY_ARCH", "qwen4exp")

PREAMBLE_TEMPLATE = (
    "{%- if tools -%}<|im_start|>system\n# Tools\n{%- for t in tools %}\n{{ t | tojson }}{%- endfor %}\n"
    "{%- if messages[0].role == 'system' %}{{ messages[0].content }}{%- endif %}<|im_end|>\n"
    "{%- set rest = messages[1:] if messages[0].role == 'system' else messages -%}"
    "{%- else -%}{%- set rest = messages -%}{%- endif -%}"
    "{%- for m in rest -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)

WORDS = ("river mill gate lock ferry oar shed rain snow path climber noon keeper cold high stone bridge "
         "lantern harbor tide gull rope anchor sail mast deck crate barrel wheel cart road field").split()


def text(seed: int, n: int) -> str:
    out, x = [], seed * 7919 + 17
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(WORDS[x % len(WORDS)])
    return " ".join(out)


PREAMBLE = "You are a careful agent. Rules follow. " + text(1, 1400)
TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": text(100 + i, 30),
          "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}} for i in range(4)]
SAVED = re.compile(r"saved the preamble state as a prompt-cache entry \(n_tokens = (\d+)")


def preamble_server(tmp_path) -> ServerProcess:
    if not os.path.exists(PREAMBLE_MODEL):
        pytest.skip(f"test model not available: {PREAMBLE_MODEL}")
    cache = str(tmp_path / "pcache")
    os.makedirs(cache, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = PREAMBLE_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "preamble"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_ctx = 16384
    sp.override_kv = f"{PREAMBLE_ARCH}.context_length=int:16384"
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.pool_static = True
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = 4
    sp.jinja = True
    sp.chat_template = PREAMBLE_TEMPLATE
    sp.slot_save_path = cache
    sp.cache_ram = 256
    sp.log_path = str(tmp_path / "preamble.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def pchat(server: ServerProcess, sid: str, messages: list[dict]) -> dict:
    r = server.make_request("POST", "/v1/chat/completions", headers={"X-Session-Id": sid}, data={
        "messages": messages, "tools": TOOLS, "max_tokens": 4, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True})
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def psession(seed: int) -> list[dict]:
    return [{"role": "system", "content": PREAMBLE},
            {"role": "user", "content": f"session {seed}: " + text(seed * 100, 120)}]


def test_a_shared_preamble_survives_the_release_of_one_session(tmp_path):
    server = preamble_server(tmp_path)
    server.start()
    try:
        pchat(server, "p10", psession(10))
        pchat(server, "p11", psession(11))       # shares the head: the preamble entry is saved here
        log = open(server.log_path, encoding="utf-8", errors="replace").read()
        saved = [int(n) for n in SAVED.findall(log)]
        assert saved, "precondition: no preamble entry was saved"
        n_preamble = min(saved)

        got = release(server, "p10")
        assert got["seats"] + got["ram_entries"] + got["disk_records"] >= 1, got

        # the other reader still names the entry, so a new session starts from it
        body = pchat(server, "p12", psession(12))
        assert cached(body) >= n_preamble, f"a new session reused {cached(body)} of a {n_preamble}-token preamble"
    finally:
        server.stop()


def test_keep_preamble_keeps_it_and_a_plain_release_of_every_reader_drops_it(tmp_path):
    server = preamble_server(tmp_path)
    server.start()
    try:
        pchat(server, "q10", psession(10))
        pchat(server, "q11", psession(11))
        log = open(server.log_path, encoding="utf-8", errors="replace").read()
        saved = [int(n) for n in SAVED.findall(log)]
        assert saved, "precondition: no preamble entry was saved"
        n_preamble = min(saved)

        release(server, "q10", "?keep=preamble")
        release(server, "q11", "?keep=preamble")
        assert cached(pchat(server, "q12", psession(12))) >= n_preamble, "keep=preamble lost the preamble"

        # every session that read it, released plainly: nothing holds it any more and it goes
        for sid in ("q10", "q11", "q12"):
            release(server, sid)
        assert cached(pchat(server, "q13", psession(13))) < n_preamble, "the preamble outlived all of its readers"
    finally:
        server.stop()
