import hashlib
import json
import os
import threading
import time

import pytest
import requests
from utils import *

# [delta] delta turns, docs/delta-turns.md: a request names the previous response and sends only the new messages.
# Every server here runs with LLAMA_DELTA_VERIFY=1, so each delta prompt is also rendered in full and a difference
# answers 409 verify_mismatch: a 200 on a delta is a token-identical prompt.

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DELTA_TEST_DATA", "/build/tmp/delta-turns-data")
MODEL = os.environ.get("DELTA_TEST_MODEL") or os.path.join(DATA, "stories15M-q4_0.gguf")
TEMPLATE = os.environ.get("DELTA_TEST_TEMPLATE") or os.path.join(DATA, "darwin-prod.jinja")

TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

SYSTEM = {"role": "system", "content": "You are a careful assistant. " * 20}


def make_server(tmp_path, *, slots: int = 1, cache_ram: int = 256, disk: bool = False, disk_mib: int = 256,
                delta: bool = True, n_ctx: int = 8192, extra_env: dict | None = None,
                template: str | None = None) -> ServerProcess:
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
    sp.n_threads = 4
    sp.n_slots = slots
    sp.n_ctx = n_ctx
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.jinja = True
    sp.chat_template_file = template or TEMPLATE
    sp.cache_ram = cache_ram
    if disk:
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir, exist_ok=True)
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = disk_mib
    # stories15M was trained on 128 tokens and the server caps a slot at that: the test needs longer prompts
    arch = os.environ.get("DELTA_TEST_ARCH", "llama")
    sp.extra_args = ["--override-kv", f"{arch}.context_length=int:{n_ctx}"] + (["--delta-turns"] if delta else ["--no-delta-turns"])
    sp.extra_args += os.environ.get("DELTA_TEST_ARGS", "").split()
    sp.log_path = str(tmp_path / "server.log")
    more = dict(kv.split("=", 1) for kv in os.environ.get("DELTA_TEST_ENV", "").split())
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_DELTA_VERIFY": "1", **more, **(extra_env or {})}
    return sp


def body_bytes(messages: list, extra: dict | None = None, **after) -> tuple[bytes, str]:
    """a byte-stable body: stable fields, messages, volatile fields. Returns the bytes and the hash a delta that
    follows this request sends: sha256 of the bytes through the last message element"""
    head = {"model": "stories", "tools": TOOLS, **(extra or {})}
    s = "{" + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in head.items())
    s += ',"messages":[' + ",".join(json.dumps(m) for m in messages)
    end = len(s)
    tail = {"max_tokens": 8, "temperature": 0.0, **after}
    s += "]," + ",".join(f"{json.dumps(k)}:{json.dumps(v)}" for k, v in tail.items()) + "}"
    b = s.encode()
    return b, hashlib.sha256(b[:end]).hexdigest()


def post(server: ServerProcess, b: bytes, headers: dict | None = None) -> requests.Response:
    return requests.post(server.make_url("/v1/chat/completions"), data=b,
                         headers={"Content-Type": "application/json", **(headers or {})}, timeout=600)


def reply_of(body: dict) -> dict:
    msg = body["choices"][0]["message"]
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        out["reasoning_content"] = msg["reasoning_content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


class Conversation:
    """a client: full body first, then deltas; a 409 resend_full makes it resend the whole history once"""

    def __init__(self, server: ServerProcess, tag: str):
        self.server = server
        self.history = [SYSTEM, {"role": "user", "content": f"Conversation {tag}. Tell me a long story about {tag}."}]
        self.sent = 0
        self.prev_id = None
        self.prev_hash = None
        self.last = None
        self.headers: dict | None = None

    def turn(self, delta: bool = True, extra: dict | None = None) -> requests.Response:
        if delta and self.prev_id is not None:
            tail = self.history[self.sent:]
            b, h = body_bytes(tail, extra, previous_response_id=self.prev_id, conversation_hash=self.prev_hash)
            # the delta fields are volatile: after the messages. The hash of this body is what the next turn sends
        else:
            b, h = body_bytes(self.history, extra)
        res = post(self.server, b, self.headers)
        self.last = res
        if res.status_code == 200:
            body = res.json()
            st = body.get("delta_state") or {}
            self.prev_id = st.get("response_id")
            self.prev_hash = h
            self.sent = len(self.history)
            self.history.append(reply_of(body))
        return res

    def add_user(self, text: str):
        self.history.append({"role": "user", "content": text})

    def add_tool_turn(self, text: str):
        # the assistant asked for a tool: rewrite the reply as a call, then the result
        call = {"id": f"call_{len(self.history)}", "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})}}
        self.history[-1] = {**self.history[-1], "tool_calls": [call]}
        self.history.append({"role": "tool", "tool_call_id": call["id"], "content": text})


def state_of(res: requests.Response) -> dict:
    assert res.status_code == 200, f"{res.status_code}: {res.text[:500]}"
    assert "x-llama-delta-hit" in {k.lower() for k in res.headers}, f"no x-llama-delta-hit: {dict(res.headers)}"
    return res.json()["delta_state"]


def error_of(res: requests.Response) -> dict:
    assert res.status_code == 409, f"expected 409, got {res.status_code}: {res.text[:500]}"
    err = res.json()["error"]
    assert err["code"] == "resend_full"
    return err


def test_seat_hit_is_token_identical(tmp_path):
    server = make_server(tmp_path)
    server.start()
    c = Conversation(server, "A")
    st = state_of(c.turn())
    assert st["hit"] == "full" and st["tier"] == "seat" and st["response_id"]
    for i in range(4):
        if i % 2:
            c.add_user(f"And then? part {i}")
        else:
            c.add_tool_turn(f"file contents {i} " * 30)
        res = c.turn()
        st = state_of(res)
        assert st["hit"] == "seat", st
        assert res.headers["x-llama-delta-hit"] == "seat"
        assert st["reused"] > st["prefilled"], st
    server.stop()


def test_stream_final_chunk_carries_state(tmp_path):
    server = make_server(tmp_path)
    server.start()
    c = Conversation(server, "S")
    state_of(c.turn())
    c.add_user("Go on.")
    b, _ = body_bytes(c.history[c.sent:], None, previous_response_id=c.prev_id, conversation_hash=c.prev_hash,
                      stream=True, stream_options={"include_usage": True})
    res = requests.post(server.make_url("/v1/chat/completions"), data=b, stream=True,
                        headers={"Content-Type": "application/json"}, timeout=600)
    assert res.status_code == 200
    assert res.headers.get("x-llama-delta-hit") == "seat"
    states = []
    for line in res.iter_lines():
        line = line.decode()
        if line.startswith("data: ") and "[DONE]" not in line:
            chunk = json.loads(line[6:])
            if "delta_state" in chunk:
                assert chunk["choices"] and chunk["choices"][0]["finish_reason"] is not None
                states.append(chunk["delta_state"])
    assert len(states) == 1, states
    assert states[0]["hit"] == "seat" and states[0]["response_id"]
    server.stop()


def test_ram_hit_after_the_seat_is_taken(tmp_path):
    server = make_server(tmp_path, slots=1, cache_ram=256)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    b = Conversation(server, "B")
    state_of(b.turn())
    a.add_user("Continue the story.")
    st = state_of(a.turn())
    assert st["hit"] == "ram", st
    server.stop()


def push_until(server: ServerProcess, a: Conversation, want: str, limit: int = 12) -> dict:
    """other conversations take the seat and the RAM tier until the probe puts a's state in `want`. How many it
    takes depends on the tier's budget and on how the model's state is sized, so the probe decides, not a count"""
    probe = {}
    for i in range(limit):
        state_of(Conversation(server, f"other{i}").turn())
        res = server.make_request("GET", f"/v1/delta/{a.prev_id}")
        # the record goes with the last state that held it: an unknown id is a state gone from every tier
        probe = res.body if res.status_code != 404 else {"tier": "gone"}
        if probe.get("tier") == want:
            break
    return probe


def test_disk_hit_after_ram_is_full(tmp_path):
    server = make_server(tmp_path, slots=1, cache_ram=1, disk=True)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    probe = push_until(server, a, "disk")
    assert probe.get("tier") == "disk", probe
    a.add_user("Continue the story.")
    st = state_of(a.turn())
    assert st["hit"] == "disk", (st, probe)
    server.stop()


def test_gone_after_eviction_is_409(tmp_path):
    # no disk tier and a RAM tier too small to hold anything: the state lives only on the seat
    server = make_server(tmp_path, slots=1, cache_ram=0)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    probe = push_until(server, a, "gone")
    assert probe.get("tier") == "gone", probe
    a.add_user("Continue the story.")
    err = error_of(a.turn())
    assert err["reason"] in ("gone", "unknown_id"), err
    # the retry rule: the whole conversation, which answers with a new id
    st = state_of(a.turn(delta=False))
    assert st["hit"] == "full" and st["response_id"]
    server.stop()


def test_a_delta_after_disk_gc_is_prefilled_from_its_stub(tmp_path):
    # a 1 MiB disk tier keeps almost nothing: older conversations are collected. The id's stub still names its
    # tokens, so the delta runs from whatever is left and prefills the rest
    server = make_server(tmp_path, slots=1, cache_ram=1, disk=True, disk_mib=1)
    server.start()
    a = Conversation(server, "A")
    # long enough that the preamble a seat shares with another conversation stays under the 90% floor
    a.history[1]["content"] += " " + "Some context here. " * 220
    state_of(a.turn())
    probe = push_until(server, a, "gone", limit=24)
    assert probe.get("tier") == "gone", f"the disk tier kept the state: {probe}"
    a.add_user("Continue the story.")
    st = state_of(a.turn())
    assert st["hit"] == "partial" and st["gap"] > 0, st
    server.stop()


# a record rides the state it describes: the disk tier's record carries it through a restart
def test_restart_hits_the_record_on_disk(tmp_path):
    server = make_server(tmp_path, disk=True)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    a.add_user("Continue the story.")
    state_of(a.turn())
    server.stop()
    server.start()
    probe = server.make_request("GET", f"/v1/delta/{a.prev_id}")
    assert probe.status_code == 200 and probe.body["tier"] == "disk", probe.body
    a.add_user("And then?")
    st = state_of(a.turn())
    assert st["hit"] == "disk" and st["reused"] > st["prefilled"], st
    server.stop()


# a shutdown with a turn in flight writes the state of that turn, and it must still name the last response that
# finished: that is the id the client resends against when the cut request never answered. The template ends the
# assistant prompt with a space, so the reply's first word tokenizes with that space in the next render: the
# generation prompt's last token is not a token prefix of the conversation that continues it. Turn 2's own record
# does not fit the tiny disk tier, so the record the shutdown writes is the only one that can carry the id
def test_restart_after_an_inflight_turn_keeps_the_last_finished_id(tmp_path):
    os.makedirs(tmp_path, exist_ok=True)
    tmpl = tmp_path / "space-prompt.jinja"
    tmpl.write_text(
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n ' + m['content'] + '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n ' }}{% endif %}")
    server = make_server(tmp_path, disk=True, disk_mib=2, n_ctx=8192, template=str(tmpl))
    server.n_predict = None
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    a.add_user("Continue the story.")
    state_of(a.turn())
    prev_id, prev_hash = a.prev_id, a.prev_hash
    # turn 3's tail opens with a reply that starts with a letter: the assistant prompt's trailing space
    # tokenizes with it, while the model's own reply starts with a digit the tokenizer keeps apart
    tail = [{"role": "assistant", "content": "Answer the question."}, {"role": "user", "content": "And then?"}]

    # turn 3: its answer never arrives, the server is stopped while it is generating
    b, _ = body_bytes(tail, None, previous_response_id=prev_id, conversation_hash=prev_hash,
                      max_tokens=4096, stream=True)
    res = requests.post(server.make_url("/v1/chat/completions"), data=b, stream=True,
                        headers={"Content-Type": "application/json"}, timeout=600)
    assert res.status_code == 200, res.text[:500]
    started = False
    for line in res.iter_lines():
        line = line.decode()
        if line.startswith("data: ") and "[DONE]" not in line:
            chunk = json.loads(line[6:])
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                started = True
                break
    assert started, "turn 3 never started generating"
    server.stop()
    res.close()

    server.start()
    # the client's retry of turn 3 names turn 2's id: it hits the state rather than answering unknown_id
    b, _ = body_bytes(tail, None, previous_response_id=prev_id, conversation_hash=prev_hash)
    st = state_of(post(server, b))
    assert st["hit"] == "disk" and st["reused"] > st["prefilled"], st
    probe = server.make_request("GET", f"/v1/delta/{prev_id}")
    assert probe.status_code == 200, probe.body
    server.stop()


def test_a_retry_after_a_restart_resolves_the_id_the_next_turn_superseded_it(tmp_path):
    """turn 2 continued turn 1's id and its record superseded turn 1's: on this template turn 1's prompt is a token
    prefix of turn 2's, so the shorter record is released when the longer one lands. After a restart the client
    retries turn 2, naming turn 1's id again: turn 2's record carries the id it continued in its header, so the
    retry resolves instead of answering unknown_id"""
    server = make_server(tmp_path, slots=1, cache_ram=1, disk=True, template=SHADOW_TEMPLATE)
    server.start()
    try:
        a = Conversation(server, "Retry")
        state_of(a.turn())
        id1, hash1, sent1 = a.prev_id, a.prev_hash, a.sent
        a.add_user("Continue the story.")
        state_of(a.turn())
        probe = push_until(server, a, "disk")
        assert probe.get("tier") == "disk", f"precondition: turn 2 never left for its record: {probe}"
        server.stop()
        server.start()
        # turn 1's record went when turn 2's landed: only that header can still carry the id
        assert server.make_request("GET", f"/v1/delta/{id1}").status_code == 200

        # the retry: the same tail as turn 2, on turn 1's id
        tail = a.history[sent1:sent1 + 2]
        b, _ = body_bytes(tail, None, previous_response_id=id1, conversation_hash=hash1)
        st = state_of(post(server, b))
        assert st["reused"] > st["prefilled"], st
    finally:
        server.stop()


# another replica that reads this one's directory finds the record in the peer's header and continues the turn
def test_peer_replica_hits_the_record(tmp_path):
    a_srv = make_server(tmp_path / "a", disk=True)
    a_srv.start()
    a = Conversation(a_srv, "A")
    state_of(a.turn())
    a.add_user("Continue the story.")
    state_of(a.turn())
    a_srv.stop()

    b_srv = make_server(tmp_path / "b", disk=True)
    b_srv.cache_disk_peer = [str(tmp_path / "a" / "cache")]
    b_srv.start()
    try:
        a.server = b_srv
        a.add_user("And then?")
        st = state_of(a.turn())
        assert st["hit"] in ("disk", "peer") and st["reused"] > st["prefilled"], st
    finally:
        b_srv.stop()


# without a disk tier nothing survives a restart, and the 409 says the id is an earlier process's
def test_restart_without_disk_is_409_unknown_id(tmp_path):
    server = make_server(tmp_path)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    server.stop()
    server.start()
    a.add_user("Continue the story.")
    assert error_of(a.turn())["reason"] == "unknown_id"
    server.stop()


def test_hash_and_params_mismatch_are_409(tmp_path):
    server = make_server(tmp_path)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    a.add_user("Continue.")
    good_hash = a.prev_hash
    a.prev_hash = "0" * 64
    assert error_of(a.turn())["reason"] == "hash_mismatch"
    a.prev_hash = good_hash
    assert error_of(a.turn(extra={"chat_template_kwargs": {"reasoning_effort": "low"}}))["reason"] == "params_changed"
    state_of(a.turn())
    server.stop()


# the same tools serialized with their keys in another order (a proxy that sorts keys) and 1.0 for 1: one params key
PERMUTED_TOOLS = [{"function": {
    "parameters": {"required": ["path"], "properties": {"path": {"type": "string"}}, "type": "object"},
    "description": "read a file", "name": "read_file"}, "type": "function"}]


def test_tools_with_their_keys_reordered_continue_the_delta(tmp_path):
    server = make_server(tmp_path)
    server.start()
    a = Conversation(server, "A")
    state_of(a.turn())
    a.add_user("Continue.")
    st = state_of(a.turn(extra={"tools": PERMUTED_TOOLS}))
    assert st["hit"] in ("seat", "ram"), st
    server.stop()


def test_unknown_id_and_probe(tmp_path):
    server = make_server(tmp_path)
    server.start()
    b, _ = body_bytes([{"role": "user", "content": "hi"}], None, previous_response_id="chatcmpl-nope",
                      conversation_hash="0")
    assert error_of(post(server, b))["reason"] == "unknown_id"
    assert server.make_request("GET", "/v1/delta/chatcmpl-nope").status_code == 404
    a = Conversation(server, "A")
    state_of(a.turn())
    probe = server.make_request("GET", f"/v1/delta/{a.prev_id}")
    assert probe.status_code == 200 and probe.body["tier"] == "seat", probe.body
    props = server.make_request("GET", "/props")
    assert props.body["delta_turns"]["enabled"] is True
    server.stop()


def test_disabled_server_refuses_a_delta(tmp_path):
    server = make_server(tmp_path, delta=False)
    server.start()
    b, _ = body_bytes([{"role": "user", "content": "hi"}], None, previous_response_id="chatcmpl-x",
                      conversation_hash="0")
    assert error_of(post(server, b))["reason"] == "disabled"
    assert server.make_request("GET", "/props").body["delta_turns"]["enabled"] is False
    server.stop()


def test_concurrent_sessions(tmp_path):
    server = make_server(tmp_path, slots=2, cache_ram=512, disk=True)
    server.start()
    convs = [Conversation(server, t) for t in "ABCDEF"]
    errors: list[str] = []
    hits: list[str] = []
    lock = threading.Lock()

    def run(c: Conversation):
        try:
            res = c.turn()
            state_of(res)
            for i in range(5):
                c.add_tool_turn(f"result {i} " * 20) if i % 2 else c.add_user(f"next {i}")
                res = c.turn()
                if res.status_code == 409:
                    err = error_of(res)
                    if err["reason"] != "gone":
                        raise AssertionError(f"409 {err}")
                    with lock:
                        hits.append("409")
                    res = c.turn(delta=False)
                with lock:
                    hits.append(state_of(res)["hit"])
        except Exception as e:  # noqa: BLE001 - reported below
            with lock:
                errors.append(repr(e))

    threads = [threading.Thread(target=run, args=(c,)) for c in convs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    server.stop()
    assert not errors, errors
    assert hits.count("409") < len(hits), hits
    print("hits", hits)


# [shadow] a second, compacted lineage of the same conversation, extended by prefill-only turns in the background
# and switched to at compaction with a short tail (docs/delta-turns.md, "Shadow lineage")

def summary(i: int, n: int = 60) -> list:
    """one compacted chunk, a user message"""
    return [{"role": "user", "content": f"Summary {i}: " + " ".join(f"fact{i}-{k} holds" for k in range(n))}]


# darwin's template writes an effort line after the last non-assistant message, so each extension re-renders the end
# of the one before. The server resumes at the special token before it, which needs a vocab with the template's
# special tokens (tests/test-delta-turns.cpp --shadow covers that with the fleet's vocab); stories15M has none, so
# these tests run the Qwen4 template, which renders a message the same whatever follows it
SHADOW_TEMPLATE = os.environ.get("DELTA_TEST_SHADOW_TEMPLATE") or os.path.join(DATA, "qwen4.tmpl.jinja")


class Lineage:
    """a client lineage: a full body first, then deltas; extensions are prefill-only"""

    def __init__(self, server: ServerProcess, first: list, session: str):
        self.server = server
        self.history = list(first)
        self.sent = 0
        self.prev_id = None
        self.prev_hash = None
        self.headers = {"X-Session-Id": session}

    def send(self, new: list, *, extend: bool, priority: str | None = None, **after) -> requests.Response:
        self.history += new
        vol = {"max_tokens": 0, "add_generation_prompt": False} if extend else {"max_tokens": 16}
        vol.update(after)
        if self.prev_id is None:
            b, h = body_bytes(self.history, None, **vol)
        else:
            b, h = body_bytes(self.history[self.sent:], None, previous_response_id=self.prev_id,
                              conversation_hash=self.prev_hash, **vol)
        hdr = dict(self.headers)
        if priority:
            hdr["x-llama-priority"] = priority
        res = post(self.server, b, hdr)
        if res.status_code == 200:
            st = res.json()["delta_state"]
            self.prev_id, self.prev_hash, self.sent = st["response_id"], h, len(self.history)
        return res


def test_shadow_lineage_matches_a_full_prefill(tmp_path):
    """three prefill-only extensions and a tail give the answer a full prefill of the same compacted body gives"""
    server = make_server(tmp_path, slots=1, template=SHADOW_TEMPLATE)
    server.start()
    shadow = Lineage(server, [SYSTEM], "s-1")
    for i in range(3):
        res = shadow.send(summary(i), extend=True, priority="batch")
        st = state_of(res)
        assert st["response_id"] and st["tier"] == "seat", st
        assert res.json()["usage"]["completion_tokens"] == 0
    tail = [{"role": "user", "content": "Now continue from the summaries."}]
    res = shadow.send(tail, extend=False)
    st = state_of(res)
    assert st["hit"] == "seat", st
    got = res.json()
    server.stop()

    ref = make_server(tmp_path / "ref", slots=1, template=SHADOW_TEMPLATE)
    ref.start()
    b, _ = body_bytes([SYSTEM] + [m for i in range(3) for m in summary(i)] + tail, None, max_tokens=16)
    want = post(ref, b).json()
    ref.stop()

    assert got["usage"]["prompt_tokens"] == want["usage"]["prompt_tokens"]
    assert got["choices"][0]["message"] == want["choices"][0]["message"], (got["choices"], want["choices"])


def test_a_cancelled_extension_leaves_the_lineage_where_it_was(tmp_path):
    server = make_server(tmp_path, slots=1, n_ctx=65536, template=SHADOW_TEMPLATE)
    server.start()
    shadow = Lineage(server, [SYSTEM] + summary(0), "s-2")
    state_of(shadow.send([], extend=True))
    kept_id, kept_hash, kept_sent = shadow.prev_id, shadow.prev_hash, shadow.sent

    # a long extension, cancelled while it prefills
    big = summary(1, n=6000)
    b, _ = body_bytes(big, None, previous_response_id=kept_id, conversation_hash=kept_hash,
                      max_tokens=0, add_generation_prompt=False, stream=True, return_progress=True)
    res = requests.post(server.make_url("/v1/chat/completions"), data=b, stream=True, timeout=600,
                        headers={"Content-Type": "application/json", "x-llama-priority": "batch"})
    assert res.status_code == 200
    cancelled_id = None
    for line in res.iter_lines():
        line = line.decode()
        if line.startswith("data: ") and "[DONE]" not in line:
            chunk = json.loads(line[6:])
            cancelled_id = chunk.get("id")
            assert "delta_state" not in chunk, "the extension finished before it could be cancelled"
            break
    res.close()
    assert cancelled_id
    time.sleep(2)

    assert server.make_request("GET", f"/v1/delta/{cancelled_id}").status_code == 404
    b, _ = body_bytes([{"role": "user", "content": "hi"}], None, previous_response_id=cancelled_id, conversation_hash="0")
    err = error_of(post(server, b))
    assert err["reason"] == "unknown_id" and err["cause"] == "cancelled", err
    assert server.make_request("GET", f"/v1/delta/{kept_id}").status_code == 200
    # the lineage goes on from its last complete extension
    shadow.history = shadow.history[:kept_sent]
    shadow.prev_id, shadow.prev_hash, shadow.sent = kept_id, kept_hash, kept_sent
    st = state_of(shadow.send(summary(2), extend=True))
    assert st["hit"] in ("seat", "ram"), st
    server.stop()


def test_two_lineages_of_one_session_and_the_old_one_ages_out(tmp_path):
    # two seats and a RAM tier: both lineages stay warm while they are used
    server = make_server(tmp_path, slots=2, cache_ram=256, template=SHADOW_TEMPLATE)
    server.start()
    main = Lineage(server, [SYSTEM, {"role": "user", "content": "Long conversation " * 40}], "s-3")
    state_of(main.send([], extend=False))
    shadow = Lineage(server, [SYSTEM] + summary(0), "s-3")
    state_of(shadow.send([], extend=True, priority="batch"))
    for i in range(2):
        main.history.append({"role": "assistant", "content": "ok"})
        st = state_of(main.send([{"role": "user", "content": f"more {i}"}], extend=False))
        assert st["hit"] in ("seat", "ram"), st
        st = state_of(shadow.send(summary(i + 1), extend=True, priority="batch"))
        assert st["hit"] in ("seat", "ram"), st
    server.stop()

    # no RAM tier and one seat: once the session moves to the shadow lineage, the old one is collected by the
    # normal eviction and a delta on it is a 409, not a pin. Its record went with its state
    server = make_server(tmp_path / "gc", slots=1, cache_ram=0, template=SHADOW_TEMPLATE)
    server.start()
    main = Lineage(server, [SYSTEM, {"role": "user", "content": "Long conversation " * 40}], "s-4")
    state_of(main.send([], extend=False))
    shadow = Lineage(server, [SYSTEM] + summary(0), "s-4")
    for i in range(3):
        state_of(shadow.send(summary(i + 1) if i else [], extend=True, priority="batch"))
    main.history.append({"role": "assistant", "content": "ok"})
    err = error_of(main.send([{"role": "user", "content": "still there?"}], extend=False))
    assert err["reason"] in ("gone", "unknown_id"), err
    st = state_of(shadow.send([{"role": "user", "content": "go on"}], extend=False))
    assert st["hit"] == "seat", st
    server.stop()


# [branch] one id continued twice (after a compaction swap the live chain and the shadow both go on from it): ids are
# immutable, each continuation gets its own, and both read the shared prefix from whichever tier holds it

def branch(server: ServerProcess, base: Lineage, tail: list, priority: str | None = None) -> requests.Response:
    b, _ = body_bytes(tail, None, previous_response_id=base.prev_id, conversation_hash=base.prev_hash, max_tokens=8)
    hdr = dict(base.headers)
    if priority:
        hdr["x-llama-priority"] = priority
    return post(server, b, hdr)


def full_prompt_tokens(server: ServerProcess, messages: list) -> int:
    b, _ = body_bytes(messages, None, max_tokens=1)
    res = post(server, b)
    assert res.status_code == 200, res.text[:300]
    return res.json()["usage"]["prompt_tokens"]


@pytest.mark.parametrize("concurrent", [False, True])
def test_one_id_continued_by_two_branches(tmp_path, concurrent):
    server = make_server(tmp_path, slots=2, cache_ram=256, template=SHADOW_TEMPLATE)
    server.start()
    base = Lineage(server, [SYSTEM, {"role": "user", "content": "Shared history " * 60}], "s-5")
    state_of(base.send([], extend=False))
    base.history.append({"role": "assistant", "content": "ok"})
    tails = [[{"role": "assistant", "content": "ok"}, {"role": "user", "content": f"branch {k} " * (10 + 5 * k)}]
             for k in range(2)]

    results: list = [None, None]
    if concurrent:
        threads = [threading.Thread(target=lambda k=k: results.__setitem__(k, branch(server, base, tails[k])))
                   for k in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for k in range(2):
            results[k] = branch(server, base, tails[k])

    ids = set()
    for k, res in enumerate(results):
        # LLAMA_DELTA_VERIFY=1: a 200 is a prompt token-identical to the full render of base + this tail
        st = state_of(res)
        body = res.json()
        print(f"branch {k} ({'concurrent' if concurrent else 'sequential'}): hit {st['hit']}, reused {st['reused']}, "
              f"prefilled {st['prefilled']}")
        assert st["response_id"] and st["response_id"] != base.prev_id
        ids.add(st["response_id"])
        want = full_prompt_tokens(server, base.history[:-1] + tails[k])
        assert body["usage"]["prompt_tokens"] == want
        # the shared history is not prefilled again
        assert st["reused"] > st["prefilled"], st
    assert len(ids) == 2
    # the base id is untouched by both: a third branch still continues from it
    st = state_of(branch(server, base, [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "third"}]))
    assert st["hit"] in ("seat", "ram"), st
    server.stop()


def test_unknown_id_says_why(tmp_path):
    """an unknown id's 409 names its cause, and whether the full body will start from the previous turn's bytes"""
    b, _ = body_bytes([{"role": "user", "content": "hi"}], None, previous_response_id="chatcmpl-nope",
                      conversation_hash="0")

    # one seat, no RAM or disk tier: B's turn takes A's state, and A's record goes with it
    server = make_server(tmp_path / "one", cache_ram=0)
    server.start()
    try:
        assert error_of(post(server, b))["cause"] == "never_seen"

        a = Conversation(server, "A")
        a.headers = {"X-Session-Id": "sess-a"}
        state_of(a.turn())
        bconv = Conversation(server, "B")
        state_of(bconv.turn())
        a.add_user("Continue the story.")
        err = error_of(a.turn())
        assert err["reason"] == "unknown_id" and err["cause"] == "evicted", err
        assert err["full_hits_prefix"] is True, err

        # a session the ingest path holds nothing for
        c = Conversation(server, "C")
        c.prev_id, c.prev_hash, c.sent = a.prev_id, a.prev_hash, len(c.history)
        c.headers = {"X-Session-Id": "sess-nobody"}
        c.add_user("More.")
        err = error_of(c.turn())
        assert err["full_hits_prefix"] is False, err

        # another backend's id
        other = make_server(tmp_path / "two")
        other.start()
        try:
            d = Conversation(other, "D")
            state_of(d.turn())
            d.server = server
            d.add_user("Continue.")
            assert error_of(d.turn())["cause"] == "other_backend"
        finally:
            other.stop()

        # an earlier process of this backend: the same host and port
        e = Conversation(server, "E")
        state_of(e.turn())
        port = server.server_port
        server.stop()
        import utils as _u
        _u._PORTS_TAKEN.add(port)
        server.server_port = port
        server._port_claimed = True
        server.start()
        e.add_user("Continue.")
        assert error_of(e.turn())["cause"] == "restarted"
    finally:
        server.stop()


def test_the_hit_is_echoed_in_the_usage_chunk(tmp_path):
    """x-llama-delta-hit is a header, sent before the stream; the stream's usage chunk says the same at its end"""
    server = make_server(tmp_path)
    server.start()
    try:
        c = Conversation(server, "U")
        state_of(c.turn())
        c.add_user("Go on.")
        b, _ = body_bytes(c.history[c.sent:], None, previous_response_id=c.prev_id, conversation_hash=c.prev_hash,
                          stream=True, stream_options={"include_usage": True})
        res = requests.post(server.make_url("/v1/chat/completions"), data=b, stream=True,
                            headers={"Content-Type": "application/json"}, timeout=600)
        assert res.status_code == 200
        hits = []
        for line in res.iter_lines():
            line = line.decode()
            if line.startswith("data: ") and "[DONE]" not in line:
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    hits.append(chunk.get("delta_hit"))
        assert hits == [res.headers["x-llama-delta-hit"]], (hits, res.headers.get("x-llama-delta-hit"))

        # and a non-streamed body carries it beside delta_state
        c2 = Conversation(server, "V")
        body = c2.turn().json()
        assert body["delta_hit"] == "full", body.get("delta_hit")
    finally:
        server.stop()
