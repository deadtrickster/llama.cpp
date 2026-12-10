#!/usr/bin/env python3
"""The traffic model of the agent soak: sessions that behave like letibot's agent seats.

What a session does here is what a coding agent does to a server all day: a long stable system
prompt with the tool definitions in the same leading block, turns that grow by a tool result,
the model's own reply re-sent verbatim on the next turn, occasional compaction (history replaced
by a summary written into the leading block, after the stable part), a cancel-and-resend of a
long prefill, and a `prompt_cache_key` per conversation.

The tool calls are the qwen3-coder XML shape production's template renders, with multi-line
arguments; the model emits them under the template's tool grammar, and a session re-sends them
the way a client does - `assistant.tool_calls` straight back from the response.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field

import requests

# ---------------------------------------------------------------------------------------------
# corpora: text that looks like what an agent exchanges. Deterministic, no RNG in the prompts.
# ---------------------------------------------------------------------------------------------

PROSE = (
    "The loader walks the index from the root and stops at the first entry whose key sorts above the target. "
    "On this tree the walk touches four pages per lookup and the page cache keeps all of them warm, so the "
    "cost is a few hundred nanoseconds and the code does not bother with a bloom filter. "
)

FILE_BODY = """fn resolve(store: &PackStore, want: &GroupId) -> Result<Bytes> {{
    // the writer appends under the store mutex, so a reader that copies path/offset/size out
    // under it and then reads the file is safe against a concurrent append
    let mut guard = store.mutex.lock();
    let slot = match guard.lookup(want) {{
        Some(slot) => slot.clone(),
        None => return Err(Error::Missing(want.clone())),
    }};
    drop(guard);
    read_at(&store.path, slot.offset, slot.size)   // O_DIRECT, 4 KiB aligned, bounce for the tail
}}
"""

PATCH = """--- a/tools/server/server-slot-sched.cpp
+++ b/tools/server/server-slot-sched.cpp
@@ -{a},{b} +{a},{c} @@
-    if (entry.spilled()) {{
-        return 0;
-    }}
+    // a covered entry writes nothing and must not be retried every pass: the caller remembers
+    // what this answered for its own prompt and skips it until the prompt moves
+    if (entry.spilled() || entry.disk_covered) {{
+        return 0;
+    }}
"""

SYSTEM_STABLE = (
    "You are letibot, a careful software engineering assistant working in a checked-out source\n"
    "tree. Answer in English unless the user writes in another language, in which case answer in\n"
    "theirs. Use your tools for questions about this tree, never guess at a file you have not read.\n"
    "When you change a file, keep the change minimal and say what it does in one line. Prefer the\n"
    "shortest answer that is complete. Do not restate status in place of acting. When a command is\n"
    "long, background it and keep working. Never touch another user's processes.\n"
) * 5

TOOLS = [
    {"type": "function", "function": {
        "name": "read",
        "description": "Read a file or a range of a file from the source tree.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "path relative to the tree root"},
            "offset": {"type": "integer", "description": "first line, 1-based"},
            "limit": {"type": "integer", "description": "how many lines"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "edit",
        "description": "Replace exact text in a file. old_string must occur exactly once.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "old_string": {"type": "string"},
            "new_string": {"type": "string"}},
            "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {
        "name": "grep",
        "description": "Search file contents for a pattern and return matching lines.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"},
            "context": {"type": "integer"}},
            "required": ["pattern"]}}},
]

# the identity probe's own leading block: long enough that its third turn carries a checkpoint at
# the grid, so the turn after a restart has somewhere below its tip to resume at
PROBE_SYSTEM = ("You are a careful assistant working in a checked-out source tree.\n" * 24) + PROSE * 60

FILES = ["tools/server/server-slot-sched.cpp", "tools/server/cache-pack.cpp",
         "tools/server/server-context.cpp", "src/llama-kv-cache.cpp",
         "common/arg.cpp", "tools/server/tests/utils.py"]

TASKS = [
    "The cache tier writes a record twice for one conversation. Find out why and fix it.",
    "The restore of a long conversation takes three seconds. Find where the time goes.",
    "A suspended generation is never resumed. Reproduce it and say which rung drops it.",
    "Pool pressure evicts the wrong conversation. Say which picker is responsible.",
    "The fold path re-prefills the preamble. Measure how many tokens that costs per fold.",
    "A prefill is not cancelled when the client disconnects. Find the delivery latency.",
]


def tool_response(i: int, size: int) -> str:
    """A read/edit/grep result: what an agent appends after a tool call, `size`-ish tokens."""
    body = []
    n = 0
    k = 0
    while n < size:
        k += 1
        if i % 3 == 0:
            piece = f"{k:5d}\t" + FILE_BODY.format()
        elif i % 3 == 1:
            piece = PATCH.format(a=100 + k, b=6, c=9)
        else:
            piece = f"src/llama-kv-cache.cpp:{1000 + k}:    cells = n_ctx - used;  // {PROSE[:80]}\n"
        body.append(piece)
        n += len(piece.split())
    return "<tool_response>\n" + "".join(body) + "</tool_response>"


def summary_of(turns: int, seed: int) -> str:
    """A compaction summary: what a fold puts into the leading block, after the stable part."""
    points = []
    for i in range(4 + seed % 3):
        points.append(f"- turn {turns - i}: {PROSE[:100 + 20 * i]}")
    return ("## Summary of the conversation so far\n"
            "The user asked about the cache tier. Established so far:\n" + "\n".join(points) + "\n")


# ---------------------------------------------------------------------------------------------
# request plumbing
# ---------------------------------------------------------------------------------------------

@dataclass
class Turn:
    """One request/response a session made, and the numbers the invariants read."""
    seq: int
    session: int
    kind: str                     # first | grow | tool | prose | resend | compact | cancel | pressure | probe
    lifetime: int                 # which server lifetime it ran against (0 = the first)
    t0: float
    t1: float
    prompt_n: int = 0             # tokens the server processed
    cache_n: int = 0              # tokens it reused
    predicted_n: int = 0          # tokens it generated
    prev_total: int = 0           # prompt tokens of the previous turn of this session (0 = none)
    prev_predicted: int = 0       # tokens that previous turn generated
    reply: str = ""
    tool_calls: list = field(default_factory=list)
    status: int = 0
    error: str = ""
    cancelled: bool = False
    log_off0: int = 0             # byte offset of the server log when the request was sent
    log_off1: int = 0             # ... and when its reply landed
    new_tokens: int = 0           # prompt tokens the client appended for this turn (its own estimate)
    expected_shared: int = 0      # compaction: the prefix this prompt shares with the one it replaced

    @property
    def new_total(self) -> int:
        return self.prompt_n + self.cache_n

    @property
    def new_tail(self) -> int:
        """tokens this prompt has that the previous turn's seat did not hold (client-side estimate)"""
        return self.new_total - (self.prev_total + self.prev_predicted)

    @property
    def reprefill(self) -> int:
        """tokens re-prefilled that the seat already had: the cost of a divergence"""
        return max(0, self.prompt_n - self.new_tail) if self.prev_total else 0


class Client:
    def __init__(self, server, session_id: int, key: str, timeout: float = 150):
        self.server = server
        self.session_id = session_id
        self.key = key
        self.timeout = timeout
        self.seq = 0

    # --- raw endpoints ---------------------------------------------------

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        r = requests.post(self.server.url("/tokenize"),
                          json={"content": text, "add_special": add_special,
                                "parse_special": parse_special}, timeout=120)
        r.raise_for_status()
        return r.json()["tokens"]

    def detokenize(self, ids: list[int]) -> str:
        r = requests.post(self.server.url("/detokenize"), json={"tokens": ids}, timeout=120)
        r.raise_for_status()
        return r.json()["content"]

    def apply_template(self, messages: list, tools: list, add_generation_prompt: bool = True) -> str:
        body = {"messages": messages, "add_generation_prompt": add_generation_prompt,
                "chat_template_kwargs": {"reasoning_effort": "off"}}
        if tools:
            body["tools"] = tools
        r = requests.post(self.server.url("/apply-template"), json=body, timeout=120)
        r.raise_for_status()
        return r.json()["prompt"]

    # --- a turn ----------------------------------------------------------

    def chat(self, messages: list, tools: list, kind: str, lifetime: int, prev: Turn | None,
             n_predict: int = 256, new_tokens: int = 0, cancel_after: float | None = None) -> Turn:
        self.seq += 1
        t = Turn(seq=self.seq, session=self.session_id, kind=kind, lifetime=lifetime,
                 t0=time.time(), t1=0.0,
                 prev_total=prev.new_total if prev else 0,
                 prev_predicted=prev.predicted_n if prev else 0,
                 new_tokens=new_tokens,
                 log_off0=self.server.log_size())
        body = {"messages": messages, "tools": tools, "n_predict": n_predict,
                "cache_prompt": True, "temperature": 0.0, "top_k": 1, "seed": 42,
                "prompt_cache_key": self.key,
                "chat_template_kwargs": {"reasoning_effort": "off"}}
        try:
            if cancel_after is None:
                r = requests.post(self.server.url("/v1/chat/completions"), json=body,
                                  timeout=self.timeout)
                t.status = r.status_code
                if r.status_code != 200:
                    t.error = r.text[:400]
                else:
                    j = r.json()
                    tm = j.get("timings") or {}
                    t.prompt_n = int(tm.get("prompt_n") or 0)
                    t.cache_n = int(tm.get("cache_n") or 0)
                    t.predicted_n = int(tm.get("predicted_n") or 0)
                    msg = j["choices"][0]["message"]
                    t.reply = msg.get("content") or ""
                    t.tool_calls = msg.get("tool_calls") or []
            else:
                # a client that disconnects mid-prefill: read the stream for a moment, then close
                r = requests.post(self.server.url("/v1/chat/completions"),
                                  json={**body, "stream": True}, timeout=self.timeout, stream=True)
                t.status = r.status_code
                try:
                    for line in r.iter_lines(chunk_size=1):
                        if time.time() - t.t0 >= cancel_after:
                            break
                finally:
                    r.close()
                t.cancelled = True
        except requests.exceptions.RequestException as err:
            t.error = f"{type(err).__name__}: {err}"
        t.t1 = time.time()
        t.log_off1 = self.server.log_size()
        return t

    def complete_greedy(self, prompt: str, n_predict: int = 24, n_probs: int = 5) -> dict:
        """one greedy answer with its top-k logprobs: the instrument the fork's own restore-equivalence gate
        uses, because a restore copies the state's floats and the answer's tokens plus the logprobs of each
        position are what tells a copied state from a wrong one"""
        r = requests.post(self.server.url("/completion"),
                          json={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                                "top_k": 1, "seed": 42, "cache_prompt": True, "ignore_eos": True,
                                "n_probs": n_probs, "post_sampling_probs": False},
                          timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"/completion answered {r.status_code}: {r.text[:300]}")
        j = r.json()
        tm = j.get("timings") or {}
        probs = j.get("completion_probabilities") or []
        return {
            "content": j.get("content") or "",
            "tokens": [p["id"] for p in probs] or j.get("tokens") or [],
            "logprobs": [{"id": p["id"],
                          "logprob": p.get("logprob"),
                          "top": [(t["id"], t.get("logprob")) for t in (p.get("top_logprobs") or [])]}
                         for p in probs],
            "prompt_n": int(tm.get("prompt_n") or 0),
            "cache_n": int(tm.get("cache_n") or 0),
            "predicted_n": int(tm.get("predicted_n") or 0),
        }

    def complete(self, prompt, n_predict: int, kind: str, lifetime: int,
                 prev: Turn | None, new_tokens: int = 0) -> Turn:
        """A turn over /completion: `prompt` is text, or token ids for a client that manages its own
        tokens (the raw spelling)."""
        self.seq += 1
        t = Turn(seq=self.seq, session=self.session_id, kind=kind, lifetime=lifetime,
                 t0=time.time(), t1=0.0,
                 prev_total=prev.new_total if prev else 0,
                 prev_predicted=prev.predicted_n if prev else 0,
                 new_tokens=new_tokens,
                 log_off0=self.server.log_size())
        try:
            r = requests.post(self.server.url("/completion"),
                              json={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                                    "top_k": 1, "seed": 42, "cache_prompt": True},
                              timeout=self.timeout)
            t.status = r.status_code
            if r.status_code != 200:
                t.error = r.text[:400]
            else:
                j = r.json()
                tm = j.get("timings") or {}
                t.prompt_n = int(tm.get("prompt_n") or 0)
                t.cache_n = int(tm.get("cache_n") or 0)
                t.predicted_n = int(tm.get("predicted_n") or 0)
                t.reply = j.get("content") or ""
                t.tool_calls = []
        except requests.exceptions.RequestException as err:
            t.error = f"{type(err).__name__}: {err}"
        t.t1 = time.time()
        t.log_off1 = self.server.log_size()
        return t


# a client-authored assistant reply, long enough that being refused its own spelling costs more than a
# turn's tail: the shape letibot's tool transport produces (a file written through `edit`, multi-line)
RAWS_PEER_PATH = "/build/tmp/soak/work/pack_store.rs"
RAWS_PEER_FILE = "".join(f"fn read_group_{i:02d}(store: &PackStore, id: GroupId) -> Result<Bytes> {{\n"
                         f"    // a reader copies path/offset/size out under the store mutex and then reads\n"
                         f"    let slot = store.lookup(id).ok_or(Error::Missing(id))?;\n"
                         f"    read_at(&store.path, slot.offset, slot.size)\n}}\n\n" for i in range(9))
RAWS_REPLY = ("I will write the reader into the pack store module.\n\n<tool_call>\n<function=edit>\n"
              "<parameter=path>\n" + RAWS_PEER_PATH + "\n</parameter>\n<parameter=old_string>\n\n"
              "</parameter>\n<parameter=new_string>\n" + RAWS_PEER_FILE + "\n</parameter>\n"
              "</function>\n</tool_call>")


def find_split(cl, ids: list[int], lo: int, hi: int):
    """The first token in ids[lo:hi] whose piece the tokenizer spells differently when cut in two: the
    ids of the halves spell the same bytes as the one token. That is the split the model's own sampled
    stream carries and a re-render cannot reproduce - the divergence a respell is there to absorb."""
    for i in range(lo, min(hi, len(ids))):
        try:
            piece = cl.detokenize([ids[i]])
        except Exception:
            continue
        if len(piece) < 3:
            continue
        for k in range(1, len(piece)):
            try:
                halves = (cl.tokenize(piece[:k], add_special=False, parse_special=False)
                          + cl.tokenize(piece[k:], add_special=False, parse_special=False))
                if halves != [ids[i]] and cl.detokenize(halves) == piece:
                    return i, halves
            except Exception:
                continue
    return None


# ---------------------------------------------------------------------------------------------
# a session
# ---------------------------------------------------------------------------------------------

@dataclass
class Session:
    sid: int
    task: str
    history: list = field(default_factory=list)   # messages after the leading system message
    summary: str = ""                             # compaction summary, appended to the stable part
    turns: int = 0
    last: Turn | None = None
    compactions: int = 0

    @property
    def key(self) -> str:
        return f"soak-session-{self.sid:02d}"

    def messages(self) -> list:
        head = SYSTEM_STABLE
        if self.summary:
            head = head + "\n" + self.summary
        return [{"role": "system", "content": head}] + list(self.history)

    def preamble_tokens(self, client: Client) -> int:
        """the leading block as the server tokenizes it; the rung a fold resumes from lands here"""
        text = client.apply_template(self.messages()[:1], TOOLS, add_generation_prompt=False)
        return len(client.tokenize(text, add_special=True, parse_special=True))

    # --- the conversation moves -------------------------------------------

    def user_turn(self, i: int) -> str:
        return (f"Turn {self.turns + 1}: {self.task} "
                f"Look at {FILES[i % len(FILES)]} and say what the relevant part does. "
                + (PROSE * (1 + i % 3)))

    def append(self, msg: dict) -> None:
        self.history.append(msg)

    def append_reply(self, turn: Turn) -> None:
        """the client sends the model's own reply back, structured the way it arrived"""
        m = {"role": "assistant", "content": turn.reply or ""}
        if getattr(turn, "tool_calls", None):
            m["tool_calls"] = turn.tool_calls
        self.history.append(m)

    def compact(self) -> None:
        """history replaced by a summary that goes into the leading block, after the stable part"""
        self.summary = summary_of(self.turns, self.sid)
        self.history = [{"role": "user", "content": self.user_turn(0)}]
        self.compactions += 1
