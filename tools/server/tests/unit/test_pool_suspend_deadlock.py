"""
A full KV pool drains when no generation can leave it.

More generations than the pool holds, and a state arena too small for any sequence's copy. A suspend or a park
that cannot move its victim out of the pool must not take the victim's seat: a sequence without a seat that keeps
its cells runs nothing and frees nothing, and once every sequence is in that state the server serves nobody
(/health 503) until a restart. The victim keeps running and the asker waits; the generation that needs the fewest
cells always gets them, by a move to the disk tier when one is open, else by dropping another sequence's cells for
a later re-prefill.
"""
import base64
import http.client
import json
import os
import re
import struct
import threading
import time
import zlib

from utils import *

POOL = 1536            # cells: two conversations and their generations fit, five do not
PROMPT_TOKENS = 320
GEN_TOKENS = 400
N_CONV = 5
ARENA_MIB = 2          # one granule, smaller than any of these sequences' copies (3.8-3.9 MiB)

# with a disk tier the arena must hold a move's staging (rows in 1 MiB pieces, the record's own state) and still be
# too small for a sequence's copy (13-14 MiB here): deeper conversations, and no context checkpoints, which would
# fill an arena this small on their own
DISK_POOL = 8192
DISK_PROMPT_TOKENS = 1800
DISK_ARENA_MIB = 12

ARRIVE_S = 0.05
RUN_S = 300            # a server that progresses finishes well inside this on CPU
STALL_MS = 90000       # /health 503 bound; a move on a busy shared disk took 45 s
QUIET_S = 120          # no stream got a token for this long: the server stalled
LOG_CAP = 256 << 20    # a spinning scheduler writes gigabytes of log; past this the run is a stall

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

DROPPED = re.compile(r"\[pool\] sequence \d+ dropped for a later re-prefill")
MOVED = re.compile(r"\[move\] sequence \d+ mid-flight .* went to disk")


def png(w: int = 64, h: int = 64) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13) % 256, (x * y) % 256, (x + y * 3) % 256)) for x in range(w))
                    for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def _mk(log_path: str, kv_dir: str | None, env: dict | None = None, **kw) -> ServerProcess:
    """small-test is hybrid (recurrent layers and checkpoints) and reads images, as darwin does"""
    sp = ServerPreset.small_test()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = N_CONV - 1
    sp.parallel_max = N_CONV - 1   # production: --parallel-max 4 --seq-max 4, the fifth request waits
    sp.seq_max = N_CONV - 1
    sp.n_ctx = POOL if kv_dir is None else DISK_POOL
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 0
    sp.n_predict = GEN_TOKENS
    sp.temperature = 0.0
    if kv_dir is not None:
        os.makedirs(kv_dir, exist_ok=True)
        sp.slot_save_path = kv_dir
        sp.cache_tier_disk_mib = 512
        sp.cache_group_tokens = 32
        sp.cache_wt_tokens = 0
        sp.cache_wt_stage_mib = 1   # a move stages its rows in pieces the arena can hold
        sp.n_ctx_checkpoints = 0
    arena = ARENA_MIB if kv_dir is None else DISK_ARENA_MIB
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "1000",
              "LLAMA_SERVER_HEALTH_STALL_MS": str(STALL_MS),
              "LLAMA_STATE_BUF_ARENA_MIB": str(arena), "LLAMA_STATE_BUF_ARENA_STRICT": "1", **(env or {})}
    sp.log_path = log_path
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def _pool_lines(log: str) -> str:
    keys = ("pool", "suspend", "park", "offload", "resum", "[move]", "dropped", "keeps its seat", "no sequence id",
            "stays resident", "recompute")
    return "\n".join(ln[:240] for ln in log.splitlines() if any(k in ln for k in keys))[-12000:]


class _Stream:
    """one streamed request on its own socket"""

    def __init__(self, sp: ServerProcess, path: str, body: dict):
        self.conn = http.client.HTTPConnection(sp.server_host, sp.server_port, timeout=RUN_S + 60)
        self.conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        self.n_events = 0
        self.t_last = time.time()
        self.error = None
        self.done = False

    def drain(self) -> None:
        try:
            resp = self.conn.getresponse()
            if resp.status != 200:
                self.error = f"HTTP {resp.status}: {resp.read()[:300]!r}"
                return
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    self.done = True
                    break
                ev = json.loads(line[6:])
                if "error" in ev:
                    self.error = ev["error"]
                    break
                self.n_events += 1
                self.t_last = time.time()
                if ev.get("stop") or (ev.get("choices") and ev["choices"][0].get("finish_reason")):
                    self.done = True
                    if "choices" not in ev:
                        break
        except Exception as e:  # a socket closed under the reader
            self.error = self.error or repr(e)

    def close(self) -> None:
        self.conn.close()


class _Health:
    """/health every 250 ms for the whole run: a slow server that progresses must stay healthy"""

    def __init__(self, sp: ServerProcess):
        self.sp = sp
        self.codes: list[int] = []
        self.stop = False
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self) -> None:
        while not self.stop:
            try:
                r = self.sp.make_request("GET", "/health", timeout=5)
                self.codes.append(r.status_code)
            except Exception:
                self.codes.append(-1)
            time.sleep(0.25)

    def stalled_for(self, n: int) -> bool:
        tail = self.codes[-n:]
        return len(tail) == n and all(c == 503 for c in tail)


def _repeats(sp: ServerProcess, n_tokens: int) -> int:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    return n_tokens // len(r.body["tokens"]) + 1


def _text_body(sp: ServerProcess, i: int, n_tokens: int = PROMPT_TOKENS) -> tuple[str, dict]:
    prompt = f"Conversation {i}: " + SENTENCE * _repeats(sp, n_tokens)
    return "/completion", {"prompt": prompt, "n_predict": GEN_TOKENS, "temperature": 0.0, "top_k": 1,
                           "seed": 42, "cache_prompt": False, "ignore_eos": True, "stream": True}


def _deep_text_body(sp: ServerProcess, i: int) -> tuple[str, dict]:
    return _text_body(sp, i, DISK_PROMPT_TOKENS)


def _image_body(sp: ServerProcess, i: int) -> tuple[str, dict]:
    text = f"Conversation {i}. Describe the picture. " + SENTENCE * _repeats(sp, DISK_PROMPT_TOKENS)
    return "/v1/chat/completions", {
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png()}},
                                                  {"type": "text", "text": text}]}],
        "max_tokens": GEN_TOKENS, "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
        "ignore_eos": True, "stream": True}


def _wait_ready(sp: ServerProcess) -> None:
    deadline = time.time() + 180
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={"prompt": "a", "n_predict": 1, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _run(sp: ServerProcess, log_path: str, make_body) -> tuple[list[_Stream], _Health, str]:
    """N_CONV streams at once; returns when every stream ended, the run bound passed, or the server stalled: no
    stream got a token for QUIET_S, /health said 503 for 3 s straight, or the log passed LOG_CAP"""
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        bodies = [make_body(sp, i) for i in range(N_CONV)]
        health = _Health(sp)
        streams, threads = [], []
        for path, body in bodies:
            st = _Stream(sp, path, body)
            th = threading.Thread(target=st.drain, daemon=True)
            th.start()
            streams.append(st)
            threads.append(th)
            time.sleep(ARRIVE_S)
        deadline = time.time() + RUN_S
        while time.time() < deadline and any(th.is_alive() for th in threads):
            if health.stalled_for(12) or os.path.getsize(log_path) > LOG_CAP:
                break
            if time.time() - max(st.t_last for st in streams) > QUIET_S:
                break
            time.sleep(0.25)
        health.stop = True
        for st in streams:
            st.close()
        health.th.join(timeout=10)
    finally:
        sp.stop()
    with open(log_path, "r", errors="replace") as f:
        text = f.read(LOG_CAP)
    return streams, health, text


def _assert_drained(streams: list[_Stream], health: _Health, text: str) -> None:
    for i, st in enumerate(streams):
        assert st.done and st.error is None, (
            f"conversation {i} did not finish (error {st.error}, {st.n_events} events); /health 503 x"
            f"{health.codes.count(503)}\n" + _pool_lines(text))
    assert 503 not in health.codes, f"/health said 503 {health.codes.count(503)} times\n" + _pool_lines(text)


def test_a_full_pool_drains_without_a_disk_tier(tmp_path):
    """No disk tier, no room in the arena: nothing can leave the pool by a move. Every generation must finish; the
    cells come from sequences dropped for a later re-prefill"""
    log = str(tmp_path / "nodisk.log")
    streams, health, text = _run(_mk(log, None), log, _text_body)
    _assert_drained(streams, health, text)
    assert DROPPED.search(text), "the pool filled but nothing was dropped for a re-prefill\n" + _pool_lines(text)


def test_a_full_pool_drains_under_quantum(tmp_path):
    """The same under --pool-admit quantum, where a runner may be taken for another job's room"""
    log = str(tmp_path / "quantum.log")
    streams, health, text = _run(_mk(log, None, pool_admit="quantum", pool_turn_tokens=0), log, _text_body)
    _assert_drained(streams, health, text)


def test_a_full_pool_moves_to_disk_when_the_tier_is_open(tmp_path):
    """A disk tier and no room in the arena: the suspend is a move to the disk, never a copy and never a stall"""
    log = str(tmp_path / "disk.log")
    streams, health, text = _run(_mk(log, str(tmp_path / "kv")), log, _deep_text_body)
    _assert_drained(streams, health, text)
    assert MOVED.search(text), "the pool filled but no sequence went to disk\n" + _pool_lines(text)


def test_a_full_pool_of_image_conversations_moves_to_disk(tmp_path):
    """lu3 12-27: the conversations held images, so the disk move refused them and fell back to the copy the arena
    could not take. A conversation with media is written as a grouped record at its tip like any other"""
    log = str(tmp_path / "media.log")
    streams, health, text = _run(_mk(log, str(tmp_path / "kv")), log, _image_body)
    _assert_drained(streams, health, text)
    assert MOVED.search(text), "the pool filled but no image conversation went to disk\n" + _pool_lines(text)



PARK_RESTORE = re.compile(r"parking the largest prefill with a copy \((\d+) of (\d+) prompt tokens in the KV, (\d+) pending,"
                          r".* - a cached conversation coming back")
PROGRESS = re.compile(r"prompt batch: n_tokens_start = (\d+), n_tokens_cur = (\d+)")


def test_a_park_between_passes_keeps_the_decoded_prefix(tmp_path):
    """lu2 12-27 20:48: "parking the largest prefill with a copy (0 of 85093 prompt tokens in the KV, 2040 pending)
    - a cached conversation coming back". A launch's restore ladder runs between two passes, when the batch is the
    last one and already decoded: its chunk was counted as pending, cut off the prompt, and the sequence was copied
    whole (185 MiB) and later prefilled from 0. The park must see the decoded prefix and nothing pending"""
    kv = str(tmp_path / "kv")
    kw = {"n_ctx": 2048, "n_batch": 128, "n_ubatch": 128, "n_slots": 2, "parallel_max": 2, "seq_max": 2,
          "n_ctx_checkpoints": 4}

    sp = _mk(str(tmp_path / "write.log"), kv, **kw)
    sp.env.pop("LLAMA_STATE_BUF_ARENA_MIB")
    sp.env.pop("LLAMA_STATE_BUF_ARENA_STRICT")
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        conv = sp.make_request("POST", "/tokenize", data={"content": "Saved conversation. " + SENTENCE * 30})
        conv = conv.body["tokens"][:1100]
        r = sp.make_request("POST", "/completion", data={"prompt": conv, "n_predict": 4, "temperature": 0.0,
                                                         "top_k": 1, "cache_prompt": True, "return_tokens": True})
        assert r.status_code == 200, r.body
        conv = conv + r.body["tokens"]
        tail = sp.make_request("POST", "/tokenize", data={"content": " And the knight rode on."}).body["tokens"]
    finally:
        sp.stop()

    log = str(tmp_path / "read.log")
    sp = _mk(log, kv, **kw)
    sp.env.pop("LLAMA_STATE_BUF_ARENA_MIB")
    sp.env.pop("LLAMA_STATE_BUF_ARENA_STRICT")
    sp.debug = True
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        path, body = _text_body(sp, 9, 1700)
        body["n_predict"] = 8
        prefill = _Stream(sp, path, body)
        tp = threading.Thread(target=prefill.drain, daemon=True)
        tp.start()
        # the prefill is well into the pool before the saved conversation comes back
        deadline = time.time() + 120
        while time.time() < deadline:
            with open(log, "r", errors="replace") as f:
                done = [int(m.group(1)) for m in PROGRESS.finditer(f.read())]
            if done and max(done) >= 800:
                break
            time.sleep(0.02)
        back = sp.make_request("POST", "/completion", data={"prompt": conv + tail, "n_predict": 4,
                                                            "temperature": 0.0, "top_k": 1, "cache_prompt": True})
        tp.join(timeout=RUN_S)
    finally:
        sp.stop()

    with open(log, "r", errors="replace") as f:
        text = f.read()
    assert back.status_code == 200, back.body
    assert prefill.done and prefill.error is None, f"the prefill did not finish: {prefill.error}\n" + _pool_lines(text)
    parks = [(int(a), int(b), int(c)) for a, b, c in PARK_RESTORE.findall(text)]
    assert parks, "precondition: the restore never parked the prefill\n" + _pool_lines(text)
    for in_kv, total, pending in parks:
        assert pending == 0 and in_kv > 0, (
            f"the park counted {pending} decoded tokens as pending ({in_kv} of {total} left in the KV)\n"
            + _pool_lines(text))
