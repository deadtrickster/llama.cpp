"""
The host copy of a suspended generation is freed when its task ends, and when nobody resumes it.

A full pool copies a running generation's KV state to host RAM (`sequence copies` in [mem]). On lubuntu3 the
client of such a generation left, the server went idle, and [mem] still showed 5.4 GiB of copies. These tests
read the [mem] line's MiB tail (`sequence copies N`) at a 100 ms cadence and check it returns to 0:

- every client is disconnected while copies are held: the cancel drops them;
- the clients stay connected but the copy waits past --pool-suspend-abandon-s: it is written down to the disk
  tier, or answered with an error and freed when there is none;
- a single copy over --pool-suspend-host-max-mib is written down right after it is taken.
"""
import http.client
import json
import os
import re
import threading
import time

from utils import *

POOL = 1300            # cells: one conversation and its generation fit, two do not
PROMPT_TOKENS = 400
GEN_TOKENS = 800
N_CONV = 5             # five conversations on four seats
ARRIVE_S = 0.02

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

OFFLOAD = re.compile(r"offloaded sequence \d+ mid-flight \(task (\d+),")
CANCEL_SUSPENDED = re.compile(r"cancel: dropping suspended task (\d+)")
ABANDON_DISK = re.compile(r"\[pool-suspend\] task (\d+) was not resumed in \d+ ms: its [0-9.]+ MiB copy is on disk")
ABANDON_DROP = re.compile(r"\[pool-suspend\] task (\d+) was not resumed in \d+ ms and its [0-9.]+ MiB copy cannot")
WROTE_DOWN = re.compile(r"\[host-ram\] wrote task (\d+)'s ([0-9.]+) MiB")
COPIES = re.compile(r"\[mem\] .*sequence copies (\d+)\s*$")


def _mk(log_path: str, kv_dir: str | None, env: dict | None = None, **kw) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = N_CONV - 1
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 64
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    if kv_dir is not None:
        os.makedirs(kv_dir, exist_ok=True)
        sp.cache_tier_disk_mib = 512
        sp.slot_save_path = kv_dir
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "100", **(env or {})}
    sp.log_path = log_path
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def _copies(log: str) -> list[int]:
    return [int(m.group(1)) for m in (COPIES.search(ln) for ln in log.splitlines()) if m]


def _prompt(sp: ServerProcess, i: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    return f"Conversation {i}: " + SENTENCE * (PROMPT_TOKENS // per + 1)


def _wait_ready(sp: ServerProcess) -> None:
    deadline = time.time() + 180
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={"prompt": "a", "n_predict": 1, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


class _Stream:
    """one streamed completion on its own socket, so the test decides when the client goes away"""

    def __init__(self, sp: ServerProcess, prompt: str):
        self.conn = http.client.HTTPConnection(sp.server_host, sp.server_port, timeout=600)
        body = json.dumps({"prompt": prompt, "n_predict": GEN_TOKENS, "temperature": 0.0, "top_k": 1, "seed": 42,
                           "cache_prompt": False, "ignore_eos": True, "stream": True})
        self.conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
        self.n_tokens = 0
        self.error = None
        self.done = False

    def drain(self) -> None:
        try:
            resp = self.conn.getresponse()
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if line.startswith("error:"):
                    self.error = line
                    break
                if not line.startswith("data: "):
                    continue
                ev = json.loads(line[6:])
                if "error" in ev:
                    self.error = ev["error"]
                    break
                self.n_tokens += 1
                if ev.get("stop"):
                    self.done = True
                    break
        except Exception as e:  # the socket the test closed under the reader
            self.error = self.error or repr(e)

    def close(self) -> None:
        self.conn.close()


def _start(sp: ServerProcess) -> tuple[list[_Stream], list[threading.Thread]]:
    prompts = [_prompt(sp, i) for i in range(N_CONV)]
    streams, threads = [], []
    for p in prompts:
        st = _Stream(sp, p)
        th = threading.Thread(target=st.drain, daemon=True)
        th.start()
        streams.append(st)
        threads.append(th)
        time.sleep(ARRIVE_S)
    return streams, threads


def _wait_for(log_path: str, pred, timeout_s: float, what: str) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        text = _log(log_path)
        if pred(text):
            return text
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}\n" + _pool_lines(_log(log_path)))


def _settles_at_zero(text: str) -> bool:
    c = _copies(text)
    return len(c) > 0 and c[-1] == 0 and max(c) > 0


def _pool_lines(log: str) -> str:
    return "\n".join(ln[:220] for ln in log.splitlines()
                     if any(k in ln for k in ("suspend", "offload", "resum", "cancel", "sequence copies")))[-8000:]


def test_disconnected_clients_free_their_suspended_copies(tmp_path):
    """Five streamed conversations on four seats and a pool of one; every client leaves while copies are held.
    The cancel of an offloaded generation must free its copy: [mem] returns to 0 MiB of sequence copies."""
    log = str(tmp_path / "cancel.log")
    sp = _mk(log, None)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        streams, threads = _start(sp)
        _wait_for(log, lambda t: OFFLOAD.search(t) is not None and max(_copies(t) or [0]) > 0, 120,
                  "a suspended copy")
        for st in streams:
            st.close()
        text = _wait_for(log, _settles_at_zero, 60, "sequence copies back at 0 MiB")
    finally:
        sp.stop()

    offloaded = {int(m.group(1)) for m in OFFLOAD.finditer(text)}
    cancelled = {int(m.group(1)) for m in CANCEL_SUSPENDED.finditer(text)}
    assert offloaded & cancelled, (
        "no offloaded generation was cancelled while suspended: the clients left too late to test the path\n"
        + _pool_lines(text))
    assert _copies(text)[-1] == 0


def test_an_abandoned_copy_is_written_down(tmp_path):
    """The clients stay connected and never cancel. A copy waiting past the abandon age is written down to the
    disk tier and its RAM freed; the generation still finishes from its record."""
    log = str(tmp_path / "abandon-disk.log")
    sp = _mk(log, str(tmp_path / "kv"), env={"LLAMA_SERVER_POOL_SUSPEND_ABANDON_MS": "200"})
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        streams, threads = _start(sp)
        for th in threads:
            th.join(timeout=600)
        text = _wait_for(log, lambda t: (_copies(t) or [1])[-1] == 0, 30, "sequence copies back at 0 MiB")
    finally:
        sp.stop()

    assert ABANDON_DISK.search(text), "no copy waited past the abandon age\n" + _pool_lines(text)
    assert not ABANDON_DROP.search(text), "a copy was dropped although the disk tier could take it\n" + _pool_lines(text)
    for i, st in enumerate(streams):
        assert st.done and st.error is None, f"conversation {i} did not finish: {st.error}"


def test_an_abandoned_copy_without_a_disk_tier_is_dropped(tmp_path):
    """No disk tier: a copy waiting past the abandon age is answered with an error and freed."""
    log = str(tmp_path / "abandon-drop.log")
    sp = _mk(log, None, env={"LLAMA_SERVER_POOL_SUSPEND_ABANDON_MS": "200"})
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        streams, threads = _start(sp)
        for th in threads:
            th.join(timeout=600)
        text = _wait_for(log, lambda t: (_copies(t) or [1])[-1] == 0, 30, "sequence copies back at 0 MiB")
    finally:
        sp.stop()

    dropped = {int(m.group(1)) for m in ABANDON_DROP.finditer(text)}
    assert dropped, "no copy waited past the abandon age\n" + _pool_lines(text)
    assert any(st.error is not None for st in streams), "a dropped generation's client was never answered"
    assert all(st.done or st.error is not None for st in streams), "a client was left waiting"


def test_a_copy_alone_over_the_ceiling_is_written_down(tmp_path):
    """--pool-suspend-host-max-mib below one copy: there is never an older copy to write down first, so the new one
    is written down as soon as it is taken. No [mem] sample may see a copy held in RAM."""
    log = str(tmp_path / "single-over.log")
    sp = _mk(log, str(tmp_path / "kv"), pool_suspend_host_max_mib=1, pool_suspend_abandon_s=0)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        streams, threads = _start(sp)
        for th in threads:
            th.join(timeout=600)
        text = _log(log)
    finally:
        sp.stop()

    assert OFFLOAD.search(text), "no generation was suspended with a copy\n" + _pool_lines(text)
    assert WROTE_DOWN.search(text), "the copy over the ceiling stayed in RAM\n" + _pool_lines(text)
    assert max(_copies(text) or [0]) <= 1, f"[mem] saw copies of {max(_copies(text))} MiB\n" + _pool_lines(text)
    for i, st in enumerate(streams):
        assert st.done and st.error is None, f"conversation {i} did not finish: {st.error}"
