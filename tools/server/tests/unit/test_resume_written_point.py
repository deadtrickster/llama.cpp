import json
import os
import re
import socket
import threading
import time

from utils import *

# A prefill parked to a record resumes from that record's row groups. Its write cursor has to start where the record
# ends: started at 0, the idle walk after the turn stages every window again only to find each one in the packs
# already, and holds the sequence's cells while it does (lu3 01:14, a cancelled 192k resume walked from window 0).
#
# A is served; P is caught mid-prefill; A comes back and P is parked to a record for the room; P resumes from it, is
# cancelled by its client mid-prefill and resent seconds later.

SENT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)
SENT_B = (
    "The factory ran through the night while engineers monitored the "
    "pressure valves and logged every reading into the maintenance "
    "ledger beside the control desk near the loading bay doors. "
)
SENT_C = (
    "The harbour pilot watched the grey swell break over the eastern mole and counted the fishing boats "
    "home one by one as the lamp above the customs house turned in the wet air. "
)

POOL_R   = 8192
SELFTEST = "1.9:0"     # the pool stops at 3072 cells: A's return parks P
N_A      = 1900
A_REPLY  = 16
N_P      = 2000          # the model's trained context caps a seat at 2048: as long as P can be
N_C      = 40
C_REPLY  = 300
CATCH_LO, CATCH_HI = 1300, 1450   # P holds enough that A's restore cannot fit beside it
GROUP_TOKENS = 20

INSTALL  = re.compile(r"L2: restored +(\d+) tokens as (\d+) row groups \(([0-9.]+) MiB of rows\)")
RESUMED  = re.compile(r"seat_acquire: id +\d+ \| task +(\d+) \| resumed prefill at (\d+) of (\d+) prompt tokens .*\(sequence (\d+)\)")
RELEASED = re.compile(r"release: id +\d+ \| task +(\d+) \| stop processing: n_tokens = (\d+)")
WALK     = re.compile(r"L2: sequence (\d+) wrote through (\d+) tokens \(([0-9.]+) MiB\) to the disk cache while idle")


def _mk(log_path: str) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 3
    sp.n_ctx = POOL_R
    sp.n_batch = 16              # P's resumed prefill takes many passes, each one carrying the step delay
    sp.n_ubatch = 1              # one token per micro-batch, so P can be caught between its chunks
    sp.kv_unified = True
    sp.n_predict = None
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.server_slots = True
    sp.pool_admit = "wait"
    sp.pool_restore_evict = False
    sp.pool_free_idle_first = True
    sp.cache_tier_disk_mib = 256
    sp.cache_hold_tip = True
    sp.cache_record_at_tip = True
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.cache_wt_tokens = 100000  # the seat writes nothing through while it prefills: only the move's record holds P
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": SELFTEST,
              "LLAMA_SERVER_TEST_STEP_DELAY_US": "50000"}
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, sentence: str, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": sentence})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    text = sentence * (n_tokens // per + 1)
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    while len(r.body["tokens"]) > n_tokens:
        text = text[:-(len(text) // 20 + 1)]
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
    return text


def _body(prompt: str, n_predict: int) -> dict:
    return {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
            "cache_prompt": True, "ignore_eos": True}


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data=_body(prompt, n_predict), timeout=240)
    assert r.status_code == 200, r.body
    return r.body


def _open(sp: ServerProcess, prompt: str, n_predict: int) -> socket.socket:
    """a request whose client can hang up at any moment: closing the socket is the cancel the server sees"""
    data = json.dumps(_body(prompt, n_predict)).encode()
    s = socket.create_connection((sp.server_host, sp.server_port))
    s.sendall(b"POST /completion HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
              b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data)
    return s


def _wait_log(sp: ServerProcess, pattern: re.Pattern, timeout_s: float, after: int = 0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        m = pattern.search(_log(sp.log_path), after)
        if m:
            return m
        time.sleep(0.01)
    return None


def _watch_slots(sp: ServerProcess, match):
    caught = threading.Event()

    def loop():
        deadline = time.time() + 60
        while time.time() < deadline and not caught.is_set():
            try:
                r = sp.make_request("GET", "/slots", timeout=10)
            except Exception:
                time.sleep(0.002)
                continue
            if r.status_code == 200:
                slots = r.body["slots"] if isinstance(r.body, dict) else r.body
                if any(match(s) for s in slots):
                    caught.set()
                    return
            time.sleep(0.002)

    t = threading.Thread(target=loop)
    t.start()
    return t, caught


def _p_is_mid_prefill(slot: dict) -> bool:
    done = slot.get("n_prompt_tokens_processed", 0)
    return bool(slot.get("is_processing")) and CATCH_LO <= done <= CATCH_HI


def test_a_cancelled_resume_walks_from_its_record_and_the_resend_keeps_the_depth(tmp_path):
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"))
    sp.slot_save_path = cache_dir
    sp.start(timeout_seconds=300)
    try:
        prompt_a = _prompt_of(sp, SENT_A, N_A)
        reply_a = _gen(sp, prompt_a, A_REPLY)["content"]
        prompt_p = _prompt_of(sp, SENT_B, N_P)
        prompt_c = _prompt_of(sp, SENT_C, N_C)

        tw, caught = _watch_slots(sp, _p_is_mid_prefill)
        p_sock = _open(sp, prompt_p, 32)
        assert caught.wait(60), "P was never caught mid-prefill"
        tw.join()

        # C generates through the rest: every pass then carries the test's step delay, which keeps P's resumed
        # prefill running until its client is noticed gone, and the passes are what advance an idle walk
        res: dict = {}
        tc = threading.Thread(target=lambda: res.setdefault("c", _gen(sp, prompt_c, C_REPLY)), daemon=True)
        tc.start()

        # A comes back and its record needs the cells P holds: P is parked to a record of its own, and resumes from
        # it once A's turn is done
        _gen(sp, prompt_a + reply_a + " And what happened next? ", A_REPLY)
        resumed = _wait_log(sp, RESUMED, 60)
        assert resumed is not None, "P never resumed from its record: nothing was tested\n" + _log(sp.log_path)[-4000:]
        task_p, at, n_prompt, seq_p = (int(x) for x in resumed.groups())
        assert at < n_prompt, "P's prefill was done before it was parked: nothing was resumed"

        # the client gives up while the resumed prefill runs
        p_sock.close()
        rel = None
        deadline = time.time() + 60
        while time.time() < deadline and rel is None:
            for m in RELEASED.finditer(_log(sp.log_path), resumed.end()):
                if int(m.group(1)) == task_p:
                    rel = m
                    break
            time.sleep(0.01)
        assert rel is not None, "P's task was never released after the cancel"
        n_cancelled = int(rel.group(2))
        assert n_cancelled < n_prompt, f"P finished its prefill ({n_cancelled} of {n_prompt}) before the cancel"

        # the idle walk of P's sequence runs on C's passes; then the resend, seconds after the cancel
        time.sleep(3.0)
        assert tc.is_alive(), "C finished before P's walk had passes to run on"
        again = _gen(sp, prompt_p, 4)
        tc.join(timeout=240)
    finally:
        sp.stop()

    text = _log(sp.log_path)
    installs = [m for m in INSTALL.finditer(text, 0, resumed.start()) if int(m.group(1)) == at]
    assert installs, "P's resume did not install its record's row groups: nothing was tested"
    per_window = float(installs[-1].group(3)) / int(installs[-1].group(2))

    walks = [(int(m.group(2)), float(m.group(3))) for m in WALK.finditer(text, rel.end()) if int(m.group(1)) == seq_p]
    floor = at // GROUP_TOKENS * GROUP_TOKENS
    below = [w for w in walks if w[0] < floor]
    assert not below, (f"P resumed from a record of {at} tokens, and the idle walk after its cancel started at window 0 "
                       f"again: {below[:8]}")
    # one chunk can carry the whole walk, so the bytes it staged say where it started
    past = (n_cancelled - floor) // GROUP_TOKENS + 2
    staged = sum(w[1] for w in walks)
    assert staged <= past * per_window * 1.1, (
        f"the idle walk staged {staged:.3f} MiB for the {n_cancelled - floor} tokens past P's record of {at} "
        f"({past} windows of {per_window:.4f} MiB): it walked the windows the record holds again; walks {walks}")

    cached = again["timings"]["cache_n"]
    assert cached >= floor, (f"the resend reused {cached} tokens of a conversation cancelled at {n_cancelled} "
                             f"after resuming at {at}")
