import os
import re
import threading
import time

from utils import *

# [restore-slice] A sliced install is granted its cells at launch and fills them across passes. A parked sequence that
# resumes meanwhile, on its own or on the --slot-resume-after deadline, may only take cells nobody was granted.
#
# A's return parks P to a record and installs A's record in slices; P resumes while that install runs.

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

POOL_R   = 8192
SELFTEST = "1.9:0"     # the pool stops at 3072 cells: A's return parks P, and T's install and P's resume fit together
SELFTEST_WIDE = "2.2:0"  # the pool reaches 3584 cells: P's prefill meets the crumb rule, and P generates beside A's install
N_A      = 1900
A_REPLY  = 16
N_P      = 1800
P_REPLY  = 32
CATCH_LO, CATCH_HI = 1000, 1250
GROUP_TOKENS = 20         # P's 1536-token record is 76 windows and a 16-token tail, read in the install's last stage
INSTALL_DELAY_US = 20000  # LLAMA_SERVER_TEST_INSTALL_DELAY_US per group: T's install outlasts P's wait for room
SLICE_MS = 5

STAMP   = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
RESUMED = re.compile(r"seq_restore: restored task (\d+) under sequence")
SLICED  = re.compile(r"installed in (\d+) slices of the loop: [\d.]+ ms of install work inside ([\d.]+) ms")


def _mk(log_path: str, selftest: str = SELFTEST, resume_after_ms: int | None = None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 3
    sp.n_ctx = POOL_R
    sp.n_batch = 256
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
    sp.cache_wt_tokens = 256
    sp.restore_install_slice_ms = SLICE_MS
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": selftest,
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US)}
    if resume_after_ms is not None:
        sp.slot_resume_after = resume_after_ms
    sp.log_path = log_path
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _t_s(line: str) -> float | None:
    m = STAMP.match(line)
    if not m:
        return None
    mi, s, ms, us = (int(x) for x in m.groups())
    return mi * 60 + s + ms / 1e3 + us / 1e6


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


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
        "cache_prompt": True, "ignore_eos": True}, timeout=240)
    return {"status": r.status_code, "body": r.body}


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


def _scenario(tmp_path, selftest: str = SELFTEST, resume_after_ms: int | None = None):
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), selftest, resume_after_ms)
    sp.slot_save_path = cache_dir
    sp.start(timeout_seconds=300)
    res: dict = {}
    try:
        prompt_a = _prompt_of(sp, SENT_A, N_A)
        r1 = _gen(sp, prompt_a, A_REPLY)
        assert r1["status"] == 200, r1
        reply_a = r1["body"]["content"]

        prompt_p = _prompt_of(sp, SENT_B, N_P)

        def p_turn():
            res["p"] = _gen(sp, prompt_p, P_REPLY)

        tw, caught = _watch_slots(sp, _p_is_mid_prefill)
        tp = threading.Thread(target=p_turn)
        tp.start()
        res["caught"] = caught.wait(60)
        tw.join()

        # A comes back and its record needs the cells P holds: P is parked to a record of its own
        res["a2"] = _gen(sp, prompt_a + reply_a + " And what happened next? ", A_REPLY)

        tp.join(timeout=240)
        res["alive"] = sp.make_request("GET", "/health", timeout=10).status_code == 200
    finally:
        sp.stop()

    text = _log(sp.log_path)
    return res, text, text.splitlines()


def _all_answered(res: dict):
    for k in ("a2", "p"):
        assert res.get(k, {}).get("status") == 200, (k, res.get(k))


def _no_install_lost_its_cells(res: dict, text: str, lines: list[str]):
    assert res["caught"], "P was never caught mid-prefill"
    assert "parking the largest prefill with a copy" in text, "P was never parked: nothing was tested"
    lost = [l for l in lines if "available cells" in l or "failed to restore kv span" in l or "cannot restore" in l]
    assert not lost, "a sliced install lost its cells to a resume:\n" + "\n".join(lost)
    assert SLICED.search(text), "no restore was installed in slices: nothing was tested"
    assert res.get("alive"), "the server died:\n" + "\n".join(lines[-60:])
    _all_answered(res)


# production lu1 07:34: `failed to find 256 available cells`, the 235k restore prefilled in full
def test_a_resume_waits_for_the_cells_an_install_was_granted(tmp_path):
    res, text, lines = _scenario(tmp_path)
    _no_install_lost_its_cells(res, text, lines)


# production lu3 12-28: every `failed to find 256` followed a parked sequence "resumed on the deadline"
def test_a_deadline_resume_waits_for_the_cells_an_install_was_granted(tmp_path):
    res, text, lines = _scenario(tmp_path, resume_after_ms=200)
    assert "resumed on the deadline" in text, "no resume came on the deadline: nothing was tested"
    _no_install_lost_its_cells(res, text, lines)
