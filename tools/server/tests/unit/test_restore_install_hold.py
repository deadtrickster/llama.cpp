import os
import re
import threading
import time

from utils import *

# [restore-slice] A sliced install holds its record (`loading`) until its task claims it. A resume of a parked sequence
# from the same record must leave that hold standing: without it the resume empties the entry under the install (the
# install loses its tail rows) and an erase() can free it under the install's iterator.
#
# A's return parks P to a record; T, a resend of P's prompt, installs that record in slices; P resumes from it meanwhile.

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
T_REPLY  = 4
CATCH_LO, CATCH_HI = 1000, 1250
GROUP_TOKENS = 20         # P's 1536-token record is 76 windows and a 16-token tail, read in the install's last stage
INSTALL_DELAY_US = 20000  # LLAMA_SERVER_TEST_INSTALL_DELAY_US per group: T's install outlasts P's wait for room
SLICE_MS = 5

STAMP   = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
RESUMED = re.compile(r"seq_restore: restored task (\d+) under sequence")
SLICED  = re.compile(r"installed in (\d+) slices of the loop: [\d.]+ ms of install work inside ([\d.]+) ms")


def _mk(log_path: str, selftest: str = SELFTEST) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 3
    sp.n_ctx = POOL_R
    sp.n_batch = 256
    sp.n_ubatch = 1              # one token per micro-batch, so P can be caught between its chunks
    sp.kv_unified = True
    sp.n_predict = None
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.no_cache_idle_slots = True  # the scenario keeps a finished conversation seated; the idle valve would save and clear it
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


def _scenario(tmp_path, selftest: str = SELFTEST):
    cache_dir = str(tmp_path)
    sp = _mk(os.path.join(cache_dir, "server.log"), selftest)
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

        # T resends P's prompt while P is parked: it installs P's record, slice by slice
        res["t"] = _gen(sp, prompt_p, T_REPLY)

        tp.join(timeout=240)
        res["alive"] = sp.make_request("GET", "/health", timeout=10).status_code == 200
    finally:
        sp.stop()

    text = _log(sp.log_path)
    return res, text, text.splitlines()


def _all_answered(res: dict):
    for k in ("a2", "p", "t"):
        assert res.get(k, {}).get("status") == 200, (k, res.get(k))


def test_a_resume_from_a_record_keeps_the_hold_of_an_install_reading_it(tmp_path):
    res, text, lines = _scenario(tmp_path)
    assert res["caught"], "P was never caught mid-prefill"
    assert "parking the largest prefill with a copy" in text, "P was never parked: nothing was tested"

    # the precondition: P resumed from a record while a sliced install was running
    installs = []
    for l in lines:
        m = SLICED.search(l)
        t = _t_s(l)
        if m and t is not None:
            installs.append((t - float(m.group(2)) / 1e3, t))
    overlap = any(lo < t < hi for l in lines if RESUMED.search(l) and (t := _t_s(l)) is not None for lo, hi in installs)
    assert overlap, ("P never resumed inside a sliced install: the case was not reached\n" +
                     "\n".join(l for l in lines if RESUMED.search(l) or SLICED.search(l) or "parking" in l)[-3000:])

    assert "AddressSanitizer" not in text, "\n".join(lines[-80:])
    assert res.get("alive"), "the server died:\n" + "\n".join(lines[-60:])
    assert "inconsistent sequence positions" not in text, (
        "an install lost part of its record under a resume of the same record:\n" +
        "\n".join(l for l in lines if "inconsistent" in l or "tail rows" in l or SLICED.search(l)))
    _all_answered(res)
    # greedy on one prompt: T's answer is the start of P's
    assert res["p"]["body"]["content"].startswith(res["t"]["body"]["content"]), (
        res["t"]["body"]["content"], res["p"]["body"]["content"])


# [restore-slice] A2's restore is granted its cells at launch and fills them in slices. P, parked for that room,
# resumes from its own record only into cells nobody was granted: seated in A2's, it leaves A2's next span with
# none (production lu1 07:34: `failed to find 256 available cells`, the 235k restore prefilled in full)
def test_a_resume_waits_for_the_cells_an_install_was_granted(tmp_path):
    res, text, lines = _scenario(tmp_path)
    assert res["caught"], "P was never caught mid-prefill"
    assert "parking the largest prefill with a copy" in text, "P was never parked: nothing was tested"
    assert SLICED.search(text), "no restore was installed in slices: nothing was tested"

    lost = [l for l in lines if "available cells" in l or "failed to restore kv span" in l or "cannot restore" in l]
    assert not lost, "a sliced install lost its cells to a resume:\n" + "\n".join(lost)
    assert res.get("alive"), "the server died:\n" + "\n".join(lines[-60:])
    _all_answered(res)


# [pool] the crumb rule frees a finished conversation instead of a small grow. Those cells are the room P's prefill
# asked for: answered "not grown", P waited with nothing else running and was failed with the cells free
def test_a_crumb_freed_conversation_is_room_for_the_prefill_that_asked(tmp_path):
    res, text, lines = _scenario(tmp_path, SELFTEST_WIDE)
    assert "freed a finished conversation's cells instead of growing" in text, "no crumb was freed: nothing was tested"

    failed = [l for l in lines if "Context size has been exceeded" in l or "the wait cannot end" in l]
    assert not failed, "a prefill was failed beside the cells freed for it:\n" + "\n".join(failed)
    assert res.get("alive"), "the server died:\n" + "\n".join(lines[-60:])
    _all_answered(res)


SLOT_TASK = re.compile(r" id +(\d+) \| task +(-?\d+) \| ")
ADMIT_WHY = ("- a prefill chunk", "- a generation's next step")


def _moves_without_another_runner(lines: list[str]) -> list[str]:
    # a batch admission's move whose victim was the only slot processing: the asker moved itself
    running: dict[int, int] = {}
    bad = []
    for l in lines:
        m = SLOT_TASK.search(l)
        if not m:
            continue
        slot, task = int(m.group(1)), int(m.group(2))
        if "processing task" in l or "| resumed" in l:
            running[slot] = task
        elif "stop processing" in l or "| parked at" in l or "| suspended after" in l:
            running.pop(slot, None)
        elif "KV pool full: parking" in l or "KV pool full: suspending" in l:
            if l.rstrip().endswith(ADMIT_WHY) and not any(s != slot for s in running):
                bad.append(l)
    return bad


# [pool-admit] P generates beside A2's sliced install and meets the wall. Moving P frees nothing P can use: it
# resumes into the same wall, and while the install held the cells it was moved again every ~2 s. P waits instead,
# and is moved only for another slot that can run
def test_a_slot_is_never_moved_for_its_own_cells(tmp_path):
    res, text, lines = _scenario(tmp_path, SELFTEST_WIDE)
    assert res["caught"], "P was never caught mid-prefill"
    assert re.search(r"stays at \d+ cells: .*\(a generation's next step\)", text), \
        "no generation met the wall: nothing was tested"

    selfish = _moves_without_another_runner(lines)
    assert not selfish, "a slot was moved for its own cells:\n" + "\n".join(selfish)
    assert res.get("alive"), "the server died:\n" + "\n".join(lines[-60:])
    _all_answered(res)
