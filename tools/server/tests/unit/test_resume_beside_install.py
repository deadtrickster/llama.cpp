import os
import re
import threading
import time

from utils import *

# A parked prefill whose cells are free comes back onto an idle seat while another seat's restore installs. Under
# anti-churn --slot-resume-after is retired, so "nobody new is waiting" was the only way onto an idle seat, and a
# launch deferred on its own install could not take the seat either: it held the seat empty for the whole install
# (lu1 21:37:15-21:38:47, a 76083-token park that fitted waited out a 166 s install on another seat).

POOL = 8192
N_GEN = 1000            # a generation that runs through the whole case
N_PARK = 3600           # the prefill the restore parks
PARK_AT = 3100          # the restore is sent once the prefill holds this many cells: it then needs the prefill's
N_REC = 3000            # the record restored in slices beside them
N_Q = 120               # a short request on the parked prefill's seat: its release is the change anti-churn asks for
GEN_PREDICT = 1500
GROUP_TOKENS = 64
INSTALL_DELAY_US = 100000

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OLD = "A lighthouse keeper logged the ships each night, wind from the north, lamps trimmed. "
GEN = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
SHORT = "In a distant harbor under a pale moon the fishing boats knock against each other gently. "
TAIL = " And in the morning the river was still running."

STAMP = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
PARKED = re.compile(r"slot +pool_move_vi: id +\d+ \| task +(\d+) \| KV pool full: parking the largest prefill")
INSTALLED = re.compile(r"L2: restored +(\d+) tokens as \d+ row group")


def _mk(cache_dir: str, log_path: str) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_slots = 3
    sp.parallel_max = 3
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.pool_static = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.slot_save_path = cache_dir
    sp.cache_ram = 0
    sp.cache_tier_disk_mib = -1
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_shape = "grouped"
    sp.restore_install_slice_ms = 5
    sp.server_slots = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_ANTI_CHURN": "1", "LLAMA_SERVER_IO_WAIT_SKIP": "1",
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1", "LLAMA_SERVER_SPILL_COST": "1",
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US)}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _t(line: str) -> float:
    m = STAMP.match(line)
    assert m, line
    return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6


def _tok(server: ServerProcess, text: str, n: int) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False})
    assert r.status_code == 200, r.body
    assert len(r.body["tokens"]) >= n, f"{len(r.body['tokens'])} tokens of text, {n} wanted"
    return r.body["tokens"][:n]


def _complete(server: ServerProcess, prompt: list, n_predict: int, id_slot: int | None = None) -> dict:
    data = {"prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "temperature": 0.0, "top_k": 1,
            "ignore_eos": True, "return_tokens": True}
    if id_slot is not None:
        data["id_slot"] = id_slot
    r = server.make_request("POST", "/completion", data=data, timeout=900)
    assert r.status_code == 200, r.body
    return r.body


def _slot(server: ServerProcess, slot: int) -> dict:
    r = server.make_request("GET", "/slots")
    if r.status_code != 200:
        return {}
    body = r.body.get("slots", []) if isinstance(r.body, dict) else r.body
    for s in body:
        if s.get("id") == slot:
            return s
    return {}


def _wait(cond, what: str, timeout: float = 180.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def test_a_parked_prefill_takes_an_idle_seat_while_another_seat_installs(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    server = _mk(cache, str(tmp_path / "write.log"))
    server.start()
    try:
        rec = _tok(server, FOX * 400, N_REC)
        rec = rec + _complete(server, rec, 8, 0)["tokens"]
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = _mk(cache, log_r)
    server.start()
    got = {}
    threads = []
    try:
        gen = _tok(server, GEN * 150, N_GEN)
        park = _tok(server, OLD * 450, N_PARK)
        short = _tok(server, SHORT * 20, N_Q)
        tail = _tok(server, TAIL, 8)

        def run(name, prompt, n, slot=None):
            got[name] = _complete(server, prompt, n, slot)

        def go(name, prompt, n, slot=None):
            t = threading.Thread(target=run, args=(name, prompt, n, slot))
            t.start()
            threads.append(t)

        go("gen", gen, GEN_PREDICT, 2)
        _wait(lambda: _slot(server, 2).get("next_token", [{}])[0].get("n_decoded", 0) >= 4, "the generation")

        go("park", park, 4, 0)
        _wait(lambda: _slot(server, 0).get("n_prompt_tokens_processed", 0) >= PARK_AT, "the prefill to fill its cells")

        go("rec", rec + tail, 4, 1)
        _wait(lambda: PARKED.search(_log(log_r)) is not None, "the restore to park the prefill")
        assert not INSTALLED.search(_log(log_r)), "precondition: the install ended before the short request was sent"

        go("short", short, 4, 0)

        for t in threads:
            t.join(timeout=900)
    finally:
        server.stop()

    text = _log(log_r)
    assert all(k in got for k in ("gen", "park", "rec", "short")), f"a request never answered: {sorted(got)}"

    park_task = PARKED.search(text).group(1)
    resumed = re.compile(r"slot +seat_acquire: id +\d+ \| task +" + park_task + r" \| resumed prefill at")
    t_resumed = t_installed = None
    for line in text.splitlines():
        if t_resumed is None and resumed.search(line):
            t_resumed = _t(line)
        m = INSTALLED.search(line)
        if t_installed is None and m and int(m.group(1)) >= N_REC:
            t_installed = _t(line)
    assert t_installed is not None, "precondition: the restore never installed"
    assert t_resumed is not None, "the parked prefill never resumed"
    assert t_resumed < t_installed, (
        f"the parked prefill came back {t_resumed - t_installed:.1f} s after the other seat's install ended: an idle "
        "seat and its cells sat unused for the whole install")
