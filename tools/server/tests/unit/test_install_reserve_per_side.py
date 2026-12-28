import os
import re
import threading
import time

from utils import *

# A sliced install into a seat that held another conversation. Free cells must be priced per side (target, draft):
# the seat's old draft rows and the target rows already installed were both charged against the install's claim,
# so the pool read 0 free while a third of it was free, and the generating seat beside the install was refused.

POOL = 8192
N_OLD = 3000            # the conversation the restoring seat held before
N_REC = 2000            # the record restored into that seat
N_GEN = 4600            # the generating seat's prompt: room for its answer only if the install is priced right
GEN_PREDICT = 800
GROUP_TOKENS = 64
INSTALL_DELAY_US = 50000

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OLD = "A lighthouse keeper logged the ships each night, wind from the north, lamps trimmed. "
GEN = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
TAIL = " And in the morning the river was still running."

FULL = re.compile(r"KV pool full: .*")
DRAFT_BACK = re.compile(r"the draft came back as (\d+) row group")
SLICED = re.compile(r"installed in (\d+) slices of the loop")


def _mk(cache_dir: str, log_path: str) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = POOL
    sp.n_batch = 512
    sp.n_slots = 2
    sp.parallel_max = 2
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
    sp.no_cache_idle_slots = True
    sp.server_slots = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US)}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _tok(server: ServerProcess, text: str, n: int) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False})
    assert r.status_code == 200, r.body
    assert len(r.body["tokens"]) >= n, f"{len(r.body['tokens'])} tokens of text, {n} wanted"
    return r.body["tokens"][:n]


def _complete(server: ServerProcess, prompt: list, n_predict: int, id_slot: int) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "id_slot": id_slot, "cache_prompt": True,
        "temperature": 0.0, "top_k": 1, "ignore_eos": True, "return_tokens": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def _decoded(server: ServerProcess, slot: int) -> int:
    r = server.make_request("GET", "/slots")
    if r.status_code != 200:
        return 0
    body = r.body.get("slots", []) if isinstance(r.body, dict) else r.body
    for s in body:
        if s.get("id") == slot and s.get("is_processing"):
            nt = s.get("next_token") or [{}]
            return int(nt[0].get("n_decoded", 0))
    return 0


def test_an_install_into_a_used_seat_leaves_the_free_cells_to_the_generating_seat(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)

    server = _mk(cache, str(tmp_path / "write.log"))
    server.start()
    try:
        rec = _tok(server, FOX * 260, N_REC)
        rec = rec + _complete(server, rec, 8, 0)["tokens"]
        time.sleep(1.0)
    finally:
        server.stop()

    log_r = str(tmp_path / "read.log")
    server = _mk(cache, log_r)
    server.start()
    got = {}
    try:
        old = _tok(server, OLD * 300, N_OLD)
        gen = _tok(server, GEN * 400, N_GEN)
        probe = rec + _tok(server, TAIL, 8)

        _complete(server, old, 4, 0)
        mark = len(_log(log_r))

        def run_gen():
            got["gen"] = _complete(server, gen, GEN_PREDICT, 1)

        t = threading.Thread(target=run_gen)
        t.start()
        deadline = time.time() + 120
        while time.time() < deadline and _decoded(server, 1) < 16:
            time.sleep(0.05)
        assert _decoded(server, 1) >= 16, "the generating seat never started its answer"

        got["probe"] = _complete(server, probe, 4, 0)
        t.join(timeout=600)
        assert "gen" in got, "the generating seat never answered"
    finally:
        server.stop()

    text = _log(log_r)
    tail = text[mark:]

    m = SLICED.search(tail)
    assert m and int(m.group(1)) >= 5, "precondition: the record was not installed in slices:\n" + tail[-4000:]
    d = DRAFT_BACK.search(tail)
    assert d and int(d.group(1)) > 0, "precondition: the record carried no draft rows:\n" + tail[-4000:]
    assert got["probe"]["timings"]["cache_n"] >= len(rec) - GROUP_TOKENS, \
        f"the restore fell back to a prefill: cache_n {got['probe']['timings']['cache_n']}"

    full = FULL.findall(tail)
    assert not full, (
        f"the pool reported itself full {len(full)} time(s) while about "
        f"{POOL - N_GEN - GEN_PREDICT - len(probe)} cells stayed free:\n" + "\n".join(full[:5]))
    assert got["gen"]["timings"]["predicted_n"] == GEN_PREDICT
