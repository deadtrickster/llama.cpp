import os
import re
import threading
import time

import pytest
from utils import *

# A sliced install is granted its cells for the whole install. An install that failed on a bad group and asked for
# its restore again released its grant at the failure: a waiting restore was granted those cells, and the retry,
# claimed later with no room check, installed beside it until one of the two found no cells for a group.

POOL = 4096
N_REC = 2400            # each record: one fits the pool beside the other's request, two do not
GROUP_TOKENS = 64
INSTALL_DELAY_US = 50000
FAIL_GROUP = 24         # the first install's bad group: most of the record is in when it fails
CLAIM_DELAY_MS = 2500   # the failed install's task is claimed this late, the other restore launching first

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OLD = "A lighthouse keeper logged the ships each night, wind from the north, lamps trimmed. "
GEN = "The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
TAIL = " And in the morning the river was still running."

SHORT = re.compile(r".*(?:did not install|failed to find \d+ available cells|the install was lost).*")
WAITING = re.compile(r"restore waiting for pool cells")
BAD = re.compile(r"does not hash")
PRESSURE = re.compile(r"KV pool full|failed to find a memory slot|\[priced-pause\] paused|suspending")
GEN_PREDICT = 1400   # both generations fit the pool once the restored seat is done, not beside it
NB_GROUP_TOKENS = 16
SLICED = re.compile(r"installed in \d+ slices of the loop")


def _mk(cache_dir: str, log_path: str, env: dict | None = None, extra: list | None = None,
        pool: int = POOL, group_tokens: int = GROUP_TOKENS) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = pool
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
    sp.cache_group_tokens = group_tokens
    sp.cache_record_shape = "grouped"
    sp.restore_install_slice_ms = 5
    sp.pool_restore_wait_ms = 300000
    sp.server_slots = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.log_path = log_path
    e = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_ANTI_CHURN": "1", "LLAMA_SERVER_IO_WAIT_SKIP": "1",
         "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1", "LLAMA_SERVER_SPILL_COST": "1",
         "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_DELAY_US)}
    if env:
        e.update(env)
    sp.env = e
    sp.extra_args = extra
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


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


def _decoded(server: ServerProcess, slot: int) -> int:
    r = server.make_request("GET", "/slots")
    if r.status_code != 200:
        return 0
    body = r.body.get("slots", []) if isinstance(r.body, dict) else r.body
    for s in body:
        if s.get("id") == slot and s.get("is_processing"):
            return int((s.get("next_token") or [{}])[0].get("n_decoded", 0))
    return 0


def _wait(cond, what: str, timeout: float = 180.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def _write_records(cache: str, log: str, texts: list, group_tokens: int = GROUP_TOKENS) -> list:
    # one server per record: two of them do not fit the pool at once, and the pool size is part of the record key
    recs = []
    for i, text in enumerate(texts):
        server = _mk(cache, f"{log}.{i}", group_tokens=group_tokens)
        server.start()
        try:
            rec = _tok(server, text, N_REC)
            recs.append(rec + _complete(server, rec, 8, 0)["tokens"])
            time.sleep(1.0)
        finally:
            server.stop()
    return recs


def _shorts(text: str) -> list:
    return [m.group(0)[:300] for m in SHORT.finditer(text)]


def test_a_retried_install_does_not_take_the_cells_of_a_restore_granted_meanwhile(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    rec_a, rec_b = _write_records(cache, str(tmp_path / "write.log"), [FOX * 260, OLD * 260])

    log_r = str(tmp_path / "read.log")
    server = _mk(cache, log_r, env={"LLAMA_SERVER_TEST_INSTALL_FAIL_GROUP": str(FAIL_GROUP),
                                    "LLAMA_SERVER_TEST_RETRY_CLAIM_DELAY_MS": str(CLAIM_DELAY_MS)})
    server.start()
    got = {}
    threads = []
    try:
        tail = _tok(server, TAIL, 8)

        def run(name, prompt):
            got[name] = _complete(server, prompt, 4)

        def go(name, prompt):
            t = threading.Thread(target=run, args=(name, prompt))
            t.start()
            threads.append(t)

        go("a", rec_a + tail)
        _wait(lambda: "row-prefetch" in _log(log_r) or "installed in" in _log(log_r) or
              re.search(r"L2: restored .* from .*\.spill", _log(log_r)) is not None, "the first restore to start")
        go("b", rec_b + tail)
        _wait(lambda: WAITING.search(_log(log_r)) is not None, "the second restore to wait for cells")

        for t in threads:
            t.join(timeout=900)
    finally:
        server.stop()

    text = _log(log_r)
    l2 = "\n".join(ln[:300] for ln in text.splitlines()
                   if any(k in ln for k in ("L2:", "[pool]", "[ladder]", "[install-cells]", "failed to find")))
    assert BAD.search(text), "precondition: the first install never met its bad group:\n" + l2[-4000:]
    assert set(got) == {"a", "b"}, f"a request never answered: {sorted(got)}"

    shorts = _shorts(text)
    assert not shorts, "an install ran out of the cells it was granted:\n" + "\n".join(shorts[:6]) + "\n" + l2[-4000:]
    for name, rec in (("a", rec_a), ("b", rec_b)):
        n = got[name]["timings"]["cache_n"]
        assert n >= len(rec) - GROUP_TOKENS, f"{name} was prefilled, cache_n {n} of {len(rec)}:\n" + l2[-4000:]


@pytest.mark.parametrize("priced_pause", [False, True])
@pytest.mark.parametrize("prefetch_mib", [0, 768])
def test_neighbours_growing_during_a_sliced_install_leave_its_cells(tmp_path, priced_pause, prefetch_mib):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    (rec,) = _write_records(cache, str(tmp_path / "write.log"), [FOX * 260], group_tokens=NB_GROUP_TOKENS)

    extra = ["--restore-prefetch-mib", str(prefetch_mib)]
    if priced_pause:
        extra += ["--sched-priced-pause"]
    # the grant leaves the generations about the anti-churn damper's batch of growth beside the record. The test
    # delay sleeps on the loop, so they grow only between slices: small groups give them a pass per group
    env = {"LLAMA_SERVER_PRICED_PAUSE_MIN_GEN": "32", "LLAMA_SERVER_PRICED_PAUSE_MIN_SEATED_MS": "500",
           "LLAMA_SERVER_TEST_INSTALL_DELAY_US": "20000"}

    log_r = str(tmp_path / "read.log")
    server = _mk(cache, log_r, env=env, extra=extra, group_tokens=NB_GROUP_TOKENS)
    server.start()
    got = {}
    threads = []
    try:
        gen1 = _tok(server, GEN * 120, 560)
        gen2 = _tok(server, OLD * 120, 560)
        tail = _tok(server, TAIL, 8)

        def run(name, prompt, n, slot=None):
            got[name] = _complete(server, prompt, n, slot)

        def go(name, prompt, n, slot=None):
            t = threading.Thread(target=run, args=(name, prompt, n, slot))
            t.start()
            threads.append(t)

        # two generations whose growth reaches into the restore's cells while it installs: the restore is granted
        # with the pool at its edge, and every token they add after that is a cell the install still wants
        go("g1", gen1, GEN_PREDICT, 1)
        go("g2", gen2, GEN_PREDICT, 2)
        _wait(lambda: _decoded(server, 1) >= 16 and _decoded(server, 2) >= 16, "the generations")
        go("rec", rec + tail, 4, 0)

        for t in threads:
            t.join(timeout=900)
    finally:
        server.stop()

    text = _log(log_r)
    l2 = "\n".join(ln[:300] for ln in text.splitlines()
                   if any(k in ln for k in ("L2:", "[pool]", "[priced-pause]", "[install-cells]", "KV pool full")))
    assert set(got) == {"g1", "g2", "rec"}, f"a request never answered: {sorted(got)}"
    assert SLICED.search(text), "precondition: the record was not installed in slices:\n" + l2[-4000:]
    assert "the restore waits" not in text, "precondition: the restore was not granted at once:\n" + l2[-4000:]
    pressed = PRESSURE.search(text)
    ended = SLICED.search(text)
    assert pressed and ended and pressed.start() < ended.start(), \
        "precondition: the generations did not reach the cells the install holds before it ended:\n" + l2[-4000:]

    shorts = _shorts(text)
    assert not shorts, "an install ran out of the cells it was granted:\n" + "\n".join(shorts[:6]) + "\n" + l2[-4000:]
    n = got["rec"]["timings"]["cache_n"]
    assert n >= len(rec) - NB_GROUP_TOKENS, f"the restore was prefilled, cache_n {n} of {len(rec)}:\n" + l2[-4000:]
    assert got["g1"]["timings"]["predicted_n"] == GEN_PREDICT and got["g2"]["timings"]["predicted_n"] == GEN_PREDICT
