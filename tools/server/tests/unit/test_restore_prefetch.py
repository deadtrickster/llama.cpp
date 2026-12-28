import os
import threading
import time

import pytest
from utils import *

from test_cache_serve_sidecar import make_server, records

# [row-prefetch] a restore that waits for pool cells reads its row groups while it waits, into a fixed arena, so the
# install starts on rows in memory once the cells are granted. Without the flag the rows are read after the grant.
# One seat generates a long answer and holds most of the pool; the restore arrives and has to wait for it.

POOL = 4096
GROUP = 32
SENT_A = ("The factory ran through the night while engineers monitored the pressure valves and logged every "
          "reading into the maintenance ledger beside the control desk near the loading bay doors. ")
SENT_B = ("The harbour pilot watched the grey swell break over the eastern mole and counted the fishing boats "
          "home one by one as the lamp above the customs house turned in the wet air. ")


def mk(cache: str, log: str, extra: list[str]) -> ServerProcess:
    # the test model's trained context is 256 tokens: the pool here is larger
    sp = make_server(cache, log, ["--override-kv", f"qwen4exp.context_length=int:{POOL}"] + extra)
    sp.n_slots = 2
    sp.n_ctx = POOL
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.kv_unified = True
    sp.pool_admit = "wait"
    sp.pool_static = True
    sp.pool_restore_wait_ms = 60000
    sp.cache_group_tokens = GROUP
    sp.cache_wt_tokens = None
    sp.cache_ram = 0
    sp.cache_record_shape = "grouped"
    sp.n_predict = None
    return sp


def gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": True, "ignore_eos": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def scenario(tmp_path, name: str, prefetch_mib: int) -> tuple[dict, str]:
    cache = str(tmp_path / f"{name}-cache")
    os.makedirs(cache, exist_ok=True)
    text_b = SENT_B * 40          # ~1200 tokens: the record the waiting restore brings back
    text_a = SENT_A * 80          # ~2400 tokens, plus a long answer: holds most of the pool

    w = mk(cache, str(tmp_path / f"{name}-write.log"), [])
    w.start()
    try:
        gen(w, text_b, 4)
        gen(w, "Hi.", 1)
    finally:
        w.stop()
    assert records(cache), "precondition: no record of the conversation to restore"

    log = str(tmp_path / f"{name}-read.log")
    sp = mk(cache, log, ["--restore-install-slice-ms", "5", "--restore-prefetch-mib", str(prefetch_mib)])
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "6000",
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "0", "LLAMA_SERVER_ANTI_CHURN": "0"}
    sp.start()
    got = {}
    try:
        ta = threading.Thread(target=lambda: gen(sp, text_a, 1200), daemon=True)
        ta.start()
        # A's prompt is in after about a second on this CPU model; its answer then decodes for several seconds
        time.sleep(3.0)
        assert ta.is_alive(), "precondition: the long answer finished before the restore arrived"
        tb = threading.Thread(target=lambda: got.update(gen(sp, text_b + " And then?", 8)), daemon=True)
        tb.start()
        tb.join(timeout=300)
        ta.join(timeout=300)
    finally:
        sp.stop()
    with open(log, errors="replace") as f:
        return got, f.read()


def test_a_restore_waiting_for_cells_reads_its_rows_while_it_waits(tmp_path):
    off, log_off = scenario(tmp_path, "off", 0)
    on, log_on = scenario(tmp_path, "on", 256)

    assert "restore waiting for pool cells" in log_on, \
        "precondition: the restore never waited for cells:\n" + "\n".join(l for l in log_on.splitlines() if "pool" in l)[-2000:]
    assert "[row-prefetch] reading" in log_on, "the rows were not read while the restore waited"
    i_read = log_on.index("[row-prefetch] reading")
    i_grant = log_on.find("restore after waiting")
    assert i_grant < 0 or i_read < i_grant, "the prefetch started after the cells were granted"
    assert "[row-prefetch] the install starts on rows read ahead" in log_on, "the install did not use the prefetched rows"
    assert "[row-prefetch]" not in log_off

    assert on["timings"]["cache_n"] > 0 and on["timings"]["cache_n"] == off["timings"]["cache_n"], \
        f"the restore covered something else with the prefetch: {on['timings']} against {off['timings']}"
    assert on["content"] == off["content"], "a restore from prefetched rows answered something else"
