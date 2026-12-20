import re
import threading
import time

import pytest
from utils import *

# [seq-pack] Without a unified KV a ubatch holds only consecutive sequence ids, so the id a new conversation takes
# decides whether it batches with the generation already running. With --seq-pack it takes the id beside it.


def _req(sp, prompt, n_predict):
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": True, "ignore_eos": True})
    assert r.status_code == 200


@pytest.mark.parametrize("pack", [False, True])
def test_a_new_conversation_takes_the_id_beside_the_running_one(pack):
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 3
    sp.n_ctx = 3 * 8192
    sp.kv_unified = False
    sp.pool_static = True
    sp.parallel_max = 3
    sp.n_predict = None
    sp.temperature = 0.0
    sp.spec_type = "none"
    sp.cache_ram = 64
    sp.log_path = server_log_path()
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if pack:
        sp.env["LLAMA_ARG_SEQ_PACK"] = "1"
    sp.start(timeout_seconds=180)
    try:
        # A, B and C take ids 0, 1 and 2; A then resumes and holds a seat while a new conversation needs an id
        prompts = {"A": "Foxes run quickly over frozen hills while snow keeps falling",
                   "B": "Cats sleep all afternoon in the warm kitchen window",
                   "C": "Owls watch the dark forest from tall pine branches and wait for the mice that run under the snow at night"}
        for k in ("A", "B", "C", "C", "B"):
            _req(sp, prompts[k], 4)
        mark = len(open(sp.log_path, errors="replace").read())
        holder = threading.Thread(target=_req, args=(sp, prompts["A"], 8000))
        holder.start()
        time.sleep(0.1)
        _req(sp, "Lighthouse keepers light lamps every evening before the ships pass", 4)
        holder.join(timeout=300)
        text = open(sp.log_path, errors="replace").read()[mark:]
    finally:
        sp.stop()

    held = re.findall(r"selected sequence (\d+) by LCP similarity", text)
    evicted = re.findall(r"evicting sequence (\d+)", text)
    print(f"pack={pack}: the holder runs on id {held[:1]}, the new conversation took id {evicted[:1]}")
    assert held and evicted, "precondition: the holder did not resume, or the new conversation evicted nothing"
    if pack:
        assert abs(int(evicted[0]) - int(held[0])) == 1, f"ids {held[0]} and {evicted[0]} are not consecutive"
