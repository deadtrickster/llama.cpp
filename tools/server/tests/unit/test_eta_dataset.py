import glob
import json
import os
import subprocess
import sys
import threading
import time

from utils import *

# [eta-data] every request leaves an "est" record (what its estimate read) and an "act" record (what happened), joined
# by task and by the router's X-Llama-Req-Id, under <slot-save-path>/eta-dataset. A queued request's act record names
# the holder that released the seat it got; the replay script reads the pair back term by term.


def test_the_dataset_joins_an_estimate_to_what_happened(tmp_path):
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.n_predict = None
    sp.temperature = 0.0
    sp.spec_type = "none"
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"}
    sp.start()
    try:
        for i in range(3):
            sp.make_request("POST", "/completion", data={
                "prompt": f"warm {i} " + "the fox ran to the river " * 80, "n_predict": 24, "temperature": 0.0})
        out = {}

        def holder():
            out["a"] = sp.make_request("POST", "/completion", data={
                "prompt": "Once upon a time the holder", "n_predict": 120, "ignore_eos": True, "temperature": 0.0})

        t = threading.Thread(target=holder)
        t.start()
        time.sleep(0.5)
        r = sp.make_request("POST", "/completion", headers={"X-Llama-Req-Id": "r-test-1"}, data={
            "prompt": "Once upon a time the queued one", "n_predict": 8, "temperature": 0.0})
        assert r.status_code == 200
        t.join()
        time.sleep(0.5)
    finally:
        sp.stop()
    files = glob.glob(os.path.join(str(tmp_path), "eta-dataset", "eta-*.jsonl"))
    assert files, os.listdir(str(tmp_path))
    recs = [json.loads(line) for f in files for line in open(f)]
    est = [r for r in recs if r["ev"] == "est" and r["req"] == "r-test-1"]
    act = [r for r in recs if r["ev"] == "act" and r["req"] == "r-test-1"]
    assert len(est) == 1 and len(act) == 1, recs[-4:]
    e, a = est[0], act[0]
    assert e["task"] == a["task"]
    for k in ("parts", "rates", "sched", "seats"):
        assert k in e, e
    assert e["seats"], "the holder's seat was not recorded"
    holder = e["seats"][0]["task"]
    assert any(ev[1] == holder and ev[2] == 3 for ev in a["events"]), f"the holder's release is missing: {a['events']}"
    script = os.path.join(os.path.dirname(__file__), "..", "..", "eta_replay.py")
    res = subprocess.run([sys.executable, script, *files, "--req", "r-test-1"], capture_output=True, text=True)
    print(res.stdout)
    assert "=> the" in res.stdout and f"task {holder}" in res.stdout, res.stdout + res.stderr
