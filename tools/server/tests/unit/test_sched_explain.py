import threading
import time

import pytest
from utils import *

# [sched] S0: EXPLAIN records, the statistics collector and the shadow plan observe scheduling and change none of it.
# The endpoints answer only when asked for, the ring stays at its size, each decision a contended single seat makes
# is recorded, and the generated text is the same with the observers on and off.

server: ServerProcess

PROMPT = "Once upon a time in a land far away there lived"


def _mk(observe: bool, ring: int = 32) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.slot_quantum = 8
    sp.spec_type = "none"
    if observe:
        sp.extra_args = ["--sched-explain", str(ring), "--sched-explain-log", "--sched-stats", "--sched-shadow"]
    return sp


def _completion(sp: ServerProcess, prompt: str, n_predict: int):
    return sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": False,
    })


def _contend(sp: ServerProcess) -> list[str]:
    """one long generation holds the only seat; five short ones queue behind it and take it on its quantum"""
    out: dict[int, str] = {}

    def run(i: int, prompt: str, n: int):
        r = _completion(sp, prompt, n)
        assert r.status_code == 200, r.body
        out[i] = r.body["content"]

    threads = [threading.Thread(target=run, args=(0, PROMPT, 300))]
    threads[0].start()
    time.sleep(0.05)
    for i in range(1, 6):
        t = threading.Thread(target=run, args=(i, f"{PROMPT} {i}", 16))
        threads.append(t)
        t.start()
    for t in threads:
        t.join(timeout=300)
    assert len(out) == 6
    return [out[i] for i in range(6)]


def test_endpoints_are_off_by_default():
    global server
    server = _mk(observe=False)
    server.start()
    try:
        assert server.make_request("GET", "/sched/explain").status_code == 501
        assert server.make_request("GET", "/sched/stats").status_code == 501
        assert _completion(server, PROMPT, 8).status_code == 200
    finally:
        server.stop()


def test_explain_records_decisions_and_stays_bounded():
    global server
    server = _mk(observe=True, ring=8)
    server.start()
    try:
        _contend(server)

        res = server.make_request("GET", "/sched/explain?n=1000")
        assert res.status_code == 200
        body = res.body
        assert body["capacity"] == 8
        recs = body["records"]
        assert body["total"] > 8, f"too few decisions to fill the ring: {body['total']}"
        assert len(recs) == 8, "the ring returned more than its capacity"
        ids = [r["id"] for r in recs]
        assert ids == sorted(ids) and ids[-1] == body["total"], "not the newest records, oldest first"

        # every type the contended seat makes, over the whole run (counters survive the ring)
        st = server.make_request("GET", "/sched/stats").body
        seen = {k for k, v in st["decisions"].items() if v["n"] > 0}
        for t in ("admit", "yield", "resume"):
            assert t in seen, f"no {t} decision recorded: {st['decisions']}"

        # filters: by type, by task, and the shadow plan beside each record
        yields = server.make_request("GET", "/sched/explain?type=yield&n=1000").body["records"]
        assert yields and all(r["type"] == "yield" for r in yields)
        for r in yields:
            assert r["shadow"] is not None and r["shadow"]["mode"] in ("heuristic", "cost")
            assert "min_quantum_ms" in r["estimates"]
        task = recs[-1]["task"]
        if task >= 0:
            by_task = server.make_request("GET", f"/sched/explain?task={task}&n=1000").body["records"]
            assert by_task and all(r["task"] == task for r in by_task)
        assert server.make_request("GET", "/sched/explain?type=nonsense").status_code == 400

        # the statistics collector saw both step shapes
        stats = {r["stat"] for r in st["rows"]}
        assert "prefill_tps" in stats and "decode_ms" in stats, st["rows"]

        metrics = server.make_request("GET", "/metrics")
        if metrics.status_code == 200:
            assert "llamacpp:sched_decisions_total" in metrics.body
    finally:
        server.stop()


def test_observers_change_no_output():
    """the same greedy requests under the same contention: the observed server writes the same text"""
    global server
    texts = []
    for observe in (False, True):
        server = _mk(observe=observe)
        server.start()
        try:
            alone = _completion(server, PROMPT, 300)
            assert alone.status_code == 200
            contended = _contend(server)
            assert contended[0] == alone.body["content"], "a yielded generation diverged"
            texts.append(contended)
        finally:
            server.stop()
    assert texts[0] == texts[1], "the observers changed what was generated"
