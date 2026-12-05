import os
import threading
import time

import pytest
from utils import *

# What a monitoring client costs while the server is busy: /metrics and /slots carry the pool's two figures, and
# they answer from what the loop last published instead of waiting for the batch it is inside.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "

BUDGET_MS = 50.0


def make_server(log: str, n_ctx: int) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    # one thread and one batch the size of the context: the loop spends about a tenth of a second inside a single
    # llama_decode, which is the window a scrape used to wait for
    sp.n_threads = 1
    sp.n_slots = 1
    sp.n_ctx = n_ctx
    sp.n_batch = n_ctx
    sp.n_ubatch = n_ctx
    sp.temperature = 0.0
    sp.n_predict = 1
    sp.server_slots = True
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def scrape(server: ServerProcess, path: str) -> tuple[ServerResponse, float]:
    t0 = time.perf_counter()
    res = server.make_request("GET", path)
    return res, (time.perf_counter() - t0) * 1000.0


def test_both_endpoints_answer_while_a_prefill_runs(tmp_path):
    """A prefill holds the loop inside llama_decode. Both endpoints must still answer within 50 ms, and carry the
    pool's size and the cells its sequences hold, rather than making the scrape wait for the batch."""
    log = str(tmp_path / "server.log")
    server = make_server(log, n_ctx=256)
    server.start()
    try:
        tok = server.make_request("POST", "/tokenize", data={"content": FOX * 40})
        assert tok.status_code == 200, tok.body
        ids = tok.body["tokens"][:250]
        assert len(ids) >= 250, f"precondition: the prompt is too short: {len(ids)}"

        result = {}

        def prefill():
            result["res"] = server.make_request("POST", "/completion", data={
                "prompt": ids, "n_predict": 1, "cache_prompt": False,
            })

        thread = threading.Thread(target=prefill)
        thread.start()

        slots_ms, metrics_ms = [], []
        busy_samples = 0
        while thread.is_alive():
            res, ms = scrape(server, "/slots")
            assert res.status_code == 200, res.body
            slots_ms.append(ms)
            busy_samples += sum(1 for s in res.body["slots"] if s["is_processing"])

            res, ms = scrape(server, "/metrics")
            assert res.status_code == 200
            metrics_ms.append(ms)

            time.sleep(0.005)

        thread.join()
        assert result["res"].status_code == 200, result["res"].body

        assert slots_ms and metrics_ms, "nothing was scraped while the prefill ran"
        assert busy_samples > 0, \
            (f"precondition: no scrape landed while a slot was processing, so nothing was contended: "
             f"{len(slots_ms)} scrapes")

        assert max(slots_ms) < BUDGET_MS, \
            (f"/slots waited {max(slots_ms):.1f} ms for the loop during a prefill (budget {BUDGET_MS:.0f} ms): "
             f"{[round(v, 1) for v in slots_ms]}")
        assert max(metrics_ms) < BUDGET_MS, \
            (f"/metrics waited {max(metrics_ms):.1f} ms for the loop during a prefill (budget {BUDGET_MS:.0f} ms): "
             f"{[round(v, 1) for v in metrics_ms]}")

        # the figures themselves, from live data now that the loop is idle again
        body = server.make_request("GET", "/slots").body
        assert body["pool_size"] == 256, f"pool_size is not the context's size: {body['pool_size']}"
        assert 0 <= body["pool_cells_held"] <= body["pool_size"], \
            f"pool_cells_held is outside the pool: {body['pool_cells_held']} of {body['pool_size']}"
        assert len(body["slots"]) == 1, f"the slots themselves are missing from the answer: {body}"

        text = server.make_request("GET", "/metrics").body
        assert "llamacpp:pool_size 256" in text, \
            (f"the pool's size is not a gauge: "
             f"{[l for l in text.splitlines() if 'pool' in l]}")
        assert "llamacpp:pool_cells_held " in text, \
            (f"the cells held are not a gauge: {[l for l in text.splitlines() if 'pool' in l]}")
    finally:
        server.stop()
