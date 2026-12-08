from utils import *

import threading

# A request can bind a sampler chain to the backend and then stop: --spec-device-round drops it when a grammar
# starts masking, a seat that is suspended drops it in reset(), and the draft context drops its per-sequence
# chains when it lets sequence ids go. What the client sees must not move across that transition - the bound
# chain sampled the same chain the host would have, so the tokens after it are the same tokens.
#
# LLAMA_SERVER_UNBIND_TEST=N[:seat] is the self-test hook that performs that transition at a chosen token: it
# drops the backend sampler N generated tokens into the reply, for one seat or for every seat. Nothing in this
# file uses a grammar or the lazy round - this is the primitive on its own.

PROMPT = ("The history of the lighthouse keepers on the northern coast begins with a storm, "
          "and every account of it starts with the same mistake")

N_PREDICT = 24


def _mk(tmp_path, **flags) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 4
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.seed = 42
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.spec_draft_n_min = 4
    sp.server_metrics = True
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for name, value in flags.items():
        setattr(sp, name, value)
    return sp


def _completion(sp, prompt: str, n_predict: int = N_PREDICT, id_slot: int | None = None) -> dict:
    data = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "cache_prompt": True,
        "return_tokens": True,
        "id_slot": id_slot,
    }
    res = sp.make_request("POST", "/completion", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def test_a_reply_that_stops_backend_sampling_mid_flight_keeps_its_tokens(tmp_path):
    """One seat, the device round on (which binds the chain for the request), the binding dropped after a few
    tokens: the reply has to be the reply of a seat that never bound anything."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, PROMPT, id_slot=0)
    finally:
        reference.stop()

    assert base["timings"]["draft_n"] > 0, f"no draft was produced: {base['timings']}"

    # the same request, its backend sampler dropped at token 6 - the model is mid-reply when it happens
    sp = _mk(tmp_path, spec_device_round=True)
    sp.env["LLAMA_SERVER_UNBIND_TEST"] = "6:0"
    sp.start(timeout_seconds=300)
    try:
        got = _completion(sp, PROMPT, id_slot=0)
    finally:
        sp.stop()

    assert got["tokens"] == base["tokens"], (
        f"dropping the backend sampler mid-reply moved the reply at token "
        f"{next((i for i, (a, b) in enumerate(zip(got['tokens'], base['tokens'])) if a != b), -1)}: "
        f"{got['tokens']} vs {base['tokens']}")


def test_a_seat_that_stops_backend_sampling_does_not_move_another_seat(tmp_path):
    """The transition is context-wide: the output buffers, the graph and the reserve are shared by every seat in
    the batch. One seat dropping its binding must leave the other seat's tokens exactly where they were."""
    def three(sp):
        out = {}
        lock = threading.Lock()

        def seat(i):
            body = _completion(sp, PROMPT, n_predict=16, id_slot=i)
            with lock:
                out[i] = body["tokens"]

        threads = [threading.Thread(target=seat, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = three(reference)
    finally:
        reference.stop()

    assert len(set(map(tuple, base.values()))) == 1, f"the reference seats did not agree with each other: {base}"

    sp = _mk(tmp_path, spec_device_round=True)
    sp.env["LLAMA_SERVER_UNBIND_TEST"] = "4:1"   # only seat 1 lets go of its chain
    sp.start(timeout_seconds=300)
    try:
        got = three(sp)
    finally:
        sp.stop()

    for i in range(3):
        assert got[i] == base[i], (
            f"seat {i} moved while seat 1 dropped its backend sampler: {got[i]} vs {base[i]}")
