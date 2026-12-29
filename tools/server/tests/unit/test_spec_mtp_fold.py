from utils import *

import pytest

import threading

# LLAMA_MTP_FOLD=1 runs the draft catch-up of a verify batch inside the next round-1 pass, over the kept rows only.
# The target verifies every draft, so the answer must not move: same tokens, same order, as with the flag off.
# Equality alone also passes for a silent fallback, so every arm reads spec_mtp_fold_total as well.

PROMPT = ("The history of the lighthouse keepers on the northern coast begins with a storm, "
          "and every account of it starts with the same mistake")

TURN_1 = "Name three things a lighthouse needs to keep working through a winter storm."
TURN_2_SUFFIX = "\n\nuser\nNow say which of those three matters most, and why, in one sentence.\n\nassistant\n"

N_PREDICT = 32

FOLD = {"LLAMA_MTP_FOLD": "1"}


def _mk(tmp_path, env: dict | None = None) -> ServerProcess:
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
    # pinned depth: an unpinned round drafts one token on this model and rejects too little to test the kept rows
    sp.spec_draft_n_min = 4
    sp.server_metrics = True
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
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
    }
    if id_slot is not None:
        data["id_slot"] = id_slot
    res = sp.make_request("POST", "/completion", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def _fold_counters(sp) -> dict:
    res = sp.make_request("GET", "/metrics", timeout=60)
    assert res.status_code == 200, res.body
    out = {"fold": None, "eager": None}
    for line in res.body.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, _, value = line.partition(" ")
        name = name.split("{", 1)[0].removeprefix("llamacpp:")
        if name == "spec_mtp_fold_total":
            out["fold"] = float(value)
        elif name == "spec_mtp_fold_eager_total":
            out["eager"] = float(value)
    assert out["fold"] is not None and out["eager"] is not None, f"the fold counters are not in /metrics: {out}"
    return out


def _check_counters(sp, fold_on: bool):
    c = _fold_counters(sp)
    if fold_on:
        assert c["fold"] > 0, f"the flag is on and no draft pass carried a deferred catch-up: {c}"
    else:
        assert c["fold"] == 0 and c["eager"] == 0, f"the flag is off and the fold counters moved: {c}"
    return c


def _draft_rejected_something(body: dict):
    t = body["timings"]
    assert t["draft_n"] > 0, f"no draft was produced: {t}"
    assert t["draft_n"] > t["draft_n_accepted"], f"every draft token was accepted, no rejected rows: {t}"


def _run(tmp_path, env, fn):
    sp = _mk(tmp_path, env)
    sp.start(timeout_seconds=300)
    try:
        out = fn(sp)
        counters = _check_counters(sp, bool(env))
        return out, counters
    finally:
        sp.stop()


def test_one_seat_greedy_matches_the_flag_off_and_folds(tmp_path):
    def one(sp):
        body = _completion(sp, PROMPT, id_slot=0)
        _draft_rejected_something(body)
        return body

    base, _ = _run(tmp_path, None, one)
    got, c = _run(tmp_path, FOLD, one)
    print(f"fold counters, one seat: {c}")
    assert got["tokens"] == base["tokens"], f"the fold moved the greedy stream: {got['tokens'][:12]} vs {base['tokens'][:12]}"
    assert got["content"] == base["content"]
    # the draft reads the same memory either way, so it proposes and is accepted the same
    for k in ("draft_n", "draft_n_accepted"):
        assert got["timings"][k] == base["timings"][k], f"{k} moved with the fold: {got['timings']} vs {base['timings']}"


def test_three_concurrent_seats_match_the_flag_off(tmp_path):
    def three(sp):
        out = {}
        lock = threading.Lock()

        def seat(i):
            body = _completion(sp, PROMPT, n_predict=24, id_slot=i)
            with lock:
                out[i] = body["tokens"]

        threads = [threading.Thread(target=seat, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out

    base, _ = _run(tmp_path, None, three)
    assert len(set(map(tuple, base.values()))) == 1, f"the reference seats disagree: {base}"
    got, c = _run(tmp_path, FOLD, three)
    print(f"fold counters, three seats: {c}")
    assert got == base, f"the fold moved a concurrent seat: {got} vs {base}"


def test_a_second_turn_on_the_same_seat_matches_the_flag_off(tmp_path):
    def two_turns(sp):
        first = _completion(sp, TURN_1, n_predict=24, id_slot=0)
        second = _completion(sp, TURN_1 + first["content"] + TURN_2_SUFFIX, n_predict=24, id_slot=0)
        _draft_rejected_something(second)
        return first["tokens"], second["tokens"]

    base, _ = _run(tmp_path, None, two_turns)
    got, c = _run(tmp_path, FOLD, two_turns)
    print(f"fold counters, two turns: {c}")
    assert got[0] == base[0], "the fold moved turn 1"
    assert got[1] == base[1], f"the fold moved turn 2: {got[1][:12]} vs {base[1][:12]}"


def test_a_slot_saved_mid_conversation_restores_like_the_flag_off(tmp_path):
    """the save reads the draft memory: a deferred catch-up must be in it, or the restored seat drafts over a hole"""
    def run(env, tag):
        writer = _mk(tmp_path, env)
        writer.start(timeout_seconds=300)
        try:
            first = _completion(writer, TURN_1, n_predict=24, id_slot=0)
            saved = writer.make_request("POST", "/slots/0?action=save", data={"filename": f"{tag}.bin"}, timeout=300)
            assert saved.status_code == 200, saved.body
            assert saved.body["n_saved"] > 0, saved.body
            kept = _completion(writer, TURN_2_SUFFIX, n_predict=24, id_slot=0)
            _check_counters(writer, bool(env))
        finally:
            writer.stop()

        reader = _mk(tmp_path, env)
        reader.start(timeout_seconds=300)
        try:
            restored = reader.make_request("POST", "/slots/0?action=restore", data={"filename": f"{tag}.bin"}, timeout=300)
            assert restored.status_code == 200, restored.body
            assert restored.body["n_restored"] > 0, restored.body
            from_file = _completion(reader, TURN_2_SUFFIX, n_predict=24, id_slot=0)
            return first, kept, from_file
        finally:
            reader.stop()

    b1, bk, bf = run(None, "base")
    g1, gk, gf = run(FOLD, "fold")
    assert g1["tokens"] == b1["tokens"], "the fold moved turn 1"
    assert gk["tokens"] == bk["tokens"], "the fold moved turn 2 on a seat that never left memory"
    assert gf["tokens"] == bf["tokens"], "the fold moved turn 2 on a restored seat"
    # the restored draft is the eager one, so it drafts as well as the seat that stayed: same acceptance
    assert gf["timings"]["draft_n_accepted"] == bf["timings"]["draft_n_accepted"], (
        f"a restored seat accepts differently with the fold: {gf['timings']} vs {bf['timings']}")
