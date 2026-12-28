"""
New work is not held behind an aged moved generation that cannot resume (3b560d50c8, from the anti-churn file's
test 6; the anti-churn flag itself is not on this line).
"""
import threading
import time

from utils import *

SENTS = [
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. ",
    "In a small village by the sea an old fisherman mended his nets every morning "
    "and told stories to the children who gathered on the harbor wall at dusk. ",
    "The mountain road switched back eleven times before it reached the small stone "
    "chapel whose bell had rung through every winter the valley had ever known. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that "
    "never froze, and a cat watched the fishing boats come home one by one. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud "
    "toward the station while the tracking dishes turned to follow its flame. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a "
    "hurry, and the baker rose at four each day to shape the loaves. ",
]


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _exact_prompt(sp: ServerProcess, which: int, n_tokens: int) -> str:
    sent = SENTS[which % len(SENTS)]
    text = sent * (n_tokens // max(1, len(sent.split())) + 2)
    for _ in range(64):
        r = sp.make_request("POST", "/tokenize", data={"content": text})
        assert r.status_code == 200
        if len(r.body["tokens"]) <= n_tokens:
            return text
        text = text[: -(max(1, len(text) // 20))]
    return text


def _gen(sp: ServerProcess, prompt, n_predict: int, **extra) -> dict:
    data = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1,
            "seed": 42, "cache_prompt": True, "return_tokens": True, "ignore_eos": True}
    data.update(extra)
    r = sp.make_request("POST", "/completion", data=data, timeout=300)
    assert r.status_code == 200, r.body
    return r.body


POOL6 = 2048
A6_TOKENS = 1250     # A's generation is suspended (offloaded with a copy) for B's prefill
B6_TOKENS = 1200     # B's prefill + 700 generated leaves 148 cells free: A's 1250 never fits beside it
C6_TOKENS = 100      # C arrives once A is aged; it must run in the free cells, not wait behind A
BOUND6_MS = 200


def _mk_aged(log_path: str) -> ServerProcess:
    # no ANTI_CHURN: the aged-hold gate is a bug fix in the default path
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True
    sp.n_threads = 2
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_ctx = POOL6
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 0
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.pool_admit = "quantum"
    sp.slot_resume_after = BOUND6_MS
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "2000"}
    return sp


def test_new_work_is_not_held_behind_an_aged_generation_it_cannot_resume():
    """A leaves the pool for B and ages past --slot-resume-after while B holds the pool: A cannot fit back (its
    1200 cells against 148 free, B running under --pool-admit wait). A new request C arrives: the aged gate must
    not hold it, because A cannot resume. Without the fix C is deferred behind A until B finishes."""
    log = server_log_path()
    sp = _mk_aged(log)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt_a = _exact_prompt(sp, 0, A6_TOKENS)
        prompt_b = _exact_prompt(sp, 1, B6_TOKENS)
        prompt_c = _exact_prompt(sp, 2, C6_TOKENS)

        out = {}

        def gen(tag, prompt, n, slot):
            try:
                out[tag] = _gen(sp, prompt, n, id_slot=slot, cache_prompt=False)
            except Exception as e:   # noqa: BLE001
                out[tag] = {"error": str(e)}

        ta = threading.Thread(target=gen, args=("a", prompt_a, 100, 0))
        ta.start()
        time.sleep(0.25)
        # B's prefill meets the wall and suspends A (offloaded with a copy, its id released)
        tb = threading.Thread(target=gen, args=("b", prompt_b, 700, 1))
        tb.start()
        deadline = time.time() + 30
        while time.time() < deadline and "offloaded sequence" not in _log(log):
            time.sleep(0.01)
        assert "offloaded sequence" in _log(log), "precondition: A was never suspended for B"
        # past --slot-resume-after, and A's one attempt has already failed for room beside B
        while time.time() < deadline and "failed to resume a suspended generation" not in _log(log):
            time.sleep(0.01)
        time.sleep(0.15)
        assert "failed to resume a suspended generation" in _log(log), (
            "precondition: the aged generation could resume, the scenario proves nothing")

        t0 = time.time()
        r = sp.make_request("POST", "/completion", data={
            "prompt": prompt_c, "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False, "ignore_eos": True}, timeout=1.0)
        c_wait = time.time() - t0
        assert r.status_code == 200, r.body
        assert r.body["timings"]["predicted_n"] == 4, r.body["timings"]
        tb.join(timeout=120)
        ta.join(timeout=120)
    finally:
        sp.stop()

    assert c_wait < 1.0, f"C took {c_wait:.2f} s (deferred behind the aged generation)"
    assert "error" not in out.get("b", {}), out
