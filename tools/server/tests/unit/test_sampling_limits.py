import pytest
from utils import *

# [sampling-limits] Two client numbers used to size memory with no ceiling of their own:
#   repeat_last_n / dry_penalty_last_n  -> the penalty and DRY rings (4 B a slot, 8 B for DRY): 2^31-1 asked for
#                                         8-16 GB per request, held for the whole task
#   n_probs                             -> min(n_probs, candidates) entries of ~40 B plus a piece per generated token,
#                                          kept for the whole reply
# Both are trimmed at the request boundary: the windows are clamped to the sequence's context, absurd values and
# n_probs above the OpenAI top_logprobs ceiling (20) are a 400. Normal values behave as they did.

def make_server(tmp_path) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 512
    sp.n_slots = 1
    sp.n_predict = 8
    sp.seed = 42
    sp.temperature = 0.0
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def completion(sp: ServerProcess, **kw):
    data = {"prompt": "Once upon a time", "n_predict": 8, "temperature": 0.0, "seed": 42, "ignore_eos": True}
    data.update(kw)
    return sp.make_request("POST", "/completion", data=data)


def test_absurd_penalty_windows_are_refused(tmp_path):
    sp = make_server(tmp_path)
    sp.start()
    try:
        for field in ("repeat_last_n", "dry_penalty_last_n"):
            res = completion(sp, repeat_penalty=1.1, dry_multiplier=0.8, **{field: 2**31 - 1})
            assert res.status_code == 400, f"{field}: {res.status_code} {res.body}"
            assert field in res.body["error"]["message"], res.body["error"]["message"]
            # one past the ring's own ceiling is refused too (that is what the 400 is for)
            res = completion(sp, repeat_penalty=1.1, dry_multiplier=0.8, **{field: 2**20 + 1})
            assert res.status_code == 400, f"{field}: {res.status_code} {res.body}"
    finally:
        sp.stop()


def test_penalty_windows_are_clamped_to_the_context(tmp_path):
    sp = make_server(tmp_path)
    sp.start()
    try:
        # 4096 is past the 512-token context: the request runs and the window is the context
        res = completion(sp, repeat_last_n=4096, dry_penalty_last_n=4096, repeat_penalty=1.1, dry_multiplier=0.8)
        assert res.status_code == 200, res.body
        settings = res.body["generation_settings"]
        assert settings["repeat_last_n"] == 512, settings["repeat_last_n"]
        assert settings["dry_penalty_last_n"] == 512, settings["dry_penalty_last_n"]

        # and a window inside the context is left exactly as asked
        res = completion(sp, repeat_last_n=64, dry_penalty_last_n=128, repeat_penalty=1.1, dry_multiplier=0.8)
        assert res.status_code == 200, res.body
        assert res.body["generation_settings"]["repeat_last_n"] == 64
        assert res.body["generation_settings"]["dry_penalty_last_n"] == 128
    finally:
        sp.stop()


def test_normal_sampling_values_are_unchanged(tmp_path):
    sp = make_server(tmp_path)
    sp.start()
    try:
        base = completion(sp, repeat_last_n=64, n_probs=5)
        assert base.status_code == 200, base.body
        assert len(base.body["completion_probabilities"][0]["top_logprobs"]) == 5

        # the ceiling itself is accepted
        top = completion(sp, n_probs=20)
        assert top.status_code == 200, top.body
        assert len(top.body["completion_probabilities"][0]["top_logprobs"]) == 20

        # and the same seed gives the same tokens as the defaults it equals
        assert completion(sp, n_probs=0).body["tokens"] == base.body["tokens"]
    finally:
        sp.stop()


def test_n_probs_above_the_ceiling_is_refused(tmp_path):
    sp = make_server(tmp_path)
    sp.start()
    try:
        for n in (21, 500, 2**31 - 1):
            res = completion(sp, n_probs=n)
            assert res.status_code == 400, f"n_probs={n}: {res.status_code} {res.body}"
            assert "n_probs" in res.body["error"]["message"], res.body["error"]["message"]
        # the OpenAI alias carries the same ceiling
        res = sp.make_request("POST", "/v1/completions",
                              data={"prompt": "Once upon a time", "max_tokens": 4, "logprobs": 21})
        assert res.status_code == 400, res.body
    finally:
        sp.stop()


# [spec-verify-rows] The MTP host path stashed one hidden row per target batch row and kept the vector: a single
# 2048-row prefill left n_batch * n_embd floats per sequence mapped for the life of the server, though accept() only
# ever reads rows [0, n_max]. The rows are now (n_max + 1) a sequence, sized at init.
#
# The measurement is the growth over six more prefills of the same width, each on a new sequence, after the compute
# and output buffers are warm: those buffers are the same size in every prefill, so what is left is the per-sequence
# row store. Base kept n_prompt rows x n_embd_nextn x 4 B for each of the six sequences; the fixed store is
# (n_max + 1) rows and does not grow.

def _rss_anon_kib(pid: int) -> int:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1])
    pytest.skip("no RssAnon")


def test_mtp_host_verify_rows_do_not_grow_with_the_batch(tmp_path):
    # small-test carries a nextn head: draft-mtp runs against it on CPU
    sp = ServerPreset.small_test()
    sp.n_ctx = 8192
    sp.n_batch = 2048
    sp.n_ubatch = 2048
    sp.n_slots = 8
    sp.n_predict = 8
    sp.seed = 42
    sp.temperature = 0.0
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=180)
    try:
        def prefill(prompt: str, slot: int | None = None):
            data = {"prompt": prompt, "n_predict": 8, "temperature": 0.0, "seed": 42, "ignore_eos": True,
                    "cache_prompt": False}
            if slot is not None:
                data["id_slot"] = slot
            res = sp.make_request("POST", "/completion", data=data)
            assert res.status_code == 200, res.body
            return res

        warm = sp.make_request("POST", "/completion", data={
            "prompt": "Once upon a time", "n_predict": 2, "temperature": 0.0, "seed": 42, "ignore_eos": True})
        assert warm.status_code == 200, warm.body

        # 901 tokens, inside the 1024-token context one of the eight slots gets
        prompt = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 50

        # two prefills warm the compute and output buffers for this batch size: they are the same in every later
        # prefill, so they do not show up in the growth measured below
        for _ in range(2):
            res = prefill(prompt, 0)
        n_prompt = res.body["timings"]["prompt_n"]

        log = open(sp.log_path, errors="replace").read()
        assert "MTP draft context against the target model" in log, "draft-mtp is not running"
        if "h_nextn buffer size" in log:
            pytest.skip("the target's h_nextn rows stay on the device here: verify_h is not used")

        rss0 = _rss_anon_kib(sp.process.pid)
        for i in range(6):
            prefill(prompt, i)
        grew_kib = _rss_anon_kib(sp.process.pid) - rss0

        print(f"\nMTP: six more prefills of {n_prompt} tokens, RssAnon grew {grew_kib / 1024:.1f} MiB")
        # base kept n_prompt rows a sequence for these six sequences (~6 * n_prompt * n_embd_nextn * 4 B, 21 MiB
        # on small-test); the fix keeps n_max + 1 rows a sequence, already allocated during the warm prefills
        assert grew_kib < 8 * 1024, f"RssAnon grew {grew_kib / 1024:.1f} MiB over six {n_prompt}-row prefills"
    finally:
        sp.stop()
