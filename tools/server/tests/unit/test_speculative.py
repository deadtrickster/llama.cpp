import threading
import pytest
from utils import *

# We use a F16 MOE gguf as main model, and q4_0 as draft model

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    # set default values
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.fa = "off"


@pytest.fixture(autouse=True)
def fixture_create_server():
    return create_server()


def test_with_and_without_draft():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 16,
        "return_tokens": True,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()

    # create new server with draft model
    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    tokens_draft = res.body["tokens"]

    assert tokens_no_draft == tokens_draft

    server.stop()
    create_server()
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.0] * server.spec_draft_n_max
    server.start()
    res = server.make_request("POST", "/completion", data=request)

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == 0
    assert res.body["tokens"] == tokens_no_draft


def test_different_draft_min_draft_max():
    global server
    test_values = [
        (1, 2),
        (1, 4),
        (4, 8),
        (4, 12),
        (8, 16),
    ]
    last_content = None
    for draft_min, draft_max in test_values:
        server.stop()
        server.spec_draft_n_min = draft_min
        server.spec_draft_n_max = draft_max
        server.start()
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 16,
        })
        assert res.status_code == 200
        if last_content is not None:
            assert last_content == res.body["content"]
        last_content = res.body["content"]


def test_synth_is_deterministic():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.75 ** (i + 1) for i in range(server.spec_draft_n_max)]
    server.start()

    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 32,
    }
    responses = [server.make_request("POST", "/completion", data=request) for _ in range(2)]

    for res in responses:
        assert res.status_code == 200
        assert res.body["timings"]["draft_n"] > 0
    assert responses[0].body["timings"]["draft_n"] == responses[1].body["timings"]["draft_n"]
    assert responses[0].body["timings"]["draft_n_accepted"] == responses[1].body["timings"]["draft_n_accepted"]


def test_synth_ignores_target_tokens():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [1.0] * server.spec_draft_n_max
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 32,
    })

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == res.body["timings"]["draft_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 6,
        "grammar": 'root ::= "a"{5,5}',
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/completion", data={
        "prompt": "Respond with only: OK",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 64,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == 64
    assert res.body["stop_type"] == "limit"


def test_draft_n_ubatch_smaller_than_target():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
    }

    # draft with the default ubatch size of the draft context
    server.start()
    res_default = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_default.status_code == 200
    assert res_default.body["timings"]["draft_n"] > 0

    # a smaller draft ubatch splits the draft batches into more ubatches, but must not change the result
    server.spec_draft_n_ubatch = 8
    server.start()
    res_small = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_small.status_code == 200
    assert res_small.body["timings"]["draft_n"] > 0
    assert res_small.body["tokens"] == res_default.body["tokens"]


def test_slot_ctx_not_exceeded():
    global server
    server.n_ctx = 256
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0


def test_with_ctx_shift():
    global server
    server.n_ctx = 256
    server.enable_ctx_shift = True
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 256,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0
    assert res.body["tokens_predicted"] == 256
    assert res.body["truncated"] == True


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 2),
    (2, 2),
])
def test_multi_requests_parallel(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.start()
    tasks = []
    for _ in range(n_requests):
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
        })))
    results = parallel_function_calls(tasks)
    for res in results:
        assert res.status_code == 200
        assert match_regex("(wise|kind|owl|answer)+", res.body["content"])


def test_sub_batch_cut_keeps_a_later_draft_group_whole():
    """Two slots each verifying a draft group (1 sampled token + n_max drafts) on a
    pool that runs out: llama_decode refuses the 18-token batch, the retry halves
    n_batch, and the cut lands between the two groups - [0, 9) is decoded, slot
    1's group [9, 18) waits for the next sub-batch. post_decode used to refuse
    that ("speculative batch index 9 is not inside the current sub-batch
    [0, 9)"), a 500 for the slot whose group was simply LATER, not split.
    Measured 2026-09-17 on GLM: a 9-token batch, n_batch halved to 4, slot 1
    answered 500 mid-turn. A group entirely outside the view is somebody else's
    sub-batch; only a split group is an error."""
    global server
    create_server()
    server.n_slots = 2
    server.n_ctx = 256              # stories15M trains at 256: the pool is 256 cells, two seats of up to 256
    server.kv_unified = True
    server.kv_unified_per_slot = 256
    server.pool_static = True
    server.n_predict = 4096
    server.spec_synth_rates = [1.0] * server.spec_draft_n_max   # every draft accepted: full groups every step
    server.start()

    # ~19 tokens each plus 140 generated: 318 cells on a 256-cell pool
    prompt_a = "Alpha. " + " ".join(f"a{i}" for i in range(8))
    prompt_b = "Bravo. " + " ".join(f"b{i}" for i in range(8))
    out = {}

    def go(k, prompt, id_slot):
        try:
            out[k] = server.make_request("POST", "/completion", data={
                "prompt": prompt, "id_slot": id_slot, "n_predict": 140, "ignore_eos": True,
                "temperature": 0.0, "cache_prompt": True}, timeout=300)
        except Exception as e:
            out[k] = e

    ta = threading.Thread(target=go, args=("A", prompt_a, 0))
    tb = threading.Thread(target=go, args=("B", prompt_b, 1))
    ta.start(); tb.start()
    ta.join(timeout=300); tb.join(timeout=300)

    for k in "AB":
        assert k in out and not isinstance(out[k], Exception), f"{k}: {out.get(k)!r}"
        assert out[k].status_code == 200, f"{k}: {out[k].body}"
        assert "speculative batch index" not in str(out[k].body)
        assert out[k].body["timings"]["predicted_n"] == 140, f"{k} was cut short: {out[k].body['timings']}"


def test_draft_token_probs():
    # tokens accepted from the draft must carry the target model's probabilities,
    # same as without speculative decoding (#24271)
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
        "n_probs": 4,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    probs_no_draft = res.body["completion_probabilities"]
    server.stop()

    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    probs_draft = res.body["completion_probabilities"]

    assert len(probs_draft) == len(probs_no_draft)
    for tok_draft, tok_no_draft in zip(probs_draft, probs_no_draft):
        assert tok_draft["id"] == tok_no_draft["id"]
        assert len(tok_draft["top_logprobs"]) == len(tok_no_draft["top_logprobs"])
        assert abs(tok_draft["logprob"] - tok_no_draft["logprob"]) < 0.25
    # real logprobs are not all exactly 0.0 (prob 1.0)
    assert any(tok["logprob"] < -1e-4 for tok in probs_draft)


# [pool] A draft writes cells of its own into the draft context BEFORE the trunk asks for the step's, so a
# pool that is full when a seat starts generating leaves the draft nowhere to write: its decode fails, that
# step's draft is lost, and the trunk's own grow lands one line later. From the production log (qwen4exp,
# --kv-unified --kv-unified-per-slot --spec-type draft-mtp):
#   W decode: failed to find a memory slot for batch of size 1
#   E spec draft: llama_process[0] returned 1
#   pool_resize: [pool] 6144 -> 7680 cells (6144 held, 1 ids of 4): a generation's next step
def test_mtp_draft_asks_the_pool_before_it_decodes():
    global server
    n_batch = 256     # the elastic pool's floor and its padding step
    n_max = 8         # one draft step writes one cell, so a draft wants up to n_max of them
    n_gen = 240

    log = server_log_path()
    server = ServerPreset.small_test()
    server.n_ctx = 1024             # the KV buffer: the pool starts at n_batch and grows from there
    server.n_batch = n_batch
    server.n_slots = 1
    server.kv_unified = True
    server.kv_unified_per_slot = 1024
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = n_max
    server.spec_synth_rates = [1.0] * n_max   # every draft accepted, so the pool is crossed on a fixed cadence
    server.cache_ram = 0
    server.log_path = log
    server.start(timeout_seconds=180)

    try:
        # a prompt of exactly two batches: the prefill fills the pool to its edge, so the first draft of the
        # generation has no cell to write until somebody asks the pool for one
        prompt = " a" * (2 * n_batch)
        n_prompt = len(server.make_request("POST", "/tokenize", data={"content": prompt}).body["tokens"])
        assert n_prompt == 2 * n_batch, f"the fixture counts the prompt as {n_prompt} tokens, not {2 * n_batch}"

        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": n_gen, "temperature": 0.0, "ignore_eos": True,
            "cache_prompt": True}, timeout=300)
        text = open(log, errors="replace").read()
    finally:
        server.stop()

    assert res.status_code == 200, res.body
    assert res.body["timings"]["predicted_n"] == n_gen, res.body["timings"]

    # PRECONDITION: the pool ran out while the seat was generating. That is the state a draft has to
    # survive; without it nothing here is proven
    assert re.search(r"\[pool\] \d+ -> \d+ cells \(\d+ held.*\): (the draft's cells|a generation's next step)", text), \
        "the pool never ran out during a generation: nothing is proven"

    # the bug: the draft decoded without asking the pool, so the decode failed and the step lost its draft
    assert "failed to find a memory slot" not in text
    assert "failed to prepare attention ubatches" not in text
    assert not re.search(r"llama_process\[\d+\] returned [1-9]", text), "a draft decode failed on a full pool"

    # the fix leaves its footprint: the pool grew FOR the draft, and the draft still ran
    assert "the draft's cells" in text, "the pool was never asked to grow for the draft's cells"
    assert res.body["timings"]["draft_n"] > 0, res.body["timings"]


# [pool] the same shortage with more than one seat drafting in a tick. The draft batch carries one row per
# drafting sequence, so a pool that is short of the last few cells fails a batch of as many tokens as there
# are conversations, and the ask has to count every seat committed to the tick rather than the one being
# decided. From a loaded qwen4 production log (3 conversations, 592896 cells with 592895 held):
#   E init_batch: failed to prepare attention ubatches
#   W decode: failed to find a memory slot for batch of size 3
#   E spec draft: llama_process[1] returned 1
def test_mtp_draft_asks_the_pool_for_every_seats_batch():
    global server
    n_batch = 256         # the elastic pool's floor and its padding step
    n_max = 8
    n_seats = 3
    n_prompt = 170        # three of these fill the pool to its 512-cell edge
    n_gen = 120

    log = server_log_path()
    server = ServerPreset.small_test()
    server.n_ctx = 2048
    server.n_batch = n_batch
    server.n_slots = n_seats
    server.kv_unified = True
    server.kv_unified_per_slot = 2048
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = n_max
    server.spec_synth_rates = [1.0] * n_max   # every draft accepted, so the pool is crossed on a fixed cadence
    server.cache_ram = 0
    server.log_path = log
    server.start(timeout_seconds=180)

    # each seat gets its own first token, so the three prompts share no prefix and no seat reads another's cache
    def seat_prompt(key):
        return key + " a" * (n_prompt - 1)

    def go(key, results):
        try:
            results[key] = server.make_request("POST", "/completion", data={
                "prompt": seat_prompt(key), "n_predict": n_gen, "temperature": 0.0, "ignore_eos": True,
                "cache_prompt": True}, timeout=300)
        except Exception as e:      # a died server shows up here
            results[key] = e

    try:
        counts = {k: len(server.make_request("POST", "/tokenize", data={"content": seat_prompt(k)}).body["tokens"])
                  for k in "ABC"}
        assert all(abs(n - n_prompt) <= 2 for n in counts.values()), \
            f"the fixture counts the seats' prompts as {counts}, not {n_prompt} each"

        res = {}
        threads = [threading.Thread(target=go, args=(k, res)) for k in "ABC"]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=300)
        text = open(log, errors="replace").read()
    finally:
        server.stop()

    for k in "ABC":
        assert k in res, f"{k}: no response at all"
        assert not isinstance(res[k], Exception), f"{k}: the server died: {res[k]!r}"
        assert res[k].status_code == 200, f"{k}: {res[k].body}"
        assert res[k].body["timings"]["predicted_n"] == n_gen, f"{k}: {res[k].body['timings']}"

    # PRECONDITION: the pool ran out while the seats were generating, and every seat drafted. Without that
    # state nothing here is proven
    assert re.search(r"\[pool\] \d+ -> \d+ cells \(\d+ held.*\): (the draft's cells|a generation's next step)", text), \
        "the pool never ran out during a generation: nothing is proven"
    for k in "ABC":
        assert res[k].body["timings"]["draft_n"] > 0, f"{k}: never drafted: {res[k].body['timings']}"

    # the bug: the draft decoded without asking for the seats' cells, so a step lost its draft mid-batch
    assert "failed to find a memory slot" not in text
    assert "failed to prepare attention ubatches" not in text
    assert not re.search(r"llama_process\[\d+\] returned [1-9]", text), "a draft decode failed on a full pool"

    # the fix leaves its footprint: the pool grew FOR the draft
    assert "the draft's cells" in text, "the pool was never asked to grow for the draft's cells"


def test_mtp_draft_matches_target():
    # greedy tokens are identical with and without the MTP head of small-test, and the draft is actually used
    global server
    server = ServerPreset.small_test()
    server.start()
    req = {"prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n", "n_predict": 48, "temperature": 0.0, "top_k": 1, "return_tokens": True}
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()
    server.spec_type = "draft-mtp"
    server.start()
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_no_draft
