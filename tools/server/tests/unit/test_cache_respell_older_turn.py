import os
import re

import pytest
from utils import *

# [respell-gap] A client re-tokenizes the conversation on every turn, and a token boundary the model sampled is not
# one the tokenizer picks: the two spellings agree on the bytes and part *inside an older turn*, with the rest of the
# conversation after them. --cache-respell is meant to put the prompt back on the cached spelling there so the seat
# keeps everything up to the cached run's tip.
#
# It could not, when the take had to cross an end-of-turn token: any control/EOG token inside the run refused it
# whole, and a cached run that ends at a reply ends with exactly that. The reuse then stopped at the older divergence
# and everything behind it was prefilled again (darwin task 13876: 9,450 tokens of reuse lost, 55,841 tokens and 49 s
# of re-prefill once the checkpoint trail had a hole at the same place).
#
# The split is put in the cached sequence the way production gets one: turn 1 is sent as token ids, so the seat takes
# a spelling the tokenizer would not have chosen for that text. The end-of-turn token sits *after* the split, in the
# middle of the conversation, as a template puts one at the end of every assistant turn. It is the model's own EOS,
# read from /props, so the guard cares about it whatever the vocabulary calls it.
#
# The vocabulary has to be byte-level BPE (a Qwen-shaped one): on a SentencePiece vocabulary a realigning split does
# not exist, because a cut fragment is tokenized with a dummy word prefix and the bytes stop matching.

MODEL = os.environ.get("RESPELL_MODEL")
HF_REPO = "ggml-org-dev/small-test:F16"

CTX = 2048
N_BATCH = 256
GROUP_TOKENS = 32
WT_TOKENS = 32
RAM_MIB = 64

FILLER = "Once upon a time there was a little fox who lived near the river bank. "
TOOL = ("<tool_call>\n<function=read>\n<parameter=path>=reports/match-vs-handrolled-queries.md</parameter>\n"
        "<parameter=offset>=128</parameter>\n</tool_call>\n")

RESPELLED = re.compile(r"respelled (\d+) token\(s\) of the cached sequence: shared prefix (\d+), "
                       r"took (\d+) cached token\(s\), ([+-]\d+) token\(s\) overall")
REFUSED = re.compile(r"respell: no, (.+?) \(shared prefix (\d+) of (\d+) cached token")
DIVERGE = re.compile(r"prompt diverges from the cached one at (\d+) of (\d+) tokens")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    sp = ServerProcess()
    if MODEL:
        if not os.path.exists(MODEL):
            pytest.skip(f"test model not available: {MODEL}")
        sp.model_file = MODEL
        sp.offline = True
    else:
        sp.model_file = None
        sp.model_hf_repo = HF_REPO
        sp.model_hf_file = None
        sp.offline = False
    sp.model_alias = "small-test"
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = CTX
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 2
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_disk = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.cache_record_at_tip = True
    sp.cache_ckpt_tokens = GROUP_TOKENS
    sp.checkpoint_min_step = GROUP_TOKENS
    sp.cache_respell = True
    sp.server_metrics = False
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt, n_predict: int = 2) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def tokenize(server: ServerProcess, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
    res = server.make_request("POST", "/tokenize", data={
        "content": text, "add_special": add_special, "parse_special": parse_special})
    assert res.status_code == 200, f"/tokenize failed: {res.body}"
    return res.body["tokens"]


def detokenize(server: ServerProcess, ids: list[int]) -> str:
    res = server.make_request("POST", "/detokenize", data={"tokens": ids})
    assert res.status_code == 200, f"/detokenize failed: {res.body}"
    return res.body["content"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def finer_spelling(server: ServerProcess, text: str, lo: int, hi: int, want, min_tail: int, min_past: int = 1):
    """a spelling of `text` the tokenizer would not pick, with `want` and a tail of `min_tail` tokens behind it.

    The text cut at a byte offset: the two halves' own tokens, concatenated, spell the same bytes, and the spelling
    differs from the whole text's from the cut's token on. That is a sampled split in the only shape a greedy
    tokenizer allows - the model's own tokens are finer than the text's, never coarser."""
    base = tokenize(server, text)
    if not base:
        return None
    want_bytes = detokenize(server, base)
    for k in range(lo, hi):
        a = tokenize(server, text[:k])
        b = tokenize(server, text[k:])
        if not a or not b:
            continue
        ids = a + b
        if ids == base or detokenize(server, ids) != want_bytes:
            continue
        p = 0
        while p < min(len(ids), len(base)) and ids[p] == base[p]:
            p += 1
        if not (min_past <= p < min(len(ids), len(base))):
            continue
        if len(base) - p < min_tail:
            continue
        if want in ids and ids.index(want) > p:
            return ids, base, p
    return None


def build(tmp_path, **kw):
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir, exist_ok=True)
    log = str(tmp_path / "server.log")
    return make_server(cache_dir, log, **kw), log


def fixture(server: ServerProcess):
    """the text, the client's spelling of it, the tokenizer's, and where they part"""
    eos_text = server.make_request("GET", "/props").body.get("eos_token") or ""
    if not eos_text:
        pytest.skip("this model names no eos token, so there is no end-of-turn token to cross")
    eos = tokenize(server, eos_text)[-1]

    head = FILLER * 10
    text = head + eos_text + TOOL + FILLER * 8 + "\n"
    # the split must sit past a checkpoint, or a recurrent seat has nothing to resume from at all
    found = finer_spelling(server, text, 40, len(head), eos, min_tail=N_BATCH, min_past=2 * GROUP_TOKENS)
    if found is None:
        pytest.skip("this vocabulary gives no realigning spelling split before the end-of-turn token")
    ids, base, p = found
    return text, ids, base, p, ids.index(eos)


def test_a_respell_crosses_the_end_of_turn_token_the_prompt_carries(tmp_path):
    """The prompt parts from the cached sequence inside an older turn, and the take has to cross the cached run's
    end-of-turn token to reach the tip. The token is in both spellings, so taking it changes nothing the model reads:
    the respell must run past it, and the seat must keep the conversation up to it."""
    server, log = build(tmp_path, cache_respell_span=True)
    server.start()
    try:
        text, ids, base, p, q = fixture(server)
        assert p < q, f"the split at {p} is not behind the end-of-turn token at {q}"

        complete(server, ids, n_predict=2)          # turn 1: the seat takes the client's own spelling
        r2 = complete(server, text + "And the next one follows.\n", n_predict=2)
        log_text = read_log(log)

        m = DIVERGE.search(log_text)
        if m:
            # the log_diverge line is computed after the respell, so a successful one reports the last cached token,
            # not the split: what has to be past the marker is the divergence that is left
            assert int(m.group(1)) > q, \
                f"the divergence left is at {m.group(1)}, not past the end-of-turn token at {q}"

        took = RESPELLED.search(log_text)
        refused = REFUSED.search(log_text)
        assert took, f"the prompt was not respelled past the end-of-turn token; respell said: " \
                     f"{refused.group(0) if refused else 'nothing'}\n{log_text[-3000:]}"
        assert int(took.group(2)) == p, f"the respell starts at {took.group(2)}, not at the divergence {p}"

        # the reuse covers the end-of-turn token, so nothing between the split and it is prefilled again
        t2 = r2["timings"]
        assert t2["cache_n"] >= q, \
            f"the seat reused {t2['cache_n']} tokens, short of the end-of-turn token at {q}: it evaluated " \
            f"{t2['prompt_n']} tokens of a {len(base)}-token conversation\n{log_text[-3000:]}"
    finally:
        server.stop()


def test_without_the_flag_the_take_stops_at_the_end_of_turn_token(tmp_path):
    """The same shape with the flag off: the take meets the cached run's end-of-turn token and is refused whole, so
    the reuse stops at the divergence and everything behind it is prefilled. This is what production did (task
    13876)."""
    server, log = build(tmp_path)
    server.start()
    try:
        text, ids, base, p, q = fixture(server)

        complete(server, ids, n_predict=2)
        r2 = complete(server, text + "And the next one follows.\n", n_predict=2)
        log_text = read_log(log)

        assert RESPELLED.search(log_text) is None, \
            f"a run across the end-of-turn token was taken with the flag off, so the flag guards nothing:\n" \
            f"{log_text[-3000:]}"
        t2 = r2["timings"]
        assert t2["cache_n"] < q, \
            f"the seat reused {t2['cache_n']} tokens, past the end-of-turn token at {q}, without a respell\n" \
            f"{log_text[-3000:]}"
    finally:
        server.stop()
