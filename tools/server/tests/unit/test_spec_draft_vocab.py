"""--spec-draft-vocab: the MTP draft's output projection narrowed to a list of token ids.

The shortlist is a row subset of the LM head, copied byte for byte, so the logit it hands a listed token is the
number the full head hands it, and a token that is not on the list can never be drafted. The target still verifies
over its whole vocabulary, so with the greedy drafting these arms run the answer is the same in every arm and only
the acceptance moves - that is the property these tests hold. The saving itself is bandwidth, and bandwidth is
measured on a card, not here.
"""

import glob
import os

import pytest

from utils import ServerProcess, ServerPreset, server_log_path


# the same ~95M Qwen3.5 with an MTP head the other speculation suites run
SMALL_TEST_REPO = "models--ggml-org-dev--small-test"

PROMPT = "Write a short list of three things a file server needs to survive a power cut."

# a sentence made of words the answer above is not made of: its ids are the hostile shortlist
UNRELATED = "The glacier calved into the fjord while the reindeer grazed nearby, and the aurora faded."

N_PREDICT = 48


def _small_test_model() -> str | None:
    """the suite's cached copy of the preset, or None. With --offline an uncached --hf-repo is a server that dies
    at load, which would read as a regression when it is the box."""
    cache = os.environ.get("LLAMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp")
    hits = sorted(glob.glob(os.path.join(cache, SMALL_TEST_REPO, "snapshots", "*", "*.gguf")))
    hits = [h for h in hits if "mmproj" not in os.path.basename(h)]
    return hits[0] if hits else None


def _mk(tmp_path, model: str, **flags) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.n_predict = N_PREDICT
    sp.temperature = 0.0
    sp.seed = 42
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    # pinned depth: an unpinned round on this model drafts one token, and one token per round tells nothing
    sp.spec_draft_n_max = 4
    sp.spec_draft_n_min = 4
    sp.log_path = server_log_path()
    # the draft context reports the shortlist at llama library info, which the server's default threshold hides:
    # a log-reading test has to ask for trace (4) or the line it looks for is never written
    sp.log_verbosity = 4
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}  # CPU only: this is an equivalence test, not a speed test
    for name, value in flags.items():
        setattr(sp, name, value)
    return sp


def _ask(sp: ServerProcess, prompt: str) -> dict:
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }, timeout=600)
    assert res.status_code == 200, res.body
    t = res.body.get("timings") or {}
    return {
        "text": res.body["content"],
        "draft_n": t.get("draft_n", 0),
        "draft_n_accepted": t.get("draft_n_accepted", 0),
    }


def _tokenize(sp: ServerProcess, text: str) -> list[int]:
    res = sp.make_request("POST", "/tokenize", data={"content": text, "add_special": False}, timeout=60)
    assert res.status_code == 200, res.body
    return [int(t) for t in res.body["tokens"]]


def _token_text(sp: ServerProcess, token: int) -> str:
    res = sp.make_request("POST", "/detokenize", data={"tokens": [token]}, timeout=60)
    assert res.status_code == 200, res.body
    return res.body["content"]


def _write_ids(tmp_path, name: str, ids: list[int]) -> str:
    path = os.path.join(str(tmp_path), name)
    with open(path, "w") as f:
        f.write("\n".join(str(i) for i in ids) + "\n")
    return path


def _assert_engaged(sp: ServerProcess, ids: list[int]):
    """the draft context says how many ids it shortlisted; an arm that ignored the file never writes that line,
    and would otherwise pass by answering with the full head. The arms run at -lv 4 for this: at the server's
    default threshold the library's info lines are hidden, and the line is absent for that reason alone.

    The count is taken from the set, because the parser sorts and dedupes the file - a list cut out of tokenized
    text repeats ids, and the server reports what it kept, not what it was handed"""
    with open(sp.log_path) as f:
        log = f.read()
    needle = f"draft shortlist = {len(set(ids))} of"
    assert needle in log, (
        f"no draft context reported a shortlist of {len(set(ids))} ids, so this arm answered with the full head; "
        f"expected '{needle}' in {sp.log_path}")


def test_a_shortlist_that_holds_the_reply_answers_the_same(tmp_path):
    """The draft answers the same with its projection narrowed to the tokens its own reply is made of, and it
    still has tokens accepted.

    The reply is the target's, so equality alone would hold even for a short head that scored these ids wrongly;
    acceptance with a list this narrow is what pins the short head, and the log line is what pins the file. A
    requantised or reordered head shows up as a draft that proposes the listed tokens and has none accepted.
    """
    model = _small_test_model()
    if model is None:
        pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache; run the suite once without "
                    "LLAMA_TESTS_SKIP_LOAD_ALL")

    reference = _mk(tmp_path, model)
    reference.start(timeout_seconds=300)
    try:
        base = _ask(reference, PROMPT)
        ids = sorted(set(_tokenize(reference, base["text"]) + _tokenize(reference, PROMPT)))
    finally:
        reference.stop()

    assert base["text"], "the reference arm answered nothing, so there is no reply to shortlist"
    assert base["draft_n"] > 0, f"the reference arm never drafted, so equality would be vacuous: {base}"
    assert base["draft_n_accepted"] > 0, f"the reference arm drafted and lost every token: {base}"

    short = _mk(tmp_path, model, spec_draft_vocab=_write_ids(tmp_path, "shortlist.txt", ids))
    short.start(timeout_seconds=300)
    try:
        got = _ask(short, PROMPT)
    finally:
        short.stop()

    _assert_engaged(short, ids)

    assert got["text"] == base["text"], (
        f"the answer moved with the draft's projection narrowed to {len(ids)} tokens: "
        f"{got['text']!r} vs {base['text']!r}")
    assert got["draft_n"] > 0, f"the shortlisted draft never drafted: {got}"
    assert got["draft_n_accepted"] > 0, (
        f"a shortlist built from this very reply accepted nothing: {got} vs {base}")


def test_a_shortlist_that_excludes_the_reply_drafts_nothing_that_survives(tmp_path):
    """A shortlist whose tokens never occur in the reply still answers the same and accepts nothing.

    The list comes from an unrelated sentence with every id whose own text occurs in the reference answer
    removed, so no id on it can be a token of that answer. The draft may propose nothing that the target's
    greedy pick matches, which makes acceptance exactly zero - and the reply still has to be the reference
    reply, because it is the target that answers.
    """
    model = _small_test_model()
    if model is None:
        pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache; run the suite once without "
                    "LLAMA_TESTS_SKIP_LOAD_ALL")

    reference = _mk(tmp_path, model)
    reference.start(timeout_seconds=300)
    try:
        base = _ask(reference, PROMPT)
        reply_ids = set(_tokenize(reference, base["text"]))
        hostile = [i for i in _tokenize(reference, UNRELATED) if i not in reply_ids]
        # drop, not keep, whatever could be a token of the reply: with a byte-level id the detokenized text is
        # not reliable on its own, so both the raw spelling and the stripped one are held against the answer
        hostile = [i for i in hostile
                   if (lambda t: t and t not in base["text"] and t.strip() not in base["text"])(
                       _token_text(reference, i))]
    finally:
        reference.stop()

    assert len(hostile) >= 8, (
        f"the unrelated sentence left only {len(hostile)} ids that cannot be tokens of the reply, so a zero "
        "here would say nothing about the shortlist")

    arm = _mk(tmp_path, model, spec_draft_vocab=_write_ids(tmp_path, "hostile.txt", hostile))
    arm.start(timeout_seconds=300)
    try:
        got = _ask(arm, PROMPT)
    finally:
        arm.stop()

    _assert_engaged(arm, hostile)

    assert got["text"] == base["text"], (
        f"the answer moved with the draft restricted to {len(hostile)} tokens of another subject: "
        f"{got['text']!r} vs {base['text']!r}")
    assert got["draft_n"] > 0, (
        f"the draft stopped drafting rather than drafting and losing, so the arm did not run as intended: {got}")
    assert got["draft_n_accepted"] == 0, (
        f"a draft whose proposals cannot be tokens of the reply had {got['draft_n_accepted']} of "
        f"{got['draft_n']} accepted, so the shortlist is not what the draft is scoring")


def test_a_shortlist_the_vocabulary_refuses_stops_the_server(tmp_path):
    """A shortlist file that cannot be read, and one whose ids are outside the model, are both refused at launch
    rather than quietly answered with the full head.

    Silence here would be the worst failure: the flag exists to be measured, and a server that ignores it reports
    a speedup it never got.
    """
    model = _small_test_model()
    if model is None:
        pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache; run the suite once without "
                    "LLAMA_TESTS_SKIP_LOAD_ALL")

    missing = _mk(tmp_path, model, spec_draft_vocab=os.path.join(str(tmp_path), "not-here.txt"))
    with pytest.raises((RuntimeError, TimeoutError)):
        missing.start(timeout_seconds=120)
    try:
        assert "draft vocab file" in open(missing.log_path).read(), (
            "the server died for some other reason than the unreadable shortlist file; see " + missing.log_path)
    finally:
        missing.stop()

    # 1e8 is past the vocabulary of every model this suite carries, so it is refused whichever one answers
    far = _write_ids(tmp_path, "far.txt", [100000000])
    out_of_range = _mk(tmp_path, model, spec_draft_vocab=far)
    with pytest.raises((RuntimeError, TimeoutError)):
        out_of_range.start(timeout_seconds=300)
    try:
        log = open(out_of_range.log_path).read()
        assert "the vocabulary has" in log, (
            "an id past the end of the vocabulary did not reach the refusal that names the vocabulary; see "
            + out_of_range.log_path)
    finally:
        out_of_range.stop()
