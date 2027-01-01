from utils import *

import pytest

import glob
import json
import os
import threading

# --spec-device-round takes the round's verdict off the host: the target's own picks are read back as ints instead
# of a vocab of logits per verify row, every row, every round. Nothing about the answer is allowed to move - same
# tokens, same order, same logprob values - because the device ran the same chain the host would have.
#
# Equality against a server with neither flag is the whole of it, and it is not enough by itself: a silent fallback
# passes equality just as well as the device path does (this flag's first version did exactly that, and the two
# arms' memcpy counts being identical is what gave it away). So the counter test at the bottom reads
# spec_rounds_device_total, and the grammar case asserts the other half - that a request the device must decline is
# declined, not answered from a mask the chain never saw.

PROMPT = ("The history of the lighthouse keepers on the northern coast begins with a storm, "
          "and every account of it starts with the same mistake")

TURN_1 = "Name three things a lighthouse needs to keep working through a winter storm."
TURN_2 = "Now say which of those three matters most, and why, in one sentence."

# a prompt that keeps generating under a grammar: with a grammar set this fixture ends the history prompt after
# one token, and a reply that short cannot carry a trigger or a round
LIST_PROMPT = ("Lighthouse keepers of the northern coast kept a log. Three things a lighthouse needs to keep "
               "working through a winter storm are:\n1.")

N_PREDICT = 32


def _mk(tmp_path, **flags) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 4        # three concurrent seats, plus one for the fresh-prefill comparison
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.seed = 42
    sp.kv_unified = True
    sp.no_mmproj = True   # one text model; its projector is not what is under test
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    # the depth is pinned, not left to the picker: on this model an unpinned round drafts one token and the reject
    # path the verdict decides is never walked far enough to tell a wrong answer from a right one
    sp.spec_draft_n_min = 4
    sp.server_metrics = True
    sp.slot_save_path = str(tmp_path)
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}   # CPU only: this is an equivalence test, not a speed test
    for name, value in flags.items():
        setattr(sp, name, value)
    return sp


def _completion(sp, prompt: str, n_predict: int = N_PREDICT, id_slot: int | None = None,
                extra: dict | None = None, ignore_eos: bool = True) -> dict:
    data = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": ignore_eos,
        "cache_prompt": True,
        "return_tokens": True,
    }
    if id_slot is not None:
        data["id_slot"] = id_slot
    if extra:
        data.update(extra)

    res = sp.make_request("POST", "/completion", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def _metrics(sp) -> dict:
    res = sp.make_request("GET", "/metrics", timeout=60)
    assert res.status_code == 200, res.body
    out = {}
    for line in res.body.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, _, value = line.partition(" ")
        if name.startswith("llamacpp:"):
            name = name[len("llamacpp:"):]
        try:
            out[name.split("{", 1)[0]] = float(value)
        except ValueError:
            pass
    return out


def _round_counters(sp) -> dict:
    # the two counters and nothing else: an assertion that prints the whole /metrics body hides the line that failed
    m = _metrics(sp)
    return {"device": m.get("spec_rounds_device_total", 0.0),
            "fallback": m.get("spec_rounds_fallback_total", 0.0)}


def _draft_was_used(body: dict):
    # equality against an arm that never drafted would prove nothing about the round, so pin that the draft ran -
    # and that at least one draft position was rejected. A round whose draft is accepted in full never reaches the
    # compare that this flag moves, and an arm that never reaches it passes for a verdict that hands out draft
    # tokens the target disagreed with.
    t = body["timings"]
    assert t["draft_n"] > 0, f"no draft was produced, the round under test never happened: {t}"
    assert t["draft_n"] > t["draft_n_accepted"], (
        f"every draft token was accepted ({t['draft_n']}/{t['draft_n_accepted']}), so the reject path the verdict "
        "decides was never taken: the depth or the prompt has to make the draft guess wrong somewhere")


VARIANTS = [
    pytest.param({"spec_device_round": True}, id="device-round"),
    pytest.param({"spec_cost_depth": 4}, id="cost-depth"),
    pytest.param({"spec_device_round": True, "spec_cost_depth": 4}, id="both"),
]


@pytest.mark.parametrize("flags", VARIANTS)
def test_greedy_tokens_match_a_server_with_neither_flag(tmp_path, flags):
    """one seat, greedy: the token ids come out byte for byte the same as without the flags."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, PROMPT, id_slot=0)
        _draft_was_used(base)
    finally:
        reference.stop()

    server = _mk(tmp_path, **flags)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _completion(server, PROMPT, id_slot=0)
        after = _round_counters(server)
        _draft_was_used(got)

        assert got["tokens"] == base["tokens"], (
            f"{list(flags)} moved the greedy stream: {got['tokens'][:12]} vs {base['tokens'][:12]}")
        assert got["content"] == base["content"]

        if flags.get("spec_device_round"):
            # and the arm that carries the flag has to actually be answered by the device, or the equality above is
            # a comparison of two host paths
            assert after["device"] - before["device"] > 0, (
                f"the greedy round was not decided on the device: {before} -> {after}")
    finally:
        server.stop()


@pytest.mark.parametrize("flags", VARIANTS)
def test_n_probs_match_a_server_with_neither_flag(tmp_path, flags):
    """n_probs is the pre-sampling distribution, which the device path does not hand the host: the round must
    decline those requests (or answer them exactly), never report a probability it did not compute."""
    request = {"n_probs": 4}

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, PROMPT, n_predict=16, id_slot=0, extra=request)
    finally:
        reference.stop()

    server = _mk(tmp_path, **flags)
    server.start(timeout_seconds=300)
    try:
        got = _completion(server, PROMPT, n_predict=16, id_slot=0, extra=request)

        assert [t["id"] for t in got["completion_probabilities"]] == \
               [t["id"] for t in base["completion_probabilities"]], "n_probs moved the token stream"

        for a, b in zip(got["completion_probabilities"], base["completion_probabilities"]):
            assert abs(a["logprob"] - b["logprob"]) < 1e-4, (
                f"{list(flags)} moved the logprob of token {a['id']}: {a['logprob']} vs {b['logprob']}")
            assert [t["id"] for t in a["top_logprobs"]] == [t["id"] for t in b["top_logprobs"]]
            for ta, tb in zip(a["top_logprobs"], b["top_logprobs"]):
                assert abs(ta["logprob"] - tb["logprob"]) < 1e-4
    finally:
        server.stop()


@pytest.mark.parametrize("flags", VARIANTS)
def test_three_concurrent_seats_match_a_server_with_neither_flag(tmp_path, flags):
    """the verdict is per row and rows from several seats share one batch, which is where an off-by-one in the row
    index would show up: three seats on the same prompt must each get what one seat got."""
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

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = three(reference)
    finally:
        reference.stop()

    assert len(set(map(tuple, base.values()))) == 1, f"the reference seats did not agree with each other: {base}"

    server = _mk(tmp_path, **flags)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = three(server)
        after = _round_counters(server)
        assert got == base, f"{list(flags)} moved a concurrent seat: {got} vs {base}"
        if flags.get("spec_device_round"):
            assert after["device"] - before["device"] > 0, (
                f"the concurrent rounds were not decided on the device: {before} -> {after}")
    finally:
        server.stop()


@pytest.mark.parametrize("flags", VARIANTS)
def test_a_second_turn_from_a_slot_restore_continues_like_the_same_seat_in_memory(tmp_path, flags):
    """A conversation saved by one process and read back by the next continues where the same seat that never left
    memory continues. The comparison is made from the token ids the seat produced, not from a re-tokenised copy of
    the transcript - prompt tokens plus reply tokens are not the same sequence as the text run together, and a test
    built on that difference fails for reasons that have nothing to do with the flag.

    The round's verdict reads its rows by index, and a restored seat's rows are laid out by the restore, so this is
    where a stale row index would answer the wrong seat."""
    TURN_2_SUFFIX = f"\n\nuser\n{TURN_2}\n\nassistant\n"

    def run(server_flags, tag):
        writer = _mk(tmp_path, **server_flags)
        writer.log_path = str(tmp_path / f"writer-{tag}.log")
        writer.start(timeout_seconds=300)
        try:
            first = _completion(writer, TURN_1, n_predict=24, id_slot=0)

            saved = writer.make_request("POST", "/slots/0?action=save", data={"filename": f"{tag}.bin"}, timeout=300)
            assert saved.status_code == 200, saved.body
            assert saved.body["n_saved"] > 0, f"nothing was saved: {saved.body}"

            # the ground truth: the same seat, still in memory, taking turn 2
            kept = _completion(writer, TURN_2_SUFFIX, n_predict=24, id_slot=0)
        finally:
            writer.stop()

        reader = _mk(tmp_path, **server_flags)
        reader.log_path = str(tmp_path / f"reader-{tag}.log")
        reader.start(timeout_seconds=300)
        try:
            restored = reader.make_request("POST", "/slots/0?action=restore",
                                           data={"filename": f"{tag}.bin"}, timeout=300)
            assert restored.status_code == 200, restored.body
            assert restored.body["n_restored"] > 0, f"nothing was restored: {restored.body}"

            # the same seat in a new process: only the new turn goes in, the state comes from the file
            from_file = _completion(reader, TURN_2_SUFFIX, n_predict=24, id_slot=0)
            return first["tokens"], kept["tokens"], from_file["tokens"]
        finally:
            reader.stop()

    base_1, base_kept, base_file = run({}, "base")
    got_1, got_kept, got_file = run(flags, "flags")

    assert got_1 == base_1, f"{list(flags)} moved turn 1: {got_1[:12]} vs {base_1[:12]}"
    assert got_kept == base_kept, f"{list(flags)} moved turn 2 on a seat that never left memory"
    assert base_file == base_kept, (
        f"the reference itself does not restore a seat that continues the same way ("
        f"{base_file[:12]} vs {base_kept[:12]}")
    assert got_file == got_kept, (
        f"{list(flags)}: a restored seat continues differently from the same seat in memory "
        f"({got_file[:12]} vs {got_kept[:12]})")
    assert got_file == base_file, f"{list(flags)} moved a restored seat"


@pytest.mark.parametrize("flags", VARIANTS)
def test_a_grammar_request_is_answered_like_the_reference_and_declined_on_the_device(tmp_path, flags):
    """A grammar masks the distribution on the host, so a device pick is not the pick this chain makes. The round
    has to say so - and the answer must be the reference's answer, which is the only way "declined" and "broken"
    can be told apart from the outside."""
    grammar = 'root ::= "lighthouse" | "storm"\n'
    # ignore_eos and a grammar are refused together (the server rejects the request), so this case runs without it
    request = {"grammar": grammar, "ignore_eos": False}

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, "Pick one word:", n_predict=8, id_slot=0, extra=request)
    finally:
        reference.stop()

    server = _mk(tmp_path, **flags)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _completion(server, "Pick one word:", n_predict=8, id_slot=0, extra=request)
        after = _round_counters(server)

        assert got["content"] == base["content"], f"{list(flags)} moved a grammared request: {got['content']!r}"
        assert got["tokens"] == base["tokens"]

        if flags.get("spec_device_round"):
            declined = after["fallback"] - before["fallback"]
            assert declined > 0, (
                "a grammared round was not recorded as declined, so the gate that keeps a mask off the device is "
                f"not the one the verdict uses: {before} -> {after}")
    finally:
        server.stop()


# a permissive grammar: once it is triggered it allows every byte the model was going to write, so a fired
# grammar moves no text and the only thing the counters can be reading is the mask decision
LAZY_GBNF = 'root ::= [\\x00-\\uFFFF]*\n'

# a trigger no reply can reach: the lazy grammar compares the text it has buffered against the pattern, and these
# characters never appear in this fixture's output, so the grammar stays awaiting for the whole reply
NEVER_TRIGGER = [{"type": 2, "value": "ZQXJQZX"}]


def _lazy_grammar(triggers):
    return {"grammar": LAZY_GBNF, "grammar_lazy": True, "grammar_triggers": triggers}


def _fallback_split(sp) -> dict:
    # why the rounds that asked for the device were declined: a grammar mask, a forcing budget, or no picks at all
    m = _metrics(sp)
    return {"grammar": m.get("spec_rounds_fallback_grammar_total", 0.0),
            "budget":  m.get("spec_rounds_fallback_budget_total", 0.0),
            "other":   m.get("spec_rounds_fallback_other_total", 0.0)}


TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "the city name"}},
            "required": ["city"],
        },
    },
}]


def _chat(sp, content: str, extra: dict | None = None) -> dict:
    data = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 42,
    }
    if extra:
        data.update(extra)

    res = sp.make_request("POST", "/v1/chat/completions", data=data, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def test_a_lazy_grammar_that_never_fires_is_decided_on_the_device(tmp_path):
    """A lazy grammar awaiting its trigger masks nothing, so the chain the device runs is the chain the host
    would run and the round can be decided there. Today's flag refuses the device for every request that carries
    a grammar at all; this is the round that refusal costs, measured on the one request shape where the answer
    cannot move."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, LIST_PROMPT, extra=_lazy_grammar(NEVER_TRIGGER), ignore_eos=False)
    finally:
        reference.stop()

    assert base["timings"]["draft_n"] > 0, f"no draft was produced, the round under test never happened: {base['timings']}"

    strict = _mk(tmp_path, spec_device_round=True)
    strict.start(timeout_seconds=300)
    try:
        before = _round_counters(strict)
        split_before = _fallback_split(strict)
        got = _completion(strict, LIST_PROMPT, extra=_lazy_grammar(NEVER_TRIGGER), ignore_eos=False)
        after = _round_counters(strict)
        split_after = _fallback_split(strict)
    finally:
        strict.stop()

    assert got["content"] == base["content"], "--spec-device-round alone moved the answer"
    assert after["device"] - before["device"] == 0, (
        f"--spec-device-round alone decided a grammared round on the device, so this test does not measure the "
        f"lazy rule: {before} -> {after}")
    assert after["fallback"] - before["fallback"] > 0, (
        f"--spec-device-round alone did not fall back on a request that carries a grammar: {before} -> {after}")
    assert (split_after["grammar"] - split_before["grammar"]
            == after["fallback"] - before["fallback"]), (
        f"the fallbacks of a grammared round were not counted as the grammar's: {split_before} -> {split_after}")

    lazy = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    lazy.start(timeout_seconds=300)
    try:
        before = _round_counters(lazy)
        split_before = _fallback_split(lazy)
        got = _completion(lazy, LIST_PROMPT, extra=_lazy_grammar(NEVER_TRIGGER), ignore_eos=False)
        after = _round_counters(lazy)
        split_after = _fallback_split(lazy)
    finally:
        lazy.stop()

    assert got["content"] == base["content"], (
        f"the lazy device round moved the answer of a lazily grammared reply: {got['content']!r} vs "
        f"{base['content']!r}")
    assert after["device"] - before["device"] > 0, (
        "a lazy grammar that never saw its trigger still sent every round to the host, so the flag buys nothing: "
        f"{before} -> {after}")
    assert after["fallback"] - before["fallback"] == 0, (
        f"a round fell back although nothing masked: {split_before} -> {split_after}")


def test_a_lazy_grammar_that_fires_mid_reply_hands_the_rest_to_the_host(tmp_path):
    """The half the flag must not get wrong: an accept that wakes the grammar ends the round on that row's
    token, the bound chain is gone before the next decode, and the rest of the reply is the host's as today.
    A token the reply itself emits mid-generation is the trigger, so the wake lands inside a round's accepts."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _completion(reference, LIST_PROMPT, extra=_lazy_grammar(NEVER_TRIGGER), ignore_eos=False)

        # the reply's own tokens are the tokenizer's answer for these positions: a word the middle of the reply
        # carries, taken as the id the sampler will accept, needs no re-tokenization guess. It has to be a token
        # the reply emits for the FIRST time there: tokens[len // 2] of a numbered list is the newline it opened
        # with, and a token trigger on that fires on the reply's first accepted token, so no round comes before it
        tokens = base.get("tokens")
        assert tokens and len(tokens) > 8, f"the reference reply has no tokens to pick a trigger from: {base}"
        tok = next((t for i, t in enumerate(tokens) if i >= len(tokens) // 2 and t not in tokens[:i]), None)
        assert tok is not None, f"the reply repeats every token of its second half: {tokens}"

        firing = _lazy_grammar([{"type": 0, "value": "mid-reply token", "token": tok}])
        base = _completion(reference, LIST_PROMPT, extra=firing, ignore_eos=False)
    finally:
        reference.stop()

    lazy = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    lazy.start(timeout_seconds=300)
    try:
        before = _round_counters(lazy)
        split_before = _fallback_split(lazy)
        got = _completion(lazy, LIST_PROMPT, extra=firing, ignore_eos=False)
        after = _round_counters(lazy)
        split_after = _fallback_split(lazy)
    finally:
        lazy.stop()

    assert got["content"] == base["content"], (
        f"a round that woke its grammar mid-reply moved the answer: {got['content']!r} vs {base['content']!r}")
    assert after["device"] - before["device"] > 0, (
        f"no round before the trigger was decided on the device: {before} -> {after}")
    assert split_after["grammar"] - split_before["grammar"] > 0, (
        "the rounds after the trigger was accepted did not fall back to the host, so the mask was not allowed to "
        f"bite: {split_before} -> {split_after}")


def test_a_forced_tool_call_parses_like_the_host_path(tmp_path):
    """tool_choice=required constrains the reply from the first token - the grammar is not awaiting a trigger -
    so the lazy rule must keep the veto for it, and the parsed call must be the host path's answer."""
    prompt = "What is the weather in Paris right now? Use the weather tool."

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _chat(reference, prompt, {"tools": TOOLS, "tool_choice": "required"})
    finally:
        reference.stop()

    base_msg = base["choices"][0]["message"]
    assert base_msg.get("tool_calls"), f"the forced call did not parse on the reference either: {base_msg}"

    # the call's id is minted per request, so what has to match is the parsed call itself
    def calls(msg):
        return [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []]

    server = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _chat(server, prompt, {"tools": TOOLS, "tool_choice": "required"})
        after = _round_counters(server)

        assert calls(got["choices"][0]["message"]) == calls(base_msg), (
            f"the lazy device round moved a forced tool call: {calls(got['choices'][0]['message'])} vs {calls(base_msg)}")
        assert after["device"] - before["device"] == 0, (
            "a required tool call was decided on the device although its grammar constrains the first token: "
            f"{before} -> {after}")
    finally:
        server.stop()


def test_darwins_chain_is_decided_on_the_device_and_never_falls_back(tmp_path):
    """The production sampler set (darwin@1: temp 1.0, top_p 0.95, top_k 20, min_p 0, adaptive depth) has no
    grammar and no reasoning budget, so every round of it should be decided by the device's own picks. This is the
    canary's assertion: the flag being on is worth nothing if the counter says the rounds went to the host."""
    server = _mk(tmp_path, spec_device_round=True, spec_adaptive_n_max=True)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        drafted = accepted = 0

        for prompt in (PROMPT, TURN_1, "Write a short paragraph about the colour of the sea at dusk."):
            body = _completion(server, prompt, n_predict=32, extra={
                "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            })
            assert body["timings"]["draft_n"] > 0, f"no draft was produced: {body['timings']}"
            drafted += body["timings"]["draft_n"]
            accepted += body["timings"]["draft_n_accepted"]

        after = _round_counters(server)
        decided = after["device"] - before["device"]
        fell_back = after["fallback"] - before["fallback"]

        assert drafted > accepted, (
            f"nothing was ever rejected across the three requests ({drafted} drafted, {accepted} accepted), so "
            "these rounds do not exercise the verdict")
        assert decided > 0, (
            f"the device verdict decided no round at darwin's sampler set, so the flag buys nothing for this "
            f"chain: {before} -> {after}")
        assert fell_back == 0, (
            f"{fell_back:g} of {decided + fell_back:g} rounds at darwin's sampler set fell back to the host: "
            f"{before} -> {after}")
    finally:
        server.stop()


# the budget counts GENERATED tokens only (common/sampling.cpp:513 feeds the rbudget sampler only when
# is_generated), so the start tag has to be something the reply itself emits - it is the reference reply's first
# token, detokenized; the message makes the forcing window several tokens wide, or a round would have to land on
# the single forced token to be declined at all
BUDGET_MSG = "In summary, the answer is the following."

# 2 tokens of counting, then the forced message and the end tag; the tags are filled in from the reference reply
BUDGET_ASK = {
    "reasoning_budget_tokens": 2,
    "reasoning_budget_message": BUDGET_MSG,
}


def _detok(sp, ids: list) -> str:
    res = sp.make_request("POST", "/detokenize", data={"tokens": ids}, timeout=60)
    assert res.status_code == 200, res.body
    return res.body["content"]


def test_a_budget_that_forces_and_ends_gives_the_round_back(tmp_path):
    """A reasoning budget masks while it forces and only while it forces. The round is bound at launch (counting
    masks nothing), declined once the budget runs out and the forced message lands, and bound again the moment
    that message is done - so the tail of the reply is decided on the device. The reply must not move: the device
    ran the chain the host would have run."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        seen = _completion(reference, PROMPT)
        tokens = seen.get("tokens")
        assert tokens and len(tokens) > 12, f"the reference reply is too short to carry rounds: {seen}"
        tag = _detok(reference, [tokens[0]])
        ask = dict(BUDGET_ASK, reasoning_budget_start_tag=tag, reasoning_budget_end_tag=tag)
        base = _completion(reference, PROMPT, extra=ask)
    finally:
        reference.stop()

    got_tokens = base.get("tokens")
    assert got_tokens and len(got_tokens) > 12, f"the budget reply is too short to carry rounds after its forcing: {base}"

    lazy = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    lazy.start(timeout_seconds=300)
    try:
        before = _round_counters(lazy)
        split_before = _fallback_split(lazy)
        got = _completion(lazy, PROMPT, extra=ask)
        after = _round_counters(lazy)
        split_after = _fallback_split(lazy)
    finally:
        lazy.stop()

    assert got.get("tokens") == got_tokens, (
        f"a round that resumed after the budget finished moved the answer: {got.get('tokens')} vs {got_tokens}")
    assert split_after["budget"] - split_before["budget"] > 0, (
        "no round was declined while the budget forced, so the forcing phase never landed inside a round: "
        f"{split_before} -> {split_after}")
    assert after["device"] - before["device"] > 0, (
        "the round never came back after the forcing ended: the tail of the reply was decided on the host: "
        f"{before} -> {after}")


# the canary's traffic in miniature: three real opencode conversations, cut before an assistant turn, replayed with
# their tool-call history and a tools array - so every request carries a tool grammar, which is the arm the two
# flags exist for and the one no test in this file covered (the rest send raw prompts, and a raw prompt carries no
# grammar to decline a round over)
AGENT_FIXTURE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "agent_conversations.json"))

# ~95M Qwen3.5 with an MTP head: the preset the rest of this file runs, cached by the suite
SMALL_TEST_REPO = "models--ggml-org-dev--small-test"

AGENT_N_PREDICT = 96


def _small_test_model() -> str | None:
    """the suite's cached copy of the preset, or None. With --offline an uncached --hf-repo is a server that dies
    at load, which reads as a regression when it is the box."""
    cache = os.environ.get("LLAMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp")
    hits = sorted(glob.glob(os.path.join(cache, SMALL_TEST_REPO, "snapshots", "*", "*.gguf")))
    return hits[0] if hits else None


def _agent_ask(sp, fixture: dict, conversation: list) -> dict | None:
    # this model's template raises when the body carries a system role - it scans back for a user query and
    # finds none - so the system content rides in the first user turn. The tools and the tool results, which is
    # the shape under test, are untouched. None means the template refused this conversation's shape.
    messages = [dict(m) for m in conversation]
    messages[0] = {"role": "user", "content": fixture["system"].rstrip() + "\n\n" + messages[0]["content"]}
    data = {
        "messages": messages,
        "tools": fixture["tools"],
        "tool_choice": "auto",
        "max_tokens": AGENT_N_PREDICT,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
    }
    res = sp.make_request("POST", "/v1/chat/completions", data=data, timeout=600)
    if res.status_code != 200 and "No user query found" in json.dumps(res.body):
        return None
    assert res.status_code == 200, res.body
    msg = res.body["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []],
        "timings": res.body["timings"],
    }


def test_a_tools_request_answers_the_same_with_the_verdict_on_the_device(tmp_path):
    """A tools request under --tool-grammar-lazy, greedy, one seat: the reply is the same whether the verdict came
    from the device's picks or from the host's chain.

    Both arms carry the lazy grammar, so the only difference between them is who samples. A strict grammar in the
    reference would mask from token 1 where the arm under test masks from its trigger, and a different reply would
    then be a question about the grammar rather than about the round.
    """
    model = _small_test_model()
    if model is None:
        pytest.skip(f"{SMALL_TEST_REPO} is not in the test cache; run the suite once without "
                    "LLAMA_TESTS_SKIP_LOAD_ALL")
    if not os.path.exists(AGENT_FIXTURE):
        pytest.skip(f"fixture missing: {AGENT_FIXTURE}")

    with open(AGENT_FIXTURE) as f:
        fixture = json.load(f)

    def mk(**flags) -> ServerProcess:
        sp = _mk(tmp_path, **flags)
        sp.model_file = model
        sp.model_hf_repo = None
        return sp

    reference = mk(tool_grammar_lazy=True)
    reference.start(timeout_seconds=300)
    try:
        base = []
        kept = []
        for i, c in enumerate(fixture["conversations"]):
            answer = _agent_ask(reference, fixture, c)
            if answer is None:
                continue
            kept.append(i)
            base.append(answer)
    finally:
        reference.stop()

    assert len(kept) >= 2, (
        f"{len(kept)} of {len(fixture['conversations'])} conversations came back from the reference arm, so an "
        "identity here would rest on one shape")
    print(f"tools request: {len(kept)} of {len(fixture['conversations'])} conversations ran ({kept})")

    device = mk(tool_grammar_lazy=True, spec_device_round=True, spec_device_round_lazy=True)
    device.start(timeout_seconds=300)
    try:
        before = _round_counters(device)
        got = [_agent_ask(device, fixture, fixture["conversations"][i]) for i in kept]
        after = _round_counters(device)
    finally:
        device.stop()

    for i, (want, have) in enumerate(zip(base, got)):
        assert have["calls"] == want["calls"], (
            f"conversation {kept[i]}: the tool calls moved with the verdict on the device: "
            f"{have['calls']} vs {want['calls']}")
        assert have["content"] == want["content"], (
            f"conversation {kept[i]}: the text moved with the verdict on the device: "
            f"{have['content']!r} vs {want['content']!r}")

    drafted = sum(x["timings"]["draft_n"] for x in got)
    assert drafted > 0, f"no round of a tools request drafted, so none of this exercised the verdict: {got}"
    decided = after["device"] - before["device"]
    assert decided > 0, (
        "every round of a tools request went to the host, so equality here says nothing about the device path: "
        f"{before} -> {after}")
