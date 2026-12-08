from utils import *

import pytest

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
                extra: dict | None = None) -> dict:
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


def test_a_tools_request_without_a_tool_call_is_decided_on_the_device(tmp_path):
    """A request with tools carries a lazy tool grammar for the whole reply, and until that grammar sees its
    trigger it masks nothing - the device chain is the chain the host would run. The request-wide veto sends
    every round of agent traffic to the host; with --spec-device-round-lazy the rounds go to the device and the
    answer does not move."""
    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _chat(reference, TURN_1, {"tools": TOOLS})
    finally:
        reference.stop()

    base_msg = base["choices"][0]["message"]
    assert not base_msg.get("tool_calls"), \
        f"the fixture answers this prompt with a tool call; pick one it answers in prose: {base_msg}"
    assert base["timings"]["draft_n"] > 0, f"no draft was produced: {base['timings']}"

    server = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _chat(server, TURN_1, {"tools": TOOLS})
        after = _round_counters(server)

        assert got["choices"][0]["message"]["content"] == base_msg["content"], (
            f"the lazy device round moved the answer: {got['choices'][0]['message']!r} vs {base_msg!r}")
        assert after["device"] - before["device"] > 0, (
            "a tools reply whose grammar never saw its trigger was not decided on the device, so the lazy rule "
            f"buys agent traffic nothing: {before} -> {after}")
    finally:
        server.stop()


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

    server = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _chat(server, prompt, {"tools": TOOLS, "tool_choice": "required"})
        after = _round_counters(server)

        assert got["choices"][0]["message"] == base_msg, (
            f"the lazy device round moved a forced tool call: {got['choices'][0]['message']!r} vs {base_msg!r}")
        assert after["device"] - before["device"] == 0, (
            "a required tool call was decided on the device although its grammar constrains the first token: "
            f"{before} -> {after}")
    finally:
        server.stop()


def test_a_forcing_reasoning_budget_answers_like_the_host_path(tmp_path):
    """A reasoning budget masks only while it forces. With a small budget the device may decide the rounds up to
    the forcing point; from the first forced token the host path carries the forced end sequence. The whole
    reply must be what the reference server produced."""
    extra = {"reasoning_budget_tokens": 4}
    prompt = "Think carefully, then name three things a lighthouse needs to keep working through a winter storm."

    reference = _mk(tmp_path)
    reference.start(timeout_seconds=300)
    try:
        base = _chat(reference, prompt, extra)
    finally:
        reference.stop()

    server = _mk(tmp_path, spec_device_round=True, spec_device_round_lazy=True)
    server.start(timeout_seconds=300)
    try:
        before = _round_counters(server)
        got = _chat(server, prompt, extra)
        after = _round_counters(server)

        assert got["choices"][0]["message"] == base["choices"][0]["message"], (
            f"the lazy device round moved a budgeted reply: {got['choices'][0]['message']!r} "
            f"vs {base['choices'][0]['message']!r}")
        decided = after["device"] - before["device"]
        fell_back = after["fallback"] - before["fallback"]
        assert decided + fell_back > 0, f"no round was recorded for the budgeted request: {before} -> {after}"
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
