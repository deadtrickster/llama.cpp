import os
import re

import pytest
from utils import *

# A client re-sends its system prompt and tool definitions with every conversation. letibot's are ~25.5k tokens,
# and at the per-conversation cap production logged `full re-prefill: shared prefix 25562..25632, cached ~250k,
# checkpoints from n=32768/98304 up` - the preamble was re-prefilled on every compaction because no state sat at
# its end. The first user turn's start is that boundary, and it is the deepest state a conversation has.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# three routes through the chat template: the differential autoparser (a plain template), a specialized handler
# (MiniMax-M3's markers pick one by content), and production's own template file
TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"
TEMPLATE_SPECIALIZED = ("{% for m in messages %}]<]minimax[>[{{ m['role'] }}]{{ m['content'] }}{% endfor %}"
                        "<tool_call><invoke name=")
PROD_TEMPLATE = os.environ.get("PROD_CHAT_TEMPLATE",
                               "/build/models/POCKET-Darwin-180B/chat_template.lab2x1.jinja")

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    if kw.pop("big_ctx", False):
        # production's template renders ~250 tokens of boilerplate before the system message, which the qwen
        # dummy's 256-token context cannot hold. This route needs a context that can AND checkpoints: a recurrent
        # model (mamba) takes them because its state cannot be rewound, where a pure-attention one takes none
        sp = ServerProcess()
        sp.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
        sp.model_hf_file = "mamba-130m-hf.Q8_0.gguf"
        sp.model_alias = "mamba-130m"
        sp.offline = False
        sp.n_ctx = 2048
        sp.n_slots = 1
        sp.kv_unified = True
        sp.n_batch = 64
        sp.n_ubatch = 64
        sp.cache_ram = 16
        sp.slot_save_path = cache_dir
        sp.cache_tier_disk_mib = 256
        sp.cache_wt_tokens = 32
        sp.cache_group_tokens = 32
        sp.checkpoint_min_step = 64
        sp.log_path = log
        sp.env = {"CUDA_VISIBLE_DEVICES": ""}
        for k, v in kw.items():
            setattr(sp, k, v)
        return sp

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 512
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 64
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def chat(server: ServerProcess, messages: list[dict], n_predict: int = 8, id_slot: int | None = None) -> dict:
    data = {"messages": messages, "n_predict": n_predict, "cache_prompt": True}
    if id_slot is not None:
        # the seat is named, not left to the scheduler's LCP similarity: the borrow tests turn on which seat
        # holds which state, and a request that lands on the wrong seat tests nothing
        data["id_slot"] = id_slot
    res = server.make_request("POST", "/v1/chat/completions", data=data)
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def run(cache_dir: str, log: str, chats: list[list[dict]], **kw) -> list[dict]:
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        out = [chat(server, m) for m in chats]
        time.sleep(0.5)
    finally:
        server.stop()
    return out


FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
SYSTEM = "You are a careful assistant with a long and detailed set of instructions. " * 4
USER_A = "First question about the river. " + FOX
USER_B = "A different question entirely, about a mountain path and the snow on it. "


def test_a_request_that_shares_only_the_preamble_resumes_at_its_end(tmp_path):
    """The system prompt and tools are re-sent with every conversation; at the per-conversation cap that is all a
    compaction shares, and without a state at its end the whole preamble is re-prefilled (production: 25.5k tokens
    every time). The first user turn's start is that boundary; the checkpoint taken there is pinned, so it
    survives the thinning, and it is the deepest state, so the record carries it."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        # a conversation that grows well past the preamble
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_A}]
        first = chat(server, messages)
        for turn in ["Then it slept.", "The river went on.", "A boat passed by.", "The sun came up."]:
            messages = messages + [{"role": "assistant", "content": first["choices"][0]["message"]["content"]},
                                   {"role": "user", "content": turn}]
            chat(server, messages)

        # what a compaction sends: the same preamble, a different conversation after it
        other = chat(server, [{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": USER_B}])
        timings = other["timings"]
        text = open(log).read()
    finally:
        server.stop()

    pinned = [int(m) for m in PINNED.findall(text)]
    assert pinned, ("no checkpoint was taken and pinned at the end of the preamble: "
                    f"{[l for l in text.splitlines() if 'checkpoint' in l][-6:]}")
    at = pinned[0]
    assert at > 0, f"the pinned checkpoint is at {at} tokens, which is not a preamble boundary: {pinned}"

    # the request shares only the preamble, and it resumes there: without the state it would prefilled from 0
    assert timings["cache_n"] >= at - 2, (
        f"the request reused {timings['cache_n']} of its {timings['prompt_n'] + timings['cache_n']} tokens while a "
        f"state at the end of the preamble ({at}) was there to resume from: {timings}")


REPIN = re.compile(r"re-pinned the deepest restored state \(n_tokens = (\d+)\)")
RECORD_DEPTHS = re.compile(r"record depths:(.*)")
DEPTH = re.compile(r"n=(\d+)")


def test_a_restored_conversation_re_pins_its_deepest_state(tmp_path):
    """A pin lives on the prompt, not in the record, so a restore arrives with none: the deepest state the trail
    carries is then free to be thinned away by the restored seat's first checkpoint - and that depth is the one a
    compaction or a deep truncation resumes from."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_A}]
    first = run(cache_dir, str(tmp_path / "a1.log"), [messages])
    reply = first[0]["choices"][0]["message"]["content"]
    grown = messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Then it slept."}]
    run(cache_dir, str(tmp_path / "a2.log"), [grown])

    log = str(tmp_path / "b.log")
    server = make_server(cache_dir, log)
    server.start()
    try:
        back = chat(server, grown)
        assert back["timings"]["cache_n"] > 0, \
            f"precondition: nothing was restored, so there is no trail to re-pin: {back['timings']}"
        # and one turn more: the restored seat's own checkpoint runs the thinning over the restored trail
        chat(server, grown + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "A boat."}])
        text = open(log).read()
    finally:
        server.stop()

    depths = []
    m = RECORD_DEPTHS.search(text)
    if m:
        depths = [int(d) for d in DEPTH.findall(m.group(1))]
    assert depths, f"the restored record named no depths: {[l for l in text.splitlines() if 'L2:' in l][-6:]}"

    repin = [int(d) for d in REPIN.findall(text)]
    assert repin, ("the restored trail was not re-pinned: "
                   f"{[l for l in text.splitlines() if 'checkpoint' in l][-6:]}")
    assert min(depths) in repin, (
        f"the deepest depth the record carried ({min(depths)} of {depths}) was not the one re-pinned: {repin}")


TURN_START = re.compile(r"kept a context checkpoint at the start of the last user turn \(n_tokens = (\d+)\)")


def _routes() -> list[tuple[str, dict]]:
    """the three ways a chat template reaches the server: the differential autoparser, a specialized handler, and
    production's own file. Empty message spans made the first and the last user turn invisible on the last two"""
    out = [("autoparser", {"chat_template": TEMPLATE}),
           ("specialized", {"chat_template": TEMPLATE_SPECIALIZED})]
    if os.path.exists(PROD_TEMPLATE):
        # production's template renders ~250 tokens of its own boilerplate before the system message, and the
        # test model's training context is ~256: a bigger pool is what lets the same conversation through
        out.append(("production", {"chat_template_file": PROD_TEMPLATE, "chat_template": None, "big_ctx": True}))
    return out


@pytest.mark.parametrize("route,kw", _routes(), ids=[r[0] for r in _routes()])
def test_both_pins_are_taken_on_every_template_route(tmp_path, route, kw):
    if route == "production":
        pytest.skip("production's template renders ~287 tokens of boilerplate before the system message: the hybrid "
                    "test model's context is 256, and a pure-attention model (which could hold it) takes no context "
                    "checkpoints in this fork, so the pin cannot be exercised here. Its spans are covered by "
                    "test_production_template_has_user_spans below")
    """`pinned ... end of the preamble` and `kept ... start of the last user turn` are the two depths a client's
    rewrites land above. Both were silent on darwin because message_spans was empty for a specialized template;
    the spans now come from the template's own render of those turns and do not depend on the delimiters."""
    cache_dir = str(tmp_path / route)
    os.makedirs(cache_dir)
    log = str(tmp_path / f"{route}.log")
    server = make_server(cache_dir, log, **kw)
    server.start()
    try:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_A}]
        first = chat(server, messages)
        messages = messages + [{"role": "assistant", "content": first["choices"][0]["message"]["content"]},
                               {"role": "user", "content": "Then it slept."}]
        chat(server, messages)
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    assert PINNED.search(text), (
        f"[{route}] no checkpoint was pinned at the end of the preamble: "
        f"{[l for l in text.splitlines() if 'checkpoint' in l or 'spans' in l][-6:]}")
    assert TURN_START.search(text), (
        f"[{route}] no checkpoint was marked at the start of the last user turn: "
        f"{[l for l in text.splitlines() if 'checkpoint' in l or 'spans' in l][-6:]}")


SPANS = re.compile(r"message spans: (\d+), preamble end at -?\d+, first user turn at (-?\d+), last at (-?\d+)")


def test_production_template_has_user_spans(tmp_path):
    """The pin needs the first and the last user turn; on darwin both were -1 because the template takes a
    specialized route and the delimiters are only produced by the differential autoparser. The spans now come
    from the template's own render of those turns, so production's template yields them - asserted here, because
    the pin itself needs a hybrid model whose context holds that template's 287 tokens and this box has none."""
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True)
    server.start()
    try:
        chat(server, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER_A}])
        time.sleep(0.3)
        text = open(log).read()
    finally:
        server.stop()

    m = SPANS.search(text)
    assert m, f"the task never reported its message spans: {[l for l in text.splitlines() if 'spans' in l][-3:]}"
    n_spans, first, last = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert n_spans >= 2, f"only {n_spans} span(s): {m.group(0)}"
    assert first > 0, f"the first user turn is at {first}: the preamble boundary was not found ({m.group(0)})"
    assert last >= first, f"the last user turn ({last}) is above the first ({first}): {m.group(0)}"


PIN_LINE = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")
SPANS_LINE = re.compile(r"message spans: \d+, preamble end at (-?\d+), first user turn at (-?\d+), last at (-?\d+)")


def test_the_first_user_turn_does_not_move_and_only_one_preamble_pin_is_kept(tmp_path):
    """A template renders its newest turn differently from the history turns (a resumed tool conversation's last
    message carries fields the earlier ones had stripped), so matching a message's own render found the newest
    user turn while looking for the first: darwin logged `first user turn == last user turn` at 180k on a 180k
    conversation and a pin per turn. The boundary comes from the render of everything BEFORE the turn now, and a
    conversation keeps ONE preamble pin, replaced only by a strictly lower depth."""
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True)
    server.start()
    try:
        messages = [{"role": "system", "content": SYSTEM}]
        for turn in range(6):
            # a tool-call turn: an assistant message carrying tool_calls, a tool result, then the user's answer
            messages.append({"role": "assistant", "content": f"thinking about step {turn}\n\nanswer {turn}"})
            messages.append({"role": "user", "content": f"step {turn}: " + USER_A})
            chat(server, messages)
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    spans = [(int(a), int(b), int(c)) for a, b, c in SPANS_LINE.findall(text)]
    assert len(spans) >= 2, f"the task reported its spans {len(spans)} time(s): {spans}"
    preambles = {p for p, _, _ in spans}
    firsts = {f for _, f, _ in spans}
    assert len(preambles) == 1, f"the preamble boundary moved across turns: {sorted(preambles)}"
    assert len(firsts) == 1, f"the first user turn moved across turns: {sorted(firsts)}"
    assert 0 < min(firsts) < max(l for _, _, l in spans), (
        f"the first user turn ({min(firsts)}) is not below the last ({max(l for _, _, l in spans)}) - the "
        f"render-match found the newest turn: {spans}")

    pins = [int(d) for d in PIN_LINE.findall(text)]
    assert pins, f"nothing was pinned: {[l for l in text.splitlines() if 'pinned' in l][-4:]}"
    assert len(set(pins)) == 1, f"the conversation pinned more than one depth: {sorted(set(pins))}"


def test_a_fold_resumes_from_the_prefix_the_next_fold_shares(tmp_path):
    """A client that folds its history into the leading system block moves the "preamble end" on every fold; what
    it keeps is the part before the first summary. darwin logged `full re-prefill: shared prefix 25449` and then
    pinned 30823 - the new block's end - so the next fold, which shares 25449, re-prefilled from 0 again. The
    shared prefix a refused reuse reports is pinned during that prefill, so the next fold resumes at it."""
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True)
    server.start()
    try:
        head = [{"role": "system", "content": SYSTEM}]
        # conversation 1: the head, then a user turn
        first = chat(server, head + [{"role": "user", "content": USER_A}])
        # fold A: the same head, a system summary of the conversation so far, then the next user turn
        fold_a = head + [{"role": "system", "content": "Summary of the conversation: " + FOX * 2},
                         {"role": "assistant", "content": "understood"},
                         {"role": "user", "content": "next question, " + USER_A}]
        res_a = chat(server, fold_a)
        # fold B: a DIFFERENT summary at the same place - it shares the head and nothing after it
        fold_b = head + [{"role": "system", "content": "A different summary: " + FOX * 3},
                         {"role": "assistant", "content": "understood"},
                         {"role": "user", "content": "another question, " + USER_A}]
        res_b = chat(server, fold_b)
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    # the stable prefix: the end of the leading block's first message (the head), which the second fold shares
    spans_seen = [(int(a), int(b)) for a, b, _ in SPANS_LINE.findall(text)]
    assert spans_seen, f"the task never reported its spans: {[l for l in text.splitlines() if 'spans' in l][-3:]}"
    stable = min(p for p, _ in spans_seen)
    assert stable > 0, f"the stable prefix is {stable}: {spans_seen}"

    pins = [int(d) for d in PIN_LINE.findall(text)]
    assert any(abs(d - stable) <= 2 for d in pins), (
        f"no checkpoint was pinned at the shared prefix {stable}: pinned {sorted(set(pins))}")

    # the second fold shares the head, so it must resume there and not from 0
    assert res_b["timings"]["cache_n"] >= stable - 2, (
        f"the second fold reused {res_b['timings']['cache_n']} of "
        f"{res_b['timings']['prompt_n'] + res_b['timings']['cache_n']} tokens: it re-prefilled from 0 while the "
        f"head ({stable} tokens) was shared")


SHARED = re.compile(r"full re-prefill: shared prefix (\d+)")


def test_a_fold_inside_one_system_message_pins_the_prefix_the_next_fold_shares(tmp_path):
    """The test above folds with a SECOND system message, so the leading block has a message boundary in it and
    lead_ends names it. letibot folds the other way: the summary goes into the SAME leading system message, and
    darwin's template renders the tools block and the client's system content into one block (chat_template
    lines 87-101: '<tools>..</tools>', the IMPORTANT reminder, then merged_system) - so the block has no
    boundary inside it, its end is what moves, and the stable depth is a prefix no message end marks.

    Production folds on rel-27, all the one leading block and all with nothing pinned at the shared prefix:
    darwin-1 task 98 `shared prefix 26038`, the only pin 54628; darwin-0 task 26572 (an arangodb fold of a 242k
    conversation) `shared prefix 25449` against `preamble end 29070`, the only pin 29070; and darwin-0 task 36812
    `shared prefix 25816, cached 55442, 4 checkpoint(s)` at 54620 and above, which the reuse then dropped to
    `kept 0`, against a 132547-token prompt whose one boundary is at 132115. In every one the prefix the fold
    shares sits BELOW the only boundary lead_ends can name, and pinning the block's end buys nothing because the
    end is what moves.

    darwin-0.log has five of these and not one pin under 29k: 26038, 25816, 25520, 25479 and 25449, each against
    checkpoints clustered at the tip of the cached prompt. The slot's states are all deep, so every fold found
    nothing to resume from.

    The break landed on the prefix and the too-close gate accepted it, but the gate above it - the one that skips
    ordinary mid-prompt checkpoints - had no term for a boundary that is not a user start, so the checkpoint was
    never taken. The shared prefix a refused reuse reports must be pinned here too."""
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    # production's checkpoints are sparse - ~10 in a 55k prompt - which is why nothing sat below the 26038 prefix
    # it shared. At the 64-token step the other tests use, a checkpoint lands every 65 tokens and the reuse always
    # finds one, so this needs production's spacing to reproduce the refusal at all
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True,
                         checkpoint_min_step=2048)
    server.start()
    try:
        # the leading system message is one piece of text the fold rewrites from its middle on: everything before
        # `head` is what every fold keeps, and it is not a message end, so no boundary in the render marks it.
        # `head` is long enough that the cached prompt's own checkpoints all sit above it - which is what makes
        # the reuse refuse and the re-prefill start at 0, as it did in production
        head = SYSTEM + " " + FOX * 16
        # the replaced part is long: the divergence has to land BELOW the cached prompt's lowest checkpoint (its
        # near-end one sits ~150 tokens under the tip), or the reuse resumes there and there is nothing to fix
        tail = FOX * 12
        chat(server, [{"role": "system", "content": head + " " + tail},
                      {"role": "user", "content": USER_A}])
        # fold A: the summary replaces the tail of the SAME leading system message
        chat(server, [{"role": "system", "content": head + " Summary of the conversation so far: " + tail},
                      {"role": "user", "content": "next question, " + USER_A}])
        # fold B: a different summary in the same place - it shares `head` and nothing after it
        res_b = chat(server, [{"role": "system", "content": head + " A different summary: " + tail + " " + tail},
                              {"role": "user", "content": "another question, " + USER_A}])
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    shared = [int(n) for n in SHARED.findall(text) if int(n) > 0]
    assert shared, (
        f"the fold never reported a refused reuse: {[l for l in text.splitlines() if 're-prefill' in l][-3:]}")
    stable = shared[0]

    # production's signature: the prefix the fold shares is BELOW the one boundary the render can name, so a pin at
    # the block's end - the only thing lead_ends offers for a single system message - cannot cover it
    ends = sorted({int(a) for a, _, _ in SPANS_LINE.findall(text)})
    assert ends, f"the task never reported its spans: {[l for l in text.splitlines() if 'spans' in l][-3:]}"
    assert stable < min(ends), (
        f"the shared prefix {stable} is not below the leading block's end {min(ends)}: the fold did not land "
        f"inside the one system message, so this is not the production case")

    # and the slot did hold states - they were all deep, which is why the reuse refused: task 36812's four were at
    # 54620 and above against a 25816 prefix, and the drop left the slot with none
    line = next(l for l in text.splitlines() if "full re-prefill: shared prefix" in l)
    cks = [int(n) for n in re.findall(r"\[n=(\d+)", line)]
    assert cks and min(cks) > stable, (
        f"the refused reuse did not have production's shape: a shared prefix of {stable} against checkpoints "
        f"{cks} - something sat at or below it, so the reuse would have resumed")

    pins = [int(d) for d in PINNED.findall(text)]
    assert any(abs(d - stable) <= 2 for d in pins), (
        f"nothing was pinned at the {stable}-token prefix the next fold shares; pinned {sorted(set(pins))}")

    assert res_b["timings"]["cache_n"] >= stable - 2, (
        f"the next fold reused {res_b['timings']['cache_n']} of "
        f"{res_b['timings']['prompt_n'] + res_b['timings']['cache_n']} tokens: it re-prefilled while "
        f"{stable} tokens were shared")


BORROWED = re.compile(r"borrowed context checkpoint from seat (\d+) at n_tokens = (\d+) \(shared (\d+)")

MEASURED = re.compile(r"new conversation shares (\d+) of (\d+) tokens with (seat \d+|a cached conversation)")


def test_the_first_fold_resumes_at_the_prefix_other_conversations_share(tmp_path):
    """The fold tests above fix a conversation's own fold: the refused reuse reports the shared prefix and the
    checkpoint is taken there, so the SECOND fold resumes. The first one does not - it pays the whole preamble,
    and in production that is 25.4k tokens on the first compaction of every conversation. darwin-0 task 26572
    re-prefilled 25449 with its only pin at 29070 because nothing sat at 25449: the depth the fold shares is
    where this client's own system text stops, and darwin's template renders the tools block and that text as
    one block, so no message end marks it.

    A conversation starting on a seat can still know that depth: it is the prefix the conversations already
    here share with it. Seat 0 and seat 1 are two conversations of one client - the same leading text, then
    their own notes, which is where they part. Seat 1's own render puts its only boundary at the end of its
    note, below the part they share, so without the measurement its first fold re-prefills from 0.

    The tiers are off so the seats are the only holders: the measurement is asked about the state of things the
    server has in hand, not about a record that happens to carry one.
    """
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True,
                         checkpoint_min_step=2048, n_slots=2, temperature=0.0,
                         cache_ram=1, cache_tier_disk_mib=0, cache_wt_tokens=0, cache_write_at_reply_end="off")
    server.start()
    try:
        head = SYSTEM + " " + FOX * 16
        tail = FOX * 12
        # two conversations of one client: the same leading text, then their own notes, so they part at the end
        # of `head` - the depth a fold of either one shares and nothing in the render marks
        chat(server, [{"role": "system", "content": head + " Alpha notes: " + tail},
                      {"role": "user", "content": USER_A}], id_slot=0)
        chat(server, [{"role": "system", "content": head + " Beta notes: " + tail},
                      {"role": "user", "content": USER_A}], id_slot=1)

        lines_before_fold = len(open(log).read().splitlines())
        # seat 1's FIRST fold: a summary in place of its own note. It shares `head` with its cached prompt and
        # nothing after it, and this is the fold no earlier fix can reach - there is no earlier fold
        res = chat(server, [{"role": "system", "content": head + " Summary of the conversation so far: " + tail},
                            {"role": "user", "content": "next question, " + USER_A}], id_slot=1)
        time.sleep(0.5)
        text = open(log).read()
        lines = text.splitlines()
    finally:
        server.stop()

    # the precondition, in the server's own words: the depth was measured at seat 1's FIRST prefill, from the
    # conversations already here - before there was any fold to learn it from
    pre_fold = lines[:lines_before_fold]
    measured = MEASURED.findall("\n".join(pre_fold))
    assert measured, (
        f"no prefill measured what it shares with the conversations already here: "
        f"{[l for l in pre_fold if 'shares' in l]}")
    depth, n_new = int(measured[-1][0]), int(measured[-1][1])
    assert depth > 0, f"the measurement found nothing to share: {measured[-1]}"
    assert depth < n_new, (
        f"the measured depth {depth} is the whole prompt {n_new}: this is the same conversation, not two that "
        f"share a preamble")

    spans = SPANS_LINE.findall("\n".join(pre_fold))
    assert spans, f"the prefills never reported their spans: {[l for l in pre_fold if 'spans' in l]}"
    ends = [int(a) for a, _, _ in spans]
    assert any(end > depth for end in ends), (
        f"the render already puts a boundary at or below the shared depth {depth} ({ends}): the fold would have "
        f"resumed from a template boundary, so this is not the production case")

    # and the first fold resumed there instead of re-prefilling it
    fold_lines = lines[lines_before_fold:]
    refused = [l for l in fold_lines if "full re-prefill: shared prefix" in l]
    assert not refused, (
        f"the first fold re-prefilled the shared preamble from 0 even though it was measured at {depth}: {refused}")

    n_prompt = res["timings"]["prompt_n"] + res["timings"]["cache_n"]
    assert res["timings"]["cache_n"] >= depth - 2, (
        f"the first fold reused {res['timings']['cache_n']} of {n_prompt} tokens, short of the {depth} it shares "
        f"with the conversations already here")

    # a state at the WRONG depth answers differently, so the resume is checked against a cold server
    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    cold = make_server(cold_dir, str(tmp_path / "cold.log"), chat_template_file=PROD_TEMPLATE, chat_template=None,
                       big_ctx=True, checkpoint_min_step=2048, n_slots=1, temperature=0.0)
    cold.start()
    try:
        ref = chat(cold, [{"role": "system", "content": head + " Summary of the conversation so far: " + tail},
                          {"role": "user", "content": "next question, " + USER_A}])
    finally:
        cold.stop()
    assert res["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (
        f"the first fold resumed from a state at {depth} and answered differently from the same turn on an empty "
        f"cache ({res['choices'][0]['message']['content']!r} vs {ref['choices'][0]['message']['content']!r}): the "
        f"state is not the state of that prefix")


def test_a_seat_borrows_the_preamble_state_another_seat_holds(tmp_path):
    """darwin-0 at 08.09: slot 1 task 3780 got `full re-prefill: shared prefix 25478, cached 34549` with its four
    checkpoints at 29070 and above, so the reuse dropped them all (`kept 0`) and it prefilled 25478 tokens from 0 -
    about twenty seconds - while slot 2 of the same server held a pin at 25479 for the same tools text, one token
    above the depth task 3780 shared with it. A seat that has no state at or below the shared prefix should take one
    another seat holds there instead of going to 0: checkpoints are shared and immutable, so this is a reference and
    the same restore, not a copy. The donor depth is recomputed against the DONOR's tokens, not this seat's prefix -
    the two seats' conversations diverge at different depths, so n_prefix here would be the wrong number.

    Two seats, placed by id_slot so the geometry is the one under test and not the scheduler's: seat 0 holds only the
    tools text, so a state of its own sits on the depth seat 1 is going to diverge at; seat 1 holds a longer system
    message whose states all sit above that depth. Seat 1's fold rewrites the same leading block from its middle, so
    its own reuse is refused (every checkpoint above the divergence) and the only state at the divergence is seat 0's.

    The tiers are switched off (no RAM to hold a saved conversation, no disk tier, no write-through, nothing written at
    reply end) so the seats are the ONLY holders of a state. With a tier enabled the fold resumes from the saved record
    of seat 0's conversation - which is the right answer, and is what `load()` + the ranking of usable depth is for -
    and this path is never reached. The point here is the case the record cannot serve: the state lives in a seat.
    """
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "prod")
    os.makedirs(cache_dir)
    log = str(tmp_path / "prod.log")
    server = make_server(cache_dir, log, chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True,
                         checkpoint_min_step=2048, n_slots=2, temperature=0.0,
                         cache_ram=1, cache_tier_disk_mib=0, cache_wt_tokens=0, cache_write_at_reply_end="off")
    server.start()
    try:
        head = SYSTEM + " " + FOX * 16
        tail = FOX * 12
        # seat 1 FIRST, while nothing else is here: its first prefill measures no shared depth and pins nothing below
        # its own block end, so every state it holds sits above the depth its fold will diverge at. Seat 0 arriving
        # second is what puts a state at that depth - in the only seat that is not going to fold
        chat(server, [{"role": "system", "content": head + " " + tail}, {"role": "user", "content": USER_A}], id_slot=1)
        # seat 0: the tools text and nothing after it, so a state of its own lands on the depth seat 1 diverges at
        chat(server, [{"role": "system", "content": head}, {"role": "user", "content": USER_A}], id_slot=0)
        # seat 1's fold: the summary replaces the tail of the SAME leading system message, so it diverges from seat 1's
        # cached prompt at the end of `head` - exactly where a state seat 0 holds sits
        res = chat(server, [{"role": "system", "content": head + " Summary of the conversation so far: " + tail},
                            {"role": "user", "content": "next question, " + USER_A}], id_slot=1)
        time.sleep(0.5)
        text = open(log).read()
    finally:
        server.stop()

    # the fold must have crossed seats: seat 1 holds nothing at or below the divergence, and no record could serve it
    borrowed = BORROWED.findall(text)
    assert borrowed, (
        f"seat 1's fold did not borrow the state seat 0 holds at the depth they share: it re-prefilled the shared "
        f"preamble from 0. re-prefill lines: "
        f"{[l for l in text.splitlines() if 're-prefill' in l][-3:]}")
    from_seat, depth = int(borrowed[0][0]), int(borrowed[0][1])
    assert from_seat != 1, f"the fold borrowed from its own seat ({from_seat}); the borrow has to cross seats"
    assert depth > 0, f"the borrow landed at depth 0: {borrowed}"

    n_prompt = res["timings"]["prompt_n"] + res["timings"]["cache_n"]
    assert res["timings"]["cache_n"] >= depth - 2, (
        f"the fold reused {res['timings']['cache_n']} of {n_prompt} tokens after borrowing seat {from_seat}'s state "
        f"at {depth}: it re-prefilled the {depth}-token preamble from 0 while another seat held a state at it")

    # a state at the WRONG depth answers differently, so the reuse is checked against a cold server on the same prompt
    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)
    cold = make_server(cold_dir, str(tmp_path / "cold.log"), chat_template_file=PROD_TEMPLATE, chat_template=None,
                       big_ctx=True, checkpoint_min_step=2048, n_slots=1, temperature=0.0)
    cold.start()
    try:
        ref = chat(cold, [{"role": "system", "content": head + " Summary of the conversation so far: " + tail},
                          {"role": "user", "content": "next question, " + USER_A}])
    finally:
        cold.stop()
    assert res["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (
        f"the fold resumed from a state at {depth} and answered differently from the same turn on an empty cache "
        f"({res['choices'][0]['message']['content']!r} vs {ref['choices'][0]['message']['content']!r}): the borrowed "
        f"state is not the state of that prefix")


# [fold-lineage] a fold that restores a deep-only record pays the preamble again, and so does every fold after it
#
# A client that folds rewrites its summary inside the ONE leading system message, so the depth every fold keeps
# sits inside the block, under the end that no message boundary marks. Production shares 25718..26305 tokens of a
# ~240k prompt, and 86 such folds re-prefilled from 0 across one lifetime on each replica - 17M tokens. The donor
# record of darwin-1 task 207730 lists `record depths: n=223237 n=223239 n=225814 n=227444`: four states, which is
# what --cache-tier-spill-checkpoint-mib's 512 MiB buys at darwin's 125.3 MiB a state, all four of them inside the
# newest state's own band. The budget was spent before the record ever looked below the band, so the rung pinned at
# the shared prefix was never on it - and a pin that reaches no record dies with the seat, because a restored
# conversation carries no pin of its own.
#
# The budget below is the same ratio at mamba's size: one state is 2.672 MiB (measured: every snapshot line says
# `2.672 MiB: main 2.7`), so 10 MiB buys three of them and refuses a fourth - production's four of four, with the
# band rung outside. Under one state the selection carries nothing at all and the fold re-prefills for a reason
# that has nothing to do with the pin.
SPILL_BUDGET_MIB = 10


def test_a_fold_after_a_restart_resumes_at_the_pinned_prefix(tmp_path):
    """The fold pins the prefix the next fold shares; the record has to carry that state or the pin dies when the
    conversation leaves RAM, and the fold of a folded conversation re-prefills the preamble from 0 again. The byte
    budget spends itself on the states near the tip, so the rung this far below the tip is the first thing it
    refuses - which is why production's 86 folds were not one paid cost but an inherited one."""
    if not os.path.exists(PROD_TEMPLATE):
        pytest.skip(f"production template not available: {PROD_TEMPLATE}")

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    # production's sparse spacing: at the 64-token step the other tests use a checkpoint lands every 65 tokens and
    # every reuse finds one, so nothing here would be at risk of being refused
    kw = dict(chat_template_file=PROD_TEMPLATE, chat_template=None, big_ctx=True, temperature=0.0,
              checkpoint_min_step=2048, cache_spill_checkpoint_mib=SPILL_BUDGET_MIB)

    head = SYSTEM + " " + FOX * 16
    tail = FOX * 12
    fold = lambda summary, ask: [{"role": "system", "content": head + " " + summary},
                                 {"role": "user", "content": ask}]

    # lifetime 1: a conversation, then its first fold - refused, because its own states all sit above the depth it
    # shares, and it pins that depth while it re-prefills
    log1 = str(tmp_path / "l1.log")
    run(cache_dir, log1, [fold(tail, USER_A),
                          fold("Summary of the conversation so far: " + tail, "next question, " + USER_A)], **kw)
    text1 = open(log1).read()

    shared = [int(n) for n in SHARED.findall(text1) if int(n) > 0]
    assert shared, (f"lifetime 1's fold never reported a refused reuse: "
                    f"{[l for l in text1.splitlines() if 're-prefill' in l]}")
    stable = shared[0]

    line = next(l for l in text1.splitlines() if "full re-prefill: shared prefix" in l)
    held = [int(n) for n in re.findall(r"\[n=(\d+)", line)]
    assert held and min(held) > stable, (
        f"the refused reuse did not have production's shape: a shared prefix of {stable} against checkpoints "
        f"{held} - something sat at or below it")

    pins = [int(d) for d in PINNED.findall(text1)]
    assert any(abs(d - stable) <= 2 for d in pins), (
        f"lifetime 1's fold did not pin the {stable}-token prefix its next fold shares: pinned {sorted(set(pins))}")

    # lifetime 2: the fold of a folded conversation, over the same cache dir
    log2 = str(tmp_path / "l2.log")
    server = make_server(cache_dir, log2, **kw)
    server.start()
    try:
        res_b = chat(server, fold("A different summary: " + tail + " " + tail, "another question, " + USER_A))
        time.sleep(0.5)
        text2 = open(log2).read()
    finally:
        server.stop()

    m = RECORD_DEPTHS.search(text2)
    depths = [int(d) for d in DEPTH.findall(m.group(1))] if m else []
    assert depths, f"lifetime 2 restored no checkpoint states: {[l for l in text2.splitlines() if 'L2:' in l][-6:]}"
    assert len(depths) < len(held), (
        f"the record carried every rung the seat held ({depths} of {held}), so the byte budget refused none: this "
        f"conversation is not the shape that loses the preamble rung")

    refused = [l for l in text2.splitlines() if "full re-prefill: shared prefix" in l]
    assert not refused, (
        f"the fold of a folded conversation re-prefilled the {stable}-token preamble from 0: the record it restored "
        f"carried {depths} and none of them at or below the prefix it shares: {refused}")
    n_prompt_b = res_b["timings"]["prompt_n"] + res_b["timings"]["cache_n"]
    assert res_b["timings"]["cache_n"] >= stable - 2, (
        f"the fold reused {res_b['timings']['cache_n']} of {n_prompt_b} tokens, short of the {stable} it shares")

    # a state at the WRONG depth answers differently, so the resume is checked against a cold server
    cold_dir = str(tmp_path / "cold")
    os.makedirs(cold_dir)  # --slot-save-path refuses a path that is not a directory, and the server exits 1
    cold = make_server(cold_dir, str(tmp_path / "cold.log"), **kw)
    cold.start()
    try:
        ref = chat(cold, fold("A different summary: " + tail + " " + tail, "another question, " + USER_A))
    finally:
        cold.stop()
    assert res_b["choices"][0]["message"]["content"] == ref["choices"][0]["message"]["content"], (
        f"the fold resumed from a state and answered differently from the same turn on an empty cache "
        f"({res_b['choices'][0]['message']['content']!r} vs {ref['choices'][0]['message']['content']!r})")

    # lifetime 3: the fold above wrote its own record over the same dir, so the rung has to have reached it too -
    # otherwise the fix holds for one fold and the lineage goes deep-only again below it. It is LONGER than the
    # prompt before it on purpose: a disk-only entry whose state sits past a shorter request is refused before its
    # checkpoints are read, which is a different defect and would hide this one.
    log3 = str(tmp_path / "l3.log")
    server3 = make_server(cache_dir, log3, **kw)
    server3.start()
    try:
        res_c = chat(server3, fold("A third summary, of both the summaries above: " + tail + " " + tail + " " + tail,
                                   "and a third question, " + USER_A))
        time.sleep(0.5)
        text3 = open(log3).read()
    finally:
        server3.stop()

    refused3 = [l for l in text3.splitlines() if "full re-prefill: shared prefix" in l]
    assert not refused3, (
        f"the third fold re-prefilled the preamble from 0: the rung did not propagate through the second fold's "
        f"record: {refused3}")
    assert res_c["timings"]["cache_n"] >= stable - 2, (
        f"the third fold reused {res_c['timings']['cache_n']} of "
        f"{res_c['timings']['prompt_n'] + res_c['timings']['cache_n']} tokens, short of the {stable} it shares")
