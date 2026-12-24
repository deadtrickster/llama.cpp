import glob
import os
import re
import time

import pytest
from utils import *

# [respell] A client re-sends text it already had, and the tokenizer splits it a little differently from the tokens
# the cached sequence holds: the prompt diverges inside the run, so every per-turn record stays a branch nobody reads
# (232 of 232 records on darwin-0, 96.9% of the write rate). With --cache-tier-respell the prompt takes the cached
# spelling up to the first offset that is a token boundary on both sides, so the next turn extends the record instead
# of branching off it, the release writes only what is past it, and the record is reaped when the longer one lands.
#
# The same prompt spelled two ways must still say one thing: the respelled prompt is checked against the bytes the
# client sent, and the shapes that must never be touched are left exactly as they arrived - a prompt sent as token
# ids (the client chose the spelling), a prompt with media (its tokens are not one position each), and a cached run
# that holds a control token.

MODEL = os.environ.get("RESPELL_MODEL") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tmp", "stories15M-q4_0.gguf"))

# stories15M is trained at 256 tokens and the server caps a seat there
CTX = 256
N_BATCH = 32
GROUP_TOKENS = 32
WT_TOKENS = 32
RAM_MIB = 64

# the text the conversation starts with, and the two turns after it. A GROUP is worth several tokens, so the record
# at its end has a row group to name
TEXT = ("Once upon a time there was a little fox who lived near the river bank. "
        "Every morning he walked to the water and looked at the sky. ")
TURN2 = "And then he went home to his warm den under the hill. "
TURN3 = "And he slept until the morning came again. "

RESPELLED = re.compile(r"respelled (\d+) token\(s\) of the cached sequence: shared prefix (\d+), "
                       r"took (\d+) cached token\(s\), ([+-]\d+) token\(s\) overall")
SUPERSEDED = re.compile(r"releasing a superseded snapshot of (\d+) tokens")
SPILL_LEN = re.compile(r"l2p-.+-([0-9]+)-[0-9a-f]{16}\.spill")


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "stories"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = CTX
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = RAM_MIB
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    # the reply-end record covers the conversation's tip, so the record's own token count IS the tip the next turn
    # has to reuse for the record to be a prefix of it
    sp.cache_record_at_tip = True
    sp.cache_respell = True
    sp.server_metrics = False
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "cache_prompt": True,
    })
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def tokenize(server: ServerProcess, text: str, add_special: bool = True, parse_special: bool = True) -> list[int]:
    res = server.make_request("POST", "/tokenize", data={
        "content": text, "add_special": add_special, "parse_special": parse_special})
    assert res.status_code == 200, f"/tokenize failed: {res.body}"
    return res.body["tokens"]


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def wait_for(path: str, pred, timeout_s: float = 20.0) -> str:
    deadline = time.time() + timeout_s
    text = read_log(path)
    while not pred(text) and time.time() < deadline:
        time.sleep(0.05)
        text = read_log(path)
    return text


def records(cache_dir: str) -> dict[int, str]:
    """token count -> path, for every record on disk: the count in a record's name is the tip it was written at"""
    out = {}
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        m = SPILL_LEN.search(os.path.basename(path))
        if m:
            out[int(m.group(1))] = path
    return out


# the shapes a client can name the tokens of, and a tokenizer parses differently: the token's own text spelled out
# as ordinary tokens against the token the tokenizer makes of it. Which of them a vocabulary has is the model's
# business, so the test asks
CONTROL_LOOKING = ["</s>", "<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|end_of_text|>"]


def diverging_spelling(server: ServerProcess, text: str):
    """the text with a token the tokenizer parses, plus a spelling of it the tokenizer would not choose: the ids the
    client sends, and the index where the two spellings first differ. None when this vocabulary has no such token"""
    for token in CONTROL_LOOKING:
        whole = text + token
        literal = tokenize(server, whole, parse_special=False)
        parsed = tokenize(server, whole, parse_special=True)
        lcp = 0
        while lcp < min(len(literal), len(parsed)) and literal[lcp] == parsed[lcp]:
            lcp += 1
        if 0 < lcp < len(literal):
            return whole, literal, lcp
    return None


def settle_tip(cache_dir: str, at_least: int, quiet_s: float = 0.4, timeout_s: float = 20.0) -> int:
    """the deepest record on disk once the writer has stopped moving: a snapshot is handed to the L2 thread and the
    reply goes out first, so a read straight after the response races the write"""
    deadline = time.time() + timeout_s
    prev = 0
    quiet = time.time() + quiet_s
    while time.time() < deadline:
        tip = max((n for n in records(cache_dir) if n >= at_least), default=0)
        if tip != prev:
            prev, quiet = tip, time.time() + quiet_s
        elif tip and time.time() >= quiet:
            return tip
        time.sleep(0.05)
    return prev


def test_a_prompt_the_client_resends_is_respelled(tmp_path):
    """The text the client sends again is respelled into the cached tokens, the next turn's eval covers only what is
    new, and the record of that tip is reaped by the longer one.

    The client's own spelling here is a set of token ids for text the tokenizer would write with a control token -
    the same shape a reply has: text the prompt re-sends, spelled differently by the two sides, agreeing again from
    the same bytes on."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        found = diverging_spelling(server, TEXT)
        assert found is not None, f"this vocabulary has none of {CONTROL_LOOKING} as a token"
        text, ids_literal, lcp = found

        first = complete(server, ids_literal, n_predict=0)
        assert first["timings"]["prompt_n"] == len(ids_literal) or first["timings"]["prompt_n"] == len(ids_literal) - 1, \
            f"the ids prompt was not run as sent: {first['timings']}"
        tip = settle_tip(cache_dir, at_least=GROUP_TOKENS)
        assert tip > 0, f"the turn wrote no record to extend:\n{read_log(log)[-3000:]}"

        # the same conversation one turn further, sent as text: the tokenizer parses the control token, the cached
        # spelling does not
        text2 = text + TURN2
        second = complete(server, text2, n_predict=2)

        log_text = wait_for(log, lambda t: RESPELLED.search(t) is not None)
        m = RESPELLED.search(log_text)
        assert m, f"the prompt was not respelled:\n{read_log(log)[-4000:]}"

        shared, taken, added = int(m.group(2)), int(m.group(3)), int(m.group(4))
        assert shared == lcp, f"the respell starts at {shared}, not at the divergence {lcp}: {m.group(0)}"

        cache_n = second["timings"]["cache_n"]
        assert cache_n == shared + taken, \
            f"the seat reused {cache_n} tokens of the respelled prefix {shared}+{taken}: {m.group(0)}"
        assert cache_n == tip, \
            f"the reuse stopped at {cache_n} of the record's {tip} tokens, so its tail was re-prefilled anyway"

        # only the text past the record is evaluated
        t2 = tokenize(server, text2)
        evaluated = second["timings"]["prompt_n"]
        assert evaluated == len(t2) + added - cache_n, \
            f"{evaluated} tokens were evaluated of a {len(t2)}+{added}-token prompt with {cache_n} cached"

        # and the record the first turn wrote is a prefix of this prompt, so the longer record reaps it
        log_text = wait_for(log, lambda t: str(tip) in SUPERSEDED.findall(t))
        superseded = [int(n) for n in SUPERSEDED.findall(log_text)]
        assert tip in superseded, \
            f"the {tip}-token record was not reaped by the longer one (reaped: {superseded}):\n" \
            f"{''.join(line for line in log_text.splitlines(True) if 'superseded' in line)}"
    finally:
        server.stop()


def test_a_prompt_sent_as_token_ids_is_not_respelled(tmp_path):
    """A client that names the tokens chose the spelling: the prompt runs exactly as sent, even where the cached
    sequence holds the same bytes with other tokens."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log)
    server.start()
    try:
        found = diverging_spelling(server, TEXT)
        assert found is not None, f"this vocabulary has none of {CONTROL_LOOKING} as a token"
        text, ids_literal, lcp = found

        complete(server, ids_literal, n_predict=0)

        # the control: the same text as a string is respelled, so the exclusion below is the flag doing its work
        complete(server, text + TURN2, n_predict=2)
        assert RESPELLED.search(wait_for(log, lambda t: RESPELLED.search(t) is not None)), \
            f"the text prompt was not respelled, so this test cannot show the ids being left alone:\n" \
            f"{read_log(log)[-3000:]}"

        before = read_log(log).count("respelled ")

        # the same conversation, one turn further, sent as ids
        ids2 = tokenize(server, text + TURN2, parse_special=False)
        body = complete(server, ids2, n_predict=2)

        text_log = read_log(log)
        assert text_log.count("respelled ") == before, \
            f"a prompt sent as {len(ids2)} token ids was respelled:\n{''.join(text_log.splitlines(True)[-40:])}"

        # and it ran as sent: what the seat reused plus what it evaluated is the prompt, to the token
        assert body["timings"]["cache_n"] + body["timings"]["prompt_n"] == len(ids2), \
            f"the prompt was not the {len(ids2)} tokens the client sent: " \
            f"{body['timings']['cache_n']} cached + {body['timings']['prompt_n']} evaluated"
    finally:
        server.stop()


def tiny_png(w: int = 32, h: int = 32) -> str:
    """a data-url PNG, so the media test needs nothing from the disk"""
    import base64
    import struct
    import zlib

    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13) % 256, (x * y) % 256, (x + y * 3) % 256))
                                        for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def chat(server: ServerProcess, messages: list[dict], n_predict: int = 4) -> str:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages,
        "n_predict": n_predict,
        "cache_prompt": True,
        "temperature": 0.0,
    })
    assert res.status_code == 200, f"chat request failed: {res.body}"
    return res.body["choices"][0]["message"]["content"]


def test_a_conversation_with_media_is_not_respelled(tmp_path):
    """A prompt with media is left exactly as sent, and the text conversation on the same server is respelled in the
    same run: the two verdicts side by side. Media is why #650 exists - its tokens are not one position each, so a
    window of token indices is not a window of its rows."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # a vision model, so the guard has something to refuse
    server = make_server(cache_dir, log, **{
        "model_file": None,
        "model_alias": "small-test",
        "model_hf_repo": "ggml-org-dev/small-test:F16",
        "model_hf_file": None,
        "offline": False,
        "jinja": True,
        "n_ctx": 4096,
        "n_batch": 512,
        "n_ubatch": 512,
    })
    try:
        server.start(timeout_seconds=900)
    except Exception as err:  # a download, and a box without it is not this change's failure
        pytest.skip(f"the multimodal fixture could not be started: {err}")

    try:
        # the control: a text conversation on this server is respelled
        found = diverging_spelling(server, TEXT)
        assert found is not None, f"this vocabulary has none of {CONTROL_LOOKING} as a token"
        text, ids_literal, lcp = found
        complete(server, ids_literal, n_predict=0)
        complete(server, text + TURN2, n_predict=2)
        assert RESPELLED.search(wait_for(log, lambda t: RESPELLED.search(t) is not None)), \
            f"the text prompt was not respelled, so this test cannot show media being refused:\n" \
            f"{read_log(log)[-3000:]}"
        before = read_log(log).count("respelled ")

        # the same conversation with an image in it, one turn further: the prompt carries a media chunk
        image = {"type": "image_url", "image_url": {"url": tiny_png()}}
        msgs = [{"role": "user", "content": [{"type": "text", "text": text}, image]}]
        answer = chat(server, msgs)
        assert answer, "the multimodal turn produced no reply"

        chat(server, msgs + [{"role": "assistant", "content": answer},
                             {"role": "user", "content": "And then?"}])

        text_log = read_log(log)
        assert text_log.count("respelled ") == before, \
            f"a prompt with media was respelled:\n{''.join(text_log.splitlines(True)[-40:])}"
    finally:
        server.stop()


# [respell-control] The agent turns that re-prefill thousands of tokens on darwin say the model's own bytes: the
# client re-renders the whole conversation, the render is byte-identical to the raw reply (the byte-level lcp of
# every record pair covers the cached side's whole tail), and the divergence is only the model's own split of its
# text - it sampled the parameter tag as two tokens where the tokenizer merges the same bytes into one. The respell
# walks that far and then refuses the whole take, because the run crosses the reply's turn marker, and a reply is
# bounded by exactly those control tokens. With --cache-tier-respell-control the take crosses a marker the prompt spells
# with the same token, so the next turn extends the seat instead of re-prefilling the tool call from a checkpoint.
#
# The model's raw spelling is reproduced the way a client produces one: the first turn is sent as token ids, split
# at a point the tokenizer would merge (the same split the sampled stream carries), and the ids are the seat's
# cached tokens from then on. The second turn re-sends the same bytes as text, which is what a re-render is.

# assembled from parts so the markers stay markers on their way to disk
Q_IM_S = "<" + "|" + "im_start" + "|" + ">"
Q_IM_E = "<" + "|" + "im_end" + "|" + ">"
Q_FN   = "<" + "function=read" + ">"
Q_PAR  = "<" + "parameter=path" + ">"
Q_PFN  = "</" + "function" + ">"
Q_PPAR = "</" + "parameter" + ">"

# the reply's tool call, the qwen3-coder shape darwin's own template renders: the call first, then the
# sentence that explains it, so a split the search finds in the reply sits inside the call's tags
Q_CALL = (
    "```\n" + Q_FN + "\n" + Q_PAR + "\n/tmp/reports/q3-summary-and-ledger.md\n" + Q_PPAR + "\n" + Q_PFN + "\n```\n"
    "The report is long, so the read comes first and the numbers get checked against the ledger before I summarize it."
)

Q_TURN1 = Q_IM_S + "user\nRead the report and summarize it." + Q_IM_E + "\n" + Q_IM_S + "assistant\n" + Q_CALL + Q_IM_E + "\n"
Q_TURN2 = Q_IM_S + "user\nNow summarize it in two sentences." + Q_IM_E + "\n" + Q_IM_S + "assistant\n"


def qwen_server(tmp_path, control: bool) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 2048
    sp.n_batch = 512
    sp.n_slots = 1
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.no_mmproj = True
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)  # --slot-save-path refuses a path that is not a directory yet
    sp.slot_save_path = cache_dir
    sp.cache_respell = True
    if control:
        sp.cache_respell_control = True
    sp.server_metrics = False
    sp.log_path = str(tmp_path / "server.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.start(timeout_seconds=900)
    return sp


def detok(server: ServerProcess, ids: list[int]) -> str:
    res = server.make_request("POST", "/detokenize", data={"tokens": ids})
    assert res.status_code == 200, f"/detokenize failed: {res.body}"
    return res.body["content"]


def split_point(server: ServerProcess, canonical: list[int], lo: int, hi: int):
    """the first token in canonical[lo:hi] whose piece the tokenizer spells differently when cut in two: the ids for
    the halves spell the same bytes the one token does. None when the region holds no such token - the model would
    have to sample exactly the tokenizer's own split for the turn not to diverge"""
    for i in range(lo, hi):
        piece = detok(server, [canonical[i]])
        if len(piece) < 2:
            continue
        for k in range(1, len(piece)):
            halves = (tokenize(server, piece[:k], add_special=False, parse_special=False)
                      + tokenize(server, piece[k:], add_special=False, parse_special=False))
            if halves != [canonical[i]] and detok(server, halves) == piece:
                return i, halves
    return None


def tool_call_shape(server: ServerProcess):
    """the turn's canonical ids, the reply's end marker position, and a split of one token inside the tool call the
    tokenizer would merge: the ids the model's own sampled stream carries for the same bytes"""
    canonical = tokenize(server, Q_TURN1, add_special=True, parse_special=True)
    im_e = tokenize(server, Q_IM_E, parse_special=True)
    assert len(im_e) == 1, f"the turn marker is not one token on this vocabulary: {im_e}"
    last_e = len(canonical) - 1 - canonical[::-1].index(im_e[0])
    # the assistant reply runs to the last marker; the divergence has to sit inside its tool call, with the
    # reply's own end marker after it, which is the take the refusal used to kill
    im_s = tokenize(server, Q_IM_S, parse_special=True)
    asst = len(canonical) - 1 - canonical[::-1].index(im_s[0])
    found = split_point(server, canonical, asst + 2, last_e)
    assert found is not None, "this vocabulary spells the tool call with no token a cut re-spells differently"
    return canonical, last_e, found


def test_a_re_sent_tool_call_reply_is_respelled_across_its_turn_marker(tmp_path):
    try:
        server = qwen_server(tmp_path, control=True)
    except Exception as err:  # the small-test fixture, downloaded once; a box without it is not this change's failure
        pytest.skip(f"the small-test fixture could not be started: {err}")
    try:
        canonical, last_e, (i, halves) = tool_call_shape(server)

        raw = canonical[:i] + halves + canonical[i + 1:]
        assert detok(server, raw) == detok(server, canonical), "the raw spelling does not spell the turn"

        first = complete(server, raw, n_predict=2)
        assert first["timings"]["prompt_n"] >= len(raw) - 1, f"the raw turn was not run as sent: {first['timings']}"

        second = complete(server, Q_TURN1 + Q_TURN2, n_predict=2)
        new_tail = tokenize(server, Q_TURN2, add_special=True, parse_special=True)
        log = read_log(server.log_path)
        respells = list(RESPELLED.finditer(log))
    finally:
        server.stop()

    assert respells, "no respell for the re-rendered turn: the take was refused at the turn marker\n" + log[-3000:]
    took = int(respells[-1].group(3))
    assert took >= len(raw) - i - 1, \
        f"the take stopped {len(raw) - i - 1 - took} token(s) short of the reply's end marker: {respells[-1].group(0)}"
    prompt_n = second["timings"]["prompt_n"]
    # the few tokens past the new tail are the seat's checkpoint granularity: the deepest checkpoint below
    # the take's end sits a few tokens short of it, and the turn re-prefills down to that checkpoint
    assert prompt_n <= len(new_tail) + 8, \
        f"the turn re-prefilled {prompt_n} token(s) where only the {len(new_tail)}-token tail is new"


def test_without_the_flag_a_run_that_crosses_a_turn_marker_is_refused(tmp_path):
    try:
        server = qwen_server(tmp_path, control=False)
    except Exception as err:
        pytest.skip(f"the small-test fixture could not be started: {err}")
    try:
        canonical, last_e, (i, halves) = tool_call_shape(server)

        raw = canonical[:i] + halves + canonical[i + 1:]
        complete(server, raw, n_predict=2)
        second = complete(server, Q_TURN1 + Q_TURN2, n_predict=2)
        log = read_log(server.log_path)
        respells = list(RESPELLED.finditer(log))
    finally:
        server.stop()

    assert not respells, f"a take crossed the turn marker with the flag off: {respells[-1].group(0)}"
    prompt_n = second["timings"]["prompt_n"]
    assert prompt_n > 30, f"the refused take still re-prefilled only {prompt_n} token(s)"
