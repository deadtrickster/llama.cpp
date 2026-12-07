import glob
import os
import re
import time

import pytest
from utils import *

# [respell] A client re-sends text it already had, and the tokenizer splits it a little differently from the tokens
# the cached sequence holds: the prompt diverges inside the run, so every per-turn record stays a branch nobody reads
# (232 of 232 records on darwin-0, 96.9% of the write rate). With --cache-respell the prompt takes the cached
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
    sp.cache_disk = 256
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
