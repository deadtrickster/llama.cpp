import base64
import os
import re
import struct
import time
import zlib

import pytest
from utils import *

# A letibot client re-tokenizes the reply it re-sends, so the snapshot one turn leaves and the record the next turn
# writes agree all the way to within a few tokens of the older one's tip: neither is a prefix of the other. The
# startup scan only knew prefixes, so on darwin@0/@1 the disk kept every depth of every conversation - 496 whole-state
# files, ~814 GiB, of which it found 0-2 superseded - while the row-group packs that other conversations could have
# used took the rest of the budget. The shapes below are that one in miniature.
#
# The near rule is a trade, and the tests hold both halves of it: the older file goes, and a request for the tokens it
# held is still served, from the longer record, for its shared prefix.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# ~1300 tokens: past --cache-tier-near-superseded-min-tokens (1024), so the default floor is what decides here, not
# the test
HEAD = FOX * 75

# the conversation's own closing line, and the one a re-tokenized re-send of it could carry: they agree up to the
# first noun, so the shared prefix runs to within a dozen tokens of the older record's tip
END_A = " The boat passed the old mill before the light failed."
END_B = " The barge passed the old mill before the light failed."
MORE = " Later that evening the keeper wrote all of it down in the log, line by line, until the lamp went out. "

# a second conversation, so the seat changes hands and the state is released instead of decoded again in place
OTHER = "A passing remark, and the seat has to change hands."

SUPERSEDED = re.compile(r"(\d+) superseded intermediate snapshot\(s\) found on disk")
MEDIA_KEPT = re.compile(r"(\d+) record\(s\) whose text alone looked superseded")
NEAR_REAPED = re.compile(r"reaped (\d+) near-superseded snapshot")
RELEASED_NEAR = re.compile(r"releasing a near-superseded snapshot of (\d+) tokens")
RELEASED_EXACT = re.compile(r"releasing a superseded snapshot of (\d+) tokens")

IMAGE = "data:image/png;base64,"


def png(seed: int, w: int = 96, h: int = 96) -> str:
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 7 + y * 13 + seed) % 256, (x * y + seed) % 256,
                                                (x + y * 3 + seed) % 256)) for x in range(w)) for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return IMAGE + base64.b64encode(raw).decode()


def make_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 2048
    # the dummy is trained at 256 tokens and the server caps a seat at that, which is too short for two records of
    # one conversation to overlap
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.n_predict = 4
    # no RAM tier: every release writes, which is the production path (a tier that refuses, or evicts, the copy)
    # without the tier's own timing deciding whether the test measures anything
    sp.cache_ram = 0
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    # records as production's disk holds them: one file, no window list
    sp.cache_record_shape = "whole"
    # a resume point below the tip, which is what makes a restore of the shared prefix possible at all
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 8
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    # the rule ships off; these cases are about what it does when a release turns it on
    sp.cache_near_superseded = 95
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def make_media_server(cache_dir: str, log: str, **kw) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.n_predict = 4
    sp.temperature = 0.0
    sp.top_k = 1
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    # a state with an image in it is only ever written out of the RAM tier (the seat's own copy of one is refused),
    # so this shape needs the tier and an idle clock short enough for a test
    sp.cache_ram = 64
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.cache_record_shape = "whole"
    sp.idle_write_seconds = 1
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    # the rule ships off; these cases are about what it does when a release turns it on
    sp.cache_near_superseded = 95
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def complete(server: ServerProcess, ids: list, cache_prompt: bool = True, n_predict: int | None = None) -> dict:
    data = {"prompt": ids, "temperature": 0.0, "top_k": 1, "cache_prompt": cache_prompt, "return_tokens": True}
    if n_predict is not None:
        data["n_predict"] = n_predict
    r = server.make_request("POST", "/completion", data=data)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def swap(server: ServerProcess) -> None:
    complete(server, tok(server, OTHER, add_special=True), cache_prompt=False)


def records(cache_dir: str, min_tokens: int = 500) -> list:
    """the conversation's own records, by the token count their name carries: the name is the whole identity a
    later start has before it opens anything"""
    out = []
    if not os.path.isdir(cache_dir):
        return out
    for name in os.listdir(cache_dir):
        if not name.endswith(".spill"):
            continue
        try:
            n = int(name[:-len(".spill")].split("-")[-2])
        except ValueError:
            continue
        if n >= min_tokens:
            out.append((n, name))
    return sorted(out)


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def count(regex: re.Pattern, text: str) -> int:
    return sum(int(m) for m in regex.findall(text))


def test_the_older_of_two_near_prefixes_is_reaped_at_startup(tmp_path):
    """Turn N's record and turn N+1's share 99% of the older one's tokens and are not prefixes of each other, which
    is every turn letibot takes. The older file is worth nothing once the longer one is there - a request for its
    tokens resumes from the longer record and re-prefills only its tail - so the startup scan reaps it, even with
    the disk under budget, and the restore it used to serve still works."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)

    server = make_server(cache, str(tmp_path / "write.log"))
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)
        newer = head + tok(server, END_B) + tok(server, MORE)

        # the longer record first, so the shorter one's landing has nothing shorter than itself to release
        complete(server, newer)
        swap(server)
        body_a = complete(server, older)
        swap(server)
        full_a = older + body_a["tokens"]
    finally:
        server.stop()

    both = records(cache)
    assert len(both) == 2, f"precondition: the two records are not both on disk: {both}"

    # what the rule is asked about, in tokens: the shared prefix is the whole head, and it is 99% of the older one
    lcp = len(head)
    assert 0.95 <= lcp / len(full_a) < 1.0, (
        f"precondition: the older record ({len(full_a)} tokens) shares {lcp} of them, which is not the near shape "
        f"this test is about")

    log = str(tmp_path / "restart.log")
    server = make_server(cache, log)
    server.start()
    try:
        body = complete(server, full_a)
    finally:
        server.stop()

    text = read(log)

    assert count(NEAR_REAPED, text) == 1, (
        f"the startup scan did not reap the older of two near-prefixed records:\n"
        + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])
    left = [n for n, _ in records(cache) if n in {n for n, _ in both}]
    assert left == [max(n for n, _ in both)], (
        f"the younger and longer record is what a reap must leave: {both} -> {left}")

    timings = body["timings"]
    assert timings["cache_n"] > 0, f"the reaped record's prompt was not served from the survivor: {timings}"

    # a recurrent model resumes at a checkpoint state, not at a position, so the depth a reap must not cost is the
    # deepest state the survivor carries under the shared prefix - the record names them, and the seat's own depth
    # is what it installed
    depths = sorted({int(d) for d in re.findall(r"\[n=(\d+), \d+ B\]", text)})
    assert depths, f"the survivor's checkpoint trail was not named in the log:\n{text[-3000:]}"

    want = max([d for d in depths if d <= lcp], default=0)
    assert want > 0, f"the survivor carries no state under the {lcp}-token shared prefix: {depths}"
    assert timings["cache_n"] == want, (
        f"the restore resumed at {timings['cache_n']} tokens where the survivor carries a state at {want} below "
        f"the {lcp}-token shared prefix: a reap must not cost the prefix the survivor covers")
    assert timings["cache_n"] <= lcp, (
        f"the restore installed past the shared prefix: {timings['cache_n']} of {lcp} shared tokens")


def test_the_runtime_release_drops_a_near_prefix(tmp_path):
    """The same rule where it costs nothing: a record that lands already compares its own tokens with every disk
    entry, and an entry whose prefix it covers is dead the moment it lands - the tier was only asking whether the
    entry was an exact prefix, so every near-prefixed depth stayed on disk for a later start to find."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "server.log")

    # no restore at all: a restore of the older record would make its entry resident, and a resident entry is not
    # the release's to drop - the shape under test is two records on disk and nothing in RAM
    server = make_server(cache, log, extra_args=["--cache-tier-restore-min-tokens", "1000000"])
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)
        newer = head + tok(server, END_B) + tok(server, MORE)

        complete(server, older)
        swap(server)
        # a record's name appears once its bytes are synced, which can be after the reply that wrote it
        deadline = time.time() + 10
        while not records(cache) and time.time() < deadline:
            time.sleep(0.05)
        first = records(cache)
        assert len(first) == 1, f"precondition: the older record is not on disk before the longer one lands: {first}"

        # cache_prompt on: a cache_prompt:false request writes no record of its own
        complete(server, newer)
        swap(server)
        swap(server)   # a pass to apply the write and the release it makes: both land after the reply returns
        deadline = time.time() + 10
        while len(records(cache)) > 1 and time.time() < deadline:
            time.sleep(0.1)
            swap(server)
        left = records(cache)
    finally:
        server.stop()

    text = read(log)

    assert count(RELEASED_NEAR, text) >= 1, (
        "the release did not drop the near-prefixed entry the new record covered:\n"
        + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])
    assert len(left) == 1, f"both depths are still on disk after the runtime release: {first} -> {left}"


def test_two_branches_that_share_a_long_prefix_both_survive(tmp_path):
    """The other side of the rule: two records that agree on the preamble and then go their own way are two
    conversations. Neither is 95% of the other, so neither is superseded, nothing is reaped and both restores work -
    the preamble is the only thing they share, and it is not a depth of anything."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)

    server = make_server(cache, str(tmp_path / "write.log"))
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        # diverge in the middle of the preamble, not after it: at this point neither prompt is anywhere near the
        # other's tokens
        half = len(head) // 2
        tail_a = tok(server, " The first branch ends here, with the boat and the light both gone.")
        tail_b = tok(server, " The second branch ends elsewhere, with a lamp and a cold hearth.")
        a = head[:half] + tail_a
        b = head[:half] + tail_b

        body_a = complete(server, a)
        swap(server)
        body_b = complete(server, b)
        swap(server)
        full_a = a + body_a["tokens"]
        full_b = b + body_b["tokens"]
    finally:
        server.stop()

    both = records(cache)
    assert len(both) == 2, f"precondition: the two branches are not both on disk: {both}"

    log = str(tmp_path / "restart.log")
    server = make_server(cache, log)
    server.start()
    try:
        ra = complete(server, full_a)
        rb = complete(server, full_b)
    finally:
        server.stop()

    text = read(log)

    assert count(NEAR_REAPED, text) == 0 and count(SUPERSEDED, text) == 0, (
        "a branch that shares only half of the other's tokens was called a superseded depth of it:\n"
        + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])
    assert len(records(cache)) == 2, "a branch's file was reaped: neither is a depth of the other"
    assert ra["timings"]["cache_n"] > 0.9 * len(full_a), (
        f"the first branch did not restore its own record: {ra['timings']} of {len(full_a)} tokens")
    assert rb["timings"]["cache_n"] > 0.9 * len(full_b), (
        f"the second branch did not restore its own record: {rb['timings']} of {len(full_b)} tokens")


def test_an_exact_prefix_is_still_a_superseded_snapshot(tmp_path):
    """What the scan knew before, unchanged: the client re-sends the reply the server produced, token for token, so
    the older record is a prefix of the newer one. It goes, and the newer one serves it."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)
    log = str(tmp_path / "write.log")

    server = make_server(cache, log)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)

        body_a = complete(server, older)
        swap(server)
        # the reply as ids, not as re-tokenized text: that is the case where the older record is a true prefix
        newer = older + body_a["tokens"] + tok(server, MORE)
        complete(server, newer)
        swap(server)
        full_a = older + body_a["tokens"]
    finally:
        server.stop()

    text = read(log)
    assert count(RELEASED_EXACT, text) >= 1, (
        "an exact prefix is no longer released:\n" + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])

    left = records(cache)
    assert len(left) == 1, f"the exact-prefix case left both depths on disk: {left}"

    restart_log = str(tmp_path / "restart.log")
    server = make_server(cache, restart_log)
    server.start()
    try:
        body = complete(server, full_a)
    finally:
        server.stop()

    # a resume point is a checkpoint state, so the depth the seat comes back at is the newest one below the prefix
    assert body["timings"]["cache_n"] >= 0.95 * len(full_a), (
        f"the newer record did not serve the older one's prompt: {body['timings']} of {len(full_a)} tokens")
    assert count(SUPERSEDED, read(restart_log)) == 0, "the only record of the conversation was called superseded"


def test_the_reap_has_an_off_switch(tmp_path):
    """--cache-tier-near-superseded 0 keeps the exact-prefix rule alone: a box that would rather hold every depth than
    trade an older snapshot's tail for the space keeps both files."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)

    server = make_server(cache, str(tmp_path / "write.log"), cache_near_superseded=0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)
        newer = head + tok(server, END_B) + tok(server, MORE)
        complete(server, newer)
        swap(server)
        complete(server, older)
        swap(server)
    finally:
        server.stop()

    both = records(cache)
    assert len(both) == 2, f"precondition: the two records are not both on disk: {both}"

    log = str(tmp_path / "restart.log")
    server = make_server(cache, log, cache_near_superseded=0)
    server.start()
    try:
        pass
    finally:
        server.stop()

    assert count(NEAR_REAPED, read(log)) == 0, "the reap ran with --cache-tier-near-superseded 0"
    assert len(records(cache)) == 2, "a record was reaped with the rule switched off"


def test_records_whose_images_differ_are_not_superseded(tmp_path):
    """The prefix is the whole prompt, images included. Two conversations whose text is identical up to the second
    one's extra sentence, and whose screenshots are not, are not two depths of one: the older record's tokens are a
    prefix of the newer one's text alone, and the scan asked only the text."""
    cache = str(tmp_path / "cache")
    os.makedirs(cache)

    # ~1150 text tokens: past the default floor, so the media rule is the only thing that decides here
    filler = "The lighthouse keeper counted the ships that passed the rocky shore each night. " * 75
    img_a = png(0)
    img_b = png(97)

    def messages(url: str, extra: str) -> list:
        return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": "Describe the picture. " + filler + extra}]}]

    def chat(server: ServerProcess, url: str, extra: str) -> dict:
        r = server.make_request("POST", "/v1/chat/completions", data={
            "messages": messages(url, extra), "max_tokens": 4, "temperature": 0.0, "top_k": 1,
            "cache_prompt": True})
        assert r.status_code == 200, f"request failed: {r.body}"
        return r.body

    server = make_media_server(cache, str(tmp_path / "write.log"))
    server.start()
    try:
        chat(server, img_a, "")
        chat(server, img_b, " One more line about the keeper and the lamp.")
        # the idle clock is what takes a resident entry to the disk, and it runs in a pass of the loop
        for _ in range(6):
            time.sleep(0.5)
            swap(server)
        time.sleep(0.5)
    finally:
        server.stop()

    both = records(cache, min_tokens=100)
    assert len(both) == 2, f"precondition: the two records are not both on disk: {both}"

    log = str(tmp_path / "restart.log")
    server = make_media_server(cache, log)
    server.start()
    try:
        a = chat(server, img_a, "")
        b = chat(server, img_b, " One more line about the keeper and the lamp.")
    finally:
        server.stop()

    text = read(log)

    assert count(SUPERSEDED, text) == 0, (
        "a record whose screenshot differs was called a superseded depth of the other, on its text alone:\n"
        + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])
    assert count(NEAR_REAPED, text) == 0, "the near rule inherited the text-only comparison and reaped an image"
    assert count(MEDIA_KEPT, text) >= 1, (
        "the scan did not say which records it kept because their images differ:\n"
        + "\n".join(l for l in text.splitlines() if "L2" in l)[-3000:])
    assert len(records(cache, min_tokens=100)) == 2, "an image record's file was reaped"
    assert a["timings"]["cache_n"] > 0, f"the first conversation was not restored: {a['timings']}"
    assert b["timings"]["cache_n"] > 0, f"the second conversation was not restored: {b['timings']}"
