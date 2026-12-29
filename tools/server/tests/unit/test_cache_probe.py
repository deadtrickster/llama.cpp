import os
import re
import threading
import time

import pytest

from utils import *

# POST /v1/cache/probe: what would a request find, without running it (docs/HARNESS-HINTS.md).
#
# The answer is per tier because the tiers cost different things - the cells of a live sequence (a pointer
# move), a prompt-cache entry in RAM (a copy), a record on this replica's NVMe (a read and a copy), a
# record in another replica's directory. `tokens` is the depth a restore would actually resume from, which
# on a recurrent model is a checkpoint rather than the tip, so a test asserting "the same prompt" would
# pass a probe that reports the wrong resumable depth.

PROMPT = ("The caravan crossed the desert in the fourth week, counting wells and arguing about maps. "
          "Water was rationed and the camels were tired, but the guide insisted the oasis was close. ")


def _mk(log, *, n_slots=1, cache_ram=0, disk=None, cache_tier_disk_mib=None, peers=None, n_ctx=8192,
        group_tokens=None, env=None):
    sp = ServerPreset.tinyllama2()
    sp.n_slots = n_slots
    sp.n_ctx = n_ctx
    sp.n_batch = 128
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = cache_ram
    sp.no_cache_idle_slots = cache_ram == 0
    sp.spec_type = "none"
    sp.n_threads = 4
    if disk is not None:
        sp.slot_save_path = disk
        sp.cache_tier_disk_mib = cache_tier_disk_mib if cache_tier_disk_mib is not None else 256
        sp.cache_group_tokens = 0        # whole-state records: one tier decision, no group store
    if peers:
        sp.cache_disk_peer = list(peers)
    if group_tokens is not None:
        sp.cache_group_tokens = group_tokens
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if env:
        sp.env.update(env)
    sp.log_path = log
    return sp


def _ready(sp, timeout_s=180):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _tokens(sp, text):
    r = sp.make_request("POST", "/tokenize", data={"content": text})
    assert r.status_code == 200
    return r.body["tokens"]


def _turn(sp, toks, n_predict=8):
    """One greedy turn, sent as token ids the way letibot sends them: a string here would be tokenized by
    the server with a BOS the probe's token list does not have, and every tier would report a prefix of
    zero for a reason that has nothing to do with the cache."""
    r = sp.make_request("POST", "/completion", data={
        "prompt": toks, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": True})
    assert r.status_code == 200, r.body
    return r.body


def _probe(sp, toks):
    r = sp.make_request("POST", "/v1/cache/probe", data={"tokens": toks})
    assert r.status_code == 200, (r.status_code, r.body)
    return r.body


def _tier(body, tier):
    for t in body["per_tier"]:
        if t["tier"] == tier:
            return t["tokens"]
    raise AssertionError(f"no {tier} in {body}")


def _long(sp, n_tokens, prefix=""):
    text = prefix
    while len(_tokens(sp, text)) < n_tokens:
        text += PROMPT
    return text


def _spill(sp, *, neighbours=10, n_prompt=400):
    """Push a conversation out of the RAM tier: it runs first, then enough other conversations take the
    tier that the oldest record goes to disk. Returns its token ids."""
    toks = _tokens(sp, _long(sp, n_prompt, "Conversation zero. "))
    _turn(sp, toks)
    for i in range(neighbours):
        _turn(sp, _tokens(sp, _long(sp, 300, f"Neighbour {i}. ")))
    return toks


def test_the_probe_reports_each_tier():
    """vram, ram, disk and none in one process each: the same prompt asked for at three points in its
    life, and one prompt nothing has ever seen."""
    # vram: nothing else runs, so the cells are under a resident sequence
    log = server_log_path()
    sp = _mk(log, cache_ram=0)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        prompt = _long(sp, 400)
        toks = _tokens(sp, prompt)
        _turn(sp, toks)
        b = _probe(sp, toks)
        print(f"probe vram: best {b['best']} per_tier {b['per_tier']}")
        assert b["best"]["tier"] == "vram", b
        assert b["best"]["tokens"] >= len(toks) - 1, b
        assert b["best"]["est_restore_ms"] == 0, b
        cold = _probe(sp, _tokens(sp, "Nothing here has ever been served. " + "x " * 200))
        assert cold["best"]["tier"] == "none" and cold["best"]["tokens"] == 0, cold
    finally:
        sp.stop()

    # ram: a neighbour takes the seat, so the state is saved into the tier and its cells drop
    log = server_log_path()
    sp = _mk(log, cache_ram=4096)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        prompt = _long(sp, 400)
        toks = _tokens(sp, prompt)
        _turn(sp, toks)
        _turn(sp, _tokens(sp, _long(sp, 300, "Neighbour. ")))
        b = _probe(sp, toks)
        print(f"probe ram: best {b['best']} per_tier {b['per_tier']}")
        assert b["best"]["tier"] == "ram", b
        assert b["best"]["tokens"] >= len(toks) - 1, b
        assert _tier(b, "disk") == 0, b
    finally:
        sp.stop()

    # disk: a tier too small to hold the conversations, so the oldest record is read back from NVMe
    log = server_log_path()
    disk = take_tmpdir("llama-probe-")
    sp = _mk(log, cache_ram=8, disk=disk)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp)
        time.sleep(0.5)                      # the spill is written by the cache's worker
        b = _probe(sp, toks)
        print(f"probe disk: best {b['best']} per_tier {b['per_tier']}")
        assert b["best"]["tier"] == "disk", (b, _evidence(log, "spilled", "L2:"))
        assert b["best"]["tokens"] >= 400, b
    finally:
        sp.stop()

    # peer: a second replica reads the first one's directory (read-only) and reports it as its own tier
    log = server_log_path()
    log2 = server_log_path()
    disk2 = take_tmpdir("llama-probe2-")
    sp = _mk(log2, cache_ram=8, disk=disk2, peers=[disk])
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        b = _probe(sp, toks)
        print(f"probe peer: best {b['best']} per_tier {b['per_tier']}")
        assert b["best"]["tier"] == "peer", (b, _evidence(log2, "indexed", "peer"))
        assert b["best"]["tokens"] >= 400, b
    finally:
        sp.stop()


def test_a_probe_changes_nothing():
    """A probe that moved the LRU, spilled an entry or read one back would be measuring the state it
    created. The files are compared with their mtimes, and the log must gain no tier activity."""
    log = server_log_path()
    disk = take_tmpdir("llama-probe-ro-")
    sp = _mk(log, cache_ram=8, disk=disk)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp)
        time.sleep(0.5)

        def snapshot():
            a = []
            for name in sorted(os.listdir(disk)):
                st = os.stat(os.path.join(disk, name))
                a.append((name, st.st_size, st.st_mtime_ns))
            return a

        before = snapshot()
        before_text = _read(log)
        for _ in range(5):
            b = _probe(sp, toks)
            assert b["prompt_tokens"] == len(toks)
        after = snapshot()
        new_lines = _read(log)[len(before_text):]

        assert before == after, f"the probe changed the cache directory: {sorted(set(before) ^ set(after))}"
        # everything a probe could have caused, it must not have: no read back, no spill, no eviction
        assert "L2: restored" not in new_lines, new_lines[-2000:]
        assert "L2: spilled" not in new_lines, new_lines[-2000:]
        assert "purging" not in new_lines, new_lines[-2000:]
    finally:
        sp.stop()


def _read(path):
    with open(path, "r", errors="replace") as f:
        return f.read()


def _evidence(log, *needles):
    try:
        text = _read(log)
    except OSError:
        return ""
    lines = [line for line in text.splitlines() if any(n in line for n in needles)]
    return "\n".join(lines[-15:])


# a 1x1 transparent PNG: enough for the chat parser to decode a media part, and never encoded by anything
# the probe does
PNG_1PX = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAA"
           "BJRU5ErkJggg==")


def test_a_probe_on_a_multimodal_server_measures_a_chat_body_with_media():
    """The shape letibot sends is /v1/chat/completions with messages and the effort as a chat-template
    kwarg, and production has a projector loaded. The probe has to tokenize that as text: asking
    process_mtmd_prompt() for the ids of a prompt with no media aborts the server
    (server_tokens::get_tokens asserts !has_mtmd). A body that carries an image is measured too - the
    11:24Z production probe was exactly this body and got a 400, leaving letibot no measurement of the
    prompt it was about to send. The probe's prompt_tokens must equal the request's, image span and all,
    and the answer says media:true. A token id that is not in the vocabulary is still a 400 - a probe is
    never a reason to take the process down."""
    log = server_log_path()
    sp = ServerPreset.tinygemma3()
    sp.n_ctx = 1024
    sp.n_predict = 4
    sp.spec_type = "none"
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.log_path = log
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        assert sp.make_request("GET", "/props").body["modalities"]["vision"] is True, \
            "precondition: this server has a projector loaded"

        # the live shape: a chat body, no media
        r = sp.make_request("POST", "/v1/cache/probe", data={
            "messages": [{"role": "user", "content": "What is the capital of France? " * 4}],
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        })
        assert r.status_code == 200, r.body
        assert r.body["prompt_tokens"] > 0, r.body
        assert r.body["media"] is False, r.body
        print(f"probe chat body on an mmproj server: {r.body['prompt_tokens']} tokens, best {r.body['best']}")

        # a body that carries an image: measured, at the count the real request gets
        media_body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_1PX}"}},
        ]}]}
        r = sp.make_request("POST", "/v1/cache/probe", data=media_body)
        assert r.status_code == 200, (r.status_code, r.body)
        assert r.body["media"] is True, r.body

        served = sp.make_request("POST", "/v1/chat/completions", data={**media_body, "max_tokens": 1})
        assert served.status_code == 200, served.body
        n_req = served.body["usage"]["prompt_tokens"]
        print(f"probe media body: {r.body['prompt_tokens']} tokens vs request {n_req}")
        assert r.body["prompt_tokens"] == n_req, (r.body, n_req)

        # a token id this model does not have
        r = sp.make_request("POST", "/v1/cache/probe", data={"tokens": [1, 2, -1]})
        assert r.status_code == 400, (r.status_code, r.body)

        # and the server is still alive and answering
        assert sp.make_request("POST", "/v1/cache/probe", data={"tokens": [1, 2, 3]}).status_code == 200
    finally:
        sp.stop()


def test_a_probe_does_not_wake_a_sleeping_server():
    """`create_response()` waits for the server to wake, and a sleeping server has no vocabulary at all - the
    model is unloaded. So a probe that answers after waking it (a) reloads a 180B model to answer a question
    and (b) cannot even tokenize. It answers `asleep` instead, and the server is still asleep afterwards."""
    log = server_log_path()
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 512
    sp.n_predict = 4
    sp.cache_ram = 64
    sp.sleep_idle_seconds = 1          # sleeps as soon as it is idle for a second
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.log_path = log
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        # let it sleep, and be sure
        deadline = time.time() + 60
        while time.time() < deadline and not sp.make_request("GET", "/props").body.get("is_sleeping"):
            time.sleep(0.5)
        assert sp.make_request("GET", "/props").body["is_sleeping"] is True, "precondition: the server never slept"

        r = sp.make_request("POST", "/v1/cache/probe", data={"tokens": [1, 2, 3]})
        assert r.status_code == 200, (r.status_code, r.body)
        assert r.body["asleep"] is True, r.body
        assert r.body["best"]["tier"] == "disk" and r.body["best"]["tokens"] == 0, r.body
        assert r.body["would_restore"] is False and r.body["reuse_tokens"] == 0, r.body
        assert r.body["best_lcp_tokens"] == 0 and r.body["best_entry_tokens"] == 0, r.body
        # and it did not wake: the model is still unloaded
        assert sp.make_request("GET", "/props").body["is_sleeping"] is True, (
            "the probe woke the server:\n" + _evidence(log, "wake", "sleep", "loading"))

        # a real request still wakes it, and works
        assert sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0}).status_code == 200
    finally:
        sp.stop()


def test_a_staged_read_is_given_back():
    """The staging is host RAM held for a read nobody may install: it has to be bounded and released. After a
    restore completes, the [mem] line's staging goes back to zero - a job that stayed live would hold those bytes
    for the life of the process, and a few cancels would be gigabytes."""
    log = server_log_path()
    disk = take_tmpdir("llama-stage-")
    sp = _mk(log, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env={"LLAMA_SERVER_MEM_LOG_MS": "400"})
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp)
        time.sleep(0.5)
        assert _probe(sp, toks)["best"]["tier"] == "disk", "precondition: the record is on disk"
        _turn(sp, toks)                       # the restore goes through the mover
        text = _read(log)
        assert "off the loop" in text, "precondition: this restore was not staged"

        # the [mem] line is a minute apart in production and 400 ms here, and it is only printed when the loop
        # ticks: keep giving it something to do while it waits for one that sees the staging free
        deadline = time.time() + 25
        last = None
        while time.time() < deadline:
            _turn(sp, _tokens(sp, "tick"), 1)
            time.sleep(0.5)
            lines = [l for l in _read(log).splitlines() if "[mem] rss" in l]   # the staging figure's line of several
            if lines:
                last = lines[-1]
                m = re.search(r"staging ([\d.]+) MiB \(peak ([\d.]+)\)", last)
                # the peak proves something was staged; the current figure proves it was given back
                if m and float(m.group(2)) > 0.0 and float(m.group(1)) == 0.0:
                    break
            time.sleep(0.5)
        assert last is not None, "no [mem] line"
        m = re.search(r"staging ([\d.]+) MiB \(peak ([\d.]+)\)", last)
        assert m, last
        assert float(m.group(2)) > 0.0, "precondition: nothing was ever staged:\n" + last
        assert float(m.group(1)) == 0.0, (
            "the staged bytes were never given back:\n" + last + "\n" + _evidence(log, "staged read", "staging"))
    finally:
        sp.stop()


def test_a_cancelled_restore_gives_its_staging_back():
    """A client that walks away while its record is being read leaves a job nobody will install. Without a
    prune it stays live for the life of the process, holding its bytes: a few cancels are gigabytes."""
    log = server_log_path()
    disk = take_tmpdir("llama-cancel-")
    sp = _mk(log, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env={"LLAMA_SERVER_MEM_LOG_MS": "300",
                  "LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768",
                  "LLAMA_SERVER_RESTORE_DELAY_MS": "300"})   # a ~0.28 MiB record takes ~3 s to read
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp)
        time.sleep(0.5)
        assert _probe(sp, toks)["best"]["tier"] == "disk", "precondition: the record is on disk"

        # ask for it, and walk away while its bytes are being read
        url = f"http://{sp.server_host}:{sp.server_port}/completion"
        r = requests.post(url, json={"prompt": toks, "n_predict": 4, "temperature": 0.0,
                                     "cache_prompt": True, "stream": True}, stream=True, timeout=60)
        time.sleep(0.6)          # the fetch is in flight, the task is deferred
        r.close()

        # the prune runs on the loop's cadence: keep it ticking, and watch the staging go back to zero. The peak
        # proves the read was staged at all; the current figure proves the abandoned job gave its bytes back
        deadline = time.time() + 30
        last, m = None, None
        while time.time() < deadline:
            _turn(sp, _tokens(sp, "tick"), 1)
            time.sleep(0.5)
            lines = [l for l in _read(log).splitlines() if "[mem] rss" in l]   # the staging figure's line of several
            if lines:
                last = lines[-1]
                m = re.search(r"staging ([\d.]+) MiB \(peak ([\d.]+)\)", last)
                if m and float(m.group(2)) > 0.0 and float(m.group(1)) == 0.0:
                    break
        assert m, last
        assert float(m.group(2)) > 0.0, "precondition: the read was never staged:\n" + last
        assert float(m.group(1)) == 0.0, (
            "the cancelled restore's staging was never released:\n" + last)
    finally:
        sp.stop()



def test_a_record_bigger_than_the_staging_is_read_on_the_loop():
    """The staging budget can be smaller than a record: 115k of darwin state is 2.76 GiB, and a share of the RAM
    tier can be less than that. A record that does not fit must take the old in-loop read and still restore - a
    null job that the caller then dereferences is a crash on the first deep restore."""
    log = server_log_path()
    disk = take_tmpdir("llama-bigcap-")
    sp = _mk(log, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0)
    sp.cache_stage_mib = 1          # the record below is bigger than this
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp, n_prompt=1800)   # ~1.13 MiB of state, against a 1 MiB staging budget
        time.sleep(0.5)
        assert _probe(sp, toks)["best"]["tier"] == "disk", "precondition: the record is on disk"
        _turn(sp, toks)
        text = _read(log)
        assert "no staging room" in text, (
            "precondition: the record fitted the staging, so nothing was tested:\n"
            + _evidence(text, "staging", "off the loop"))
        # and it restored, on the loop, instead of crashing
        turn = _turn(sp, toks)
        assert turn["timings"]["prompt_n"] == 1, (
            f"the record was not restored ({turn['timings']['prompt_n']} tokens prefilled):\n"
            + _evidence(text, "no staging room", "restored", "failed"))
    finally:
        sp.stop()


def test_a_draft_record_restored_without_a_draft_context_does_not_abort():
    """A record written while a draft context ran carries the draft's KV. Restored by a server that has no draft
    context, the install used to reach GGML_ASSERT(ctx_dft) - an abort, not an error. It must drop the draft state
    and restore the target (or refuse the restore), never take the process down."""
    log = server_log_path()
    disk = take_tmpdir("llama-nodraft-")

    # 1. a process with a draft context, which spills its tier to `disk` at shutdown
    sp = _mk(log, cache_ram=4096, disk=disk, cache_tier_disk_mib=256, group_tokens=0)
    sp.model_draft_hf_repo = "ggml-org-dev/test-model-stories260K"
    sp.spec_type = "draft-simple"
    sp.spec_draft_n_max = 2
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _tokens(sp, _long(sp, 400, "With a draft. "))
        _turn(sp, toks)
        _turn(sp, _tokens(sp, _long(sp, 300, "Neighbour. ")))
    finally:
        sp.stop()
    assert any(n.endswith(".spill") for n in os.listdir(disk)), f"nothing spilled: {os.listdir(disk)}"

    # 2. the same cache, no draft context: whatever it finds, it must not abort
    log2 = server_log_path()
    sp2 = _mk(log2, cache_ram=4096, disk=disk, cache_tier_disk_mib=256, group_tokens=0)
    sp2.start(timeout_seconds=180)
    try:
        _ready(sp2)
        r = sp2.make_request("POST", "/completion", data={
            "prompt": toks, "n_predict": 4, "temperature": 0.0, "cache_prompt": True})
        assert r.status_code == 200, (r.status_code, r.body)
        assert r.body["timings"]["prompt_n"] <= len(toks), r.body["timings"]
        # and the server is still alive
        assert sp2.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0}).status_code == 200
    finally:
        sp2.stop()



def test_a_prompt_of_ids_is_range_checked_before_it_is_narrowed():
    """The /completion shape carries token ids, and the probe read them through a path that casts to int32 first:
    a value past int32 wraps into a token this model may have, and the vocabulary check that follows passes it."""
    log = server_log_path()
    sp = _mk(log, cache_ram=0)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        n_vocab = len(_tokens(sp, "hello"))
        # 2^32 + 5 wraps to 5 in int32, which is a real token
        r = sp.make_request("POST", "/v1/cache/probe", data={"prompt": [(1 << 32) + 5]})
        assert r.status_code == 400, (r.status_code, r.body)
        # and a good id list still works
        r = sp.make_request("POST", "/v1/cache/probe", data={"prompt": [1, 2, 3]})
        assert r.status_code == 200, (r.status_code, r.body)
    finally:
        sp.stop()


def test_a_transient_read_failure_installs_nothing_and_keeps_the_record():
    """A read that fails for a reason that may pass - an allocation, an io error - must leave the entry a stub and
    the caller prefilling. Returning "read fine" instead made load() install an empty or partial payload as the
    conversation: a slot that believes it holds the state. This is the on-loop path, which every record bigger than
    the staging budget takes (production: every deep record), and bad_alloc on such a record is exactly transient."""
    log = server_log_path()
    disk = take_tmpdir("llama-transient-")
    sp = _mk(log, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env={"LLAMA_SERVER_L2_READ_FAIL_ONCE": "1"})
    sp.cache_stage_mib = 1          # the record is bigger, so the read runs on the loop
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp, n_prompt=1800)
        time.sleep(0.5)
        assert _probe(sp, toks)["best"]["tier"] == "disk", "precondition: the record is on disk"

        # turn 1: the injected failure. Nothing is installed, so this prefills the whole prompt
        first = _turn(sp, toks)
        assert first["timings"]["prompt_n"] > 1, (
            f"a failed read was installed as the state: only {first['timings']['prompt_n']} tokens were evaluated "
            f"for a {len(toks)}-token prompt\n" + _evidence(_read(log), "transient", "restored", "installed"))

        # turn 2: the record is still there and reads
        second = _turn(sp, toks)
        assert second["timings"]["prompt_n"] == 1, (
            f"the record was lost with the failed read: {second['timings']['prompt_n']} tokens prefilled again\n"
            + _evidence(_read(log), "transient", "malformed", "restored"))
    finally:
        sp.stop()


# ---- the compaction case ------------------------------------------------------------------------------

# a recurrent model, because that is where the two answers diverge: a per-token-row model can resume anywhere in a
# shared prefix, while a recurrent one resumes only at a state it holds - and the entry carrying a state at the end
# of a preamble is exactly the one the quarter-keep floor would throw away
RECURRENT_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CHAT_TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")

SYS = "You are a careful assistant with a long and detailed set of instructions. " * 3
SYS_OTHER = "You are a pirate, and you only ever talk about the sea. "
FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
USER_LONG = FOX * 12
USER_OTHER = "A different question entirely, about a mountain path and the snow on it."


def _mk_recurrent(log):
    if not os.path.exists(RECURRENT_MODEL):
        pytest.skip(f"test model not available: {RECURRENT_MODEL}")

    sp = ServerProcess()
    sp.model_file = RECURRENT_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 2048
    # the dummy ships a 256-token training context, and the server clamps n_ctx to it: raise the model's own
    # figure so a conversation can grow to several times its preamble, which is the case under test
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 32
    sp.cache_tier_disk_mib = 0
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = CHAT_TEMPLATE
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def _chat(sp, messages, n_predict=4):
    r = sp.make_request("POST", "/v1/chat/completions",
                        data={"messages": messages, "n_predict": n_predict, "cache_prompt": True})
    assert r.status_code == 200, r.body
    return r.body


def test_a_probe_and_a_launch_agree_on_a_prompt_that_only_keeps_its_preamble():
    """A client that folds keeps its preamble and replaces everything after it. The entry it leaves behind is far
    longer than what the folded prompt shares with it, so the quarter-keep floor - which exists to stop a launch
    from trashing a big prompt - rejects that entry, unless the model resumes at a state and the entry carries one
    at the end of the preamble. find_better() makes that exception; the probe had the floor without it, so it
    reported a miss for a prompt the launch restored, and anything routing on the probe would send the conversation
    to a cold replica."""
    log = server_log_path()
    sp = _mk_recurrent(log)
    sp.start(timeout_seconds=180)
    try:
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": USER_LONG}]
        last = None
        for turn in ["And then?", "And after that?", "And once more?", "Go on."]:
            last = _chat(sp, msgs)
            msgs = msgs + [{"role": "assistant", "content": last["choices"][0]["message"]["content"]},
                           {"role": "user", "content": turn}]

        grown = last["timings"]["cache_n"] + last["timings"]["prompt_n"]

        # a different preamble takes the seat: what the folded prompt can next find is the cached entry, not a
        # live sequence, so the answer under test is the one the prompt-cache tiers give
        _chat(sp, [{"role": "system", "content": SYS_OTHER}, {"role": "user", "content": "Sing."}])

        compacted = [{"role": "system", "content": SYS}, {"role": "user", "content": USER_OTHER}]
        probe = sp.make_request("POST", "/v1/cache/probe", data={"messages": compacted})
        assert probe.status_code == 200, probe.body
        served = _chat(sp, compacted)
        text = _read(log)
    finally:
        sp.stop()

    pinned = [int(m) for m in PINNED.findall(text)]
    assert pinned, f"no preamble checkpoint was pinned: {[l for l in text.splitlines() if 'checkpoint' in l][-6:]}"
    at = pinned[0]

    # the precondition that makes this the compaction case and not a plain prefix hit: the entry holds more than
    # four times what the folded prompt shares with it, so the floor - not a missing state - is what rejects it
    assert at * 4 < grown, f"the entry is not long enough for the floor to bite: preamble {at}, entry {grown}"

    got = probe.body["best"]["tokens"]
    reused = served["timings"]["cache_n"]
    print(f"probe {probe.body['best']} vs launch cache_n {reused}: preamble {at}, entry {grown}")

    assert reused >= at - 2, (
        f"precondition: the launch did not resume at the preamble state at {at}, it reused {reused}\n"
        + _evidence(text, "restore refused", "restored", "checkpoint"))
    assert got == reused, (
        f"the probe reports {got} tokens where the launch reuses {reused} for the same prompt "
        f"(preamble {at}, entry {grown}): {probe.body}")


def test_a_probe_measures_the_body_it_is_posted():
    """A production report read the probe as ignoring the body: the same small prompt_tokens for a 7-token
    "hi" and for a 212k-token chat body, which looks like a fixed preamble tokenized instead of the
    request. What was actually measured was small: the small test bodies rendered to the same ~208-token
    prompt (a template preamble dominates them) and matched a 158-token entry, while the real body was
    never answered at all. The guard this needs is arithmetic: a chat body of N tokens measures near N,
    and two bodies of different sizes do not answer the same number."""
    log = server_log_path()
    sp = _mk(log, cache_ram=64)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        text_a = _long(sp, 2000, "Conversation zero. ")
        text_b = _long(sp, 2400, "Conversation one. ")
        n_a = len(_tokens(sp, text_a))
        n_b = len(_tokens(sp, text_b))

        ra = sp.make_request("POST", "/v1/cache/probe", data={
            "messages": [{"role": "user", "content": text_a}]})
        rb = sp.make_request("POST", "/v1/cache/probe", data={
            "messages": [{"role": "user", "content": text_b}]})
        assert ra.status_code == 200 and rb.status_code == 200, (ra.body, rb.body)
        print(f"probe bodies: {n_a} vs {n_b} tokens -> "
              f"{ra.body['prompt_tokens']} vs {rb.body['prompt_tokens']}")

        # the template wraps the content and re-joins tokens at the seams: measured 39 tokens of
        # overhead on a 2082-token body, so the bound is loose enough for markup and tight enough that
        # the constant ~208 answer the report feared could never pass it
        assert abs(ra.body["prompt_tokens"] - n_a) <= 64, (n_a, ra.body)
        assert abs(rb.body["prompt_tokens"] - n_b) <= 64, (n_b, rb.body)
        assert ra.body["prompt_tokens"] != rb.body["prompt_tokens"], (ra.body, rb.body)

        # and a tiny body measures tiny: the constant answer the report feared
        r_hi = sp.make_request("POST", "/v1/cache/probe", data={
            "messages": [{"role": "user", "content": "hi"}]})
        assert r_hi.status_code == 200, r_hi.body
        assert r_hi.body["prompt_tokens"] < 64, r_hi.body
    finally:
        sp.stop()


def test_a_probe_reports_what_the_request_will_reuse():
    """best.tokens and prompt_tokens alone cannot tell a restore from a coincidence: letibot read 158 of
    208 as "Warm", held its re-seat, and the request then prefilled 212k tokens with cache_n 0, because
    the ratio came from a template preamble over a small entry - a match the launcher never takes. The
    probe has to answer with the numbers the launcher ranks on: the closest entry's depth (lcp, size,
    f_keep, f_sim) and whether any entry would actually be restored, at how many tokens. A request that
    keeps a tenth of the closest entry reads as no restore, whatever its ratio says."""
    log = server_log_path()
    sp = _mk(log, cache_ram=4096)
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        # the dummy model's training context clamps the pool to 2048, so the entry is ~1200 tokens
        entry_toks = _tokens(sp, _long(sp, 1200, "Conversation zero. "))
        turn0 = _turn(sp, entry_toks)
        # one neighbour turn so the live seat belongs to another conversation: a served request then
        # matches the entry through the launcher's rules, not through a resident seat's free prefix
        _turn(sp, _tokens(sp, _long(sp, 300, "Neighbour zero. ")))

        # the request shares the entry's first 200 tokens and diverges there: the entry keeps a tenth
        # of itself, below the 0.25 floor, so no launcher takes it however well it covers the request
        head = entry_toks[:200] + _tokens(sp, "Zebra quantum: this sentence diverges on purpose. ")
        assert head[200] != entry_toks[200], "fixture: the divergence must fall at token 200"

        a = _probe(sp, head)
        print(f"probe divergent head: {a}")
        # the dummy tokenizer puts a BOS in front of every prompt, so 1 token is the floor any two
        # conversations share; it is not a prompt-cache candidate
        assert a["best"]["tokens"] <= 1, a
        assert a["best_lcp_tokens"] == 200, a
        assert len(entry_toks) <= a["best_entry_tokens"] <= len(entry_toks) + 16, a
        assert 0.0 < a["f_keep"] < 0.25, a
        assert a["f_sim"] > 0.8, a  # the entry covers the request almost whole - and is still refused
        assert a["would_restore"] is False, a
        assert a["reuse_tokens"] == 0, a

        served_a = _turn(sp, head)
        # 0 reused beyond the shared BOS: the launcher refused the entry, which is what the probe priced
        assert served_a["timings"]["cache_n"] <= 1, served_a["timings"]

        # the request is the entry's own conversation continued: the entry survives whole, the launcher
        # takes it, and the probe says so with the depth the restore resumes from
        follow = _tokens(sp, _long(sp, 600, "And the guide was right about the oasis. "))
        cont = entry_toks + turn0["tokens"] + follow

        b = _probe(sp, cont)
        print(f"probe continued conversation: {b}")
        assert b["would_restore"] is True, b
        assert b["reuse_tokens"] == b["best_lcp_tokens"], b
        assert b["reuse_tokens"] > 0, b
        assert b["best_entry_tokens"] - b["reuse_tokens"] <= 16, b
        assert b["f_keep"] >= 0.25, b

        served_b = _turn(sp, cont)
        assert served_b["timings"]["cache_n"] == b["reuse_tokens"], (
            f"the probe priced a restore of {b['reuse_tokens']} tokens, the launch reused "
            f"{served_b['timings']['cache_n']}: probe {b}, timings {served_b['timings']}")
    finally:
        sp.stop()


def test_a_slow_read_is_progress_for_the_idle_watchdog():
    """[idle-progress] lu3 21:15:53: nothing ran, three installs were mid-read and landed 1-2 s later, and the
    watchdog forced the release path anyway. A read still moving bytes is progress: with a 1 s stuck bound and a
    record that takes ~3 s to read, the force never fires and the restore lands."""
    log = server_log_path()
    disk = take_tmpdir("llama-idle-read-")
    sp = _mk(log, cache_ram=2, disk=disk, cache_tier_disk_mib=256, group_tokens=0,
             env={"LLAMA_SERVER_IDLE_STUCK_MS": "1000",
                  "LLAMA_SERVER_RESTORE_UNIT_BYTES": "32768",
                  "LLAMA_SERVER_RESTORE_DELAY_MS": "300"})   # a ~0.28 MiB record takes ~3 s to read
    sp.debug = True
    sp.start(timeout_seconds=180)
    try:
        _ready(sp)
        toks = _spill(sp)
        time.sleep(0.5)
        assert _probe(sp, toks)["best"]["tier"] == "disk", "precondition: the record is on disk"
        t0 = time.time()
        _turn(sp, toks, n_predict=4)
        took = time.time() - t0
    finally:
        sp.stop()
    with open(log, errors="replace") as f:
        text = f.read()
    assert took >= 2.0, f"precondition: the read was not slow ({took:.1f} s)"
    assert "[sched] idle with" in text, "precondition: the idle watch never saw the waiting restore"
    assert "__TEST_TAG_IDLE_FORCED__" not in text, "the watchdog fired while the read was moving bytes"
