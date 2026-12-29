import glob
import os
import re
import subprocess
import threading
import time

import pytest
from utils import *

# [restore-equivalence] A cache path must never bring a conversation back wrong. rel-37 served a restored seat that
# was not the conversation the client had: the model emitted garbage, and the whole cache suite stayed green because
# it asked whether a restore had run, not what the restored seat said. Every case here forces ONE path, proves that
# path is what answered, and compares the greedy answer and the top-k logprobs against the same prompt on a server
# with no cache of any kind.

MODEL = os.environ.get("RESTORE_EQ_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CTX = 2048
N_BATCH = 64
# the dummy is trained at 256 tokens and a seat is capped there: too short for two records of one conversation to
# overlap, which is every shape below
OVERRIDE_KV = "qwen4exp.context_length=int:4096"

PROBE_N = 12          # greedy tokens compared per case
TOP_PROBS = 5         # top-k logprobs asked for at each of them
TOL_LOGPROB = 1e-3    # the most a restored logprob may move. A restore copies the state's floats, so this is slack
                      # for the different batch boundaries after the resume point - not room for a wrong state

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
FOX2 = "A keeper mended the lock on the old mill gate while the river ran high and cold. "
# ~1344 tokens: past --cache-tier-near-superseded-min-tokens (1024), so the release's own default decides the reap
HEAD = FOX * 80
HEAD2 = FOX2 * 80
# the medium head, for the cases that split the context across seats: a seat holds n_ctx / --parallel, and the
# record, the probe and the generation all have to fit in one
HEAD_M = FOX * 36
HEAD_M2 = FOX2 * 36
HEAD3 = "A ferryman stacked his oars in the shed by the lock house while the rain came down. " * 80

# the conversation's closing line, and the one a client that re-tokenizes its own reply sends instead: they agree
# up to the first noun, so the shared prefix runs to within a dozen tokens of the older record's tip
END_A = " The boat passed the old mill before the light failed."
END_B = " The barge passed the old mill before the light failed."
MORE = " Later that evening the keeper wrote all of it down in the log, line by line, until the lamp went out. "
TAIL = " And in the morning the river was still running. "
OTHER = "A passing remark, and the seat has to change hands."

RESTORED = re.compile(r"L2: restored\s+(\d+) tokens")
RESTORED_ROWS = re.compile(r"L2: restored\s+(\d+) tokens as (\d+) row group")
RESTORED_CKPT = re.compile(r"L2: restored (\d+) checkpoint state.*the newest at (\d+) tokens")
NEAR_REAPED = re.compile(r"reaped (\d+) near-superseded snapshot")
RELEASED_NEAR = re.compile(r"releasing a near-superseded snapshot of (\d+) tokens")
PUNCHED = re.compile(r"punched ([\d.]+) MiB")
CKPT_RESUME = re.compile(r"restored context checkpoint \(pos_min = (-?\d+), pos_max = (-?\d+), n_tokens = (\d+)")
PINNED = re.compile(r"pinned a context checkpoint at the end of the preamble \(n_tokens = (\d+)\)")


def needs_field(name: str) -> None:
    """a knob this release's server does not have is not a failure of the gate, it is a release without the path"""
    if not hasattr(ServerProcess, name):
        pytest.skip(f"this release has no {name}")


_FLAGS: dict = {}


def supports_flag(flag: str) -> bool:
    """whether this binary knows a flag, by its exact name - the help text of a release with only
    --cache-near-superseded-pct would otherwise read as the boolean that switches the rule on"""
    if flag not in _FLAGS:
        binary = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(
            os.environ.get("LLAMA_SERVER_BUILD_PATH", "build"), "bin", "llama-server")
        out = subprocess.run([binary, "--help"], capture_output=True, text=True).stdout
        _FLAGS[flag] = re.search(re.escape(flag) + r"(?![\w-])", out) is not None
    return _FLAGS[flag]


def make_server(cache_dir: str | None, log: str, **kw) -> ServerProcess:
    """the cache configuration the cases share: one seat, records whole (production's disk shape), a checkpoint
    trail below the tip so a restore has somewhere below the tip to come back to, no per-turn write-through"""
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = CTX
    sp.override_kv = OVERRIDE_KV
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    # the server's own -n is a ceiling on every request (be967b240), so a fixture that sets it below the length a
    # case compares measures the ceiling and not the restore: it has to be at least what the requests ask for
    sp.n_predict = PROBE_N
    sp.cache_ram = 64
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.cache_record_shape = "whole"
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.cache_spill_checkpoint_mib = 8
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    # the same cases under a flag set a release ships with, e.g. RESTORE_EQ_KNOBS="cache_hold_tip=true"
    for item in filter(None, os.environ.get("RESTORE_EQ_KNOBS", "").split(",")):
        k, v = item.split("=", 1)
        kw.setdefault(k, {"true": True, "false": False}.get(v, v))
    for k, v in kw.items():
        if not hasattr(sp, k):
            raise KeyError(f"no such server knob: {k}")
        setattr(sp, k, v)
    return sp


def cache_dir_of(tmp_path, tag: str) -> str:
    d = str(tmp_path / tag)
    os.makedirs(d, exist_ok=True)
    return d


def tok(server: ServerProcess, text: str, add_special: bool = False) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def greedy(server: ServerProcess, prompt: list, *, cache_prompt: bool = True, n_predict: int = PROBE_N,
           id_slot: int | None = None) -> dict:
    """one greedy answer with its top-k logprobs: temp 0, a fixed seed, and ignore_eos so the compared length is
    the requested one rather than wherever the dummy happened to stop"""
    data = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "ignore_eos": True,
        "return_tokens": True,
        "n_probs": TOP_PROBS,
        "cache_prompt": cache_prompt,
    }
    if id_slot is not None:
        data["id_slot"] = id_slot
    r = server.make_request("POST", "/completion", data=data)
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def _fresh_once(tmp_path, tag: str, prompt: list, **kw) -> dict:
    srv_kw = dict(kw)
    srv_kw["cache_ram"] = 0
    srv_kw["slot_save_path"] = None
    srv_kw["cache_tier_disk_mib"] = 0
    srv = make_server(None, str(tmp_path / f"fresh-{tag}.log"), **srv_kw)
    srv.start()
    try:
        return greedy(srv, prompt, cache_prompt=False, n_predict=srv_kw.pop("n_predict", PROBE_N))
    finally:
        srv.stop()


FRESH_FLOOR: dict = {}
MTP_ACCEPT: dict = {}


def _draft(body: dict) -> tuple:
    """(draft tokens, accepted tokens) over what this answer generated"""
    t = body.get("timings", {})
    return int(t.get("draft_n", 0) or 0), int(t.get("draft_n_accepted", 0) or 0)


def note_draft(got: dict, want: dict, label: str) -> None:
    """draft acceptance over the generated part, the restored seat against the fresh seat on the same prompt. Where
    the fresh side drafted at all, the restored side may not fall below it: acceptance that dies just after a restore
    while the target text stays fine is a stale draft, not a corruption. Where nothing drafted (the qwen4exp dummy
    carries qwen4exp.nextn_predict_layers but no ffn_next weights, and .test-models has no draft GGUF) the pair is
    recorded as 0/0 and no judgement is made on it."""
    rd, ra = _draft(got)
    fd, fa = _draft(want)
    MTP_ACCEPT[label] = (rd, ra, fd, fa)
    if fd > 0 and rd > 0:
        assert ra / rd >= fa / fd, (
            f"stale draft after restore: {label}: the restored seat accepted {ra} of {rd} drafted tokens where a "
            f"fresh seat on the same prompt accepted {fa} of {fd}")


def fresh_answer(tmp_path, tag: str, prompt: list, **kw) -> dict:
    """the reference: the same prompt on a server with nothing to restore from. --cache-ram 0 with no disk
    destination leaves the prompt cache unconstructed (server_context: disk_tier is false), and the request itself
    asks for no cache; a fresh process per reference so no earlier answer of this test's can be in it.

    It is built TWICE, by two separate cacheless servers, and the two must give the same answer: that agreement is
    the floor the restored comparison is judged against. A hybrid model drafting with MTP was measured diverging in
    text from token 22 between two fresh runs, so exact identity to a single reference would be noise there. No draft
    model is loaded here (speculative.types is none), so what this floor covers is the prefill itself."""
    a = _fresh_once(tmp_path, f"{tag}-1", prompt, **kw)
    b = _fresh_once(tmp_path, f"{tag}-2", prompt, **kw)
    FRESH_FLOOR[tag] = assert_equivalent(b, a, f"{tag} fresh vs fresh")
    return a


def assert_equivalent(got: dict, want: dict, label: str) -> float:
    """the gate: the same greedy tokens, and no top-k logprob moved more than TOL_LOGPROB. Entries are matched by
    id rather than by rank, because two near-tied candidates can come back in either order"""
    note_draft(got, want, label)
    g, w = got.get("completion_probabilities"), want.get("completion_probabilities")
    assert g is not None and w is not None, f"{label}: no probabilities in the answer"
    assert got["tokens"] == want["tokens"], (
        f"{label}: the answer is not the fresh prefill's. greedy ids\n  restored: {got['tokens']}\n"
        f"  fresh:    {want['tokens']}\n  first divergence at "
        f"{next((i for i, (a, b) in enumerate(zip(got['tokens'], want['tokens'])) if a != b), min(len(got['tokens']), len(want['tokens'])))}"
    )
    assert len(g) == len(w), f"{label}: {len(g)} positions of probabilities against the reference's {len(w)}"

    worst, where = 0.0, None
    for i, (gp, wp) in enumerate(zip(g, w)):
        assert gp["id"] == wp["id"], f"{label}: position {i}: sampled {gp['id']}, the fresh prefill sampled {wp['id']}"
        d = abs(gp["logprob"] - wp["logprob"])
        if d > worst:
            worst, where = d, f"position {i} token {wp['id']} (sampled)"
        for we in wp["top_logprobs"]:
            ge = next((x for x in gp["top_logprobs"] if x["id"] == we["id"]), None)
            if ge is None:
                # not offered this side: it can only have fallen out of the top k, and that is only allowed while
                # it is still within tolerance of what is offered at the same rank
                k = wp["top_logprobs"].index(we)
                assert k >= 1 and abs(we["logprob"] - gp["top_logprobs"][-1]["logprob"]) <= TOL_LOGPROB, (
                    f"{label}: position {i}: the fresh prefill's candidate {we['id']} (logprob {we['logprob']}) is "
                    f"not among the restored answer's top {TOP_PROBS} at all: "
                    f"{[(x['id'], x['logprob']) for x in gp['top_logprobs']]}")
                continue
            d = abs(ge["logprob"] - we["logprob"])
            if d > worst:
                worst, where = d, f"position {i} token {we['id']}"

    assert worst <= TOL_LOGPROB, (
        f"{label}: the largest top-logprob diff is {worst:.6g} at {where}, over the tolerance {TOL_LOGPROB}. "
        f"restored: {[(x['id'], x['logprob']) for x in g[0]['top_logprobs']]}")
    return worst


def read(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def l2_lines(text: str, tail: int = 3000) -> str:
    return "\n".join(l for l in text.splitlines() if "L2" in l or "checkpoint" in l)[-tail:]


def turn(server: ServerProcess, prompt: list, n_predict: int = 8) -> list:
    """one turn, and the token list the seat is left holding: prompt + what the model generated"""
    body = greedy(server, prompt, n_predict=n_predict)
    return prompt + body["tokens"]


def settle(server: ServerProcess) -> None:
    """the record is written by the loop after the reply has already returned, so a handoff to a new process has to
    let that land: without this a restart can find a half-written conversation (measured: 320 of 1373 tokens)"""
    time.sleep(1.0)


# ------------------------------------------------------------------------------------ the paths


def test_same_seat_reuse_answers_like_a_fresh_prefill(tmp_path):
    """The cheapest path: the conversation never left its seat and the next prompt extends it. Proof it is the path
    that answered: the seat reused almost the whole prompt, so almost nothing was prefilled."""
    cache = cache_dir_of(tmp_path, "seat")
    log = str(tmp_path / "seat.log")
    server = make_server(cache, log)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        probe = rec + tok(server, TAIL)
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"precondition: the seat reused only {timings['cache_n']} of the {len(rec)} cached tokens, so this case "
        f"measured a prefill and not a restore: {timings}")

    want = fresh_answer(tmp_path, "seat", probe)
    assert_equivalent(got, want, "same-seat reuse")


def test_ram_tier_restore_answers_like_a_fresh_prefill(tmp_path):
    """The RAM tier alone (--cache-ram with no disk destination): the conversation loses its seat to another one and
    comes back out of RAM. Proof it is the tier and not the disk: no record was ever written, and the seat had been
    handed to a different conversation in between."""
    log = str(tmp_path / "ram.log")
    server = make_server(None, log, cache_ram=64)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        # another conversation takes the seat: the first is left in the tier, not on disk
        greedy(server, tok(server, OTHER, add_special=True), cache_prompt=False, n_predict=4)
        probe = rec + tok(server, TAIL)
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log)
    assert "L2: restored" not in text, (
        f"precondition: something was read off the disk, so this case did not measure the RAM tier:\n{l2_lines(text)}")
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"precondition: the tier gave back {timings['cache_n']} of {len(rec)} tokens, so the prompt was prefilled "
        f"rather than restored: {timings}")

    want = fresh_answer(tmp_path, "ram", probe)
    assert_equivalent(got, want, "RAM tier restore")


@pytest.mark.parametrize("shape", ["whole", "grouped"])
def test_restart_restore_answers_like_a_fresh_prefill(tmp_path, shape):
    """(a) A multi-turn conversation, its records on disk, a restart, and the next turn served from them - the two
    record shapes production runs. Proof: the record read is named in the new process's log."""
    cache = cache_dir_of(tmp_path, f"restart-{shape}")
    log_w = str(tmp_path / f"restart-{shape}-write.log")
    grouped = shape == "grouped"

    server = make_server(cache, log_w, cache_record_shape=shape,
                         cache_group_tokens=32 if grouped else 0,
                         cache_wt_tokens=32 if grouped else 0)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        rec = turn(server, rec + tok(server, TAIL))
        probe = rec + tok(server, MORE)
        settle(server)
    finally:
        server.stop()

    log_r = str(tmp_path / f"restart-{shape}-read.log")
    server = make_server(cache, log_r, cache_record_shape=shape,
                         cache_group_tokens=32 if grouped else 0,
                         cache_wt_tokens=32 if grouped else 0)
    server.start()
    try:
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log_r)
    m = RESTORED_ROWS.search(text) if grouped else RESTORED.search(text)
    assert m, f"precondition: nothing was restored from the disk after the restart:\n{l2_lines(text)}"
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"the restored seat holds {timings['cache_n']} of the {len(rec)} tokens the records cover: {timings}")

    want = fresh_answer(tmp_path, f"restart-{shape}", probe)
    assert_equivalent(got, want, f"restart restore ({shape})")


def test_eviction_restore_answers_like_a_fresh_prefill(tmp_path):
    """The disk tier reached by eviction rather than by a restart: a second conversation takes the only seat, the
    first is written down, and a third request brings it back. Proof: the spill line and then the read of it."""
    cache = cache_dir_of(tmp_path, "evict")
    log = str(tmp_path / "evict.log")
    server = make_server(cache, log, cache_ram=4)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        other_head = tok(server, HEAD2, add_special=True)
        turn(server, other_head + tok(server, END_B))
        probe = rec + tok(server, TAIL)
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log)
    assert "L2: spilled" in text or "L2: wrote through" in text, (
        f"precondition: the evicted conversation never reached the disk:\n{l2_lines(text)}")
    assert RESTORED.search(text), (
        f"precondition: the evicted conversation was not read back:\n{l2_lines(text)}")
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"the conversation came back with {timings['cache_n']} of {len(rec)} tokens: {timings}")

    want = fresh_answer(tmp_path, "evict", probe)
    assert_equivalent(got, want, "eviction restore")


def test_idle_write_then_restore_answers_like_a_fresh_prefill(tmp_path):
    """The idle safety net: a conversation nobody pushes out and nobody comes back for is written once it has been
    idle long enough, and that record is what a later request restores. Two seats so the first is not evicted.
    Proof: the tier's own trigger counter says the write came from the idle clock."""
    cache = cache_dir_of(tmp_path, "idle")
    log = str(tmp_path / "idle.log")
    # where the release has a write policy, it is set to idle so the trigger counter proves which clock wrote; where
    # it does not, the record reaches the disk at the end of the turn and the same question is asked of that record
    policy = {"cache_write": "idle"} if hasattr(ServerProcess, "cache_write") else {}
    server = make_server(cache, log, cache_ram=64, n_slots=2, n_ctx=2 * CTX,
                         override_kv="qwen4exp.context_length=int:8192",
                         idle_write_seconds=1, server_metrics=True, **policy)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        # keep the loop turning on the other seat; nothing here shares the first conversation's tokens
        for _ in range(6):
            time.sleep(0.4)
            greedy(server, tok(server, OTHER), n_predict=2)
        m = server_metrics(server)
        probe = rec + tok(server, TAIL)
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    if policy:
        assert m.get('llamacpp:cache_write_trigger_bytes_total{trigger="idle"}', 0.0) > 0.0, (
            f"precondition: the idle clock wrote nothing, so this case measured no idle record: {m}")
    else:
        assert m.get('llamacpp:cache_write_bytes_total{kind="main"}', 0.0) > 0.0, (
            f"precondition: nothing reached the disk, so there was no record for a later request to read back: {m}")
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"the conversation was not served from what the idle clock wrote: {timings}")

    want = fresh_answer(tmp_path, "idle", probe)
    assert_equivalent(got, want, "idle-write restore")


def test_peer_record_restore_answers_like_a_fresh_prefill(tmp_path):
    """A replica reads the other replica's directory: the record was written by another process, into another
    directory, and this one restores from it read-only. Proof: the read names a file under the peer's dir."""
    own = cache_dir_of(tmp_path, "peer-own")
    peer = cache_dir_of(tmp_path, "peer-other")
    log_w = str(tmp_path / "peer-write.log")

    server = make_server(peer, log_w)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A))
        probe = rec + tok(server, TAIL)
        settle(server)
    finally:
        server.stop()

    log_r = str(tmp_path / "peer-read.log")
    server = make_server(own, log_r, cache_disk_peer=[peer], cache_peer_refresh_ms=200)
    server.start()
    try:
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log_r)
    m = RESTORED.search(text)
    assert m and peer in text, (
        f"precondition: the peer's record was not the thing restored:\n{l2_lines(text)}")
    assert timings["cache_n"] >= 0.9 * len(rec), (
        f"the peer record gave back {timings['cache_n']} of {len(rec)} tokens: {timings}")

    want = fresh_answer(tmp_path, "peer", probe)
    assert_equivalent(got, want, "peer record restore")


def near_on() -> dict:
    """the near rule ships off: these cases turn it on where the release has it, to test what it does"""
    return {"cache_near_superseded": 95} if supports_flag("--cache-tier-near-superseded") else {}


def test_near_prefixed_records_survive_a_restart(tmp_path):
    """(b) The shape every letibot turn leaves: the client re-tokenizes the reply it re-sends, so turn N's record and
    turn N+1's share 95% of the older one's tokens and neither is a prefix of the other. The release's own default
    rule decides whether the older file lives; either way BOTH prompts must still be answered exactly as a fresh
    prefill answers them."""
    cache = cache_dir_of(tmp_path, "near-restart")
    log_w = str(tmp_path / "near-restart-write.log")

    server = make_server(cache, log_w, **near_on())
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)
        newer = head + tok(server, END_B) + tok(server, MORE)
        rec_older = turn(server, older)
        rec_newer = turn(server, newer)
        settle(server)
    finally:
        server.stop()

    lcp = len(head)
    assert 0.95 <= lcp / len(rec_older) < 1.0, (
        f"precondition: the older record ({len(rec_older)} tokens) shares {lcp} of them, which is not the near "
        f"shape this case is about")
    assert len(rec_newer) > len(rec_older), (
        f"precondition: the near-prefix must be the longer record: {len(rec_newer)} vs {len(rec_older)}")
    assert len(rec_older) >= 1024, f"precondition: {len(rec_older)} tokens is under the near rule's floor"

    log_r = str(tmp_path / "near-restart-read.log")
    server = make_server(cache, log_r, **near_on())
    server.start()
    try:
        got_older = greedy(server, rec_older)
        swap = greedy(server, tok(server, OTHER), cache_prompt=False, n_predict=2)
        got_newer = greedy(server, rec_newer)
    finally:
        server.stop()

    text = read(log_r)
    assert RESTORED.search(text), f"precondition: nothing was restored after the restart:\n{l2_lines(text)}"
    assert got_older["timings"]["cache_n"] > 0, (
        f"the older prompt was not served from the surviving record: {got_older['timings']}\n{l2_lines(text)}")
    assert got_newer["timings"]["cache_n"] > 0, (
        f"the longer prompt was not served from its own record: {got_newer['timings']}\n{l2_lines(text)}")

    want_older = fresh_answer(tmp_path, "near-a", rec_older)
    want_newer = fresh_answer(tmp_path, "near-b", rec_newer)
    assert_equivalent(got_older, want_older, "near-prefixed pair after the startup reap, the older prompt")
    assert_equivalent(got_newer, want_newer, "near-prefixed pair after the startup reap, the longer prompt")


def test_near_prefixed_release_under_a_small_disk_budget(tmp_path):
    """(c) The same pair with no restart: the longer record lands and the runtime release calls the older one a
    dead depth, while the disk is under budget so the tier is punching while that happens. The states and rows the
    dead record held are the ones a restore of its prompt still needs, and this is where losing them shows up."""
    cache = cache_dir_of(tmp_path, "near-trim")
    log = str(tmp_path / "near-trim.log")
    if not supports_flag("--cache-tier-near-superseded"):
        pytest.skip("this release's release_superseded has no near branch, so there is nothing to force here")

    server = make_server(cache, log, **near_on(), cache_ram=0, cache_tier_disk_mib=4, cache_spill_checkpoint_mib=2)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        older = head + tok(server, END_A)
        newer = head + tok(server, END_B) + tok(server, MORE)
        rec_older = turn(server, older)
        greedy(server, tok(server, OTHER), cache_prompt=False, n_predict=2)
        rec_newer = turn(server, newer)
        # the write and the release it makes both land after the reply returns
        greedy(server, tok(server, OTHER), cache_prompt=False, n_predict=2)

        got_older = greedy(server, rec_older)
        greedy(server, tok(server, OTHER), cache_prompt=False, n_predict=2)
        got_newer = greedy(server, rec_newer)
    finally:
        server.stop()

    text = read(log)
    assert RELEASED_NEAR.search(text), (
        f"precondition: the runtime release never called the older record a near-superseded depth of the new one "
        f"(a release without that rule cannot be tested here):\n{l2_lines(text)}")
    assert PUNCHED.search(text), (
        f"precondition: the 4 MiB budget never made the tier punch anything:\n{l2_lines(text)}")
    assert got_older["timings"]["cache_n"] > 0, (
        f"the older prompt found nothing to restore after the release and the punch: {got_older['timings']}\n"
        f"{l2_lines(text)}")

    want_older = fresh_answer(tmp_path, "trim-a", rec_older)
    want_newer = fresh_answer(tmp_path, "trim-b", rec_newer)
    assert_equivalent(got_older, want_older, "near-superseded release under a small disk budget, the older prompt")
    assert_equivalent(got_newer, want_newer, "near-superseded release under a small disk budget, the longer prompt")


def test_restore_below_the_shared_prefix_answers_like_a_fresh_prefill(tmp_path):
    """(d) A recurrent model resumes at a checkpoint state, never at a position. A prompt that diverges inside a
    cached conversation must come back at the deepest state the record carries BELOW the shared prefix and prefill
    only what is above it - and say exactly what a fresh prefill says."""
    cache = cache_dir_of(tmp_path, "below")
    log_w = str(tmp_path / "below-write.log")

    server = make_server(cache, log_w)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        rec = turn(server, head + tok(server, END_A), n_predict=16)
        # shorter than the record and diverging near its tip: the request comes back at a state below the split
        probe = head + tok(server, END_B)
        settle(server)
    finally:
        server.stop()

    lcp = len(head)
    assert len(probe) < len(rec) and 0.9 <= lcp / len(rec) < 1.0, (
        f"precondition: the probe shares {lcp} of the record's {len(rec)} tokens, which is not a divergence near "
        f"its tip")

    log_r = str(tmp_path / "below-read.log")
    server = make_server(cache, log_r)
    server.start()
    try:
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log_r)
    m = RESTORED.search(text)
    assert m, f"precondition: nothing was restored:\n{l2_lines(text)}"
    assert 0 < timings["cache_n"] < lcp, (
        f"the restore resumed at {timings['cache_n']} tokens where the prompt parts from the record at {lcp}: a "
        f"recurrent restore must come back at a state below the shared prefix, never at or past it "
        f"(a state above the divergence is a different conversation)\n{l2_lines(text)}")

    want = fresh_answer(tmp_path, "below", probe)
    assert_equivalent(got, want, "restore from a checkpoint below the shared prefix")


def test_in_slot_checkpoint_after_a_divergence_answers_like_a_fresh_prefill(tmp_path):
    """The same rewind one seat deeper: the conversation never left its seat, the next prompt diverges inside it,
    and the seat comes back at one of its own context checkpoints. Proof: the checkpoint resume line, and that it
    landed below the divergence."""
    log = str(tmp_path / "inslot.log")
    server = make_server(None, log, cache_ram=64)
    server.start()
    try:
        head = tok(server, HEAD, add_special=True)
        turn(server, head + tok(server, END_A), n_predict=12)
        probe = head + tok(server, END_B) + tok(server, MORE)
        got = greedy(server, probe)
        timings = got["timings"]
    finally:
        server.stop()

    text = read(log)
    m = CKPT_RESUME.search(text)
    assert m, f"precondition: the seat never came back at a context checkpoint:\n{l2_lines(text)}"
    assert 0 < timings["cache_n"] < len(head), (
        f"the in-slot checkpoint resume landed at {timings['cache_n']} tokens, not below the divergence at "
        f"{len(head)}: {timings}")

    want = fresh_answer(tmp_path, "inslot", probe)
    assert_equivalent(got, want, "in-slot checkpoint after a divergence")


def test_a_restore_under_a_concurrent_generation_answers_like_a_fresh_prefill(tmp_path):
    """(e) The production shape: one seat decoding healthy while another restores a whole record and then rewinds to
    an in-record checkpoint. Three seats, a RAM tier small enough that entries shed their checkpoint states, and a
    disk budget small enough that the tier punches while this is going on. Both answers are compared with a fresh
    prefill of the same prompt under the same seed.

    The disk tier trims by last use and never at shutdown, so the budget is crossed at startup: a third, older
    conversation puts the reader over 6 MiB and the reader's trim takes it (no recent-use window) and punches its
    checkpoint states while A and B are served."""
    cache = cache_dir_of(tmp_path, "concurrent")
    log_w = str(tmp_path / "concurrent-write.log")
    # 64 tokens: the record plus the probe plus the generation has to fit in one seat (n_ctx / --parallel). The
    # server's own --n-predict is a ceiling on every request (be967b240), so the fixture has to ask for the ceiling
    # the reference gets, or this case measures the ceiling instead of the restore
    gen_n = 64
    kw = dict(n_slots=3, n_ctx=3 * CTX, override_kv="qwen4exp.context_length=int:8192",
              cache_ram=2, cache_tier_disk_mib=6, cache_spill_checkpoint_mib=2, n_predict=gen_n)

    server = make_server(cache, log_w, **kw)
    server.start()
    try:
        head_a = tok(server, HEAD, add_special=True)
        head_b = tok(server, HEAD2, add_special=True)
        turn(server, tok(server, HEAD3, add_special=True) + tok(server, END_A))   # the oldest: what the trim takes
        rec_a = turn(server, head_a + tok(server, END_A))
        rec_b = turn(server, head_b + tok(server, END_B))
        probe_a = rec_a + tok(server, TAIL)
        probe_b = head_b + tok(server, END_A) + tok(server, MORE)   # diverges inside B's record
        settle(server)
    finally:
        server.stop()

    log_r = str(tmp_path / "concurrent-read.log")
    server = make_server(cache, log_r, extra_args=["--cache-tier-trim-recent-min", "0"], **kw)
    server.start()
    out = {}

    def gen_long():
        out["a"] = greedy(server, probe_a, n_predict=gen_n, id_slot=0)

    t = threading.Thread(target=gen_long)
    try:
        t.start()
        time.sleep(0.15)
        got_b = greedy(server, probe_b, n_predict=PROBE_N, id_slot=1)
        t.join(timeout=300)
        got_a = out.get("a")
        assert got_a is not None, "the long generation on seat 0 never returned"
    finally:
        server.stop()

    text = read(log_r)
    assert RESTORED.search(text), f"precondition: neither seat restored anything:\n{l2_lines(text)}"
    assert 0 < got_b["timings"]["cache_n"] <= len(head_b), (
        f"seat 1 did not come back at a checkpoint below the tip of its record and at or above the divergence at "
        f"{len(head_b)} tokens: {got_b['timings']}\n{l2_lines(text)}")
    assert PUNCHED.search(text), (
        f"precondition: the 6 MiB budget never made the tier punch:\n{l2_lines(text)}")

    want_a = fresh_answer(tmp_path, "conc-a", probe_a, n_slots=3, n_ctx=3 * CTX,
                          override_kv="qwen4exp.context_length=int:8192", n_predict=gen_n)
    assert len(want_a["tokens"]) == gen_n, (
        f"precondition: the cacheless reference gave {len(want_a['tokens'])} of {gen_n} tokens, so the comparison "
        f"below asks for a length the model itself will not produce: {want_a['timings']}")
    assert len(got_a["tokens"]) == gen_n, (
        f"the restored seat stopped after {len(got_a['tokens'])} of the {gen_n} tokens it was asked for "
        f"(stop_type {got_a.get('stop_type')}, truncated {got_a.get('truncated')}) where the same prompt on a "
        f"cacheless server ran the whole {gen_n}: {got_a['timings']}")
    assert_equivalent(got_a, want_a, "the seat that kept generating while another restored and rewound")
    want_b = fresh_answer(tmp_path, "conc-b", probe_b, n_slots=3, n_ctx=3 * CTX,
                          override_kv="qwen4exp.context_length=int:8192")
    assert_equivalent(got_b, want_b, "the seat that restored a record and rewound below its tip")


def test_a_sequence_pushed_out_at_the_pool_wall_answers_like_a_fresh_prefill(tmp_path):
    """The pool at its wall: three conversations over two seats, a RAM tier small enough that entries shed their
    states and a disk budget small enough that the tier is reclaiming while this happens. Each conversation is then
    asked again, and whichever of them came back through a suspend, an eviction or a fresh prefill must say what a
    cacheless server says."""
    cache = cache_dir_of(tmp_path, "wall")
    log = str(tmp_path / "wall.log")
    server = make_server(cache, log, n_slots=2, n_ctx=2 * CTX, cache_ram=2, cache_tier_disk_mib=8,
                         cache_spill_checkpoint_mib=2)
    server.start()
    endings = [END_A, END_B, END_A]
    try:
        recs, probes = [], []
        for i, head_text in enumerate((HEAD, HEAD2, HEAD3)):
            recs.append(turn(server, tok(server, head_text, add_special=True) + tok(server, endings[i])))
            greedy(server, tok(server, OTHER), cache_prompt=False, n_predict=2)   # the seat changes hands
        probes = [r + tok(server, TAIL) for r in recs]
        got = [greedy(server, p) for p in probes]
    finally:
        server.stop()

    text = read(log)
    assert RESTORED.search(text) or "suspend" in text.lower(), (
        f"precondition: nothing was pushed out and brought back, so this case measured three first answers:\n"
        f"{l2_lines(text)}")

    for i, (g, p) in enumerate(zip(got, probes)):
        want = fresh_answer(tmp_path, f"wall-{i}", p)
        assert_equivalent(g, want, f"conversation {i} answered after the pool wall pushed it out "
                                   f"(cache_n {g['timings']['cache_n']} of {len(recs[i])})")


# runs last: it reports what every case above measured


def test_the_fresh_reference_is_bit_stable():
    """what the comparisons are judged against, printed for the record: the fresh-vs-fresh logprob floor of every
    case, and the drafted / accepted token counts of each restored answer against its fresh one. A non-zero floor
    means the tolerance is not slack, it is the whole of the difference; a 0/0 draft pair means nothing drafted."""
    print("\n[restore-equivalence] fresh-vs-fresh floor, per case:", flush=True)
    for tag, worst in sorted(FRESH_FLOOR.items()):
        print(f"  floor {tag}: {worst:.6g}", flush=True)
    print("[restore-equivalence] draft acceptance, restored vs fresh (draft_n, accepted):", flush=True)
    for label, (rd, ra, fd, fa) in sorted(MTP_ACCEPT.items()):
        print(f"  draft {label}: restored {ra}/{rd}, fresh {fa}/{fd}", flush=True)
    assert FRESH_FLOOR, "no case measured a floor, so nothing above ran"
    assert all(w == 0.0 for w in FRESH_FLOOR.values()), FRESH_FLOOR


def server_metrics(server: ServerProcess) -> dict:
    r = server.make_request("GET", "/metrics")
    assert r.status_code == 200, r.body
    out = {}
    for line in r.body.splitlines():
        if line.startswith("llamacpp:"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out
