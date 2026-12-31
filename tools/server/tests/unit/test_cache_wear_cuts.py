import glob
import os
import re
import time

import pytest
from utils import *

# [wear] three cuts to what the disk tier writes, each behind its own flag, none of them allowed to lose a restore.
#
# The shape they come from is a 38-minute production window (rel-26, one hybrid qwen4exp replica): 78,813 MiB
# written, of which 39,027 MiB was checkpoint state and 18.6 GiB of that was a state the checkpoint store had
# already held and lost. The mechanism is a chain: a conversation's longer record supersedes the shorter one, the
# shorter one was the only record naming some of its states, the punch takes those bytes, and the next record of
# the same conversation - whose trail reaches the same depths - writes them again. 148 of the 311 states written in
# that window were such rewrites, and the store's own group count grew by 163.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

# the two --cache-tier-record-at-tip tests are about how a reply-end record is shaped for a model whose state is
# per-token rows: a window-aligned cut is still a state the seat can resume from, so the flag still decides
# between a window record the release supersedes and a tip record it adopts. A hybrid's reply-end record always
# reaches its tip (its recurrent state lives at one position), so the flag has nothing to decide there.
DENSE_REPO_DIR = "models--ggml-org-dev--test-model-stories260K"
DENSE_ALIAS = "tinyllama-2"


def dense_model_file() -> str | None:
    """the suite's cached copy of the dense preset, or None. With --offline an uncached --hf-repo is a server that
    dies at load, which reads as a regression when it is the box"""
    cache = os.environ.get("LLAMA_CACHE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "tmp")
    hits = sorted(glob.glob(os.path.join(cache, DENSE_REPO_DIR, "snapshots", "*", "*.gguf")))
    return hits[0] if hits else None

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 8

# what a record says its checkpoint states cost: states named, states the store had never seen, MiB behind them
NAMED_NEW = re.compile(r"\+\s+(\d+) checkpoint state\(s\) named, (\d+) new, ([0-9.]+) MiB written")
# a record that died under a longer one of the same conversation, and the punch that takes what it named
SUPERSEDED = re.compile(r"releasing a superseded snapshot of (\d+) tokens")
PUNCHED_CKPT = re.compile(r"punched [0-9.]+ MiB of checkpoint states no record names")
RECORD = re.compile(r"L2: (?:wrote through|spilled|mirrored)\s+(\d+) tokens")
ADOPTED = re.compile(r"adopted the write-through file of (\d+) tokens")
RESTORED_CKPT = re.compile(r"L2: restored (\d+) checkpoint state")
RESTORED = re.compile(r"restored \d+ tokens? from prompt cache")


def make_server(cache_dir: str, log: str, dense: bool = False, **kw) -> ServerProcess:
    model = MODEL
    if dense:
        model = dense_model_file()
        if model is None:
            pytest.skip(f"{DENSE_REPO_DIR} is not in the test cache; run the suite once without LLAMA_TESTS_SKIP_LOAD_ALL")
    if not os.path.exists(model):
        pytest.skip(f"test model not available: {model}")

    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = DENSE_ALIAS if dense else "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 1024
    # the dummy is trained at 256 tokens and the server caps a seat at that, which is too short for a conversation
    # to chain several records over its own earlier ones - the shape these tests are about
    sp.override_kv = None if dense else "qwen4exp.context_length=int:2048"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 16
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    # these tests measure the punch and the trail-keep pin, which act on the store's reference count of a state: with
    # [ckpt-tier] on the tier's own pin holds every state a live checkpoint names, so nothing is punched at all
    sp.cache_ckpt_tier = False
    # no disk budget: with one, a punch waits for the dead part to reach a slice of the limit, and these tests are
    # about what a punch takes back, not about whether the budget asked for it in time
    sp.cache_tier_disk_mib = -1
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int | None = None) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": server.n_predict if n_predict is None else n_predict,
        "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def read(log: str) -> str:
    with open(log) as f:
        return f.read()


def ckpt(text: str) -> dict:
    """what the checkpoint store was asked for and what it had to write, over one run"""
    named = [(int(m[0]), int(m[1]), float(m[2])) for m in NAMED_NEW.findall(text)]
    return {
        "passes":   len(named),
        "named":    sum(n for n, _, _ in named),
        "new":      sum(k for _, k, _ in named),
        "mib":      round(sum(b for _, _, b in named), 3),
        "recs":     len(RECORD.findall(text)),
        "superseded": len(SUPERSEDED.findall(text)),
        "punched":  len(PUNCHED_CKPT.findall(text)),
        "adopted":  len(ADOPTED.findall(text)),
    }


def turn_grow(server: ServerProcess, prompt: str, turn: int) -> str:
    body = complete(server, prompt)
    # long enough that a turn's own prefill crosses more than one write-through boundary: a hybrid model's record
    # sits at its state's position, so the chain of records a conversation supersedes comes from the snapshots its
    # prefill passes write, not from a window-aligned reply-end record (that one a hybrid no longer writes)
    return prompt + body["content"] + FILLER + f" Turn {turn}."


FILLER = ("Filler for the turn, the river went on and a boat passed by the far bank while the light faded. "
          "A heron stood in the shallows and did not move. ")


# the shape that makes a small hybrid model behave like the production tier: the seat holds more checkpoints than a
# record may carry (one MiB of budget at 0.17 MiB a state, five of eight), so the tip-relative thinning and the
# doubling ladder land on different depths as the conversation grows, and the depths only the older record named
# lose their namer and get punched. Write-through on, as in production: the chain is what the prefill's snapshots
# write. Measured over 12 and 16 turns: 17 and 22 records superseded, 12 and 16 punches
CUT1 = dict(n_ctx_checkpoints=8, checkpoint_grid=32, checkpoint_min_step=16,
            cache_spill_checkpoint_mib=1, cache_wt_tokens=32, n_ctx=2048)


def drive_conversation(cache_dir: str, log: str, turns: int = 8, **kw) -> dict:
    """one process, one conversation, `turns` turns: the shape production is in, where a conversation's records
    chain over one another inside a live tier and each new one supersedes the one before it"""
    server = make_server(cache_dir, log, **kw)
    server.start()
    prompt = PROMPT
    try:
        for turn in range(turns):
            prompt = turn_grow(server, prompt, turn)
        time.sleep(0.8)   # the write lands on its own thread and the loop applies it
    finally:
        server.stop()
    return ckpt(read(log))


def test_a_record_supersedes_shorter_ones_and_their_states_get_punched(tmp_path):
    """The premise of the cut, stated as a test: in a live tier a growing conversation supersedes its own earlier
    records, and the states only those records named are punched. Without a pin the next record writes them back."""
    cache = str(tmp_path / "base")
    os.makedirs(cache)

    got = drive_conversation(cache, str(tmp_path / "base.log"), turns=12, **CUT1)

    assert got["recs"] >= 8, f"the conversation wrote too few records to chain: {got}"
    assert got["superseded"] >= 4, f"no chain of superseded records to punch: {got}"
    assert got["punched"] >= 1, f"nothing was punched, so there is no rewrite to prevent: {got}"


def test_holding_a_superseded_records_states_saves_the_rewrite(tmp_path):
    """--cache-tier-ckpt-trail-keep N: the successor record holds the states its predecessor named, so the punch leaves
    them alone and the next record of the conversation names bytes the store already has. Same depths named - the
    resume points are unchanged - fewer bytes written."""
    a = str(tmp_path / "base")
    b = str(tmp_path / "kept")
    os.makedirs(a)
    os.makedirs(b)

    base = drive_conversation(a, str(tmp_path / "base.log"), turns=16, **CUT1)
    kept = drive_conversation(b, str(tmp_path / "kept.log"), turns=16, cache_ckpt_trail_keep=8, **CUT1)

    assert base["punched"] >= 1, f"precondition: nothing was punched, the cut has nothing to prevent: {base}"
    # the pin is what the punch is looking for: with it held, no checkpoint state is left unreferenced by a record
    assert kept["punched"] == 0, (
        f"a state a superseded record named was still punched, so the pin did not reach it: {kept} vs {base}")
    assert kept["new"] < base["new"], (
        f"holding the trail wrote no fewer states: {kept} vs {base}")
    assert kept["mib"] < base["mib"], (
        f"holding the trail wrote no fewer bytes: {kept} vs {base}")
    # coverage: the same resume points, so a record never names fewer states than it used to
    assert kept["named"] >= base["named"], (
        f"holding the trail named fewer checkpoint states than before, so a restore lost a resume point: "
        f"{kept} vs {base}")
    assert kept["recs"] >= 8, f"the conversation stopped writing records: {kept}"


def test_a_restored_conversation_still_restores_with_the_trail_held(tmp_path):
    """The constraint the cut is judged by: a divergent request after a restart resumes from the disk with at least
    as many checkpoint states below its tip as it did before the flag."""
    a = str(tmp_path / "base")
    b = str(tmp_path / "kept")
    os.makedirs(a)
    os.makedirs(b)

    prompts = {}
    for name, cache, kw in (("base", a, dict(CUT1)), ("kept", b, dict(CUT1, cache_ckpt_trail_keep=3))):
        server = make_server(cache, str(tmp_path / f"{name}.log"), **kw)
        server.start()
        prompt = PROMPT
        try:
            for turn in range(10):
                prompt = turn_grow(server, prompt, turn)
            time.sleep(0.8)
        finally:
            server.stop()
        prompts[name] = prompt[:-30] + " So the fox went home. "

    out = {}
    for name, cache in (("base", a), ("kept", b)):
        log = str(tmp_path / f"{name}-restart.log")
        server = make_server(cache, log, **CUT1)
        server.start()
        try:
            body = complete(server, prompts[name])
            out[name] = (body["timings"]["cache_n"], len(RESTORED_CKPT.findall(read(log))))
        finally:
            server.stop()

    assert out["base"][0] > 0, f"precondition: the baseline restored nothing: {out}"
    assert out["kept"][0] > 0, f"with the trail held the conversation no longer restores: {out}"
    assert out["kept"][1] >= out["base"][1], (
        f"the restart found fewer checkpoint states with the trail held: {out}")


def test_a_closed_ckpt_interval_still_names_the_states_the_store_holds(tmp_path):
    """--cache-tier-ckpt-interval-names: a closed --cache-tier-ckpt-tokens gate used to return an empty list, which stopped the
    *naming* as well as the writing - and naming a state the store holds costs no bytes at all. So the interval was
    a coverage cliff that bought nothing. With the flag the records keep their resume points and write no more."""
    a = str(tmp_path / "closed")
    b = str(tmp_path / "closed-named")
    os.makedirs(a)
    os.makedirs(b)

    # an interval no conversation of this size ever reaches: the gate closes after the first state
    base = drive_conversation(a, str(tmp_path / "closed.log"), cache_ckpt_tokens=100000,
                              cache_ckpt_interval_names=False)
    kept = drive_conversation(b, str(tmp_path / "closed-named.log"), cache_ckpt_tokens=100000,
                             cache_ckpt_interval_names=True)

    assert base["new"] > 0, f"precondition: no state was written at all, so the gate never opened: {base}"
    assert kept["new"] > 0, f"precondition: a fresh cache wrote no checkpoint state: {kept}"
    # naming a state the store already holds copies nothing, so the flag may write fewer states and never more - and
    # the bytes per state it does write are the same, which is what "naming is free" means. Measured over 8 turns:
    # 18 states named and 1 written, against 31 named and 18 written without the flag
    assert kept["new"] <= base["new"], (
        f"naming stored states wrote more of them than before: {kept} vs {base}")
    assert kept["mib"] / kept["new"] == pytest.approx(base["mib"] / base["new"], abs=1e-3), (
        f"the write cost per state changed, so naming was not free: {kept} vs {base}")
    # the flag reaches the naming: every record names at least one state the store holds, with the gate shut. The
    # count without the flag is higher only because that path also names what earlier records named
    assert kept["named"] >= kept["passes"], (
        f"with the gate closed the records named nothing, so the flag did not reach the naming: {kept} vs {base}")
    assert kept["passes"] > 0, f"no record carried a checkpoint trail: {kept} vs {base}"


def test_the_reply_end_record_covers_the_tip_and_the_release_adopts_it(tmp_path):
    """--cache-tier-record-at-tip: the record a reply ends with used to stop at the last whole window, so the release a
    second later wrote the conversation again - a full state, a trail, and a superseded file on the way. With the
    flag the reply-end record reaches the tip and the release adopts that file."""
    def two_conversations(cache: str, log: str, **kw) -> dict:
        server = make_server(cache, log, dense=True, cache_wt_tokens=0, **kw)
        server.start()
        try:
            first = complete(server, PROMPT)
            time.sleep(0.5)
            # a different conversation takes the seat: the first one is saved on its way out
            complete(server, "A totally different conversation about mountains and cold weather.")
            time.sleep(0.8)
        finally:
            server.stop()
        return {"recs": RECORD.findall(read(log)), "adopted": ADOPTED.findall(read(log)),
                "superseded": SUPERSEDED.findall(read(log))}

    a = str(tmp_path / "pair")
    b = str(tmp_path / "tip")
    os.makedirs(a)
    os.makedirs(b)

    base = two_conversations(a, str(tmp_path / "pair.log"))
    kept = two_conversations(b, str(tmp_path / "tip.log"), cache_record_at_tip=True)

    assert base["adopted"] == [], f"precondition: the release already adopts a grouped record: {base}"
    assert base["superseded"], f"precondition: the release did not supersede the reply-end record: {base}"

    assert kept["adopted"], (
        f"the release wrote the conversation a second time instead of adopting the tip record: "
        f"{kept} vs {base}")
    assert not kept["superseded"], (
        f"a record was still superseded by the release's own write: {kept} vs {base}")
    # the reply-end record is now the deeper of the two shapes it could take
    assert max(int(x) for x in kept["recs"]) >= max(int(x) for x in base["recs"]), (
        f"the tip record is not deeper than the window-aligned one: {kept} vs {base}")


def test_a_tip_record_still_restores_a_conversation(tmp_path):
    """The same constraint as the other cuts: the tip record has a tail section and no second record behind it, and
    a restart has to bring the conversation back from it."""
    a = str(tmp_path / "pair")
    b = str(tmp_path / "tip")
    os.makedirs(a)
    os.makedirs(b)

    for name, cache, kw in (("base", a, {}), ("tip", b, {"cache_record_at_tip": True})):
        server = make_server(cache, str(tmp_path / f"{name}.log"), dense=True, cache_wt_tokens=0, **kw)
        server.start()
        try:
            complete(server, PROMPT)
            time.sleep(0.5)
            complete(server, "A totally different conversation about mountains and cold weather.")
            time.sleep(0.8)
        finally:
            server.stop()

    for name, cache in (("base", a), ("tip", b)):
        log = str(tmp_path / f"{name}-restart.log")
        server = make_server(cache, log, dense=True, cache_wt_tokens=0)
        server.start()
        try:
            body = complete(server, PROMPT)
            assert body["timings"]["cache_n"] > 0, (
                f"{name}: the conversation did not come back from its records: {body['timings']}")
        finally:
            server.stop()
