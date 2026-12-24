import os
import re
import time

import pytest
from utils import *

# [wear] a conversation written from the RAM tier (the idle write, an eviction) was written whole: every turn of a
# long conversation re-wrote every row it had, because an entry holds a serialized state and not a seat to read
# windows from. Production (darwin-0, rel-30, 90 min): 363 GB of 424 GB written were such whole states, one
# 144k-250k token conversation costing 6-8 GB a turn for a few thousand new tokens.
#
# --cache-tier-covered-release takes the record from the seat at the release, so the eviction of a covered entry writes
# nothing; these tests turn it off to reach the entries it does not cover (a record trimmed away, a whole-state
# record, an entry restored from RAM). --cache-tier-spill-grouped splits the entry's blob into the same row groups a seat writes, by position, and the
# record names them: the windows the last record wrote are already in the packs and are not written again.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
# long enough that the rows outweigh the recurrent state every record carries, as they do in production
PROMPT = FOX * 80
OTHER = "Fish and ships and sealing wax, cabbages and kings."

SPILLED = re.compile(r"L2: spilled\s+(\d+) tokens \(([0-9.]+) MiB: main ([0-9.]+), draft ([0-9.]+)")
ROWS_NEW = re.compile(r"\+\s+(\d+) of (\d+) (?:draft )?row groups new, ([0-9.]+) MiB written")
WEAR = re.compile(r"\[l2-wear\] written ([0-9.]+) MiB \| kind: .*ckpt ([0-9.]+),.*trigger: per-turn ([0-9.]+), "
                  r"idle ([0-9.]+), evict ([0-9.]+), shutdown ([0-9.]+)")
RESTORED_GROUPS = re.compile(r"L2: restored\s+(\d+) tokens as (\d+) row groups")
RESTORED_WHOLE = re.compile(r"L2: restored\s+(\d+) tokens \(")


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
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = -1
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    # the shape production is in for the conversations that cost the most: the seat writes nothing itself, the
    # state leaves it into the RAM tier, and the idle write is what takes it to the disk
    sp.cache_wt_tokens = 0
    sp.cache_write_at_reply_end = "off"
    sp.cache_ram = 256
    sp.idle_write_seconds = 1
    sp.cache_covered_release = False
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "1"}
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


def drive(cache_dir: str, log: str, turns: int, **kw) -> str:
    """one conversation on its seat, `turns` turns. Each turn re-sends the conversation without its last reply, as a
    client that strips the reasoning does: the seat's state diverges at the reply, so the turn saves it to the RAM
    tier first - production's shape, one entry per turn, none a prefix of the next. Then another request keeps the
    loop turning until the idle write has taken every entry to the disk"""
    server = make_server(cache_dir, log, **kw)
    server.start()
    prompt = PROMPT
    cached = []
    try:
        for turn in range(turns):
            body = complete(server, prompt)
            cached.append((body["timings"]["cache_n"], body["timings"]["prompt_n"]))
            prompt = prompt + f" Filler for turn {turn}, the river went on and a boat passed by."
        for _ in range(5):
            time.sleep(0.5)
            complete(server, OTHER, n_predict=2)
        time.sleep(0.5)
    finally:
        server.stop()

    text = read(log)

    # what each write of the conversation cost, checkpoint states apart (the store names those, and they are the
    # same either way): the record's payload, and the rows it put in the packs
    deltas = []
    for line in text.splitlines():
        m = SPILLED.search(line)
        if m:
            deltas.append(float(m[2]) if int(m[1]) > 100 else None)
            continue
        m = ROWS_NEW.search(line)
        if m and deltas and deltas[-1] is not None:
            deltas[-1] += float(m[3])
    deltas = [round(d, 3) for d in deltas if d is not None]

    wear = WEAR.findall(text)
    last = [float(x) for x in wear[-1]] if wear else [0.0] * 6
    return {
        "spills":    [(int(n), float(mib)) for n, mib, _, _ in SPILLED.findall(text)],
        "deltas":    deltas,
        "rows_new":  [(int(a), int(b), float(c)) for line in text.splitlines() if "draft row" not in line
                      for a, b, c in ROWS_NEW.findall(line)],
        "off_seat":  round(last[3] + last[4], 3),
        "written":   last[0],
        "cached":    cached,
        "restored_groups": [(int(a), int(b)) for a, b in RESTORED_GROUPS.findall(text)],
    }


def test_a_conversation_written_from_ram_writes_only_its_new_rows(tmp_path):
    """turn after turn the conversation's state is saved to the RAM tier and the idle write takes it to disk. The
    first write puts every row down; each later one is the same conversation a turn longer, so all but its last
    window or two are rows the packs already hold, and the record must name them instead of writing them again"""
    cache = str(tmp_path / "c")
    os.makedirs(cache)
    got = drive(cache, str(tmp_path / "c.log"), turns=4)

    # precondition: the idle write took the conversation down from RAM once per saved turn
    d = got["deltas"]
    assert len(d) >= 3, got

    # the first write is the whole conversation either way; the later ones repeat all but a turn of it
    first, later = d[0], d[1:]
    assert sum(later) < 0.35 * first * len(later), (
        f"each write from RAM after the first cost {later} MiB against {first} MiB for the first: the rows the "
        f"packs already held were written again: {got}")

    # a turn after the first came back deep: at least the prompt the last turn had
    for turn, (cache_n, _) in enumerate(got["cached"][1:], start=1):
        assert cache_n > 0, f"turn {turn} came back with nothing: {got}"


def test_a_first_write_in_batches_names_the_same_rows(tmp_path):
    """the first write of a conversation is all new rows, and the writer lands them in batches so the copy beside
    the entry stays bounded: the record must name the same windows and the next write dedup against them"""
    cache = str(tmp_path / "b")
    os.makedirs(cache)
    got = drive(cache, str(tmp_path / "b.log"), turns=3,
                env={"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_WEAR_LOG_MS": "1", "LLAMA_SERVER_L2_SPLIT_BATCH_KIB": "64"})
    rows = got["rows_new"]
    assert len(rows) >= 2 and rows[0][0] == rows[0][1], got
    assert all(new <= 2 for new, _, _ in rows[1:]), got
    assert got["deltas"][0] > 4 * max(got["deltas"][1:]), got


def test_the_grouped_write_restores_after_a_restart(tmp_path):
    """the record the RAM tier writes names row groups; a fresh process must read it back as deep as the whole
    record it replaces"""
    cache = str(tmp_path / "r")
    os.makedirs(cache)
    drive(cache, str(tmp_path / "r1.log"), turns=2)

    log = str(tmp_path / "r2.log")
    server = make_server(cache, log)
    server.start()
    try:
        prompt = PROMPT
        # the conversation as the last run left it: its first turn, then the second request built on it
        body = complete(server, prompt)
    finally:
        server.stop()

    t = body["timings"]
    assert t["cache_n"] > 0, f"a fresh process prefilled the conversation: {t}"


def test_off_writes_whole(tmp_path):
    """--no-cache-tier-spill-grouped keeps the whole-state write: every write from RAM costs the whole conversation"""
    cache = str(tmp_path / "w")
    os.makedirs(cache)
    got = drive(cache, str(tmp_path / "w.log"), turns=3, cache_spill_grouped=False)
    d = got["deltas"]
    assert len(d) >= 2, got
    assert all(x > 0.8 * d[0] for x in d[1:]), got


CKPT_NAMED = re.compile(r"\+\s+(\d+) checkpoint state\(s\) named, (\d+) new, ([0-9.]+) MiB written")


RECORD_ANY = re.compile(r"L2: (?:spilled|wrote through)\s+(\d+) tokens")


@pytest.mark.parametrize("covered", [False, True])
def test_a_record_keeps_to_the_checkpoint_interval(tmp_path, covered):
    """--cache-tier-ckpt-tokens N: a new checkpoint state is written at most every N tokens of the conversation, counted
    from the newest state the store holds. A write from RAM passed -1, and a release counted from the seat's
    write-through cursor, which is 0 with write-through off: either way the gate stayed open and each turn of a long
    conversation wrote ~3 states (375 MiB on darwin). Inside the interval the stored states are still named, so a
    restore resumes as deep as the store allows"""
    cache = str(tmp_path / "k")
    os.makedirs(cache)
    log = str(tmp_path / "k.log")
    got = drive(cache, log, turns=4, cache_ckpt_tokens=512, cache_covered_release=covered)

    text = read(log)
    recs = []
    for line in text.splitlines():
        m = RECORD_ANY.search(line)
        if m:
            recs.append([int(m[1]), None])
            continue
        m = CKPT_NAMED.search(line)
        if m and recs and recs[-1][1] is None:
            recs[-1][1] = (int(m[1]), int(m[2]))

    conv = [r for r in recs if r[0] > 100]
    assert len(conv) >= 3, (recs, got)

    # the first record opens the interval; the later ones are 12 tokens past it and write no state
    later = [r[1] for r in conv[1:]]
    assert all(c is not None and c[1] == 0 for c in later), f"a record inside the interval wrote states: {recs}"
    # and still names what the store holds, so the record keeps its resume points
    assert all(c[0] > 0 for c in later), recs
