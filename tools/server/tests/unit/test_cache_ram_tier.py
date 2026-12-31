import os
import re
import time

import pytest
from utils import *

# --cache-ram is a budget on what the RAM tier maps, not on what its entries say they use. Two ways it was not
# honoured: the limit compared the bytes an entry uses while its buffers mapped whole slabs, and a slow writer kept
# every spilled entry resident until its file landed, so the tier grew with the disk's backlog. Both are read off
# the [mem] line, which carries its figures in MiB for a tier this size.

MEM_LOG_MS = "100"

# rss, state bufs in use, cache, pooled - MiB
MEM = re.compile(r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+)")

# the tier's own state against the checkpoint states it pins, and how many entries could still be evicted
MEM_SPLIT = re.compile(
    r"cache (\d+), .*cache data (\d+), cache ckpt (\d+), cache entries (\d+), cache resident (\d+)")

SENT = [
    "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. ",
    "In a small village by the sea an old fisherman mended his nets every morning and told stories. ",
    "A white rocket left the pad at dawn and climbed through three layers of cloud toward the station. ",
    "Deep in the forest a quiet cabin stood between two pines and a stream that never froze. ",
    "The old library kept its clocks a minute slow so nobody would ever leave in a hurry. ",
    "On the harbor wall a cat watched the fishing boats come home one by one at dusk. ",
    "A baker rose at four each day to shape the loaves his grandfather had taught him to make. ",
    "The mountain road switched back eleven times before it reached the small stone chapel. ",
]


def tier_server(cache_dir: str, log: str, *, cache_ram: int, env: dict | None = None) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_ctx = 8192       # a pool that holds several conversations, so a refused save never becomes a forced one
    sp.kv_unified = True
    sp.n_gpu_layer = 0            # CPU only: this box serves a production model on its GPUs
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.cache_ram = cache_ram
    sp.cache_tier_disk_mib = 512
    # write-through off (the window too: it is on by default): every conversation lands in the RAM tier at its
    # release, which is the tier under test
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.slot_save_path = cache_dir
    sp.log_path = log
    # the slab pool keeps freed slabs mapped for reuse; a test that measures what the tier maps wants none kept
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    if env:
        sp.env.update(env)
    return sp


def conversation(i: int, passes: int) -> str:
    rot = SENT[i % len(SENT):] + SENT[:i % len(SENT)]
    return f"#{i}# " + "".join(rot) * passes


def run_conversations(server: ServerProcess, n: int, passes: int) -> None:
    for i in range(n):
        res = server.make_request("POST", "/completion", data={
            "prompt": conversation(i, passes), "n_predict": 16, "cache_prompt": True})
        assert res.status_code == 200, f"request {i} failed: {res.body}"


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def mem_lines(text: str) -> list[tuple[int, int, int, int]]:
    return [(int(m[0]), int(m[1]), int(m[2]), int(m[3])) for m in MEM.findall(text)]


def check_bound(lines: list[tuple[int, int, int, int]], cache_ram: int, what: str) -> None:
    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"

    # one entry as the tier maps it: the smallest non-empty reading is the first entry alone, and that is the unit
    # of slack the bound allows
    one_entry = min((c for _, _, c, _ in lines if c > 0), default=1)
    bound = cache_ram + cache_ram // 2 + 2 * one_entry
    worst_cache = max(c for _, _, c, _ in lines)
    worst_live = max(l for _, l, _, _ in lines)

    assert worst_cache <= bound, (
        f"{what}: the tier mapped {worst_cache} MiB under a {cache_ram} MiB limit (one entry maps {one_entry} MiB, "
        f"bound {bound}). [mem] lines: {[l for l in lines if l[2] == worst_cache]}")

    assert worst_live <= bound + one_entry, (
        f"{what}: {worst_live} MiB of state buffers were live under a {cache_ram} MiB limit, more than the tier and "
        f"one seat's worth (one entry maps {one_entry} MiB). [mem] lines: {[l for l in lines if l[1] == worst_live]}")

    pooled = max(p for _, _, _, p in lines)
    assert pooled == 0, f"{pooled} MiB of slabs pooled with the pool told to keep nothing"


def test_the_ram_tier_is_bounded_by_what_it_maps(tmp_path):
    """Many short, distinct conversations past a small --cache-ram. A short entry uses a fraction of the 2 MiB slab
    its one buffer maps, so a limit on bytes used let the tier map many times the limit."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "tier.log")
    server = tier_server(cache_dir, log, cache_ram=8)
    server.start(timeout_seconds=120)

    try:
        run_conversations(server, 48, passes=1)
        server.make_request("POST", "/completion", data={"prompt": conversation(999, 1), "n_predict": 8,
                                                          "cache_prompt": True})
        text = read_log(log)
    finally:
        server.stop()

    check_bound(mem_lines(text), 8, "48 short conversations")


def keep_busy(server: ServerProcess, seconds: float) -> None:
    """passes for the writer to land in: the server only polls its results while a request runs"""
    deadline = time.time() + seconds
    i = 0
    while time.time() < deadline:
        res = server.make_request("POST", "/completion", data={
            "prompt": conversation(900 + i, 1), "n_predict": 4000, "cache_prompt": True})
        assert res.status_code == 200, f"request {i} failed: {res.body}"
        i += 1


def test_a_slow_writer_does_not_grow_the_ram_tier(tmp_path):
    """A spill keeps its entry resident until the file lands. With the writer seconds behind, every new save used
    to queue one more spill and the tier grew with the backlog; now the entries waiting for the disk are bounded,
    and past the bound a save is refused - the conversation keeps its cells in the pool - instead of admitted."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "slow.log")
    server = tier_server(cache_dir, log, cache_ram=4, env={"LLAMA_SERVER_L2_WRITE_DELAY_MS": "2000"})
    server.start(timeout_seconds=120)

    try:
        run_conversations(server, 12, passes=4)
        # the writer lands one spill every two seconds: give it time to land a few while [mem] lines are printed
        keep_busy(server, 7.0)
        text = read_log(log)
    finally:
        server.stop()

    spilled = len(log_lines(text, "L2: spilled"))
    assert spilled >= 2, f"precondition: the slow writer never had a spill to fall behind on: {spilled}"

    check_bound(mem_lines(text), 4, "a writer seconds behind")


def bounded_conversation(i: int, passes: int) -> str:
    return f"#{i}# " + "".join(SENT) * passes


def checkpoint_server(cache_dir: str, log: str, *, cache_ram: int, wt_tokens: int, permit_mib: int | None = None,
                      disk_mib: int = 512) -> ServerProcess:
    """tinygemma3's sliding window is what makes the server take context checkpoints, and a checkpoint is a whole
    sequence state held in RAM rather than a slice of KV. write-through 0 is the eviction path, where an entry keeps
    its checkpoints; anything else writes snapshots, which are born non-resident."""
    sp = ServerPreset.tinygemma3()
    sp.n_gpu_layer = 0
    sp.no_mmproj = True              # text only: the checkpointing is the subject, not the tower
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.n_ctx = 4096
    sp.kv_unified = True
    sp.temperature = 0.0
    sp.cache_ram = cache_ram
    sp.cache_tier_disk_mib = disk_mib
    sp.cache_wt_tokens = wt_tokens
    sp.cache_group_tokens = 0        # a windowed cache cannot be grouped, so a snapshot is one whole state
    sp.checkpoint_grid = 64
    sp.checkpoint_min_step = 0
    sp.n_ctx_checkpoints = 8
    sp.cache_wt_permit_mib = permit_mib
    sp.slot_save_path = cache_dir
    sp.cache_dirs = [cache_dir + "-d1"]
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    return sp


def check_tier_under_limit(text: str, cache_ram: int, what: str) -> None:
    """--cache-ram bounds what the tier maps, and a reading may exceed it by the entry that was just added and no
    more: that one entry is the slack, read as the largest rise between two consecutive readings."""
    lines = mem_lines(text)
    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"

    rises = [b[2] - a[2] for a, b in zip(lines, lines[1:]) if b[2] > a[2]]
    one_entry = max(rises, default=1)
    worst = max(c for _, _, c, _ in lines)

    # what the figure is made of, so a failure says which of the two grew: the entries' own states, or the checkpoint
    # states they keep alive
    split = MEM_SPLIT.findall(text)

    assert worst <= cache_ram + one_entry, (
        f"{what}: the tier mapped {worst} MiB under a {cache_ram} MiB limit, and one entry added at most {one_entry} "
        f"MiB between two readings (bound {cache_ram + one_entry}). Worst readings: {[l for l in lines if l[2] == worst][:4]},"
        f" split (cache data, cache ckpt, entries, resident): {[(m[1], m[2], m[3], m[4]) for m in split][-4:]}")


def test_write_through_snapshots_do_not_pin_the_ram_tier(tmp_path):
    """A prompt long enough to carry checkpoint states, written through while it prefills. A snapshot's entries are
    born non-resident - the file is their only copy of the rows - and the picker that makes room only ever returned a
    RESIDENT entry, so the checkpoint states they held were RAM nothing could evict: the tier counted them and grew
    past --cache-ram until the box died. They are the record's now, held as metadata, and read back on a restore."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "wt-ckpt.log")
    server = checkpoint_server(cache_dir, log, cache_ram=16, wt_tokens=64)
    server.start(timeout_seconds=120)

    try:
        for i in range(6):
            res = server.make_request("POST", "/completion", data={
                "prompt": bounded_conversation(i, passes=6), "n_predict": 16, "cache_prompt": True})
            assert res.status_code == 200, f"request {i} failed: {res.body}"
        text = read_log(log)
    finally:
        server.stop()

    # precondition: the workload wrote snapshots whose records carry checkpoint states, which is what an entry used
    # to keep a second copy of
    written = log_lines(text, "wrote through")
    carrying = [line for line in written if re.search(r"checkpoints [0-9.]+ in [1-9]", line)]
    assert len(carrying) >= 6, (
        f"precondition: no snapshot carried a checkpoint state ({len(carrying)} of {len(written)}): "
        f"{[l.split('wrote through')[1] for l in written[-4:]]}")

    check_tier_under_limit(text, 16, "write-through snapshots carrying checkpoint states")


def test_a_shed_resume_point_is_read_back_from_the_record(tmp_path):
    """A conversation the ladder pushed to disk keeps its checkpoint states so it can resume below its tip - the only
    way back into a sequence that cannot be partially removed. Once every resident entry is spent the ladder gives
    back the copies whose states the file carries, and the restore that wants one reads it back out of that record."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "shed.log")

    # mamba's state lives at one position, so a checkpoint is the only resume point below an entry's tip
    sp = ServerProcess()
    sp.model_hf_repo = "Felladrin/gguf-mamba-130m-hf"
    sp.model_hf_file = "mamba-130m-hf.Q8_0.gguf"
    sp.model_alias = "mamba-130m"
    sp.n_slots = 1
    sp.n_ctx = 2048
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.n_gpu_layer = 0
    sp.temperature = 0.0
    sp.cache_ram = 96
    sp.cache_tier_disk_mib = 1024
    sp.cache_wt_tokens = 0            # the eviction path: the entry keeps its states until the ladder takes them
    sp.cache_group_tokens = 0
    sp.checkpoint_min_step = 64
    # a conversation's checkpoint states are what pushes the tier over its limit here: with [ckpt-tier] on only the
    # newest stays in the RAM tier and nothing has to be shed
    sp.cache_ckpt_tier = False
    sp.slot_save_path = cache_dir
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    sp.start(timeout_seconds=120)

    turns = 8

    try:
        # A lands in the tier with its checkpoint states; the ones after it push the tier past its limit, spill A,
        # and then have nothing left to give but those copies
        for i in range(turns):
            res = sp.make_request("POST", "/completion", data={
                "prompt": bounded_conversation(i, passes=8), "n_predict": 8, "cache_prompt": True})
            assert res.status_code == 200, f"request {i} failed: {res.body}"

        shed = log_lines(read_log(log), "giving back the")
        assert shed, "precondition: nothing was shed, so the tier never had to give a resume point back"

        # ask A again: its entry is on disk now, and the checkpoint states it offers have to come back out of it
        res = sp.make_request("POST", "/completion", data={
            "prompt": bounded_conversation(0, passes=8), "n_predict": 8, "cache_prompt": True})
        assert res.status_code == 200, f"the restore request failed: {res.body}"
        text = read_log(log)
    finally:
        sp.stop()

    lines = text.splitlines()
    shed_at = [(i, re.search(r"on disk \(([^()]*)\)", line).group(1))
               for i, line in enumerate(lines) if "giving back the" in line]

    read_back = []
    for i, path in shed_at:
        for j in [j for j, line in enumerate(lines) if j > i and "L2: restored" in line and line.rstrip().endswith(path)]:
            # the states came out of that record, so the entry still offers the depth it did before the shed
            between = lines[max(0, j - 3):j]
            assert any("checkpoint state" in line and "with the entry" in line for line in between), (
                f"{path} was restored without reading its checkpoint states back: {between}")
            read_back.append(path)

    assert read_back, (f"no shed entry was ever restored: shed {[p for _, p in shed_at]}, "
                       f"restores {[line for line in lines if 'L2: restored' in line]}")


def test_a_zero_ram_tier_keeps_nothing_in_ram(tmp_path):
    """--cache-ram 0 with a disk directory is the disk tier on its own: [mem] must read 0 for the cache after any
    number of long conversations, with no entry resident and no checkpoint state of one. What is left in RAM is the
    writer's staging, bounded by --cache-tier-wt-permit-mib, and a fresh process still serves the conversation out of the
    record - checkpoint states and all, which is the resume point a below-tip request needs."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    permit_mib = 64
    turns = 4
    answers = []

    log = str(tmp_path / "zero1.log")
    server = checkpoint_server(cache_dir, log, cache_ram=0, wt_tokens=64, permit_mib=permit_mib, disk_mib=2048)
    server.start(timeout_seconds=120)
    try:
        for i in range(turns):
            res = server.make_request("POST", "/completion", data={
                "prompt": bounded_conversation(i, passes=4), "n_predict": 16, "cache_prompt": True})
            assert res.status_code == 200, f"request {i} failed: {res.body}"
            answers.append(res.body["content"])
        text = read_log(log)
    finally:
        server.stop()

    assert log_lines(text, "the RAM tier is off (--cache-ram 0), the disk tier is on"), \
        "the server did not take --cache-ram 0 as the disk tier on its own"
    assert log_lines(text, "wrote through"), "precondition: nothing was written through"

    lines = mem_lines(text)
    assert len(lines) >= 4, f"the [mem] line never printed during the run: {lines}"
    assert max(rss for rss, _live, _cache, _pooled in lines) < 4096, "the server grew past the test's RSS budget"

    worst = max(cache for _rss, _live, cache, _pooled in lines)
    split = MEM_SPLIT.findall(text)
    resident = max((int(m[4]) for m in split), default=0)
    assert worst == 0, (
        f"the RAM tier held {worst} MiB with --cache-ram 0: an entry there is RAM the disk tier was supposed to keep "
        f"out ({[l for l in lines if l[2] == worst][:4]})")
    assert resident == 0, f"{resident} entries were resident with --cache-ram 0: {split[-4:]}"

    # the only RAM left is the pass being written now, and that is the permit's business
    staging = [int(m.group(1)) for m in re.finditer(r"staging (\d+)", text)]
    assert staging and max(staging) <= permit_mib, \
        f"the staging ({staging}) exceeded the {permit_mib} MiB the write-through permit allows"

    # a new process has no seat holding the conversation, so the record is the only way back in
    log2 = str(tmp_path / "zero2.log")
    server = checkpoint_server(cache_dir, log2, cache_ram=0, wt_tokens=64, permit_mib=permit_mib, disk_mib=2048)
    server.start(timeout_seconds=120)
    try:
        res = server.make_request("POST", "/completion", data={
            "prompt": bounded_conversation(0, passes=4), "n_predict": 16, "cache_prompt": True})
        assert res.status_code == 200, f"the restore request failed: {res.body}"
        assert res.body["content"] == answers[0], \
            f"the restored conversation answered differently: {res.body['content']!r} != {answers[0]!r}"
        t = res.body["timings"]
        assert t["cache_n"] > 0, f"a fresh process prefilled the whole conversation: {t}"
        text2 = read_log(log2)
    finally:
        server.stop()

    restored = [line for line in text2.splitlines() if "L2: restored" in line and " tokens " in line]
    assert restored, f"the conversation was never restored from disk: {log_lines(text2, 'L2:')[-10:]}"
    assert log_lines(text2, "checkpoint state", "with the entry"), \
        f"the restore carried no checkpoint state back: {log_lines(text2, 'checkpoint')[-6:]}"

    # and the restore itself leaves nothing resident: it moves the state into the seat it was installed into
    lines2 = mem_lines(text2)
    assert lines2, f"the [mem] line never printed for the restoring process: {log_lines(text2, 'mem')[-4:]}"
    worst2 = max(cache for _rss, _live, cache, _pooled in lines2)
    assert worst2 == 0, f"a restore put {worst2} MiB into the RAM tier with --cache-ram 0: {lines2[-4:]}"


# qwen4exp-moe is the shape production runs and the model the grouped path is written for. With the RAM tier off
# the groups are the only way a conversation reaches the disk: a whole-state save needs an entry to hold the state,
# and alloc() refuses one there. CACHE_TIER_MODEL names another copy of the same model
Q4EXP_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))


def grouped_server(cache_dir: str, log: str) -> ServerProcess:
    """--cache-ram 0 and no write-through flag at all: the only write is the one an eviction makes."""
    if not os.path.exists(Q4EXP_MODEL):
        pytest.skip(f"test model not available: {Q4EXP_MODEL}")

    sp = ServerProcess()
    sp.model_file = Q4EXP_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.cache_ram = 0
    sp.cache_tier_disk_mib = 2048
    sp.cache_group_tokens = 32
    # no flag asks for a write here, and the only one these tests expect is the eviction's: the reply-end write is
    # the other edge and is switched off, which is the timing they were written against
    sp.cache_write_at_reply_end = "off"
    sp.slot_save_path = cache_dir
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS, "LLAMA_STATE_BUF_POOL_MIB": "0"}
    return sp


def cache_metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"

    out = {}
    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def trigger_bytes(m: dict, trigger: str) -> float:
    return m.get(f'llamacpp:cache_write_trigger_bytes_total{{trigger="{trigger}"}}', 0.0)


def test_write_on_evict_restores_after_a_restart(tmp_path):
    """The production configuration: --cache-ram 0 with the write-on-evict defaults, so no flag asks for a write
    and the only one made is the eviction's. A fresh process holds no seat of the conversation, so the record is
    the only way back in, and neither process may keep the tier in RAM."""
    cache_dir = str(tmp_path / "wonevict")
    os.makedirs(cache_dir)
    log1 = str(tmp_path / "wonevict1.log")

    prompt = conversation(0, passes=1)

    server = grouped_server(cache_dir, log1)
    server.start(timeout_seconds=120)
    try:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt, "n_predict": 8, "cache_prompt": True})
        assert res.status_code == 200, f"the first turn failed: {res.body}"
        assert res.body["timings"]["cache_n"] == 0, f"the first turn cannot come from a cache: {res.body['timings']}"

        # the second conversation takes the only seat, which is the edge that writes the first one down. That write
        # lands on the writer thread and a later pass applies it, so the loop turns until the figure moves
        deadline = time.time() + 15.0
        m = cache_metrics(server)
        while trigger_bytes(m, "evict") == 0 and time.time() < deadline:
            time.sleep(0.05)
            res = server.make_request("POST", "/completion", data={
                "prompt": conversation(1, passes=1), "n_predict": 2, "cache_prompt": True})
            assert res.status_code == 200, f"the evicting turn failed: {res.body}"
            m = cache_metrics(server)
        text1 = read_log(log1)
    finally:
        server.stop()

    assert log_lines(text1, "the RAM tier is off (--cache-ram 0), the disk tier is on"), \
        "the server did not take --cache-ram 0 as the disk tier on its own"
    assert trigger_bytes(m, "per_turn") == 0, \
        f"write-through is off by default and a turn wrote anyway, so this is not the eviction path: {m}"
    assert trigger_bytes(m, "evict") > 0, \
        f"the conversation left its seat and nothing was written: the disk tier never saw it ({m})"

    lines1 = mem_lines(text1)
    # a short run prints one [mem] line per loop pass, and this measure is 0 in every one of them or it has failed
    assert lines1, f"the [mem] line never printed during the run: {log_lines(text1, 'mem')[-4:]}"
    worst1 = max(cache for _rss, _live, cache, _pooled in lines1)
    assert worst1 == 0, f"the RAM tier held {worst1} MiB with --cache-ram 0: {[l for l in lines1 if l[2] == worst1][:4]}"
    split = MEM_SPLIT.findall(text1)
    resident = max((int(m_[4]) for m_ in split), default=0)
    assert resident == 0, f"{resident} entries were resident with --cache-ram 0: {split[-4:]}"

    # a new process has no seat holding the conversation, so the record is the only way back in. The request goes
    # past the tip, which for a recurrent model is the only depth below the tip it can resume at
    log2 = str(tmp_path / "wonevict2.log")
    server = grouped_server(cache_dir, log2)
    server.start(timeout_seconds=120)
    try:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt + " " + SENT[0], "n_predict": 8, "cache_prompt": True})
        assert res.status_code == 200, f"the restore request failed: {res.body}"
        timings = res.body["timings"]
        text2 = read_log(log2)
    finally:
        server.stop()

    restored = [line for line in text2.splitlines() if "L2: restored" in line and " tokens " in line]
    assert restored, f"the conversation was never restored from disk: {log_lines(text2, 'L2:')[-10:]}"
    assert timings["cache_n"] > 0, \
        f"a fresh process prefilled the whole conversation instead of reading its record: {timings}"

    lines2 = mem_lines(text2)
    assert lines2, f"the [mem] line never printed for the restoring process: {log_lines(text2, 'mem')[-4:]}"
    worst2 = max(cache for _rss, _live, cache, _pooled in lines2)
    assert worst2 == 0, f"a restore put {worst2} MiB into the RAM tier with --cache-ram 0: {lines2[-4:]}"
