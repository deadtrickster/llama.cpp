"""
--pool-suspend-host-max-mib: a ceiling on the host copies of suspended generations.

When the pool is at its wall, a generation is suspended and its whole state is copied to the host: 1.4-7.8 GiB in
production and 396 GiB copied in a 194-minute server lifetime, with up to seven sequences holding a copy at once.
Nothing bounds that sum - not --cache-ram (which bounds the RAM tier), not --state-buf-pool-max-mib (which bounds
the slab pool for state buffers), and not --host-ram-budget-mib (whose figure is live + pooled + staging, and a
copy is a plain vector): darwin@1 was restarted by the RAM guard at 16:00 with 53G of anon from 13G at start.

The evidence here is the server's own log, which is the only counter of these bytes a release without the flag
carries: `offloaded sequence N mid-flight (... X MiB target + Y MiB draft state)` when a copy is made, and the
resume of that task when it is given back. The running total is what the flag caps, so the test works on both
sides of the change: without the flag the copies of three suspended generations pile up past the cap.

The pool is pinned (--pool-static) because on CPU the elastic pool simply grows, and n_batch is small so a waiting
prefill is refused by the pool rather than by the batch size, the shape test_pool_admission uses.
"""
import os
import re
import subprocess
import threading
import time

import pytest
from utils import *

MEM_LOG_MS = "100"     # the [mem] cadence, once a minute in production
POOL = 1300            # cells: one 600-token conversation plus its generation fits, two do not
PROMPT_TOKENS = 600    # ~10 MiB of state copied per suspension on this model
GEN_TOKENS = 120
N_CONV = 4             # four arrivals: one runs, three are suspended for each other
CAP_MIB = 16           # one copy fits, two do not
ARRIVE_S = 0.02              # the box is idle now: 0.15 s let each generation finish before the next arrived

SENTENCE = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

# one suspension and the bytes it holds, and the two ways those bytes come back
OFFLOAD = re.compile(r"offloaded sequence \d+ mid-flight \(task (\d+), \d+ tokens in, "
                     r"([0-9.]+) MiB target \+ ([0-9.]+) MiB draft state")
RESUME  = re.compile(r"resumed (?:prefill )?at ")
SLOT    = re.compile(r"id\s+\d+ \| task (\d+) \|")
# what the cap did: the oldest copy written down to a record (the rung --host-ram-budget-mib sheds a suspended
# generation with), or, with nothing to write down, the copy taken over the ceiling
WROTE_DOWN = re.compile(r"\[host-ram\] wrote task (\d+)'s ([0-9.]+) MiB")
OVER_CAP   = re.compile(r"\[pool-suspend\] over the (\d+) MiB ceiling")

# the other half of the write-down contract: spill() refused to name an entry (the disk already holds this
# conversation under covered_release), so nothing was written and the copy stays in RAM
COVERED_BY_DISK = re.compile(r"(\d+) tokens of this conversation are already on disk")
DID_NOT_LAND    = re.compile(r"\[pool-suspend\] over the \d+ MiB ceiling .*the write-down did not land")
# the written-down record a suspended generation named was gone when it came back to the pool: the prompt is
# processed again instead of the waiter being answered with an error
STATE_GONE      = re.compile(r"restore: task (\d+)'s state is gone \(\d+\)")
REPREFILLED     = re.compile(r"prefilling the prompt again for sequence \d+")
RESTORE_FAILED  = re.compile(r"failed to restore (?:target|draft) KV state|error loading state|"
                             r"invalid seq_id-agnostic kv cell|cannot restore")
# what a record of a model with row groups logged when the write-down split it: the rows went to the packs
ROW_GROUPS      = re.compile(r"\+ (\d+) of (\d+) row groups new")
GROUPED_RESTORE = re.compile(r"restored task (\d+) under sequence \d+ .* (\d+) row groups and [0-9.]+ MiB read from its record")


def supports_flag(flag: str) -> bool:
    """a release without the flag must still be measurable: the test drops it and the assertion does the talking"""
    binary = os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(
        os.environ.get("LLAMA_SERVER_BUILD_PATH", "build"), "bin", "llama-server")
    out = subprocess.run([binary, "--help"], capture_output=True, text=True).stdout
    return re.search(re.escape(flag) + r"(?![\w-])", out) is not None


def _mk(log_path: str, kv_dir: str | None, **kw) -> ServerProcess:
    sp = ServerPreset.tinygemma3()
    sp.n_slots = N_CONV
    sp.n_ctx = POOL
    sp.n_batch = 64
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 64
    sp.n_predict = 0
    sp.temperature = 0.0
    # a copy may only be taken from a runner: `wait` would park the newcomer's prefill instead
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    if kv_dir is not None:
        # the record the cap writes a copy down to needs a disk tier; without one only the refusal rung is left
        sp.cache_tier_disk_mib = 512
        sp.slot_save_path = kv_dir
    sp.pool_suspend_host_max_mib = CAP_MIB if supports_flag("--pool-suspend-host-max-mib") else None
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": MEM_LOG_MS}
    sp.log_path = log_path
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def _wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = sp.make_request("POST", "/completion", data={
            "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False})
        if r.status_code == 200:
            return
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENTENCE * (n_tokens // per + 1)


def _complete(sp: ServerProcess, prompt: str, id_slot: int) -> dict:
    # seed and top_k fixed: a generation resumed from a record must reproduce its text byte for byte
    res = sp.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": id_slot,
        "n_predict": GEN_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    return res.body


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def copy_peak_mib(log: str) -> tuple[float, list[tuple[str, float, float]]]:
    """the running total of the bytes held for suspended generations, at the resolution the log prints them.

    A copy is held from its `offloaded sequence` line until the bytes come back: the task's resume, or the line
    the cap writes it down with. Replaying the log in order gives the total after every event, and the peak of
    that is what a missing ceiling lets climb.
    """
    held: dict[int, float] = {}
    total = 0.0
    peak = 0.0
    trace: list[tuple[str, float, float]] = []
    for line in log.splitlines():
        m = OFFLOAD.search(line)
        if m:
            n = float(m.group(2)) + float(m.group(3))
            held[int(m.group(1))] = n
            total += n
            peak = max(peak, total)
            trace.append(("offload", total, n))
            continue
        m = SLOT.search(line)
        if m and RESUME.search(line):
            task = int(m.group(1))
            if task in held:
                total -= held.pop(task)
                trace.append(("resume", total, 0.0))
            continue
        m = WROTE_DOWN.search(line)
        if m:
            task = int(m.group(1))
            if task in held:
                total -= held.pop(task)
                trace.append(("wrote-down", total, 0.0))
    return peak, trace


def _run(tmp_path, with_disk: bool):
    log = str(tmp_path / "suspend-cap.log")
    kv_dir = str(tmp_path / "kv") if with_disk else None
    if kv_dir is not None:
        os.makedirs(kv_dir, exist_ok=True)
    sp = _mk(log, kv_dir)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_prompt_of(sp, PROMPT_TOKENS) for _ in range(N_CONV)]
        # one at a time first, on an idle pool: the reference each contended generation must reproduce
        alone = [_complete(sp, prompts[i], i) for i in range(N_CONV)]

        contended: dict[int, dict] = {}
        lock = threading.Lock()

        def go(i: int) -> None:
            body = _complete(sp, prompts[i], i)
            with lock:
                contended[i] = body

        threads = []
        for i in range(N_CONV):
            th = threading.Thread(target=go, args=(i,))
            th.start()
            threads.append(th)
            time.sleep(ARRIVE_S)
        for th in threads:
            th.join(timeout=600)
        assert not any(th.is_alive() for th in threads), "a request never came back: the pool stranded it"
        return alone, contended, _log(log)
    finally:
        sp.stop()


def _check(log: str, contended: dict[int, dict], what: str, bounded: bool = True) -> None:
    """`bounded`: the run has somewhere to write a copy down, so the ceiling holds. Without that the ceiling is paid
    for by taking the copy over it, and what must hold instead is that every request still finishes."""
    peak, trace = copy_peak_mib(log)
    offloads = [t[2] for t in trace if t[0] == "offload"]
    assert offloads, "no generation was ever suspended: this run proves nothing about the cap\n" + what
    one_copy = max(offloads)
    assert one_copy <= CAP_MIB, (
        f"a single copy is {one_copy:.1f} MiB, over the {CAP_MIB} MiB cap: the fixture can no longer tell one copy "
        f"from two, and a server is right to take the one copy it needs\n" + what)
    # the pressure has to be real: a second copy was taken, or the cap acted on one - wrote it down or took it over
    assert len(offloads) >= 2 or WROTE_DOWN.search(log) or OVER_CAP.search(log), (
        f"only one generation was suspended and the cap never acted on a second: this run created no host pressure\n"
        + what)
    if bounded:
        assert peak <= CAP_MIB, (
            f"the suspended generations held {peak:.1f} MiB on the host under a {CAP_MIB} MiB cap, in copies of up "
            f"to {one_copy:.1f} MiB; trace: {trace[:40]}\n" + what)
    assert len(contended) == N_CONV, (
        f"{len(contended)} of {N_CONV} requests came back: nothing may be refused room on the host\n" + what)
    for i, body in contended.items():
        assert body["timings"]["predicted_n"] == GEN_TOKENS, (
            f"conversation {i} stopped after {body['timings']['predicted_n']} of {GEN_TOKENS} tokens")
    assert "resumed at" in log or "resumed prefill at" in log, "no suspended generation ever came back"


def test_the_copies_of_suspended_generations_stay_under_the_cap(tmp_path):
    """Four conversations on a pinned pool of one: each arrival suspends the largest runner, so three copies would
    be held at once with nothing in their way. The cap holds them under 16 MiB by writing the oldest one down to a
    record - the rung --host-ram-budget-mib sheds a suspended generation with - and every generation still
    reproduces, byte for byte, what it produced on an idle pool."""
    alone, contended, log = _run(tmp_path, with_disk=True)
    _check(log, contended, _pool_lines(log))
    assert WROTE_DOWN.search(log), (
        f"the cap never had to give a copy back: it was not reached, or it refused instead\n" + _pool_lines(log))
    for i, body in contended.items():
        assert body["content"] == alone[i]["content"], (
            f"conversation {i} diverged after being suspended and resumed from a record")


def test_without_a_record_the_copy_is_taken_over_the_cap(tmp_path):
    """No disk tier to write a copy down to, which is a full or a slow disk in production: the ceiling has nothing
    to give back, so the copy is taken over it and the line says which of the two it was. Nothing waits and nothing
    is refused - every generation finishes, and the ones that were suspended still resume."""
    alone, contended, log = _run(tmp_path, with_disk=False)
    _check(log, contended, _pool_lines(log), bounded=False)
    assert OVER_CAP.search(log), (
        "the ceiling was never exceeded with nothing to write down: this arm proved nothing\n" + _pool_lines(log))
    assert "no disk tier to write a copy to" in log, (
        "the line that says the ceiling was taken over does not say why\n" + _pool_lines(log))


def _pool_lines(log: str) -> str:
    """the lines that say what the pool did, so a failed assertion says why"""
    return "\n".join(ln[:220] for ln in log.splitlines()
                     if any(k in ln for k in ("suspend", "offload", "resum", "pool-suspend", "KV pool full")))


def _contended(sp: ServerProcess, prompts: list[str], n_conv: int) -> dict[int, dict]:
    """one request per slot, arriving ARRIVE_S apart: each arrival suspends the generation holding the pool"""
    out: dict[int, dict] = {}
    lock = threading.Lock()

    def go(i: int) -> None:
        body = _complete(sp, prompts[i], i)
        with lock:
            out[i] = body

    threads = []
    for i in range(n_conv):
        th = threading.Thread(target=go, args=(i,))
        th.start()
        threads.append(th)
        time.sleep(ARRIVE_S)
    for th in threads:
        th.join(timeout=600)
    assert not any(th.is_alive() for th in threads), "a request never came back: the pool stranded it"
    return out


# --cache-tier-wt-tokens past the prompt: nothing is written during the prefill chunks, and the forced write at the
# reply's end is the one record the conversation leaves on the disk
WT_PAST_PROMPT = 700


def test_a_write_down_the_disk_already_covers_keeps_the_copy(tmp_path):
    """The second lifetime of a cache directory holds its records as unnamed index entries (uid 0, spilled and not
    resident). The cap then asks the write-down for a copy of the very conversation the disk already covers, and
    spill() refuses under covered_release - returns 0 without naming an entry. A write-down must not read that as
    a landed write: the search by uid 0 found the first indexed record, the sequence gave its bytes back for
    nothing and the resume of it logged 'failed to restore target KV state (0 bytes)' (soak 20261214-005627,
    lifetime 1, six tasks). It keeps the copy instead, the ceiling is taken over, and the waiter is served."""
    kv = str(tmp_path / "kv")
    os.makedirs(kv)
    log0 = str(tmp_path / "covered-0.log")
    log1 = str(tmp_path / "covered-1.log")

    # lifetime 0: the conversation's reply end writes its one record, with --cache-tier-wt-tokens past the prompt so no
    # chunk boundary writes a record of its own
    sp = _mk(log0, kv, cache_wt_tokens=WT_PAST_PROMPT)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_prompt_of(sp, PROMPT_TOKENS) for _ in range(N_CONV)]
        alone = [_complete(sp, prompts[i], i) for i in range(N_CONV)]
    finally:
        sp.stop()
    assert any(f.endswith(".spill") for f in os.listdir(kv)), (
        "the first lifetime wrote no record the second one could find covered: " + _pool_lines(_log(log0)))

    # lifetime 1 over the same cache dir
    sp = _mk(log1, kv, cache_wt_tokens=WT_PAST_PROMPT)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_prompt_of(sp, PROMPT_TOKENS) for _ in range(N_CONV)]
        contended = _contended(sp, prompts, N_CONV)
        log = _log(log1)
    finally:
        sp.stop()

    assert "indexed " in log and "cache entries from disk" in log, (
        "the restart indexed nothing, so there was no unnamed record for a refused write-down to land on\n" + _pool_lines(log))
    assert COVERED_BY_DISK.search(log), (
        "no write-down met the record the disk already holds: the covered path was not reached\n" + _pool_lines(log))
    assert DID_NOT_LAND.search(log), (
        "the cap refused a write-down without saying so: the copy should have been taken over the ceiling\n"
        + _pool_lines(log))
    assert not RESTORE_FAILED.search(log), (
        "a written-down generation failed to come back\n" + _pool_lines(log))
    for i, body in contended.items():
        assert body["content"] == alone[i]["content"], (
            f"conversation {i} diverged after a write-down was refused and its copy kept")


def _delete_written_down_records(log_path: str, kv: str, stop: threading.Event, deleted: list[str]) -> None:
    """each time the log says a suspended state was written down, delete the record files written in the last
    seconds: the disk loses the record under a sequence that still names it"""
    seen = 0
    while not stop.is_set():
        try:
            n = len(WROTE_DOWN.findall(_log(log_path)))
        except OSError:
            n = 0
        if n > seen:
            seen = n
            now = time.time()
            for name in os.listdir(kv):
                path = os.path.join(kv, name)
                if name.startswith("l2p-") and name.endswith(".spill") and now - os.path.getmtime(path) < 3.0:
                    os.remove(path)
                    deleted.append(name)
        time.sleep(0.02)


def test_a_state_whose_record_is_gone_is_prefilled_again(tmp_path):
    """The record a write-down just wrote is deleted from the disk (a parked record is protected from the tier's own
    trim, so the test takes the file away itself), and the sequence's uid names an entry with no file behind it when
    the pool has room for it again. Nothing can be installed under the id: the prompt is processed again (the answer
    is the one an uninterrupted turn gives) rather than the restore failing into a 500 for the waiter."""
    kv = str(tmp_path / "kv")
    os.makedirs(kv)
    log = str(tmp_path / "gone.log")
    sp = _mk(log, kv)
    sp.start(timeout_seconds=180)
    stop = threading.Event()
    deleted: list[str] = []
    try:
        _wait_ready(sp)
        prompts = [_prompt_of(sp, PROMPT_TOKENS) for _ in range(N_CONV)]
        alone = [_complete(sp, prompts[i], i) for i in range(N_CONV)]
        watcher = threading.Thread(target=_delete_written_down_records, args=(log, kv, stop, deleted))
        watcher.start()
        contended = _contended(sp, prompts, N_CONV)
        stop.set()
        watcher.join()
        text = _log(log)
    finally:
        stop.set()
        sp.stop()

    assert WROTE_DOWN.search(text), (
        "no write-down landed, so no record could go missing: " + _pool_lines(text))
    assert deleted, "a write-down landed but no record file was there to delete: " + _pool_lines(text)
    assert STATE_GONE.search(text), (
        "the deleted record was not reported gone on the resume: the path proved nothing\n" + _pool_lines(text))
    assert REPREFILLED.search(text), (
        "a state whose record is gone was not prefilled again\n" + _pool_lines(text))
    assert not RESTORE_FAILED.search(text), (
        "a state whose record is gone still went through a failing restore\n" + _pool_lines(text))
    for i, body in contended.items():
        assert body["timings"]["predicted_n"] == GEN_TOKENS, (
            f"conversation {i} stopped at {body['timings']['predicted_n']} of {GEN_TOKENS} tokens after its record went missing")
        assert body["content"] == alone[i]["content"], (
            f"conversation {i} diverged after its record went missing and was prefilled again")


# ---- the write-down of a model whose KV has row groups --------------------------------------------------
# spill() splits such a state into windows: the rows go to the packs and the record keeps only what a span cannot
# carry (25.1 MiB against a 221.7 MiB state in the 4B soak). The resume of that record must install it through the
# row groups - install_groups() - the way a cached prompt's restore does. Handing the partial to the whole-state
# reader is what failed in soak 20261214-005627 lifetime 0 with 'invalid seq_id-agnostic kv cell' and
# 'failed to restore target KV state (26346076 bytes)' (the partial's size, 25.126 MiB), twice each.
GROUPED_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))
GROUPED_POOL    = 2048   # cells: one conversation fits, a second finds the pool full and takes a copy
GROUPED_PROMPT  = 1500   # tokens: a copy is a few tenths of a MiB
GROUPED_N_CONV  = 5
GROUPED_CAP_MIB = 1      # below the sum of the copies the arrivals hold, so the oldest is written down


def _mk_grouped(log_path: str, kv_dir: str) -> ServerProcess:
    if not os.path.exists(GROUPED_MODEL):
        pytest.skip(f"test model with row groups not available: {GROUPED_MODEL}")
    sp = ServerProcess()
    sp.model_file = GROUPED_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = GROUPED_N_CONV
    sp.n_ctx = GROUPED_POOL
    # the dummy is trained at 256 tokens and the server caps a seat there; a conversation cannot oversubscribe
    # the pool inside that, and the cap's rung needs one that does
    sp.override_kv = f"qwen4exp.context_length=int:{GROUPED_POOL}"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.pool_static = True
    sp.cache_ram = 64
    sp.cache_tier_disk_mib = 512
    sp.slot_save_path = kv_dir
    sp.cache_group_tokens = 32
    # no write-through at a reply's end: the alone runs below would put a record of the whole conversation on
    # the disk, and the write-down of the suspended generation would be refused as covered instead of landing
    sp.cache_write_at_reply_end = "off"
    sp.pool_admit = "quantum"
    sp.pool_turn_tokens = 0
    sp.pool_suspend_host_max_mib = GROUPED_CAP_MIB if supports_flag("--pool-suspend-host-max-mib") else None
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.log_path = log_path
    return sp


def _grouped_prompt(sp: ServerProcess, i: int, n_tokens: int) -> str:
    # a distinct head per conversation: identical prompts would let one write-down's record supersede another's
    r = sp.make_request("POST", "/tokenize", data={"content": SENTENCE})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return f"Conversation {i}: " + SENTENCE * (n_tokens // per + 1)


def test_a_written_down_record_split_into_row_groups_comes_back_through_its_rows(tmp_path):
    """The write-down of a generation on a model whose KV has row groups lands as a grouped record: its rows are
    in the packs, its payload is the part a span cannot carry. The resume must install that record through its
    row groups, not read the partial payload as a whole state - which the whole-state reader refused with
    'invalid seq_id-agnostic kv cell' and threw the conversation away. Every request comes back with the answer
    it gave on an idle pool."""
    kv = str(tmp_path / "kv")
    os.makedirs(kv)
    log = str(tmp_path / "grouped.log")

    # the reference answers on an idle pool, from a cache dir of their own so no record written here can answer
    # for the contended run
    ref_kv = str(tmp_path / "ref-kv")
    os.makedirs(ref_kv)
    ref_log = str(tmp_path / "grouped-ref.log")
    sp = _mk_grouped(ref_log, ref_kv)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_grouped_prompt(sp, i, GROUPED_PROMPT) for i in range(GROUPED_N_CONV)]
        alone = [_complete(sp, prompts[i], i) for i in range(GROUPED_N_CONV)]
    finally:
        sp.stop()

    # the contended run has no record of these conversations on its disk, so the cap's write-down of the oldest
    # copy is the first write of one - and on this model that write is the grouped shape
    sp = _mk_grouped(log, kv)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompts = [_grouped_prompt(sp, i, GROUPED_PROMPT) for i in range(GROUPED_N_CONV)]
        contended = _contended(sp, prompts, GROUPED_N_CONV)
        text = _log(log)
    finally:
        sp.stop()

    assert WROTE_DOWN.search(text), (
        "no write-down landed, so no grouped record was ever written: " + _pool_lines(text))
    assert ROW_GROUPS.search(text), (
        "the write-down landed as a whole state: the grouped shape was not reached\n" + _pool_lines(text))
    assert GROUPED_RESTORE.search(text), (
        "a written-down record was not installed through its row groups\n" + _pool_lines(text))
    assert not RESTORE_FAILED.search(text), (
        "a grouped record's partial payload reached the whole-state reader\n" + _pool_lines(text))
    assert not COVERED_BY_DISK.search(text) and not STATE_GONE.search(text), (
        "another write-down path answered here: the grouped install proved nothing\n" + _pool_lines(text))
    for i, body in contended.items():
        assert body["timings"]["predicted_n"] == GEN_TOKENS, (
            f"conversation {i} stopped at {body['timings']['predicted_n']} of {GEN_TOKENS} tokens")
        assert body["content"] == alone[i]["content"], (
            f"conversation {i} diverged after its grouped record was restored")
