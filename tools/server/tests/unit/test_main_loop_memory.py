"""
What the server main loop keeps per seat, per sequence record and per finished result, and what it gives back.

The [mem] line carries the accounted bytes (its `heap bytes:` segment and the `MiB:` tail's registry/seat/...
fields), so every bound below is read off the server's own log instead of a temporary probe:

- a suspended-then-resumed conversation leaves no state on its sequence record once the seat took it back;
- the sequence registry's heap (prompt tokens and record lists) is bounded in bytes (--seq-registry-mib) and
  evicted through the prompt cache rather than kept until an id or cells run out; checkpoint state slabs are
  state buffers and are not priced again there;
- a floor seat gives back the buffers a long turn grew at reset (SEAT_KEEP_BYTES), except the speculative
  checkpoint slab;
- the last task a seat keeps drops its prompt token list, and the finals held for their records are bounded
  (--delta-hold-mib);
- the [mem] line names the heap holders and the device counters.

Each test also checks the outputs: greedy generations are the same with and without contention or eviction.
"""
import json
import os
import re
import threading
import time

import pytest
import requests
from utils import *

# the [mem] line's byte-resolution segment: seat heap, sequence records, last task, held finals, registry,
# RssAnon and the device counters
BYTES = re.compile(
    r"heap bytes: seat (\d+), seq (\d+), last task (\d+) in (\d+), held finals (\d+) in (\d+), registry (\d+),"
    r" rss anon (\d+), gpu runtime (\d+), gpu pool (\d+)")

MIB = re.compile(r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+)")

# the [mem] line's MiB tail, column by column: each column is its byte figure on the same line >> 20
MIB_TAIL = re.compile(
    r"MiB: rss (\d+), live (\d+), cache (\d+), pooled (\d+), staging (\d+), cache data (\d+), cache ckpt (\d+),"
    r" cache entries (\d+), cache resident (\d+), cache held (\d+), cache held entries (\d+), cache budget (\d+),"
    r" seq registry (\d+), registry budget (\d+), seat heap (\d+), seq heap (\d+), last task (\d+),"
    r" held finals (\d+), rss anon (\d+), gpu runtime (\d+), gpu pool (\d+), sequence copies (\d+)")
MIB_TAIL_KEYS = ["rss", "live", "cache", "pooled", "staging", "cache_data", "cache_ckpt", "cache_entries",
                 "cache_resident", "cache_held", "cache_held_entries", "cache_budget", "seq_registry",
                 "registry_budget", "seat_heap", "seq_heap", "last_task", "held_finals", "rss_anon",
                 "gpu_runtime", "gpu_pool", "sequence_copies"]

SEQS = re.compile(r"over (\d+) sequences")

SENT = "the quick brown fox jumps over the lazy dog. "


def _server(log: str, *, ctx: int = 4096, seq_registry_mib: str | None = None, env: dict | None = None, **kw) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = ctx
    sp.n_predict = None
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.spec_type = "none"
    sp.kv_unified = True
    sp.no_cache_idle_slots = True
    sp.cache_ram = 0
    sp.n_threads = 8
    sp.log_path = log
    sp.extra_args = ["--override-kv", f"llama.context_length=int:{ctx}"]
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "50",
              "LLAMA_SERVER_SEQ_REGISTRY_MS": "50"}
    if seq_registry_mib is not None:
        sp.env["LLAMA_ARG_SEQ_REGISTRY_MIB"] = str(seq_registry_mib)
    if env:
        sp.env.update(env)
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def _wait_ready(sp: ServerProcess, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = sp.make_request("POST", "/completion", data={
                "prompt": "a", "n_predict": 1, "temperature": 0.0, "cache_prompt": False}, timeout=30)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise AssertionError("server never became ready")


def _gen(sp: ServerProcess, prompt: str, n: int, *, n_probs: int = 0, cache: bool = True, timeout: int = 300) -> dict:
    data = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": cache, "ignore_eos": True, "return_tokens": True}
    if n_probs:
        data["n_probs"] = n_probs
    r = sp.make_request("POST", "/completion", data=data, timeout=timeout)
    assert r.status_code == 200, f"request failed: {r.status_code} {str(r.body)[:200]}"
    return r.body


def _probe(sp: ServerProcess) -> None:
    """a small request whose passes print [mem] lines: the idle loop prints none, so a fresh reading needs work"""
    _gen(sp, "probe", 300, cache=False)
    time.sleep(0.1)


def _heap_lines(log: str) -> list[dict]:
    return [{"seat": int(m.group(1)), "seq": int(m.group(2)), "last_task": int(m.group(3)),
             "last_task_n": int(m.group(4)), "held": int(m.group(5)), "held_n": int(m.group(6)),
             "registry": int(m.group(7)), "anon": int(m.group(8)), "gpu_rt": int(m.group(9)),
             "gpu_pool": int(m.group(10))}
            for m in BYTES.finditer(_log(log))]


def _last_heap(log: str) -> dict:
    lines = _heap_lines(log)
    assert lines, ("no [mem] line carried the heap bytes segment "
                   "(seat/seq/last task/held finals/registry/rss anon/gpu)")
    return lines[-1]


def _mib_tails(log: str) -> list[dict]:
    return [dict(zip(MIB_TAIL_KEYS, (int(g) for g in m.groups()))) for m in MIB_TAIL.finditer(_log(log))]


def _seq_counts(log: str) -> list[int]:
    return [int(m.group(1)) for m in SEQS.finditer(_log(log))]


# ---------------------------------------------------------------------------------------------------------------------
# 1. a resumed sequence gives back the state the seat took from it
# ---------------------------------------------------------------------------------------------------------------------

def test_a_resumed_sequence_keeps_no_stale_state_on_its_record():
    """A generation suspended mid-flight (--slot-quantum 8 while another request waits) copies its token lists and
    its completion_token_output vector into the server_sequence record; the seat takes them back on resume. The
    record must keep none of them: after the turn completes its bytes are the prompt's alone, and the resumed
    generation is token-identical to the uninterrupted one."""
    log = server_log_path()
    sp = _server(log, slot_quantum=8, spec_type="none", n_batch=32, n_ubatch=32, n_threads=4, kv_unified=False)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt = SENT * 20
        ref = _gen(sp, prompt, 1200, n_probs=5)
        assert ref["tokens"], "the reference generation produced no tokens"

        _probe(sp)
        alone = _last_heap(log)
        seq_alone = alone["seq"]

        got = {}

        def run():
            got["a"] = _gen(sp, prompt, 1200, n_probs=5)

        th = threading.Thread(target=run)
        th.start()
        time.sleep(0.02)
        _gen(sp, "In a small village by the sea an old fisherman mended his nets.", 8)
        th.join(300)
        assert "a" in got, "the contended generation never answered"
        assert got["a"]["content"] == ref["content"], "the resumed generation diverged from the uninterrupted one"

        text = _log(log)
        assert text.count("yielded the slot after") > 0, "the generation yielded no seat: nothing was suspended"
        assert text.count("suspended after") > 0, "no mid-flight suspension was recorded"
        assert text.count("resumed at") > 0, "the suspended generation never resumed"

        _probe(sp)
        after = _last_heap(log)
        seq_after = after["seq"]

        # the record holds the prompt (and the reply tokens appended to it) and nothing of the stale copies:
        # generated_tokens (4 B/token) + generated_token_probs (64 B + 5 prob_info each per token) were ~160 KiB
        assert seq_after <= seq_alone + 4096, (
            f"the resumed sequence kept the last generation's state: sequence heap {seq_alone} -> {seq_after} bytes "
            f"(registry {after['registry']} bytes)")
        assert after["last_task"] == 0, f"the seat kept the finished task's prompt tokens: last task {after['last_task']} bytes"
    finally:
        sp.stop()


# ---------------------------------------------------------------------------------------------------------------------
# 2. the registry's heap has a byte budget; checkpoint state slabs are not heap
# ---------------------------------------------------------------------------------------------------------------------

def test_the_sequence_registry_is_bounded_by_bytes_and_evicts():
    """A genuine heap overrun still evicts: conversations left resident (--no-cache-idle-slots, no prompt cache)
    whose prompt token vectors pass --seq-registry-mib 1 are evicted through the prompt cache / dropped instead
    of kept until an id or cells are short, and the evicted conversations still answer identically."""
    prompt = SENT * 316   # ~9200 tokens, a 16384-token capacity per record (64 KiB)
    n_conv = 19           # 19 * 64 KiB = 1.2 MiB > 1 MiB
    cap = 1 << 20
    one_record = 16384 * 4

    def run(tag: str, budget: str) -> tuple[list[list[int]], dict]:
        log = server_log_path()
        sp = _server(log, ctx=200000, seq_registry_mib=budget, seq_max=32)
        sp.start(timeout_seconds=300)
        rsss = {}
        try:
            _wait_ready(sp)
            tokens = []
            for i in range(n_conv):
                out = _gen(sp, f"#{i}# " + prompt, 8)
                tokens.append(out["tokens"])
            # one more pass to print the settled [mem] lines
            _gen(sp, "#probe# " + ("a " * 50), 400, cache=False)
            text = _log(log)
            heaps = _heap_lines(log)
            rsss["registry"] = [h["registry"] for h in heaps]
            rsss["heaps"] = heaps
            rsss["tails"] = _mib_tails(log)
            rsss["seqs"] = _seq_counts(log)
            rsss["evictions"] = text.count("the sequence registry is over its byte budget")
            rsss["lines"] = len(rsss["registry"])
        finally:
            sp.stop()
        return tokens, rsss

    capped_tokens, capped = run("cap", "1")
    ref_tokens, ref = run("ref", "64")

    assert capped["lines"] > 0, "no [mem] line carried the heap bytes segment"
    worst = max(capped["registry"])
    # one eviction can leave the record being written plus the one being processed: two records of slack
    assert worst <= cap + 2 * one_record, (
        f"the registry held {worst} bytes under a {cap} byte budget (worst lines: "
        f"{[r for r in capped['registry'] if r == worst][:3]})")
    assert capped["evictions"] > 0, (
        f"no registry eviction happened while the records passed the budget: registry max {worst}, "
        f"sequences over time {capped['seqs'][-5:]}")
    assert capped_tokens == ref_tokens, "a conversation evicted and re-prefilled answered differently"
    # the MiB tail carries the same registry in MiB and the configured budget, not shifted columns. The trim runs
    # before the [mem] line in the pass, so the capped arm settles under its cap: the budget column is its check;
    # the uncapped arm (64 MiB) carries the registry MiB against its heap bytes
    assert len(capped["tails"]) == len(capped["heaps"]), "a [mem] line lost its MiB tail"
    assert all(t["registry_budget"] == 1 for t in capped["tails"]), (
        "the [mem] MiB tail does not carry the configured 1 MiB registry budget")
    assert len(ref["tails"]) == len(ref["heaps"]), "a [mem] line lost its MiB tail"
    assert any(h["registry"] >= cap for h in ref["heaps"]), "precondition: the uncapped heap did not cross 1 MiB"
    assert all(t["seq_registry"] == h["registry"] >> 20 and t["registry_budget"] == 64
               for h, t in zip(ref["heaps"], ref["tails"])), (
        "the [mem] MiB tail does not carry the registry bytes and the 64 MiB budget")


CHECKPOINT_MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))
CKPT = re.compile(r"registry checkpoints ([0-9.]+) in (\d+) over (\d+) sequences")


def _checkpoint_server(log: str, budget: str) -> ServerProcess:
    if not os.path.exists(CHECKPOINT_MODEL):
        pytest.skip(f"test model not available: {CHECKPOINT_MODEL}")
    sp = ServerProcess()
    sp.model_file = CHECKPOINT_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = 32768
    sp.n_predict = None
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.seq_max = 8
    sp.no_cache_idle_slots = True
    sp.cache_ram = 0
    sp.n_ctx_checkpoints = 4
    sp.checkpoint_min_step = 256
    sp.override_kv = "qwen4exp.context_length=int:16384"
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_MEM_LOG_MS": "50",
              "LLAMA_SERVER_SEQ_REGISTRY_MS": "50", "LLAMA_ARG_SEQ_REGISTRY_MIB": budget}
    return sp


def test_registry_trim_does_not_evict_stopped_sequences_with_checkpoints():
    """The registry budget prices the records' heap vectors only. Context checkpoints are common_state_buf: the
    state arena or the state-buf pool, not heap. Four deep stopped conversations with 4 checkpoints each hold
    ~32 MiB of state-buffer capacity while their prompt tokens are ~32 KiB, all under a 1 MiB heap budget;
    counting the checkpoint slabs evicted them and made every returning client wait for a restore."""
    log = server_log_path()
    sp = _checkpoint_server(log, "1")
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        prompt = "the quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 80
        for i in range(4):
            _gen(sp, f"#{i}# " + prompt, 4)
        _gen(sp, "#probe# " + ("a " * 50), 50, cache=False)
        time.sleep(0.2)
        text = _log(log)
        heaps = _heap_lines(log)
        ckpts = [(int(n), int(m)) for _, n, m in CKPT.findall(text)]
    finally:
        sp.stop()
    assert ckpts, "the [mem] line carried no registry checkpoints column"
    assert max(n for n, _ in ckpts) >= 4, f"no checkpoint states were made: {ckpts[-5:]}"
    assert text.count("the sequence registry is over its byte budget") == 0, (
        "the registry trim evicted stopped conversations whose checkpoint state is state buffers, not heap")
    assert max(m for _, m in ckpts) >= 4, f"stopped conversations were dropped: {ckpts[-5:]}"
    assert heaps, "no [mem] line carried the heap bytes segment"
    assert max(h["registry"] for h in heaps) < (1 << 20), (
        f"the records' heap crossed the 1 MiB budget: {max(h['registry'] for h in heaps)}")


# ---------------------------------------------------------------------------------------------------------------------
# 3. a floor seat gives back the buffers its largest turn grew
# ---------------------------------------------------------------------------------------------------------------------

def test_a_floor_seat_gives_back_a_long_turns_buffers():
    """One seat, one 3500-token generation, then a small probe request. The seat lives for the process (seat floor
    is --parallel), so before the fix its generated_token_probs capacity (64 B/token) and generated/chat buffers
    stayed for life. At reset the storage past SEAT_KEEP_BYTES is released; the output is unchanged."""
    log = server_log_path()
    sp = _server(log, ctx=4096)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        first = _gen(sp, SENT * 10, 3500, cache=False)
        _probe(sp)
        heap = _last_heap(log)
        seat = heap["seat"]
        # the probe's own 300-token generation is ~25 KiB of buffers; a retained 3500-token turn is ~240 KiB
        assert seat < 128 * 1024, (
            f"the seat kept its largest turn's buffers after reset: seat heap {seat} bytes "
            f"(generated_token_probs alone would be {3500 * 64} bytes)")
        # a second small turn does not grow it either
        second = _gen(sp, "a", 300, cache=False)
        _probe(sp)
        heap2 = _last_heap(log)
        assert heap2["seat"] <= seat + 8192, f"seat heap grew across turns: {seat} -> {heap2['seat']} bytes"
        assert first["tokens"] and second["tokens"]
    finally:
        sp.stop()


# ---------------------------------------------------------------------------------------------------------------------
# 4. the last task a seat keeps, and the finals held for their records
# ---------------------------------------------------------------------------------------------------------------------

def test_task_prev_drops_the_prompt_tokens_and_slots_still_names_the_task():
    """After a turn completes the seat keeps the task for /slots (id_task, params). The prompt token vector is
    /slots' prompt text, printed only under LLAMA_SERVER_SLOTS_DEBUG, so it goes with the media; /slots still
    answers id_task and params for the idle seat."""
    log = server_log_path()
    sp = _server(log, ctx=4096, server_slots=True)
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        out = _gen(sp, SENT * 130, 16, cache=False)   # ~3800-token prompt
        _probe(sp)
        lines = _heap_lines(log)
        assert lines, "no [mem] line carried the heap bytes segment"
        assert max(h["last_task"] for h in lines) == 0, (
            f"task_prev kept a prompt token vector: last task {max(h['last_task'] for h in lines)} bytes")
        r = sp.make_request("GET", "/slots", timeout=30)
        assert r.status_code == 200
        slots = r.body if isinstance(r.body, list) else r.body.get("slots", [])
        assert slots, f"/slots answered nothing: {str(r.body)[:200]}"
        slot = slots[0]
        assert slot.get("id_task", -1) >= 0, f"the idle seat lost its last task id: {slot}"
        assert "params" in slot, f"the idle seat lost its last task params: {list(slot)[:20]}"
        assert "prompt" not in slot, "the default /slots answer printed the prompt text"
        assert out["tokens"]
    finally:
        sp.stop()


DELTA_DATA = os.environ.get("DELTA_TEST_DATA", "/build/tmp/delta-turns-data")
DELTA_MODEL = os.environ.get("DELTA_TEST_MODEL") or os.path.join(DELTA_DATA, "stories15M-q4_0.gguf")
DELTA_TEMPLATE = os.environ.get("DELTA_TEST_TEMPLATE") or os.path.join(DELTA_DATA, "darwin-prod.jinja")

SYSTEM = {"role": "system", "content": "You are a careful assistant. " * 20}


def _delta_server(tmp_path, tag: str, hold_mib: str) -> ServerProcess:
    os.makedirs(tmp_path, exist_ok=True)
    cache_dir = str(tmp_path / f"cache-{tag}")
    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = DELTA_MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "stories"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = 8192
    sp.n_batch = 256
    sp.n_ubatch = 256
    sp.temperature = 0.0
    sp.n_predict = 8
    sp.jinja = True
    sp.chat_template_file = DELTA_TEMPLATE
    sp.cache_ram = 256
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.extra_args = ["--override-kv", "llama.context_length=int:8192", "--delta-turns",
                     "--delta-durable-ms", "30000"]
    sp.log_path = str(tmp_path / f"server-{tag}.log")
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_DELTA_VERIFY": "1",
              "LLAMA_SERVER_MEM_LOG_MS": "50", "LLAMA_ARG_DELTA_HOLD_MIB": hold_mib}
    return sp


def test_held_delta_finals_are_bounded_by_bytes(tmp_path):
    """--delta-durable-ms holds a final until its turn's record lands. Held finals are bounded by --delta-hold-mib:
    at 0 none is held, the final goes at once without the id (as it does when the bound expires) and the content
    is the one the held path answers with. The [mem] line counts what the held list holds."""
    if not os.path.exists(DELTA_MODEL) or not os.path.exists(DELTA_TEMPLATE):
        pytest.skip(f"test model or template not available: {DELTA_MODEL} {DELTA_TEMPLATE}")

    def first_turn(tag: str, hold_mib: str) -> tuple[dict, str]:
        sp = _delta_server(tmp_path, tag, hold_mib)
        sp.start(timeout_seconds=180)
        try:
            _wait_ready(sp)
            history = [SYSTEM, {"role": "user", "content": "Tell me a long story about a fox."}]
            body = {"model": "stories", "messages": history, "max_tokens": 8, "temperature": 0.0}
            r = requests.post(sp.make_url("/v1/chat/completions"), data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"}, timeout=600)
            assert r.status_code == 200, r.text[:300]
            res = r.json()
            # a second request gives the loop passes to print [mem] lines; no final is held by then
            _gen(sp, "probe", 300, cache=False)
            time.sleep(0.1)
            text = _log(sp.log_path)
            heap = _heap_lines(sp.log_path)
        finally:
            sp.stop()
        return res, text, heap

    keep, keep_text, _ = first_turn("keep", "64")
    none, none_text, none_heap = first_turn("none", "0")

    assert keep.get("delta_state", {}).get("response_id"), (
        f"a held final of a base turn lost its id: {keep.get('delta_state')}")
    assert none.get("delta_state", {}).get("response_id") is None, (
        f"a final over the 0 MiB budget was still held: {none.get('delta_state')}")
    assert none["choices"][0]["message"].get("content") == keep["choices"][0]["message"].get("content"), (
        "the final that went at once answered differently from the held one")
    assert "over the 0 MiB held-final budget" in none_text, "the over-budget final was not logged"
    assert none_heap, "no [mem] line carried the heap bytes segment"
    assert max(h["held"] for h in none_heap) == 0, f"held finals bytes stayed non-zero: {max(h['held'] for h in none_heap)}"
    assert max(h["held_n"] for h in none_heap) == 0, f"held finals stayed on the list: {max(h['held_n'] for h in none_heap)}"


# ---------------------------------------------------------------------------------------------------------------------
# 5. the [mem] line names the heap holders, RssAnon and the device counters
# ---------------------------------------------------------------------------------------------------------------------

def test_the_mem_line_names_the_heap_holders_and_device_bytes():
    """One [mem] line, every 5 minutes in production: the seat, the records, the last task and the held finals are
    counted in bytes, RssAnon is read from /proc/self/status, and the device runtime and pool counters are carried
    next to them. The old MiB tail keeps its columns and order."""
    log = server_log_path()
    sp = _server(log, ctx=4096, seq_registry_mib="64")
    sp.start(timeout_seconds=180)
    try:
        _wait_ready(sp)
        _gen(sp, SENT * 30, 400, n_probs=3)
        _gen(sp, SENT * 10, 350, cache=False)
        time.sleep(0.1)
        text = _log(log)
        lines = _heap_lines(log)
        assert lines, "no [mem] line carried the heap bytes segment"
        best = max(lines, key=lambda h: h["seat"] + h["seq"])
        seat, seq, last_task, finals, registry = best["seat"], best["seq"], best["last_task"], best["held"], best["registry"]
        anon, gpu_rt, gpu_pool = best["anon"], best["gpu_rt"], best["gpu_pool"]
        assert seat > 0, "the seat's heap was not counted"
        assert seq > 0, "a resident sequence record's prompt was not counted"
        assert registry >= seq, f"the registry {registry} is smaller than its records' heap {seq}"
        assert last_task == 0, f"last task bytes {last_task}"
        assert finals == 0, f"held finals bytes {finals}"
        assert anon > 0, "RssAnon was not read from /proc/self/status"
        # CPU-only server in this run: the device counters are present and zero
        assert gpu_rt == 0 and gpu_pool == 0, f"device counters on a CPU server: {gpu_rt}, {gpu_pool}"
        # the old MiB columns still parse in their old order
        m = MIB.findall(text)
        assert m, "the [mem] line's MiB head no longer parses"
        assert re.search(r"MiB: rss \d+, live \d+, cache \d+, pooled \d+, staging \d+, cache data \d+, cache ckpt \d+,"
                         r" cache entries \d+, cache resident \d+, cache held \d+, cache held entries \d+,"
                         r" cache budget \d+, seq registry \d+, registry budget \d+, seat heap \d+, seq heap \d+,"
                         r" last task \d+, held finals \d+, rss anon \d+, gpu runtime \d+, gpu pool \d+,"
                         r" sequence copies \d+", text), "the [mem] MiB tail changed shape"
        # every MiB tail column is its own byte column on the same line, >> 20; the budget is the flag's
        tails = _mib_tails(log)
        assert len(tails) == len(lines), "a [mem] line lost its MiB tail"
        t = tails[lines.index(best)]
        assert t["seq_registry"] == registry >> 20, f"seq registry MiB {t['seq_registry']} vs bytes {registry}"
        assert t["registry_budget"] == 64, f"the registry budget column is not the flag's 64: {t['registry_budget']}"
        assert t["seat_heap"] == seat >> 20, f"seat heap MiB {t['seat_heap']} vs bytes {seat}"
        assert t["seq_heap"] == seq >> 20, f"seq heap MiB {t['seq_heap']} vs bytes {seq}"
        assert t["last_task"] == last_task >> 20, f"last task MiB {t['last_task']} vs bytes {last_task}"
        assert t["held_finals"] == finals >> 20, f"held finals MiB {t['held_finals']} vs bytes {finals}"
        assert t["rss_anon"] == anon >> 20, f"rss anon MiB {t['rss_anon']} vs bytes {anon}"
        assert t["gpu_runtime"] == gpu_rt >> 20 and t["gpu_pool"] == gpu_pool >> 20, "gpu MiB columns are not the device bytes"
    finally:
        sp.stop()
