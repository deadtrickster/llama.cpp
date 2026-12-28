import glob
import os
import re
import shutil
import time

import pytest
from utils import *

# [spill-cost] LLAMA_SERVER_SPILL_COST=1: the disk tier writes only what is worth its wear.
#
# Three gates, all cache contents only - what is written restores exactly as before:
#   1. retention: an entry whose priority is under the offload threshold (30, TRT-LLM's evictionPolicy scale) is
#      dropped rather than written. Admission is on second touch: a conversation's state reaches the disk only once
#      that conversation has come back at least once (its prompt, or a prefix of it, was served before). The first
#      turn of a conversation is RAM-only, and a conversation that never returns is never written (FastAsFuck found
#      251 of 279 disk entries were such one-shots).
#   2. worth: re-prefilling the entry has to cost more than 1.25x the measured disk round trip (Strata's
#      SpillCost). The rates are our own runs': prefill tokens/ms (prompt passes of >= 512 tokens), record bytes/ms
#      written and bytes/ms read back. A record whose re-prefill is cheaper than its round trip is not written.
#   3. budget: LLAMA_SERVER_SPILL_BUDGET_MIB_H caps the bytes the tier writes in an hour.
# Every refusal is counted, by gate, in the wear snapshot and /metrics (llamacpp:cache_write_refused_total).

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
SNOW = "Snow fell on the mountain pass and the road closed for the night before the trucks came. "

SPILL_NAME = re.compile(r"l2p-.+-([0-9]+)-[0-9a-f]{16}\.spill$")


def make_server(cache_dir: str, log: str, env: dict | None = None, **kw) -> ServerProcess:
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
    sp.n_ctx = 512
    # the dummy is trained at 256 tokens and the server caps a seat at that, which is too short for the records
    # and restore checks these tests make
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    # no write-through chunks: the only writer a turn has is its reply-end record, which is what these tests price
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 32
    sp.checkpoint_min_step = 32
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = TEMPLATE
    sp.server_metrics = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", **(env or {})}
    for k, v in kw.items():
        setattr(sp, k, v)
    return sp


SPILL_COST = {"LLAMA_SERVER_SPILL_COST": "1"}


def chat(server: ServerProcess, messages: list[dict]) -> dict:
    res = server.make_request("POST", "/v1/chat/completions", data={
        "messages": messages, "n_predict": 4, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def n_tokens(server: ServerProcess, messages: list[dict]) -> int:
    res = server.make_request("POST", "/apply-template", data={"messages": messages})
    assert res.status_code == 200, f"/apply-template failed: {res.body}"
    res = server.make_request("POST", "/tokenize", data={"content": res.body["prompt"], "parse_special": True})
    assert res.status_code == 200, f"/tokenize failed: {res.body}"
    return len(res.body["tokens"])


def metrics(server: ServerProcess) -> dict:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"
    out = {}
    for line in res.body.splitlines():
        if line.startswith("llamacpp:cache_"):
            name, value = line.rsplit(" ", 1)
            out[name] = float(value)
    return out


def records(cache_dir: str) -> dict[int, str]:
    """token count -> path, for every record on disk"""
    out = {}
    for path in glob.glob(os.path.join(cache_dir, "l2p-*")):
        m = SPILL_NAME.search(os.path.basename(path))
        if m:
            out[int(m.group(1))] = path
    return out


def settle(cache_dir: str, quiet_s: float = 0.4, timeout_s: float = 20.0) -> dict[int, str]:
    """the records once the writer has stopped: a snapshot is handed to the L2 thread and the reply goes out first"""
    deadline = time.time() + timeout_s
    prev = records(cache_dir)
    quiet = time.time() + quiet_s
    while time.time() < deadline:
        time.sleep(0.05)
        cur = records(cache_dir)
        if cur != prev:
            prev, quiet = cur, time.time() + quiet_s
        elif time.time() >= quiet:
            return cur
    return prev


def read_log(path: str) -> str:
    with open(path) as f:
        return f.read()


def l2_lines(log: str) -> str:
    return "".join(l for l in read_log(log).splitlines(True) if "L2:" in l or "[spill-cost]" in l)


def refused(server: ServerProcess, gate: str) -> int:
    return int(metrics(server).get(f"llamacpp:cache_write_refused_total{{gate=\"{gate}\"}}", 0.0))


def wait_refused(server: ServerProcess, gate: str, timeout_s: float = 10.0) -> int:
    """a refusal is counted on the server thread after the reply has gone out, so it can trail the response"""
    deadline = time.time() + timeout_s
    n = refused(server, gate)
    while n == 0 and time.time() < deadline:
        time.sleep(0.1)
        n = refused(server, gate)
    return n


def test_a_one_shot_request_never_reaches_the_disk(tmp_path):
    """Admission on second touch: a conversation's first turn is not written, its second turn IS written, and a
    conversation that never comes back is never written."""
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, env=SPILL_COST)
    server.start()
    try:
        # a conversation that never returns: one turn, and nothing reaches the disk for it
        one_shot = [{"role": "user", "content": "A different question. " + SNOW * 4}]
        chat(server, one_shot)
        n_one_shot = n_tokens(server, one_shot)
        assert settle(cache_dir, quiet_s=1.0) == {}, \
            f"a conversation that never returned wrote to the disk:\n{l2_lines(log)[-3000:]}"
        assert wait_refused(server, "retention") >= 1, \
            f"the one-shot's write was not refused by retention: {metrics(server)}"

        # first turn of a conversation: still nothing written, refused by the retention gate
        prompt = "Q. " + FOX * 8
        first = chat(server, [{"role": "user", "content": prompt}])
        assert settle(cache_dir, quiet_s=1.0) == {}, \
            f"a first turn wrote to the disk:\n{l2_lines(log)[-3000:]}"
        assert wait_refused(server, "retention") >= 2, \
            f"the first turn's write was not refused by retention: {metrics(server)}"

        # the same conversation comes back: its state goes to disk
        chat(server, [{"role": "user", "content": prompt},
                      {"role": "assistant", "content": first["choices"][0]["message"]["content"]},
                      {"role": "user", "content": "And then? " + SNOW}])
        written = settle(cache_dir)
        assert written, f"the second turn of a conversation was not written:\n{l2_lines(log)[-3000:]}"
        assert metrics(server).get("llamacpp:cache_records_total", 0.0) >= 1
    finally:
        server.stop()

    # a shutdown writes what the tier holds, and the conversation that never came back is not of them: its state
    # is at its one turn (plus what it generated), and no record names that
    spent = [n for n in records(cache_dir) if n_one_shot <= n <= n_one_shot + 16]
    assert not spent, \
        f"the never-returning conversation's state reached the disk: {records(cache_dir)} (its turn is {n_one_shot} tokens)"


def test_a_record_cheaper_to_repair_than_to_write_is_not_written(tmp_path):
    """Turn 2 is written. A fresh process restores it from a slow disk (the read is what the worth gate learns the
    round trip from): turn 3's record would re-prefill cheaper than that round trip, so it is refused. The same
    sequence on a fast disk writes turn 3's record."""
    first  = "Once upon a time there was a fox. " + FOX * 12
    second = first + " And then? " + SNOW * 4
    third  = second + " And after that? " + FOX * 2

    def run(restore_delay_ms: int, cache_dir: str, log: str) -> tuple[dict, int, int, int]:
        os.makedirs(cache_dir)
        env = dict(SPILL_COST)
        if restore_delay_ms > 0:
            env["LLAMA_SERVER_RESTORE_DELAY_MS"] = str(restore_delay_ms)

        # two turns: the first is RAM-only, the second (the conversation coming back) is written
        server = make_server(cache_dir, log, env=env)
        server.start()
        try:
            complete(server, first)
            complete(server, second)
            written = settle(cache_dir)
            assert written, f"the second turn was not written:\n{l2_lines(log)[-3000:]}"
            n_seeded = len(written)
        finally:
            server.stop()

        # a fresh process: its first request restores turn 2 and is served as a first touch; the third turn is the
        # conversation coming back, and its record is priced against the restore the process just measured
        server = make_server(cache_dir, log + ".2", env=env)
        server.start()
        try:
            complete(server, second)
            complete(server, third)
            m = metrics(server)
            return m, wait_refused(server, "worth"), n_seeded, len(settle(cache_dir))
        finally:
            server.stop()

    slow_dir = str(tmp_path / "slow")
    slow_metrics, slow_refused, slow_seeded, slow_after = run(250, slow_dir, str(tmp_path / "slow.log"))
    # the restore ran hot enough to measure: the record was read from the disk
    assert slow_metrics.get("llamacpp:cache_restores_total{source=\"disk\"}", 0.0) >= 1 or \
        "restored" in l2_lines(str(tmp_path / "slow.log") + ".2"), \
        f"the second turn did not restore from the disk:\n{l2_lines(str(tmp_path / 'slow.log') + '.2')[-3000:]}"
    assert slow_refused >= 1, \
        f"the record was written although its re-prefill was cheaper than the slow round trip: {slow_metrics}"
    assert slow_after == slow_seeded, \
        f"a record was written on the slow disk: {slow_seeded} -> {slow_after}\n{l2_lines(str(tmp_path / 'slow.log') + '.2')[-3000:]}"

    fast_dir = str(tmp_path / "fast")
    fast_metrics, fast_refused, fast_seeded, fast_after = run(0, fast_dir, str(tmp_path / "fast.log"))
    assert fast_refused == 0, f"a fast disk refused a write for its worth: {fast_metrics}"
    assert fast_after > fast_seeded, \
        f"turn 3's record was not written on the fast disk: {fast_seeded} -> {fast_after}\n{l2_lines(str(tmp_path / 'fast.log') + '.2')[-3000:]}"


def test_the_hourly_budget_stops_writes_and_counts_them(tmp_path):
    """A budget smaller than one record refuses every write past retention, names the gate, and counts the bytes it
    kept off."""
    first  = "The quick brown fox " + FOX * 8
    second = first + " And then? " + SNOW * 2

    def two_turns(server: ServerProcess) -> None:
        complete(server, first)   # first touch: RAM-only, the retention gate
        complete(server, second)  # the conversation came back: the gates that matter here are worth and budget

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, env={**SPILL_COST, "LLAMA_SERVER_SPILL_BUDGET_MIB_H": "0.01"})
    server.start()
    try:
        two_turns(server)
        assert settle(cache_dir, quiet_s=1.0) == {}, \
            f"a write went past the budget:\n{l2_lines(log)[-3000:]}"

        m = metrics(server)
        n_budget = wait_refused(server, "budget")
        assert n_budget >= 1, f"the budget refusal was not counted: {m}"
        m = metrics(server)
        assert m.get("llamacpp:cache_write_refused_bytes_total{gate=\"budget\"}", 0.0) > 0, \
            f"the bytes the budget kept off were not counted: {m}"
        assert "hourly write budget spent" in l2_lines(log), \
            f"the refusal line does not name the budget:\n{l2_lines(log)[-2000:]}"
    finally:
        server.stop()

    # the same requests with a budget that covers them are written
    ok_dir = str(tmp_path / "ok")
    os.makedirs(ok_dir)
    log_ok = str(tmp_path / "server.log.ok")
    server = make_server(ok_dir, log_ok, env={**SPILL_COST, "LLAMA_SERVER_SPILL_BUDGET_MIB_H": "64"})
    server.start()
    try:
        two_turns(server)
        assert settle(ok_dir), f"a write under the budget was refused:\n{l2_lines(log_ok)[-3000:]}"
        assert refused(server, "budget") == 0
    finally:
        server.stop()


def test_what_is_written_restores_the_same_with_the_gates(tmp_path):
    """A record the gates let through restores exactly as it does with them off: the same restored depth and the
    same reply. The gates are cache contents only."""
    first  = "Once upon a time there was a fox. " + FOX * 12
    second = first + " And then? " + SNOW * 4

    def run(env: dict, cache_dir: str, log: str) -> tuple[int, str]:
        server = make_server(cache_dir, log, env=env)
        server.start()
        try:
            body = complete(server, second, n_predict=8)
            return int(body["timings"]["cache_n"]), body["content"]
        finally:
            server.stop()

    def seed(cache_dir: str, log: str) -> None:
        os.makedirs(cache_dir)
        server = make_server(cache_dir, log)  # no gates: this is the record both runs restore
        server.start()
        try:
            complete(server, first)
            complete(server, second)
            assert settle(cache_dir), f"the seed record was not written:\n{l2_lines(log)[-3000:]}"
        finally:
            server.stop()

    gated_dir = str(tmp_path / "gated")
    seed(gated_dir, str(tmp_path / "seed-gated.log"))
    plain_dir = str(tmp_path / "plain")
    shutil.copytree(gated_dir, plain_dir)

    gated_cache_n, gated_text = run(SPILL_COST, gated_dir, str(tmp_path / "gated.log"))
    plain_cache_n, plain_text = run({}, plain_dir, str(tmp_path / "plain.log"))

    assert gated_cache_n == plain_cache_n, \
        f"the gate changed what the restore installed: {gated_cache_n} vs {plain_cache_n}"
    assert gated_cache_n > 0, "the second turn restored nothing from the disk"
    assert gated_text == plain_text, f"the gate changed the reply:\n{gated_text!r}\n{plain_text!r}"


def test_a_restart_does_not_make_a_conversation_a_first_touch_again(tmp_path):
    """Admission on second touch outlives a restart: a conversation the disk index holds has already been served,
    so a turn that comes back for it after a restart restores from its record and is written again."""
    first  = "Once upon a time there was a fox. " + FOX * 12
    second = first + " And then? " + SNOW * 4
    third  = second + " And after that? " + FOX * 2

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    # two turns: the first is RAM-only, the second (the conversation coming back) is written
    server = make_server(cache_dir, log, env=SPILL_COST)
    server.start()
    try:
        complete(server, first)
        complete(server, second)
        written = settle(cache_dir)
        assert written, f"the second turn was not written:\n{l2_lines(log)[-3000:]}"
    finally:
        server.stop()
    seeded = settle(cache_dir)

    # a fresh process: the disk index is the set of conversations the tier has served, so the returning turn is
    # not a first touch and its state reaches the disk
    server = make_server(cache_dir, log + ".2", env=SPILL_COST)
    server.start()
    try:
        body = complete(server, third)
        assert body["timings"]["cache_n"] > 0, \
            f"the returning turn did not restore from the disk: {body['timings']}\n{l2_lines(log + '.2')[-3000:]}"
        written = settle(cache_dir)
        assert set(written) - set(seeded), \
            f"the returning turn after the restart was not written:\n{l2_lines(log + '.2')[-3000:]}"
    finally:
        server.stop()


def test_a_refused_entry_is_not_priced_every_pass(tmp_path):
    """A refusal is remembered per entry: the idle clock's passes do not rebuild and price the same write again
    until something changes (the conversation returns, the rates move, the budget window turns)."""
    first  = "The quick brown fox " + FOX * 8
    second = first + " And then? " + SNOW * 2
    nudge  = "One more remark, so the loop keeps turning while the idle clock runs."

    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)
    log = str(tmp_path / "server.log")

    server = make_server(cache_dir, log, idle_write_seconds=1,
                         env={**SPILL_COST, "LLAMA_SERVER_SPILL_BUDGET_MIB_H": "0.01"})
    server.start()
    try:
        complete(server, first)   # first touch: RAM-only, the retention gate
        complete(server, second)  # the conversation came back: refused by the budget
        n1 = wait_refused(server, "budget")
        assert n1 >= 1, f"the budget refusal was not counted: {metrics(server)}"

        # idle passes over the same entry, with the seat kept turning so prompt_idle_write() runs
        time.sleep(1.4)
        for _ in range(8):
            res = server.make_request("POST", "/completion", data={
                "prompt": nudge, "n_predict": 1, "cache_prompt": False})
            assert res.status_code == 200, f"nudge failed: {res.body}"
            time.sleep(0.5)

        n2 = refused(server, "budget")
        assert n2 <= n1 + 1, \
            f"the refused entry was priced again on the idle passes: budget refusals {n1} -> {n2}"
    finally:
        server.stop()
