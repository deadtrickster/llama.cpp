import json
import re
import time

import pytest
from utils import *

# [pool-gauges] every fixed pool reports its cap, bytes in use now and high-water mark on /metrics, so a cap
# is set from what a run measured and a peak holds after the pool drains

server = ServerPreset.tinyllama2()

# plain gauges, each with a # HELP line
PLAIN = [
    "state_arena_cap_bytes",
    "state_arena_bytes",
    "state_arena_peak_bytes",
    "state_arena_peak_asked_bytes",
    "row_prefetch_cap_bytes",
    "row_prefetch_bytes",
    "row_prefetch_peak_bytes",
    "row_prefetch_in_flight",
    "row_prefetch_in_flight_peak",
    "l2_read_ring_cap_bytes",
    "l2_read_ring_bytes",
    "l2_read_ring_peak_bytes",
    "l2_read_ring_idle_bytes",
    "l2_read_ring_idle_cap_bytes",
    "l2_read_ring_size_bytes",
    "l2_read_rings",
    "l2_reads_in_flight",
    "l2_reads_in_flight_peak",
    "l2_read_queue_depth",
    "l2_read_max_bytes",
    "l2_reserve_cap_bytes",
    "l2_reserve_bytes",
    "l2_reserve_peak_bytes",
    "http_admitted_bytes_peak",
    "http_gate_waiting_bytes_peak",
    "http_body_max_bytes",
    "http_admit_cap_bytes",
    "http_wait_cap_bytes",
    "ple_prefetch_cap_bytes",
    "ple_prefetch_bytes",
    "ple_prefetch_peak_bytes",
    "graph_map_entries",
    "graph_map_entries_peak",
    "graph_map_cap_entries",
    "graph_map_bytes",
    "graph_map_peak_bytes",
    "graph_map_cap_bytes",
    "glibc_heap_in_use_bytes",
    "glibc_heap_free_bytes",
    "glibc_heap_mmapped_bytes",
    "process_rss_bytes",
    "process_anon_bytes",
    "restores_in_flight",
    "restores_in_flight_peak",
    "l2_staged_reads_in_flight",
    "l2_staged_reads_in_flight_peak",
    "restore_concurrency_peak",
    "media_embd_hot_peak_bytes",
]

LABELED = [
    "graph_kept_cap_bytes",
    "graph_kept_bytes",
    "graph_kept_peak_bytes",
    "graph_kept_cap_count",
    "graph_kept_count",
    "graph_kept_peak_count",
]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.server_metrics = True


def fetch_metrics(server: ServerProcess) -> str:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    assert "Process-Start-Time-Unix" in res.headers
    assert isinstance(res.body, str)
    return res.body


def parse_metrics(text: str) -> dict:
    """plain llamacpp: gauges as {name: (type, value)}"""
    out = {}
    types = {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ", 3)
            types[name] = kind
        elif line.startswith("llamacpp:") and "{" not in line:
            name, value = line.split(" ", 1)
            out[name] = (types.get(name, ""), float(value))
    return out


def metric(metrics: dict, name: str):
    return metrics[f"llamacpp:{name}"]


def test_pool_gauges_report_caps_and_peaks():
    global server
    server.env = {"LLAMA_SERVER_MEM_LOG_MS": "100"}
    server.start()

    small = {"prompt": "I believe", "n_predict": 1}
    res = server.make_request("POST", "/completion", data=small)
    assert res.status_code == 200

    text = fetch_metrics(server)
    metrics = parse_metrics(text)
    for name in PLAIN:
        assert f"llamacpp:{name}" in metrics, f"missing llamacpp:{name}"
        assert metric(metrics, name)[0] == "gauge", f"llamacpp:{name} is not a gauge"
        assert f"# HELP llamacpp:{name} " in text, f"llamacpp:{name} has no HELP line"
    for name in LABELED:
        assert f"# HELP llamacpp:{name} " in text, f"llamacpp:{name} has no HELP line"
        assert f"# TYPE llamacpp:{name} gauge" in text
        assert re.search(rf'llamacpp:{name}\{{context="target"\}} \d+', text), f"missing target {name}"
        assert re.search(rf'llamacpp:{name}\{{context="draft"\}} \d+', text), f"missing draft {name}"

    assert metric(metrics, "http_admit_cap_bytes")[1] == 256 << 20
    assert metric(metrics, "http_wait_cap_bytes")[1] == 512 << 20
    assert metric(metrics, "l2_read_ring_cap_bytes")[1] > 0
    assert metric(metrics, "process_rss_bytes")[1] > 0
    assert metric(metrics, "process_anon_bytes")[1] > 0
    assert metric(metrics, "glibc_heap_in_use_bytes")[1] > 0

    # the admission gate counts bodies from 64 KiB: a bigger body raises the peak, and the peak holds once it is gone
    assert metric(metrics, "http_admitted_bytes_peak")[1] == 0
    large = {"prompt": "I believe", "n_predict": 1, "pad": "x" * (70 << 10)}
    res = server.make_request("POST", "/completion", data=large)
    assert res.status_code == 200
    metrics = parse_metrics(fetch_metrics(server))
    peak_large = metric(metrics, "http_admitted_bytes_peak")[1]
    assert peak_large >= len(json.dumps(large))
    assert metric(metrics, "http_body_max_bytes")[1] >= len(json.dumps(large))

    larger = {"prompt": "I believe", "n_predict": 1, "pad": "x" * (100 << 10)}
    res = server.make_request("POST", "/completion", data=larger)
    assert res.status_code == 200
    metrics2 = parse_metrics(fetch_metrics(server))
    peak_larger = metric(metrics2, "http_admitted_bytes_peak")[1]
    assert peak_larger >= len(json.dumps(larger)) > peak_large

    # a second scrape with nothing in flight reports the same peak
    metrics3 = parse_metrics(fetch_metrics(server))
    assert metric(metrics3, "http_admitted_bytes_peak")[1] == peak_larger
    assert metric(metrics3, "http_body_max_bytes")[1] == metric(metrics2, "http_body_max_bytes")[1]


def test_pool_gauges_state_arena_cap():
    global server
    server.n_slots = 1
    server.extra_args = ["--pool-static", "--seq-max", "2", "--mem-static",
                         "--state-arena-mib", "64", "--read-buf-mib", "16"]
    server.start(timeout_seconds=120)
    res = server.make_request("POST", "/completion", data={"prompt": "I believe", "n_predict": 4})
    assert res.status_code == 200

    metrics = parse_metrics(fetch_metrics(server))
    cap = metric(metrics, "state_arena_cap_bytes")[1]
    assert cap > 0 and cap <= 64 << 20
    assert metric(metrics, "state_arena_peak_bytes")[1] <= cap
    assert metric(metrics, "l2_read_ring_cap_bytes")[1] == 16 << 20
    assert metric(metrics, "l2_read_ring_size_bytes")[1] > 0


def _labeled(text: str, name: str, context: str = "target") -> int:
    m = re.search(rf'llamacpp:{name}\{{context="{context}"\}} (\d+)', text)
    assert m, f"missing llamacpp:{name} for {context}"
    return int(m.group(1))


def test_pool_gauges_graph_kept_caps():
    """kept graphs are held to their entry and byte caps at every admission, and greedy tokens match an uncapped run"""
    runs = {}
    arms = (
        ("uncapped", {"LLAMA_GRAPH_WIDTH_CACHE": "0"}),
        ("cap_count", {"LLAMA_GRAPH_WIDTH_CACHE": "8", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "3",
                       "LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB": "64"}),
        ("cap_bytes", {"LLAMA_GRAPH_WIDTH_CACHE": "8", "LLAMA_GRAPH_WIDTH_CACHE_MAX": "64",
                       "LLAMA_GRAPH_WIDTH_CACHE_MAX_MIB": "1"}),
    )
    for name, env in arms:
        sp = ServerPreset.tinyllama2()
        sp.server_metrics = True
        sp.n_slots = 1
        sp.n_predict = None
        sp.temperature = 0.0
        sp.env = env
        sp.start()
        try:
            toks = []
            # prompt lengths 1 .. 8 make eight kept shapes (more than the cap) and every decode adds width 1
            for n in range(1, 9):
                r = sp.make_request("POST", "/completion", data={
                    "prompt": [1] + [450 + (i % 50) for i in range(n)],
                    "n_predict": 4, "temperature": 0.0, "top_k": 1, "seed": 42,
                    "cache_prompt": False, "return_tokens": True, "ignore_eos": True}, timeout=120)
                assert r.status_code == 200, r.body
                toks.append(r.body["tokens"])
            r = sp.make_request("POST", "/completion", data={
                "prompt": "I believe", "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42,
                "cache_prompt": False, "return_tokens": True, "ignore_eos": True}, timeout=120)
            assert r.status_code == 200, r.body
            toks.append(r.body["tokens"])
            runs[name] = toks
            if name == "uncapped":
                continue
            text = fetch_metrics(sp)
            cap_b = _labeled(text, "graph_kept_cap_bytes")
            peak_b = _labeled(text, "graph_kept_peak_bytes")
            cap_n = _labeled(text, "graph_kept_cap_count")
            peak_n = _labeled(text, "graph_kept_peak_count")
            assert peak_b <= cap_b, f"{name}: kept graph bytes peaked at {peak_b} over cap {cap_b}"
            assert peak_n <= cap_n, f"{name}: kept graphs peaked at {peak_n} over cap {cap_n}"
            assert peak_b > 0 and peak_n > 0, f"{name}: the cache kept no graph"
            assert _labeled(text, "graph_kept_dropped_total") == 0
            if name == "cap_count":
                assert cap_n == 3 and peak_n == 3, (cap_n, peak_n)
            else:
                assert cap_b == 1 << 20, cap_b
        finally:
            sp.stop()
    assert runs["cap_count"] == runs["uncapped"], "the entry cap changed the greedy tokens"
    assert runs["cap_bytes"] == runs["uncapped"], "the byte cap changed the greedy tokens"


def test_static_pool_releases_when_idle():
    """[mem-pool-idle] a group-read region with nothing out of it goes back to the OS once idle, its cap stays, and
    the next request still reads through it"""
    sp = ServerPreset.tinyllama2()
    sp.server_metrics = True
    sp.n_slots = 1
    sp.extra_args = ["--pool-static", "--seq-max", "2", "--mem-static", "--state-arena-mib", "64",
                     "--read-buf-mib", "16", "--restore-prefetch-mib", "8"]
    sp.env = {"LLAMA_SERVER_STATIC_POOL_IDLE_S": "1"}
    sp.start(timeout_seconds=120)
    try:
        r = sp.make_request("POST", "/completion", data={"prompt": "I believe", "n_predict": 4})
        assert r.status_code == 200, r.body
        metrics = parse_metrics(fetch_metrics(sp))
        assert metric(metrics, "l2_read_ring_cap_bytes")[1] == 16 << 20
        assert metric(metrics, "row_prefetch_cap_bytes")[1] == 8 << 20

        deadline = time.time() + 30
        idle = metric(metrics, "l2_read_ring_idle_bytes")[1]
        while time.time() < deadline and idle != 0:
            time.sleep(0.5)
            metrics = parse_metrics(fetch_metrics(sp))
            idle = metric(metrics, "l2_read_ring_idle_bytes")[1]
        assert idle == 0, "the idle group-read region still holds bytes"
        assert metric(metrics, "l2_read_ring_cap_bytes")[1] == 16 << 20

        # the region is mapped again for a read that needs it
        r = sp.make_request("POST", "/completion", data={"prompt": "I believe", "n_predict": 4})
        assert r.status_code == 200, r.body
    finally:
        sp.stop()
