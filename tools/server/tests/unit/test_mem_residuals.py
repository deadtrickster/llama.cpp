import os
import re
import time

import pytest
from utils import *

# [malloc-arena-max] A server under --mem-static bounds its glibc arenas. [mem-plan] The host memory the request
# path grows into after the load is a line of the plan (--mem-plan-heap-mib, test_mem_plan.py), and these tests
# say what that growth is made of on this build: the arenas of the HTTP threads, and what stays allocated per
# request. RssAnon is read from /proc/<pid>/status, the arenas from /proc/<pid>/maps.

MODEL = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

WORDS = ("time year people way day man thing woman life child world school state family student group country "
         "problem hand part place case week company system program question work government number night point home "
         "water room mother area money story fact month lot right study book eye job word business issue side kind head "
         "house service friend father power hour game line end member law car city community name president team minute "
         "idea kid body information back parent face others level office door health person art war history party result "
         "change morning reason research girl guy moment air teacher force education foot boy age policy process music "
         "market sense nation plan college interest death experience effect use class control care field development "
         "role effort rate heart drug show leader light voice wife police mind price report decision son view "
         "relationship town road arm difference value building action model season society tax director position "
         "player record paper space ground form event official matter center couple site project activity star table "
         "need court oil situation cost industry figure street image phone data picture practice piece land product "
         "doctor wall patient worker news test movie north love support technology step baby computer type attention "
         "film tree source truth performance radio recognition board oven shirt pupil dollar").split()


def _mk(log: str, extra: list[str], threads_http: int = 16) -> ServerProcess:
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 6
    sp.n_ctx = 32768
    sp.n_batch = 512
    sp.n_ubatch = 512
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 0
    sp.override_kv = "qwen4exp.context_length=int:65536"
    sp.seq_max = 6
    sp.extra_args = ["--kv-unified-per-slot", "32768", "--pool-static", "--threads-http", str(threads_http)] + extra
    sp.log_path = log
    sp.debug = True
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def _text(n_words: int, seed: int) -> str:
    rng = seed
    out = []
    for i in range(n_words):
        rng = (rng * 1103515245 + 12345) & 0x7fffffff
        out.append(WORDS[rng % len(WORDS)])
    return " ".join(out)


def _rss_anon_kib(pid: int) -> int:
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1])
    pytest.skip("no RssAnon")


def _glibc_arenas(pid: int) -> int:
    """the thread arenas of glibc's malloc: each is a heap reserved to HEAP_MAX_SIZE (64 MiB) at a 64 MiB boundary,
    grown from its start, so its rw part begins at the boundary and its PROT_NONE rest ends at the next one"""
    heap_max = 64 << 20
    n = 0
    with open(f"/proc/{pid}/maps") as f:
        for line in f:
            p = line.split()
            if len(p) != 5 or p[1][3] != "p" or p[1][0] == "x":
                continue
            a, b = (int(x, 16) for x in p[0].split("-"))
            if a % heap_max == 0 and p[1][0] == "r" and (b - a) <= heap_max:
                n += 1
    return n


def _tokenize(sp: ServerProcess, text: str, concurrency: int = 12):
    """POST /tokenize of one body from each of `concurrency` threads at a time: the HTTP path's JSON and tokenizer
    load of a production-sized body, on as many HTTP threads as there are"""
    import concurrent.futures
    body = {"content": text, "add_special": True}

    def one(_):
        r = sp.make_request("POST", "/tokenize", data=body, timeout=600)
        assert r.status_code == 200, r.body
        return len(r.body["tokens"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, range(concurrency)))


def test_arena_count_is_bounded_under_mem_static(tmp_path):
    """--mem-static bounds the glibc arenas at 8 however many HTTP threads malloc at once; --malloc-arena-max sets
    the bound; without --mem-static every HTTP thread that mallocs while the others do gets an arena of its own"""
    text = _text(30000, 7)
    seen = {}
    for name, extra, bound in (("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"], 8),
                               ("two", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16", "--malloc-arena-max", "2"], 2)):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.start(timeout_seconds=120)
        try:
            for _ in range(3):
                _tokenize(sp, text)
            time.sleep(0.5)
            seen[name] = _glibc_arenas(sp.process.pid)
        finally:
            sp.stop()
        text_log = open(log, errors="replace").read()
        m = re.search(r"glibc arenas: at most (\d+)", text_log)
        assert seen[name] <= bound, f"{seen[name]} glibc arenas after 36 /tokenize of 30000 words on 16 HTTP threads, at most {bound}"
        assert m and int(m.group(1)) == bound, "the server does not say its arena bound"
    print(f"arenas: {seen}")


def _heap_free(sp: ServerProcess) -> int:
    """glibc's bytes free but held, from the gauge the [mem] line prints"""
    res = sp.make_request("GET", "/metrics")
    assert res.status_code == 200, f"/metrics failed: {res.body}"
    for line in res.body.splitlines():
        if line.startswith("llamacpp:glibc_heap_free_bytes "):
            return int(float(line.rsplit(" ", 1)[1]))
    pytest.skip("no glibc_heap_free_bytes gauge")


def _tokenize_big(sp: ServerProcess, text: str, concurrency: int):
    """a wave of /tokenize of one long body each, `concurrency` at a time, keeping no answer (make_request prints it)"""
    import concurrent.futures
    import requests
    url = sp.make_url("/tokenize")
    body = {"content": text, "add_special": True}

    def one(_):
        r = requests.post(url, json=body, timeout=900)
        assert r.status_code == 200, r.text[:200]
        return len(r.json()["tokens"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, range(concurrency)))


def test_big_bodies_leave_no_heap_free(tmp_path):
    """[malloc-mmap] the body of a long POST, the JSON of it and the tokenizer's work are transients. glibc lifts
    its mmap threshold to a block it just freed and keeps the trim size above it, so a block freed once is cut out
    of an arena from then on and the arena keeps its top. Pinned, they are mappings of their own: the heap keeps
    nothing free"""
    text = _text(500000, 11)
    seen = {}
    for name, extra in (("pinned", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"]),
                        ("glibc", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16",
                                    "--malloc-mmap-kib", "0"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.env = dict(sp.env, LLAMA_SERVER_MEM_LOG_MS="500")
        sp.server_metrics = True
        sp.start(timeout_seconds=300)
        try:
            for _ in range(2):
                _tokenize_big(sp, text, 12)
            time.sleep(0.6)
            # the [mem] tick, and so the gauges, run in the loop a task goes through: /tokenize never reaches it
            r = sp.make_request("POST", "/v1/chat/completions", data={
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "temperature": 0.0})
            assert r.status_code == 200, r.body
            time.sleep(1.2)
            seen[name] = _heap_free(sp)
        finally:
            sp.stop()
        text_log = open(log, errors="replace").read()
        if name == "pinned":
            m = re.search(r"glibc mmap threshold: (\d+) KiB", text_log)
            assert m and int(m.group(1)) == 256, "the server does not say its mmap threshold"
    print(f"heap free: { {k: v >> 20 for k, v in seen.items()} }")
    assert seen["pinned"] <= 12 << 20, f"{seen['pinned'] >> 20} MiB free in the glibc arenas after 24 /tokenize of 500000 words"
    assert seen["pinned"] < seen["glibc"] // 4, f"the pin freed nothing: {seen}"
