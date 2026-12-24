import glob
import os
import struct
import time

import pytest
from utils import *

# A seat that holds conversation A and is handed B, which shares A's preamble and parts from it early, must write
# records for B that name B's rows. Its write-through cursor came over from A: if a cut at the divergence leaves
# it, B's records name A's row groups past the divergence, and a later restore of B attends to A's K/V.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
N_BATCH = 32
PROBE_N = 8
TOP_PROBS = 5
TOL_LOGPROB = 1e-3

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
OWL = "A grey owl watched from the barn roof as the last light went out of the sky. "
BOAT = "A red boat rocked at its mooring while the tide came in over the flat stones. "

# (preamble, B's own tail) in sentences: a short share leaves A on the seat, a share past half of B restores A's record
SHAPES = {"seat": (6, 8), "restore": (8, 6)}

L2_MAGIC = 0x4C325350


def make_server(cache_dir: str | None, log: str, *, grouped: bool = True) -> ServerProcess:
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
    sp.n_ctx = 2048
    sp.override_kv = "qwen4exp.context_length=int:4096"
    sp.n_batch = N_BATCH
    sp.n_ubatch = N_BATCH
    sp.temperature = 0.0
    sp.seed = 42
    sp.n_predict = PROBE_N
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if cache_dir is None:
        sp.cache_ram = 0
        sp.cache_tier_disk_mib = 0
        return sp
    sp.cache_ram = 2
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    if grouped:
        sp.cache_wt_tokens = GROUP_TOKENS
        sp.cache_group_tokens = GROUP_TOKENS
        sp.cache_record_shape = "grouped"
    return sp


def greedy(server: ServerProcess, prompt, cache_prompt: bool = True) -> dict:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": PROBE_N,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "ignore_eos": True,
        "return_tokens": True,
        "n_probs": TOP_PROBS,
        "cache_prompt": cache_prompt,
    })
    assert r.status_code == 200, f"request failed: {r.body}"
    return r.body


def tokenize(server: ServerProcess, text: str) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": False})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def read_record(path: str):
    """(tokens, groups) of a record: groups as (pos_lo, n_window, hash_hi, hash_lo); None for a file this reader
    does not know"""
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) < 16:
            return None
        magic, version, hdr_len = struct.unpack("<IIQ", head)
        if magic != L2_MAGIC:
            return None
        hdr = f.read(hdr_len)
    p = 0

    def get(fmt):
        nonlocal p
        v = struct.unpack_from("<" + fmt, hdr, p)
        p += struct.calcsize("<" + fmt)
        return v

    (n_packed,) = get("Q")
    packed = hdr[p:p + n_packed]
    p += n_packed
    _null, _ver, n_tok = struct.unpack_from("<iII", packed, 0)
    tokens = list(struct.unpack_from(f"<{n_tok}i", packed, 12))
    (n_ckpt,) = get("I")
    for _ in range(n_ckpt):
        get("qiii")
        if version >= 4:
            get("Q")
        if version >= 8:
            (where,) = get("B")
            if where == 1:
                get("iQQ")
    if version >= 3:
        get("B")
    groups = []
    if version >= 5:
        (n_groups,) = get("I")
        for _ in range(n_groups):
            groups.append(get("iiQQ"))
    return tokens, groups


def records(cache_dir: str) -> list:
    out = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "**", "l2p-*.spill"), recursive=True)):
        rec = read_record(path)
        if rec is not None:
            out.append((path, rec[0], rec[1]))
    return out


def lcp(a: list, b: list) -> int:
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def settle(cache_dir: str, quiet_s: float = 1.0, timeout_s: float = 20.0) -> None:
    def snap():
        return sorted((p, os.path.getsize(p)) for p in glob.glob(os.path.join(cache_dir, "**", "*"), recursive=True)
                      if os.path.isfile(p))
    deadline = time.time() + timeout_s
    prev = snap()
    quiet_until = time.time() + quiet_s
    while time.time() < deadline:
        time.sleep(0.1)
        cur = snap()
        if cur != prev:
            prev = cur
            quiet_until = time.time() + quiet_s
        elif time.time() >= quiet_until:
            return


@pytest.mark.parametrize("handover", ["seat", "restore"])
def test_a_record_of_b_names_no_row_group_of_a_past_the_divergence(tmp_path, handover):
    n_pre, n_tail = SHAPES[handover]
    PROMPT_A = FOX * n_pre + OWL * 16
    PROMPT_B = FOX * n_pre + BOAT * n_tail
    cache_dir = str(tmp_path / "cache")
    os.makedirs(cache_dir)

    srv = make_server(cache_dir, str(tmp_path / "s1.log"))
    srv.start()
    try:
        tok_a = tokenize(srv, PROMPT_A)
        tok_b = tokenize(srv, PROMPT_B)
        greedy(srv, tok_a)
        if handover == "restore":
            # B arrives at a new process whose only state is A's record
            srv.stop()
            settle(cache_dir)
            srv = make_server(cache_dir, str(tmp_path / "s1b.log"))
            srv.start()
        greedy(srv, tok_b)
    finally:
        srv.stop()
    settle(cache_dir)

    p0 = lcp(tok_a, tok_b)
    assert GROUP_TOKENS <= p0 < len(tok_b) - 2 * GROUP_TOKENS, f"divergence {p0} of {len(tok_b)}"
    w0 = p0 // GROUP_TOKENS

    recs = records(cache_dir)
    a_groups = set()
    b_recs = []
    for path, toks, groups in recs:
        if lcp(toks, tok_a) > p0:
            a_groups.update(g for g in groups if g[0] >= w0 * GROUP_TOKENS)
        elif lcp(toks, tok_b) > p0:
            b_recs.append((path, toks, groups))

    assert a_groups, f"A left no grouped record past the divergence: {[(os.path.basename(p), len(t), len(g)) for p, t, g in recs]}"
    assert b_recs, f"B left no record: {[(os.path.basename(p), len(t), len(g)) for p, t, g in recs]}"
    for path, toks, groups in b_recs:
        leaked = [g for g in groups if g in a_groups]
        assert not leaked, (
            f"{os.path.basename(path)} ({len(toks)} tokens of B, divergence at {p0}) names {len(leaked)} row group(s) "
            f"A wrote: windows at {sorted(g[0] for g in leaked)}")
        assert len(groups) <= len(toks) // GROUP_TOKENS, \
            f"{os.path.basename(path)} names {len(groups)} windows for {len(toks)} tokens"

    # a new process restores B from its own record and answers as a fresh prefill does
    srv = make_server(cache_dir, str(tmp_path / "s2.log"))
    srv.start()
    try:
        got = greedy(srv, tok_b)
    finally:
        srv.stop()
    assert got["timings"]["cache_n"] > p0, f"B was not restored past the divergence: {got['timings']}"

    ref_srv = make_server(None, str(tmp_path / "fresh.log"))
    ref_srv.start()
    try:
        want = greedy(ref_srv, tok_b, cache_prompt=False)
    finally:
        ref_srv.stop()

    assert got["tokens"] == want["tokens"], f"restored B answers {got['tokens']}, a fresh prefill {want['tokens']}"
    for i, (g, w) in enumerate(zip(got["completion_probabilities"], want["completion_probabilities"])):
        gp = {t["id"]: t["logprob"] for t in g["top_logprobs"]}
        for t in w["top_logprobs"]:
            assert t["id"] in gp and abs(gp[t["id"]] - t["logprob"]) <= TOL_LOGPROB, \
                f"token {i}: restored top-k {g['top_logprobs']} vs fresh {w['top_logprobs']}"
