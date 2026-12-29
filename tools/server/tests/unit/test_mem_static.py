import pytest
from utils import *

# [mem-static] the speed buffers are made once at load at their caps: the state arena (exact runs, strict), the
# group-read region, the row prefetch arena, and the device pools through a full-ubatch warmup. It may not change
# what the model says.

PROMPT = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 6

def _mk(log: str, extra: list[str], n_ctx: int = 65536) -> ServerProcess:
    sp = ServerPreset.tinyllama2()
    sp.n_slots = 1
    sp.n_ctx = n_ctx
    sp.n_predict = None
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.cache_ram = 0
    sp.spec_type = "none"
    sp.n_threads = 2
    sp.override_kv = "llama.context_length=int:4096"
    sp.seq_max = 2
    sp.extra_args = ["--kv-unified-per-slot", "4096", "--pool-static"] + extra
    sp.log_path = log
    sp.debug = True
    return sp


def _log(path: str) -> str:
    with open(path, "r", errors="replace") as f:
        return f.read()


def _greedy(sp: ServerProcess) -> list:
    r = sp.make_request("POST", "/completion", data={
        "prompt": PROMPT, "n_predict": 48, "temperature": 0.0, "top_k": 1, "seed": 42,
        "cache_prompt": False, "return_tokens": True, "ignore_eos": True}, timeout=120)
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def test_static_greedy_unchanged(tmp_path):
    """--mem-static against the same server without it: the buffers are made at load and the tokens are the same"""
    runs = {}
    for name, extra in (("plain", []),
                        ("static", ["--mem-static", "--state-arena-mib", "64", "--read-buf-mib", "16"])):
        log = str(tmp_path / f"{name}.log")
        sp = _mk(log, extra)
        sp.start(timeout_seconds=120)
        try:
            runs[name] = _greedy(sp)
        finally:
            sp.stop()
        if name == "static":
            text = _log(log)
            assert "[mem-static] state arena 64 MiB (exact runs, strict), group-read region 16 MiB" in text
            assert "direct-write buffers 6 x 8 MiB" in text
            assert "[prefault] warmup decoded" in text, "the warmup did not run a full ubatch"
    assert runs["static"] == runs["plain"], "the static buffers changed the greedy tokens"


def test_static_needs_an_arena(tmp_path):
    """--mem-static without a state arena would map state buffers one by one: refused at start"""
    log = str(tmp_path / "noarena.log")
    sp = _mk(log, ["--mem-static"])
    sp.env = {"LLAMA_STATE_BUF_ARENA_MIB": ""}
    with pytest.raises(Exception):
        sp.start(timeout_seconds=60)
    sp.stop()
    assert "[mem-static] needs a state arena" in _log(log)


def test_static_needs_fixed_ids(tmp_path):
    """--mem-static without --seq-max: the ceiling could move and re-reserve the compute buffers while serving"""
    log = str(tmp_path / "noseq.log")
    sp = _mk(log, ["--mem-static", "--state-arena-mib", "16"])
    sp.seq_max = None
    with pytest.raises(Exception):
        sp.start(timeout_seconds=60)
    sp.stop()
    assert "[mem-static] needs --pool-static and --seq-max N" in _log(log)
