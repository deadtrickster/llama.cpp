import os

import pytest

from utils import *

# --load-mode none --lazy-mode on must serve the PLE table by pread, not by mapping the file.
#
# On a Strix Halo box (iGPU shares RAM through the GTT) an mmap of the GGUF is what the load cannot
# afford: the page cache it builds competes with the GTT-held weights. So lazy reads without mmap read
# the rows the batch needs straight from the file (llama_pread_rows), and the GGUF never appears in
# the process's maps. Row bytes are identical either way, so a greedy reply must not move.

MODEL = os.environ.get("LAZY_PLE_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

CHAT_TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"

SYS = "You are a careful assistant with a long and detailed set of instructions. " * 3
USER = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. " * 4


def _mk(log, *, lazy_mode, load_mode="none"):
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "lazy-ple"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 4
    sp.n_slots = 1
    sp.n_ctx = 2048
    # the dummy ships a small training context; raise it so the prompts below fit in one ubatch pass
    sp.override_kv = "qwen4exp.context_length=int:2048"
    sp.n_batch = 64
    sp.n_ubatch = 64
    sp.temperature = 0.0
    sp.n_predict = None
    sp.cache_ram = 32
    sp.cache_tier_disk_mib = 0
    sp.cache_wt_tokens = 0
    sp.cache_group_tokens = 0
    sp.kv_unified = True
    sp.jinja = True
    sp.chat_template = CHAT_TEMPLATE
    sp.load_mode = load_mode
    sp.lazy_mode = lazy_mode
    # the lazy decision is logged by the library at INFO, which the server hides below -lv 4
    sp.debug = True
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    return sp


def _file_mapped(pid, path):
    # match by device+inode, not the printed path: the model reaches the test through symlinks
    st = os.stat(path)
    dev = "%02x:%02x" % (os.major(st.st_dev), os.minor(st.st_dev))
    with open(f"/proc/{pid}/maps") as f:
        for line in f:
            parts = line.split(None, 5)
            if len(parts) >= 5 and parts[3] == dev and parts[4] == str(st.st_ino):
                return True
    return False


def _reply(sp, n_predict=64):
    r = sp.make_request("POST", "/v1/chat/completions", data={
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": USER}],
        "n_predict": n_predict, "temperature": 0.0, "cache_prompt": False})
    assert r.status_code == 200, r.body
    return r.body["choices"][0]["message"]["content"]


def _log_text(sp):
    with open(sp.log_path) as f:
        return f.read()


def test_lazy_pread_serves_the_ple_table_without_mapping_the_file():
    """lazy on with load-mode none must not map the GGUF: today lazy forces init_mappings even
    without mmap, so the file is mapped and this fails; with the pread row source only the rows a
    batch needs are read, and no mapping of the model file exists at runtime."""
    log = server_log_path()
    sp = _mk(log, lazy_mode="on", load_mode="none")
    sp.start(timeout_seconds=180)
    try:
        text = _log_text(sp)
        assert "lazy read enabled" in text, "the PLE tensor did not take the lazy path:\n" + text[-4000:]
        assert not _file_mapped(sp.process.pid, MODEL), \
            "the GGUF is mmapped: lazy reads must be served by pread when the load mode is not mmap"
        assert len(_reply(sp)) > 0
    finally:
        sp.stop()


def test_lazy_pread_answers_like_the_resident_run():
    """a temp-0 reply must be token-for-token the resident run's: the pread source changes where
    the row bytes come from, never which bytes a row holds."""
    log_a = server_log_path()
    sp_a = _mk(log_a, lazy_mode="on", load_mode="none")
    sp_a.start(timeout_seconds=180)
    try:
        reply_lazy = _reply(sp_a)
    finally:
        sp_a.stop()

    log_b = server_log_path()
    sp_b = _mk(log_b, lazy_mode="off", load_mode="none")
    sp_b.start(timeout_seconds=180)
    try:
        reply_resident = _reply(sp_b)
    finally:
        sp_b.stop()

    assert len(reply_resident) > 0
    assert reply_lazy == reply_resident, \
        f"lazy pread reply differs from the resident one:\nlazy:      {reply_lazy!r}\nresident: {reply_resident!r}"
