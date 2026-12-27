import glob
import os
import shutil
import struct

import pytest
from utils import *

# The default --cache-tier-model-key is portable: the model by its content, without its path, the context size or
# the slot count. Records and slot files a path-key server wrote stay readable, and a record crosses -c and -np.

TEST_MODELS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..",
                                            ".test-models"))
MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.join(TEST_MODELS, "qwen4exp-moe.gguf")
GLM5NEXT = os.environ.get("GLM5NEXT_TINY_MODEL") or os.path.join(TEST_MODELS, "glm5next-moe.gguf")

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3


def make_server(cache_dir: str, log: str, extra: list[str] | None = None, model: str = MODEL,
                n_ctx: int = 256, n_slots: int = 1) -> ServerProcess:
    if not os.path.exists(model):
        pytest.skip(f"test model not available: {model}")

    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = model
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "keytest"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = n_slots
    sp.n_ctx = n_ctx
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.no_cache_idle_slots = True  # the slot file holds the seat's cells: an idle pass would give them back first
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "n_probs": 5, "id_slot": 0})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def probs(body: dict):
    p = body.get("completion_probabilities") or []
    return p[0] if p else None


def log_text(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def write_record(d: str, log: str, slot_file: str | None = None, **kw) -> None:
    """a conversation in d, flushed by a clean stop; slot 0 saved to slot_file on the first pass"""
    for i in range(3):
        server = make_server(d, f"{log}.{i}", **kw)
        server.start()
        try:
            complete(server, PROMPT)
            if slot_file and i == 0:
                res = server.make_request("POST", "/slots/0?action=save", data={"filename": slot_file})
                assert res.status_code == 200, f"slot save failed: {res.body}"
            complete(server, "Hi.", n_predict=1)
        finally:
            server.stop()
        if records(d):
            return
    pytest.fail(f"no record in {d}")


def restore(d: str, log: str, slot_file: str | None = None, **kw) -> tuple[dict, dict | None]:
    server = make_server(d, log, **kw)
    server.start()
    try:
        got = complete(server, PROMPT)
        slot = None
        if slot_file:
            res = server.make_request("POST", "/slots/0?action=restore", data={"filename": slot_file})
            assert res.status_code == 200, f"slot restore failed: {res.body}"
            slot = res.body
    finally:
        server.stop()
    return got, slot


def test_path_key_records_and_slot_files_restore_under_the_default(tmp_path):
    d = str(tmp_path / "cache")
    path = ["--cache-tier-model-key", "path"]
    write_record(d, str(tmp_path / "w.log"), slot_file="s.bin", extra=path)
    written = set(records(d))

    ref, _ = restore(d, str(tmp_path / "ref.log"), extra=path)
    assert ref["timings"]["cache_n"] > 0, f"the path key did not restore its own record: {ref['timings']}"

    # the deploy: the same box, the same files, the default key
    log = str(tmp_path / "new.log")
    got, slot = restore(d, log, slot_file="s.bin")
    text = log_text(log)

    assert "(portable), also reading" in text, "the default is not the portable key"
    assert got["timings"]["cache_n"] == ref["timings"]["cache_n"], (got["timings"], ref["timings"])
    assert got["content"] == ref["content"]
    assert probs(got) == probs(ref)
    assert slot is not None and slot.get("n_restored", 0) > 0, f"the path-key slot file did not restore: {slot}"
    assert "written under another geometry" not in text
    assert written <= set(records(d)), "a path-key record was removed"


# the slot context is capped at the test model's training context (256), so more slots is a larger total context:
# 256 -> 512 and 1024, and two or four KV streams instead of one
@pytest.mark.parametrize("reader_kw", [{"n_slots": 2}, {"n_slots": 4}])
def test_default_key_crosses_context_size_and_slot_count(tmp_path, reader_kw):
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "w.log"))
    ref, _ = restore(d, str(tmp_path / "ref.log"))
    assert ref["timings"]["cache_n"] > 0, f"the writer did not restore its own record: {ref['timings']}"

    got, _ = restore(d, str(tmp_path / "reader.log"), **reader_kw)
    assert got["timings"]["cache_n"] == ref["timings"]["cache_n"], (got["timings"], ref["timings"])
    assert got["content"] == ref["content"]
    assert probs(got) == probs(ref)

    # the path key names the geometry, so the same files are not read there
    miss, _ = restore(d, str(tmp_path / "path.log"), extra=["--cache-tier-model-key", "path"], **reader_kw)
    assert miss["timings"]["cache_n"] == 0, f"the path key read a record of another geometry: {miss['timings']}"


def set_gguf_u32(path: str, key: str, value: int) -> None:
    """overwrite one uint32 metadata value in place"""
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    with open(path, "r+b") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))

        def skip(t):
            if t in scalar:
                f.seek(scalar[t], 1)
            elif t == 8:
                f.seek(rd("Q")[0], 1)
            elif t == 9:
                et, n = rd("I")[0], rd("Q")[0]
                for _ in range(n):
                    skip(et)
            else:
                raise ValueError(t)

        assert f.read(4) == b"GGUF"
        rd("I")
        _, n_kv = rd("QQ")
        for _ in range(n_kv):
            name = f.read(rd("Q")[0]).decode()
            t = rd("I")[0]
            if name == key:
                assert t == 4, f"{key} is type {t}, not uint32"
                f.write(struct.pack("<I", value))
                return
            skip(t)
    raise KeyError(key)


def test_glm5next_key_separates_unscored_contexts(tmp_path):
    # glm5next scores its pooled indexer only when n_ctx exceeds top_k + kpool - 1, and leaves the pooled keys
    # unwritten below it. top_k 512 puts the line between a total context of 512 and 1024
    if not os.path.exists(GLM5NEXT):
        pytest.skip(f"test model not available: {GLM5NEXT}")
    model = str(tmp_path / "glm5next-k256.gguf")
    shutil.copyfile(GLM5NEXT, model)
    set_gguf_u32(model, "glm5next.attention.indexer.top_k", 512)

    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "w.log"), model=model, n_slots=1)

    same, _ = restore(d, str(tmp_path / "same.log"), model=model, n_slots=2)
    assert same["timings"]["cache_n"] > 0, f"an unscored context did not read an unscored one: {same['timings']}"

    scored, _ = restore(d, str(tmp_path / "scored.log"), model=model, n_slots=4)
    assert scored["timings"]["cache_n"] == 0, \
        f"a scoring context read a record whose pooled keys were never written: {scored['timings']}"
