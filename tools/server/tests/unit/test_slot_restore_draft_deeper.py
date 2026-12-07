from utils import *

import struct

# darwin@1 after a restart, three times in a row:
#
#   E state_read_meta: not enough cells in kv cache
#   E state_seq_set_data: error loading state: failed to restore kv cache
#   W slot load_slot_dr: id 1 | draft state in '...slot-1.bin' does not match the draft context - dropped
#
# The file's draft half named more cells than the draft context held. load_slot_draft() reads the blob and hands
# it straight to llama_state_seq_set_data_ext(ctx_dft, ...); the only room check on that path is the pool's
# [draft-restore] grow, which sizes the draft context from the TARGET's packed token count. A conversation whose
# draft is deeper than its own prompt - a turn that ended with the MTP head ahead of the trunk, draft rows the
# target never had - is therefore read off the disk and then refused. The conversation survives (that is what
# test_slot_restore_draft_mismatch.py guards) but the seat loses MTP until it re-prefills, and the read was wasted.
#
# The file knows how deep its draft half is - the writer's draft context counted the cells - so the fix is to
# write that count (SLOT_DRAFT_VERSION 2) and grow ctx_dft to it BEFORE reading the blob. Every CPU model here has
# one geometry, so the shape cannot be produced from outside the process: LLAMA_SERVER_DRAFT_DEEP_TEST adds a
# window of the draft's own rows back into it at save time, the way the L2 draft-row restore does.

PROMPT_STEM = ("the quick brown fox jumps over the lazy dog while the old farmer watches "
               "from the wooden fence beside the river that runs past the mill")

DRAFT_DEEP = 600      # draft rows more than the conversation's own, more than the 256-cell pad can absorb


def _prose(n: int) -> str:
    return ". ".join(f"{i} {PROMPT_STEM}" for i in range(n)) + "."


def _mk(log_path: str, save_dir: str, env_extra: dict | None = None, pool_static: bool = False) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.n_predict = 0
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.no_mmproj = True           # one text model; its projector is not what is under test
    sp.spec_type = "draft-mtp"    # the file's draft half exists only because the server drafts
    sp.spec_draft_n_max = 4
    sp.slot_save_path = save_dir
    sp.log_path = log_path
    env = {"CUDA_VISIBLE_DEVICES": ""}
    if env_extra:
        env.update(env_extra)
    sp.env = env
    # the writer needs the room to hold the deep draft it is writing; the reader starts at the pool's floor like
    # any restarting server, and that is the condition under test
    sp.pool_static = pool_static
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _write_deep_slot(tmp_path, hook: bool = True) -> str:
    """A conversation of ~1k tokens, saved with its draft half DRAFT_DEEP rows deeper than the prompt."""
    save_dir = str(tmp_path)
    env = {"LLAMA_SERVER_DRAFT_DEEP_TEST": str(DRAFT_DEEP)} if hook else None

    writer = _mk(str(tmp_path / "writer.log"), save_dir, env_extra=env, pool_static=True)
    writer.start(timeout_seconds=300)
    try:
        prompt = _prose(30)
        for _ in range(2):
            r = writer.make_request("POST", "/completion", data={
                "prompt": prompt, "id_slot": 0, "cache_prompt": True, "n_predict": 64,
                "temperature": 0.0, "ignore_eos": True}, timeout=300)
            assert r.status_code == 200, r.body
            prompt = prompt + r.body["content"]

        r = writer.make_request("POST", "/slots/0?action=save", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_saved"] > 512, f"a conversation this short cannot show the shape: {r.body}"

        if hook:
            # the draft half is only deep if the window went in: the writer's own draft context has to hold it
            assert "into the draft context: ok" in _log(writer.log_path), \
                f"the deep draft half was not written: {_log(writer.log_path)[-2000:]}"
    finally:
        writer.stop()

    return os.path.join(save_dir, "slot0.bin")


def _draft_appendant(path: str) -> int:
    """the offset of the file's draft appendix: the SDFT magic whose header's sizes match the bytes after it."""
    with open(path, "rb") as f:
        data = f.read()

    for version in (2, 1):
        pat = struct.pack("<II", 0x54464453, version)
        start = 0
        while True:
            i = data.find(pat, start)
            if i < 0:
                break
            head = 8 + (8 if version == 2 else 0)
            if i + head <= len(data):
                n_dft = struct.unpack_from("<Q", data, i + head)[0]
                after = i + head + 8 + n_dft
                if after + 8 <= len(data):
                    n_spec = struct.unpack_from("<Q", data, after)[0]
                    if after + 8 + n_spec <= len(data):
                        return i
            start = i + 1

    raise AssertionError("no draft appendix in the slot file")


def test_a_slot_file_whose_draft_half_is_deeper_than_the_prompt_restores_with_its_draft(tmp_path):
    path = _write_deep_slot(tmp_path)

    reader = _mk(str(tmp_path / "reader.log"), str(tmp_path))
    reader.start(timeout_seconds=300)
    try:
        r = reader.make_request("POST", "/slots/0?action=restore", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_restored"] > 0, f"the conversation was not restored: {r.body}"

        text = _log(reader.log_path)
        assert "does not match the draft context" not in text, \
            f"the deeper draft half was refused again: {text[-3000:]}"
        assert "restored the draft state" in text, \
            f"the draft half did not install: {text[-3000:]}"
        assert "[pool] draft context" in text, \
            f"nothing grew the draft context for the file's draft half: {text[-3000:]}"

        # and the seat is a drafting seat again: the follow-up turn runs on the restored conversation
        r = reader.make_request("POST", "/completion", data={
            "prompt": _prose(30), "id_slot": 0, "cache_prompt": True, "n_predict": 32,
            "temperature": 0.0, "ignore_eos": True}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["timings"]["cache_n"] > 0, f"the restored conversation was not used: {r.body['timings']}"
    finally:
        reader.stop()


def test_a_slot_file_without_the_draft_cell_count_keeps_todays_behaviour(tmp_path):
    """A file written before the count existed names no depth, so nothing is grown for its draft half and the
    refusal stays a drop: the conversation is kept, the draft is not, and the answer is still 200."""
    path = _write_deep_slot(tmp_path)

    # rewrite the appendix the way the old writer left it: version 1, no cell count
    with open(path, "rb") as f:
        data = f.read()

    off = _draft_appendant(path)
    version = struct.unpack_from("<I", data, off + 4)[0]
    if version == 2:
        n_dft = struct.unpack_from("<Q", data, off + 16)[0]
        data = data[:off + 4] + struct.pack("<I", 1) + data[off + 16:]
        assert n_dft > 0
        with open(path, "wb") as f:
            f.write(data)

    reader = _mk(str(tmp_path / "reader.log"), str(tmp_path))
    reader.start(timeout_seconds=300)
    try:
        r = reader.make_request("POST", "/slots/0?action=restore", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_restored"] > 0, f"the conversation was not restored: {r.body}"

        text = _log(reader.log_path)
        assert "does not match the draft context - dropped" in text, \
            f"a version-1 draft half was not treated as the unpriced file it is: {text[-3000:]}"
    finally:
        reader.stop()
