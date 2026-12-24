from utils import *

# [draft-price] A record's draft half is as deep as the conversation it belongs to, and the seat that takes it
# back needs that many free cells in the draft context. pool_room_for_restore prices the main pool only, and the
# draft context follows that pool only while it sits at exactly the pool's size; every other sequence's draft
# rows spend its room against the pool's own accounting. darwin-1, rel-29, after the boot slot restores had
# left lead rows in the draft context:
#
#   I srv  unspill_meta:  - L2: restored  187046 tokens (632.730 MiB) in 229 ms (2.90 GB/s) ...
#   E state_read_meta: failed to find 256 available cells in kv cache
#   E state_seq_set_data_span: error restoring span state: failed to restore kv span
#   W srv    operator():  - L2: cannot restore the draft of 187046 tokens from 730 row groups: a group of draft
#     rows did not install - it will be prefilled again
#
# A restore that read first and found no room: the record, 5.4 GiB of row groups and 484 MiB of draft rows read
# off two devices, and the draft refused when nearly all of it had been placed. The size it needed was known
# before any of that reading - the record's index names its depth - so the fix is the slot file's approach
# (test_slot_restore_draft_deeper.py): count the draft context's free cells and grow it for the record's draft
# half before the draft groups are read.
#
# The CPU shape has the same predicate with smaller numbers: at restore time the draft context holds fewer free
# cells than the record's draft half covers. The reader restores a slot file whose draft half is deeper than its
# own conversation (LLAMA_SERVER_DRAFT_DEEP_TEST, as in test_slot_restore_draft_deeper.py), which leaves lead
# rows in ctx_dft and grew it out of lockstep with the pool; a second conversation then comes back from the
# tier, the pool is grown for its target half, and the draft's free cells fall short of it.

GROUP_TOKENS = 64         # small windows: the draft install fails on a whole window, not on a rounding
DRAFT_DEEP = 600          # slot B's draft rows beyond its own conversation, more than the pool's slack absorbs

PROMPT_A = ("the quick brown fox jumps over the lazy dog while the old farmer watches "
            "from the wooden fence beside the river that runs past the mill")
PROMPT_B = ("in a distant harbor under a pale moon the fishing boats knock against each other "
            "and the gulls circle the rope where the catch of the day hangs to dry")


def _prose(stem: str, n: int) -> str:
    return ". ".join(f"{i} {stem}" for i in range(n)) + "."


def _mk(log_path: str, save_dir: str, *, pool_static: bool, env_extra: dict | None = None) -> ServerProcess:
    sp = ServerPreset.small_test()
    # the same geometry on both sides (the slot file's sidecar checks it): the writer holds everything, the
    # reader starts at the pool's floor like any restarting server and that is the condition under test
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_predict = 0          # the preset's cap is on the request, the test passes its own
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = 4
    sp.slot_save_path = save_dir
    sp.cache_ram = 0          # the disk tier on its own: the record goes to disk at every reply end
    sp.cache_tier_disk_mib = 256
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log_path
    env = {"CUDA_VISIBLE_DEVICES": ""}
    if env_extra:
        env.update(env_extra)
    sp.env = env
    sp.pool_static = pool_static
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _turn(server: ServerProcess, id_slot: int, prompt: str, n_predict: int = 48) -> str:
    r = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": id_slot, "cache_prompt": True, "n_predict": n_predict,
        "temperature": 0.0, "ignore_eos": True}, timeout=300)
    assert r.status_code == 200, r.body
    return prompt + r.body["content"]


def test_an_l2_record_whose_draft_half_no_longer_fits_the_draft_context_is_grown_for(tmp_path):
    cache_dir = str(tmp_path)
    a_prompt = _prose(PROMPT_A, 30)
    b_prompt = _prose(PROMPT_B, 30)

    # writer: two conversations reach the disk as grouped records with draft rows, and B's slot file is saved
    # with a draft half deeper than its conversation, the way a turn that ended head-ahead leaves one
    writer = _mk(str(tmp_path / "writer.log"), cache_dir, pool_static=True,
                 env_extra={"LLAMA_SERVER_DRAFT_DEEP_TEST": str(DRAFT_DEEP)})
    writer.start(timeout_seconds=300)
    try:
        b_full = _turn(writer, 0, b_prompt)
        b_full = _turn(writer, 0, b_full)
        r = writer.make_request("POST", "/slots/0?action=save", data={"filename": "slotB.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert "into the draft context: ok" in _log(writer.log_path), \
            f"the deep draft half was not written: {_log(writer.log_path)[-2000:]}"

        a_full = _turn(writer, 1, a_prompt)
        a_full = _turn(writer, 1, a_full)
    finally:
        writer.stop()

    wtext = _log(writer.log_path)
    import re
    assert re.search(r"\+\s*\d+ of \d+ draft row groups new", wtext), \
        f"no draft row groups were written to the packs: {wtext[-3000:]}"

    # reader: B's file comes back first, and its lead rows spend the draft context; A then comes back from the
    # tier and its draft half is deeper than what is left
    reader = _mk(str(tmp_path / "reader.log"), cache_dir, pool_static=False)
    reader.start(timeout_seconds=300)
    try:
        r = reader.make_request("POST", "/slots/0?action=restore", data={"filename": "slotB.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_restored"] > 0, f"B did not come back: {r.body}"

        r = reader.make_request("POST", "/completion", data={
            "prompt": a_full, "id_slot": 1, "cache_prompt": True, "n_predict": 16,
            "temperature": 0.0, "ignore_eos": True}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["timings"]["cache_n"] > 512, \
            f"A did not come back from the tier: {r.body['timings']}"

        text = _log(reader.log_path)
        assert "cannot restore the draft" not in text, \
            f"the draft half was read and then refused: {text[-4000:]}"
        assert "the draft came back as" in text, \
            f"the draft half did not install: {text[-4000:]}"
        assert "[pool] draft context" in text, \
            f"nothing grew the draft context for the record's draft half: {text[-4000:]}"
    finally:
        reader.stop()
