from utils import *

# A slot file's draft half is installed with no room check of any kind: load_slot_draft() hands the blob straight
# to llama_state_seq_set_data_ext(ctx_dft, ...), and state_read_meta refuses a blob naming more cells than the
# draft context holds. darwin@1 after a restart logged exactly that - "state_read_meta: not enough cells in kv
# cache", then "draft state in '...slot-1.bin' does not match the draft context - dropped" - after the blob had
# already been read off the disk. The pool's admission ladder cannot cover it: that prices FREE cells for a
# sequence in the target's memory, and this is a capacity test against the draft's own.
#
# What has to hold is that the refusal stays a drop rather than becoming a lost conversation: the restored prompt
# and its checkpoints survive, the restore answers 200, and the seat answers from what it kept. Every CPU model
# here has one geometry, so a draft half that will not fit cannot be produced from outside the process -
# LLAMA_SERVER_DRAFT_RESTORE_TEST says so inside load_slot_draft, as it does inside seq_restore.

PROMPT = ("Once upon a time in a land far away, there lived a brave knight "
          "who traveled across mountains and rivers to find the legendary golden sword.")


def _mk(log_path: str, save_dir: str, hook: bool) -> ServerProcess:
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
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    if hook:
        sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_DRAFT_RESTORE_TEST": "1"}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def test_a_slot_file_whose_draft_half_will_not_fit_keeps_the_conversation(tmp_path):
    save_dir = str(tmp_path)

    # the file, from a server whose draft half installs
    writer = _mk(str(tmp_path / "writer.log"), save_dir, hook=False)
    writer.start(timeout_seconds=300)
    try:
        r = writer.make_request("POST", "/completion", data={
            "prompt": PROMPT, "id_slot": 0, "cache_prompt": True, "n_predict": 32,
            "temperature": 0.0, "ignore_eos": True}, timeout=300)
        assert r.status_code == 200, r.body
        r = writer.make_request("POST", "/slots/0?action=save", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_saved"] > 0, f"nothing was saved: {r.body}"
        assert "does not match the draft context" not in _log(writer.log_path)
    finally:
        writer.stop()

    # the same file, into a server whose draft half will not install
    reader = _mk(str(tmp_path / "reader.log"), save_dir, hook=True)
    reader.start(timeout_seconds=300)
    try:
        r = reader.make_request("POST", "/slots/0?action=restore", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_restored"] > 0, f"the conversation was not restored: {r.body}"

        text = _log(reader.log_path)
        assert "does not match the draft context - dropped" in text, \
            f"the draft half was refused and the log does not say so: {text[-3000:]}"

        # and the seat answers from what it kept: a follow-up on the same conversation reuses the restored prompt
        r = reader.make_request("POST", "/completion", data={
            "prompt": PROMPT + " What happened next?", "id_slot": 0, "cache_prompt": True, "n_predict": 8,
            "temperature": 0.0, "ignore_eos": True}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["timings"]["cache_n"] > 0, \
            f"the restored conversation was not used: {r.body['timings']}"
    finally:
        reader.stop()


def test_the_same_file_restores_whole_when_the_draft_half_fits(tmp_path):
    """The control for the test above: the drop line is the refusal talking, not a draft half merely being there.
    Without the hook, the same file installs both halves and nothing is dropped."""
    save_dir = str(tmp_path)

    writer = _mk(str(tmp_path / "writer.log"), save_dir, hook=False)
    writer.start(timeout_seconds=300)
    try:
        r = writer.make_request("POST", "/completion", data={
            "prompt": PROMPT, "id_slot": 0, "cache_prompt": True, "n_predict": 32,
            "temperature": 0.0, "ignore_eos": True}, timeout=300)
        assert r.status_code == 200, r.body
        r = writer.make_request("POST", "/slots/0?action=save", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_saved"] > 0, f"nothing was saved: {r.body}"
    finally:
        writer.stop()

    reader = _mk(str(tmp_path / "reader.log"), save_dir, hook=False)
    reader.start(timeout_seconds=300)
    try:
        r = reader.make_request("POST", "/slots/0?action=restore", data={"filename": "slot0.bin"}, timeout=300)
        assert r.status_code == 200, r.body
        assert r.body["n_restored"] > 0, f"the conversation was not restored: {r.body}"
        text = _log(reader.log_path)
        assert "restored the draft state" in text, f"the draft half did not install: {text[-3000:]}"
        assert "does not match the draft context" not in text, \
            "the drop ran although nothing refused the draft half"
    finally:
        reader.stop()
