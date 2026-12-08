import os
import re

from utils import *

# [draft-reinstall] A suspended generation's saved draft half is priced from the draft context's cell count, and
# that count is per (position, cell) pair, not per position (llama_kv_cells::seq_n_cells). Two production
# offloads carried ~2 cells per token (280132 for 141887, 395050 for 192449) - rows stacking at the same
# positions - and the re-seat then failed to install the draft half (--pool-resume-draft-drop), losing the
# proposals for the whole conversation. Both samples hold one event the clean 38 do not: a cached-prefix reuse
# whose reply diverged ("prompt diverges from the cached one" + "restored context checkpoint"). The reinstall
# paths that touch a draft context are the grouped-record install (PARTIAL state + row spans) and the
# checkpoint restore (load_dft PARTIAL); the target's install empties its sequence first and the draft's did not.
#
# The invariant this case guards: at every mid-flight offload the draft's cell count must not exceed the
# conversation's positions (its prompt plus the n_predict cap it runs under) by more than the speculative
# window. The count is read from the line the server already prints ("%zu draft cells").
#
# The shape: A is served, then returns N times with its last reply re-sent and re-tokenized diverged inside it
# - the production correlate - so every turn rolls the conversation back to a checkpoint and re-installs it,
# and each turn's long decode runs into the pool wall by itself (the SELFTEST fake device), suspending A
# mid-flight, pricing the draft half, and resuming on the deadline. No second thread: the wall, the offload
# and the resume are all one request's own path, so nothing here races the pool machinery.
#
# Production's draft memory is a hybrid (attn + recurrent + QSA indexer) and cannot be built on CPU here (no
# fixture carries both a NextN block and an indexer), so on this plain-attention model (small-test, whose
# qwen35.nextn_predict_layers = 1 head keeps draft-mtp on the real speculative path) this case is an invariant
# guard, not a reproduction: the analyst's measurements put the plain-attention draft at exactly 1 cell per
# position in every shape. It must stay green, and it is the tripwire if a CPU-reachable shape ever starts
# stacking rows.

SENT_A = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
)

SELFTEST  = "13.0:0"   # the 13 MiB fake device: A's prompt plus a long decode do not fit it, so it suspends
N_MAX     = 4
A_PREDICT = 300        # deep enough that A's own growth meets the wall and the offload line prints
SLACK     = 8          # positions the bound cannot see: the at-tip row, the decode step in flight

OFFLOAD   = re.compile(r"offloaded sequence \d+ mid-flight .*?, (\d+) draft cells")
DIVERGE   = "prompt diverges from the cached one"
CKPT      = "restored context checkpoint"
HEAL_DROP = "dropping the seat's draft KV"


def _mk(log_path: str, tmp_path) -> ServerProcess:
    sp = ServerPreset.small_test()
    sp.n_ctx = 4096
    sp.n_batch = 512
    sp.n_slots = 2
    sp.parallel_max = 2
    sp.n_predict = 0          # the preset's cap must not bound these requests
    sp.temperature = 0.0
    sp.kv_unified = True
    sp.no_mmproj = True
    sp.spec_type = "draft-mtp"
    sp.spec_draft_n_max = N_MAX
    sp.pool_admit = "quantum"
    sp.slot_quantum = 16
    sp.slot_resume_after = 2000
    # the checkpoint machinery the production samples ran with: a grid dense enough that a mid-reply
    # divergence has a checkpoint below it to roll back to, and grouped records - the v9 shape whose draft
    # rows ride as spans
    sp.cache_ram = 64
    sp.slot_save_path = str(tmp_path / "pcache")
    os.makedirs(sp.slot_save_path, exist_ok=True)   # the server refuses a --slot-save-path that is not there
    sp.cache_group_tokens = 64
    sp.n_ctx_checkpoints = 8
    sp.checkpoint_min_step = 32
    sp.checkpoint_grid = 64
    sp.log_path = log_path
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_POOL_SELFTEST": SELFTEST}
    return sp


def _log(path: str) -> str:
    with open(path, errors="replace") as f:
        return f.read()


def _prompt_of(sp: ServerProcess, n_tokens: int) -> str:
    r = sp.make_request("POST", "/tokenize", data={"content": SENT_A})
    assert r.status_code == 200
    per = len(r.body["tokens"])
    assert per > 0
    return SENT_A * (n_tokens // per + 1)


def _gen(sp: ServerProcess, prompt: str, n_predict: int) -> dict:
    r = sp.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
        "ignore_eos": True, "cache_prompt": True}, timeout=600)
    assert r.status_code == 200, r.body
    return r.body


def _perturb(text: str) -> str:
    # the production divergence shape: the client re-sends the reply and the re-sent text tokenizes
    # differently inside it; one character changed mid-reply cuts the shared prefix there
    for i in range(len(text) // 2, len(text)):
        if text[i].isalpha():
            return text[:i] + ("z" if text[i] != "z" else "q") + text[i + 1:]
    return text + " z"


def test_a_reinstall_cycle_keeps_the_draft_at_one_cell_per_position(tmp_path):
    # one conversation, four divergent-reuse turns, each long enough to hit the wall and price its draft
    # half at offload: every price must still read one row per position it could hold, not two
    sp = _mk(str(tmp_path / "server.log"), tmp_path)
    sp.start()
    try:
        base = _prompt_of(sp, 900)
        r = _gen(sp, base, A_PREDICT)
        bound = r["tokens_evaluated"] + A_PREDICT + 2 * N_MAX + SLACK
        seen = 0

        for cycle in range(1, 5):
            r = _gen(sp, base + _perturb(r["content"]) + " And what happened next? ", A_PREDICT)
            bound = max(bound, r["tokens_evaluated"] + A_PREDICT + 2 * N_MAX + SLACK)

            log = _log(sp.log_path)
            offs = [int(m[0]) for m in OFFLOAD.findall(log)]
            assert len(offs) > seen, (
                f"cycle {cycle}: no new mid-flight offload: the wall never came, nothing is measured "
                f"(history {offs})")
            seen = len(offs)

            for cells in offs:
                assert cells <= bound, (
                    f"cycle {cycle}: an offload priced the draft half at {cells} cells over a bound of "
                    f"{bound}: rows are stacking at the same positions (history {offs})")

            assert HEAL_DROP not in log, (
                f"cycle {cycle}: the acceptance detector dropped a seat's draft KV - the cell count proves "
                f"nothing while the draft is being torn down")

            assert DIVERGE in log and CKPT in log, (
                f"cycle {cycle}: the diverged reuse never rolled back to a checkpoint - the case drives "
                f"no reinstall and proves nothing")
    finally:
        sp.stop()
