import re

import pytest
from utils import *

# --spec-adaptive-n-max: a sequence whose draft stopped tracking the target must stop paying the full draft
# block for it. The poison hook (LLAMA_SERVER_DRAFT_HEAL_TEST, see test_cache_persist.py) punches a range out of
# the installed draft's rows, which is what a stale draft KV looks like: the windows that follow read near zero
# and the cap must step down (8 -> 4 -> 1 at n_max 8: half, then one), one rung per 64-drafted-token window. Without the
# flag the same poison keeps drafting the full block.

MODEL_TARGET_FILE_URL = "https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/stories15M_MOE-F16.gguf"
MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf"


def make_spec_server(cache_dir: str, log_path: str, adaptive: bool) -> ServerProcess:
    server = ServerPreset.stories15m_moe()
    server.n_slots = 1
    server.n_ctx = 256            # stories15M trains at 256; the server refuses more
    server.n_predict = 8
    server.temperature = 0.0
    server.cache_ram = 6
    server.slot_save_path = cache_dir
    server.cache_tier_disk_mib = 1024
    server.fa = "off"
    # both models as local files: the run needs no HF hub at serve time, only for the one-time download
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = download_file(MODEL_TARGET_FILE_URL)
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 0   # the ladder runs to 1: a draft below --spec-draft-n-min is dropped unverified
    server.spec_draft_n_max = 8
    server.spec_adaptive_n_max = adaptive
    server.log_path = log_path
    return server


def _tok(server: ServerProcess, text: str, add_special: bool) -> list:
    r = server.make_request("POST", "/tokenize", data={"content": text, "add_special": add_special})
    assert r.status_code == 200, r.body
    return r.body["tokens"]


def _distinct_prompt(i: int, n_words: int = 30) -> str:
    # no conversation is a prefix of another, or saving one erases the others
    return f"Conversation {i} about topic {i}. " + " ".join(f"w{i}x{j}" for j in range(n_words))


@pytest.mark.parametrize("adaptive", [True, False])
def test_adaptive_cap_steps_down_on_a_poisoned_draft(tmp_path, adaptive):
    cache_dir = str(tmp_path)
    log_a = server_log_path()

    # the writer needs no flag: the cap is a runtime state, not a geometry one
    server = make_spec_server(cache_dir, log_a, adaptive=False)
    server.start(timeout_seconds=120)
    try:
        first = _tok(server, _distinct_prompt(0), add_special=True)
        r1 = server.make_request("POST", "/completion", data={
            "prompt": first, "id_slot": 0, "n_predict": 8, "temperature": 0.0, "cache_prompt": True,
            "return_tokens": True})
        assert r1.status_code == 200, r1.body
        tail_1 = r1.body["tokens"]
        t1 = r1.body["timings"]
        assert t1.get("draft_n", 0) > 0, f"precondition: nothing was drafted in the first process: {t1}"
    finally:
        server.stop()

    # a new process restores the record, installs the draft with it, and then punches the draft's own rows
    log_b = server_log_path()
    server2 = make_spec_server(cache_dir, log_b, adaptive=adaptive)
    server2.env = {"LLAMA_SERVER_DRAFT_HEAL_TEST": "1"}
    # the preset's --n-predict caps the request: 160 leaves room for several 64-drafted-token windows
    server2.n_predict = 160
    server2.start(timeout_seconds=120)
    try:
        more = _tok(server2, " And one more thing.", add_special=False)
        r2 = server2.make_request("POST", "/completion", data={
            "prompt": first + tail_1 + more, "id_slot": 0, "n_predict": 160, "temperature": 0.0,
            "cache_prompt": True})
        assert r2.status_code == 200, r2.body
        t2 = r2.body["timings"]
    finally:
        server2.stop()

    with open(log_b, errors="replace") as f:
        text = f.read()

    n_entry = len(first) + len(tail_1)
    assert t2["cache_n"] >= n_entry - 1, (
        f"precondition: the new process did not restore the record (cache_n={t2['cache_n']}, entry={n_entry}); "
        "last lines:\n" + "\n".join(text.splitlines()[-6:]))
    assert re.search(r"draft-heal self-test: punched the draft's rows at \d+\.\.\d+ of \d+", text), (
        "precondition: no draft rows were punched, the draft was never poisoned")
    assert t2.get("draft_n", 0) > 0, f"precondition: the poisoned seat drafted nothing at all: {t2}"

    caps = re.findall(
        r"draft cap (\d+) -> (\d+): acceptance (\d+\.\d+) over the last (\d+) drafted tokens", text)

    if not adaptive:
        assert not caps, f"the cap moved without the flag: {caps}"
        return

    assert caps, "the poisoned draft kept its full block: no cap step was logged:\n" + text[-4000:]
    assert caps[0][0] == "8" and int(caps[0][1]) < 8, f"the first step was not down from the full block: {caps}"
    assert float(caps[0][2]) < 0.25, f"the cap stepped down on healthy acceptance: {caps}"
    assert int(caps[0][3]) >= 64, f"the window that stepped the cap was below the floor: {caps}"
    # the ladder keeps stepping while the poison holds: half, then one (n_max 8 gives 8 -> 4 -> 1)
    assert len(caps) >= 2, f"the cap stepped once and stopped under a held poison: {caps}"
    assert [int(c[1]) for c in caps] == sorted((int(c[1]) for c in caps), reverse=True), (
        f"the cap did not keep stepping down under a held poison: {caps}")
    assert int(caps[-1][1]) >= 1, f"the cap went below 1: {caps}"

    # and the cap is applied, not just computed: with the ladder stepped down the drafted tokens per
    # predicted token collapse from the full block (8) to ~2; without the enforcement at the draft-params
    # site this is ~8 and the log lines above would still be there. (The up rung is unexercised here:
    # the poison cannot be undone on a restored record, so recovery is only covered by the flag-off arm.)
    assert t2["draft_n"] < 0.75 * 8 * t2["predicted_n"], (
        f"the cap was logged but not applied: draft_n={t2['draft_n']} over predicted_n={t2['predicted_n']}")