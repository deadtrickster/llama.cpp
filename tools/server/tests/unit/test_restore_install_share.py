import os
import re
import threading
import time

from utils import *

from test_cache_serve_sidecar import records
from test_restore_prefetch import SENT_A, SENT_B, gen, mk

# [install-share] a sliced restore installs a flat slice per loop pass, so while another seat runs long passes it
# advances a few groups per pass. With --restore-install-share the slice takes a share of the pass before it and the
# install keeps up with wall time. Same restore, same answer; the install's own time is what changes.

STEP_US = 250000      # each decode step of the other seat: a long pass
INSTALL_US = 2000     # each group's install, as a large group costs on the GPU


def install_ms(tmp_path, name: str, share: int) -> tuple[dict, float]:
    cache = str(tmp_path / f"{name}-cache")
    os.makedirs(cache, exist_ok=True)
    text_b = SENT_B * 40

    w = mk(cache, str(tmp_path / f"{name}-write.log"), [])
    w.start()
    try:
        gen(w, text_b, 4)
        gen(w, "Hi.", 1)
    finally:
        w.stop()
    assert records(cache), "precondition: no record to restore"

    log = str(tmp_path / f"{name}-read.log")
    sp = mk(cache, log, ["--restore-install-slice-ms", "5", "--restore-install-share", str(share)])
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": str(STEP_US),
              "LLAMA_SERVER_TEST_INSTALL_DELAY_US": str(INSTALL_US),
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "0", "LLAMA_SERVER_ANTI_CHURN": "0"}
    sp.start()
    got = {}
    try:
        ta = threading.Thread(target=lambda: gen(sp, SENT_A * 4, 60), daemon=True)
        ta.start()
        time.sleep(3.0)
        assert ta.is_alive(), "precondition: the other seat finished before the restore arrived"
        got = gen(sp, text_b + " And then?", 8)
        ta.join(timeout=300)
    finally:
        sp.stop()
    text = open(log, errors="replace").read()
    totals = [float(m) for m in re.findall(r"phases: rows read .* total (\d+) ms", text)]
    assert totals, "precondition: no grouped install ran:\n" + "\n".join(l for l in text.splitlines() if "L2:" in l)[-2000:]
    return got, totals[-1]


def test_a_restore_beside_long_passes_installs_with_wall_time(tmp_path):
    flat, ms_flat = install_ms(tmp_path, "flat", 0)
    shared, ms_shared = install_ms(tmp_path, "share", 40)

    assert flat["timings"]["cache_n"] > 0 and shared["timings"]["cache_n"] == flat["timings"]["cache_n"]
    assert shared["content"] == flat["content"], "the install with a share of the pass answered something else"
    assert ms_shared * 3 < ms_flat, \
        f"the install did not keep up with wall time: {ms_shared:.0f} ms with a 40% share, {ms_flat:.0f} ms flat"
