import os
import threading
import time

from utils import *

from test_cache_serve_sidecar import records
from test_restore_prefetch import SENT_A, SENT_B, gen, mk

# [ladder] a fresh box measures its prefill rate on whatever came first. lu2 22:00: the first prefills were a few
# hundred tokens, the rate they gave priced a 185878-token restore's cell wait at seconds, and the wait gave up into
# a full prefill. The rate prices a wait only once enough prompt tokens were measured; before that the wait keeps
# its cap and the restore comes back when the cells free.


def test_a_tiny_first_prefill_does_not_price_a_restore_wait_at_seconds(tmp_path):
    cache = str(tmp_path / "cache")
    os.makedirs(cache, exist_ok=True)
    # ~3000 tokens: more than the pool of 4096 can have free while the long answer runs and its restore margin is
    # held. At ~1200 tokens a box slow enough to decode the answer at ~9 ms/token or more had generated few enough
    # cells that the restore fit without waiting on its arrival, and the precondition failed under load
    text_b = SENT_B * 86

    w = mk(cache, str(tmp_path / "write.log"), [])
    w.start()
    try:
        gen(w, text_b, 4)
        gen(w, "Hi.", 1)
    finally:
        w.stop()
    assert records(cache), "precondition: no record to restore"

    log = str(tmp_path / "read.log")
    sp = mk(cache, log, ["--restore-install-slice-ms", "5"])
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_STEP_DELAY_US": "6000",
              "LLAMA_SERVER_RESTORE_PRICED_EXIT": "1", "LLAMA_SERVER_ANTI_CHURN": "0"}
    sp.start()
    got = {}
    try:
        gen(sp, "Hello there.", 1)   # the only prefill rate this box has measured: a dozen tokens
        # a short prompt and a long answer: the pool fills with generated tokens, and the prompt rate stays the one
        # measured on a few dozen tokens
        ta = threading.Thread(target=lambda: gen(sp, "Tell a long story about the sea.", 3800), daemon=True)
        ta.start()
        time.sleep(20.0)
        assert ta.is_alive(), "precondition: the long answer finished before the restore arrived"
        got = gen(sp, text_b + " And then?", 8)
        ta.join(timeout=300)
    finally:
        sp.stop()

    text = open(log, errors="replace").read()
    assert "restore waiting for pool cells" in text, "precondition: the restore never waited for cells"
    assert "restore wait timed out" not in text and "restore wait stalled" not in text, \
        "the wait was priced off a dozen-token prefill and gave up:\n" + \
        "\n".join(l for l in text.splitlines() if "[pool]" in l)[-2000:]
    assert got["timings"]["cache_n"] > 0, f"the conversation was prefilled instead of restored: {got['timings']}"
