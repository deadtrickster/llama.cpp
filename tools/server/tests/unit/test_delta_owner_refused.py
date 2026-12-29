import re
import threading
import time

from utils import *

from test_delta_peer import Pool
from test_delta_turns import Conversation, state_of

# [delta-409] lu1 18:50: a turn that continued a conversation another box owns ended, and its tip record went to the
# owner. While that forward was on its way another launch re-seated the sequence and took its cells: a save of the
# same tokens being written counted as done. The owner then refused the record (409, groups it lacked), and the
# state was on no disk and in no seat. The next delta was a 409.

LONG = "Here is a long note to keep in mind. " + "The quick brown fox jumps over the lazy dog. " * 60


def test_a_seat_is_not_taken_while_its_forward_is_on_its_way_and_then_refused(tmp_path):
    # x owns the conversation and refuses every forward after holding it 3 s; y serves it on two seats
    pool = Pool(tmp_path, ["x", "y"],
                extra={"x": ["--parallel", "2", "--parallel-max", "3"],
                       "y": ["--parallel", "2", "--parallel-max", "3", "--cache-ram", "0"]},
                env={"LLAMA_ARG_DELTA_DURABLE_MS": "0", "LLAMA_SERVER_TEST_STEP_DELAY_US": "20000"})
    try:
        a = Conversation(pool.srv("x"), "Owned")
        state_of(a.turn())
        a.add_user("Continue the story.")
        state_of(a.turn())
        time.sleep(3)   # x's record lands; y restores from it and forwards to x from then on

        # x refuses forwards from now on: restart it with the hook (its records stay on its disk)
        x = pool.srv("x")
        x.stop()
        x.env = {**(x.env or {}), "LLAMA_SERVER_TEST_INGEST_REFUSE_MS": "3000"}
        x.start()

        a.server = pool.srv("y")
        a.add_user(LONG)
        st = state_of(a.turn())
        assert st["reused"] > 0, f"precondition: y did not restore the conversation from x: {st}"

        # right after a's turn: d and c take both seats and keep them, so a's sequence is resident without a seat
        def long_turn(name: str) -> None:
            c = Conversation(pool.srv("y"), name)
            c.turn(extra={"max_tokens": 600, "ignore_eos": True})

        busy = [threading.Thread(target=long_turn, args=(n,), daemon=True) for n in ("Busy1", "Busy2")]
        for t in busy:
            t.start()
            time.sleep(0.3)

        # b forks a's conversation before its last turn: it wants a's cells (f_keep < 1), re-seated on a new seat,
        # while a's forward is held by x
        b = Conversation(pool.srv("y"), "Owned")
        b.history = [dict(m) for m in a.history[:-2]] + [{"role": "user", "content": "Tell it differently."}]
        tb = threading.Thread(target=lambda: b.turn(), daemon=True)
        tb.start()
        time.sleep(6.0)   # the forward is refused meanwhile
        tb.join(timeout=300)
        for t in busy:
            t.join(timeout=300)

        a.add_user("What happened next?")
        res = a.turn()
        assert res.status_code == 200, f"{res.status_code}: {res.text[:400]}"
        st = res.json()["delta_state"]
        # the whole state of a's last turn is somewhere: not a 409, not a re-prefill from a stub
        assert st["hit"] in ("seat", "ram", "disk", "peer"), st
        log = pool.log("y")
        assert "the owner refused the record" in log, "precondition: x never refused a forward"
        assert "re-seated resident sequence" in log, "precondition: b never re-seated a's sequence"
        # b takes a's cells (save = 0 at f_keep < 1) only once a record of them has landed: a forward on its way is
        # not one, it may read these cells and may be refused
        m = re.search(r"prompt cache: save = 0, load = 1, f_keep = 0\.\d+", log)
        if m is not None:
            assert "a record covers it" in log[:m.start()], \
                "a's cells went to b while its record was on its way:\n" + log[max(0, m.start() - 3000):m.end()]
    finally:
        pool.stop()


def test_an_unanswered_probe_is_a_503_not_a_409(tmp_path):
    """the rollout chaos soak: a delta whose state probe got no answer said 409 gone, which sends the client into a
    full resend. Nothing is known about the state then: 503, and the turn goes to another box unchanged"""
    from test_delta_turns import make_server
    srv = make_server(tmp_path, extra_env={"LLAMA_SERVER_TEST_DELTA_PROBE_FAIL": "1"})
    srv.start()
    try:
        a = Conversation(srv, "P")
        state_of(a.turn())
        a.add_user("And then?")
        res = a.turn()
        assert res.status_code == 503, f"{res.status_code}: {res.text[:300]}"
        st = state_of(a.turn())   # the same turn again: the probe answers now
        assert st["hit"] in ("seat", "ram"), st
    finally:
        srv.stop()


def test_a_tiny_conversation_the_gates_will_not_write_does_not_hold_its_id(tmp_path):
    """lu2 19:02: a 273-token first turn ended; the spill-cost gates priced its re-prefill below a write, every write
    of it was refused, and the never-drop rule kept its cells and its sequence id for minutes. Cheap to re-prefill
    means droppable: the next conversation gets the id, and a delta on the tiny one re-prefills it from its stub"""
    from test_delta_turns import make_server
    srv = make_server(tmp_path, slots=1, cache_ram=0, disk=True,
                      extra_env={"LLAMA_SERVER_SPILL_COST": "1", "LLAMA_ARG_DELTA_DURABLE_MS": "0"})
    srv.start()
    try:
        a = Conversation(srv, "Tiny")
        a.history = [{"role": "user", "content": "Hi."}]
        state_of(a.turn())
        t0 = time.time()
        b = Conversation(srv, "Next")
        res = b.turn()
        took = time.time() - t0
        assert res.status_code == 200, f"{res.status_code}: {res.text[:300]}"
        assert took < 30, f"the next conversation waited {took:.0f} s for the tiny one's id"
        a.add_user("And?")
        st = state_of(a.turn())
        assert st["response_id"], st
    finally:
        srv.stop()
