import glob
import os
import re
import time

from utils import *

from test_cache_serve_sidecar import FOX, MORE, ServerServe, complete, make_server, records

# [ladder] a restore takes the longest prefix any store holds and prefills only the rest. A reader that forwarded a
# conversation to its owner restores it later from its view of the owner's record, and that view can be behind the
# owner's packs: the groups the forward added are not read back yet. The view is refreshed and the record restores
# whole.

PROMPT = FOX * 5
LONG = FOX * 8
OTHER = "Completely unrelated text about the weather in the mountains, rain and snow. " * 3


def reader_for(tmp_path, base: str, log: str):
    sp = make_server(str(tmp_path / "reader"), log,
                     ["--cache-tier-peer-url", base, "--cache-tier-peer-forward", "--restore-install-slice-ms", "5",
                      "--cache-tier-peer-refresh-ms", "600000"])
    return sp


def test_a_view_behind_the_owners_packs_is_refreshed_and_restores_whole(tmp_path):
    owner_dir = str(tmp_path / "owner")
    w = make_server(owner_dir, str(tmp_path / "writer.log"))
    w.start()
    try:
        complete(w, PROMPT)
        complete(w, "Hi.", n_predict=1)
    finally:
        w.stop()
    assert records(owner_dir), "precondition: the owner wrote no record"

    serve = ServerServe([owner_dir], str(tmp_path / "owner.log"), ingest=True).start()
    log = str(tmp_path / "reader.log")
    try:
        reader = reader_for(tmp_path, serve.base, log)
        reader.start()
        try:
            first = complete(reader, PROMPT)
            n_first = first["timings"]["cache_n"] + first["timings"]["prompt_n"]
            longer = complete(reader, PROMPT + MORE, n_predict=8)
            # another conversation takes the one seat: the longer one leaves for the owner as a forwarded record
            complete(reader, OTHER)
            def forwarded_longer() -> bool:
                sizes = re.findall(r"forwarded (\d+) tokens", open(log, errors="replace").read())
                return any(int(n) > n_first for n in sizes)
            deadline = time.time() + 20
            while time.time() < deadline and not forwarded_longer():
                time.sleep(0.1)
            assert forwarded_longer(), "precondition: the longer conversation was not forwarded to the owner"
            again = complete(reader, PROMPT + MORE, n_predict=8)
        finally:
            reader.stop()
    finally:
        serve.stop()

    text = open(log, errors="replace").read()
    l2 = "\n".join(l for l in text.splitlines() if "L2:" in l)
    assert "forwarded" in text, "precondition: the reader forwarded nothing to the owner"
    assert "the prompt will be processed in full" not in text, "a restore fell to a full prefill:\n" + l2[-3000:]
    assert again["timings"]["cache_n"] > 0, f"the longer conversation was not restored: {again['timings']}\n" + l2[-3000:]
    assert again["content"] == longer["content"]


def test_a_missing_group_restores_the_prefix_before_it(tmp_path):
    """A record whose last row group is not in the owner's journal (a torn tail) restores the windows before it and
    prefills the rest: rung 4, not a full prefill. The conversation is long enough that a checkpoint sits below the
    cut, which a hybrid model resumes from."""
    from test_cache_serve_sidecar import Sidecar

    owner_dir = str(tmp_path / "owner")
    w = make_server(owner_dir, str(tmp_path / "writer.log"), ["--checkpoint-grid", "32"])
    w.start()
    try:
        ref = complete(w, LONG)
        complete(w, "Hi.", n_predict=1)
    finally:
        w.stop()
    assert records(owner_dir), "precondition: the owner wrote no record"

    journals = sorted(glob.glob(os.path.join(owner_dir, "pkp-*.log")))
    assert journals, "precondition: no row journal"
    # 20 bytes is less than one journal entry: the last group appended is torn off the index
    os.truncate(journals[-1], os.path.getsize(journals[-1]) - 20)

    side = Sidecar([owner_dir], str(tmp_path / "sidecar.log")).start()
    log = str(tmp_path / "reader.log")
    try:
        reader = make_server(str(tmp_path / "reader"), log,
                             ["--cache-tier-peer-url", side.base, "--restore-install-slice-ms", "5"])
        reader.start()
        try:
            got = complete(reader, LONG)
        finally:
            reader.stop()
    finally:
        side.stop()

    text = open(log, errors="replace").read()
    l2 = "\n".join(l for l in text.splitlines() if "L2:" in l)
    assert "the prompt will be processed in full" not in text, "a missing group fell to a full prefill:\n" + l2[-3000:]
    assert "rung 4" in text, "the restore did not keep the prefix before the missing group:\n" + l2[-3000:]
    assert got["timings"]["cache_n"] > 0, f"nothing was restored: {got['timings']}"
    assert got["content"] == ref["content"]
