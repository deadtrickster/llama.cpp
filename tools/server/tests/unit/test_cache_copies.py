import glob
import os

from utils import *

from test_cache_serve_sidecar import FOX, Sidecar, complete, make_server, records

# [copies] the same row group, content-addressed, can sit in several boxes' packs. A reader indexed one location per
# group and the last peer it replayed won, so a punch on that box cost a group another box still held (lu2 12-28
# 22:00: lu1's record restored from lu3's copy, 410, full prefill; lu1 had the bytes). The reader keeps every copy,
# reads the record's own box first, and takes the next copy when one is gone.

LONG = FOX * 8


def _punch_all(path: str):
    import ctypes
    import ctypes.util
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong]
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDWR)
    try:
        # FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE: every group of the pack is gone, the journal still names them
        if libc.fallocate(fd, 0x02 | 0x01, 0, size) != 0:
            pytest.skip(f"fallocate punch not supported here: errno {ctypes.get_errno()}")
    finally:
        os.close(fd)


def _copies_case(tmp_path, punch_owner: bool):
    a_dir = str(tmp_path / "a")
    c_dir = str(tmp_path / "c")

    a = make_server(a_dir, str(tmp_path / "a.log"))
    a.start()
    try:
        ref = complete(a, LONG)
        complete(a, "Hi.", n_predict=1)
    finally:
        a.stop()
    assert records(a_dir), "precondition: A wrote no record"

    side_a = Sidecar([a_dir], str(tmp_path / "side-a.log")).start()
    try:
        c_log = str(tmp_path / "c.log")
        c = make_server(c_dir, c_log, ["--cache-tier-peer-url", side_a.base, "--restore-install-slice-ms", "5"])
        c.start()
        try:
            got_c = complete(c, LONG)
            complete(c, "Hi.", n_predict=1)
        finally:
            c.stop()
        assert got_c["timings"]["cache_n"] > 0, "precondition: C did not restore X from A"
        c_packs = sorted(glob.glob(os.path.join(c_dir, "pkp-*.pack")))
        assert c_packs and any(os.path.getsize(p) > 0 for p in c_packs), "precondition: C wrote no copy of the rows"

        # C's record goes (its disk budget took it); its journals still name the groups. Then one box's packs
        # are punched: C's (tonight: lu3 punched, lu1 held the bytes) or the owner's own
        for r in records(c_dir):
            os.unlink(r)
        for p in (sorted(glob.glob(os.path.join(a_dir, "pkp-*.pack"))) if punch_owner else c_packs):
            _punch_all(p)

        side_c = Sidecar([c_dir], str(tmp_path / "side-c.log")).start()
        try:
            b_log = str(tmp_path / "b.log")
            b = make_server(str(tmp_path / "b"), b_log,
                            ["--cache-tier-peer-url", side_a.base, "--cache-tier-peer-url", side_c.base,
                             "--restore-install-slice-ms", "5"])
            b.start()
            try:
                got = complete(b, LONG)
            finally:
                b.stop()
        finally:
            side_c.stop()
    finally:
        side_a.stop()

    text = open(b_log, errors="replace").read()
    l2 = "\n".join(l for l in text.splitlines() if "L2:" in l or "cache pack" in l)
    assert "processed in full" not in text, "a group C punched cost a prefill A could have saved:\n" + l2[-3000:]
    assert "rung 4" not in text, "the restore was cut at a group A still holds:\n" + l2[-3000:]
    assert got["timings"]["cache_n"] > 0, f"B restored nothing: {got['timings']}\n" + l2[-3000:]
    assert got["content"] == ref["content"]
    return text


def test_a_group_punched_on_one_peer_is_read_from_the_other(tmp_path):
    """A writes conversation X. C restores X from A and writes it through (its own copy of the same bytes), then
    its record goes and its packs are punched. B, with peers [A, C], restores A's record of X: whole, from A's
    copy, no prefill of the restored part."""
    _copies_case(tmp_path, punch_owner=False)


def test_a_group_the_owner_punched_is_read_from_another_peers_copy(tmp_path):
    """The same, with the owner's packs punched and C's copy intact: the read of A's copy is answered 410 and the
    stream takes C's copy of the same group before the window counts as missing."""
    text = _copies_case(tmp_path, punch_owner=True)
    assert "read from another copy" in text, "the restore did not take the other peer's copy"


def test_a_local_copy_that_fails_its_hash_is_read_from_the_peer(tmp_path):
    """B restored X from A once and wrote its own copy of the rows. A holds a deeper record of X. B's copy reads
    back as other bytes (lu2 23:36:38: a local copy punched after a read-ahead located it). B restores A's deeper
    record: the local copy B prefers fails its hash, A's copy of the same group is read, the restore is whole."""
    from test_cache_serve_sidecar import MORE

    a_dir = str(tmp_path / "a")
    b_dir = str(tmp_path / "b")

    a = make_server(a_dir, str(tmp_path / "a.log"))
    a.start()
    try:
        complete(a, LONG)
        complete(a, "Hi.", n_predict=1)
        ref = complete(a, LONG + MORE)
        complete(a, "Hi.", n_predict=1)
    finally:
        a.stop()

    side_a = Sidecar([a_dir], str(tmp_path / "side-a.log")).start()
    try:
        b1 = make_server(b_dir, str(tmp_path / "b1.log"), ["--cache-tier-peer-url", side_a.base,
                                                           "--restore-install-slice-ms", "5"])
        b1.start()
        try:
            assert complete(b1, LONG)["timings"]["cache_n"] > 0, "precondition: B did not restore X from A"
            complete(b1, "Hi.", n_predict=1)
        finally:
            b1.stop()
        b_packs = sorted(glob.glob(os.path.join(b_dir, "pkp-*.pack")))
        assert b_packs and any(os.path.getsize(p) > 0 for p in b_packs), "precondition: B wrote no copy of the rows"
        # the bytes stay allocated (no hole for the replay to see) and are not the rows any more; B's record stays,
        # so its groups stay indexed and are the copy B prefers
        for p in b_packs:
            size = os.path.getsize(p)
            with open(p, "r+b") as f:
                f.write(b"\x5a" * size)

        log = str(tmp_path / "b2.log")
        b2 = make_server(b_dir, log, ["--cache-tier-peer-url", side_a.base, "--restore-install-slice-ms", "5"])
        b2.start()
        try:
            got = complete(b2, LONG + MORE)
        finally:
            b2.stop()
    finally:
        side_a.stop()

    text = open(log, errors="replace").read()
    l2 = "\n".join(l for l in text.splitlines() if "L2:" in l or "cache pack" in l)
    assert "read from another copy" in text, "the restore did not take the peer's copy:\n" + l2[-3000:]
    assert "processed in full" not in text, "a bad local copy cost a prefill the peer could have saved:\n" + l2[-3000:]
    assert "rung 4" not in text, "the restore was cut at a group the peer holds:\n" + l2[-3000:]
    assert got["timings"]["cache_n"] > 0
    assert got["content"] == ref["content"]
