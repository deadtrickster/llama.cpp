import os
import socket
import subprocess
import threading
import time

import pytest
import requests
from utils import *

from test_cache_serve_sidecar import FOX, Sidecar, complete, make_server, records

# [peer-wait] a restore that reads its rows from a peer whose serve restarts in the middle: the peer is back in
# about a minute, the prefill it would replace is minutes. With --restore-peer-wait-ms the install keeps the rows it
# has and reads on once the peer answers; without it the restore is rolled back and the prompt prefilled in full.

PROMPT = FOX * 6
GROUP = 8


def write_owner_record(d: str, log: str) -> dict:
    writer = make_server(d, log)
    writer.cache_group_tokens = GROUP
    writer.cache_wt_tokens = None
    writer.start()
    try:
        ref = complete(writer, PROMPT)
    finally:
        writer.stop()
    assert records(d), f"precondition: no record in {d}"
    return ref


def restart_on_same_port(side: Sidecar, timeout_s: float = 20.0) -> None:
    side.log = open(side.log_path, "a")
    side.proc = subprocess.Popen(side.args, stdout=side.log, stderr=side.log)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(side.base + "/cache/v1/dirs", timeout=2).status_code == 200:
                return
        except OSError:
            pass
        time.sleep(0.05)
    pytest.fail(f"the sidecar did not come back on {side.base}: {side.text()}")


def wait_for(path: str, needle: str, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with open(path, errors="replace") as f:
                if needle in f.read():
                    return True
        except OSError:
            pass
        time.sleep(0.02)
    return False


def restore_through_a_restart(tmp_path, wait_ms: int, down_s: float) -> tuple[dict, dict, str]:
    d = str(tmp_path / "owner")
    ref = write_owner_record(d, str(tmp_path / "writer.log"))

    side = Sidecar([d], str(tmp_path / "sidecar.log")).start()
    log = str(tmp_path / "reader.log")
    reader = make_server(str(tmp_path / "reader"), log,
                         ["--cache-tier-peer-url", side.base, "--restore-install-slice-ms", "5",
                          "--restore-peer-wait-ms", str(wait_ms)])
    reader.cache_group_tokens = GROUP
    reader.cache_wt_tokens = None
    # an install slow enough to stop the serve under it, and a read that stays one group ahead of the install
    reader.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_INSTALL_DELAY_US": "300000",
                  "LLAMA_SERVER_L2_RING": "2", "LLAMA_SERVER_L2_READ_DEPTH": "1",
                  # the stop has to land inside the read: the read runs a group at a time (7f12db1e1e coalesces
                  # a run of contiguous groups into one request, which fetches this record whole before the
                  # install starts), and an arena would hold the whole tiny record before it
                  "LLAMA_SERVER_L2_READ_COALESCE_MIB": "0",
                  "LLAMA_ARG_RESTORE_PREFETCH_MIB": "0"}
    reader.start()

    got = {}
    try:
        t = threading.Thread(target=lambda: got.update(complete(reader, PROMPT)))
        t.start()
        try:
            # the record's payload is in and the rows are going in: stop the serve under the install
            assert wait_for(log, "from http://"), "precondition: the reader never read the record from the peer"
            side.stop()
            time.sleep(down_s)
            restart_on_same_port(side)
        finally:
            t.join(timeout=180)
    finally:
        reader.stop()
        side.stop()

    with open(log, errors="replace") as f:
        text = f.read()
    return ref, got, text


def test_a_peer_that_restarts_mid_restore_is_waited_for(tmp_path):
    ref, got, text = restore_through_a_restart(tmp_path, wait_ms=60000, down_s=6.0)

    assert "waits for it up to" in text, \
        "the install did not wait for the peer:\n" + "\n".join(l for l in text.splitlines() if "L2:" in l)
    assert "answers again" in text, "the install never read on after the peer came back"
    assert "the prompt will be processed in full" not in text, "the restore was rolled back to a full prefill"
    assert got.get("timings", {}).get("cache_n", 0) > 0, f"nothing was restored: {got.get('timings')}"
    assert got["content"] == ref["content"], "a restore that waited for its peer answered something else"


def test_without_the_wait_a_peer_that_stops_rolls_the_restore_back(tmp_path):
    _ref, got, text = restore_through_a_restart(tmp_path, wait_ms=0, down_s=6.0)

    assert "the prompt will be processed in full" in text, \
        "precondition: the stop did not land inside the install:\n" + \
        "\n".join(l for l in text.splitlines() if "L2:" in l)
    assert "waits for it up to" not in text
    assert got.get("timings", {}).get("cache_n", -1) == 0, f"something was restored: {got.get('timings')}"


# [peer-retry] a serve restart takes about a second. A refused connect is asked again with a backoff before the peer
# counts as down, and a serve started on a listener systemd holds (socket activation) refuses nothing at all: either
# way the restore reads through the restart without a wait, a step down or a prefill.


def start_activated(side: Sidecar, sock: socket.socket, timeout_s: float = 20.0) -> None:
    fd = sock.fileno()
    side.args = side._args_for(side.port)
    side.log = open(side.log_path, "a")
    side.proc = subprocess.Popen(
        ["bash", "-c", f'exec 3<&{fd}; export LISTEN_PID=$$ LISTEN_FDS=1; exec "$0" "$@"'] + side.args,
        stdout=side.log, stderr=side.log, pass_fds=(fd,))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(side.base + "/cache/v1/dirs", timeout=2).status_code == 200:
                return
        except OSError:
            pass
        time.sleep(0.02)
    pytest.fail(f"the activated sidecar did not serve {side.base}: {side.text()}")


@pytest.mark.parametrize("activated", [True, False])
def test_a_serve_restart_mid_restore_costs_no_wait_and_no_prefill(tmp_path, activated):
    d = str(tmp_path / "owner")
    ref = write_owner_record(d, str(tmp_path / "writer.log"))

    side = Sidecar([d], str(tmp_path / "sidecar.log"))
    sock = None
    if activated:
        side.port = claim_port()
        side.base = f"http://127.0.0.1:{side.port}"
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", side.port))
        sock.listen(128)
        start_activated(side, sock)
    else:
        side.start()

    log = str(tmp_path / "reader.log")
    reader = make_server(str(tmp_path / "reader"), log,
                         ["--cache-tier-peer-url", side.base, "--restore-install-slice-ms", "5"])
    reader.cache_group_tokens = GROUP
    reader.cache_wt_tokens = None
    reader.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_TEST_INSTALL_DELAY_US": "300000",
                  "LLAMA_SERVER_L2_RING": "2", "LLAMA_SERVER_L2_READ_DEPTH": "1",
                  # the stop has to land inside the read: an arena would hold the whole tiny record before it
                  "LLAMA_ARG_RESTORE_PREFETCH_MIB": "0"}
    reader.start()

    got = {}
    try:
        t = threading.Thread(target=lambda: got.update(complete(reader, PROMPT)))
        t.start()
        try:
            assert wait_for(log, "from http://"), "precondition: the reader never read the record from the peer"
            # a restart as systemd does it: the old process goes, the new one comes up about a second later
            side.proc.terminate()
            side.proc.wait(timeout=10)
            side.log.close()
            time.sleep(1.0)
            if activated:
                start_activated(side, sock)
            else:
                restart_on_same_port(side)
        finally:
            t.join(timeout=180)
    finally:
        reader.stop()
        side.stop()
        if sock is not None:
            sock.close()

    with open(log, errors="replace") as f:
        text = f.read()
    l2 = "\n".join(l for l in text.splitlines() if "L2:" in l)
    assert "the prompt will be processed in full" not in text, "the restart cost a full prefill:\n" + l2[-3000:]
    assert "does not answer" not in text and " is down" not in text, \
        "the restart was seen as a peer that went away:\n" + l2[-3000:]
    assert got.get("timings", {}).get("cache_n", 0) > 0, f"nothing was restored: {got.get('timings')}"
    assert got["content"] == ref["content"]
    if activated:
        assert "listener systemd holds" in side.text(), "the sidecar bound its own socket instead of adopting the one held"
