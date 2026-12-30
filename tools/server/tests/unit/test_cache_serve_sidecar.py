import glob
import os
import socket
import subprocess
import threading
import time

import pytest
import requests
from utils import *

# [serve] llama-cache-serve: this box's disk cache tier served read-only by a process with no model loaded.
#
# The serve endpoint lived inside llama-server, so while a box restarted (60-100 s) a conversation moved to it
# could not be read back and re-prefilled in full. The sidecar serves the same directories, routes and bytes over
# the same address, while llama-server keeps writing them.
#
# The serve-side safety rules are the same for both endpoints and are tested against both: a record is served
# only when it is whole, a punched group is a miss and not the zero page, and a record that is reaped under a read
# ends the read instead of tearing it.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
PROMPT = FOX * 3
MORE = " Then the fox ran into the woods and found a small stream full of fish."


def sidecar_bin() -> str:
    """the sidecar is built beside llama-server: same build directory, same install"""
    path = os.environ.get("LLAMA_CACHE_SERVE_BIN_PATH")
    if path:
        return path
    server = os.environ.get("LLAMA_SERVER_BIN_PATH")
    if server:
        return os.path.join(os.path.dirname(server), "llama-cache-serve")
    return "../../../build/bin/llama-cache-serve"


def make_server(cache_dir: str, log: str, extra: list[str] | None = None) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

    os.makedirs(cache_dir, exist_ok=True)
    sp = ServerProcess()
    sp.model_file = MODEL
    sp.model_hf_repo = None
    sp.model_hf_file = None
    sp.model_alias = "qwen4exp"
    sp.offline = True
    sp.n_gpu_layer = 0
    sp.n_threads = 2
    sp.n_slots = 1
    sp.n_ctx = 256
    sp.n_batch = 32
    sp.n_ubatch = 32
    sp.temperature = 0.0
    sp.n_predict = 4
    sp.cache_ram = 16
    sp.slot_save_path = cache_dir
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = 32
    sp.cache_group_tokens = 32
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": ""}
    sp.extra_args = list(extra or [])
    return sp


def complete(server: ServerProcess, prompt: str, n_predict: int = 4) -> dict:
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "n_predict": n_predict, "cache_prompt": True, "n_probs": 5})
    assert res.status_code == 200, f"request failed: {res.body}"
    return res.body


def first_token_probs(body: dict) -> list:
    probs = body.get("completion_probabilities") or []
    return probs[0] if probs else None


def records(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "l2p-*.spill")))


def packs(d: str) -> list[str]:
    return sorted(glob.glob(os.path.join(d, "pkp-*.pack")))


def wait_for_packs(d: str, timeout_s: float = 20.0) -> list[str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        got = packs(d)
        if got and os.path.getsize(got[0]) > 0:
            return got
        time.sleep(0.05)
    return packs(d)


def key_of(d: str) -> str:
    """the model key of the records in a directory: the one llama-server's own serve filters names by"""
    for p in records(d):
        stem = os.path.basename(p)[len("l2p-"):-len(".spill")]
        return "-".join(stem.split("-")[:-2])
    return pytest.fail(f"no record to take a model key from in {d}")


def write_record(cache_dir: str, log: str) -> None:
    """a whole record on the writer's disk: written at the reply end and flushed by a clean stop"""
    for i in range(3):
        server = make_server(cache_dir, f"{log}.{i}")
        server.start()
        try:
            complete(server, PROMPT)
            complete(server, "Hi.", n_predict=1)
        finally:
            server.stop()
        if records(cache_dir):
            return
    pytest.fail(f"no record in {cache_dir}")


class Sidecar:
    """the read-only serve of a cache directory, in a process of its own and with no model loaded"""

    def __init__(self, dirs: list[str], log: str, extra: list[str] | None = None):
        self.bin = sidecar_bin()
        if not os.path.exists(self.bin):
            pytest.skip(f"llama-cache-serve is not built: {self.bin}")
        self.dirs = dirs
        self.extra = list(extra or [])
        self.port = 0
        self.base = ""
        self.log_path = log
        self.args = []
        self.proc = None
        self.log = None

    def _args_for(self, port: int) -> list[str]:
        args = [self.bin]
        for d in self.dirs:
            args += ["--dir", d]
        return args + ["--listen", f"127.0.0.1:{port}"] + self.extra

    def start(self, timeout_s: float = 20.0, port_attempts: int = 20) -> "Sidecar":
        # a port that turns out to be taken is not this process's problem: take another one, as the test harness
        # does for a server
        for attempt in range(port_attempts):
            self.port = claim_port()
            self.base = f"http://127.0.0.1:{self.port}"
            self.args = self._args_for(self.port)
            self.log = open(self.log_path, "w")
            self.proc = subprocess.Popen(self.args, stdout=self.log, stderr=self.log)
            deadline = time.time() + timeout_s
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    break
                try:
                    res = requests.get(self.base + "/cache/v1/dirs", timeout=2)
                    if res.status_code == 200:
                        return self
                except OSError:
                    pass
                time.sleep(0.05)
            text = self.text()
            self.proc.kill()
            self.proc.wait(timeout=10)
            self.log.close()
            self.log = None
            # the port is left claimed: handing it back would have the next attempt take the same one again
            if "cannot bind" not in text or attempt + 1 == port_attempts:
                pytest.fail(f"llama-cache-serve did not serve {self.base}: {text}")
        return self

    def text(self) -> str:
        try:
            with open(self.log_path, errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log is not None:
            self.log.close()
            self.log = None
        release_port(self.port)

    def get(self, route: str, **kw) -> requests.Response:
        return requests.get(self.base + route, timeout=30, **kw)


class ServerServe:
    """the serve endpoint inside a llama-server: what this was before there was a sidecar, and what a box that
    has not deployed one yet still runs"""

    def __init__(self, dirs: list[str], log: str, ingest: bool = False):
        self.dirs = dirs
        self.log_path = log
        self.ingest = ingest
        self.port = 0
        self.base = ""
        self.sp = None

    def start(self, timeout_s: float = 60.0, port_attempts: int = 20) -> "ServerServe":
        for attempt in range(port_attempts):
            self.port = claim_port()
            self.base = f"http://127.0.0.1:{self.port}"
            extra = ["--cache-tier-serve", f"127.0.0.1:{self.port}"]
            if self.ingest:
                extra.append("--cache-tier-serve-ingest")
            self.sp = make_server(self.dirs[0], self.log_path, extra)
            self.sp.start(timeout_seconds=timeout_s)
            deadline = time.time() + 10
            while time.time() < deadline:
                try:
                    res = requests.get(self.base + "/cache/v1/dirs", timeout=2)
                    if res.status_code == 200:
                        return self
                except OSError:
                    pass
                time.sleep(0.05)
            text = self.text()
            self.sp.stop()
            self.sp = None
            if "cannot bind" not in text or attempt + 1 == port_attempts:
                pytest.fail(f"llama-server did not serve the tier on {self.base}: {text}")
            # the port is left claimed: handing it back would have the next attempt take the same one again
        return self

    def text(self) -> str:
        try:
            with open(self.log_path, errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def stop(self) -> None:
        if self.sp is not None:
            self.sp.stop()
            self.sp = None
        if self.port:
            release_port(self.port)
            self.port = 0

    def get(self, route: str, **kw) -> requests.Response:
        return requests.get(self.base + route, timeout=30, **kw)


def listing(serve, dir_index: int = 0) -> dict:
    """the serve's list route, as name -> size"""
    out = {}
    res = serve.get(f"/cache/v1/list/{dir_index}")
    assert res.status_code == 200, res.text
    for line in res.text.splitlines():
        name, size, _mtime = line.split("\t")
        out[name] = int(size)
    return out


@pytest.fixture(params=["server", "sidecar"])
def serve_of(request):
    """a read-only serve of a directory: the endpoint in llama-server, or the sidecar"""
    kind = request.param
    started = []

    def start(dirs: list[str], log: str, ingest: bool = False) -> object:
        s = ServerServe(dirs, log, ingest).start() if kind == "server" else Sidecar(dirs, log).start()
        started.append(s)
        return s

    yield start

    for s in started:
        s.stop()


@pytest.fixture
def sidecar_of():
    started = []

    def start(dirs: list[str], log: str, extra: list[str] | None = None) -> Sidecar:
        s = Sidecar(dirs, log, extra).start()
        started.append(s)
        return s

    yield start

    for s in started:
        s.stop()


def test_the_serve_lists_and_serves_a_record_a_running_server_wrote(tmp_path, serve_of):
    """The writer is up and writing its own directory while the serve reads that directory: the names it lists
    and the bytes it answers are the files on disk."""
    d = str(tmp_path / "cache")
    writer = make_server(d, str(tmp_path / "writer.log"))
    writer.start()
    try:
        complete(writer, PROMPT)
        assert wait_for_packs(d), f"precondition: the writer wrote no pack: {sorted(os.listdir(d))}"

        serve = serve_of([d], str(tmp_path / "serve.log"))
        names = listing(serve)

        assert names, f"the serve listed nothing of a directory holding {sorted(os.listdir(d))}"
        assert any(n.endswith(".spill") for n in names), f"no record of a running writer was listed: {sorted(names)}"
        assert any(n.endswith(".pack") for n in names), f"no pack was listed: {sorted(names)}"

        name = [n for n in names if n.endswith(".spill")][0]
        on_disk = open(os.path.join(d, name), "rb").read()
        assert on_disk, "precondition: the record is empty"

        res = serve.get(f"/cache/v1/file/0/{name}?off=0&len={len(on_disk)}")
        assert res.status_code == 200, f"a record of a running writer was refused: {res.status_code}"
        assert res.content == on_disk, "the serve answered bytes that are not the file"
    finally:
        writer.stop()


def test_a_record_being_written_is_not_served_until_it_is_complete(tmp_path, serve_of):
    """A record under its .tmp name is named by the listing - its header is the metadata that says it is coming -
    but its bytes are not served until the rename: the .tmp itself is not a record, and the record is the whole
    file and not the part written so far."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    serve = serve_of([d], str(tmp_path / "serve.log"))

    record = f"l2p-{key_of(d)}-1-0000000000000000.spill"
    payload = b"half a record, still being written"

    writing = os.path.join(d, record + ".tmp")
    with open(writing, "wb") as f:
        f.write(payload)

    assert listing(serve).get(record) == 0, \
        f"a record being written was not named with a size of 0: {sorted(listing(serve))}"
    assert record + ".tmp" not in listing(serve), f"a .tmp was listed: {sorted(listing(serve))}"
    assert serve.get(f"/cache/v1/file/0/{record}.tmp?off=0&len=1").status_code == 404, "a .tmp was served"
    assert serve.get(f"/cache/v1/stat/0/{record}.tmp").status_code == 404, "a .tmp was stated"

    # the writer finishes it: fsync, then rename. From here the name holds all of it and the serve answers it
    os.replace(writing, os.path.join(d, record))

    got = listing(serve)
    assert got.get(record) == len(payload), f"a finished record was listed as {got.get(record)}: {sorted(got)}"
    res = serve.get(f"/cache/v1/file/0/{record}?off=0&len={len(payload)}")
    assert res.status_code == 200, f"a finished record was not served: {res.status_code}"
    assert res.content == payload, "the serve answered something other than the finished record"


def punch(path: str, offset: int, length: int) -> None:
    """what the disk budget does to a group no record names any more: the bytes go, the file keeps its size"""
    res = subprocess.run(["fallocate", "--punch-hole", "--keep-size", "-o", str(offset), "-l", str(length), path],
                         capture_output=True, text=True)
    if res.returncode != 0:
        pytest.skip(f"this platform cannot punch a hole: {res.stderr}")


def test_a_punched_group_is_a_miss_and_not_the_zero_page(tmp_path, serve_of):
    """A group the owner punched is gone. Answering with the zero page over it is the one read a content hash
    would have to catch, and a peer pays a whole restore to catch it: the serve says the range is not there."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    serve = serve_of([d], str(tmp_path / "serve.log"))

    pack = os.path.basename(packs(d)[0])
    path = os.path.join(d, pack)
    size = os.path.getsize(path)
    assert size > (32 << 10), f"precondition: the pack is smaller than the punched range: {size}"

    hole_off = 8 << 10
    hole_len = 8 << 10
    punch(path, hole_off, hole_len)

    res = serve.get(f"/cache/v1/file/0/{pack}?off={hole_off}&len=4096")
    assert res.status_code == 410, \
        f"a punched group was answered with {res.status_code} and {len(res.content)} bytes: {res.content[:32]!r}"

    # the group before it is still served, whole and unchanged
    before = serve.get(f"/cache/v1/file/0/{pack}?off=0&len=4096")
    assert before.status_code == 200, f"a live group was refused: {before.status_code}"
    with open(path, "rb") as f:
        assert before.content == f.read(4096), "a live group was answered with the wrong bytes"


def test_a_record_reaped_mid_read_ends_the_read_instead_of_tearing_it(tmp_path, serve_of):
    """The writer reaps a record while a peer is reading it. The rest of the response is not stitched out of the
    file the name now holds (or out of nothing): the body ends short, and a short body is a miss on the reader."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    serve = serve_of([d], str(tmp_path / "serve.log"))

    name = f"l2p-{key_of(d)}-2-1111111111111111.spill"
    path = os.path.join(d, name)
    length = 48 << 20
    with open(path, "wb") as f:
        f.write(b"r" * length)
    assert name in listing(serve), f"precondition: {name} was not listed"

    # a reader that asks for all of it and takes its time: the socket holds a few megabytes, the serve the rest
    sock = socket.create_connection(("127.0.0.1", serve.port), timeout=30)
    sock.sendall(f"GET /cache/v1/file/0/{name}?off=0&len={length} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".encode())

    buf = b""
    while b"\r\n\r\n" not in buf:
        data = sock.recv(1 << 16)
        assert data, f"the serve closed before a header: {buf[:80]!r}"
        buf += data
    head, body = buf.split(b"\r\n\r\n", 1)
    assert b"200" in head.split(b"\r\n")[0], head[:80]

    os.unlink(path)          # what the reaper does, between two chunks of the body

    got = len(body)
    sock.settimeout(10)
    while got < length:
        try:
            data = sock.recv(1 << 20)
        except socket.timeout:
            break
        if not data:
            break
        got += len(data)
    sock.close()

    assert got < length, \
        (f"a reaped record was served to the end: {got} bytes of {length} were delivered, so a reader saw a whole "
         f"response for a file that was gone")


def test_the_sidecar_serves_the_record_while_the_model_server_is_stopped(tmp_path, sidecar_of):
    """The whole point: the model server is down and a peer still restores the conversation from this box."""
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "writer.log"))
    assert records(d), f"precondition: no record in {d}"

    side = sidecar_of([d], str(tmp_path / "sidecar.log"))
    assert any(n.endswith(".spill") for n in listing(side)), \
        f"the sidecar listed no record: {sorted(listing(side))}"

    cold = cold_reply(tmp_path, "cold", PROMPT)

    reader_sp = make_server(str(tmp_path / "mine"), str(tmp_path / "reader.log"),
                            ["--cache-tier-peer-url", side.base])
    reader_sp.start()
    try:
        got = complete(reader_sp, PROMPT)
    finally:
        reader_sp.stop()

    assert got["timings"]["cache_n"] > 0, \
        f"a peer could not restore from the sidecar with the writer stopped: {got['timings']}"
    assert got["content"] == cold["content"], "the restore from the sidecar answered something else"


def make_cold(tmp_path, name: str) -> ServerProcess:
    """a server with an empty cache directory: what the turn answers with nothing to reuse"""
    sp = make_server(str(tmp_path / name), str(tmp_path / f"{name}.log"))
    sp.cache_wt_tokens = None
    sp.cache_group_tokens = 0
    sp.start()
    return sp


def cold_reply(tmp_path, name: str, prompt: str) -> dict:
    sp = make_cold(tmp_path, name)
    try:
        return complete(sp, prompt)
    finally:
        sp.stop()


def test_a_peer_restores_from_the_sidecar_as_it_restores_from_the_server(tmp_path, sidecar_of):
    """The sidecar is a drop-in for the in-process endpoint: same cache_n, same reply, same first-token
    probabilities, on the same record."""
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "writer.log"))
    assert records(d), f"precondition: no record in {d}"

    # the reference: the owner serves its own records the way it did before there was a sidecar
    serve = ServerServe([d], str(tmp_path / "owner.log")).start()
    try:
        reader = make_server(str(tmp_path / "mine"), str(tmp_path / "from-server.log"),
                             ["--cache-tier-peer-url", serve.base])
        reader.start()
        try:
            from_server = complete(reader, PROMPT)
        finally:
            reader.stop()
    finally:
        serve.stop()

    side = sidecar_of([d], str(tmp_path / "sidecar.log"))
    reader = make_server(str(tmp_path / "mine2"), str(tmp_path / "from-sidecar.log"),
                         ["--cache-tier-peer-url", side.base])
    reader.start()
    try:
        from_sidecar = complete(reader, PROMPT)
    finally:
        reader.stop()

    assert from_server["timings"]["cache_n"] > 0, \
        f"precondition: nothing was restored from the in-process serve: {from_server['timings']}"
    assert from_sidecar["timings"]["cache_n"] == from_server["timings"]["cache_n"], \
        (f"the sidecar restored a different amount than the in-process serve: "
         f"{from_sidecar['timings']} against {from_server['timings']}")
    assert from_sidecar["content"] == from_server["content"], "the reply differs from the in-process serve's"
    assert first_token_probs(from_sidecar) == first_token_probs(from_server), \
        "the first-token probabilities differ from the in-process serve's"


def test_a_peer_forwards_its_record_through_the_sidecar(tmp_path, sidecar_of):
    """A reader that restored a conversation from here writes it here, and the only process that writes is the
    model server: the sidecar streams the forwarded body to it and returns its answer."""
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "writer.log"))
    n_before = max(int(os.path.basename(r).split("-")[-2]) for r in records(d))

    owner = ServerServe([d], str(tmp_path / "owner.log"), ingest=True).start()
    side = sidecar_of([d], str(tmp_path / "sidecar.log"), ["--forward", owner.base])
    try:
        reader = make_server(str(tmp_path / "mine"), str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", side.base, "--cache-tier-peer-forward"])
        reader.start()
        try:
            first = complete(reader, PROMPT)
            complete(reader, PROMPT + MORE, n_predict=8)

            # the writer thread forwards on its own schedule, and the server thread wakes it on its next touch of
            # the pool: a turn keeps it moving until the owner's record carries the new length
            deadline = time.time() + 25
            n_after = n_before
            prompt = PROMPT + MORE
            while time.time() < deadline:
                n_after = max(int(os.path.basename(r).split("-")[-2]) for r in records(d))
                if n_after > n_before:
                    break
                prompt += " And then he slept."
                complete(reader, prompt, n_predict=1)
                time.sleep(0.5)
        finally:
            reader.stop()
    finally:
        owner.stop()

    assert first["timings"]["cache_n"] > 0, f"precondition: nothing was restored from the sidecar: {first['timings']}"
    assert n_after > n_before, f"no forwarded record reached the owner through the sidecar: {records(d)}"
    assert "took a forwarded record" in owner.text(), \
        "the owner never took a record forwarded through the sidecar"


def test_a_forward_without_a_server_answers_a_refusal_and_writes_nothing(tmp_path, sidecar_of):
    """The model server is down, so a reader's forwarded record has nowhere to go. The sidecar refuses it and
    its directory is untouched: nothing is written, punched or renamed by the read-only serve."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    before = payload_files(d)

    side = sidecar_of([d], str(tmp_path / "sidecar.log"))
    res = requests.post(side.base + "/cache/v1/ingest", data=b"not a record", timeout=30)

    assert res.status_code == 503, f"a forward into a sidecar with no server behind it was answered {res.status_code}"
    assert payload_files(d) == before, f"the sidecar wrote into the directory: {sorted(payload_files(d))}"


def test_the_owner_now_header_names_the_advertised_address(tmp_path):
    """A box whose sidecar holds the peers' address keeps llama-server on loopback for the writes. What a router is
    told about a conversation this box took over is the address a peer reaches, not the loopback one."""
    d = str(tmp_path / "cache")
    write_record(d, str(tmp_path / "writer.log"))

    # a peer that serves reads and takes no forward: the reader's forward is refused, so it takes the conversation
    peer = ServerServe([d], str(tmp_path / "peer.log"), ingest=False).start()
    advertised = "http://10.99.13.1:18099"
    loopback = claim_port()
    reader = make_server(str(tmp_path / "mine"), str(tmp_path / "reader.log"), [
        "--cache-tier-peer-url", peer.base,
        "--cache-tier-peer-forward", "--cache-tier-peer-fallback",
        "--cache-tier-serve", f"127.0.0.1:{loopback}",
        "--cache-tier-serve-advertise", advertised,
    ])
    reader.start()
    try:
        first = complete(reader, PROMPT)
        assert first["timings"]["cache_n"] > 0, f"precondition: nothing was restored from the peer: {first['timings']}"

        deadline = time.time() + 25
        prompt = PROMPT + MORE
        now = None
        while time.time() < deadline:
            prompt += " And then he slept."
            res = reader.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": 1, "cache_prompt": True})
            assert res.status_code == 200, f"request failed: {res.body}"
            now = {k.lower(): v for k, v in res.headers.items()}.get("x-cache-owner-now")
            if now:
                break
            time.sleep(0.5)
    finally:
        reader.stop()
        peer.stop()
        release_port(loopback)

    assert now == advertised, \
        (f"the address a peer is told to reach this box on is {now!r}, not the advertised {advertised!r}: a router "
         f"sending the next turn there would be sent to the box's own loopback")


# [serve-pending] the write a peer cannot afford to miss: a record is written to <name>.tmp - the header, which
# names the record, its tokens and its row groups, first, then the row data - and renamed onto <name>. The .tmp is
# therefore the record's own metadata and its marker at once: a serve that sees it names the record and waits for
# it, so a peer read in the seconds a box is flushing gets the record instead of a miss.


def test_a_record_a_writer_said_it_is_writing_is_listed_and_waited_for(tmp_path, serve_of):
    """The record's own .tmp names it before it lands: the listing names it, so a peer indexes it and asks for it,
    and the ask waits for the rename instead of answering a miss."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    serve = serve_of([d], str(tmp_path / "serve.log"))

    name = f"l2p-{key_of(d)}-3-3333333333333333.spill"
    payload = b"a record that lands while a reader waits for it"
    head = payload[:8]                              # the metadata first, the row data after
    writing = os.path.join(d, name + ".tmp")
    with open(writing, "wb") as f:
        f.write(head)

    assert listing(serve).get(name) == 0, \
        f"a record being written was not listed: {sorted(listing(serve))}"
    assert name + ".tmp" not in listing(serve), f"the .tmp itself was listed: {sorted(listing(serve))}"

    def land_later() -> threading.Thread:
        def go() -> None:
            time.sleep(0.5)
            with open(writing, "ab") as f:
                f.write(payload[len(head):])
            os.replace(writing, os.path.join(d, name))

        t = threading.Thread(target=go)
        t.start()
        return t

    land = land_later()
    try:
        res = serve.get(f"/cache/v1/stat/0/{name}")
        assert res.status_code == 200, f"a read of a record being written did not wait for it: {res.status_code} {res.text}"
    finally:
        land.join()

    # the file route waits too: the reader that asks for the bytes is the one a shutdown flush must not fail
    os.unlink(os.path.join(d, name))
    with open(writing, "wb") as f:
        f.write(head)
    land = land_later()
    try:
        got = serve.get(f"/cache/v1/file/0/{name}?off=0&len={len(payload)}")
        assert got.status_code == 200, f"the file route did not wait for a record being written: {got.status_code}"
        assert got.content == payload, "the wait answered bytes that are not the record"
    finally:
        land.join()


def test_a_record_whose_rows_never_land_is_a_miss_after_the_window(tmp_path, sidecar_of):
    """A writer killed mid-write leaves its .tmp behind. The wait is bounded and a stale .tmp is not a promise
    forever: a peer is told the record is not there rather than held for it on every refresh."""
    d = str(tmp_path / "cache")
    os.makedirs(d, exist_ok=True)
    write_record(d, str(tmp_path / "writer.log"))
    side = sidecar_of([d], str(tmp_path / "sidecar.log"), ["--pending-wait-ms", "400"])

    name = f"l2p-{key_of(d)}-4-4444444444444444.spill"
    writing = os.path.join(d, name + ".tmp")
    with open(writing, "wb") as f:
        f.write(b"the header of a record whose rows never arrive")

    began = time.time()
    res = side.get(f"/cache/v1/stat/0/{name}")
    waited = time.time() - began
    assert res.status_code == 404, f"a record whose rows never landed was answered {res.status_code}"
    assert waited >= 0.3, f"the wait for a record being written was {waited:.2f} s, not the 0.4 s it was given"
    assert waited < 5.0, f"the wait was not bounded: {waited:.2f} s"

    # a .tmp from a writer that is long gone: the record is not on its way any more
    old = time.time() - 3600
    os.utime(writing, (old, old))
    assert name not in listing(side), f"a stale .tmp still named a record: {sorted(listing(side))}"
    began = time.time()
    assert side.get(f"/cache/v1/stat/0/{name}").status_code == 404, "a stale .tmp was answered"
    assert time.time() - began < 0.3, "a stale .tmp was waited on"


def test_a_peer_read_during_the_shutdown_flush_gets_the_record(tmp_path, sidecar_of):
    """SIGTERM with a conversation on the seat: the flush writes its record over the next fraction of a second, and a
    peer reading this box in that window must get it rather than re-prefill the whole conversation.

    The serve has to outlive the writer, so this is the sidecar: another llama-server over the same directory is a
    second writer, and its own reclaim punched the groups out from under the read."""
    d = str(tmp_path / "cache")
    writer = make_server(d, str(tmp_path / "writer.log"))
    writer.cache_wt_tokens = None                 # no write-through: the conversation lives on the seat
    # the record write stalls, so the flush's write is a window a peer can read across; it stays under the 300 ms a
    # peer fetch waits for a record that is still a .tmp, or the read would give the window up as a miss
    writer.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_L2_WRITE_STALL_MS": "200"}
    writer.start()
    try:
        complete(writer, PROMPT)
        serve = sidecar_of([d], str(tmp_path / "sidecar.log"))

        # what a restart is asked for: no record on disk for this conversation (the turn-end record is the same
        # record the flush writes, so removing it leaves the state where a conversation that has not been written
        # down is: on the seat). A hybrid's reply-end record reaches the tip, so it is exactly the record the flush
        # would adopt instead of writing one: it is waited for here and removed, which is what leaves the flush a
        # record of its own to write
        deadline = time.time() + 20
        while time.time() < deadline and not records(d):
            time.sleep(0.005)
        assert records(d), f"precondition: the turn-end record never landed: {sorted(os.listdir(d))}"

        for r in records(d):
            os.unlink(r)
        assert not records(d), f"precondition: a record is on disk: {records(d)}"

        reader = make_server(str(tmp_path / "mine"), str(tmp_path / "reader.log"),
                             ["--cache-tier-peer-url", serve.base])
        reader.start()
        try:
            time.sleep(2.2)   # the peer refresh is rate limited to the default 2000 ms

            # SIGTERM without waiting for it: the flush is the few seconds this test is racing, and stop() would
            # sit through all of it
            assert writer.process is not None
            writer.process.terminate()

            deadline = time.time() + 10
            pending = []
            while time.time() < deadline:
                pending = glob.glob(os.path.join(d, "l2p-*.spill.tmp"))
                if pending:
                    break
                time.sleep(0.005)
            assert pending, \
                ("the stopping server never said which record it was flushing: a peer reading in those seconds "
                 f"can only miss it. {sorted(os.listdir(d))}")
            assert not os.path.exists(pending[0][:-len(".tmp")]), \
                "the record had landed before the read: the window this test is about was not reached"

            got = complete(reader, PROMPT)
        finally:
            reader.stop()
    finally:
        writer.stop()

    assert got["timings"]["cache_n"] > 0, \
        (f"a peer read during the shutdown flush missed the record and re-prefilled: {got['timings']}. "
         f"The server said it was writing {[os.path.basename(p) for p in pending]}")


# [salvage] a record whose write was killed: the .tmp holds the header, the row groups it names are in the packs,
# and every group is content-hashed. The next start cuts the record back to the longest prefix of groups that
# verify (a hybrid model to the deepest checkpoint that verified) and writes that as a record of its own.


def longer_prompt(n: int = 6) -> str:
    return FOX * n


def test_a_record_whose_writer_was_killed_is_salvaged_to_the_prefix_that_verified(tmp_path):
    d = str(tmp_path / "cache")
    prompt = longer_prompt()
    groups = 8

    # a conversation with several row groups, written whole once: what the packs hold for the torn write below
    writer = make_server(d, str(tmp_path / "writer.log"))
    writer.cache_group_tokens = groups
    writer.cache_wt_tokens = None
    writer.start()
    try:
        reference = complete(writer, prompt)
    finally:
        writer.stop()

    recs = records(d)
    assert recs, f"precondition: no record in {d}"
    whole = recs[-1]
    bytes_whole = open(whole, "rb").read()
    depth = int(os.path.basename(whole).split("-")[-2])
    assert depth > 2 * groups, f"precondition: {depth} tokens is too short for more than one row group"

    # what a killed write leaves: the record's header and part of its body under the .tmp name, no record at all
    os.unlink(whole)
    torn = whole + ".tmp"
    with open(torn, "wb") as f:
        f.write(bytes_whole[: len(bytes_whole) // 3])

    # one group's bytes go bad: the salvage may only keep what verifies, so the cut lands before it
    pack = packs(d)[-1]
    size = os.path.getsize(pack)
    assert size > (2 * groups << 10), f"precondition: the pack is too small: {size}"
    punch(pack, size - 2048, 2048)   # the group the last write left at the end of the pack

    old = time.time() - 600          # a writer that has not touched its .tmp for this long is gone
    os.utime(torn, (old, old))

    # the next start: the torn record is cut back and written as a record of its own
    again = make_server(d, str(tmp_path / "restart.log"))
    again.cache_group_tokens = groups
    again.cache_wt_tokens = None
    again.start()
    try:
        got = complete(again, prompt)
        text = open(str(tmp_path / "restart.log"), errors="replace").read()
    finally:
        again.stop()

    assert "salvaged" in text, \
        ("the torn record was not salvaged at the next start:\n" +
         "\n".join([l for l in text.splitlines() if "L2:" in l][-6:]))
    assert not os.path.exists(torn), "the torn .tmp is still there after the salvage"
    assert got["timings"]["cache_n"] > 0, \
        f"the salvaged record was not restored from: {got['timings']}"
    assert got["timings"]["cache_n"] < depth + 4, \
        f"the turn claims the whole conversation came from a record whose groups do not all verify: {got['timings']}"
    assert got["content"] == reference["content"], \
        "a restore from the salvaged prefix answered something else than the cold prefill"
