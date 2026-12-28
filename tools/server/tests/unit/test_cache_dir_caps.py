import glob
import os
import subprocess
import time

import requests

import pytest
from utils import *

# Per-device budgets for the disk tier: --cache-tier-dir DIR@MIB caps one device, DIR@ro takes it out of
# placement. A new record or pack goes to the device with the most room under its cap, a device over its cap
# evicts the oldest entries that hold bytes there, and a read-only device's records stay readable.

MODEL = os.environ.get("CACHE_TIER_MODEL") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".test-models", "qwen4exp-moe.gguf"))

GROUP_TOKENS = 32
WT_TOKENS = 32

FOX = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets. "
_WORDS = FOX.split()
# every window of each prompt differs from the others', so their groups are all new
PROMPTS = [" ".join(_WORDS[i % len(_WORDS):] + _WORDS[:i % len(_WORDS)]) + " " + FOX * 2 for i in range(14)]
MORE = [" ".join(_WORDS[i % len(_WORDS):] + _WORDS[:i % len(_WORDS)]) + " " + FOX + "Then it rains. " + FOX
        for i in range(6)]


def caps_server(slot_dir: str, dirs: list[str] | None, log: str) -> ServerProcess:
    if not os.path.exists(MODEL):
        pytest.skip(f"test model not available: {MODEL}")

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
    sp.slot_save_path = slot_dir
    sp.cache_dirs = dirs
    sp.cache_tier_disk_mib = 256
    sp.cache_wt_tokens = WT_TOKENS
    sp.cache_group_tokens = GROUP_TOKENS
    sp.log_path = log
    sp.env = {"CUDA_VISIBLE_DEVICES": "", "LLAMA_SERVER_L2_PACK_MAX_MIB": "1"}
    return sp


def snapshot(d: str) -> dict[str, tuple[int, int]]:
    out = {}
    for p in glob.glob(os.path.join(d, "*")):
        st = os.stat(p)
        out[os.path.basename(p)] = (st.st_size, st.st_blocks)
    return out


def used_bytes(d: str) -> int:
    return sum(blocks * 512 for _, blocks in snapshot(d).values())


def records(d: str) -> list[str]:
    return sorted(f for f in os.listdir(d) if f.startswith("l2p-") and f.endswith(".spill"))


def packs(d: str) -> list[str]:
    return sorted(f for f in os.listdir(d) if f.endswith(".pack"))


def log_lines(text: str, *needles: str) -> list[str]:
    return [line for line in text.splitlines() if any(needle in line for needle in needles)]


def complete(server: ServerProcess, prompt: str) -> dict:
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
    assert res.status_code == 200, res.body
    return res.body


def fill(slot_dir: str, dirs: list[str] | None, log: str, prompts: list[str]) -> dict[str, str]:
    server = caps_server(slot_dir, dirs, log)
    server.start()
    try:
        answers = {p: complete(server, p)["content"] for p in prompts}
        time.sleep(1.5)
    finally:
        server.stop()
    return answers


def test_read_only_first_dir_takes_no_writes_and_its_records_still_restore(tmp_path):
    """Two dirs, the first read-only and the second with the bigger cap: every new record and pack lands in the
    second, the first one's old records still restore, and no file in the first is created or grows. Without
    per-device caps the pool spreads new writes over both."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    first = fill(d0, None, str(tmp_path / "old.log"), PROMPTS[:4])
    assert records(d0) and packs(d0), f"precondition: the old directory holds nothing: {os.listdir(d0)}"
    before = snapshot(d0)

    log = str(tmp_path / "ro.log")
    server = caps_server(d0, [d0 + "@ro", d1 + "@256"], log)
    server.start()
    try:
        back = {p: complete(server, p) for p in PROMPTS[:4]}
        for p in PROMPTS[4:10]:
            complete(server, p)
        time.sleep(1.5)
    finally:
        server.stop()
    text = open(log).read()

    for p, body in back.items():
        assert body["timings"]["cache_n"] > 0, \
            f"a record of the read-only directory did not restore: {log_lines(text, 'L2:')[-6:]}"
        assert body["content"] == first[p], f"a restore from the read-only directory answers something else"

    after = snapshot(d0)
    created = sorted(set(after) - set(before))
    grown = sorted(n for n in after if n in before and (after[n][0] > before[n][0] or after[n][1] > before[n][1]))
    assert not created, f"new files in the read-only directory: {created}"
    assert not grown, f"files of the read-only directory grew: {[(n, before[n], after[n]) for n in grown]}"

    assert records(d1) and packs(d1), f"the writable directory took nothing: {os.listdir(d1)}"
    written = [l for l in log_lines(text, "wrote through") if ".spill" in l]
    assert written and all(d1 in l and d0 + "/" not in l for l in written), \
        f"a record went somewhere other than the writable directory: {written[-4:]}"
    assert not log_lines(text, "removing oldest spilled", "over its cap"), "nothing was over a cap"


def test_device_over_its_cap_evicts_its_own_entries_and_takes_no_new_writes(tmp_path):
    """A device that starts over its own cap evicts its oldest entries until it is under it, the other device
    loses nothing, and new records and packs go to the device with room."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    fill(d0, None, str(tmp_path / "old.log"), PROMPTS)
    full = used_bytes(d0)
    cap_mib = max(1, full // 2 // (1 << 20))
    assert full > (cap_mib << 20) + (256 << 10), f"precondition: {full} bytes in d0 do not exceed a {cap_mib} MiB cap"
    n_before = len(records(d0))

    log = str(tmp_path / "cap.log")
    server = caps_server(d0, [d0 + f"@{cap_mib}", d1 + "@256"], log)
    server.start()
    try:
        time.sleep(1.0)
        trimmed = used_bytes(d0)
        before_new = snapshot(d0)
        for p in MORE:
            complete(server, p)
        time.sleep(1.5)
    finally:
        server.stop()
    text = open(log).read()

    evicted = log_lines(text, "over its cap")
    assert evicted and all("device 1 " in l for l in evicted), f"device 1 did not evict under its cap: {evicted[-4:]}"
    # the figure the server keeps is payload plus files; on disk a file takes whole blocks
    assert trimmed <= (cap_mib << 20) + (256 << 10), f"device 1 holds {trimmed} bytes over a {cap_mib} MiB cap"
    assert len(records(d0)) < n_before, "device 1 kept every record over its cap"

    after = snapshot(d0)
    created = sorted(n for n in set(after) - set(before_new) if not n.startswith("lock-"))
    assert not created, f"a device at its cap took new files: {created}"
    assert records(d1) and packs(d1), f"the device with room took nothing: {os.listdir(d1)}"


def test_equal_caps_spread_records_and_packs_over_both_devices(tmp_path):
    """Two devices with the same cap: the most room alternates between them, so both take records and packs."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    log = str(tmp_path / "eq.log")
    fill(d0, [d0 + "@64", d1 + "@64"], log, PROMPTS)
    text = open(log).read()

    written = [l for l in log_lines(text, "wrote through") if ".spill" in l]
    assert any(d0 + "/" in l for l in written) and any(d1 + "/" in l for l in written), \
        f"records went to one device only: {written[-4:]}"
    new_packs = log_lines(text, "new pack")
    devices = {int(l.split("device ")[1].split(" of")[0]) for l in new_packs if "device " in l}
    assert devices == {1, 2}, f"new packs went to devices {devices}: {new_packs[-4:]}"
    assert not log_lines(text, "over its cap"), "nothing was over a cap"


def test_restart_with_both_dirs_indexes_both(tmp_path):
    """A restart over two capped directories indexes the records of both and restores each conversation."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    dirs = [d0 + "@64", d1 + "@64"]
    first = fill(d0, dirs, str(tmp_path / "write.log"), PROMPTS[:6])
    n0, n1 = len(records(d0)), len(records(d1))
    assert n0 and n1, f"precondition: the records are on one device: {n0} / {n1}"

    log = str(tmp_path / "restart.log")
    server = caps_server(d0, dirs, log)
    server.start()
    try:
        time.sleep(0.5)
        text = open(log).read()
        back = {p: complete(server, p) for p in PROMPTS[:6]}
    finally:
        server.stop()

    indexed = log_lines(text, "indexed")
    assert indexed and f"indexed {n0 + n1} cache entries" in indexed[-1], \
        f"the restart did not index the {n0} + {n1} records of both devices: {indexed[-2:]}"
    for p, body in back.items():
        assert body["timings"]["cache_n"] > 0, "a conversation of the pool was prefilled after the restart"
        assert body["content"] == first[p], "a restored conversation answers something else"


@pytest.mark.parametrize("dirs", [["{d0}@64", "{d1}"], ["{d0}@64", "{d1}@1T"], ["{d0}@ro", "{d1}@0"]])
def test_bad_caps_refuse_to_start(tmp_path, dirs):
    """A cap on one directory and none on another, a cap that is not MiB, and a pool with nowhere to write are
    refused at startup rather than guessed at."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    server = caps_server(d0, [d.format(d0=d0, d1=d1) for d in dirs], str(tmp_path / "bad.log"))
    with pytest.raises(Exception):
        server.start(timeout_seconds=30)
    server.stop()


def sidecar(dirs: list[str], log: str):
    """llama-cache-serve over the server's directories, in the server's order"""
    server_bin = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    path = os.environ.get("LLAMA_CACHE_SERVE_BIN_PATH") or os.path.join(os.path.dirname(server_bin), "llama-cache-serve")
    if not os.path.exists(path):
        pytest.skip(f"llama-cache-serve is not built: {path}")
    port = claim_port()
    args = [path]
    for d in dirs:
        args += ["--dir", d]
    proc = subprocess.Popen(args + ["--listen", f"127.0.0.1:{port}"], stdout=open(log, "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 20
    while time.time() < deadline and proc.poll() is None:
        try:
            if requests.get(base + "/cache/v1/dirs", timeout=2).status_code == 200:
                return proc, port, base
        except requests.RequestException:
            pass
        time.sleep(0.1)
    proc.kill()
    release_port(port)
    pytest.fail(f"llama-cache-serve did not come up: {open(log).read()[-500:]}")


def test_sidecar_serves_both_dirs_of_a_read_only_pool(tmp_path):
    """The production layout: an old record on the read-only directory and a new one on the capped directory.
    llama-cache-serve over both, in the server's order, lets a peer restore each of them."""
    d0, d1 = str(tmp_path / "d0"), str(tmp_path / "d1")
    os.makedirs(d0)
    os.makedirs(d1)

    old = fill(d0, None, str(tmp_path / "old.log"), PROMPTS[:1])
    new = fill(d0, [d0 + "@ro", d1 + "@64"], str(tmp_path / "new.log"), PROMPTS[1:2])
    assert records(d0) and records(d1), f"precondition: a record on each directory: {records(d0)} / {records(d1)}"

    proc, port, base = sidecar([d0, d1], str(tmp_path / "sidecar.log"))
    try:
        for i, (prompt, answer) in enumerate([(PROMPTS[0], old[PROMPTS[0]]), (PROMPTS[1], new[PROMPTS[1]])]):
            os.makedirs(tmp_path / f"reader{i}")
            reader = caps_server(str(tmp_path / f"reader{i}"), None, str(tmp_path / f"reader{i}.log"))
            reader.extra_args = ["--cache-tier-peer-url", base]
            reader.start()
            try:
                body = complete(reader, prompt)
            finally:
                reader.stop()
            assert body["timings"]["cache_n"] > 0, f"a peer could not restore record {i} through the sidecar"
            assert body["content"] == answer, f"record {i} restored through the sidecar answers something else"
    finally:
        proc.kill()
        proc.wait()
        release_port(port)
