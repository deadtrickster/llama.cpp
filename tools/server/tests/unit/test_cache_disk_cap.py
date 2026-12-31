import os
import random
import shutil
import socket
import subprocess
import tempfile
import time
import json
import urllib.request

# --cache-tier-disk-mib bounds the whole directory: records, packs, journals, and files of other keys. A stale key of this
# model is removed; a fresh one and another model's files stay but are charged. Stdlib only, so it runs on a box
# without the test venv: python3 test_cache_disk_cap.py

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
SERVER = os.environ.get("LLAMA_SERVER_BIN") or os.environ.get("LLAMA_SERVER_BIN_PATH") or os.path.join(ROOT, "build", "bin", "llama-server")
MODEL = os.environ.get("CACHE_CAP_MODEL") or os.path.join(ROOT, ".test-models", "stories15M_MOE-F16.gguf")

CAP_MIB = 16
TAG = "capt"
MIB = 1 << 20


def dir_bytes(d: str) -> int:
    return sum(os.stat(os.path.join(d, n)).st_blocks * 512 for n in os.listdir(d)
               if os.path.isfile(os.path.join(d, n)))


def plant(d: str, name: str, mib: int, age_s: int) -> str:
    path = os.path.join(d, name)
    with open(path, "wb") as f:
        f.write(os.urandom(mib * MIB))
    t = time.time() - age_s
    os.utime(path, (t, t))
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, prompt: str) -> None:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", method="POST",
                                 data=json.dumps({"prompt": prompt, "n_predict": 2, "cache_prompt": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 200


def wait_ready(port: int, proc: subprocess.Popen, log: str) -> None:
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError("server exited:\n" + open(log).read()[-4000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError("server did not start")


def test_cache_dir_stays_under_cap():
    if not os.path.exists(MODEL):
        try:
            import pytest
            pytest.skip(f"model not available: {MODEL}")
        except ImportError:
            raise SystemExit(f"model not available: {MODEL}")

    d = tempfile.mkdtemp(prefix="cache-cap-")
    log = os.path.join(d, "..", os.path.basename(d) + ".log")
    try:
        stale = [plant(d, f"l2p-{TAG}-{'a' * 16}-100-{'b' * 16}.spill", 2, 7200),
                 plant(d, f"pkp-{TAG}-{'a' * 16}-000001.pack", 3, 7200),
                 plant(d, f"pkp-{TAG}-{'a' * 16}-000001.log", 0, 7200)]
        fresh = plant(d, f"pkc-{TAG}-{'c' * 16}-000001.pack", 2, 0)
        other = plant(d, f"l2p-othermodel-{'d' * 16}-50-{'e' * 16}.spill", 3, 7200)

        port = free_port()
        args = [SERVER, "-m", MODEL, "--alias", TAG, "--port", str(port), "--host", "127.0.0.1",
                "-ngl", "0", "-t", "2", "-np", "1", "-c", "256", "-b", "32", "-ub", "32",
                "--cache-ram", "1", "--slot-save-path", d + "/", "--cache-tier-disk-mib", str(CAP_MIB),
                "--cache-tier-group-tokens", "32", "--cache-tier-wt-tokens", "32"]
        with open(log, "w") as lf:
            proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
                                         "LLAMA_ARG_CACHE_TIER_TRIM_RECENT_MIN": "0",
                                         "LLAMA_ARG_CACHE_TIER_TRIM_MIB_PER_MIN": "0"})
        try:
            wait_ready(port, proc, log)
            rng = random.Random(7)
            words = "fox owl boat river stone barn tide light sky roof dog sun bank grey red flat".split()
            peak = 0
            for i in range(60):
                post(port, f"Story {i}: " + " ".join(rng.choice(words) for _ in range(150)))
                peak = max(peak, dir_bytes(d))
            time.sleep(2)
            post(port, "Story end: the fox")
            time.sleep(2)
            final = dir_bytes(d)
        finally:
            proc.terminate()
            proc.wait(timeout=60)

        text = open(log).read()
        print(f"final {final / MIB:.1f} MiB, peak {peak / MIB:.1f} MiB, cap {CAP_MIB} MiB")
        assert "this model under another key" in text, text[-3000:]
        assert all(not os.path.exists(p) for p in stale), "stale key not reaped"
        assert os.path.exists(fresh) and os.path.exists(other), "a live or foreign file was removed"
        # the cap is enforced after each write lands, so a record may overshoot it until the next trim
        assert final <= CAP_MIB * MIB, f"directory {final / MIB:.1f} MiB over the {CAP_MIB} MiB cap"
        assert "disk limit reached" in text, "the cap never bound: too few prompts to test it"
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_cache_dir_stays_under_cap()
    print("ok")
