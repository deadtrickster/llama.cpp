#!/usr/bin/env python3
"""Lifecycle of one llama-server under soak: spawn, health, RSS, log file, SIGTERM.

Nothing here asserts anything. It starts a server on a port of the soak block, answers the
questions the invariants ask about the process (is it alive, what is its anon RSS, did it write
a line), and stops it the way production stops one.
"""

import os
import signal
import socket
import subprocess
import time

import requests

# the soak's own port block; never 8180/8181/8083 (darwin) and never the pytest blocks
PORT_LO = 19100
PORT_HI = 19199


def free_port() -> int:
    for port in range(PORT_LO, PORT_HI + 1):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            continue
        finally:
            s.close()
        return port
    raise RuntimeError(f"no free port in {PORT_LO}..{PORT_HI}")


class Server:
    """One server lifetime. A restart is a new Server on the same cache dir."""

    def __init__(self, binary: str, model: str, argv_extra: list, workdir: str, name: str,
                 device: str = "2", env: dict | None = None):
        self.binary = os.path.abspath(binary)
        self.model = model
        self.workdir = workdir
        self.name = name
        self.device = device
        self.log_path = os.path.join(workdir, f"{name}.log")
        self.out_path = os.path.join(workdir, f"{name}.out")
        self.port = free_port()
        self.argv = [self.binary, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
                     "--log-file", self.log_path] + [str(a) for a in argv_extra]
        self.proc: subprocess.Popen | None = None
        self.t_start = 0.0
        self.health: list[tuple[float, int | None]] = []   # (elapsed seconds, http status or None)
        self.exit_code: int | None = None
        self.startup_seconds = 0.0
        self.t_stop = 0.0
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, **(env or {})}

    # --- lifecycle ---------------------------------------------------------

    def start(self, timeout: float = 300) -> None:
        if os.path.exists(self.log_path):
            os.remove(self.log_path)
        self.health = []
        t0 = time.time()
        self.proc = subprocess.Popen(self.argv, stdout=open(self.out_path, "wb"),
                                     stderr=subprocess.STDOUT, start_new_session=True, env=self.env)
        self.t_start = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                self.exit_code = self.proc.returncode
                raise RuntimeError(f"{self.name} exited {self.proc.returncode} before /health: "
                                   f"{self.tail_out(3000)}")
            try:
                r = requests.get(self.url("/health"), timeout=1)
                self.health.append((time.time() - self.t_start, r.status_code))
                if r.status_code == 200:
                    self.startup_seconds = time.time() - t0
                    self.health = []   # the probes before the server was up are not the run's health
                    return
            except Exception:
                self.health.append((time.time() - self.t_start, None))
            time.sleep(0.15)
        raise RuntimeError(f"{self.name} never answered /health in {timeout}s: {self.tail_out(3000)}")

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def poll_health(self) -> int | None:
        try:
            r = requests.get(self.url("/health"), timeout=2)
            code = r.status_code
        except Exception:
            code = None
        self.health.append((time.time() - self.t_start, code))
        return code

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, timeout: float = 90) -> int | None:
        """SIGTERM, and wait: production's stop is a SIGTERM with a graceful flush."""
        if self.proc is None or self.proc.poll() is not None:
            self.exit_code = None if self.proc is None else self.proc.returncode
            return self.exit_code
        self.t_stop = time.time()
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)
            self.exit_code = self.proc.returncode
            return self.exit_code
        self.exit_code = self.proc.returncode
        return self.exit_code

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
            self.proc.wait(timeout=30)

    # --- what the invariants ask ------------------------------------------

    def rss_mib(self) -> tuple[float, float] | None:
        """(VmRSS, RssAnon) in MiB, read from the process itself."""
        if self.proc is None:
            return None
        try:
            with open(f"/proc/{self.proc.pid}/status") as f:
                rss = anon = None
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = float(line.split()[1]) / 1024.0
                    elif line.startswith("RssAnon:"):
                        anon = float(line.split()[1]) / 1024.0
                if rss is None:
                    return None
                return rss, anon if anon is not None else 0.0
        except (FileNotFoundError, ProcessLookupError):
            return None

    def log_size(self) -> int:
        try:
            return os.path.getsize(self.log_path)
        except FileNotFoundError:
            return 0

    def read_log(self) -> str:
        try:
            with open(self.log_path, errors="replace") as f:
                return f.read()
        except FileNotFoundError:
            return ""

    def tail_out(self, n: int = 2000) -> str:
        try:
            with open(self.out_path, errors="replace") as f:
                return f.read()[-n:]
        except FileNotFoundError:
            return ""

    # --- cache dir ---------------------------------------------------------

    @staticmethod
    def cache_dir(workdir: str) -> str:
        d = os.path.join(workdir, "cache")
        os.makedirs(d, exist_ok=True)
        return d
