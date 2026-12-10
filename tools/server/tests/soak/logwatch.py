#!/usr/bin/env python3
"""Reading the server's own log: line templates, byte-offset windows, the spin detector.

The invariants are read off the log the server writes (`--log-file`), not off this harness's
opinion: a violation is quoted from a line the server printed. Every line carries a stamp
`MM.SS.mmm.uuu` of the current lifetime, but the soak never uses it to place a line - it records
the log's byte size when a request goes out and when its reply lands, so a window is exactly the
bytes the server wrote between the two, whatever the clock did.
"""

import re

STAMP = re.compile(r"^(\d+)\.(\d\d)\.(\d\d\d)\.(\d\d\d) ([IWED]) (.*)$")

# the server's own pass heartbeat: at -lv 5 these fire once per queue pass and are not a spin.
# Measured on the soak binary (2026-12-10): `que start_loop`, `srv process_sing`, `srv post`,
# the graph input-tensor trace and the adapter lookup are all per-pass or per-graph lines.
PASS_RATE = (
    "que ",
    "srv  process_sing",
    "srv  process_new_",
    "srv  post:",
    "srv  start_loop",
    "srv  update_slots",
    "srv  get_availabl",
    "srv  launch_slot_",
    "srv  release:",
    "srv  cancel_tasks",
    "set_adapters_lora",
    "adapters_lora_are_same",
    "llama_graph",
    "CUDA graph key",
    "ggml_cuda",
    "graph_compute",
    "sched",
    "llama_context",
    "llama_kv_cache",
    "init:",
    "load:",
    "print_info",
    "common_init",
    "slot get_availabl",
    "slot launch_slot_",
    "slot release:",
    "slot prompt_clear",
    "slot print_timing",
    "srv  print_timing",
    "srv  receive_cmpl",
    "srv  send_partial",
    "srv  response_wri",
    "srv  handle_comp",
    "slot  handle_comp",
    "srv  tokenize",
    "srv  detokenize",
    "slot  process_toke",
)


def template(text: str) -> str:
    """A log line's template: its shape with the numbers, ids, pointers and paths taken out, so
    that the same message from different requests (or different conversations) is one template."""
    t = text
    t = re.sub(r"id\s+\d+ \| task\s+-?\d+ \| ", "", t)
    t = re.sub(r"0x[0-9a-f]+", "#", t)
    t = re.sub(r"/[^\s:'\",)]+", "/P", t)
    t = re.sub(r"[0-9a-f]{8,}", "#", t)
    t = re.sub(r"\b\d+(\.\d+)?\b", "#", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:160]


def is_pass_rate(tmpl: str) -> bool:
    return any(tmpl.startswith(p) for p in PASS_RATE)


class Line:
    __slots__ = ("off", "stamp", "level", "text", "tmpl")

    def __init__(self, off: int, stamp: float, level: str, text: str):
        self.off = off
        self.stamp = stamp
        self.level = level
        self.text = text
        self.tmpl = template(text)

    def __repr__(self) -> str:
        return f"{self.off} {self.level} {self.text[:120]}"


class LogFile:
    """One lifetime's log, indexed once at the end of the run for byte-offset windows."""

    def __init__(self, path: str):
        self.path = path
        self.lines: list[Line] = []
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            return
        self.size = len(data)
        off = 0
        for raw in data.split(b"\n"):
            n = len(raw) + 1
            text = raw.decode("utf-8", "replace")
            m = STAMP.match(text)
            if m:
                stamp = (int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000.0
                         + int(m.group(4)) / 1e6)
                self.lines.append(Line(off, stamp, m.group(5), m.group(6)))
            elif text.strip():
                self.lines.append(Line(off, -1.0, "?", text))
            off += n

    def window(self, off0: int, off1: int) -> list[Line]:
        return [ln for ln in self.lines if off0 <= ln.off < off1]

    def find(self, *needles: str, level: str | None = None) -> list[Line]:
        out = []
        for ln in self.lines:
            if level is not None and ln.level != level:
                continue
            if all(n in ln.text for n in needles):
                out.append(ln)
        return out

    def count(self, *needles: str) -> int:
        return len(self.find(*needles))

    def text(self) -> str:
        with open(self.path, errors="replace") as f:
            return f.read()

    def tail(self, n: int = 40) -> list[str]:
        return [ln.text for ln in self.lines[-n:]]


class SpinDetector:
    """A template that repeats faster than `max_rate` lines/s across a window of at least
    `min_seconds` is a spin: the server is doing the same work every pass for more than ten
    seconds. Production's spill spin printed 1.8M lines at ~22/s for hours (one conversation,
    already fully on disk, retried every pass); the same shape on a smaller model prints faster.

    The server's per-pass heartbeat is excluded by an explicit allowlist (`PASS_RATE`) so a fast
    pass rate is not mistaken for a spin - see the module docstring of logwatch.py."""

    def __init__(self, max_rate: float = 5.0, min_seconds: float = 10.0):
        self.max_rate = max_rate
        self.min_seconds = min_seconds
        self.spins: list[dict] = []

    def scan(self, lines: list[Line]) -> list[dict]:
        """lines in stamp order (one lifetime). Returns the spins found."""
        by_tmpl: dict[str, list[float]] = {}
        for ln in lines:
            if ln.stamp < 0 or is_pass_rate(ln.tmpl):
                continue
            by_tmpl.setdefault(ln.tmpl, []).append(ln.stamp)

        found = []
        for tmpl, stamps in by_tmpl.items():
            if len(stamps) < 2:
                continue
            stamps.sort()
            j = 0
            for i, t in enumerate(stamps):
                # keep the window [stamps[j], t] under min_seconds while it is too long
                while t - stamps[j] > self.min_seconds:
                    j += 1
                span = t - stamps[j]
                n = i - j + 1
                if span >= self.min_seconds * 0.9 and n / max(span, 1e-9) > self.max_rate:
                    found.append({"template": tmpl, "lines": n, "seconds": span,
                                  "rate": n / max(span, 1e-9),
                                  "first": stamps[j], "last": t})
                    break
        self.spins.extend(found)
        return found

    def watch(self, log: LogFile) -> list[dict]:
        return self.scan(log.lines)
