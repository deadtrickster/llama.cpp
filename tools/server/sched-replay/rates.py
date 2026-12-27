"""Rate tables from trace samples: aggregate prefill tok/s by (decoders, depth bin), per-stream decode tok/s by
(decoders, prefill pending), restore GB/s. Each bucket keeps its empirical ratio distribution so the simulator draws
noise from what was measured instead of using the mean alone."""

import bisect
import random

DEPTH_BINS = [0, 65536, 131072, 196608, 262144, 327680, 393216, 458752]


def pct(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[i]


def depth_bin(d):
    return max(0, bisect.bisect_right(DEPTH_BINS, d) - 1)


class Bucket:
    __slots__ = ("tok", "ms", "ratios", "n", "ws", "wts")

    def __init__(self):
        self.tok = 0.0
        self.ms = 0.0
        self.ratios = []
        self.n = 0
        self.ws = []
        self.wts = []

    def add(self, tok, ms):
        self.tok += tok
        self.ms += ms
        self.n += 1
        self.ws.append((tok, ms))

    def refresh(self):
        # window rates relative to the bucket's, weighted by window length and normalised to mean 1, so a draw per
        # window of simulated time reproduces the bucket's time-weighted rate
        r = self.rate
        # clipped to [0.5, 2]: a window with no tokens is a wait the model already has (restore, queue), not noise
        rs = [min(2.0, max(0.5, (t / (m / 1000.0)) / r)) if r > 0 and m > 0 else 1.0 for t, m in self.ws]
        wts = [m for _, m in self.ws]
        tw = sum(wts)
        mean = sum(x * w for x, w in zip(rs, wts)) / tw if tw > 0 else 1.0
        self.ratios = [x / mean for x in rs] if mean > 0 else [1.0]
        self.wts = wts

    def draw(self, rng):
        return rng.choices(self.ratios, weights=self.wts)[0] if self.ratios else 1.0

    @property
    def rate(self):
        return self.tok / (self.ms / 1000.0) if self.ms > 0 else 0.0


class Rates:
    """rate lookups with neighbour fallback; `draw` multiplies by a sampled empirical noise factor"""

    def __init__(self, rng_seed=1, base=None):
        self.base = base  # a Rates fitted on more traces of the same box: used where this trace's bucket is thin
        self.pf = {}  # (k, dbin) -> Bucket of prompt tokens over wall ms while a prefill is pending
        self.dec = {}  # (k, pending) -> Bucket of tokens per stream over wall ms
        self.restore_bps = 2.2e9
        self.rng = random.Random(rng_seed)
        self.window_ms = 2000.0

    @staticmethod
    def _windows(samples, keyf, window_ms):
        """sum consecutive samples of one key into windows of ~window_ms: noise at the scale a job sees"""
        out = {}
        acc = {}
        for s in samples:
            k, tok, ms = keyf(s)
            a = acc.setdefault(k, [0.0, 0.0])
            a[0] += tok
            a[1] += ms
            if a[1] >= window_ms:
                out.setdefault(k, []).append((a[0], a[1]))
                acc[k] = [0.0, 0.0]
        for k, a in acc.items():
            if a[1] > 0:
                out.setdefault(k, []).append((a[0], a[1]))
        return out

    def fit(self, tr):
        if tr.kind == "ds":
            wpf = self._windows(tr.pf_samples, lambda s: ((min(s[0], 3), depth_bin(s[1])), s[2], s[3]), self.window_ms)
            wdec = self._windows(tr.dec_samples, lambda s: ((min(s[0], 4), s[1]), s[3], s[4]), self.window_ms)
        else:
            # darwin: one sample per prompt chunk and per 3 s decode window, from the journal
            wpf = {}
            for k, d, tok, ms in tr.pf_samples:
                wpf.setdefault((min(3, k), depth_bin(d)), []).append((tok, ms))
            wdec = {}
            for k, _, _, tok, ms in tr.dec_samples:
                wdec.setdefault((min(4, max(1, k)), 0), []).append((tok, ms))
        for key, ws in wpf.items():
            b = self.pf.setdefault(key, Bucket())
            for tok, ms in ws:
                b.add(tok, ms)
        for key, ws in wdec.items():
            b = self.dec.setdefault(key, Bucket())
            for tok, ms in ws:
                b.add(tok, ms)
        for key in wpf:
            self.pf[key].refresh()
        for key in wdec:
            self.dec[key].refresh()
        if tr.restore_samples:
            tb = sum(b for b, _ in tr.restore_samples)
            ts = sum(s for _, s in tr.restore_samples)
            if ts > 0:
                self.restore_bps = tb / ts
        return self

    def _lookup(self, table, key, nmin=5):
        b = table.get(key)
        if b and b.n >= nmin and b.rate > 0:
            return b
        if self.base is not None:
            bt = self.base.pf if table is self.pf else self.base.dec
            b2 = bt.get(key)
            if b2 and b2.n >= nmin and b2.rate > 0:
                return b2
        # nearest bucket by key distance, same first coordinate preferred
        best, bd = None, 1e18
        for k2, b2 in table.items():
            if b2.n < nmin or b2.rate <= 0:
                continue
            dist = abs(k2[0] - key[0]) * 4 + abs(k2[1] - key[1])
            if dist < bd:
                best, bd = b2, dist
        return best

    def prefill_tps(self, k, depth, noise=False):
        b = self._lookup(self.pf, (min(k, 3), depth_bin(depth)), nmin=10)
        if b is None:
            return 1000.0
        r = b.rate
        if noise and b.ratios:
            r *= b.draw(self.rng)
        return max(r, 1.0)

    def decode_tps(self, k, pending, noise=False):
        b = self._lookup(self.dec, (min(max(k, 1), 4), 1 if pending else 0), nmin=3)
        if b is None:
            b = self._lookup(self.dec, (min(max(k, 1), 4), 0), nmin=1)
        if b is None:
            return 10.0
        r = b.rate
        if noise and b.ratios:
            r *= b.draw(self.rng)
        return max(r, 0.5)

    def table(self):
        rows = []
        for (k, db), b in sorted(self.pf.items()):
            rows.append(("prefill", k, DEPTH_BINS[db] // 1024, b.n, round(b.rate, 1)))
        for (k, p), b in sorted(self.dec.items()):
            rows.append(("decode/stream", k, p, b.n, round(b.rate, 2)))
        return rows
