#!/usr/bin/env python3
# Self-test for dspark-prune-experts.py on a synthetic two-layer MoE GGUF (numpy + the repo's gguf-py).
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "gguf-py"))
import gguf  # noqa: E402

N_EXPERT, N_EMBD, N_FF, KEEP = 64, 32, 8, 5


def make(path):
    w = gguf.GGUFWriter(str(path), "dflash")
    w.add_uint32("dflash.expert_count", N_EXPERT)
    w.add_uint32("dflash.expert_used_count", 2)
    rng = np.random.default_rng(0)
    w.add_tensor("token_embd.weight", rng.standard_normal((16, N_EMBD), dtype=np.float32))
    for il in range(2):
        for name, shape in (("ffn_gate_exps", (N_EXPERT, N_FF, N_EMBD)), ("ffn_up_exps", (N_EXPERT, N_FF, N_EMBD)),
                            ("ffn_down_exps", (N_EXPERT, N_EMBD, N_FF)), ("ffn_gate_inp", (N_EXPERT, N_EMBD))):
            w.add_tensor(f"blk.{il}.{name}.weight", rng.standard_normal(shape, dtype=np.float32))
        w.add_tensor(f"blk.{il}.exp_probs_b.bias", rng.standard_normal(N_EXPERT, dtype=np.float32))
        w.add_tensor(f"blk.{il}.ffn_norm.weight", rng.standard_normal(N_EMBD, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(*args):
    return subprocess.run([sys.executable, str(here / "dspark-prune-experts.py"), *args],
                          capture_output=True, text=True, check=True).stderr


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src, out, mask, counts = d / "in.gguf", d / "out.gguf", d / "mask.gguf", d / "counts.txt"
        make(src)
        rng = np.random.default_rng(1)
        hot = {il: sorted(rng.choice(N_EXPERT, KEEP, replace=False).tolist()) for il in range(2)}
        counts.write_text("".join(f"{il} {e} {100 - i}\n" for il in hot for i, e in enumerate(hot[il])))
        run("prune", "--in", str(src), "--out", str(out), "--keep", str(KEEP), "--counts", str(counts))
        run("verify", "--in", str(src), "--out", str(out))
        run("mask", "--in", str(src), "--out", str(mask), "--keep", str(KEEP), "--counts", str(counts))

        a = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(src)).tensors}
        b = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(out)).tensors}
        m = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(str(mask)).tensors}
        assert gguf.GGUFReader(str(out)).fields["dflash.expert_count"].contents() == KEEP
        for name, t in a.items():
            if name.startswith("blk.") and t.shape[0] == N_EXPERT and t.ndim >= 1 and "norm" not in name:
                il = int(name.split(".")[1])
                assert np.array_equal(b[name], t[hot[il]]), name
            else:
                assert np.array_equal(b[name], t), name

        # the pruned router picks the same experts with the same weights as the masked full router
        for il in range(2):
            x = rng.standard_normal((100, N_EMBD), dtype=np.float32)
            for W, bias, ids in ((m[f"blk.{il}.ffn_gate_inp.weight"], m[f"blk.{il}.exp_probs_b.bias"], np.arange(N_EXPERT)),
                                 (b[f"blk.{il}.ffn_gate_inp.weight"], b[f"blk.{il}.exp_probs_b.bias"], np.array(hot[il]))):
                p = np.sqrt(np.log1p(np.exp(x @ W.T)))
                sel = np.argsort(-(p + bias), axis=1, kind="stable")[:, :2]
                wsel = np.take_along_axis(p, sel, 1)
                res = (ids[sel], wsel / wsel.sum(1, keepdims=True))
                if W.shape[0] == N_EXPERT:
                    ref = res
            # ids must match exactly; weights to rounding (BLAS blocks a 64- and a 5-column product differently)
            assert np.array_equal(ref[0], res[0]) and np.allclose(ref[1], res[1], rtol=0, atol=1e-6), il
    print("ok")


if __name__ == "__main__":
    main()
