#!/usr/bin/env python3
# ntaudit.py <srv log> <rows> [GB/s]: bandwidth audit of the last level-2 node-timing block of a darwin verify graph.
# Bytes per op come from the darwin GGUF shapes; routed experts are 10 per token, distinct experts per layer from
# DISTINCT (env, default min(10 * rows, 35) as measured at T5). Small ops are charged their activation bytes only.
import os, re, sys

MB = 1e6
Q8 = 34 / 32
F16, BF16, F32 = 2.0, 2.0, 4.0
Q4K, Q5K, Q51 = 144 / 256, 176 / 256, 24 / 32

def mat(n, k, bpw):
    return n * k * bpw

EXPERT_GU_Q4K = 2 * mat(640, 2560, Q4K)
EXPERT_GU_Q5K = 2 * mat(640, 2560, Q5K)
EXPERT_D_Q51 = mat(2560, 640, Q51)
EXPERT_D_Q8 = mat(2560, 640, Q8)
HC_GROUP = 2 * mat(10240, 320, Q8)
GDN_STATE = 48 * 128 * 128 * F32

def classify(tag, rows, distinct):
    m = re.match(r"(FUSED/)?MUL_MAT/(\w+)/r\d+/n(\d+)k(\d+)", tag)
    if m:
        ty, n, k = m.group(2), int(m.group(3)), int(m.group(4))
        bpw = {"q8_0": Q8, "f16": F16, "bf16": BF16, "f32": F32}[ty]
        names = {(10240, 2560): "dense qkv (GDN in-proj)", (6144, 2560): "dense attn_gate (GDN z)",
                 (2560, 6144): "dense ssm_out + attn_output", (12288, 2560): "dense QSA q",
                 (512, 2560): "QSA k/v, router f16, indexer q", (640, 2560): "shared expert gate+up",
                 (2560, 640): "shared expert down", (248320, 2560): "LM head", (96, 2560): "GDN beta/alpha f32",
                 (1, 2560): "shared expert gate f32", (128, 2560): "indexer k bf16"}
        nm = names.get((n, k), f"dense n{n}k{k}")
        if (n, k) == (512, 2560):
            nm = {"q8_0": "QSA k/v q8_0", "f16": "router f16", "bf16": "indexer q bf16"}[ty]
        b = mat(n, k, bpw) * (2 if (n, k) == (640, 2560) and m.group(1) else 1)
        return nm, b
    m = re.match(r"(FUSED/)?MUL_MAT_ID/(\w+)/t\d+", tag)
    if m:
        ty = m.group(2)
        if ty == "q4_K":
            return "routed gate+up q4_K", distinct * EXPERT_GU_Q4K
        if ty == "q5_K":
            return "routed gate+up q5_K", distinct * EXPERT_GU_Q5K
        if ty == "q5_1":
            return "routed down q5_1", distinct * EXPERT_D_Q51
        if ty == "q8_0":
            return "routed down q8_0", distinct * EXPERT_D_Q8
    if tag == "FUSED/UNARY/f32":
        return "HC fused read (+ ~49 small gates)", None
    if tag == "FUSED/RMS_NORM/f32":
        return "fused norms incl. GDN recurrence", None
    if tag.startswith("FLASH_ATTN_EXT"):
        return "QSA flash attention", None
    return "small ops (" + tag.split("/")[0] + ")", 0.0

def main():
    path, rows = sys.argv[1], int(sys.argv[2])
    bw = float(sys.argv[3]) if len(sys.argv) > 3 else 225.0
    distinct = int(os.environ.get("DISTINCT", min(10 * rows, 35)))
    blk = []
    for line in open(path, errors="replace"):
        if line.startswith("[node-timing"):
            blk = []
            continue
        m = re.match(r"\s+(\S.*?)\s+([\d.]+) ms\s+(\d+) x", line)
        if m:
            blk.append((m.group(1), float(m.group(2)), int(m.group(3))))
    head = next(c for t, ms, c in blk if re.match(r"MUL_MAT/q8_0/r\d+/n248320k2560", t))
    g = float(head)
    out = {}
    for tag, ms, c in blk:
        nm, b = classify(tag, rows, distinct)
        per = c / g
        o = out.setdefault(nm, [0.0, 0.0, 0.0, False])
        o[0] += ms / g
        o[1] += per
        if b is None:
            o[3] = True
        else:
            o[2] += b * per
    # unknown-bytes classes: HC groups read hc_down + hc_up (96 per graph), GDN reads and writes its state (36)
    if "HC fused read (+ ~49 small gates)" in out:
        out["HC fused read (+ ~49 small gates)"][2] = 96 * HC_GROUP
    if "fused norms incl. GDN recurrence" in out:
        out["fused norms incl. GDN recurrence"][2] = 36 * 2 * GDN_STATE
    tot_ms = sum(o[0] for o in out.values())
    tot_b = sum(o[2] for o in out.values())
    print(f"rows {rows}, graphs {g:.0f}, node-ms/graph {tot_ms:.2f}, bytes {tot_b / 1e9:.3f} GB, floor {tot_b / bw / 1e6:.2f} ms at {bw:.0f} GB/s, distinct experts {distinct}")
    print(f"| class | calls | ms | MB read | GB/s | floor ms | above floor ms |")
    print(f"| --- | --- | --- | --- | --- | --- | --- |")
    rows_out = []
    for nm, (ms, calls, b, _) in out.items():
        fl = b / bw / 1e6
        rows_out.append((ms - fl, nm, calls, ms, b, fl))
    for ex, nm, calls, ms, b, fl in sorted(rows_out, reverse=True):
        gbs = b / (ms * 1e6) if ms > 0 else 0
        print(f"| {nm} | {calls:.0f} | {ms:.3f} | {b / MB:.1f} | {gbs:.0f} | {fl:.3f} | {ex:.3f} |")

main()
