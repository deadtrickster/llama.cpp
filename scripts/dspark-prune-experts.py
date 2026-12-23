#!/usr/bin/env python3
# Keep the most routed experts of each DSpark/DFlash drafter MoE layer (Basalt 1a01349f1, MIT, --draft-experts).
# The router then picks among the kept ones only: the same as the full drafter with the others' exp_probs_b at
# -inf, which `mask` writes for an exactness check. The target is untouched, so verified output does not change.
#
#   dspark-prune-experts.py prune|mask --in DRAFT.gguf --out OUT.gguf --keep 32 (--profile F.prof | --counts F.txt)
#   dspark-prune-experts.py verify --in DRAFT.gguf --out PRUNED.gguf
#
# --profile is Basalt's format (5 u32: version, n_layer, n_expert, slots, n_ranked; then n_ranked u16 pairs
# layer, expert, most routed first). --counts is text lines "layer expert count".
import argparse
import hashlib
import os
import re
import struct
import sys

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
          F32: "<f", BOOL: "<B", U64: "<Q", I64: "<q", F64: "<d"}
T_F32 = 0
EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.(ffn_(gate|up|down|gate_up)_exps|ffn_gate_inp|exp_probs_b)\.(weight|bias|scale)$")


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def rd_kv(f):
    key = rd_str(f).decode("utf-8")
    ty = struct.unpack("<I", f.read(4))[0]
    if ty == ARRAY:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STRING:
            return key, ty, et, [rd_str(f) for _ in range(n)]
        fmt = SCALAR[et]
        data = f.read(n * struct.calcsize(fmt))
        return key, ty, et, list(struct.unpack(f"<{n}{fmt[1]}", data)) if n else []
    if ty == STRING:
        return key, ty, None, rd_str(f)
    return key, ty, None, struct.unpack(SCALAR[ty], f.read(struct.calcsize(SCALAR[ty])))[0]


def wr_str(out, b):
    out.write(struct.pack("<Q", len(b)))
    out.write(b)


def wr_kv(out, key, ty, et, val):
    wr_str(out, key.encode("utf-8"))
    out.write(struct.pack("<I", ty))
    if ty == ARRAY:
        out.write(struct.pack("<IQ", et, len(val)))
        if et == STRING:
            for s in val:
                wr_str(out, s)
        elif val:
            out.write(struct.pack(f"<{len(val)}{SCALAR[et][1]}", *val))
    elif ty == STRING:
        wr_str(out, val)
    else:
        out.write(struct.pack(SCALAR[ty], val))


def read_header(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kv = [rd_kv(f) for _ in range(n_kv)]
        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ty, off = struct.unpack("<IQ", f.read(12))
            tensors.append([name, dims, ty, off])
        end = f.tell()
    align = next((v for k, _, _, v in kv if k == "general.alignment"), 32)
    data = (end + align - 1) // align * align
    # a tensor's span runs to the next tensor's offset, alignment padding included
    size = os.path.getsize(path)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    for j, i in enumerate(order):
        nxt = tensors[order[j + 1]][3] if j + 1 < len(order) else size - data
        tensors[i].append(nxt - tensors[i][3])
    return ver, kv, tensors, data, align


def arch_key(kv, suffix):
    arch = next(v for k, _, _, v in kv if k == "general.architecture").decode()
    return f"{arch}.{suffix}"


def kv_value(kv, key):
    return next((v for k, _, _, v in kv if k == key), None)


def load_ranking(args, n_layer, n_expert):
    ranked = []
    if args.profile:
        with open(args.profile, "rb") as f:
            raw = f.read()
        _, nl, ne, _, n = struct.unpack("<5I", raw[:20])
        if (nl, ne) != (n_layer, n_expert):
            sys.exit(f"{args.profile} is {nl}x{ne}, the drafter is {n_layer}x{n_expert}")
        pairs = struct.unpack(f"<{2 * n}H", raw[20:20 + 4 * n])
        ranked = list(zip(pairs[0::2], pairs[1::2]))
    else:
        counts = []
        with open(args.counts) as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    il, e, c = line.split()[:3]
                    counts.append((-float(c), int(il), int(e)))
        ranked = [(il, e) for _, il, e in sorted(counts)]
    kept = [[] for _ in range(n_layer)]
    for il, e in ranked:
        if 0 <= il < n_layer and 0 <= e < n_expert and len(kept[il]) < args.keep and e not in kept[il]:
            kept[il].append(e)
    for il in range(n_layer):
        # a layer the ranking does not fill keeps its lowest ids, as Basalt does
        for e in range(n_expert):
            if len(kept[il]) >= args.keep:
                break
            if e not in kept[il]:
                kept[il].append(e)
        kept[il].sort()
    return kept


def expert_tensors(tensors, n_expert):
    out = {}
    for t in tensors:
        m = EXPERT_TENSOR.match(t[0])
        if m and t[1][-1] == n_expert:
            out[t[0]] = int(m.group(1))
        elif "exps" in t[0] or "gate_inp" in t[0]:
            sys.exit(f"{t[0]} {t[1]}: an expert tensor this script does not know how to slice")
    return out


def expert_stride(name, span, n_expert, align):
    # span holds the tensor plus < align bytes of padding; with n_expert >= align one size fits
    if n_expert < align or span % n_expert >= align:
        sys.exit(f"{name}: cannot split {span} bytes into {n_expert} experts")
    return span // n_expert


def write(args, kept, mask_only):
    ver, kv, tensors, data, align = read_header(args.inp)
    n_expert = kv_value(kv, arch_key(kv, "expert_count"))
    per_layer = expert_tensors(tensors, n_expert)
    keep = len(kept[0])
    if not mask_only:
        kv = [(k, t, e, keep if k == arch_key(kv, "expert_count") else v) for k, t, e, v in kv]

    def layout(t):
        name, dims, _, _, span = t
        if name not in per_layer or mask_only:
            return dims, span
        return dims[:-1] + [keep], keep * expert_stride(name, span, n_expert, align)

    def payload(src, t):
        name, dims, ty, off, span = t
        src.seek(data + off)
        if name not in per_layer:
            return src.read(span)
        layer = per_layer[name]
        if mask_only:
            if not name.endswith("exp_probs_b.bias") or ty != T_F32:
                return src.read(span)
            vals = list(struct.unpack(f"<{n_expert}f", src.read(4 * n_expert)))
            for e in range(n_expert):
                if e not in kept[layer]:
                    vals[e] = float("-inf")
            return struct.pack(f"<{n_expert}f", *vals) + src.read(span - 4 * n_expert)
        # the expert index is the outermost dim, so each expert is one contiguous byte range
        stride = expert_stride(name, span, n_expert, align)
        parts = []
        for e in kept[layer]:
            src.seek(data + off + e * stride)
            parts.append(src.read(stride))
        return b"".join(parts)

    shapes = [layout(t) for t in tensors]
    with open(args.inp, "rb") as src, open(args.out, "wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<IQQ", ver, len(tensors), len(kv)))
        for k, t, e, v in kv:
            wr_kv(out, k, t, e, v)
        off = 0
        for t, (dims, size) in zip(tensors, shapes):
            wr_str(out, t[0].encode())
            out.write(struct.pack("<I", len(dims)))
            out.write(struct.pack(f"<{len(dims)}Q", *dims))
            out.write(struct.pack("<IQ", t[2], off))
            off += (size + align - 1) // align * align
        out.write(b"\0" * ((-out.tell()) % align))
        for t, (_, size) in zip(tensors, shapes):
            body = payload(src, t)
            assert len(body) == size, t[0]
            out.write(body)
            out.write(b"\0" * ((-len(body)) % align))
    saved = sum(t[4] for t in tensors) - off
    print(f"{args.out}: {keep} of {n_expert} experts per layer, {saved / 2**30:.2f} GiB smaller", file=sys.stderr)
    for il, ks in enumerate(kept):
        print(f"  layer {il}: {' '.join(map(str, ks))}", file=sys.stderr)


def verify(args):
    _, kv_a, ta, da, align = read_header(args.inp)
    _, kv_b, tb, db, _ = read_header(args.out)
    n_expert = kv_value(kv_a, arch_key(kv_a, "expert_count"))
    keep = kv_value(kv_b, arch_key(kv_b, "expert_count"))
    per_layer = expert_tensors(ta, n_expert)
    if [t[0] for t in ta] != [t[0] for t in tb]:
        sys.exit("tensor lists differ")
    ka = {k: v for k, _, _, v in kv_a if k != arch_key(kv_a, "expert_count")}
    kb = {k: v for k, _, _, v in kv_b if k != arch_key(kv_b, "expert_count")}
    if ka != kb:
        sys.exit("metadata other than expert_count differs")
    gate = {}
    with open(args.inp, "rb") as fa, open(args.out, "rb") as fb:
        for a, b in zip(ta, tb):
            fa.seek(da + a[3])
            fb.seek(db + b[3])
            if a[0] not in per_layer:
                if a[1] != b[1] or fa.read(a[4]).rstrip(b"\0") != fb.read(b[4]).rstrip(b"\0"):
                    sys.exit(f"{a[0]}: changed")
                continue
            if b[1] != a[1][:-1] + [keep]:
                sys.exit(f"{a[0]}: dims {b[1]}")
            wa, wb = fa.read(a[4]), fb.read(b[4])
            sa = sb = expert_stride(a[0], a[4], n_expert, align)
            rows_a = {hashlib.sha1(wa[e * sa:(e + 1) * sa]).digest(): e for e in range(n_expert)}
            idx = []
            for j in range(keep):
                h = hashlib.sha1(wb[j * sb:(j + 1) * sb]).digest()
                if h not in rows_a:
                    sys.exit(f"{a[0]}: kept expert {j} is not an expert of the input")
                idx.append(rows_a[h])
            if idx != sorted(idx):
                sys.exit(f"{a[0]}: experts out of order {idx}")
            if a[0].endswith("ffn_gate_inp.weight"):
                gate[per_layer[a[0]]] = idx
            elif per_layer[a[0]] in gate and gate[per_layer[a[0]]] != idx and len(set(idx)) == keep:
                sys.exit(f"{a[0]}: experts {idx} do not match the router's {gate[per_layer[a[0]]]}")
    print(f"ok: {keep} of {n_expert} experts, every other tensor and key unchanged", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["prune", "mask", "verify"])
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keep", type=int, default=32)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--profile")
    g.add_argument("--counts")
    args = p.parse_args()
    if args.cmd == "verify":
        return verify(args)
    if not (args.profile or args.counts):
        sys.exit("prune and mask need --profile or --counts")
    _, kv, tensors, _, _ = read_header(args.inp)
    n_expert = kv_value(kv, arch_key(kv, "expert_count"))
    n_used = kv_value(kv, arch_key(kv, "expert_used_count")) or 1
    if n_expert is None:
        sys.exit("no expert_count: not a MoE drafter")
    if not n_used <= args.keep <= n_expert:
        sys.exit(f"--keep must be in [{n_used}, {n_expert}]")
    layers = sorted(set(expert_tensors(tensors, n_expert).values()))
    if layers != list(range(len(layers))):
        sys.exit(f"MoE layers {layers}: expected blk.0..N")
    write(args, load_ranking(args, len(layers), n_expert), args.cmd == "mask")


if __name__ == "__main__":
    main()
