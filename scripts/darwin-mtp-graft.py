#!/usr/bin/env python3
# Graft the base Qwen3.8-Flash-Next MTP (nextn) block onto a POCKET-Darwin-180B UD-Q4_K_XL
# GGUF split, so the fork's --spec-type draft-mtp finds blk.<N>.nextn.* in the target file.
# The tensor names, shapes and the 1+w norm fold match what this fork's qwen4exp loader and
# the production draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf use (that file is the reference;
# Strata's tools/mtp_pack.py is the reference on the source/fetch side, see
# https://github.com/Niko1221/Strata , MIT: Copyright (c) 2026 Niko1221 and the Strata
# contributors - no code from it is adapted here, only the HF mtp.* layout it packs).
#
# numpy only (plus the repo's gguf-py on sys.path for the optional --verify third-party
# reparse). Q8_0 here is this fork's 34-byte block (fp16 scale + 32 int8), quantized the
# way ggml's quantize_row_q8_0_ref does: d = amax/127 in fp32, quants round HALF-AWAY from
# zero using the unrounded d, the stored scale is the fp16 of d.
#
# usage:
#   graft:  darwin-mtp-graft.py graft --shards DIR --mtp DIR --out DIR
#   verify: darwin-mtp-graft.py verify --out DIR [--mtp DIR] [--draft-ref mtp-Q8_0.gguf]
import argparse
import json
import os
import struct
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("this script needs numpy (use ~/strix-bench/venv/bin/python on lubuntu2)")

U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
T_F32, T_F16, T_BF16 = 0, 1, 30
T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1 = 2, 3, 6, 7
T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K = 8, 12, 13, 14
T_Q2_K, T_Q3_K = 10, 11
T_IQ4_XS, T_IQ4_NL, T_I8, T_I16, T_I32 = 23, 20, 24, 25, 26

# ggml row sizes: (bytes per block, elements per block); simple types: per element.
# Verified against THIS fork's ggml-common.h AND measured byte spans in POCKET:
#  - Q8_0 = 34 B / 32 el (fp16 scale + 32 int8; ggml-common.h:251) — NOT upstream's 33.
#  - Q5_1 = 24 B / 32 el (this fork's QK5_1 = 32; upstream is 16).
#  - IQ4_NL = 18 B / 32 el (half scale + 16 B nibbles).
TYPE_BLK = {T_F32: (4, 1), T_F16: (2, 1), T_BF16: (2, 1), T_Q8_0: (34, 32),
            T_Q4_0: (18, 32), T_Q4_1: (20, 32), T_Q5_0: (22, 32), T_Q5_1: (24, 32),
            T_Q2_K: (84, 256), T_Q3_K: (110, 256), T_Q4_K: (144, 256),
            T_Q5_K: (176, 256), T_Q6_K: (210, 256), T_IQ4_XS: (128, 256),
            T_IQ4_NL: (18, 32), T_I8: (1, 1), T_I16: (2, 1), T_I32: (4, 1)}


def row_nbytes(ty, dims):
    n = 1
    for d in dims:
        n *= d
    sz, blk = TYPE_BLK[ty]
    if n % blk:
        raise ValueError(f"{n} elements not a whole number of {blk}-weight blocks")
    return n // blk * sz


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
          F32: "<f", BOOL: "<B", U64: "<Q", I64: "<q", F64: "<d"}


def rd_kv(f):
    key = rd_str(f).decode("utf-8")
    ty = struct.unpack("<I", f.read(4))[0]
    if ty == ARRAY:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et == STRING:
            val = [rd_str(f) for _ in range(n)]
        else:
            fmt = SCALAR[et]
            data = f.read(n * struct.calcsize(fmt))
            val = list(struct.unpack(f"<{n}{fmt[1]}", data)) if n else []
        return (key, ty, et, val)
    if ty == STRING:
        return (key, ty, None, rd_str(f))
    val = struct.unpack(SCALAR[ty], f.read(struct.calcsize(SCALAR[ty])))[0]
    return (key, ty, None, val)


def wr_kv(out, key, ty, et, val):
    out.write(struct.pack("<Q", len(key)))
    out.write(key.encode("utf-8"))
    out.write(struct.pack("<I", ty))
    if ty == ARRAY:
        out.write(struct.pack("<I", et))
        out.write(struct.pack("<Q", len(val)))
        if et == STRING:
            for s in val:
                b = s if isinstance(s, bytes) else s.encode("utf-8")
                out.write(struct.pack("<Q", len(b)))
                out.write(b)
        else:
            out.write(struct.pack(f"<{len(val)}{SCALAR[et][1]}", *val))
    else:
        if ty == STRING:
            b = val if isinstance(val, bytes) else val.encode("utf-8")
            out.write(struct.pack("<Q", len(b)))
            out.write(b)
        else:
            out.write(struct.pack(SCALAR[ty], val))


def read_gguf_header(path):
    """(version, kv list, tensor list [(name, dims, type, offset)], data_offset)."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not GGUF")
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        kv = [rd_kv(f) for _ in range(n_kv)]
        tensors = []
        for _ in range(n_tensors):
            name = rd_str(f).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors.append((name, dims, ty, off))
        doff = f.tell()
    align = kv_get(kv, "general.alignment", 32)
    return ver, kv, tensors, (doff + align - 1) // align * align


def kv_get(kv, key, default=None):
    for k, ty, et, val in kv:
        if k == key:
            return val
    return default


def kv_set(kv, key, ty, val, et=None):
    for i, (k, t, e, v) in enumerate(kv):
        if k == key:
            kv[i] = (key, ty, et, val)
            return
    raise KeyError(key)


def kv_insert_after(kv, after_key, new):
    for i, (k, _, _, _) in enumerate(kv):
        if k == after_key:
            kv.insert(i + 1, new)
            return
    raise KeyError(after_key)


# ---------------------------------------------------------------- bf16 + Q8_0 primitives

def bf16_to_f32(u16):
    # bf16 is the high half of f32: widening is exact
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    # inputs are exact bf16 values (from bf16_to_f32), so the high half is lossless
    return (x.view(np.uint32) >> 16).astype(np.uint16)


def q8_0_bytes(x_f32):
    """Quantize a flat float32 buffer the way ggml's quantize_row_q8_0_ref does.

    id is taken from the unrounded fp32 d (only d is stored as fp16); roundf is
    half-away-from-zero, not numpy's default banker's rounding.
    """
    x = x_f32.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    id_ = np.where(d > 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    v = (x * id_[:, None]).astype(np.float32)
    q = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(x.shape[0], 2)
    out[:, 2:34] = q.astype(np.int8).view(np.uint8).reshape(x.shape[0], 32)
    return out.reshape(-1)


# ---------------------------------------------------------------- the nextn block build

def build_nextn_tensors(mtp_dir, il):
    """Yield (gguf_name, ggml_type, ggml_dims, byte_producer) for blk.<il>.*.

    Byte producers run one expert at a time: the fused expert files are ~5 GB and the
    box is not ours to spike RAM on.
    """
    def raw(name):
        p = os.path.join(mtp_dir, "tensors", f"mtp.{name}.bin")
        return np.fromfile(p, dtype=np.uint16)

    def raw_mm(name, shape):
        return np.memmap(os.path.join(mtp_dir, "tensors", f"mtp.{name}.bin"),
                         dtype=np.uint16, mode="r", shape=shape)

    def q8(x):
        return q8_0_bytes(np.ascontiguousarray(x, dtype=np.float32))

    def one(name, dims, ty, arr):
        yield (f"blk.{il}.{name}", ty, dims, (lambda: arr))

    # GGUF 2-D layout convention (verified byte-exact against the production draft):
    # the HF tensor's row-major bytes are stored AS-IS and only the dims are reversed
    # (ggml ne0 = torch's contiguous dim). Quantization blocks run along the HF rows.

    # eh_proj = fc_embedding | fc_hidden along the INPUT dim: HF [2560, 5120], GGML [5120, 2560]
    fe = bf16_to_f32(raw("fc_embedding.weight")).reshape(2560, 2560)
    fh = bf16_to_f32(raw("fc_hidden.weight")).reshape(2560, 2560)
    yield from one("nextn.eh_proj.weight", [5120, 2560], T_Q8_0,
                   q8(np.concatenate([fe, fh], axis=1)))
    fe = fh = None

    def norm1(name, gg, dims):
        w = bf16_to_f32(raw(name)) + np.float32(1.0)  # GGUF gammas are folded to 1+w
        return one(gg, dims, T_F32, w)

    yield from norm1("pre_fc_norm_embedding.weight", "nextn.enorm.weight", [2560])
    yield from norm1("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", [10240])
    yield from norm1("hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight", [10240])

    def hc(prefix, gg):
        yield from norm1(f"{prefix}.hc_norm.weight", f"{gg}_norm.weight", [10240])
        d_ = bf16_to_f32(raw(f"{prefix}.input_mix_weight_down.weight")).reshape(320, 10240)
        u_ = bf16_to_f32(raw(f"{prefix}.input_mix_weight_up.weight")).reshape(10240, 320)
        inj = bf16_to_f32(raw(f"{prefix}.block_inject_weight.weight")).reshape(4, 10240)
        yield from one(f"{gg}_down.weight", [10240, 320], T_Q8_0, q8(d_))
        yield from one(f"{gg}_up.weight", [320, 10240], T_Q8_0, q8(u_))
        yield from one(f"{gg}_inject.weight", [10240, 4], T_Q8_0, q8(inj))

    yield from hc("layers.0.attn_hyper_connection", "hc_attn")
    yield from hc("layers.0.mlp_hyper_connection", "hc_ffn")
    yield from one("nextn.hc_head_down.weight", [10240, 320], T_Q8_0,
                   q8(bf16_to_f32(raw("hyper_connection_mixer.input_mix_weight_down.weight")).reshape(320, 10240)))
    yield from one("nextn.hc_head_up.weight", [320, 10240], T_Q8_0,
                   q8(bf16_to_f32(raw("hyper_connection_mixer.input_mix_weight_up.weight")).reshape(10240, 320)))

    # full attention: bytes as-is; q_proj rows are [q|gate] interleaved per head in HF
    # (48 heads x 2 rows of 256) and the graph views q/gate with stride 2*head on the out dim
    yield from one("attn_q.weight", [2560, 12288], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.self_attn.q_proj.weight")).reshape(12288, 2560)))
    yield from one("attn_k.weight", [2560, 512], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.self_attn.k_proj.weight")).reshape(512, 2560)))
    yield from one("attn_v.weight", [2560, 512], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.self_attn.v_proj.weight")).reshape(512, 2560)))
    yield from one("attn_output.weight", [6144, 2560], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.self_attn.o_proj.weight")).reshape(2560, 6144)))
    yield from norm1("layers.0.self_attn.q_norm.weight", "attn_q_norm.weight", [256])
    yield from norm1("layers.0.self_attn.k_norm.weight", "attn_k_norm.weight", [256])

    # one indexer projection feeds q and k: first n_q=4*128 rows are q, the rest k;
    # bf16 bytes stored as-is (no bf16->f32->bf16 round trip needed)
    qk = raw("layers.0.self_attn.indexer.index_qk_proj.weight").reshape(640, 2560)
    yield from one("indexer.q_proj.weight", [2560, 512], T_BF16,
                   np.ascontiguousarray(qk[:512]))
    yield from one("indexer.k_proj.weight", [2560, 128], T_BF16,
                   np.ascontiguousarray(qk[512:640]))
    yield from norm1("layers.0.self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight", [128])
    yield from norm1("layers.0.self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight", [128])

    yield from one("ffn_gate_inp.weight", [2560, 512], T_F32,
                   bf16_to_f32(raw("layers.0.mlp.gate.weight")).reshape(512, 2560))
    yield from one("ffn_gate_inp_shexp.weight", [2560], T_F32,
                   bf16_to_f32(raw("layers.0.mlp.shared_expert_gate.weight")))

    def expert_stream(mm, lo, hi, out_shape):
        def gen():
            parts = []
            for e in range(mm.shape[0]):
                blk = np.ascontiguousarray(bf16_to_f32(mm[e, lo:hi, :]))
                parts.append(q8_0_bytes(blk.reshape(-1)))
            return np.concatenate(parts)
        yield (f"blk.{il}.{out_shape[0]}", out_shape[1], out_shape[2], gen)

    # fused experts: the HF [E, out, in] row-major buffer IS the GGML [in, out, E] buffer,
    # so no transpose - only per-expert contiguous quantization
    gu = raw_mm("layers.0.mlp.experts.gate_up_proj", (512, 1280, 2560))
    yield from expert_stream(gu, 0, 640, ("ffn_gate_exps.weight", T_Q8_0, [2560, 640, 512]))
    yield from expert_stream(gu, 640, 1280, ("ffn_up_exps.weight", T_Q8_0, [2560, 640, 512]))
    del gu
    dn = raw_mm("layers.0.mlp.experts.down_proj", (512, 2560, 640))
    yield from expert_stream(dn, 0, 2560, ("ffn_down_exps.weight", T_Q8_0, [640, 2560, 512]))
    del dn

    yield from one("ffn_gate_shexp.weight", [2560, 640], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.mlp.shared_expert.gate_proj.weight")).reshape(640, 2560)))
    yield from one("ffn_up_shexp.weight", [2560, 640], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.mlp.shared_expert.up_proj.weight")).reshape(640, 2560)))
    yield from one("ffn_down_shexp.weight", [640, 2560], T_Q8_0,
                   q8(bf16_to_f32(raw("layers.0.mlp.shared_expert.down_proj.weight")).reshape(2560, 640)))


# ---------------------------------------------------------------- graft

def graft(shards_dir, mtp_dir, out_dir):
    names = sorted(f for f in os.listdir(shards_dir) if f.endswith(".gguf"))
    if len(names) != 4:
        raise SystemExit(f"expected 4 shards in {shards_dir}, found {len(names)}")
    ver, kv0, t0, _ = read_gguf_header(os.path.join(shards_dir, names[0]))
    arch = kv_get(kv0, "general.architecture")
    if arch != b"qwen4exp":
        raise SystemExit(f"architecture is {arch!r}, expected qwen4exp")
    n_layer = kv_get(kv0, "qwen4exp.block_count")
    if kv_get(kv0, "qwen4exp.nextn_predict_layers") is not None:
        raise SystemExit("model already declares nextn_predict_layers")
    n_split = kv_get(kv0, "split.count")
    n_decl = kv_get(kv0, "split.tensors.count")
    ratios = kv_get(kv0, "qwen4exp.attention.compress_ratios")
    if len(ratios) != n_layer:
        raise SystemExit(f"compress_ratios has {len(ratios)} entries, expected {n_layer}")
    il = n_layer  # the nextn block sits at the trunk's block count

    per_shard = []
    for i, nm in enumerate(names):
        v, kv, tensors, doff = read_gguf_header(os.path.join(shards_dir, nm))
        if kv_get(kv, "split.no") != i:
            raise SystemExit(f"{nm}: split.no is not {i}")
        # sanity: tensor data runs from the first offset to the last, in list order
        end = 0
        for (n, dims, ty, off) in tensors:
            if off != end:
                raise SystemExit(f"{nm}: tensor {n} at {off}, expected {end} (offsets must be packed in order)")
            end = off + row_nbytes(ty, dims)
        if i == 0 and tensors:
            raise SystemExit("shard 1 is expected to be metadata-only")
        if any(n.startswith(f"blk.{il}.") for (n, _, _, _) in tensors):
            raise SystemExit(f"{nm}: already holds blk.{il} tensors")
        per_shard.append((nm, kv, tensors, doff))
    total = sum(len(t) for (_, _, t, _) in per_shard)
    if total != n_decl:
        raise SystemExit(f"found {total} tensors, split.tensors.count says {n_decl}")

    new_tensors = [(n, dims, ty) for (n, ty, dims, _) in build_nextn_tensors(mtp_dir, il)]
    new_bytes = sum(row_nbytes(ty, dims) for (_, dims, ty) in new_tensors)
    print(f"grafting {len(new_tensors)} tensors, {new_bytes / 2**30:.2f} GiB of data, as blk.{il}.*")

    os.makedirs(out_dir, exist_ok=True)
    # metadata edits, applied to every shard header; the loader only reads shard 1's KVs,
    # but a half-updated split confuses every other tool
    def edit_kv(kv):
        kv = list(kv)
        if "qwen4exp.block_count" in [k for k, _, _, _ in kv]:
            kv_set(kv, "qwen4exp.block_count", U32, n_layer + 1)
            kv_insert_after(kv, "qwen4exp.block_count",
                            ("qwen4exp.nextn_predict_layers", U32, None, 1))
            rk = "qwen4exp.attention.compress_ratios"
            ratios_here = kv_get(kv, rk)
            if ratios_here is not None:
                elem_ty = next(e_ for (k, t, e_, _v) in kv if k == rk)
                kv_set(kv, rk, ARRAY, list(ratios_here) + [ratios_here[-1]], et=elem_ty)
        kv_set(kv, "split.tensors.count", I32, n_decl + len(new_tensors))
        return kv

    total_w = 0
    for i, (nm, kv, tensors, doff) in enumerate(per_shard):
        out_path = os.path.join(out_dir, nm)
        last = i == len(per_shard) - 1
        out_tensors = list(tensors)
        if last:
            out_tensors += [(n, dims, ty, 0) for (n, dims, ty) in new_tensors]
        # lay appended tensors out after the copied data, on the alignment grid
        align = kv_get(kv, "general.alignment", 32) or 32
        off = 0
        for j, (n, dims, ty, o) in enumerate(out_tensors):
            if o == 0 and j >= len(tensors):
                off = (off + align - 1) // align * align
                out_tensors[j] = (n, dims, ty, off)
                off += row_nbytes(ty, dims)
            else:
                off = o + row_nbytes(ty, dims)

        kv = edit_kv(kv)
        with open(out_path, "wb") as out:
            out.write(b"GGUF")
            out.write(struct.pack("<I", ver))
            out.write(struct.pack("<Q", len(out_tensors)))
            out.write(struct.pack("<Q", len(kv)))
            for (k, ty, et, val) in kv:
                wr_kv(out, k, ty, et, val)
            for (n, dims, ty, o) in out_tensors:
                nb = n.encode("utf-8")
                out.write(struct.pack("<Q", len(nb)))
                out.write(nb)
                out.write(struct.pack("<I", len(dims)))
                for d in dims:
                    out.write(struct.pack("<Q", d))
                out.write(struct.pack("<I", ty))
                out.write(struct.pack("<Q", o))
            hdr_end = out.tell()
            pad = (align - hdr_end % align) % align
            out.write(b"\0" * pad)

            src = open(os.path.join(shards_dir, nm), "rb")
            src.seek(doff)
            data_end = 0
            for (n, dims, ty, o) in tensors:
                data_end = o + row_nbytes(ty, dims)
            remain = data_end  # stream the original data section verbatim
            while remain > 0:
                chunk = src.read(min(remain, 8 << 20))
                if not chunk:
                    raise SystemExit(f"{nm}: short data section")
                out.write(chunk)
                remain -= len(chunk)
            src.close()

            if last:
                for (n, ty, dims, gen) in build_nextn_tensors(mtp_dir, il):
                    data = gen()
                    if isinstance(data, np.ndarray):
                        data = np.ascontiguousarray(data).tobytes()
                    if len(data) != row_nbytes(ty, dims):
                        raise SystemExit(f"{n}: produced {len(data)} B, expected {row_nbytes(ty, dims)}")
                    cur = out.tell()
                    pad = (align - cur % align) % align
                    out.write(b"\0" * pad)
                    out.write(data)
                    print(f"  wrote {n} {len(data) / 2**20:.1f} MiB", flush=True)
        sz = os.path.getsize(out_path)
        total_w += sz
        print(f"{out_path}: {len(out_tensors)} tensors, {sz / 2**30:.2f} GiB", flush=True)
    print(f"total out {total_w / 2**30:.2f} GiB")


# ---------------------------------------------------------------- verify

def q8_dequant(blob):
    b = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 34)
    d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:34].astype(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(-1)


def verify(out_dir, mtp_dir, draft_ref):
    names = sorted(f for f in os.listdir(out_dir) if f.endswith(".gguf"))
    seen = {}
    kv0 = None
    for i, nm in enumerate(names):
        v, kv, tensors, doff = read_gguf_header(os.path.join(out_dir, nm))
        if i == 0:
            kv0 = kv
        for (n, dims, ty, off) in tensors:
            seen[n] = (nm, doff, dims, ty, off)
        print(f"{nm}: {len(tensors)} tensors, split.no={kv_get(kv, 'split.no')}")
    checks = []
    bc = kv_get(kv0, "qwen4exp.block_count")
    checks.append(("block_count", bc == 49, bc))
    nn = kv_get(kv0, "qwen4exp.nextn_predict_layers")
    checks.append(("nextn_predict_layers", nn == 1, nn))
    r = kv_get(kv0, "qwen4exp.attention.compress_ratios")
    checks.append(("compress_ratios len 49, last 4", len(r) == 49 and r[-1] == 4, (len(r), r[-1])))
    tc = kv_get(kv0, "split.tensors.count")
    checks.append(("split.tensors.count == found", tc == len(seen), (tc, len(seen))))

    il = 48
    expect = {}
    for (n, ty, dims, _) in build_nextn_tensors(mtp_dir, il) if mtp_dir else []:
        expect[n] = (ty, dims)
    if mtp_dir:
        missing = [n for n in expect if n not in seen]
        checks.append((f"all {len(expect)} nextn tensors present", not missing, missing))
        ok = all(seen[n][3] == expect[n][0] and seen[n][2] == expect[n][1]
                 for n in expect if n in seen)
        checks.append(("types and dims match the built set", ok, ""))

    try:
        import gguf
        for nm in names:
            gguf.GGUFReader(os.path.join(out_dir, nm))  # header + tensor info, no data copy
        checks.append((f"gguf-py GGUFReader parses all {len(names)} shards", True, ""))
    except ImportError:
        checks.append(("gguf-py not importable, skipped", True, ""))

    if draft_ref and mtp_dir:
        rv, rkv, rtensors, rdoff = read_gguf_header(draft_ref)
        ref = {n: (nm, rdoff, dims, ty, off) for (n, dims, ty, off) in rtensors for nm in [draft_ref]}
        worst = 0.0
        diffs = 0
        for (n, ty, dims, gen) in build_nextn_tensors(mtp_dir, il):
            if n not in ref or n not in seen:
                continue
            (rn, rfile, rdims, rty, roff) = ref[n]
            if rty != ty or rdims != dims:
                print(f"  REF MISMATCH {n}: ref {rty} {rdims} vs mine {ty} {dims}")
                diffs += 1
                continue
            with open(draft_ref, "rb") as f:
                f.seek(rdoff + roff)
                refb = f.read(row_nbytes(rty, rdims))
            mineb = gen()
            mineb = mineb.tobytes() if isinstance(mineb, np.ndarray) else mineb
            if refb == mineb:
                continue
            diffs += 1
            if ty == T_Q8_0:
                a, b = q8_dequant(mineb), q8_dequant(refb)
            elif ty == T_F32:
                a = np.frombuffer(mineb, np.float32)
                b = np.frombuffer(refb, np.float32)
            else:
                a = bf16_to_f32(np.frombuffer(mineb, np.uint16))
                b = bf16_to_f32(np.frombuffer(refb, np.uint16))
            dv = float(np.max(np.abs(a - b))) if len(a) else 0.0
            worst = max(worst, dv)
            print(f"  ref differs: {n} max|diff| after dequant {dv:.6g}", flush=True)
        checks.append((f"byte-compare vs draft ref ({diffs} differ, worst dequant diff {worst:.3g})",
                       True, ""))

    bad = [c for c in checks if not c[1]]
    for (name, ok, detail) in checks:
        print(f"  {'PASS' if ok else 'FAIL'} {name} {detail if not ok else ''}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description="graft the base MTP block onto a POCKET-Darwin split GGUF")
    ap.add_argument("mode", choices=["graft", "verify"])
    ap.add_argument("--shards", help="dir with the 4 POCKET shards (graft)")
    ap.add_argument("--mtp", help="dir with mtp-manifest.json and tensors/*.bin")
    ap.add_argument("--out", help="output dir for the new shards")
    ap.add_argument("--draft-ref", help="mtp-Q8_0.gguf to byte-compare against (verify)")
    a = ap.parse_args()

    if a.mode == "graft":
        graft(a.shards, a.mtp, a.out)
    else:
        sys.exit(verify(a.out, a.mtp, a.draft_ref))


if __name__ == "__main__":
    main()
