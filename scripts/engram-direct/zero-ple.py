# zero-ple.py <in.gguf> <out.gguf>: copy with per_layer_token_embd.weight zeroed (the negative control).
# Parses the GGUF header itself, so it needs no numpy.
import shutil
import struct
import sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# bytes per block and elements per block for the types a synthetic table uses
BLOCK = {0: (4, 1), 1: (2, 1), 30: (2, 1), 8: (34, 32), 2: (18, 32), 3: (20, 32)}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def rstr():
            return f.read(rd("Q")).decode()

        def skip(t):
            if t == 8:
                rstr()
            elif t == 9:
                it, n = rd("I"), rd("Q")
                for _ in range(n):
                    skip(it)
            else:
                f.read(SIZES[t])

        assert f.read(4) == b"GGUF"
        rd("I")
        n_t, n_kv = rd("Q"), rd("Q")
        align = 32
        for _ in range(n_kv):
            k, t = rstr(), rd("I")
            if k == "general.alignment":
                align = rd("I")
            else:
                skip(t)
        info = None
        for _ in range(n_t):
            name, nd = rstr(), rd("I")
            dims = [rd("Q") for _ in range(nd)]
            typ, off = rd("I"), rd("Q")
            if name == "per_layer_token_embd.weight":
                info = (dims, typ, off)
        base = (f.tell() + align - 1) // align * align
    dims, typ, off = info
    bb, be = BLOCK[typ]
    n = 1
    for d in dims:
        n *= d
    nbytes = n // be * bb
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        f.seek(base + off)
        f.write(b"\0" * nbytes)
    print(f"{dst}: zeroed {nbytes} bytes at {base + off}")


main()
