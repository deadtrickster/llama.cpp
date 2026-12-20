#!/usr/bin/env python3
"""Print the scalar metadata of a GGUF file (arrays as their length). No numpy. usage: gguf-kv.py <file> [regex]"""
import re
import struct
import sys

SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}


def read_str(f):
    (n,) = struct.unpack('<Q', f.read(8))
    return f.read(n).decode(errors='replace')


def skip_value(f, t):
    if t in SCALAR:
        return struct.unpack(SCALAR[t], f.read(struct.calcsize(SCALAR[t])))[0]
    if t == 8:
        return read_str(f)
    if t == 9:
        (et,) = struct.unpack('<I', f.read(4))
        (n,) = struct.unpack('<Q', f.read(8))
        if et in SCALAR:
            vals = [struct.unpack(SCALAR[et], f.read(struct.calcsize(SCALAR[et])))[0] for _ in range(n)] if n <= 256 else None
            if vals is None:
                f.seek(n * struct.calcsize(SCALAR[et]), 1)
                return f'[{n} items]'
            return vals
        for _ in range(n):
            skip_value(f, et)
        return f'[{n} items]'
    raise ValueError(f'type {t}')


def main():
    rx = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
    with open(sys.argv[1], 'rb') as f:
        assert f.read(4) == b'GGUF'
        _, n_tensors, n_kv = struct.unpack('<IQQ', f.read(20))
        print(f'tensors {n_tensors}')
        for _ in range(n_kv):
            k = read_str(f)
            (t,) = struct.unpack('<I', f.read(4))
            v = skip_value(f, t)
            if rx is None or rx.search(k):
                print(k, '=', v)


if __name__ == '__main__':
    main()
