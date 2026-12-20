"""Pack calibrated signed 3-bit values stored in a Q4_0 GGUF container.
Offline conversion only. Requires numpy and the gguf Python package.
"""
from pathlib import Path
import sys
import struct
import numpy as np
import gguf


def panel(raw):
    # [8 rows, 32 columns] per panel. A binary16 scale per row.
    b = raw.reshape(-1, 8, 18)
    x = b[:, :, 2:]
    low, high = x & 15, x >> 4
    if min(low.min(), high.min()) < 4 or max(low.max(), high.max()) > 11:
        raise ValueError("expected signed [-4,3] in Q4_0")
    w = ((low & 7) | ((high & 7) << 5)).reshape(-1, 2, 4, 4, 4)
    w = w.transpose(0, 1, 3, 2, 4).reshape(-1, 2, 4, 16)
    d = (w[:, :, 3] & 7) | ((w[:, :, 3] >> 5) << 3)
    out = np.empty((len(w), 112), np.uint8)
    out[:, :16] = b[:, :, :2].reshape(len(w), 16)
    body = out[:, 16:].reshape(-1, 2, 3, 16)
    for i in range(3):
        body[:, :, i] = w[:, :, i] | (((d >> (2*i)) & 3) << 3)
    return out


def main(src, dst):
    matrices = [t for t in gguf.GGUFReader(src).tensors
                if t.name.startswith('blk.') and t.tensor_type.name == 'Q4_0']
    if len(matrices) != 154 or len({t.name for t in matrices}) != 154:
        raise ValueError("wrong model")
    with dst.open("xb") as f:
        f.write(struct.pack("<8sII48x", b"NB43T32", 1, len(matrices)))
        offset = 64+80*len(matrices)
        for t in matrices:
            n, m = map(int, t.shape)
            if n%256 or m%8 or len(t.name)>=64:
                raise ValueError(t.name)
            f.write(struct.pack("<64sIIQ", t.name.encode("ascii"), n, m, offset))
            offset += n*m//256*112
        for t in matrices:
            n, m = map(int, t.shape)
            for i in range(0, m, 512):
                x = t.data[i:i+512].reshape(-1, 8, n//32, 18)
                f.write(panel(x.transpose(0, 2, 1, 3)).tobytes())
        if f.tell()!=offset:
            raise ValueError("size mismatch")
    print(dst, offset)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
