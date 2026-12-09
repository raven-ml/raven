#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["gguf==0.19.0", "numpy==2.5.4"]
# ///
"""Generate golden/: block-quantised tensors and ggml's values of them.

For each of Q8_0, Q4_K, Q6_K, MXFP4 and IQ4_NL, golden/<type>.blocks holds the
bytes of a tensor of shape (4, 512) stored in that type, row by row, and
golden/<type>.values the float32 values, little-endian, that gguf-py,
llama.cpp's own Python package, dequantises from it. Rows hold a
zero block, a block at the largest float16 scale, blocks of negative and
subnormal scales, and blocks of random bytes under finite scales. MXFP4's
blocks hold scale bytes 0, 1, 127, 253 and 254 and random ones, never 255,
which ggml reads as 2^128 and the OCP format as NaN.

golden/q8_0.floats holds a float32 tensor of shape (4, 512), little-endian,
and golden/q8_0.quantized the Q8_0 bytes gguf-py quantises it to. Its blocks
hold zeros, signed zeros, halves that round away from zero, a scale below
float16's normal range and one at its largest, and random values of
magnitudes from 2^-30 to 2^20.

With --check nothing is written, and the run fails if a file would change.

Usage:
    uv run packages/nx/test/quant/gen/generate.py [--check]
"""

import argparse
import os
import sys

import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize, quantize

ROWS, COLS = 4, 512
OUT = os.path.join(os.path.dirname(__file__), "..", "golden")

rng = np.random.default_rng(20261002)


def half(x):
    return np.frombuffer(np.float16(x).tobytes(), dtype=np.uint8)


def scales(count, special):
    """Float16 scales: the special ones first, then random finite ones."""
    out = list(special)
    while len(out) < count:
        out.append(rng.uniform(-2.0, 2.0) * 2.0 ** rng.integers(-12, 4))
    return out[:count]


def blocks(qtype, nbytes, fields):
    """`ROWS * COLS / values` blocks of random bytes, each block's float16
    fields at `fields` (byte offsets) set from `scales`, the first block
    zero."""
    small = (GGMLQuantizationType.Q8_0, GGMLQuantizationType.IQ4_NL)
    values = 32 if qtype in small else 256
    n = ROWS * COLS // values
    b = rng.integers(0, 256, size=(n, nbytes), dtype=np.uint8)
    special = [0.0, 65504.0, -65504.0, -1.5, 2.0**-24, -(2.0**-20)]
    for off in fields:
        for i, s in enumerate(scales(n, special)):
            b[i, off : off + 2] = half(s)
        # The second field of a block reads its scales in another order, so
        # that a block pairs a negative scale with a positive min.
        special = special[::-1]
    b[0] = 0
    return b.reshape(ROWS, -1)


def mxfp4_blocks():
    """MXFP4 blocks: a scale byte, the special ones first, then 16 random code
    bytes; the first block zero."""
    n = ROWS * COLS // 32
    b = rng.integers(0, 256, size=(n, 17), dtype=np.uint8)
    special = [0, 1, 127, 253, 254]
    b[:, 0] = special + list(rng.integers(100, 151, size=n - len(special)))
    b[0] = 0
    return b.reshape(ROWS, -1)


def floats():
    """Blocks of 32 float32 values for Q8_0's quantiser: the special ones
    first, then random ones of a random magnitude each."""
    n = ROWS * COLS // 32
    special = [
        np.zeros(32),
        np.array([-0.0, 0.0] * 16),
        # amax 127 makes d 1: quants of halves round away from zero.
        np.array([127.0, 2.5, -2.5, 0.5, -0.5, -127.0, 1.5, -1.5] * 4),
        # A scale below float16's normal range, and one at its largest.
        rng.uniform(-1.0, 1.0, 32) * 2.0**-20,
        np.array([65504.0 * 127.0] + list(rng.uniform(-1.0, 1.0, 31) * 1e6)),
    ]
    out = special + [
        rng.uniform(-1.0, 1.0, 32) * 2.0 ** float(rng.integers(-30, 21))
        for _ in range(n - len(special))
    ]
    return np.concatenate(out).astype(np.float32).reshape(ROWS, COLS)


def files(name, raw, qtype):
    values = dequantize(raw, qtype).astype("<f4")
    assert values.shape == (ROWS, COLS)
    return {name + ".blocks": raw.astype(np.uint8).tobytes(), name + ".values": values.tobytes()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    cases = [
        ("q8_0", GGMLQuantizationType.Q8_0, 34, [0]),
        ("q4_k", GGMLQuantizationType.Q4_K, 144, [0, 2]),
        ("q6_k", GGMLQuantizationType.Q6_K, 210, [208]),
    ]
    out = {}
    for name, qtype, nbytes, fields in cases:
        out |= files(name, blocks(qtype, nbytes, fields), qtype)
    out |= files("mxfp4", mxfp4_blocks(), GGMLQuantizationType.MXFP4)
    x = floats()
    q = quantize(x, GGMLQuantizationType.Q8_0)
    assert q.shape == (ROWS, COLS // 32 * 34)
    out["q8_0.floats"] = x.astype("<f4").tobytes()
    out["q8_0.quantized"] = q.astype(np.uint8).tobytes()
    # Drawn last, so that the files above keep their bytes.
    iq4_nl = GGMLQuantizationType.IQ4_NL
    out |= files("iq4_nl", blocks(iq4_nl, 18, [0]), iq4_nl)
    stale = []
    for name, data in out.items():
        path = os.path.join(OUT, name)
        if not check:
            with open(path, "wb") as f:
                f.write(data)
        elif not os.path.exists(path) or open(path, "rb").read() != data:
            stale.append(name)
    if stale:
        sys.exit("stale: " + " ".join(stale))


if __name__ == "__main__":
    main()
