#!/usr/bin/env python3
# /// script
# requires-python = "==3.13.*"
# dependencies = ["numpy==2.5.4", "h5py==3.16.0"]
# ///
"""Check that libhdf5 reads the file Nx_io.Hdf5.encode writes.

written/hdf5.h5 is what ../written.ml writes, which dune's runtest holds byte
for byte. h5py 3.16, on libhdf5 2.0, reads every value and attribute of it as
written.ml states them, its strings as str, then appends to a copy, rewrites
some of its values and attributes and deletes a link and an attribute, and
reads the copy back: libhdf5 takes the file's B-trees, heaps, global heap
collections and free space as its own. Its copy of the file's root group
into another file (H5Ocopy) reads as the original.

Usage:
    uv run packages/nx/test/io/gen/check_written.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

WRITTEN = Path(__file__).resolve().parent.parent / "written" / "hdf5.h5"
failures = []


def same(what, got, want):
    got, want = np.asarray(got), np.asarray(want)
    if got.dtype != want.dtype or got.shape != want.shape or not np.array_equal(
        got, want
    ):
        failures.append(f"{what}: {got.dtype}{got.shape} {got.ravel()[:6]}, "
                        f"not {want.dtype}{want.shape} {want.ravel()[:6]}")


def noise(n):
    # The low byte of each state of Marsaglia's xorshift32 from 2463534242.
    x, out = 2463534242, bytearray(n)
    for i in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out[i] = x & 0xFF
    return np.frombuffer(bytes(out), dtype=np.uint8)


CUBE = np.arange(37 * 23 * 5, dtype=np.float32).reshape(37, 23, 5)
LONG = np.arange(1000, dtype=np.int16)
PAIR = [1 - 0.5j, -2 + 4j]


def check(f):
    seven = np.arange(7)
    for name in ["int8", "uint8", "int16", "uint16", "int32", "uint32",
                 "int64", "uint64", "float16", "float32", "float64"]:
        same(name, f["types"][name][...], seven.astype(name))
    # h5py reads a float of bfloat16's layout as float32.
    same("bfloat16", f["types/bfloat16"][...], seven.astype(np.float32))
    same("complex64", f["types/complex64"][...], np.array(PAIR, np.complex64))
    same("complex128", f["types/complex128"][...],
         np.array(PAIR, np.complex128))
    same("bool", f["types/bool"][...], np.array([True, False, True]))
    scalar = f["scalar"]
    same("scalar", scalar[()], np.float64(3.25))
    same("scalar's units", scalar.attrs["units"], "Jy")
    same("scalar's scale", scalar.attrs["scale"],
         np.array([0.5, 2.0], np.float32))
    same("empty", f["empty"][...], np.zeros((0, 4), np.float32))
    for name, want, chunk in [("cube", CUBE, (8, 7, 5)),
                              ("noise", noise(4096), (1024,)),
                              ("long", LONG, (3,))]:
        d = f[name]
        same(name, d[...], want)
        if d.chunks != chunk or d.compression != "gzip":
            failures.append(f"{name}: chunks {d.chunks} by {d.compression}")
    same("cube's box", f["cube"][5:30, 3:20, 1:4], CUBE[5:30, 3:20, 1:4])
    many = f["many"]
    same("many's names", np.array(list(many)),
         np.array([f"m{i:03d}" for i in range(300)]))
    for i in range(300):
        same(f"many/m{i:03d}", many[f"m{i:03d}"][()], np.int32(i))
    same("nested's empty", f["nested"].attrs["empty"], "")
    leaf = f["nested/é/日本"]
    same("nested/é/日本", leaf[...], np.array([1.0, 2.0]))
    same("nested/é/日本's ν", leaf.attrs["ν"], np.int32(7))
    same("title", f.attrs["title"], "written by nx.io")
    same("bands", f.attrs["bands"], np.array(["g", "r", "é"], dtype=object))
    same("words", f.attrs["words"],
         np.array([f"w{i}" for i in range(2800)], dtype=object))
    same("long", f.attrs["long"], "x" * 65536)
    # The default fill, which libhdf5 defines as zeros.
    for name in ["types/float32", "cube", "empty"]:
        same(f"{name}'s fill value", f[name].fillvalue,
             np.zeros((), f[name].dtype)[()])


def rewrite(f):
    for i in range(300, 340):
        f["many"][f"m{i:03d}"] = np.int32(i)
    del f["many/m150"]
    f["nested/é"]["added"] = np.ones(3)
    f["long"][100:900] = -np.arange(800, dtype=np.int16)
    f["cube"][:, 0, 0] = 99
    f.attrs["added"] = 3
    f["scalar"].attrs["units"] = "mJy"
    del f.attrs["title"]
    f.attrs["note"] = "appended"


def check_rewritten(f):
    many = f["many"]
    names = [f"m{i:03d}" for i in range(340) if i != 150]
    same("many's names", np.array(list(many)), np.array(names))
    for n in names:
        same(f"many/{n}", many[n][()], np.int32(int(n[1:])))
    long = LONG.copy()
    long[100:900] = -np.arange(800)
    same("long", f["long"][...], long)
    cube = CUBE.copy()
    cube[:, 0, 0] = 99
    same("cube", f["cube"][...], cube)
    same("nested/é/added", f["nested/é/added"][...], np.ones(3))
    same("added", f.attrs["added"], np.int64(3))
    same("scalar's units", f["scalar"].attrs["units"], "mJy")
    same("title", "title" in f.attrs, False)
    same("note", f.attrs["note"], "appended")
    same("nested's empty", f["nested"].attrs["empty"], "")
    same("bands", f.attrs["bands"], np.array(["g", "r", "é"], dtype=object))
    same("words", f.attrs["words"],
         np.array([f"w{i}" for i in range(2800)], dtype=object))
    same("long", f.attrs["long"], "x" * 65536)


def main():
    with h5py.File(WRITTEN, "r") as f:
        check(f)
    with tempfile.TemporaryDirectory() as tmp:
        # libhdf5's copy (H5Ocopy) of the root group, its attributes with
        # it, into another file.
        copied = Path(tmp) / "copied.h5"
        with h5py.File(WRITTEN, "r") as f, h5py.File(copied, "w") as g:
            f.copy("/", g, name="root")
        with h5py.File(copied, "r") as g:
            check(g["root"])
        copy = Path(tmp) / "hdf5.h5"
        shutil.copyfile(WRITTEN, copy)
        with h5py.File(copy, "a") as f:
            rewrite(f)
        with h5py.File(copy, "r") as f:
            check_rewritten(f)
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
