# /// script
# requires-python = ">=3.10"
# ///
"""Compile nx.metal's kernels, its specialised steps and the Metal suite's
harness to their metallibs, and write kernels.ml, src/kernels.h as the
host plans with it.

    uv run packages/nx/lib/metal/kernels/gen.py
        [--check | --sizes [--stale] [--count N] [NAME...]]

The toolchain is Xcode's Metal toolchain, through xcrun, at the version
VERSION pins: the script refuses another metal or metallib, since another
compiler gives other bytes, and may give other bits. Every unit compiles
as MSL 3.2 for macOS 15, rig's floor, with -fno-fast-math and
-ffp-contract=off (src/device.h adds the pragma that keeps products from
fusing), and metallib links a library's units into one metallib.

Before it writes a metallib, the script refuses one whose units the rules
below forbid, reading each unit's IR:

- static threadgroup memory: a group's threadgroup memory is its one
  dynamic binding, of the bytes its launch states;
- for every metallib but the harness's, a kernel whose parameter bytes
  differ from its row of kernels.h, or whose
  [[max_total_threads_per_threadgroup(n)]], where it states one, differs
  from its row's threads, or a kernel the table lacks or a row the
  metallib lacks: each steps' metallib holds the rows of its family,
  NX_FAMILY_FFT_STEPS's or NX_FAMILY_SCAN_STEPS's, each interpreters'
  metallib the rows of its NX_FAMILY_TAPE_ family, the library every
  other. A kernel that states no bound lets its registers set its
  pipeline's limit, which the host reads and checks against its row's
  threads.

It prints each kernel's bytes in the metallib, its function's module, and
each metallib's total.

Each metallib also holds an empty kernel named after its sources' digest,
which the dune build checks (fresh.ml) in every tree, without the
toolchain. The digest covers this script and the sources each metallib
reads, so a change to them needs a regenerated metallib, and with it
kernels.ml.

kernels.ml states src/kernels.h's facts as the pinned metal reads them:
its preprocessor expands the X-macro NX_METAL_KERNELS, the kernel table,
and the anonymous enumerations, whose constants are the shared constants
and the parameters' word indices; the values of every constant and of
every row's columns come from a constant array metal compiles to IR.

The stamp's sources are listed by hand, so the script refuses a unit that
includes a file outside the SDK that its metallib's stamp does not
cover, from the dependencies metal reports.

metal and metallib give the same bytes on every run and from any
directory: the script builds each metallib twice, the second time from
a copy of its sources under another directory, and refuses one whose
builds differ. --check builds every metallib and kernels.ml in memory,
writes nothing, and fails if any differs from the committed file.

--sizes times each kernel's cold pipeline build on an M1 Max, the GPU
the bound is stated at, and fails if a build takes more than
MOST_COLD_MS. A program of its own, cold.m, which xcrun's clang compiles,
builds each kernel of the committed metallibs as rig does at a call's
first launch: a library kernel once for each value of its function
constants, which are bools, and a keyed kernel, a specialised step or an
interpreter, once for each key a plan may launch, of fft_keys.txt and
loop_keys.txt, which fft_keys.exe and loop_keys.exe print from the
planners and runtest checks. Each of COLD_ROUNDS runs, the second in
reverse order of builds and of each kernel's values, is a fresh process
for each metallib, with a bundle identifier no run used before, so
Metal's cache for it starts empty and serves no build warm; the run
deletes it after. A process's first build, of its metallib's stamp,
starts Metal's compiler, and is timed apart. It prints each build's
median, the runs' spread and, but for a step's, its bytes of
applegpu_g13s code from the toolchain's metal-tt, a guide: on an M1 Max
a cold build took 5-11 ms a KiB, by the code. Then it prints each
family's sums. The code, which needs no GPU, is computed before any
build is timed, at the constants each function declares in its
metallib, and the builds cold.m makes must be those. NAMEs choose
kernels or families; --stale chooses, among them, the builds whose rows
of the record are missing or stale, and --count N the first N, so that
a run fits a hold.

--sizes writes the builds it times to the record, cold.tsv, in place of
their rows: a row a build, with its values, median, spread, code, its
function's module hash, the machine, the 1-minute load when the run
began, and the date. A row whose module hash is not its function's in
the committed metallib is stale. The record drops a kernel no metallib
holds and a key the keys' files no longer list, and it is written whether
or not the builds pass, so that it shows the builds past the bound. The
times are the CPU's: a figure is the machine's own on AC power with a
1-minute load under 4 and an idle GPU, and another load can only slow
a build, so a row past the bound under load shows nothing until it is
timed idle. --sizes takes a little more than COLD_ROUNDS times the sum
of the builds it prints.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid

nx = Path(__file__).resolve().parents[3]

# Toolchain

VERSION = "32023.864"
METAL_VERSION = f"Apple metal version {VERSION} (metalfe-{VERSION})"
METALLIB_VERSION = (f"AIR-LLD {VERSION} (metalfe-{VERSION}) "
                    "(compatible with legacy metallib linker)")

# MSL 3.2 for macOS 15. The contract on floats: no fast math, and no
# product contracted into a sum. Warnings are errors.
METAL = ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.2",
         "-mmacosx-version-min=15.0", "-fno-fast-math", "-ffp-contract=off",
         "-Wall", "-Werror"]
METALLIB = ["xcrun", "-sdk", "macosx", "metallib"]

INCLUDES = ["lib/metal/kernels/src", "lib/array", "lib/kernel"]

# Each metallib: its path, its units, the sources its stamp covers, in the
# order of the dune rule that checks it, and the family of kernels.h's rows
# it holds: a keyed family's, whose pipelines are made a key at a time,
# every other family's (LIBRARY), or no row (None, the harness). A unit
# compiles alone.
LIBRARY = "library"
STEPS_FAMILY = "NX_FAMILY_FFT_STEPS"

# The sources an interpreters' metallib reads beside its unit.
TAPE_SOURCES = [
    "lib/metal/kernels/gen.py",
    "lib/metal/kernels/src/kernels.h",
    "lib/metal/kernels/src/device.h",
    "lib/metal/kernels/src/loop.h",
    "lib/metal/kernels/src/fold.h",
    "lib/metal/kernels/src/tape.h",
    "lib/metal/kernels/src/values.h",
    "lib/kernel/nx_kernel.h",
    "lib/kernel/nx_kinds.h",
    "lib/kernel/nx_kinds_real.h",
    "lib/kernel/nx_kinds_complex.h",
    "lib/array/nx_dtype.h",
]

# Each mode's interpreters: its metallib's name, unit and family.
TAPES = [("map", "NX_FAMILY_TAPE_MAP"), ("reduce", "NX_FAMILY_TAPE_REDUCE"),
         ("scan", "NX_FAMILY_TAPE_SCAN"),
         ("network", "NX_FAMILY_TAPE_NETWORK")]

METALLIBS = [
    ("lib/metal/kernels/nx_metal.metallib", [
        "lib/metal/kernels/src/copy.metal",
        "lib/metal/kernels/src/loop.metal",
        "lib/metal/kernels/src/direct.metal",
        "lib/metal/kernels/src/contract.metal",
        "lib/metal/kernels/src/fft.metal",
        "lib/metal/kernels/src/sort.metal",
        "lib/metal/kernels/src/factor.metal",
        "lib/metal/kernels/src/index.metal",
        "lib/metal/kernels/src/spectral.metal",
        "lib/metal/kernels/src/attention.metal",
    ], [
        "lib/metal/kernels/gen.py",
        "lib/metal/kernels/src/kernels.h",
        "lib/metal/kernels/src/device.h",
        "lib/metal/kernels/src/loop.h",
        "lib/metal/kernels/src/tape.h",
        "lib/metal/kernels/src/fold.h",
        "lib/metal/kernels/src/values.h",
        "lib/metal/kernels/src/direct.h",
        "lib/metal/kernels/src/keys.h",
        "lib/metal/kernels/src/copy.metal",
        "lib/metal/kernels/src/loop.metal",
        "lib/metal/kernels/src/direct.metal",
        "lib/metal/kernels/src/contract.metal",
        "lib/metal/kernels/src/fft.h",
        "lib/metal/kernels/src/fft.metal",
        "lib/metal/kernels/src/sort.metal",
        "lib/metal/kernels/src/factor.metal",
        "lib/metal/kernels/src/index.metal",
        "lib/metal/kernels/src/spectral.metal",
        "lib/metal/kernels/src/sp_common.h",
        "lib/metal/kernels/src/sp_block.h",
        "lib/metal/kernels/src/sp_jacobi.h",
        "lib/metal/kernels/src/sp_tridiag.h",
        "lib/metal/kernels/src/sp_stedc.h",
        "lib/metal/kernels/src/sp_bd.h",
        "lib/metal/kernels/src/sp_eig.h",
        "lib/metal/kernels/src/attention.metal",
        "lib/kernel/nx_kernel.h",
        "lib/kernel/nx_kinds.h",
        "lib/kernel/nx_kinds_real.h",
        "lib/kernel/nx_kinds_complex.h",
        "lib/array/nx_dtype.h",
    ], LIBRARY),
    ("lib/metal/kernels/fft_steps.metallib", [
        "lib/metal/kernels/src/fft_steps.metal",
    ], [
        "lib/metal/kernels/gen.py",
        "lib/metal/kernels/src/kernels.h",
        "lib/metal/kernels/src/device.h",
        "lib/metal/kernels/src/fft.h",
        "lib/metal/kernels/src/fft_steps.metal",
    ], STEPS_FAMILY),
    ("lib/metal/kernels/scan_steps.metallib", [
        "lib/metal/kernels/src/scan_steps.metal",
    ], [
        "lib/metal/kernels/gen.py",
        "lib/metal/kernels/src/kernels.h",
        "lib/metal/kernels/src/device.h",
        "lib/metal/kernels/src/tape.h",
        "lib/metal/kernels/src/fold.h",
        "lib/metal/kernels/src/values.h",
        "lib/metal/kernels/src/direct.h",
        "lib/metal/kernels/src/scan_steps.metal",
        "lib/kernel/nx_kernel.h",
        "lib/kernel/nx_kinds.h",
        "lib/kernel/nx_kinds_real.h",
        "lib/kernel/nx_kinds_complex.h",
        "lib/array/nx_dtype.h",
    ], "NX_FAMILY_SCAN_STEPS"),
    *[(f"lib/metal/kernels/loop_{mode}.metallib",
       [f"lib/metal/kernels/src/loop_{mode}.metal"],
       TAPE_SOURCES + [f"lib/metal/kernels/src/loop_{mode}.metal"], family)
      for mode, family in TAPES],
    ("test/metal/support/harness.metallib", [
        "test/metal/support/harness.metal",
    ], [
        "lib/metal/kernels/gen.py",
        "lib/metal/kernels/src/kernels.h",
        "lib/metal/kernels/src/device.h",
        "test/metal/support/harness.metal",
    ], None),
]

KERNELS_ML = "lib/metal/kernels.ml"
HEADER = nx / "lib/metal/kernels/src/kernels.h"


def run(args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True,
                          **kw).stdout


def pinned():
    """Refuses a metal or a metallib of another version than VERSION."""
    for tool, want in [("metal", METAL_VERSION),
                       ("metallib", METALLIB_VERSION)]:
        got = run(["xcrun", "-sdk", "macosx", tool, "--version"])
        first = got.splitlines()[0] if got else ""
        if first != want:
            sys.exit(f"{tool} is {first!r}, not {want!r}: install the Metal "
                     f"toolchain {VERSION} (Xcode 26.3)")


def includes(root):
    return [arg for d in INCLUDES for arg in ("-I", str(root / d))]


# Stamps


def digest(sources):
    """An MD5 of the lines of each file's hex MD5, as fresh.ml computes it."""
    lines = "".join(hashlib.md5((nx / s).read_bytes()).hexdigest() + "\n"
                    for s in sources)
    return hashlib.md5(lines.encode()).hexdigest()


def stamp_name(sources):
    return f"nx_metal_sources_{digest(sources)}"


def stamp(sources):
    """A unit of one empty kernel named after the sources' digest."""
    return f"[[kernel]] void {stamp_name(sources)}() {{}}\n"


# Building


def depends(path, root):
    """The files under [root] that the make rule at [path] names as its
    target's prerequisites, relative to [root]."""
    text = path.read_text().replace("\\\n", " ")
    _, _, prerequisites = text.partition(": ")
    root = root.resolve()
    out = set()
    for name in prerequisites.split():
        p = Path(name).resolve()
        if p.is_relative_to(root):
            out.add(p.relative_to(root).as_posix())
    return out


def build(units, sources, directory, root=nx):
    """The metallib of [units], read under [root], and the stamp of
    [sources]; each unit's textual IR; and the files under [root] the
    units include, themselves among them."""
    d = Path(directory)
    stamp_unit = d / "stamp.metal"
    stamp_unit.write_text(stamp(sources))
    airs, irs, closure = [], [], set()
    for unit in [*map(lambda u: root / u, units), stamp_unit]:
        air = d / f"{unit.stem}.air"
        deps = d / f"{unit.stem}.d"
        subprocess.run([*METAL, *includes(root), "-MD", "-MF", str(deps),
                        "-c", str(unit), "-o", str(air)], check=True)
        closure |= depends(deps, root)
        airs.append(str(air))
        irs.append(run([*METAL, *includes(root), "-S", "-emit-llvm", "-o",
                        "-", str(unit)]))
    lib = d / "out.metallib"
    subprocess.run([*METALLIB, *airs, "-o", str(lib)], check=True)
    return lib.read_bytes(), irs, closure


def copied(files, directory):
    """A root under [directory] holding [files], read under nx, at their
    paths, with every include directory."""
    root = Path(directory) / "elsewhere" / "nx"
    for d in INCLUDES:
        (root / d).mkdir(parents=True, exist_ok=True)
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(nx / f, root / f)
    return root


# The metallib and the IR


# A metallib's header holds, after the function list's offset and size,
# those of its public metadata and of its private metadata.
PUBLIC_AT, PRIVATE_AT = 40, 56


def placed(lib, i, end):
    """The tags of [lib] from [i] to [end] or ENDT, a 4-byte name and a
    16-bit length before each value: each value's (offset, length), by
    tag."""
    fields = {}
    while i < end:
        tag = lib[i:i + 4]
        if tag == b"ENDT":
            break
        n, = struct.unpack_from("<H", lib, i + 4)
        fields[tag] = (i + 6, n)
        i += 6 + n
    return fields


def entries(lib):
    """Each function of the metallib [lib]: where each of its tags' values
    lies, by tag. A metallib's header is followed by its function list: a
    count, then for each function its byte length and its tags."""
    if lib[:4] != b"MTLB":
        sys.exit("not a metallib")
    list_at, = struct.unpack_from("<Q", lib, 24)
    count, = struct.unpack_from("<I", lib, list_at)
    at = list_at + 4
    out = []
    for _ in range(count):
        length, = struct.unpack_from("<I", lib, at)
        out.append(placed(lib, at + 4, at + length))
        at += length
    return out


def tags(lib):
    """Each function of the metallib [lib]: its tags, by tag."""
    return [{tag: lib[i:i + n] for tag, (i, n) in fields.items()}
            for fields in entries(lib)]


def functions(lib):
    """Each function of the metallib [lib], by name: the bytes of its
    module."""
    out = {}
    for fields in tags(lib):
        if b"NAME" not in fields or b"MDSZ" not in fields:
            sys.exit("a function of the metallib has no name or size")
        name = fields[b"NAME"].rstrip(b"\0").decode()
        out[name], = struct.unpack_from("<Q", fields[b"MDSZ"])
    return out


def hashes(lib):
    """Each function of the metallib [lib], by name: its module's hash, in
    upper-case hex, as metal-objdump prints a module's."""
    return {fields[b"NAME"].rstrip(b"\0").decode(): fields[b"HASH"].hex().upper()
            for fields in tags(lib) if b"NAME" in fields and b"HASH" in fields}


def name_of(lib, fields):
    """The name of the function of [lib] whose tags lie at [fields]."""
    i, n = fields[b"NAME"]
    return lib[i:i + n].rstrip(b"\0").decode()


# MTLDataTypeBool, a function constant's type in a metallib's metadata.
BOOL_TYPE = 53
UINT_TYPE = 33
# A function constant's MTLDataType, as a pipelines script names its value's
# type (metal-pipelines-script(5)), and the value's JSON.
VALUE_TYPES = {BOOL_TYPE: ("ConstantBool", bool),
               UINT_TYPE: ("ConstantUInt", int)}


def constants(lib):
    """Each function of the metallib [lib], by name: the (index, type) of
    each function constant it declares, by index, as Metal reads them. A
    function's public metadata, at its OFFT tag's first offset into the
    section, is a byte length and tags; its CNST tag holds a 16-bit count,
    then each constant's name, its MTLDataType, its 16-bit index and a
    byte."""
    public, = struct.unpack_from("<Q", lib, PUBLIC_AT)
    out = {}
    for fields in entries(lib):
        i, _ = fields[b"OFFT"]
        at = public + struct.unpack_from("<Q", lib, i)[0]
        length, = struct.unpack_from("<I", lib, at)
        cs = []
        if b"CNST" in (meta := placed(lib, at + 4, at + 4 + length)):
            i, _ = meta[b"CNST"]
            count, = struct.unpack_from("<H", lib, i)
            i += 2
            for _ in range(count):
                i = lib.index(b"\0", i) + 1
                ty, index = struct.unpack_from("<BH", lib, i)
                cs.append((index, ty))
                i += 4
        out[name_of(lib, fields)] = sorted(cs)
    return out


def kernels_of(ir):
    """Each kernel of the unit's IR [ir]: (threads, parameter bytes), where
    threads is None for a kernel without its attribute and parameter bytes
    None for a kernel with no buffer 0."""
    meta = dict(re.findall(r"^(![0-9]+) = (.*)$", ir, re.M))
    entries = re.search(r"^!air\.kernel = !\{(.*)\}$", ir, re.M)
    out = {}
    for ref in re.findall(r"![0-9]+", entries[1]) if entries else []:
        node = meta[ref]
        name = re.search(r"@([A-Za-z_0-9]+)", node)[1]
        refs = re.findall(r"![0-9]+", node)
        threads, params = None, None
        for r in refs:
            m = re.search(r'"air\.max_work_group_size", i32 ([0-9]+)', meta[r])
            if m:
                threads = int(m[1])
        args = meta[refs[1]] if len(refs) > 1 else ""
        for r in re.findall(r"![0-9]+", args):
            a = meta[r]
            buffer = '"air.buffer"' in a or '"air.indirect_buffer"' in a
            threadgroup = '"air.address_space", i32 3' in a
            if (buffer and not threadgroup
                    and '"air.location_index", i32 0, i32 1' in a):
                m = re.search(r'"air\.arg_type_size", i32 ([0-9]+)', a)
                params = int(m[1]) if m else None
        out[name] = (threads, params)
    return out


def check(path, lib, irs, rows, stamp):
    """Refuses [lib] as the module's doc says; [rows], each kernel's
    (threads, words) by name, or None for the harness, whose kernels are
    checked against no table. Prints each kernel's bytes."""
    kernels = {}
    for ir in irs:
        if re.search(r"^@\S+ = .*addrspace\(3\) global", ir, re.M):
            sys.exit(f"{path}: static threadgroup memory")
        kernels.update(kernels_of(ir))
    kernels.pop(stamp, None)
    sizes = functions(lib)
    if set(sizes) != set(kernels) | {stamp}:
        sys.exit(f"{path}: functions {sorted(set(sizes) ^ set(kernels))} are "
                 "not kernels")
    if rows is not None and set(kernels) != set(rows):
        sys.exit(f"{path}: kernels {sorted(set(kernels) ^ set(rows))} are "
                 "in one of kernels.h's table and the metallib alone")
    print(f"{path}")
    print(f"  {'kernel':<32} {'threads':>7} {'params':>6} {'bytes':>9}")
    for name in sorted(kernels):
        threads, params = kernels[name]
        if rows is not None:
            want_threads, words = rows[name]
            if threads is not None and threads != want_threads:
                sys.exit(f"{path}: {name}: threads {threads}, expected "
                         f"{want_threads}")
            if params != 8 * words:
                sys.exit(f"{path}: {name}: parameter bytes {params}, "
                         f"expected {8 * words}")
        bound = "-" if threads is None else threads
        print(f"  {name:<32} {bound:>7} {params if params else 0:>6} "
              f"{sizes[name]:>9}")
    print(f"  {len(lib)} bytes")


# Cold compiles

# --sizes times each kernel's cold pipeline build on an M1 Max, one of the
# GPUs nx.metal computes on, at whose rates the bound is stated. A
# kernel's build alone may take at most MOST_COLD_MS. Kernels that build
# at once share the CPU, which slows each build up to 1.45 times, and a
# process's first build also starts Metal's compiler, 33-37 ms on an M1
# Max, which no row holds: --sizes prints its time apart. So a call's
# first launch waits for its pipelines at most 1.45 MOST_COLD_MS plus the
# compiler's start, 1.45 x 1030 + 37 = 1531 ms, the start only in a
# process's first call.
COLD_GPU = "Apple M1 Max"
MOST_COLD_MS = 1030
COLD_ROUNDS = 3
COLD_SOURCE = Path(__file__).resolve().parent / "cold.m"
CLANG = ["xcrun", "-sdk", "macosx", "clang", "-fobjc-arc", "-O2", "-Wall",
         "-Werror", "-framework", "Foundation", "-framework", "Metal"]
COLD_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" \
"http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key>
  <string>{}</string>
</dict>
</plist>
"""

# The record of cold builds: a row a build, which --sizes writes.
COLD_RECORD = "lib/metal/kernels/cold.tsv"
COLD_COLUMNS = ["kernel", "values", "ms", "spread", "kib", "module",
                "machine", "load", "date"]
# A row's module hash is the first MODULE_DIGITS digits of its function's.
MODULE_DIGITS = 16
# --sizes prints the slowest SIZES_SHOWN builds; the record holds them all.
SIZES_SHOWN = 60
# The keys a plan may launch, the specialised steps' and the
# interpreters', as fft_keys.exe and loop_keys.exe print them and runtest
# checks: a line each, a kernel's function, then its constants' values by
# index.
KEYS = ["lib/metal/kernels/fft_keys.txt", "lib/metal/kernels/loop_keys.txt"]

# The code Metal compiles for an M1 Max's GPU, by the toolchain's metal-tt
# offline, which --sizes prints as a guide beside each build's time.
SIZES_ARCH = "applegpu_g13s"
METAL_TT = ["xcrun", "-sdk", "macosx", "metal-tt"]
OBJDUMP = ["xcrun", "-sdk", "macosx", "metal-objdump"]


def code_sizes(lib, names):
    """Each kernel of [names] in the metallib [lib], by name: the bytes of
    its SIZES_ARCH code, from an archive of their pipelines that metal-tt
    compiles offline. The archive's objects name their modules, whose
    hashes are the metallib's functions' HASH tags."""
    if not names:
        return {}
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        source, archive, spec = (d / "in.metallib", d / "out.metallib",
                                 d / "pipelines.mtlp-json")
        source.write_bytes(lib)
        spec.write_text(json.dumps({
            "libraries": {"paths": [{"label": "nx", "path": str(source)}]},
            "pipelines": {"compute_pipelines": [
                {"compute_function": f"alias:nx#{n}",
                 "support_indirect_command_buffers": True} for n in names]}}))
        run([*METAL_TT, "-arch", SIZES_ARCH, str(source), str(spec), "-o",
             str(archive)])
        modules = run([*OBJDUMP, "--build-table=module", str(archive)])
        objects = run([*OBJDUMP, "--build-table=object", str(archive)])
    module_hash = dict(re.findall(r"^\[(\d+)\]\s+([0-9A-F]{64})\s", modules,
                                  re.M))
    by_hash = {h: name for name, h in hashes(lib).items()}
    out = {}
    for module, size in re.findall(
            r"^\[\d+\]\s+(\d+)\s+\d+\s+\(file offset:\d+, size:(\d+)\)",
            objects, re.M):
        name = by_hash.get(module_hash.get(module))
        if name is None:
            sys.exit(f"{SIZES_ARCH}: an object of module {module} is no "
                     "kernel's")
        out[name] = out.get(name, 0) + int(size)
    if set(out) != set(names):
        sys.exit(f"{SIZES_ARCH}: no code for {sorted(set(names) - set(out))}")
    return out


def first_private(lib, name):
    """[lib] with the function [name]'s private metadata read from the
    section's first entry, which must hold the same bytes as its own. A
    function's OFFT tag holds its private metadata's offset into the
    section second, an entry of a byte length and its tags. This works
    around a bug of the applegpu-nt that metal-tt runs, at the toolchain's
    VERSION, 32023.864: it finds a specialised function's entry only among
    the section's first ones and stops on another, though Metal reads
    each, at loop_map_tiled's, the fourth of six, with "cannot find
    private metadata at offset '24'"."""
    private, = struct.unpack_from("<Q", lib, PRIVATE_AT)

    def entry(offset):
        length, = struct.unpack_from("<I", lib, private + offset)
        return lib[private + offset:private + offset + 4 + length]

    fields = next(f for f in entries(lib) if name_of(lib, f) == name)
    i, _ = fields[b"OFFT"]
    offset, = struct.unpack_from("<Q", lib, i + 8)
    if entry(offset) != entry(0):
        sys.exit(f"{name}: its private metadata is not the first "
                 "function's, so metal-tt cannot specialise it")
    out = bytearray(lib)
    struct.pack_into("<Q", out, i + 8, 0)
    return bytes(out)


def specialised_size(lib, name, values, types):
    """The bytes of SIZES_ARCH code of the kernel [name] of the metallib
    [lib] specialised by [values], each constant's (index, value), at its
    MTLDataType in [types], by index: the archive holds that one
    pipeline."""
    def given(i, v):
        ty, value = VALUE_TYPES[types[i]]
        return {"id_type": "FunctionConstantIndex", "id": {"data": i},
                "value_type": ty, "value": {"data": value(v)}}

    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        source, archive, spec = (d / "in.metallib", d / "out.metallib",
                                 d / "pipelines.mtlp-json")
        source.write_bytes(first_private(lib, name))
        spec.write_text(json.dumps({
            "libraries": {
                "paths": [{"label": "nx", "path": str(source)}],
                "specialized_functions": [{
                    "label": "nxc", "function": f"alias:nx#{name}",
                    "constant_values": [given(i, v) for i, v in values]}]},
            "pipelines": {"compute_pipelines": [
                {"compute_function": f"alias:nxc#{name}",
                 "support_indirect_command_buffers": True}]}}))
        run([*METAL_TT, "-arch", SIZES_ARCH, str(source), str(spec), "-o",
             str(archive)])
        objects = run([*OBJDUMP, "--build-table=object", str(archive)])
    return sum(int(s) for s in
               re.findall(r"\(file offset:\d+, size:(\d+)\)", objects))


def user_cache():
    return Path(run(["getconf", "DARWIN_USER_CACHE_DIR"]).strip())


def cold_round(source, directory, lib, warm, names, down):
    """One run of the timer cold.m, [source], over [names] of the metallib
    at [lib], after a build of [warm]: that build's ms, which starts
    Metal's compiler; each other build's, by (name, values); and the
    values of the constants each build's function declares, by (name,
    values). Each kernel's values go from the last down if [down]. The
    timer is linked with a bundle identifier of its own, so Metal's cache
    for it starts empty and holds no build that could serve one warm; the
    cache is deleted after."""
    d = Path(directory)
    bundle = f"org.raven.nx-metal-cold.{uuid.uuid4().hex}"
    cache = user_cache() / bundle
    if cache.exists():
        sys.exit(f"{cache} exists before its run")
    plist, exe = d / "Info.plist", d / "cold"
    plist.write_text(COLD_PLIST.format(bundle))
    run([*CLANG, str(source), "-o", str(exe),
         f"-Wl,-sectcreate,__TEXT,__info_plist,{plist}"])
    try:
        r = subprocess.run([str(exe), *(["-r"] if down else []), str(lib),
                            warm, *names],
                           capture_output=True, text=True)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    if r.returncode:
        sys.exit(r.stderr.strip())
    lines = [line.split("\t") for line in r.stdout.splitlines()]
    if lines[0][1] != COLD_GPU:
        sys.exit(f"the GPU is {lines[0][1]!r}, not {COLD_GPU!r}, at whose "
                 "rates the bound is stated")
    builds = lines[2:]
    return (float(lines[1][1]), {(n, v): float(ms) for ms, n, v, _ in builds},
            {(n, v): d for _, n, v, d in builds})


def machine():
    """The Mac and its system, as a row of the record names them."""
    model = run(["sysctl", "-n", "hw.model"]).strip()
    version = run(["sw_vers", "-productVersion"]).strip()
    build = run(["sw_vers", "-buildVersion"]).strip()
    return f"{model} macOS {version} ({build})"


def read_record():
    """The record's rows, each a dict of COLD_COLUMNS, by (kernel,
    values); none if it does not exist."""
    path = nx / COLD_RECORD
    if not path.exists():
        return {}
    lines = path.read_text().splitlines()
    if not lines or lines[0].split("\t") != COLD_COLUMNS:
        sys.exit(f"{path}: its header is not {' '.join(COLD_COLUMNS)}")
    rows = {}
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) != len(COLD_COLUMNS):
            sys.exit(f"{path}: a row of {len(fields)} fields: {line!r}")
        row = dict(zip(COLD_COLUMNS, fields))
        rows[(row["kernel"], row["values"])] = row
    return rows


def write_record(rows):
    """Writes [rows], by (kernel, values), to the record, in that order."""
    out = ["\t".join(COLD_COLUMNS)]
    out += ["\t".join(rows[k][c] for c in COLD_COLUMNS) for k in sorted(rows)]
    (nx / COLD_RECORD).write_text("\n".join(out) + "\n")


def keys():
    """Each key of KEYS' files, in their order: its kernel and its values,
    "0=4096,1=256,...", which cold.m reads as rig does: each constant its
    function declares takes its index's value."""
    out = []
    for path in KEYS:
        for line in (nx / path).read_text().splitlines():
            name, *values = line.split(" ")
            out.append((name,
                        ",".join(f"{i}={v}" for i, v in enumerate(values))))
    return out


def stale_builds(builds, record, modules):
    """The builds of [builds] whose rows of [record] are missing or stale
    against [modules], each function's module hash by name: a kernel's
    whose values cold.m enumerates, [(name, None)], where its rows' module
    is not its function's; a key's, [(name, values)], where it has no row
    or one of another module."""
    held = {}
    for (n, _), row in record.items():
        held.setdefault(n, set()).add(row["module"])

    def fresh(n, v):
        h = modules[n][:MODULE_DIGITS]
        if v is None:
            return held.get(n) == {h}
        row = record.get((n, v))
        return row is not None and row["module"] == h

    return [(n, v) for n, v in builds if not fresh(n, v)]


def values_of(text):
    """The (index, value) pairs of the timer's [text]: "-" or "0=1,2=0"."""
    if text == "-":
        return ()
    return tuple(tuple(map(int, p.split("="))) for p in text.split(","))


def planned(builds, declares):
    """Each build cold.m makes of [builds], by (name, values) as it prints
    them, the values of the constants its function declares, as cold.m
    prints them: a kernel alone, [(name, None)], at each value of its bool
    constants, "-" for none; a key at its values, each constant taking its
    index's. [declares] holds each function's constants, by name."""
    out = {}
    for n, v in builds:
        cs = declares[n]
        if v is None:
            if any(ty != BOOL_TYPE for _, ty in cs):
                sys.exit(f"{n}: a constant is no bool, so no value of it "
                         "is cold.m's to list")
            if not cs:
                out[(n, "-")] = "-"
                continue
            for k in range(1 << len(cs)):
                text = ",".join(f"{i}={(k >> j) & 1}"
                                for j, (i, _) in enumerate(cs))
                out[(n, text)] = text
            continue
        given = dict(values_of(v))
        missing = [i for i, _ in cs if i not in given]
        if missing:
            sys.exit(f"{n}: the key {v} gives no value of constants "
                     f"{missing}")
        out[(n, v)] = ",".join(f"{i}={given[i]}" for i, _ in cs) or "-"
    return out


def sizes(families, chosen, stale, count):
    """Prints, for each build that [chosen] names, by its kernel's name or
    its family's (every build if [chosen] is empty), and, if [stale], whose
    rows of the record are missing or stale, the first [count] of them if
    it is not None, its median cold build over COLD_ROUNDS runs, their
    spread, and its code, the slowest first, then each family's sums;
    writes those builds' rows of the record; fails if a median passes
    MOST_COLD_MS. A build is a library kernel's, at each value of its
    constants, or a keyed kernel's key of KEYS. [families] holds each
    kernel's family name, by name."""
    unknown = [c for c in chosen
               if c not in families and c not in families.values()]
    if unknown:
        sys.exit(f"no kernel or family named {' '.join(unknown)}")
    paths = {holds: path for path, _, _, holds in METALLIBS
             if holds is not None}
    keyed = {n for n, f in families.items() if f in paths}
    every_key = keys()
    strays = sorted({n for n, _ in every_key} - keyed)
    if strays:
        sys.exit(f"{' '.join(KEYS)}: keys of {' '.join(strays)}, no keyed "
                 "kernel")
    libs = {holds: (nx / path).read_bytes() for holds, path in paths.items()}
    modules = {}
    for lib in libs.values():
        modules.update(hashes(lib))
    missing = sorted(set(families) - set(modules))
    if missing:
        sys.exit(f"no module hash for {' '.join(missing)}")
    listed = set(every_key)
    record = {k: row for k, row in read_record().items()
              if k[0] in families and (k[0] not in keyed or k in listed)}
    every = [(n, None) for n in sorted(families) if n not in keyed]
    every += every_key
    builds = [(n, v) for n, v in every
              if not chosen or n in chosen or families[n] in chosen]
    if stale:
        builds = stale_builds(builds, record, modules)
    if count is not None:
        builds = builds[:count]
    declares = {}
    for lib in libs.values():
        declares.update(constants(lib))
    made = planned(builds, declares)
    # The code first: it needs no GPU, so a failure costs no timed round.
    library = libs[LIBRARY]
    plain = [n for (n, v) in made if v == "-"]
    code = {(n, "-"): kib for n, kib in code_sizes(library, plain).items()}
    for (n, v), values in made.items():
        if v == "-" or families[n] == STEPS_FAMILY:
            continue
        lib = libs[families[n]] if n in keyed else library
        code[(n, v)] = specialised_size(lib, n, values_of(values),
                                        dict(declares[n]))
    load = os.getloadavg()[0]
    host = machine()
    date = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%MZ")
    start = time.monotonic()
    times = {}
    declared = {}
    starts = []
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        for holds in libs:
            args = [n if v is None else f"{n}:{v}" for n, v in builds
                    if families[n] == holds
                    or (holds == LIBRARY and n not in keyed)]
            if not args:
                continue
            lib = d / f"{holds}.metallib"
            lib.write_bytes(libs[holds])
            warm = next(n for n in functions(libs[holds])
                        if n.startswith("nx_metal_sources_"))
            for i in range(COLD_ROUNDS):
                down = i % 2 == 1
                order = args[::-1] if down else args
                begun, builds_ms, given = cold_round(COLD_SOURCE, d, lib,
                                                     warm, order, down)
                starts.append(begun)
                declared.update(given)
                for key, ms in builds_ms.items():
                    times.setdefault(key, []).append(ms)
    timed = time.monotonic() - start
    if declared != made:
        odd = sorted(set(declared.items()) ^ set(made.items()))
        sys.exit(f"cold.m's builds and their constants are not those the "
                 f"metallibs declare: {odd[:4]}")
    out = []
    for (n, v), ms in times.items():
        ms = sorted(ms)
        median = ms[len(ms) // 2]
        kib = code[(n, v)] / 1024 if (n, v) in code else None
        out.append((median, (ms[-1] - ms[0]) / median, kib, n, v))
    out.sort(key=lambda b: -b[0])
    whole = {n for n, v in builds if v is None}
    record = {k: row for k, row in record.items() if k[0] not in whole}
    for median, spread, kib, n, v in out:
        record[(n, v)] = dict(zip(COLD_COLUMNS, [
            n, v, f"{median:.1f}", f"{spread:.3f}",
            "-" if kib is None else f"{kib:.1f}",
            modules[n][:MODULE_DIGITS], host, f"{load:.2f}", date]))
    write_record(record)
    print(f"cold builds on an {COLD_GPU}, median of {COLD_ROUNDS}, and "
          f"{SIZES_ARCH} code (none for a step's key)")
    print(f"  {'kernel':<36} {'family':<28} {'ms':>7} {'spread':>6} "
          f"{'KiB':>7}  values")
    for median, spread, kib, n, v in out[:SIZES_SHOWN]:
        k = "-" if kib is None else f"{kib:.1f}"
        print(f"  {n:<36} {families[n]:<28} {median:>7.1f} {spread:>6.1%} "
              f"{k:>7}  {v}")
    if len(out) > SIZES_SHOWN:
        print(f"  ... {len(out) - SIZES_SHOWN} faster builds in "
              f"{COLD_RECORD}")
    sums = {}
    for median, _, kib, n, _ in out:
        c, ms, k = sums.get(families[n], (0, 0, 0))
        sums[families[n]] = (c + 1, ms + median, k + (kib or 0))
    print(f"  {'family':<36} {'builds':>7} {'s':>7} {'KiB':>7}")
    for f in sorted(sums, key=lambda f: -sums[f][1]):
        c, ms, kib = sums[f]
        print(f"  {f:<36} {c:>7} {ms / 1000:>7.2f} {kib:>7.1f}")
    print(f"  {len(out)} builds timed in {timed:.0f} s at load {load:.2f}, "
          f"written to {COLD_RECORD}")
    if starts:
        print(f"  a process's first build, which starts Metal's compiler: "
              f"{min(starts):.1f} to {max(starts):.1f} ms over "
              f"{len(starts)} processes")
    left = stale_builds(every, record, modules)
    if left:
        print(f"  the record lacks or holds stale rows of {len(left)} "
              "kernels and keys, of "
              + " ".join(sorted({families[n] for n, _ in left})))
    over = [f"{n}" + ("" if v == "-" else f"[{v}]")
            for median, _, _, n, v in out if median > MOST_COLD_MS]
    if over:
        sys.exit(f"{len(over)} builds take more than {MOST_COLD_MS} ms cold "
                 f"on an {COLD_GPU}: {' '.join(over)}")


# kernels.ml

PREAMBLE = """(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Generated by kernels/gen.py from kernels/src/kernels.h; do not edit.
   Regenerate it from the repository root with
   [uv run packages/nx/lib/metal/kernels/gen.py].

   kernels.h as the host plans with it: the metallib's kernels, in
   NX_METAL_KERNELS's order, each with its family, its group's threads and
   its parameters' words; the cast kernel of each source and target dtype
   code, of the source's class and the target's width
   (NX_METAL_CAST_KERNELS); and each constant of its enumerations,
   the words' indices among them, NX_COPY_DST as [copy_dst]. *)
"""

KEYWORDS = set("""and as assert begin class constraint do done downto else end
    exception external false for fun function functor if in include inherit
    initializer lazy let match method module mutable new nonrec object of open
    or private rec sig struct then to true try type val virtual when while
    with mod land lor lxor lsl lsr asr effect""".split())


def preprocess(source):
    return run([*METAL, "-I", str(HEADER.parent), "-E", "-P", "-x",
                "metal", "-"], input=source)


def table():
    """NX_METAL_KERNELS's rows, each a list of its arguments."""
    text = preprocess('#include "kernels.h"\n#define ROW(...) NX_ROW_ '
                      '__VA_ARGS__ NX_ROW_END_\nNX_METAL_KERNELS(ROW)\n')
    return [[a.strip() for a in row.split(",")]
            for row in re.findall(r"NX_ROW_ (.*?) NX_ROW_END_", text, re.S)]


def listed(call):
    """The items of a list macro's call, such as NX_CAST_TARGETS_8(L)."""
    text = preprocess('#include "kernels.h"\n#define L(x) NX_ROW_ x NX_ROW_END_\n'
                      + call + "\n")
    return [a.strip() for a in re.findall(r"NX_ROW_ (.*?) NX_ROW_END_", text,
                                          re.S)]


def casts():
    """NX_METAL_CAST_KERNELS's rows: name, class and width; each class of
    tables' sources and each width's targets."""
    text = preprocess('#include "kernels.h"\n#define ROW(X, name, k, e, w) '
                      'NX_ROW_ name, k, w NX_ROW_END_\n'
                      'NX_METAL_CAST_KERNELS(ROW, 0)\n')
    rows = [[a.strip() for a in row.split(",")]
            for row in re.findall(r"NX_ROW_ (.*?) NX_ROW_END_", text, re.S)]
    classes = {"NX_CAST_BYTES": listed("NX_CAST_BYTE_SOURCES(L)"),
               "NX_CAST_NIBBLES": listed("NX_CAST_NIBBLE_SOURCES(L)")}
    widths = {w: listed(f"NX_CAST_TARGETS_{w}(L)") for w in (8, 16, 32, 64)}
    return rows, classes, widths


def cast_match(rows, classes, widths, code):
    """kernels.ml's [cast]: each source code and target code to the
    kernel of the source's class and the target's width, a cast into the
    source's own dtype to none."""
    arms = []
    for name, k, w in rows:
        sources = classes.get(k, [k])
        targets = widths[int(w)]
        s = " | ".join(str(code[x]) for x in sources)
        t = " | ".join(str(code[x]) for x in targets)
        arms.append(f"    | ({s}), ({t}) -> Some {constructor(name)}\n")
    return ("let cast s t =\n  if s = t then None\n  else\n"
            "    match (s, t) with\n" + "".join(arms) + "    | _ -> None\n")


def enumerators():
    """The constants of kernels.h's anonymous enumerations, in order."""
    text = preprocess('#include "kernels.h"\n')
    names = []
    for body in re.findall(r"enum\s*\{([^}]*)\}", text):
        for item in body.split(","):
            name = item.split("=")[0].strip()
            if name:
                if not re.fullmatch(r"NX_[A-Z0-9_]+", name):
                    sys.exit(f"kernels.h: constant {name} is not NX_ and "
                             "upper case")
                names.append(name)
    return names


def mode_flags():
    """The names of NX_LOOP_MODE's flags: the constants of the enumeration
    that holds NX_LOOP_WIDE, and every NX_LOOP_ constant defined as a
    shift of 1, wherever it lies."""
    text = preprocess('#include "kernels.h"\n')
    flags = []
    for body in re.findall(r"enum\s*\{([^}]*)\}", text):
        items = [[x.strip() for x in item.split("=", 1)]
                 for item in body.split(",") if item.strip()]
        mode = any(i[0] == "NX_LOOP_WIDE" for i in items)
        for i in items:
            shift = len(i) == 2 and re.match(r"\(?\s*1u?\s*<<", i[1])
            if i[0].startswith("NX_LOOP_") and (mode or shift):
                flags.append(i[0])
    return flags


def check_flags(value):
    """Refuses NX_LOOP_MODE's flags unless each is one bit past v's 8 and
    no two are one: a merge can keep two definitions of one bit."""
    flags = mode_flags()
    seen = {}
    for f in flags:
        v = value[f]
        if v < 256 or v & (v - 1) != 0:
            sys.exit(f"kernels.h: mode flag {f} = {v} is not one bit past "
                     "v's 8")
        if v in seen:
            sys.exit(f"kernels.h: mode flags {seen[v]} and {f} are both {v}")
        seen[v] = f


def values(exprs):
    """The values of the constant expressions [exprs], as metal compiles
    them into an array of the device's IR."""
    source = ('#include "nx_dtype.h"\n#include "kernels.h"\nextern "C" '
              'constant long nx_metal_values[] = {\n' +
              "".join(f"  (long)({e}),\n" for e in exprs) + "};\n")
    ir = run([*METAL, *includes(nx), "-S", "-emit-llvm", "-x",
              "metal", "-o", "-", "-"], input=source)
    m = re.search(r"@nx_metal_values = .*?\[(\d+) x i64\] (\[.*?\]|"
                  r"zeroinitializer)", ir)
    if m is None or int(m[1]) != len(exprs):
        sys.exit("kernels.h: no array of the constants in metal's IR")
    if m[2] == "zeroinitializer":
        return [0] * len(exprs)
    return [int(v) for v in re.findall(r"i64 (-?\d+)", m[2])]


def constant_name(name):
    lower = name.removeprefix("NX_").lower()
    return lower + "_" if lower in KEYWORDS else lower


def constructor(name):
    return name[0].upper() + name[1:]


def kernels_ml():
    """kernels.ml's text; each kernel's (threads, words) by name, by the
    metallib that holds it, its keyed family's name or LIBRARY; and each
    kernel's family, by name, as its NX_FAMILY_ constant's name."""
    rows = table()
    if any(len(r) != 4 for r in rows):
        sys.exit("kernels.h: a row of NX_METAL_KERNELS is not "
                 "X(name, family, threads, words)")
    names = enumerators()
    cast_rows, classes, widths = casts()
    listed_codes = sorted({x for r in cast_rows for x in r[1:2]}
                          | {x for l in classes.values() for x in l}
                          | {x for l in widths.values() for x in l})
    numbers = values(names + [c for r in rows for c in r[1:]] + listed_codes)
    value = dict(zip(names, numbers))
    check_flags(value)
    columns = numbers[len(names):len(names) + 3 * len(rows)]
    code = dict(zip(listed_codes, numbers[len(names) + 3 * len(rows):]))
    facts = {r[0]: tuple(columns[3 * i:3 * i + 3]) for i, r in enumerate(rows)}
    out = [PREAMBLE, "(* Kernels *)\n"]
    out.append("type t =\n" + "".join(f"  | {constructor(r[0])}\n"
                                       for r in rows))
    out.append("let all =\n  [|\n" + "".join(f"    {constructor(r[0])};\n"
                                            for r in rows) + "  |]\n")
    for what, f in [("index", lambda i, r: str(i)),
                    ("name", lambda i, r: f'"{r[0]}"'),
                    ("family", lambda i, r: str(facts[r[0]][0])),
                    ("threads", lambda i, r: str(facts[r[0]][1])),
                    ("words", lambda i, r: str(facts[r[0]][2]))]:
        out.append(f"let {what} = function\n" + "".join(
            f"  | {constructor(r[0])} -> {f(i, r)}\n"
            for i, r in enumerate(rows)))
    out.append(cast_match(cast_rows, classes, widths, code))
    out.append("(* Constants *)\n")
    seen = set()
    for name in names:
        ocaml = constant_name(name)
        if ocaml in seen:
            sys.exit(f"kernels.h: two constants named {ocaml}")
        seen.add(ocaml)
        v = value[name]
        out.append(f"let {ocaml} = {v if v >= 0 else f'({v})'}")
    text = "\n".join(out) + "\n"
    family_name = {value[n]: n for n in names if n.startswith("NX_FAMILY_")}
    families = {name: family_name[family]
                for name, (family, _, _) in facts.items()}
    keyed = {holds for _, _, _, holds in METALLIBS
             if holds not in (None, LIBRARY)}
    rows = {}
    for name, (_, threads, words) in facts.items():
        holds = families[name] if families[name] in keyed else LIBRARY
        rows.setdefault(holds, {})[name] = (threads, words)
    return text, rows, families


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true",
                       help="fail if a committed file differs; write nothing")
    modes.add_argument("--sizes", action="store_true",
                       help="time each kernel's cold build on an "
                       f"{COLD_GPU}, print its GPU code beside it, and fail "
                       f"past {MOST_COLD_MS} ms; write their rows of "
                       f"{COLD_RECORD}")
    parser.add_argument("--stale", action="store_true",
                        help="with --sizes, time only the builds whose rows "
                        "of the record are missing or stale")
    parser.add_argument("--count", type=int, metavar="N",
                        help="with --sizes, time only the first N builds")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="with --sizes, the kernels or families to time "
                        "(default: every kernel)")
    args = parser.parse_args()
    if not args.sizes and (args.names or args.stale
                           or args.count is not None):
        parser.error("a NAME, --stale or --count goes with --sizes")
    if args.count is not None and args.count < 1:
        parser.error("--count takes a positive N")
    pinned()
    text, rows, families = kernels_ml()
    if args.sizes:
        sizes(families, args.names, args.stale, args.count)
        return
    built = {KERNELS_ML: text.encode()}
    for path, units, sources, holds in METALLIBS:
        with tempfile.TemporaryDirectory() as directory:
            lib, irs, closure = build(units, sources, directory)
        missing = sorted(closure - set(sources))
        if missing:
            sys.exit(f"{path}: its stamp's sources lack {missing}, which "
                     "its units include")
        with tempfile.TemporaryDirectory() as directory:
            root = copied(closure, directory)
            again, _, _ = build(units, sources, directory, root)
        if lib != again:
            sys.exit(f"{path}: builds from two directories differ")
        check(path, lib, irs, rows.get(holds), stamp_name(sources))
        built[path] = lib
    stale = []
    for path, blob in built.items():
        target = nx / path
        if target.exists() and target.read_bytes() == blob:
            continue
        stale.append(path)
        if not args.check:
            target.write_bytes(blob)
    for path in stale:
        print(f"packages/nx/{path} {'differs' if args.check else 'written'}")
    if args.check and stale:
        sys.exit("regenerate with: uv run packages/nx/lib/metal/kernels/gen.py")


if __name__ == "__main__":
    main()
