# nx.metal's metallib

`src/` holds nx.metal's device code, in the Metal Shading Language.
`gen.py` compiles it, and the Metal suite's harness
(`test/metal/support/harness.metal`), to the metallibs the library and
the suite embed, and writes `../kernels.ml`, the facts of `src/kernels.h`
the host plans with. The metallibs and `kernels.ml` are committed, so a
checkout without the toolchain builds nx.metal, and the library has no
C: rig makes every Metal call.

Regenerate them after changing the device code, the headers it reads or
`gen.py`, and check them, from the repository root:

```
uv run packages/nx/lib/metal/kernels/gen.py
uv run packages/nx/lib/metal/kernels/gen.py --check
```

The toolchain is Xcode's Metal toolchain at version 32023.864, through
`xcrun -sdk macosx`. `gen.py` refuses a `metal` or a `metallib` of
another version, since another compiler gives other bytes and may give
other bits. Every unit compiles as MSL 3.2 for macOS 15, rig's floor,
with `-fno-fast-math` and `-ffp-contract=off`, warnings as errors, and
`src/device.h` adds `#pragma METAL fp contract(off)`: no product fuses
into a sum the source does not write as an `fma`. `metallib` links a
library's units into one metallib.

A kernel that reads function constants is specialised: Metal builds its
pipeline for a key, the constants' values, which a plan chooses, so the
pipeline compiles only the code the plan's calls run. Each family of
them is a metallib of its own, which rig loads behind a key's values:
the transforms' steps (`fft_steps.metallib`), the direct scans
(`scan_steps.metallib`) and the loops' interpreters, one metallib a mode
(`loop_map`, `loop_reduce`, `loop_scan`, `loop_network`), each a unit
that includes `src/loop.h`. An interpreter's key holds the classes of
kinds its tape holds (complex64's binary kinds and negation, its other
unary kinds, 64-bit integers' kinds, float32's costly kinds) and, for a
scan, how it folds its chain; a direct reduction's, its terms' compute
type and width; a direct scan's, its term's form, its reduction and its
loads' dtypes. The library's kernels read no constant.

A kernel reads its parameters as a struct of 64-bit fields at
`[[buffer(0)]]`, whose size Metal states, so rig checks each launch's
parameters against it. A field that addresses a buffer is a pointer into
the device or the constant address space: the struct is then an argument
buffer, whose pointers rig writes as GPU addresses. The Metal Shading
Language defines that (§2.13, "argument buffers extend the basic buffer
types to include pointers (buffers)"; §5.2 lists a constant buffer as "a
pointer or reference to any data type in the constant address space"),
and it defines no cast of an integer to a pointer. The address rig writes
is the buffer's `MTLBuffer.gpuAddress` plus the ref's offset, which
Metal's API defines. A table that changes from call to call, as a copy's
axes, lives in the struct, within rig's 256 bytes of parameters a
launch; past them, and for a table of the program, it is a constant
buffer the struct points to.
`NX_FIELD` checks each field's offset against its word's index.

Before it writes a metallib, `gen.py` reads each unit's IR and refuses
static threadgroup memory (a group's threadgroup memory is its one
dynamic binding, of the bytes its launch states), and, for the library,
a kernel whose parameter bytes differ from its row of `kernels.h`, whose
`max_total_threads_per_threadgroup`, where it states one, differs from
its row's threads, or a kernel the table lacks or a row the metallib
lacks. A kernel that states no bound lets its registers set its
pipeline's limit, which `nx_metal.ml` reads when it resolves the kernel
and fails on where it is under the row's threads. It prints each
kernel's bytes in the metallib and each metallib's total.

`kernels.ml` comes from the pinned `metal`: its preprocessor expands the
kernel table (`NX_METAL_KERNELS`) and the enumerations, and the values of
their constants come from a constant array it compiles to IR. A name
follows the header's: `NX_COPY_DST` is `copy_dst`.

`metal` and `metallib` give the same bytes on every run and from any
directory: `gen.py` builds each metallib twice, the second time from a
copy of its sources under another directory, and refuses one whose
builds differ, and `--check` builds every metallib and `kernels.ml` in
memory and fails if any differs from the committed file. The dune build
checks something weaker in every tree: each metallib holds an empty
kernel named after its sources' digest, and `fresh.ml` refuses a
metallib whose kernel does not match today's sources. The sources a
stamp covers are listed by hand in `gen.py` and the dune rules, so
`gen.py` refuses a unit that includes, outside the SDK, a file its stamp
does not cover, from the dependencies `metal -MD` reports.

`gen.py --sizes` bounds a first call: it times each kernel's cold
pipeline build on an M1 Max, at each value of its function constants,
and fails past 1.03 s. A specialised kernel's values are the keys a plan
may launch: `fft_keys.exe` and `loop_keys.exe` print them from the
planners into `fft_keys.txt` and `loop_keys.txt`, which runtest checks
and `dune promote` updates.
`cold.m`, a program `gen.py` compiles with `xcrun clang`, makes the
builds as rig makes them, once a process, each process with a bundle
identifier of its own, so Metal's cache serves none of them warm.
Beside each time it prints a library kernel's GPU code from `metal-tt`,
a guide only. A process's first build also starts Metal's compiler,
which no row holds: 33-37 ms on an M1 Max, once a process. Builds that
share the CPU slow each other up to 1.45 times, so a first launch waits
for its pipelines at most 1.45 x 1.03 s plus the compiler's start,
1.53 s, the start only in a process's first call.
The times are the CPU's: a figure is the machine's own on AC power with
a 1-minute load under 4 and an idle GPU.

Each timed build is a row of `cold.tsv`: its median, spread, code, its
function's module hash, the machine, the load and the date. A row whose
module hash is not its function's in the committed metallib is stale. A
change re-times the builds it makes stale, `gen.py --sizes --stale`, by
families and `--count N` so that each run fits the time given to it.

The library's metallib is 7,926,930 bytes (copy 4,736, copy_8 to copy_64
4,448 to 4,464 each, copy_run 4,544, copy_rows 8,320, copy_rows_wide
8,192, copy_step_8 to copy_step_64 7,136 to 7,200 each, zero 3,552,
widen 9,728; the casts' 50 kernels 7,536 to 18,480 each, a byte source
class's with its tables; the contraction's 354 kernels 4.0 MB, the
spectral routines' 89 0.75 MB, attention's 27 0.64 MB, the transforms'
35 0.26 MB, the sorts' 40 0.49 MB, the matrix routines' 15 0.22 MB, the
gathers, assemblies and folds' 11 (fold 6, runs 3, move 2) 0.1 MB, the
loops the rest, of which the flat direct maps of 32 bits take 12,784 and
19,520); the interpreters', 508,622 for maps, 580,848 for reductions,
351,143 for scans and 332,449 for networks; the transforms' steps',
280,817; the direct scans', 134,653; the harness's, 16,555.
