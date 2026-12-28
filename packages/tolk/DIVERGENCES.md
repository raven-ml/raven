# Divergences from tinygrad

tolk follows the tinygrad commit `TINYGRAD` in `test/gen/generate.py` pins. This
file lists every place where it does something else. An entry is admitted
for one of five reasons only:

- **(a) an OCaml constraint:** acyclic modules, static types, the GC, domains;
- **(b) a named consumer:** a raven call site that fails without it;
- **(c) the executor's contract:** rig's devices, submissions and programs,
  which `tolk.engine` drives with the compiler's output;
- **(d) measured speed:** of a named raven workload, pinned by a bench row on
  fudge whose baseline would catch the regression;
- **(e) correctness:** a divergence that keeps correctness where tinygrad
  computes a wrong value or does not terminate, pinned by a test, stays
  without a consumer (`docs/dev/design.md`: correctness is never traded).

Taste, speed without such a measurement, "the old tolk did it" and the
maintainer's call alone are not reasons. A speed measured only on another
machine is marked "to re-measure on fudge" until a fudge row holds it. An
entry whose reason has lapsed says "Reason: none" until it goes or is
redesigned. A difference in numerics also needs a failing rune test, since
nx semantics belong in rune's lowering, unless it keeps correctness (e).

NaNs follow nx's rule. A NaN result is some NaN, its sign and payload
unspecified, and it is signalling only where an operand is a signalling NaN.
A move (a load, a store, a copy, a selection, a bitcast) and a negation keep a
NaN's bits. A NaN's bits are a reason for an entry only where a move or a
negation fixes them.

Each entry gives the tinygrad file and symbol at the pinned commit, the tolk
module and symbol (`Fusion.stays_stored`), what differs, its reason, and the
test that pins it. tolk, and any other raven code, is cited by module and
symbol, tinygrad by file and symbol, never by line, since lines move with every
change; `test/gen/record.py entries` checks that they exist. An entry whose test
does not exist yet names the layer that brings it; the entry is rejected at that
layer's review if the test is still missing. An entry goes when its reason goes.
Entries are in the order of their numbers, and a number is never reused, since
commits cite them: that of an entry that goes joins the list below. In an entry
that others were merged into, each part keeps its own reason and pins. Keeping
only part of a file is scope, recorded under Exclusions in `README.md`, not a
divergence.

The numbers that no entry has any more: 1, 2, 7, 10, 14, 15, 16, 18, 19, 20, 21,
22, 23, 30, 34, 35, 36, 37, 38, 39, 40, 42, 43, 45, 46, 48, 51, 52, 58, 61, 62,
65, 66, 67, 68, 69, 70, 71, 72, 76, 78, 81, 82, 83, 84, 85, 86, 87, 91, 94, 96,
102, 107, 108, 109, 110, 112, 117, 118, 119, 120, 121, 122, 125, 127, 128, 129,
130, 134, 135, 142, 143, 144, 145, 149, 155, 156, 158, 161, 162, 164, 168, 171,
176, 179, 181, 184, 185, 193, 198, 199, 211, 264, 325, 332, 338, 341, 346, 355,
429, 431, 432, 434, 435, 469, 506, 600, 601, 640, 644, 680, 681, 720, 721.

An entry states each part as briefly as it can be stated exactly. Differs
states the rule with every exception, condition and scope limit, and what
tinygrad does instead. Reason gives the letter and a sentence or two that
admit it: the constraint or contract, the consumer, the bench row and the one
number that justifies it, or the failing case. Measurements beyond that number,
run histories and quotes from references live in `_plans/` and in commit
messages.

## D3. device.py and the ops_*.py files are split

- **tinygrad:** `device.py`, `runtime/ops_*.py`.
- **tolk:** `Device` (the compiler half of `device.py`);
  `Tolk_engine.target` and `Tolk_engine.link`; `Ops.param_arg` (the type and
  the function) and `Ops.new_buffer`.
- **Differs:** tolk holds the compiler half: the renderer and compiler selection
  of `Compiled`, returning data. The lazy `Buffer` and running a schedule are
  `tolk.engine`'s, which has no registry of devices by name: its caller maps
  each name to a device. The IR half of each `ops_*.py` (queues, `pm_encode`,
  program data), allocators, programs, drivers and profile events are rig's
  (D146). A node of the compiler holds no runtime state: `ParamArg` has no
  `buffer` nor `bind_on_realize`, a `BUFFER` is named by its slot for the engine
  to bind, and `UOp.buffer`, `realized`, `is_realized`, `buffer_view`,
  `from_buffer` and `_frompy` (`uop/ops.py`) are the engine's. Bound storage is
  its own operation, `BUFFER` or `ALLOC`, so the checks of `ParamArg.buffer` in
  `uop/spec.py` `spec_tensor` and `spec_kernel_graph` hold by construction.
- **Reason:** (c).
- **Pinned by:** for `Ops`: `Tolk.Ops › new_buffer › without a slot, is
  in a slot of its own` and `Tolk.Ops › pp_arg › writes each argument as
  reprs.golden states › reprs.golden`; for the engine, the Engine suite
  (`test/engine/tolk_engine`): `refusals › link
  refuses a device the map does not hold` and `refusals › run refuses a
  parameter it binds no buffer`.

## D4. Import cycles are broken

- **tinygrad:** the imports inside functions that Python uses to hide a cycle:
  `uop/ops.py` calls `symbolic`, `render`, `spec`, `upat`, `codegen.prepare`,
  `mixin.rand` and `renderer`; `uop/spec.py` against `device`;
  `codegen/opt/postrange.py` `apply_opts` against `search`
  and `heuristic`, with `search` importing `engine.realize`; `tensor.py`
  against `engine.jit`; `renderer/cstyle.py` imports the compilers and
  `ops_metal`.
- **tolk:** for `uop/ops.py`, `Shape.simplify_rules` and the line after
  them, which sets them; `Ops.Make_elementwise`, `Ops.repr`, `Ops.native`;
  `Render.render`; `Uir.render`;
  `Prepare.contiguous_view`; `Codegen.apply_opts`;
  `Compile.lower_and_compile`; and `Compiler_metal`.
- **Differs:**
  - the `UOp` methods that call a later module are functions of that module:
    `contiguous_view` of `Prepare`, `render` of `Render`, `render_uir` of
    `Uir`;
  - `UOp.call` raises on ranges that leak out of the body with the body's
    listing (`render_uir`); `Ops.call`'s message names no listing, since
    `Uir` follows `Ops`;
  - `simplify` is `Shape`'s, with the functions that call it (reshaping,
    `resolve`, shapes) and the rules it rewrites with, which read shapes:
    `symbolic.py`'s `symbolic_simple`, `commutative` and `symbolic`,
    `divandmod.py`'s `div_and_mod_symbolic`, `movement.py`'s `mop_cleanup` and
    `weak.py`'s `pm_uncast_const`. `simplify` precedes the rules and reads them
    through one reference that the line after them sets, so a program that links
    `Shape` has them. `Symbolic` keeps `sym` and the rules on conditions, which
    call `simplify`. The other `UOp` methods that read shapes, of storage,
    variables, calls and programs, are `Shape`'s too. `UOp.native` builds the
    source of a native of a given shape with `UOp.param`, a shape reader:
    `Ops.native` returns a scalar of a type, or a value like a node, so a
    shaped return is like a `Shape.param`;
  - `render.py`'s `pretty_print` is `Ops.pp`, since arguments print the nodes
    they hold (`argstr`) and the two recurse;
  - the kept methods of `mixin/*.py` are functions of `Ops`, or of `Shape`
    where they read shapes, since `ops.py` calls them and a module cannot
    call a later one; the elementwise ones, which patterns share with
    nodes, are one functor applied to both;
  - the small type that `ops` names from a later file (`Estimates`) is
    defined in the earliest module that needs it; `Opt`, whose file depends
    on nothing, stays in its own module;
  - `apply_opts` takes the optimiser as an argument. `Search` follows
    `Postrange` and takes how to link and time a program as its `link` and
    `time` arguments, where `beam_search` makes its storage arguments with
    `UOp.new_buffer` and times through `engine/realize.py`'s `time_call`: the
    call it links names the target's device on its storage, which its caller
    places (`Tolk_engine.link_call`, `Tolk_engine.slots`), since `tolk` cannot
    name rig's buffers. `get_kernel_actions` returns each
    candidate with its action, without `include_0` and its positions in the
    action table. `Codegen.full_rewrite_to_sink` and `Codegen.to_program` take
    the beam search as their `beam` argument, a function of the width the
    kernel asks for and of the values a call passes its scalars, its
    `samples` argument, and raise when a kernel asks for one and either is
    not given;
  - the engine has one order (schedule, compile, jit), and each late binding
    is a function argument, never a global reference:
    `Compile.compile_linear` takes the target of each device from its caller;
  - the compiler modules precede `Cstyle`; `ops_metal.py`'s `MetalCompiler`,
    which `cstyle.py` imports inside `MetalRenderer`, is `Compiler_metal`;
    the rest of `ops_metal.py` is rig's (D146).
- **Reason:** (a). Each layer's review checks that its breaks are the
  smallest possible.
- **Pinned by:** for `Codegen`: `Tolk.Codegen › beam search › a kernel that
  asks for a beam of width w is optimised by beam w` and `› raises
  Invalid_argument when a kernel asks for a beam and none is given`; for
  `Ops`: `Tolk.Shape › resolve › simplify leaves a constant, and a sink of
  constants and stacks of constants, as they are`, and the `Tolk.Shape ›
  resolve` tests that simplify with `Symbolic`'s rules; `Tolk.Ops › pp › writes each
  node as pretty.golden states › pretty.golden`; `Tolk.Ops › Upat › the
  pattern operators are the named pattern operations`, and `Tolk.Ops › native
  › has the type and shape of its source, or is a void scalar`; for `Renderer`:
  `Tolk.Renderer › Compiler.compile › raises what the toolchain rejects`, its
  `Compile_error`; for `Prepare`: `Tolk.Prepare › contiguous_view › a
  reshape keeps the order`; for the engine's order: `Tolk.Compile › lower_and_compile with a beam search ›
  raises Invalid_argument for a kernel that asks for one when none is
  given`, and `Jit JITBEAM › JITBEAM unset › a kernel is searched with
  BEAM's width`, through `Compile.compile_linear`; for `Compiler_metal`:
  `Tolk.Compiler_metal › compiler › compiles a kernel to a Metal
  library`.

## D5. Compilation workers are domains

- **tinygrad:** `engine/worker.py` (`multiprocessing` spawn workers);
  `helpers.py` (`Context` and `ContextVar`, one value per process);
  `codegen/__init__.py` (`to_program_context`, the settings a worker
  process is started with, and `to_program_cache`, which the parent fills);
  `codegen/indexing.py` `apply_movement_op` (`functools.cache`).
- **tolk:** `Worker.spawned` and `Worker.map`; `Setting.t` and
  `Setting.context`; `Codegen.to_program_cache` (`to_program`'s cache);
  `Indexing.memo` and `Prepare.pm_mops_in`, and the memo
  `Codegen.full_rewrite_to_sink` makes for its devectorizing rewrite;
  `Compiler_worker.call`, and the C files
  `lib/runtime/support/compiler_worker.h`, `compiler_amd_worker.c`,
  `compiler_cuda_worker.c` and `compiler_metal_worker.c`.
- **Differs:**
  - compilation runs on domains, which `Worker.map` spawns for the call and
    joins before it returns, where tinygrad keeps a pool. The process
    machinery goes with the pool: the hidden `__main__`, the copied
    environment, the recycling of a worker after 16 tasks,
    `terminate_worker_pool`. The domains block every signal but a fault's,
    where a tinygrad worker ignores SIGINT, which a domain cannot, since a
    handler is the process's. The workers' context (`ALLOW_DEVICE_USAGE`,
    `VIZ`, `TRACK_MATCH_STATS`) goes: the compiler opens no device and has
    neither of the other settings;
  - a setting holds one value per domain, where tinygrad holds one per
    process: a domain starts with the values of the domain that spawns it,
    and a `context` override is seen by its own domain only. A spawned
    domain starts with its spawner's settings, so `to_program_context` goes
    too;
  - `to_program` keeps its programs, and `lower_sink_to_linear` its
    schedules, in a table every domain reads and fills under a lock
    (`Helpers.Memo`), and a domain that asks for one another is making waits
    for it, so each program is compiled once, as tinygrad's parent compiles
    each key once, and each body is scheduled once;
  - the matchers a tinygrad worker keeps per process (`codegen/decomp/op.py`
    `get_simplifying_rewrite_patterns`, `get_late_rewrite_patterns` and
    `codegen/decomp/transcendental.py` `get_transcendental_patterns`,
    `functools.cache`) are made once and shared by every domain
    (`Decomp_op.simplifying_patterns`, `Decomp_op.late_patterns`,
    `Transcendental.patterns`), and a rule compiles on the domain that tries
    it first, or on each that tries it at once;
  - the results of `apply_movement_op`, which tinygrad keeps in each worker
    for its 16 tasks and in the parent, which schedules and renders a lone
    kernel, for the process, are kept for one kernel's devectorizing rewrite,
    in a memo its context holds; scheduling and the other callers compute
    each movement again;
  - MTLCompiler, comgr and NVRTC compile in processes of their own, spawned
    by the compiling domains, where a tinygrad worker process loads the
    library once and compiles in it. tinygrad compiles a lone kernel in the
    parent; tolk sends it to a process too, at the cost of one process start
    in a process's first compile. Making the compiler finds the library and
    those processes load it, so a file found that is no library raises
    `Compile_error` at each compile, where it fails making tinygrad's
    compiler. Each process is a small C program per library that tolk
    carries, run from memory on Linux and elsewhere from a file in
    `Helpers.cache_dir`, or in the temporary directory where the cache cannot
    be written or its file cannot run: macOS, Metal's only system, has no
    memory file to run. Such a file runs only if it is this user's regular
    file, reached through no link, that no other user can write and macOS has
    not quarantined; another is written again, since a shared directory lets
    another user plant it. A process serves compiles in turn over a socket
    (two pipes on Windows), idle between them in a list every domain takes
    from; a compile that finds none idle starts another. A compile whose
    process ends without a reply raises `Compile_error` naming the signal or
    exit status, where it would end tinygrad's worker, and that process
    serves no other;
  - the NVRTC process sets `CUDA_CACHE_DISABLE=1`, and the comgr process
    `AMD_COMGR_CACHE=0`, a cache on by default from ROCm 7.0 under
    `~/.cache/comgr`, which tinygrad leaves on: tolk's table is the one cache
    it keeps.
- **Reason:** (a). An idle pooled domain takes part in every minor
  collection. A tinygrad worker process has its own settings, so a `Context`
  entered while it compiles (the construction check's `CHECK_OOB=0`) leaves
  the others alone; process-wide settings shared by compiling domains would
  let one domain's override and restore clobber another's. The calling domain
  renders too and lives as long as the program, which nothing recycles, so a
  table of movements per domain would keep its nodes for the program's life;
  one rewrite is a scope that ends. MTLCompiler
  re-parses its options into LLVM's global registry, which is not
  thread-safe, comgr serialises a process's compiles on its own mutex, and
  NVRTC 13.3 and 13.4's assembler crashes on some valid sources, hence the
  processes; a lone kernel goes to one too so that a crash has one outcome,
  and a serving one saves the library's setup, about 100 ms for NVRTC.
  NVRTC's cache key misses the math options (`--use_fast_math`,
  `--prec-sqrt`, `--prec-div`, `--ftz`), `-I`, `-D` and `--std`, so it could
  serve tolk a binary built under other options or against other headers;
  comgr's cache served no measurable time over a cold table.
- **Pinned by:** `Tolk.Setting › context › is not seen by the other domains` and
  `Tolk.Setting › context › binds for the domains spawned while it runs, which
  keep the value they started with`;
  `Tolk.Worker` (every test); `Tolk.Codegen › programs are kept › calls from
  two domains at once make each program once, compiled once`; `Tolk
  decompositions, compiled in parallel › targets lowered on several domains at
  once get their own rules`; `Tolk.Compiler_metal › compiles in processes of
  their own` (every test), `› compiler › a library that does not load raises
  Compile_error
  naming it`, `› a library without MTLCompiler's functions …`, `› a library
  that makes no service …`, `› a process that cannot start raises Failure
  naming the worker`, `› a cache that cannot be written`, `› a cache whose
  program cannot run` and `› compiler › the table › a compile the table holds
  starts no process`; `Tolk.Compiler_amd › compiles in processes of their own`
  (every test), `› hip › a library that does not load raises Compile_error
  naming the file` and `› a process that cannot start raises Failure naming
  the worker`; `Tolk.Compiler_cuda › compiles in processes of their own`
  (every test), `› nvrtc › a library that does not load raises Compile_error
  naming the file`, `› a compile in turn is served by the idle worker, with
  its answer` and `› a process that cannot start raises Failure naming the
  worker`; `Tolk.Compiler_cuda (fork)` (every test); `Tolk.Indexing ›
  apply_movement_op › with a memo, each index is the one without it, at a
  first call and a repeat`.

## D6. Devices are named, never parsed

- **tinygrad:** `device.py` `_Device.canonicalize`, `_Device.get_class`,
  `Compiled.__init__`, `Compiled._select_iface` (device strings split at
  `:`); `helpers.py` `canonicalize_device_name` and `canonicalize_device`
  (the kind upper-cased and a `:0` dropped, read by `uop/ops.py`
  `empty_like` and `clone`) and `is_disk_device` (`DISK` or `NVME`).
- **tolk:** `Device.renderers_of`, `Device.renderer`; `Helpers.is_disk_device`.
- **Differs:** the caller gives a target, whose device is a kind and whose
  `arch` is the device's; tolk picks the renderer and compiler from the
  target and never parses or rewrites the name, but for one exception: a
  name whose kind is `DISK` is a disk, as tinygrad reserves it and rig
  names its disk device (`Ops.on_disk`, `Helpers.is_disk_device`,
  `copy_to_device`). A name of kind `NVME`, a disk to tinygrad, names no rig
  device and is no disk.
- **Reason:** (c).
- **Pinned by:** for targets, `Tolk.Device › renderer › raises on a name
  that is no device, naming it` and `Tolk.Device › renderer › is each
  target's renderer or error as its golden states › renderers.golden`; for
  the disk, `Tolk.Helpers › is_disk_device › is a name that is DISK, in any
  case, up to a colon; NVME is none`, `Tolk.Ops › on_disk › is true of a node on a
  disk device` and `Tolk.Ops › copy_to_device › raises for a disk or a weak
  type`.

## D8. The disk cache maps strings to strings

- **tinygrad:** `helpers.py` `diskcache_get`, `diskcache_put` (an SQLite
  database of pickled values, keyed by strings, integers or dictionaries of
  columns).
- **tolk:** `Helpers.Diskcache`; `Diskcache.read`, `Helpers.open_owned` and
  `Helpers.safe_dir`.
- **Differs:** keys and values are strings, which callers encode. Each entry
  is a file under `CACHEDB`, a directory, written aside and renamed into
  place, holding the digest of its key and value: an entry damaged on disk
  raises instead of reading as another value, and a graph's reader makes it
  anew. Tables are versioned by tolk's own version. An entry reads only from
  a regular file, itself no link, that is this user's and no other user can
  write (where the system has owners and modes; on Windows only that it is a
  regular file), and only under the table, version and key it was written for;
  any other reads as none.
  tinygrad reads every row of the database whoever wrote it.
- **Reason:** (a) and (e). OCaml has no pickle: a cache returning any type would
  be `Marshal`, which crashes when a rebuilt program reads a value of a changed
  type. Without an SQLite transaction, writing aside and renaming keeps an entry
  whole when a writer crashes or races another, and the digest keeps a changed
  byte from running as another kernel. The tables hold binaries tolk runs and
  programs it reads back unchecked, so an entry another user planted in a shared
  cache ran their code as this user or gave wrong numbers (e).
- **Pinned by:** `Tolk.Helpers › Diskcache › get reads back any key and
  value put`, `Tolk.Helpers › Diskcache › behaves as a table of entries per
  table` and `Tolk.Helpers › Diskcache › behaves as a table of entries on
  two domains, whatever the order of the calls`, which run with `CACHEDB`
  set, as dune runs them, and `Tolk.Graph › cached › a
  damaged entry is made anew`; for what an entry reads from,
  `Tolk.Helpers › open_owned` (every test) and `Tolk.Helpers › Diskcache ›
  an entry reached through a link reads as none`, `› an entry moved from
  another key reads as none` and `› an entry moved from another table reads as
  none`.

## D9. Narrow float conversions are IEEE conversions

- **tinygrad:**
  - `dtype.py` (`float_to_bf16` rounds to float32 with
    `truncate[dtypes.float]`, then to bfloat16; `const` converts an integer
    to a float through a double, `float(val)`);
  - `codegen/decomp/dtype.py` `l2i`, `f2f`, `pm_float_decomp`: `l2i` converts a
    long to a narrower float through a float32 rounded to nearest; an emulated
    cast narrows its source to float32 first; `f2f` flushes subnormals to zero
    both ways, but for those within half a subnormal ulp of the least normal,
    which round up to it, and narrows every NaN to its format's one quiet NaN
    of its sign;
  - `renderer/cstyle.py` `ClangRenderer.extra_matcher`: Clang casts a
    double to half through a float32, rounded to nearest.
- **tolk:** `Dtype.encode_format` (one rounding for every narrow float) and
  `Dtype.float_of_integer`; `Decomp_dtype.narrow`, in the emulated casts of
  narrow floats and of 64-bit integers, and `Decomp_dtype.f2f`; Clang's double
  to half cast in `Cstyle.clang`'s matcher, through `Decomp_dtype.narrow`.
- **Differs:** converting to a narrow float rounds once, to nearest with ties
  to even, from any source, and treats every value as IEEE does, folded or
  emulated:
  - a double rounds to bfloat16 once, and an integer converts once, from its
    exact value. An emulated cast narrows a double, or an integer more
    precise than a float32, to float32 by rounding to odd, so that the cast's
    rounding to the narrow float is the one rounding, and so does an emulated
    64-bit integer's cast to a narrow float. Clang's double to half cast
    narrows to float32 the same way;
  - emulation keeps subnormals, both ways.

  A NaN converts as the NaN rule allows, which no golden distinguishes:
  `Dtype.truncate`, the folder, quiets it and, in a float that has infinities,
  keeps its sign and the top of its payload (an `Fp8e4m3` NaN its sign, and an
  fnuz format's is its one NaN, D27); the bfloat16 cast of Clang and HIP
  (`Decomp_dtype.pm_manual_bf16_cast`) shifts a float32's bits, so a signalling NaN
  may stay signalling; `f2f` narrows every NaN to its format's quiet NaN of its
  sign, as tinygrad's does. Each gives a NaN, signalling only from a signalling
  one, so a folded NaN and the same NaN computed in a kernel may differ in
  bits. A copy or a selection, which converts nothing, keeps a signalling one
  (D27).
- **Reason:** (b). rune folds constants with `Dtype`, and nx converts eagerly
  with one rounding; an emulated kernel exists only because its target lacks
  the type, so it must give the values a native one gives. The rounding to odd
  of `Decomp_dtype.narrow`: (b). rune's `Lower_arith.store_real` narrows a
  double or an integer to float32 with it before it encodes a narrow float, so
  that the narrow float rounds once. The emulated cast's own rounding to odd:
  (e). rune hands an emulated cast only a float32, but without it the cast
  rounds twice: on the CPU with bfloat16 emulated, the float64 `1 +
  2**-8 + 2**-40` cast to bfloat16 gives `0x3f80` (1.0) where
  `Dtype.truncate`'s one rounding gives `0x3f81`. The emulated 64-bit
  integer's: (e), as the cast's: with 64-bit integers emulated, the int64
  `-9205357638345293823` becomes bfloat16 `0xdf00` where one rounding gives
  `0xdeff`. The 8-bit facets: (e). rune hands tolk no 8-bit float, storing each
  as `Uint8` (rune's `Lower_arith.dtype`), but without them, with
  both emulated, an e4m3 cast of `2**-9` gives `0x00` where
  tinygrad's folder (`dtype.py` `float_to_fp8`) gives `0x01`, and the float64
  `1 + 2**-4 + 2**-40` becomes e4m3 `0x38` where the folder gives `0x39`.
  Clang's double to half cast: (e), as the rounding to odd; rune hands tolk no
  double to cast to half, but without it `65520 - 2^-20` is infinity where one
  rounding gives `65504`.
- **Pinned by:** `Tolk.Dtype › Casts › truncate › rounds or wraps each value as
  its golden states › truncation.golden` (the near-tie rows), `Tolk.Dtype ›
  Casts › truncate › rounds once to Bfloat16, to the nearest, ties to even` and
  `› rounds an integer to a narrower float once, from its value`; for
  emulation, in `Tolk.Decomp_dtype › pm_dtype_decomps › narrow floats`: `an
  emulated narrow float keeps its subnormals, both ways`, `a double, or an
  integer more precise than a float32, rounds once`, `an fnuz format stores an
  underflow to negative zero as positive zero`; `Tolk.Decomp_dtype ›
  pm_dtype_decomps › 64-bit integers › an emulated 64-bit integer cast to a
  narrow float rounds once`, with the narrow float emulated and computed;
  `Tolk.Decomp_dtype › f2f › narrowing keeps a quiet NaN quiet` and `›
  pm_dtype_decomps › narrow floats › an emulated cast of a quiet float32 or
  double NaN is a quiet NaN`; `Tolk.Decomp_dtype › pm_dtype_decomps › rewrites
  each kernel as its golden states, f2f's conversions in place`; in rune, `rune
  jit › Numerics › an integer cast to a float gives eager's bits` and `Rune.jit
  on a GPU › integers › an integer cast to a float gives eager's bits`, whose
  ties with a bit below float32's precision a cast that rounds twice gets
  wrong. The 8-bit facets: the e4m3, e5m2 and fnuz cases of `Tolk.Decomp_dtype
  › pm_dtype_decomps › narrow floats › an emulated narrow float keeps its
  subnormals, both ways`, and `Tolk.Decomp_dtype › pm_dtype_decomps › narrow
  floats › an emulated cast of a double rounds it once`, at every 8-bit
  format's ties. Clang's double to half cast: `Tolk.Codegen › a double rounds
  once to half on the host` and `Tolk.Cstyle › extra_matcher`'s
  `rewritten.tolk`.

## D11. Kernel optimisations are typed

- **tinygrad:** `codegen/opt/__init__.py` `Opt` (`Opt(op, axis, arg)`, with an
  `arg` of any type), checked by `codegen/opt/postrange.py`
  `Scheduler.apply_opt`.
- **tolk:** `Opt.t`, `Opt.target`.
- **Differs:** each kind of optimisation is a constructor with its own fields,
  which stand for `OptOps` too, and a split's target is one of the two axis
  types a split can make (`postrange.py` `split_targets`),
  `Local` and `Upcast`, in their axis types' order, or tolk's `Global`, which
  only a staged core's groups take (D262). The malformed arguments that
  `postrange.py` refuses at run time cannot be built.
- **Reason:** (a): static types.
- **Pinned by:** the type itself, whose printing `Tolk.Ops › pp_arg › writes
  each argument as reprs.golden states › reprs.golden` checks against
  tinygrad's `Opt` repr (the row "kernel with opts"); `Tolk.Postrange` drops tinygrad's malformed-argument cases with
  this entry as the reason.

## D12. A node's key is a BLAKE2 digest

- **tinygrad:** `uop/ops.py` (`key`, the SHA-256 of
  `str((op, dtype, arg))` followed by the keys of the sources).
- **tolk:** `Ops.key`.
- **Differs:** the digest is BLAKE2b-256, of a writing of the operation, type
  and argument that tells every two arguments apart, field by field, where
  tinygrad's `str` writes every NaN `nan` (D27): a float enters by its bits, a
  node an argument holds by its key, a call's write marks not at all.
- **Reason:** (a) for the digest: keys name compiled programs in caches that
  tolk alone writes, and OCaml's standard library has MD5 and BLAKE2 but not
  SHA-256. (e) for the writing: a key that two different nodes share serves
  one's schedule or program to the other, and tinygrad's `str` writes alike
  NaNs of different bits, and a program's target whose fields split one text two
  ways.
- **Pinned by:** `Tolk.Ops › key › two nodes of one key are one node, but
  for a call's marks`, `› two nodes drawn apart share a key only as one node`,
  `› tells apart arguments a repr prints alike`; `Tolk.Graph › of_string › a
  graph of any argument reads back as itself`.

## D13. Folding reads and writes committed constants at their width

- **tinygrad:** `uop/symbolic.py` (`fold_const_alu`), which writes a folded
  integer result at its type's width; `symbolic_simple` (the collapse of
  committed const conversions); `uop/ops.py` (`_min_max`), which bounds an
  operand by its written value; `uop/weak.py` (`uncast_const`), which leaves the
  literal bare. `TestModularWraparound` of `test/null/test_uop_graph.py` expects
  the wrapped results and is marked `xfail_broken_const_wraparound`: its cases
  fold to them at this commit, but for the signed one of `test_div`, whose `//`
  floors where the test truncates.
- **tolk:** `Shape.fold_const_alu`; `Ops.at_width` and `Ops.operand_bounds`;
  `Shape.uncast_const`.
- **Differs:** a fold reads a cast of a literal to a type of known width wrapped
  to that width, and so does a cast of it that collapses, and it writes a
  committed integer result wrapped. The bounds read a weak operand at the width
  of an operation on a committed integer, as compiled code commits it (a literal
  operand already holds that value, D413). So `uncast_const` only ever drops a
  cast whose literal fits. Reading at the width also keeps
  `c0 + x < c1 → x < c1 - c0`, which applies to signed `x` only, from a wrong
  answer where the offset wraps; D24 keeps that rule to offsets that do not
  wrap.
- **Reason:** (b): every integer expression's compiled value is eager nx's
  modular one, signed included (RFC 0012's Law 1). rune's `rune jit › Numerics
  › integer constants keep their bits and wrap` and `› a square of a
  product whose constant squares to 0`, at every signed and unsigned width,
  compile constants whose arithmetic wraps against eager nx.
- **Pinned by:** `Tolk.Shape › symbolic_simple › constants › an operation
  reads a committed constant at its width`, `Tolk.Shape › weak constants ›
  pm_uncast_const reads a committed constant at its width`,
  `Tolk.Symbolic › sym › values › keeps an integer graph's value at its
  width, wrapping included` (rows `a weak operand is read at the width of the
  operation`, `a folded result is written at its width` and `nested maxima
  fold their constants at the width of the operation`), the law
  `Tolk.Symbolic › sym › laws › keeps the value of an integer expression at a
  committed width, wrapping included`, and `Tolk.Symbolic › sym › makes each
  recorded simplification, within its recorded bounds › tests.golden`, rows
  `class=TestModularWraparound test=<test>`; the offset's interaction with
  D24: the same table's row `an offset crosses a comparison only where
  neither side wraps` (the committed case).

## D17. Each operation on a narrow signed scalar is narrowed in the source

- **tinygrad:** `renderer/cstyle.py` `CStyleLanguage._render` (an ALU used once
  is inlined into its user, whatever its type) with `base_rewrite` (the operator
  text); `pm_narrow_uint`, which computes the operations on an unsigned char or
  short that wrap in an unsigned int and casts them back, for these two types
  only.
- **tolk:** `Cstyle.lang`'s field `promoted`, set in `Cstyle.cstyle` and
  `Cstyle.clang_lang`; `Cstyle.render_uops` (`narrowed`, and the cast in
  `visit`); `Cstyle.base_rewrite` (an operand's parentheses).
- **Differs:** C, C++ and Metal compute an operation on a `char` or `short`
  in `int`, and Clang one on an `__fp16` in `float`, and only an assignment
  narrows the result back. The source is tinygrad's for the kernel with a
  cast to its own type after each inlined scalar operation of one of these
  types that its user does not store. The unsigned types take tinygrad's
  rule, which avoids the signed overflow of `int`. Vectors are not promoted,
  and CUDA's `__half` and `nv_bfloat16`, HIP's `_Float16` and Metal's `half`
  and `bfloat` compute natively, so they keep tinygrad's source; so does
  every kernel without such an inlined operation.
- **Reason:** (b). An inlined operation would neither wrap nor round until the
  kernel stores: `(char)100 + 100`, halved, gives `100` where each operation
  wrapping gives `-28`. Eager nx and compiled code agree: nx computes each
  operation in its own type, as the folder (`Ops.exec_alu`) and tinygrad's
  interpreter do.
- **Pinned by:** `Tolk.Cstyle › render › writes each recorded kernel as its golden states` (each narrowed
  case's golden is the source of the kernel with its casts); `Tolk.Cstyle ›
  clang › on the host › a kernel over a narrow type wraps and rounds as the
  interpreter, whole and cut into pieces`, over each type's whole range. The
  unsigned types' rule: `› wraps each operation on unsigned chars`. Clang's, HIP's and Metal's rules were checked with their
  compilers; CUDA's rests on the operators `cuda_fp16.hpp` and
  `cuda_bf16.hpp` declare, and is on the hardware checks of
  `test/README.md`.

## D24. Rewrites keep IEEE and modular values

- **tinygrad:** the rules and bounds each facet names below.
- **tolk:** each facet's rules below.
- **Differs:** tinygrad's rewrites assume real arithmetic. A rewrite here
  keeps the value compiled code computes, bit for bit: an integer of a
  committed type wraps at its width, and the lowering computes signed
  arithmetic on the unsigned bit pattern; a float follows IEEE. A rewrite
  that holds only in real arithmetic applies to integers and booleans, and to
  a committed integer only where no value it computes wraps (`Ops.exact`).
  Index arithmetic is weak (`Weak_int`), never wraps, and keeps every fold
  tinygrad makes, so the restrictions touch float and committed-integer
  values only. The one rounding that stays is that of float powers, a
  constant one computed by products and square roots and any other as
  `exp2 (y * log2 x)` (`Transcendental.xpow`).
  - **Integer bounds wrap.** tinygrad: `uop/ops.py` (`wrapped`, which `_min_max`
    applies to an unsigned sum, difference, product, left shift and complement),
    `UOp._min_max` (a cast, a constant table). tolk: `Ops.at_width`,
    `Ops.min_max`, `Ops.cast_bounds`, and the constant table's case of
    `Ops.compute_min_max`. The bounds of a committed integer that leave its type
    move into it whole where both ends wrap by the same multiple of `2^width`,
    and are the type's elsewhere, signed or not, whatever the operation, where
    tinygrad wraps those of the unsigned operations alone, and to the type's,
    one value included; an integer cast to an integer keeps its interval, which
    then wraps, where tinygrad gives a cast that leaves its type the type's
    bounds, one value included; a float cast to an integer keeps its interval
    where the type holds both ends and has the type's bounds elsewhere, where
    tinygrad clamps the interval to a signed type: a float in `[5, 2^33]` is at
    least 5 as an `int32` there, though 2^32 folds to 0; a constant table
    holding a NaN has its type's bounds, as a NaN constant has. tinygrad folds
    int8 `(y + 100) < 0` for `y` in `[0, 50]` to `false`, which is `true` at 40.
    A signed `p - k` is computed as `p + (2^width - k)`, whose ends both wrap
    once where `p >= k`: it keeps its bounds, so a gather at it is neither
    clamped nor tested. An unsigned `p xor k` is the complement of `p` where `k`
    is the type's greatest value. tinygrad reads `-1` alone, which no unsigned
    constant is: it is `k` by then.
  - **Wrapping rules.** tinygrad: `uop/symbolic.py` `symbolic` (`(x // c1) //
    c2`, `c0 + x < c1`, `-x < -y`, `-x < c`, the maximum from a selection),
    `reduce_mul_chain` (a factor out of a maximum), `fits`, `uop_given_valid`
    (the simplex, :383);
    `codegen/simplify.py` `pm_reduce_collapse` (`x + y < c`, `x * y < c`)
    and `pm_reduce_load_collapse` (`x + y = c` under a cast). tolk:
    `Shape.symbolic_simple`, `Shape.symbolic`, `Simplify.solves_sum`,
    `Simplify.pm_reduce_collapse`, `Simplify.pm_reduce_load_collapse`,
    `Symbolic.reduce_mul_chain`, `Symbolic.uop_given_valid`. tinygrad
    keeps `c0 + x < c1`, the
    comparisons of `Simplify` but the last, and a factor out of a maximum
    from unsigned integers, and applies them to signed ones, taking signed
    overflow to be undefined and checking only that the constants it makes
    fit the type. tolk applies each to a signed integer, and `x + y = c` to
    any committed integer, only where every value it computes fits the type,
    and `-x < -y` and `-x < c` to a signed one only where no negation wraps.
    The comparisons of `Simplify` apply to integers only, since moving a
    float term rounds, and `x + y = c` only under a cast that does not
    narrow, where tinygrad takes any cast whose operand's bounds fit its type.
    `where (a < b) c (a + (c - b))` is a maximum for a signed `a` only where
    `a + (c - b)` does not wrap. tolk tries the terms of a sum at least 1 in
    turn only where the sum cannot wrap: at int8, `-128 + -127` is 1 with no
    term at least 1.
  - **Float folds.** tinygrad: `uop/symbolic.py` `symbolic_simple` (`x + 0`).
    tolk: `Shape.symbolic_simple`. A float `x + 0` is `x` only for `-0.`.
  - **Signed zeros.** tinygrad: `uop/symbolic.py` `symbolic` (complementary
    selections). tolk: `Shape.symbolic`. `where c t 0 + where c 0 f` becomes
    `where c t f` for integers and booleans only: at `t = -0.` the sum is
    `+0.`.
  - **Reassociation.** tinygrad: `uop/symbolic.py` `symbolic_simple` (two
    constants of an associative operation), `symbolic` (like terms, a sum of
    two selections, constants to the end), `reduce_mul_chain`, `no_overflow`.
    tolk: `Shape.fold_where_closure`, `Shape.symbolic_simple`,
    `Shape.symbolic`, `Symbolic.reduce_mul_chain`. Sums, products and maxima
    regroup for integers and booleans only, and a factor leaves a float
    reduction nowhere: a float sum or product rounds at each step, and a
    maximum keeps a NaN only as its first operand, so `max (NaN, max (x,
    0.))` is NaN, where `max (x, max (0., NaN))` is `x`.
    `x + x` is still `x * 2`, which is exact, and `(x * -1) * y` is
    `(x * y) * -1`, since a negation commutes with rounding. tinygrad
    restricts these rules to integers too, but not the two stage fold of a
    product or a maximum. Its check that an intermediate does not
    overflow (`no_overflow`) holds wherever tolk would check it, since the
    bounds of a committed integer wrap (`Ops.at_width`), so tolk makes none.
  - **Maxima.** tinygrad: `uop/symbolic.py` `symbolic`. tolk:
    `Shape.symbolic`. A maximum by bounds applies to integers only, since a
    float's bounds leave out NaN and the order of zeros. A selection that
    computes a maximum becomes one for integers only: rune builds a float
    maximum that follows IEEE from selections, which the fold would turn
    back into the target's own maximum, taking `-0.` and `+0.` for one
    constant. A float ReLU stays a selection.
  - **Sigmoid forms.** tinygrad: `uop/symbolic.py` `sym`. tolk: the rules
    are left out of `sym`: `x * (1 / (1 + x))` at `1e-8` is `1e-8`, where
    `1 - 1 / (1 + x)` is `0.`.
  - **Pow.** tinygrad: `uop/symbolic.py` (`simplify_pow`), `symbolic_simple`
    (`c ** x`). tolk: `Shape.simplify_pow` and the `c ** x` rule of
    `Shape.symbolic_simple`. The reciprocal of the base is taken for
    exponents of magnitude at least 1 only, where the power overflows
    whenever the reciprocal does. A float half-integer power selects `+0.`
    at `-0.` and `+inf` at `-inf`, where `sqrt` gives `-0.` and NaN.
    `c ** x` goes to `xpow` for `c = inf`, since `exp2 (0 * log2 inf)` is
    NaN.
  - **Simplify's reductions.** tinygrad: `codegen/simplify.py`
    `pm_reduce_collapse` (`sum_between`, a parameter lifted out of a sum, a
    product by a boolean cast). tolk: `Simplify.sum_between`,
    `Simplify.pm_reduce_collapse`. A float sum counted in closed form is `+0.`
    over an empty part of its range, where `0 * inf` is NaN; a product by a
    boolean cast is a selection for integers only; a parameter conjunct is
    lifted out of a sum on a selection as a selection: tinygrad lifts it as a
    product by its cast, which its product rule turns back into a selection, and
    tolk's product rule does so for integers only. A sum over a range its value
    does not use, `x * n`, and a sum of a sum split in two stay: each is the sum
    of the same terms in another association, which RFC 0012's rounded sum class
    allows; a sum of `-0.` terms computed as `-0. * n` is `+0.` once the
    lowering adds `+0.` to every float sum's result, which the `x + 0` fold
    keeps.
  - **Tensor-core accumulators.** tinygrad: `codegen/__init__.py`
    (`pm_wmma_add`, which adds the running sum to a WMMA's accumulator
    operand). tolk: `Unrolled.accumulate`, which the fold at the reduce
    calls (D260). The running sum replaces a zero accumulator: the sum's
    identity is the accumulator's initial value, set once before the loop,
    and the lowering adds `+0.` to the result, so only a partial sum's zero
    sign, which the rounded sum class leaves open, differs. Adding it, `+0. +
    acc`, would add `+0.` to each accumulator element on every iteration,
    since the `x + 0` fold is kept to `-0.`. A core of another accumulator,
    which only a core built by hand has, keeps it, and the sum adds its value
    as it adds any term, where tinygrad's rule regrouped it as `(c + acc) +
    P`.
- **Reason:** (b). Every constructor's compiled result, alone or fused,
  meets its class against eager nx, whose integer arithmetic is modular and
  whose floats follow IEEE (RFC 0012's Law 1). rune's `rune jit › Numerics ›
  jit gives eager's bits for exact functions` and `› … at every dtype`,
  `Lower_real › exact`, `Lower_real › kinds › pow gives eager's bits` and `rune
  jit › Numerics › an integer maximum of a running sum wraps` compile drawn
  compositions, special values and a wrapping maximum against eager nx.
- **Pinned by:** each facet by value tests, which evaluate a graph with the
  reference interpreter before and after the rewrite:
  - integer bounds: `Tolk.Ops › vmin and vmax › of a committed integer
    that may leave its type are its type's`, `› of an integer cast to a
    signed type it leaves wrap`, `› of a constant table holding a NaN are
    its type's` and the laws `› are those of the values an interval wraps
    to`, `› hold the value a committed integer wraps to` and `› hold every
    value a cast takes`; the Spec suite's `bounds.golden` row `a load at a cast
    that wraps into the buffer`, which check_oob proves;
  - wrapping rules: `Tolk.Symbolic › sym › values › keeps an integer
    graph's value at its width, wrapping included` (every row);
    `Tolk.Symbolic › uop_given_valid › has u's values wherever valid holds`
    (its example of an int8 sum that wraps);
    `Tolk.Simplify › pm_reduce_collapse`, its comparison tests;
  - float folds, signed zeros, reassociation, maxima, reciprocal and sigmoid
    forms, pow: `Tolk.Symbolic › sym › values › keeps a float graph's value
    bit for bit`, one row per facet, with `› keeps the low part of a Dekker
    split`; `Tolk.Shape › values › a float selection that computes a
    maximum stays`, the structural tests marked D24 in Shape's
    `symbolic_simple` and `symbolic`, and the law `Tolk.Symbolic › sym ›
    laws › keeps a float expression's value bit for bit at special
    values`;
  - Simplify's reductions: `Tolk.Simplify › pm_reduce_collapse › a
    float sum over an empty part of a range is +0., whatever the value`,
    `› a float product by a boolean mask keeps its value` and `› a float sum
    lifted past a parameter is +0. where it is false`, and
    `Tolk.Simplify › pm_reduce_collapse › a float product by a comparison
    cast from a boolean is no selection`;
  - tensor-core accumulators: the sources of every tensor core,
    `Tolk.Cstyle › render › writes each recorded kernel as its golden states › metal_tc_*`, `hip_tc_*` and
    `metal_matmul`; `Tolk.Codegen › tensor-core accumulators › the running
    sum replaces a zero accumulator`, on each target's tensor cores, one or
    two steps of K a trip; and `Tolk.Codegen › tensor cores on CUDA › a
    float16 or bfloat16 product of 1 to 4 tiles a side, summed in float32
    from 0, is the exact product`;
  - the goldens.

## D25. A product and a sum round apart, except into a sum

- **tinygrad:** `runtime/support/compiler_cpu.py` (Clang's arguments),
  `runtime/support/compiler_amd.py` (HIP's options), `runtime/support/
  compiler_cuda.py` (NVRTC's options), `runtime/ops_metal.py`
  `MetalCompiler.compile` (Metal's parameters): none turns floating-point
  contraction off. `codegen/__init__.py` (`lower_reduce`: a sum adds its
  products unfused), `codegen/decomp/op.py` `get_late_rewrite_patterns` (`a*b +
  c` becomes `MULACC` for a renderer that writes it), `renderer/cstyle.py`
  `CStyleLanguage.code_for_op` (no C-style language writes `MULACC`),
  `renderer/ptx.py` `asm_for_op` (PTX writes a float `MULACC` as `fma.rn` at
  its own type, so a half's rounds once); `uop/ops.py` `python_alu`.
- **tolk:** `Compiler_cpu` (`-ffp-contract=off`), `Compiler_amd`
  (`-ffp-contract=off`), `Compiler_cuda` (`--fmad=false`), `Compiler_metal`
  (`#pragma METAL fp contract(off)` before the source);
  `Helpers.Diskcache.version` 2, since a cached binary compiled with
  contraction answers the same key; `Mulacc.factors`,
  `Unrolled.reduce`; `Decomp_op.late_patterns`, which has no such rule;
  `Cstyle.fma` (`fma` in C-style and Metal, `__builtin_fmaf` and
  `__builtin_fma` in Clang and HIP, `__fmaf_rn` and `__fma_rn` in CUDA, and
  for halves `__hfma` in CUDA, of bfloat16s too, and `__builtin_fmaf16` in
  HIP); `Ops.mulacc`, and its arm in `Ops.exec_alu`; `Shape.pm_data_invalid`'s
  `Mulacc` rule; `Renderer.t.fma`, and `Mulacc.pm_round_once`, which
  `Codegen.full_rewrite_to_sink` applies after the products fuse.
- **Differs:**
  - no compiler contracts a product and a sum that a rendered expression
    holds together, `a*b + c`, as Clang at `-O2`, HIP, NVRTC and Metal would.
    Metal's `-ffp-contract=off` does not reach the code where its pragma
    does: on an Apple GPU a kernel gives `2^-24` without the pragma and 0
    with it, and still `2^-24` with `-ffp-contract=off` alone;
  - a sum of products of float32 or float64, on a renderer that writes a
    multiply-add and has the type natively, adds each product into its
    running sum as one multiply-add (`Op.Mulacc`), rounded once, in the order
    it adds them unfused: an accumulator's `acc + a*b` is `fma(a, b, acc)`,
    and a horizontal reduce's `a0*b0 + a1*b1 + ...` is `fma(a1, b1, a0*b0)`
    and so on, which the accumulator then adds. A horizontal reduce of
    unrolled lanes beside upcast ones sums a permuted view of the products;
    its products fuse too. A product selected against `+0.`, as a padded trip's
    or one that a graph masks, fuses as the product of its factors selected
    alike, whatever views and further such selections lie around it, and so does
    a stack of products, as lanes computed in several vectors are. `fma(0, 0,
    acc)` is `acc + 0`. `Mulacc.factors` finds the factors when the sum is
    lowered, and the graph holds the multiply-adds from then on, so no later
    rewrite of a product separates it from its sum;
  - no decomposition makes `a * b + c` a `Mulacc`: every other product and sum
    keeps the two roundings the graph states. The polynomial of an `exp2` is
    written in `Mulacc`s to begin with (D126);
  - a float `Mulacc` that a graph states, as rune's lowering of `Nx.fma` does,
    folds and evaluates rounded once, where `python_alu` rounds twice: at
    float64 on unbounded integers, as OCaml's `Float.fma` rounds a subnormal
    result twice on Windows, and below by a sum rounded to odd at double
    precision, which the dtype's truncation rounds once. A `Mulacc` moves inside
    the Invalid gate of each operand, and an Invalid operand makes it Invalid,
    as `pm_data_invalid` does for binary operations; no tinygrad tensor graph
    holds `MULACC`, so it has no such rule;
  - a `Mulacc` of a half, a bfloat16 or an 8-bit float rounds once too. A
    target writes it natively where its specification states one rounding
    (`Renderer.t.fma`): CUDA's `__hfma` of halves from capability 53 and of
    bfloat16s from 80, HIP's `__builtin_fmaf16`, Metal's `fma` of halves from
    Apple family 4 (fast math off), and Clang's `__builtin_fmaf16` and
    `__builtin_elementwise_fma` of halves on arm64 with `fp16` (FEAT_FP16),
    LLVM's fma of a legal half type, one `fmadd` or `fmla`.
    Elsewhere its operands widen to a float32, where their product is exact,
    a bfloat16's within guards at the ends of its range; the sum is rounded
    to odd there, and the cast back rounds once (Boldo and Melquiond, IEEE
    Trans. Computers 57(4), 2008, Theorem 3). An e4m3 or e4m3fnuz `Mulacc`
    keeps the float32 multiply-add, which rounds once on every finite
    triple. A bfloat16 `Mulacc` compiles on Metal. For a target that flushes
    subnormals, Metal's, a lane whose operand, product, sum or result is
    subnormal in its type is not promised one rounding; every other lane is:
    the float32 route keeps an addend below `2^-125` whole.
- **Reason:** (b). A reduction's result is in the rounded-sum class (RFC 0012's
  Law 1), whose error bound a fused multiply-add stays within; every other
  compiled result meets eager nx, which rounds a product and a sum apart, and
  rune's two-part products and sums are exact only where each operation rounds
  as written. The fusion is the IR's, so that only a sum's products fuse, where
  a compiler's contraction fuses any `a*b + c` of an expression. `Nx.fma` (RFC
  0015's D3) states a `Mulacc` whose compiled bits must be eager's, so its fold
  rounds once too, and `Nx.ewma`, built on it, compiles. Fusing a sum's products
  is (d): on fudge rune's `Jit/matmul-64` takes 7.3 us fused against 49 us, and
  the tolk bench's `lorenz/r_128_16_3_4_4_3_3_400_400/heuristic` 0.79 ms against
  1.47 ms. A narrow float's `Mulacc` is (e): the bits of one graph differed
  between hosts and between targets.
- **Pinned by:** `Tolk.Compiler_cpu › objects › a product and a sum written
  apart each round to their type`; `Tolk.Compiler_metal › compiler › a product
  and a sum compile under the no-contraction pragma`. NVRTC and HIP are README's
  hardware checks. `Tolk.Codegen › multiply-adds › a sum of products adds each
  into its running sum rounded once, of` 2 and `› of 64` and `› a sum of
  products unrolled beside upcast lanes adds each into its running sum rounded
  once` and `› a product and a sum outside a reduction are not fused`, `› a sum
  fuses › *`, `› a product under a mask, in any tile, has the bits of its factors
  with zeros where the mask fails › *` and `› a sum of products adds its terms in
  the order stated › *`, for any length, tile and unroll, on the host, by Clang
  and by both of CUDA's renderers; the Codegen and C-style goldens, with tolk's
  output naming D25 in `.tolk` files beside them. `Tolk.Ops › exec_alu › a float
  multiply-add folds rounded once` (its float32 case past a double's rounding
  ties to the wrong float32 when the sum is not rounded to odd); `Tolk.Shape › symbolic_simple › invalid values ›
  an operation on a gated value moves inside the gate` (its multiply-add rows)
  and `› an operation on invalid is invalid` (row `a multiply-add`). In rune,
  `Lower_arith › exact kinds of two and three operands give eager's bits` and
  `Lower_real › exact › fma`, and `rune jit › Numerics › jit gives eager's bits
  for exact functions`. On rune: missing for a sum's products and for
  `Nx.ewma`. A narrow float's `Mulacc`: `Tolk.Codegen › a multiply-add of
  narrow floats rounds once › of halves`, `› of bfloat16s`
  and `› of float8 <format>s` for e5m2, e5m2fnuz, e4m3 and e4m3fnuz, each on
  the host and each GPU, in 1, 4 and 8 lanes, against the exact sum rounded
  once; on the host also at `arm64,generic` and `arm64,generic,fp16`, the
  second written by `fmla` and `fmadd`, which `Tolk.Compiler_cpu › a half
  multiply-add on arm64` checks in the object.

## D26. A minus never meets a minus in C-style source

- **tinygrad:** `renderer/cstyle.py` `CStyleLanguage.code_for_op` (`Ops.NEG` is
  `(-{x})`, `Ops.SUB` is `({a}-{b})`) and `base_rewrite` (a negative constant
  is written with its sign, `-1.0f`).
- **tolk:** `Cstyle.minus`, and `Neg` and `Sub` in `Cstyle.code_for_op`.
- **Differs:** a subtraction or a negation whose operand is a negative
  constant is written with a space between the two signs: `(a- -1.0f)`,
  `(- -1.0f)`. tinygrad writes `(a--1.0f)` and `(--1.0f)`, which C, Metal,
  CUDA and HIP read as the decrement operator and reject. Every other source
  is written as tinygrad writes it.
- **Reason:** (b). rune lowers `Nx.sub` to `Ops.sub` (rune's
  `Lower_real.binary`), so a difference of a negative constant, as
  `Nx.sub_s x (-1.)` states, can reach the renderer, and a rejected source is
  a failed program. No rune test is shown to reach it. A negation is spaced
  the same way so that no source holds `--`; no known path brings it a
  negative constant, since constant folding turns a negated literal into a
  literal.
- **Pinned by:** `Tolk.Cstyle › render › a minus before an operand's minus
  stays apart › *` (every renderer) and `› the host computes a difference
  with a negative constant`.

## D27. A constant or a move keeps a NaN's bits

Each part is one layer of the head's NaN rule: a float constant is its bits
(D27), and a move or a negation keeps them.

### Constants keep a NaN's bits

- **tinygrad:** `dtype.py` (`DType.const` makes every NaN `math.nan`),
  `dtype.py` (`ConstFloat` compares every NaN equal to every other),
  `dtype.py` (`float_to_fp8` stores every E5M2 NaN as S.11111.11, and
  `fp8_to_float` reads every 8-bit NaN code as a NaN of no payload, positive
  but in E5M2), and `uop/symbolic.py` (`fold_bitcast` converts the constant
  with `truncate` before reading its bits).
- **tolk:** `Dtype.equal_const`, `Dtype.hash_const` and `Dtype.const`;
  `Dtype.to_bits` and `Dtype.of_bits`; `Ops.key`;
  `Shape.fold_bitcast`.
- **Differs:** a float constant is its bits. `Dtype.const` keeps a NaN's sign
  and the payload its type holds, a signalling NaN staying one, in a float
  that has infinities, and its sign in `Fp8e4m3`; an fnuz format has one NaN.
  Storage moves an 8-bit NaN's bits as nx stores them: an `Fp8e5m2` NaN keeps
  its sign, its quiet bit and the top bit of its payload, `S.11111.qp`, as a
  16-bit NaN keeps as much as its format holds, so `Dtype.nan` stores as
  `0x7E` where tinygrad stores `0x7F`; an `Fp8e4m3` NaN keeps its sign both
  ways. Every 8- and 16-bit word then comes back through a bitcast to its
  float. Constants compare and hash by their bits, so NaNs of different bits
  are different nodes with different keys: a schedule cached under one NaN's
  key is never the schedule of another's. A parameter's bounds and value key
  by their bits too. No golden reads a key; tinygrad's writes every NaN
  `nan`. `fold_bitcast` reads a float constant as its
  type stores it, where tinygrad's conversion quiets a signalling NaN and
  makes an 8-bit NaN canonical. A NaN an operation makes from other values
  is `Dtype.nan`, tinygrad's `math.nan`, whatever the host's FPU gives, so
  that folding does not depend on the host: `exec_alu` makes the NaN of an
  invalid operation (`inf - inf`, `0 * inf`, `0 / 0`, a square root or
  logarithm of a negative) canonical, where x86 gives a negative NaN. The
  NaN rule leaves that NaN's bits free, so this part follows tinygrad.
- **Reason:** (b): under the NaN rule a bitcast keeps a NaN's bits, as a
  kernel's and nx's do, so a bitcast that rune folds must keep them, which a
  constant can only if it holds them, and in the bits nx stores for it; a
  rewrite must keep a graph's value.
- **Pinned by:** `Tolk.Ops › Identity › constants of other bits or kinds
  are different nodes`; `Tolk.Ops › key › tells apart NaN constants of
  different bits`; `Tolk.Ops › exec_alu › an invalid operation's
  NaN is the canonical positive quiet NaN, whatever the host gives`;
  `Tolk.Shape › symbolic_simple › casts › a bitcast round trip of a word
  through a float folds to the word: every 8-bit word, and each 16-bit word of
  an exponent all zeros or all ones`; `Tolk.Dtype › Data types › const ›
  keeps the bits of every word of an 8- or 16-bit float`; `Tolk.Dtype › Casts ›
  to_bits › moves a NaN of a float with infinities, with its sign and as much
  of its payload as it holds`, `› stores an Fp8e4m3 NaN as 0x7F or 0xFF, of
  its sign, and an fnuz NaN as 0x80` and `› stores each narrow float as its
  golden states` (the `fp8e5m2` rows of `nan` and `-nan`); `Tolk.Dtype ›
  Casts › of_bits › gives a Bfloat16 or
  Fp8e5m2 NaN the sign and payload of its bits` and `› gives an Fp8e4m3 NaN
  the sign of its bits, and an fnuz NaN positive`; `Tolk.Dtype › Casts ›
  bitcast › reads each value's bits as its golden states › bitcasts.golden`
  (the rows from an `fp8e5m2` `nan`) and `› gives back every word through an
  8- or 16-bit float`;
  `Tolk.Cstyle › render › writes each recorded kernel as its golden states ›
  cuda_inf_nan_fp8e5m2.golden`, `› hip_rdna4_inf_nan_fp8e5m2.golden` and
  `› hip_cdna4_inf_nan_fp8e5m2.golden`.

### A move of an emulated float keeps its bits

- **tinygrad:** `codegen/decomp/dtype.py` (`pm_float_decomp`, which
  widens every load of an emulated float to the emulating float and narrows
  every store back); `renderer/cstyle.py` (`CUDARenderer.render_kernel`, which
  declares vectors of `half`, `bfloat16` and the 8-bit floats only).
- **tolk:** `Decomp_dtype.moved` and the store rule of
  `Decomp_dtype.pm_float_decomp` that stores it; `Cstyle.cuda_kernel`.
- **Differs:** a store of a value that moves stored bits without arithmetic
  (a load, a constant the float holds exactly, a bit reinterpretation of an
  integer, a selection between such values, and stacks and lanes of them)
  stores those bits, as the storage's unsigned integers, where tinygrad's
  widening and narrowing makes every NaN its format's quiet one. Arithmetic
  still converts, and gives a NaN as the NaN rule allows (D9). A move keeps a
  merged access's lanes together, so it loads and stores vectors of the
  storage, which CUDA does not name as the
  renderer writes them (`unsigned_short4`, `unsigned_char4`): the CUDA
  renderer declares a vector of `unsigned char` or `unsigned short` as it
  declares one of `half`, but for 2 and 4 bytes, which it writes as one
  integer word (D482).
- **Reason:** (b). Under the NaN rule a move keeps a NaN's bits, and nx's
  eager copy, movement or `where` keeps a signalling NaN, so a compiled
  function computes what it computes eagerly only if the emulated moves keep
  the bits too. rune stores the 8-bit floats and `float4_e2m1fn` as `uint8`
  (`Lower_arith.of_byte`, `Lower_arith.to_byte`), so tolk no longer emulates
  an 8-bit float for it, and `float16` and `bfloat16` in their own types
  (`Lower_arith.dtype`), so the move that remains is a compiled copy of
  `bfloat16` or `float16` storage on a target that emulates it: `bfloat16` on
  a riscv64 host, on an Apple GPU before family 6 and on CUDA before sm_80.
- **Pinned by:** the `Decomp_dtype` suite (`test/codegen/decomp/decomp_dtype`):
  `pm_dtype_decomps › narrow floats › an emulated copy keeps every code, a
  signalling NaN's included`, `› an emulated selection keeps every code, a
  signalling NaN's included` and `› a bit reinterpretation reads and writes a
  narrow float's storage`, on every emulated float, and the goldens of the
  `where`, `flip`, `gather`, `pad` and `bitcast_from_storage` kernels; the
  Codegen suite's `emulated floats' vectors on
  CUDA › a copy of every code, a thread's lanes moved together, keeps it`
  (`bfloat16` on sm_75, `fp8e4m3` on sm_80 and `fp8e4m3fnuz` on sm_89) and
  `› writes an sm_75 copy of bfloat16 lanes with its vector declared`. On
  rune: missing.

### A NaN constant is written from its bits

- **tinygrad:** `renderer/cstyle.py` `base_rewrite` (every NaN constant is
  the language's `nan` cast to its type), `CStyleLanguage.nan` (`NAN`),
  `ClangRenderer.nan` (`__builtin_nanf("")`), `CUDARenderer.render_kernel`
  (`#define NAN (__int_as_float(0x7fffffff))`) and `HIPRenderer.__init__`
  (HIP's 8-bit floats, `f32_to_fp8(NAN, …)`).
- **tolk:** `Cstyle.nan_const`, the `bitcast` of each language
  (`Cstyle.cstyle`, `Cstyle.metal_lang`, `Cstyle.cuda_lang`) and
  `Cstyle.cdna_rewrite`.
- **Differs:** a NaN constant (D27) is written as the language's bitcast of
  its bits, an unsigned literal of its width:
  `__builtin_bit_cast(float, (unsigned int)(0xffc00005u))` in C and HIP,
  `as_type<float>(…)` in Metal, `tg_bitcast<float>(…)` in CUDA. A program
  stores the constant's sign and payload, a signalling NaN staying one,
  where tinygrad's stores the conversion of one NaN of the language. An
  infinity's writing is unchanged.
- **Reason:** (b). Under the NaN rule a move keeps a NaN's bits. rune lowers
  every float constant from the bits nx stores for it (rune's `Lower.padded`
  fills a padded load with its fill's bits through `Shape.pad`), and padding
  moves those bits into the result, so a compiled kernel must store the bits
  eager nx stores, as it must store the bits of a constant folded from a bitcast
  (D27).
- **Pinned by:** the `Codegen` suite (`test/codegen/codegen`): `a NaN constant
  is stored with its sign and payload › *`; the `*_inf_nan_*` goldens of
  the `Cstyle` suite, for every renderer, and its `render › the host stores a
  NaN constant with its sign and payload`.

### A folded selection or negation keeps a NaN's bits

- **tinygrad:** `uop/ops.py` (`exec_alu`), which truncates every
  result to its type through `dtype.py` (`truncate`), whose
  conversions to `float`, `half` and `bfloat16` quiet a signalling NaN.
- **tolk:** `Ops.exec_alu`, whose `Where` and `Neg` give a NaN as
  `Dtype.const` holds it, and `Shape.fold_const_alu`, which reads a float
  constant operand as `Dtype.const` holds it, its bits (D27).
- **Differs:** a folded selection is the NaN it picks, and a folded negation
  that NaN with its sign flipped, a signalling NaN staying one, in a float of
  16 bits or more. Every other operation still truncates its result. tolk
  has no absolute value or sign copy among its operations: rune computes
  both on a float's bits (`Lower_bits`).
- **Reason:** (b). Under the NaN rule a selection and a negation keep a
  NaN's bits, as LLVM's LangRef states ("Behavior of Floating-Point NaN
  values"). nx's `where` keeps a signalling NaN, and rune lowers it to
  `Ops.where` (`Lower_arith`), so a selection tolk folds must give the bits
  the kernel's selection gives. The `Neg` half has no rune call site (rune
  negates on a float's bits, `Lower_bits.negated`; `Op.Neg` reaches the
  folder only from `Decomp_op`'s rewrite of `x * -1`) and rests on D27's
  rule that a rewrite keeps a graph's value: a `Neg` the folder leaves
  renders as C's `-x`, which flips the sign bit alone.
- **Pinned by:** `Tolk.Ops › exec_alu › a selection keeps a NaN's bits and a
  negation flips only its sign, a signalling NaN's included`; and
  `Tolk.Shape › symbolic_simple › constants › a folded selection keeps a
  signalling NaN's bits, and a negation flips only its sign`. On rune:
  `Lower_arith › a folded selection of a NaN keeps its bits, a negation flips
  only its sign and an absolute value clears it`.

### Clang selects a 16-bit float by its bits

- **tinygrad:** `renderer/cstyle.py` `CStyleLanguage.code_for_op`'s
  `Ops.WHERE` (`(c?a:b)`) and `base_rewrite`'s gated `Ops.LOAD`
  (`(gate?*p:alt)`), under `ClangRenderer.type_map`, which renders a half as
  `__fp16`, and a bfloat16 as a `__bf16` off x86.
- **tolk:** `Cstyle.bit_where`, Clang's `code_for_op` of `Op.Where`, and
  `Cstyle.bit_loads`, in its rewrite, for `Float16`, and for `Bfloat16` where
  it is a `__bf16`.
- **Differs:** a scalar selection of such a value, and a gated load's merge
  with its alternative, choose between the arms' bits:
  `__builtin_bit_cast(__fp16, (unsigned short)((c?A:B)))`, each arm read as
  an `unsigned short`. Clang computes `c?a:b` of two `__fp16`s in float and
  narrows the result back, which on x86 (`vcvtph2ps`, `vcvtps2ph`) quiets a
  signalling NaN wherever LLVM's folds leave the round trip. A `__bf16` is
  not promoted, but riscv64's backend, in clang 19, moves a selected one
  through float32 and narrows it with `__truncsfbf2`; arm64's keeps its bits,
  and takes the rule for one form across targets. Vector selections are not
  promoted and are unchanged.
- **Reason:** (e): a move keeps a NaN's bits. rune's scatter selects an
  element no update reaches from its target, and for a half `Add` on the
  host, in the kernel its comparison form makes, `0x7c01` came back
  `0x7e01`.
- **Pinned by:** the Cstyle suite's `clang › a selection and a gated load of
  a 16-bit float held as a storage format choose between bits` (the source of
  each Clang target); the goldens `clang_selected_half` and
  `written`; rune's `Lower_index › gathers and scatters › a scatter keeps the
  bits of each element no update lands on` and `Rune.jit`'s `a scatter keeps
  the bits of each element no update lands on`, on the host and on a GPU.

## D28. A host program has rig's entry

- **tinygrad:** `codegen/__init__.py` (`pack_args`: a kernel of a
  renderer with `packed_args` loads its arguments from one byte parameter at
  the offsets of `TinyELF.iter_sig`), `do_compile` (the binary is
  the source compiled), `runtime/ops_cpu.py` (`CPUProgram.__call__`,
  which packs the arguments at those offsets and calls the kernel once with
  their address).
- **tolk:** `Compiled_text.with_entry`, `Codegen.do_compile`.
- **Differs:** a program for a CPU target is compiled from its source with
  the kernel renamed `NAME_` and an entry `NAME` appended:
  `void NAME(const void *p, long long first, long long end)`. `p` points to
  the bytes of the kernel's arguments, the ones the kernel takes, and the
  entry passes them on. A split program (D80) reads its bounds from the
  bytes; its entry runs the iterations `first` to `end - 1` through a copy of
  the bytes that holds `first` and `end` as its bounds, made with
  `__builtin_memcpy_inline`. It does not check them: a launch's groups times
  its threads are the loop's iterations. The program's
  source is the renderer's; only its binary differs.
- **Reason:** (c). rig's host calls linked code with one ABI,
  `void f(const void *params, int64_t first, int64_t end)`, places each
  buffer's address among the parameters, and runs a launch's blocks on
  several cores at once, each call with its own `first` and `end`. `NAME` is
  `Renderer.symbol` (D485), and on x86_64 Windows the entry is declared
  System V's (D178). The copy is inline because Clang compiles a copy of
  many bytes as a call of the process's `memcpy`, which a remote Windows
  host's object, whose target names no system (D178), would call by System V.
- **Pinned by:** the `Tolk_engine` suite, `host programs in blocks › a run
  writes each of its iterations once`; the `Codegen` suite, `programs › a
  host program runs as a launch of rig's host, with ten scalars past the argument registers` and
  `› a split host program calls no function it does not define`; the
  Tolk_engine suite, `host programs in blocks › a program writes the same
  bits in any blocks` and `link and run › custom kernels with
  variables` (four tests).

## D29. A float32 tensor core takes operands widened from its narrow input

- **tinygrad:** `codegen/opt/postrange.py` `_apply_tc_opt` (a core applies
  only when both operands of the multiply have its input dtype) and
  `Scheduler._apply_tc_opt`.
- **tolk:** `Tc.factor`, and `Postrange`'s `try_core` and `use_wmma`.
- **Differs:** a core whose input is a narrow float (`half`, `bfloat16`, an
  8-bit float) and whose output is `float32` also takes a `float32` operand
  that is a cast of its input dtype, and multiplies the narrow value. The core
  and the widened products may differ in bits within `Nx.contract`'s bound,
  `γ(K + 1, 2u) (|init| + Σ|a||b|)` for `float32`'s `u`; a core shown to
  exceed it is disabled. A core with a narrow output takes no widened operand,
  since its sum rounds to the narrow type. A `float32` operand that is not
  such a cast takes no core, and tolk never narrows one by a cast that rounds
  (a type the narrow one holds exactly enters at it, D451): a `bfloat16`
  core would round a value the program did not round, outside
  `Nx.contract`'s bound. So attention's values, `float32` weights by
  `bfloat16` values, run without a core. A program that wants the core rounds
  its operand itself, and this rule then applies. rune never gives tolk an
  8-bit float (rune's `Lower_arith.dtype` stores each as `Uint8`), so no
  contraction of rune's reaches an 8-bit core. Cores are tried in the
  renderer's order, so Metal keeps its `float32` core, which comes first.
  tinygrad's `dot` never builds the widened form, so its goldens do not
  change.
- **Reason:** (b). rune's contraction lowering (`Lower_reduce.entered`) casts
  each operand to the accumulator's type, `MUL(CAST f32 a, CAST f32 b)` summed
  at `float32`; without this rule it takes no tensor core on CUDA or HIP,
  where the `float32` core is TF32 or absent, and gpt-oss's `float16` and
  `bfloat16` products on CUDA lose theirs.
- **Pinned by:** the Postrange suite, `apply_opts › optimises each recorded
  kernel as its golden states › tc_{cuda,amd}_widened_{half,bfloat}.golden`
  (CUDA sm_89 and HIP gfx1100) and `›
  tc_{cuda,amd}_widened_{half,bfloat}_shaped.golden`, with
  `apply_opt › optimising keeps a kernel's writes › tc_widened_*_16 ›
  tc_*_widened_*_shaped`. On rune, which widens by tolk's cast
  (`Lower_arith.decode`): `test_jit_gpu`'s `products › a float16 or bfloat16
  matmul is within its bound of the exact product`, on the machine's first GPU,
  at extents the core takes and refuses, with `› sixteen terms under float32's
  unit hold the bound` and `a contraction on matrix units holds its bound › *`;
  these pin `Nx.contract`'s bound, `γ(K + 1, 2u) Σ|a||b|`, only, since whether
  a core was taken is not observable through rune. The Codegen suite's `tensor
  cores on CUDA › a float32 operand by a widened bfloat16 takes no core, and is
  the exact product` pins the refusal.

## D31. Payne-Hanek reduces exactly, to the nearest quadrant

- **tinygrad:** `codegen/decomp/transcendental.py` `payne_hanek_reduction`
  and `sin_poly_large`.
- **tolk:** `Transcendental.one_over_two_pi`, `Transcendental.turn_fraction`,
  `Transcendental.radians` and `Transcendental.payne_hanek`.
- **Differs:** tinygrad rounds the quotient on `f < 0.5`, `f` frexp's mantissa,
  which never holds, so it returns the fraction less a quarter turn and the next
  quadrant: `|r|` reaches `pi/2` and a tiny remainder loses its low bits. It
  multiplies 32 bits of the mantissa by 96 bits of `2/pi` from a table of 190
  bits, so a float64 is reduced wrong from about 30 up, and beyond the table's
  bits for large exponents. Here the quotient rounds to the nearest quadrant on
  the fraction's top bit, so `|r| <= pi/4`; the whole mantissa, 24 bits or 53 in
  two words, is multiplied by the bits of `1/(2pi)` at its exponent, from a
  table of 1312 bits that covers a float64's greatest exponent, to 128 bits of
  the fraction, carried word by word; the table's words are selected by one
  selection per bit of their index, where tinygrad's `_take` compares the index
  with each position; and the remainder is the signed fraction, summed exactly
  in two floats from parts that convert exactly and multiplied by `2pi/2^64` in
  two floats (D126). The remainder is within an ulp of the exact one in float32
  and float64, `6381956970095103 * 2^797`, the float64 nearest a multiple of
  `pi/2`, included.
- **Reason:** (e). tinygrad multiplies 32 bits of a float64's mantissa, so its
  float64 sine of `12 pi + 0.1` is `0.09983340185` where it is
  `0.09983341665`, about 10^9 units off. A remainder near a multiple of `pi/2`
  loses its low bits in the quarter turn it subtracts. Selecting the words by
  bits: (d), since a float64's index has 34 positions: tolk's bench row
  `host/sin_nested_8` takes 15.6 us against 27.4 us in Clang's code (mochi, to
  re-measure on fudge).
- **Pinned by:** `Tolk.Transcendental › accuracy › exp2, log2 and sin are
  within an ulp of the values their golden states › accuracy.golden`, whose
  sines near multiples of `pi/2` are their remainders; the `xsin_*` and
  `values` goldens; tolk's bench row `host/sin_nested_8`.

## D41. The memory plan holds no copy past its last call, and plans a device's copies with its kernels

- **tinygrad:** `codegen/memory.py` `memory_plan_rewrite` (`buf_hold`, a
  copy's buffer living `last - first + 1` calls past its last; `_key`, a lane
  for a device's copies and one for its kernels).
- **tolk:** `Memory.lives` and `Memory.plan_device`.
- **Differs:**
  - A copy's buffer is free from the call after its last, as a kernel's is,
    where tinygrad holds it as many calls again.
  - Copies and kernels of a device share one lane in every schedule, where
    tinygrad keeps copies in a lane of their own. Across devices rig orders
    by allocation, which a lane avoids only in part. Where a host-run device's
    work reuses bytes a GPU copy touched, the call waits for the GPU. A copy
    lane avoids that case but not host work that writes the lane after a GPU
    copy used it; removing the wait is rig's to do.
- **Reason:** (c) for the hold: an arena is one rig allocation, and rig orders
  work that writes an allocation after every use of it by any device
  (`Rig.section-order`, rule 3, Memory), its device's work by device order
  (rule 1) and the parts of a submission that share memory (rule 2), and
  `tolk.engine` passes no unordered ref, so a later call that reuses a copy's
  bytes follows the copy, and the hold only costs memory: tinygrad's
  `test_deferred_copy_frees_chain` schedule needs 512 bytes with it and 256
  without. (b) for one lane: the same order makes a copy lane guard nothing on
  one device, and rune's fully sharded steps hold within RFC 0005's bound for a
  schedule linked per run (D173) only with one.
- **Pinned by:** the Memory suite (`test/codegen/memory`): `memory_plan_rewrite
  › a copy's buffer is free from the call after its last` and `› a copy's
  buffer and a call's of one device share bytes once their lives are apart`,
  the recorded `copy_chain`, `copies_share`, `random_*` plans, and the props
  over drawn schedules (`› each device has one arena of bytes`, `› buffers
  whose lives meet share no byte`); the Jit suite's `jit_lower › arenas › a
  device's buffers share one arena, a copy's among them` and its recorded
  `weights_copy_lowered`, `held_constant_lowered`,
  `split_multidev_xfer_lowered` and `split_multidev_copy_lowered`.

## D44. An integer cast of a weak expression computes in integers

- **tinygrad:** `uop/weak.py` `cast_weak_srcs`; `dtype.py` `promo_lattice`,
  `least_upper_dtype`.
- **tolk:** `Uop_weak.cast_weak_srcs`.
- **Differs:** a cast to a committed type over a weak expression commits the
  expression at the least upper type of the cast's type and the committed
  types of the expression and its weak sources. Where that type is a float and
  the cast's type an integer, the expression computes at 64 bits here, as D507
  states, and the 64-bit result converts to the cast's type as C converts an
  integer. tinygrad computes such an
  expression in float32, since a 64-bit unsigned integer and a signed one meet
  only at a float: `(b * 3 + 1).cast(dtypes.uint64)` rounds past 2^24. Every
  other cast commits as tinygrad's does.
- **Reason:** (b): rune's scatter kernel (`Lower_index.walk`) casts a run's
  first position, `g * len` over a weak range `g`, to `Uint64`; in float, one
  past 2^24 rounds and updates land in the wrong run.
- **Pinned by:** the Uop_weak suite (`test/uop/uop_weak`): `pm_commit_weak ›
  a 64-bit unsigned cast of a weak expression keeps its value past a float's
  precision` and `pm_commit_weak › computes an integer cast in integers`. On rune: missing (no test scatters past 2^24 positions).

## D50. Every C-style renderer writes a division; a product by a reciprocal stays one

- **tinygrad:** `renderer/cstyle.py` `CStyleLanguage.code_for_op` (no
  `FDIV`) and `ClangRenderer.code_for_op` (Clang's adds it);
  `codegen/decomp/op.py` `get_late_rewrite_patterns` (a target that lists
  `FDIV` gets its reciprocals as divisions, and `a * (1/b)` as `a/b`).
- **tolk:** the `FDIV` rule of `Cstyle.base_rewrite`; the `FDIV` rules of
  `Decomp_op.late_patterns`, which turn a reciprocal into `1/x` and nothing
  else.
- **Differs:** Metal, CUDA and HIP write an `FDIV` as `(a/b)`, as Clang does,
  where tinygrad's renderers fail on it. Their tables still leave `FDIV` out,
  so code generation keeps their reciprocals, and every kernel built from
  tinygrad's operations keeps tinygrad's source. On a target that lists
  `FDIV`, a product by a reciprocal stays a product: `a/b` rounds once where
  `a * (1/b)` rounds twice.
- **Reason:** (b). rune lowers nx's float division, and the power and the
  arc tangent built on it, to `FDIV`: eager nx divides as IEEE does, rounding
  once, as at `a = 0x0.000000016db99p-1022`, `b = 0x1.5d24f36473bb3p-998`,
  where a product by the reciprocal differs.
- **Pinned by:** the `Cstyle` suite (`test/renderer/cstyle`): `render › writes each recorded kernel as its golden states › <target>_fdiv_<type>`, for Clang, Metal, CUDA and HIP in each
  float type they have; `render › the operands tell a quotient from a
  product by the reciprocal` and `› Metal divides as IEEE does, rounding
  once`. The `decomp_op` golden `late_division_fdiv`; rune's
  `Lower_real › exact › fdiv` and `› recip`, and `rune jit › Numerics › jit
  gives eager's bits for exact functions`. On rune: missing for a product by a
  reciprocal at the value above. CUDA's and HIP's `/` are correctly rounded by
  their compilers' defaults, which is on the hardware checks of
  `test/README.md`.

## D54. Storage says what it knows of where it starts within 16 bytes

- **tinygrad:** `uop/ops.py` `ParamArg` (no such field);
  `codegen/late/coalesce.py` `memory_coalescing` (merges a run of `l`
  elements where `l` divides its element offset, taking every buffer to start
  on a 16-byte boundary); `codegen/__init__.py` `contiguous_mops_to_view`
  (stages a contiguous slice without a copy, which later kernels read with
  vector loads that take it to start aligned); `uop/spec.py` `spec_shared` and
  `spec_kernel_graph` (a call passes whatever its arguments' starts).
- **tolk:** the fields `phase` and `align` of the type `Ops.param_arg`, and
  the functions `Ops.param_arg`, which checks them, and `Ops.new_buffer`, which
  takes them; `Shape.view_start` and `Shape.storage_phase`, which
  `Shape.param_like` gives a parameter and `Shape.custom_kernel` a placeholder,
  through `Shape.placeholder`;
  `Rangeify.storage_param`, which gives them a kernel's parameter;
  `Coalesce.memory_coalescing` (the merge); the calls' rule of `Spec.shared`
  and `Spec.kernel_graph`, and `Spec.verify_starts`, which
  `Compile.lower_and_compile` checks a schedule's calls by; `Memory.bytes` and
  `Memory.memory_plan_rewrite`, which plan storage at its phase, and
  `Jit.jit_lower` and `Schedule.create_linear`, whose storage keeps it.
- **Differs:** a parameter or buffer carries a congruence for its start: its
  first element lies `phase` bytes past a multiple of `align`, a power of two
  up to 16, and `phase` is a multiple of its element's size or of `align`,
  whichever is less. They default to `0` and `16`, tinygrad's assumption, so
  no graph of tinygrad's changes.
  - Off the CPU device, a run of `l` elements merges where `l` divides the
    element's count from that boundary and the run is no wider than `align`,
    so every vector access is aligned to its width; an access through a
    bitcast to elements of a size the phase is not a multiple of merges
    nothing. On the CPU device, whose vector types are aligned to their
    element (`renderer/cstyle.py` `ClangRenderer.render_vector_prefix`), the
    merge takes every buffer to start on a boundary of its widest access, as
    tinygrad's takes it on 16 bytes (the width, D187).
  - A parameter made from storage keeps the storage's congruence, moved by the
    bytes a shrink skips of the storage seen whole, or of a run of it, as a
    planned buffer is of its arena. A shrink by a symbolic start is known only
    modulo the largest power of two its moving bytes are a multiple of. A
    shrink past the first element of any other view, such as one that reorders
    or pads the storage or has a symbolic size, is known only to its element's
    size. Any other view of a view that reorders the storage keeps its
    storage's, and storage on a disk keeps the default.
  - A call's storage argument starts where its parameter in the body assumes:
    the specifications refuse a call whose argument's known start does not
    imply its parameter's. The kernel graph's excuses storage the call reads
    and also writes through another argument, which scheduling copies to the
    parameter's start (D428). Once scheduled and planned, each call of a
    kernel and each member of a launch is checked on its arguments without that
    excuse, before any kernel compiles and for every renderer
    (`Compile.lower_and_compile`). A launch's parameter starts where its
    argument does. tinygrad compiles such calls: two of its recorded captures,
    `input_view` and `planned_view_read`, read runs 8 and 4 bytes past the
    boundary their kernels assume.
  - A stage of a view of a buffer through movements and bitcasts is that view
    when the schedule finds it contiguous (`Schedule.contiguous_mops_to_view`),
    and storage the schedule allocates otherwise: it is known at phase 0 modulo
    the largest power of two up to the buffer's alignment that the byte of the
    view's first element is a multiple of, which holds of both, and modulo 1
    byte when a size is symbolic. A view whose first or last element is padding,
    or whose ends lie farther apart or closer than a run of its size, is never
    made the view, and its stage keeps the boundary.
  - A buffer takes its phase and its size of its arena (`codegen/memory.py`
    `memory_plan_rewrite`'s `nbytes`, its size alone), and lies its phase past
    its place, a multiple of 256 bytes.
  - rune's staged loops give each body parameter the alignment and phase of
    what the call passes it, and rune's programs over several devices give
    each piece of an argument the congruence it holds with the pieces of its
    layout on devices of its target, so that such pieces at different phases
    run one program. A custom kernel's placeholder starts where its
    argument's storage does, so that the kernel reads and writes a view where
    it lies; at the start a view and its copy share where scheduling may store
    the view whole first; and on the boundary where its type cannot take the
    start. The congruence is part of the graph, so of a program's cache key.
- **Reason:** (b). rune's jit runs a program over the storage it is given, each
  buffer at its phase (rune's `Compile.storage`), and mapped weights put a
  tensor at any byte offset of its file; a vector access from an address not a
  multiple of its width faults on CUDA, and on Metal reads the wrong elements
  once adjacent vector loads at constant offsets merge. On the host, in Clang's
  vector types aligned to their size, a range run as a batch
  faulted on x86's `movaps` for windows 4 bytes off, and norn's NUTS step on
  data read from its sixth double failed verification through a stage made the
  view (`Loop.cut`); on the CPU device those types are now aligned to their
  element.
- **Pinned by:** the `Coalesce` suite (`test/codegen/late/coalesce`): `memory_coalescing ›
  phase › one float past a boundary, eight loads are of one, two, four and one`, `›
  three floats past a boundary, a load of four starts at element 1`, `› stores
  start where loads would`, `› two halves past a boundary, a load of four
  starts at element 2`, `› floats known to start on 4 bytes alone are not
  merged`, `› floats known to start on 8 bytes merge in twos`, `› halves three
  past 8 bytes merge no wider than 8 bytes, from element 1` and `› on the CPU
  device, floats past a boundary merge as from one`, and the laws `aligns every
  vector access to its width, within its buffer's alignment` and `keeps the
  kernel's writes, on every renderer that merges, for every phase and
  alignment`; the `Ops` suite: `param_arg takes a phase that
  is a multiple of the element size below 16`, `param_arg takes an alignment
  that is a power of two up to 16, and a phase below it`, `pp_arg writes a
  parameter's phase that is not 0 and alignment that is not 16`, `equal_arg
  tells apart parameters that differ in phase` and `param_like keeps its
  storage's phase, moved by a shrink, and knows it modulo what a symbolic
  start moves by`; the graph format's round trip of `a buffer past a 16-byte
  boundary`; the `Schedule` suite's `disk_view_to_linear.golden`, a view 8
  bytes into a disk file whose parameter has no phase. In rune, `rune jit ›
  Compiled programs › an argument off 16 bytes`, 0, 4, 8 and 12 bytes into a
  window, `several devices › programs › devices reading pieces of a host value
  at two phases run one program` and `Compiled programs › a view off 16 bytes
  is read in place`; the `Shape` suite's `storage › custom_kernel's
  placeholders start where their arguments do`; the `Memory` suite's
  `memory_plan_rewrite › an arena is as large as its buffers reach, each its
  size and phase rounded up to 256 bytes` and `› a planned buffer is its
  arena's bytes from its phase past its place, viewed as its type`; the `Jit`
  suite's `jit_lower › phase › scratch keeps its phase in an arena` and `›
  scratch keeps its phase without the planner`; the `Schedule` suite's
  `writes over states › the copy of a state keeps the state's phase in an
  arena` and `› the copy of a state keeps the state's phase unplanned`, `calls
  of views › a kernel reads a view of storage off 16 bytes that it cannot
  take as it is` and `contiguous_mops_to_view › a stage of doubles one past a
  boundary is known to start on 8 bytes`, `› a stage of rows padded apart,
  starting one double past a boundary, is storage of its own on one` and `› a
  stage's alignment and phase hold of the storage it gets, a view or its own`;
  jera's `Split`, `Ode` and `Sde` suites' compiled marches, whose rows are
  padded apart; the `Spec` suite's `shared ›` and `kernel_graph › accepts a
  call whose arguments start where its parameters assume` and `program ›
  refuses a call of rows a float apart for a parameter that starts on 16
  bytes`; the `Shape` suite's `storage › storage_phase holds of the element a
  view by permutes, shrinks and reshapes starts at` and `launches › launch's
  storage parameters start where its arguments do`; the `Jit` suite's `jit_lower
  › refuses a recorded capture whose kernels read runs that start elsewhere than
  they assume`; the `Compile` suite's `lower_and_compile › refuses a kernel
  whose argument starts elsewhere than its parameter assumes, before any kernel
  compiles`; the `rune scan` suite's `compiled › rows of two doubles beside a
  carry read by halves`. On Metal: missing.

## D55. Metal names a vector after its element's one-word name

- **tinygrad:** `renderer/cstyle.py` `_render_dtype` (a vector after its
  element's `type_map` name, spaces made underscores) and
  `MetalRenderer.type_map` (renames only `uint` and `bfloat` of
  `CStyleLanguage.type_map`'s C names).
- **tolk:** `Cstyle.lang`'s field `vector_names`, which
  `Cstyle.render_dtype` reads, and Metal's in `Cstyle.metal_lang`.
- **Differs:** a Metal vector of `signed char`, `unsigned char`, `unsigned
  short` or `unsigned long` is a `char`, `uchar`, `ushort` or `ulong` vector;
  tinygrad writes `signed_char4`, `unsigned_char4`, `unsigned_short4` and
  `unsigned_long4`, which Metal does not have, so such a kernel does not
  compile. Scalars keep tinygrad's names. Metal's vectors have 2, 3 or 4 lanes.
- **Reason:** (b). rune's jit on Metal computes `Int8` and `Uint8` arrays
  (rune's `Lower_arith.dtype`, which also stores booleans and narrow floats as
  `Uint8`), whose upcast kernels hold `char4` and `uchar4` values.
- **Pinned by:** the `Cstyle` suite (`test/renderer/cstyle`): `render › writes each recorded kernel as its golden states › metal_vector_<element>_<lanes>`, for each element and 2, 3 and 4
  lanes, and `metal_vector_cast_char`; `metal › every recorded kernel
  compiles with the target's toolchain › metal_vector_*`, with MTLCompiler. On rune:
  missing.

## D56. The logarithm of a negative subnormal is NaN

- **tinygrad:** `codegen/decomp/transcendental.py` `xlog2` (selects NaN where
  `d < -0.0`, then `-inf` where the reciprocal of `d` is `-inf`, meant for
  `-0.0`).
- **tolk:** `Transcendental.xlog2`.
- **Differs:** the `-inf` select comes first and the NaN select after it, so
  `-0.0` gives `-inf` and every negative number NaN. In tinygrad's order a
  negative number whose reciprocal overflows to `-inf`, of magnitude below
  `2^-128` in float32 (`2^-1024` in float64, about `2^-16` in float16), gives
  `-inf`.
- **Reason:** (e). The logarithm of a negative number is NaN, where
  tinygrad's order gives `-inf`. rune computes `Nx.log2` with nx's sequence
  (rune's `Lower_real.log2`) and reads tolk's `Log2` only for attention's
  `lse`, the logarithm of a positive sum (rune's `Lower_attention.lse_of`),
  so no raven call site reaches the rule.
- **Pinned by:** the `Transcendental` suite
  (`test/codegen/decomp/transcendental`): `xlog2 › xlog2 of a negative number
  whose reciprocal overflows is NaN` and `› xlog2 of -0. is -inf`, and
  the negative float16 rows of `values.tolk` of magnitude below `2^-16`.

## D60. A loop of a call stays in the schedule

- **tinygrad:** `codegen/rangeify.py` `pm_split_kernels` (strips every movement,
  and makes a kernel of any end) and `add_range` (renumbers that kernel's
  ranges); `codegen/__init__.py` `create_schedule` (schedules the call of an end
  and drops the end); `uop/spec.py` `spec_kernel_graph` (device ranges only, no
  end).
- **tolk:** `Prepare.pm_loop_calls`, `Prepare.check_loop`,
  `Indexing.moves_with_loop`, `Rangeify.is_kernel` and `Rangeify.pm_split_kernels`
  (which keeps a loop of a call, and a view that moves with its range, or a run
  of storage, D350); `Schedule.scheduled` (`argument` and the kept end);
  `Ops.is_loop_range`, `Spec.loop_bound` and `Spec.kernel_graph`.
- **Differs:** an end of a precompiled call over loop ranges
  (`Axis_type.Loop`), `AFTER(buf, END(CALL(fn, args), r))`, is an effect of
  the kernel graph and no kernel.
  - `Prepare.pm_loop_calls` makes every loop of a call one: an inline call an
    end or a back edge runs is compiled on its own, where tinygrad's
    `resolve_function` inlines it into stores its `split_kernel` makes one
    kernel of, each run once over all trips; and an end of an end of a call is
    one end over the outer ranges, then the inner, where tinygrad's
    `create_schedule` asserts an end's source is a call.
  - Any other loop outside a kernel is refused when `Prepare.sequence` meets it,
    naming what it runs: an end of a call over a range of another kind, an end
    around a back edge, a group of effects or a linear of calls, and a back edge
    around anything but a call; tinygrad asserts in `create_schedule`, or fails
    its spec, or drops the loop. An end over weak ranges of a back edge of a
    call is a loop of lanes (D513), whose call is inlined into one kernel, as
    tinygrad's `resolve_function` inlines calls: it is no loop of the
    schedule.
  - The calls a loop runs, or an inner loop, are the body of a call it runs. The
    arguments that move with `r` stay views, `r` keeps its number, since
    `split_kernel` renumbers only the ranges of the kernel it makes, and
    `create_schedule` keeps the end around the call, ordered by the call's reads
    and writes. Once the body is scheduled and resolved, the schedule is `LINEAR
    [END(LINEAR [CALL k1; CALL k2; ...], r)]`, which the memory plan of a loop
    (D476) and `Tolk_engine.run`, a loop of rig's program (D146), run.
  - The kernel graph spec admits loop ranges, ends of calls over them, and
    views that move with them, whose bounds are constants, loop ranges, and
    weak integer sums and products of them, which a call may also pass as a
    scalar argument (D140); a range of any other kind outside a kernel is
    still refused.
- **Reason:** (b). rune's `Rune.scan` compiles its body once and runs it once
  per trip, in place over its carry and over rows of its inputs and outputs, as
  such a loop. The inline call and the end of an end keep that loop's meaning
  for every call a loop runs, however it is built: inlined as tinygrad would,
  the stores run once over all trips and a trip no longer reads what the trips
  before it wrote.
- **Pinned by:** the `Rangeify` suite (`test/codegen/rangeify`):
  `get_kernel_graph › loops of calls › a loop of a precompiled call is no
  kernel`, `› a loop of a call ends over the loop's range` and `› a loop's
  call reads views that move with its range`; the `Schedule` suite
  (`test/codegen/schedule`): `create_schedule › an end of a call over a loop
  schedules the call in its loop`, `› a loop runs after the call that writes
  what it reads`, `› a loop runs before the call that overwrites what it
  reads`, and `create_linear_with_vars › loops of calls › a loop of a
  precompiled call is a loop of its body's calls`, `› a loop inside a loop's
  body keeps its own end`, `› a loop outside a kernel that runs anything but
  one call is refused` and `› a loop of a call over a range of another axis
  type than Loop is refused`, each row at the top level and in a precompiled
  and an inlined body; the `Tolk_engine` suite (`test/engine/tolk_engine`):
  `link and run › a scan runs its body once per trip, carrying in place` and
  `› a scan's merged calls carry in place as its calls apart do` (D404), on
  the host and each GPU present; the `Tolk.Launch` suite's `create_schedule ›
  states › nested loops of a call run the outer range slowest`, `› a loop
  reads each run as its trip starts`, `› a loop in a body reads its parameters
  as each trip starts` and `› an After state's fixed run under a back edge`,
  with the loop's call inlined, the nested loops and the loop in a body also
  against `Tensors`. The `Spec` suite (`test/uop/spec`): `kernel_graph › loops
  of calls › accepts an end of a call over loop ranges`, `› accepts a view
  that moves with loop ranges, and its offset`, `› accepts a loop range`, `›
  refuses a loop of a call over a range of any other kind` and `› refuses a
  weak sum of a weak integer variable`; `verdicts.tolk`'s D60 rows.

## D63. Programs and schedules are kept on disk

- **tinygrad:** `codegen/__init__.py` `to_program_config`, `to_program_key`
  and `to_program_cache` (a dictionary of the process), and
  `lower_sink_to_linear`'s schedule cache (`schedule_config`; on disk from
  `SCACHE=2`); `helpers.py` `SCACHE` (`2` by default);
  `codegen/opt/postrange.py` `Scheduler.get_optimized_ast` (a kernel's name,
  coloured).
- **tolk:** `Codegen.program_key`, `Codegen.kept_on_disk` and
  `Codegen.made_program`; `Schedule.in_order`, `Schedule.schedule_key` and
  `Schedule.lower_sink_to_linear`; `Graph.cached`;
  `Postrange.Scheduler.get_optimized_ast`'s name; `Setting.scache` (`2` by
  default), `Setting.shaping` and `Setting.cc`; and `lib/dune`'s rule for
  `source_digest.ml`, written by `tools/source_digest.ml`.
- **Differs:**
  - The program `to_program` makes of a kernel, up to its source, is put in
    the disk cache (table `to_program`) as its graph's text (`Graph`), and a
    later process reads it back; tinygrad keeps it in memory. A program read
    back takes its binary from its compiler's table, under its source. The
    schedule `lower_sink_to_linear` makes of a function is kept on disk by
    default as tinygrad's is, as its graph's text (table `schedule_cache`);
    `SCACHE=1` keeps it in memory only.
  - Each key is the kernel or function, a function with its ranges and its
    storage replaced by placeholders numbered in order (the schedule is kept
    with the same placeholders and given back each function's own); for
    programs, the renderer and its target; the value of every setting and
    environment variable that shapes what compilation makes; and the digest of
    the library's sources, which dune computes when it builds the library.
  - Every variable is a setting declared with its reach (D114), among them
    those tinygrad reads with `getenv` where it compiles (`HCQ_NUM_SDMA`,
    `JITBEAM`), and the keys take every one that reaches output
    (`Setting.shaping`), one declared later by tolk or its caller included; a
    setting of the process alone, such as `DEBUG`, `PARALLEL` or `CC`, is not.
    One key serves memory and disk, so a setting changed by `context` makes the
    result again. tinygrad's keys take the settings `to_program_config` and
    `schedule_config` list. The compile cache's table names the compiler `CC`
    runs, where tinygrad's names Clang alone.
  - An entry damaged on disk is a miss, and is replaced. A whole one that is no
    graph raises `Invalid_argument`: tolk wrote it. The program of a kernel that
    asks for a beam search is not kept. A kernel's name holds no colour, where
    tinygrad colours it unless `NO_COLOR` is set. A program read back shows its
    source and instructions at `DEBUG` 4 and 7, as a compiled one does.
  - `lower_and_compile` reads the programs the disk keeps on the calling
    domain (`Codegen.read`) and hands only the others to `Worker.map`, where a
    tinygrad worker reads its compile cache. A compiled schedule is kept whole
    too (D460).
- **Reason:** (d): a later process's first compiled call of a model. On fudge
  at `PARALLEL=1`, rune's compile bench row `warm/model/schools-start`, a fresh
  process's first call over a disk cache an earlier one filled, takes 101 ms
  against 263 ms with binaries alone kept. Its other fudge rows: rune's
  `warm/linalg/eigh-8x8` and `WarmStart/chain-100`, and the tolk bench's
  `*/warm` rows. Reading on the calling domain: a read took 0.4 to 0.5 ms on
  fudge, less than a domain's start.
- **Pinned by:** the `Codegen` suite (`test/codegen/codegen`): `programs are
  kept › a program is made again under another value of ›` each setting,
  `programs are kept on disk › a program made by one process is read back by
  the next`, `› read reads back a program and its binary, and is none
  without`, `› a program made under one setting is not read back under
  another ›` each setting, `› a damaged entry is made anew, and replaced`,
  `› an entry of another build of the library is not read back`, and
  `› processes making one program at once all get it`; the
  `Schedule` suite (`test/codegen/schedule`):
  `create_linear_with_vars › schedules a body once › a body scheduled under
  one setting is scheduled again under another ›` each setting, a setting its
  caller declares among them, `create_linear_with_vars › keeps schedules on
  disk ›` the same as programs' for schedules, `› with SCACHE at 1, nothing is
  kept on disk`, `create_linear_with_vars › loops of calls › a loop whose
  range has another number is the same body` and `› a body that hits under
  other numbers keeps its own loops`, and `› schedules a body once › storage
  numbered in another counter state is the same body`; the `Helpers` suite's
  `shaping ›` tests; the `Compiler_cpu` suite's `cache › an object cached by
  the default compiler is not served under CC`; the `Codegen` suite's
  `programs are kept › read waits for no program being made`, and the
  `Compile` suite's `lower_and_compile in parallel › reads the programs the
  disk keeps without spawning a domain`.

## D64. A cast to a narrow float through a float32 rounds once

- **tinygrad:** `renderer/cstyle.py` `create_non_native_float_pats` (casts a
  source of any type but float32 to a float32, then to the narrow float).
- **tolk:** the cast rule of `Decomp_dtype.create_non_native_float_pats`, with
  `Decomp_dtype.narrow` (D9's).
- **Differs:** a renderer without arithmetic on a narrow float, Clang's on
  bfloat16 and HIP's on bfloat16 and the 8-bit floats, casts to it through a
  float32. A source more precise than a float32 (a float64, or an integer of
  32 or 64 bits) reaches the float32 rounded to odd, as an emulated cast's
  does (D9), so the cast rounds once, from the exact value, as the folder
  (`Dtype.truncate`) does. tinygrad rounds to the float32 to nearest, then
  again. No golden holds such a cast.
- **Reason:** (e). A cast is IEEE's conversion, one rounding: on the host,
  tinygrad's bfloat16 of the double `1 + 2^-8 + 2^-52` is `1.0` where it is
  `1.0078125`. rune hands tolk only a float32 to cast to a narrow float,
  rounding a more precise source to odd first with `Decomp_dtype.narrow`
  (`Lower_arith.store_real`), so no raven call site reaches the rule.
- **Pinned by:** the `Codegen` suite (`test/codegen/codegen`): `casts to
  bfloat16 › an integer or a double rounds once on the host`, for int64,
  int32, uint32, uint64 and float64 sources, among them doubles just past a
  tie, one of them subnormal. On rune: `Lower_arith › casts give eager's
  values`, whose float64 operands include the doubles one unit each side of
  the bfloat16 tie `1 + 2^-8`.

## D73. A gather is an INDEX of a tensor by a value with axes

- **tinygrad:** `uop/ops.py` `UOp._shape` (INDEX's shape: its index sources'
  shapes, then the rest of the source's), which no tinygrad pass puts in a
  tensor graph; `codegen/rangeify.py` `count_uses`, `pm_add_ranges` and
  `pm_push_ranges`; `codegen/prepare.py` `_mop_index`.
- **tolk:** `Indexing.is_gather`; `Rangeify.count_uses` (its `gathered`),
  `Rangeify.add_ranges`, `Rangeify.index_of_index` and `Rangeify.moved`;
  `Prepare.mop_index`; `Indexing.hold_reads`, through which both move an index.
- **Differs:** an `INDEX` whose one index source has axes, `INDEX(x, L)`,
  reads `x` at the row each element of `L` holds, and its shape is `L`'s
  followed by the rest of `x`'s. The scheduler takes it as a load:
  - `x` is stored whole unless it is storage, so a view of storage is read
    through its movements;
  - the gather takes one range per axis of its shape: the leading ones read an
    element of `L`, the row of `x` the trailing ones read; several indices with
    axes split the leading ranges between them in turn;
  - an index that reads a value moves through a movement with each read, of a
    weak type too, held as a parameter of its bounds, so the index's
    simplification neither rebuilds the stores a state it reads is ordered after
    nor rewrites a value that still has axes. The index is in range: rune clamps
    it and selects `0` where it was not.
- **Reason:** (b): rune's gather (`Lower_bits.take`, which `Lower_index.gather`
  calls) emits this INDEX for `Nx.take` and `Nx.take_along_axis`.
- **Pinned by:** the Rangeify suite's `gathers` programs (`index_rows`,
  `index_rows_computed`, `index_read_twice`, `index_under_reduce`,
  `index_broadcast`, `index_view_source`, `index_zip`, `index_of_index`,
  `index_zero_fill`, `index_assign_self`) and their kernel graphs, and its
  `elements › an index by two values with axes reads each pair's element` and
  `› a gather at positions its clamp decides reads that row`; the Prepare
  suite's `gather_of_self`, `gather_by_self` and `gather_of_reshape`, and
  `pm_mops › an index that loads from a storage state moves with the state as it
  is`; `Tolk.Codegen › index_lanes › a window's lanes hold the state its start
  loads as it is`; rune's `Lower_index` suite: `gathers and
  scatters › gathers give eager's bits`, compiled on the host.

## D74. Float arithmetic has bounds, and a bounded sine takes the short reduction

- **tinygrad:** `uop/ops.py` `UOp._min_max` (bounds binary operations on
  integers only, has no case for `TRUNC` or `NEG`, bounds a `WHERE` by both
  its branches whatever selects them, and gives a value or cast it cannot
  bound its type's `min` and `max`, finite in the 8-bit formats without
  infinities, `dtype.py` `DType.max`); `codegen/decomp/transcendental.py`
  `xsin` (builds the Payne-Hanek reduction unless its caller passes `fast`,
  choosing at run time with `x_abs < switch_over`, which `symbolic_simple`
  does not fold).
- **tolk:** `Ops.unbounded`, `Ops.compute_min_max` (its `Where`, `Trunc`
  and `Neg` cases), `Ops.selected`, `Ops.float_bounds` and
  `Ops.cast_bounds`; `Transcendental.xsin`.
- **Differs:**
  - A float sum, difference or product of operands with finite bounds has the
    bounds of its corners, computed in double and widened by a relative
    `2^-m` and the smallest normal of its type, `m` its mantissa's bits, so
    they hold the result rounded at its type, or flushed to zero; an operand's
    end within the subnormals counts as 0, for a target that flushes it. A
    result that may overflow its
    type, and one of a weak float, has the type's bounds.
  - A truncation's bounds are its operand's, truncated, and a float
    negation's are its operand's, negated and swapped.
  - A float selection by `a < b` narrows the branch it selects where the
    comparison holds, so where neither operand is NaN: `a` to below `b`'s
    greatest value, and `b` to above `a`'s least.
  - Finite float bounds state that a value is not NaN: a float that nothing
    bounds has infinite bounds, in `float8_e4m3` and the `fnuz` formats too,
    and a cast into a float keeps its source's rounded bounds only where they
    are values of its type, so a value cast from an unbounded float stays
    unbounded. A cast into a weak float rounds its bounds to doubles, as
    tinygrad does, whose cast of an infinite bound into an
    8-bit format without infinities is NaN and falls back to the type's finite
    bounds, where tolk's stays unbounded. Neither bounds a float comparison to
    `true`.
  - `xsin` of an angle whose bounds lie strictly within `switch_over` is its
    `fast` form, the Cody-Waite reduction alone.
- **Reason:** (d) for the arithmetic and the short reduction: the angle of a
  Gaussian draw is `2 pi u` for a uniform `u` in `[0, 1)`, and tolk's bench row
  `host/normal_f64` takes 3.5 us against 21.9 us without them in Clang's code
  (mochi, to re-measure on fudge). None for the truncation, negation and
  selection facets:
  rune's run-time selection of its long reduction (`Lower_real.trig_big`)
  compares the angle's bits, which no float bound reaches. The 8-bit half (a float without infinities is unbounded)
  has no rune consumer, since rune stores the 8-bit floats as `uint8` (D27);
  with the type's finite greatest value, a compiled sine, cosine or tangent of
  an 8-bit NaN gave -1, 0 and -452.
- **Pinned by:** the Ops suite (`test/uop/ops`): `vmin and vmax › of a
  float sum, difference, product or selection hold every value it rounds to,
  within the interval ops.mli states`, `› of a float operation of an operand
  within the subnormals hold the operand flushed`, `› of a float operation of
  an unbounded operand, or that may overflow, are its type's`, `› of a float
  selection by a < b narrow the branch it picks to where that holds`, `› of a
  float truncation and negation map their operand's`, `› of a value of a float
  type without infinities, which may be NaN, are infinite` and `› hold every
  value a cast takes`; the Transcendental suite: `xsin › an angle whose bounds
  lie below the switch-over takes the fast form`; tolk's bench row
  `host/normal_f64`. On rune: missing for the 8-bit NaN's sine, cosine and
  tangent.

## D75. A constant condition assumes nothing in its branches

- **tinygrad:** `uop/symbolic.py` `fold_where_closure` (substitutes `True`
  for a selection's condition in its true branch and `False` in its false
  branch, whatever the condition is).
- **tolk:** `Shape.fold_where_closure`.
- **Differs:** `fold_where_closure` leaves a condition that is a constant,
  broadcast, padded or not, in the branches: a broadcast constant is one node
  for every use of that constant, so substituting it is no assumption about
  the selection. A selection by a `CONST` still folds, as in tinygrad.
- **Reason:** (e): `where F (where F x (where F y x)) y`, with `F` a broadcast
  `False`, is valid by construction, and tinygrad's rewrite raises "infinite
  loop in graph_rewrite" on it, and tolk's without the rule "graph_rewrite does
  not terminate". The fold of a selection whose condition is a constant through
  movements, this entry's other part, is withdrawn.
- **Pinned by:** the Shape suite: `symbolic › selections › the condition is not
  assumed in the branches`, whose cases of a broadcast and of a padded constant
  raise without the rule.

## D77. A broadcast value that runs a transcendental stays stored where a thread would compute it again

- **tinygrad:** `codegen/rangeify.py` `count_uses` (stages a value that a
  broadcast reads, removable), `count_buffers` (keeps a stage whose value reads
  more than three buffers or reduces one) and `pm_stage_to_store` (computes any
  other where it is read).
- **tolk:** `Rangeify.count_uses`, which stages a value a broadcast reads, and a
  gather's source its gathers read at more positions than it holds, `Broadcast`
  (`Ops.keep`, in place of `removable`); `Fusion.stays_stored`, its `recomputed`
  and `expands`, with `Fusion.cost`, `Fusion.transcendental_work`,
  `Fusion.selects`, `Fusion.cover` (D163), `Fusion.expansion_copies`,
  `Fusion.expansion_work` and the outputs `Fusion.mark_across` gives;
  `Heuristic.cores`'s `at_once`, whether a device's renderer launches workgroups
  of threads (`Renderer.t`'s `has_local`), which each device's cores carry into
  the schedule and its key.
- **Differs:** where a broadcast reads a value, its stage is marked, and the
  cost check keeps it if computing it runs `EXP2`, `LOG2`, `SIN` or `POW`, or at
  least the work of tolk's float32 exponential (`Transcendental.xexp2`,
  simplified, a multiply-add counting as two) in elementwise operations that run
  again at each of its elements, those of a reduction at each of its trips
  (D163), as rune's restatement of nx's exponential, sine and logarithm spells
  them, a `THREEFRY` counting as its spelled operations (D163), except at a read
  in a sum that selects one trip, where D163 counts its copies.
  On a device whose kernels run their points at once, as a GPU's threads, it is
  kept only where a thread would compute an element again in turn: its reads
  compute an element more than once, as a read in a reduction does, each output
  of a product computing every element it reads, or as gathers at more positions
  than it holds do (D163's cover), or a reduction reads again at outputs a stage
  that may inline it (D106's mark). There a value read once at each point where
  it is broadcast is inlined, as tinygrad inlines it: a kernel computes it once
  a thread, or once for the loops that only broadcast it. The stage it is
  inlined into is weighed with its work, or, read at several indices, bounded by
  D163's budget. On the host, whose loops run the points in turn, the value
  stays stored wherever it is broadcast. On a device whose points run at once,
  an expansion, a value that reads storage, runs no reduction and no
  transcendental operation and holds more bytes than it reads, as a decode of
  packed weights, is inlined without the work test or the cover while its reads
  compute each element at most 64 times (`Fusion.expansion_copies`), and at most
  64 times 46 operations (`Fusion.expansion_work`, a Q4_K decode's), counted as
  its copies (D163) times the most outputs at which a reduction reads it again
  (D106's mark), 1 where none does, times the cover of a gather outside any
  reduction; past that the rules above decide. The work bound keeps an
  exponential that rune spells in elementwise operations, which no
  transcendental operation marks, from being computed 64 times at a heavier cost
  than the decode's the bound was measured at. A read inside a stage itself
  inlined counts once there, as D163's do, so a chain of expansions may compute
  its first more times than the bound. This narrows the departure: tinygrad
  inlines such a value at any count, and tolk now does too within the bound, on
  a GPU, and keeps it stored past it. The cost check sees the value with its
  producers already stored or inlined, so a value that reads a stored
  exponential computes none, and is inlined. A marked stage still loses the axes
  its value does not vary along. A value read once per element, as a rotated
  query reads its rows of a stored sine table, is not marked. A gather's source
  (D73) is marked when a broadcast reads it, or when its gathers read more
  elements than it holds, each as often as the broadcasts above it repeat it.
  tinygrad's cost check counts buffers and reductions only, so its consumer
  computes the value again for every element of the ranges it does not vary
  along, at every trip of a reduction too.
- **Reason:** (d): gpt-oss-20b (`apps/gpt-oss`), where inlining
  computes a SwiGLU's sigmoid once per output column of the down projection.
  Since rune lowers `Nx.attention` to
  kernels of its own, gpt-oss's attention no longer meets this rule; the rest of
  its layers still do. On fudge's RTX 5000 Ada the former `GptOss/prefill-512`
  (random weights) took 132 ms against 265 ms without the rule. The cost is
  memory: a kept value holds a buffer while the call runs. Once rune compiled
  its exponentials to nx's sequence, no rune graph ran the four operations, and
  gpt-oss's decode computed its MoE activation in each of the down projection's
  720 workgroups, 140 us a layer against a 33 us byte bound; its step at cache
  1024 on real weights took 10.84 ms against 8.76 ms at 726e08c6cb (one
  round each; with the work test, pending a quiet GPU). The work test is
  the cost of one exponential, the cost this rule already keeps a value for,
  and like the operation test it ignores the broadcast's extent. A read in a
  selecting sum, as of `selected_scaled`'s 160 nodes, is left to D163,
  which counts its copies at the selected index and inlines it as tinygrad
  does, unless an enclosing sum reads it again at outputs (D106). A table
  its gathers read again is the same case: on fudge's host a table of 64
  rows read at 4096 takes 0.8-1.2 ms stored against 2.8-3.2 ms inlined. A
  value read once at each point is inlined on a GPU, where storing it costs a
  launch and computing it again costs each thread one element's work:
  gpt-oss-20b's attention sinks, `sigmoid (lse − σ)` of 64 heads, run in the
  map that weighs attention's output, one kernel less a block. On fudge's RTX
  5000 Ada, three alternated rounds, `decode-q8_0/512` takes 6.00 ms against
  6.03-6.04 over CUDA and 5.80 against 5.83-5.84 over NV, and a decode step
  at position 512, 400 steps a round, 5992-6007 us against 6009-6040 (CUDA)
  and 5801-5804 against 5823-5841 (NV), with the same greedy tokens; the
  prefill rows are unchanged. On the host the same rule ran rune's
  `Jit/fft-4096` 2.5 times as slow (64 against 158 us, untimed), its twiddled
  butterflies computed again at every point of the loops, so the host keeps
  this rule as it was. Expansions, (d): Qwen4-35B-A3B's prefill
  (`apps/qwen4`) stored the decoded stack of its routed Q4_K experts, 1 GB at
  float32 from 151 MB of blocks, before each product; on fudge's RTX 5000 Ada
  kaun's `Quant/cuda/q4_k-routed-product-512-float32-tokens-8-of-256-gate-and-up`
  takes 1.75 ms against 4.98, and Qwen4's prefill of 512 tokens 601-607 ms
  against 929-932 (under load 2.4-5.4; wall times pending a quiet machine).
  The bound is the crossover a decoded Q4_K matrix of 4096 by 4096 measured
  there against float32 rows: inlined, 32 rows took 0.143 ms against 0.324
  stored, 64 rows 0.305 against 0.357, 96 rows 0.448 against 0.388 and 512
  rows 2.28 against 0.87; a routed product read
  each element 23 times at 512 tokens (1.80 ms inlined against 5.00 stored,
  both in blocks of 8 rows) and 271 times at 8192, where its down projection
  took 34.4 ms inlined against 30.0. On the host the rule ran Qwen4's routed product at 512 tokens
  in 354 ms against 237 ms, so the host keeps its stored copy.
- **Pinned by:** the Rangeify suite's `swiglu_down`, `attention`,
  `exp_dead_axis` (a kept exponential of a row expanded to a matrix is stored as
  the row), `exp_cheap_consumer` (a value that reads a kept exponential is
  inlined) and `rope_decode` (a decode step's rotated query reads its gathered
  rows of a cosine table and is not stored) kernel goldens,
  `selected_scaled_kernels.tolk` (a heavy value a selecting sum reads, which
  this rule leaves to D163; D106 stores it), and its `get_kernel_graph › gathers
  read where broadcast`, `› gathers that read more than their table holds`,
  `› broadcast exponentials` and `› a spelled exponential selected and
  broadcast`; gpt-oss's `prefill/512`, `prefill-q8_0/512`, `decode-q8_0/512`
  and `decode/512`; on devices whose points run at once, the Rangeify suite's
  `get_kernel_graph › broadcast exponentials › where points run
  at once, …` cases (an exponential or a draw broadcast, inlined; one a stored
  matrix reads where it broadcasts it, computed there; a value of an
  exponential's work every output reads, stored), `› gathers read where
  broadcast › where points run at once, a gathered exponential read where it is
  broadcast is computed where it is read`, `› gathers that read more than their
  table holds › where points run at once, a gathered exponential read at more
  positions than it holds stays stored` and `› values a reduction reads again ›
  where points run at once, an exponential a matrix broadcasts to a product
  stays stored`; its `get_kernel_graph › expansions where points run at once`
  cases (a matrix 64 rows compute, inlined, and 65, stored; on the host, stored;
  one that runs an exponential, stored; one of more than twice 46 operations,
  inlined at 16 rows and stored at 32); rune's `Rune.jit on a GPU › a reduction
  another reads › a routed product over a Q4_K stack stores no decoded stack`;
  kaun's `Quant/cuda/q4_k-routed-product-{64,512}-float32-tokens-8-of-256-*` and
  `Quant/cuda/q4_k-product-of-4096-48-float32-tokens`.

## D79. A chain of one operation keeps its right operand's grouping

- **tinygrad:** `renderer/cstyle.py` `base_rewrite`'s ALU rule (drops the
  parentheses of any operand that is the same associative operation, `ADD`,
  `MUL`, `XOR`, `OR`, `AND`, on either side, but the right operand of a signed
  integer operation since 845977979).
- **tolk:** `Cstyle.base_rewrite`'s ALU rule.
- **Differs:** only the first operand drops them, of floats and unsigned
  integers too. C groups `a*b*c` as `(a*b)*c`, so `a*(b*c)` written without
  parentheses is regrouped, and a float sum or product rounds and overflows by
  its grouping: `4 * (2^126 * 0.25)` written `4*2^126*0.25` overflows.
- **Reason:** (b): nx.quant's product, `Nx_quant.apply`, decodes each weight
  in the kernel that multiplies it, `x * (value * scale)`, and gave infinity
  where the eager product's infinities of both signs give NaN.
- **Pinned by:** the Cstyle suite: `render › the host computes a product of
  a product as it is grouped`; and the rendered sources of the `codegen`,
  `renderer/cstyle` and `engine/jit` goldens. On rune: missing.

## D80. A host program runs its output loop in blocks on the host's cores

- **tinygrad:** `runtime/ops_cpu.py` `CPUProgram.__call__` (calls a kernel
  once per launch on the calling thread); `codegen/__init__.py`
  `full_rewrite_to_sink` (the pipeline after `pm_cast_const`),
  `do_number_param` (and its pass) and `do_to_program`'s estimates;
  `uop/ops.py` `KernelInfo` and `ProgramInfo.from_sink`; `codegen/hcq2.py`
  `get_call_kernel_args`; `engine/realize.py` `exec_kernel`.
- **tolk:** `Blocks.split`, its place in
  `Codegen.full_rewrite_to_sink`, which a search's candidates take (D489),
  `Postrange.misses`, `Postrange.in_backedges`,
  `Codegen.pm_number_params` and `Blocks.estimates`; `Ops.kernel_info`'s
  `split`; `Shape.program_info_of_sink`; `Hcq2.get_call_kernel_args`;
  `Blocks.block_work`, `Blocks.work`, `Tolk_engine.blocks` and
  `Tolk_engine.split_grid`.
- **Differs:**
  - For a CPU target, once the kernel is final (after `pm_cast_const`), of
    the ranges of axis type `WEAK` whose end reads no range, of 1 to 2^32 - 1
    iterations whatever its variables hold and two or more for some, inside no
    loop a back edge repeats (D340), and on which every
    store to global memory, by its address, and every call and piece of
    custom code, by its sources, depend, one runs `block_lo + r` for `r`
    below `block_hi - block_lo`: the one of most iterations up to 32, two
    blocks a core on hosts of up to 16 cores; of those, the one that gives
    the most blocks whose stores share no cache line of 128 bytes, its
    iterations times the fraction of a line by which every store moves at an
    iteration, its offset at `r = 1` less its offset at `r = 0`, the other
    ranges at 0, simplified, a store whose step is no constant moving a whole
    line; of those, the largest.
  - `block_lo` and `block_hi` are new variables of the range's type, bounded
    by `[0, n]` for a loop of `n` iterations, in the first two slots past
    those the kernel's parameters took, a loop's trip among them (D140), and
    named afresh where the kernel has a variable of either name. The variables
    numbered after them take the slots past every slot a parameter takes, the
    bounds' included, one slot per name.
  - The kernel's `KernelInfo` records `split = (n, lo, hi)`, the iterations
    and the two slots, by which each launch finds the bounds; `n` is its
    program's first global size, and its estimates count the whole loop,
    exactly when they read no other variable.
  - A host launch is worth `min(n, max(ops / 2^16, mem / 2^18))` blocks, at
    least one, `ops` and `mem` the estimates' operations and bytes of memory,
    and cuts `[0, n)` into the least divisor of `n` that is no fewer, so that
    its blocks are equal and none passes the loop's end. Each block is a group
    of rig's host of as many threads as iterations, which rig's pool runs on
    the performance cores, a thread for each block up to their count; the block
    count does not read the host's cores. The entry (D28) runs the iterations
    its threads number. tinygrad's own launch (`whole_loop` in
    `engine/realize.py`) runs one block, the whole loop.
  - A loop splits only where a grid can end where it does, and so spares its
    kernel the test for the loop's end. That costs two things. The number of
    blocks depends on the count's divisors: a loop worth 24 blocks takes 32 at
    4096 iterations and 241 at 4097. A loop of 64 iterations worth 5 blocks
    takes 8. On an Intel Core Ultra 5 235, of 6 fast cores and 8 slower, three
    kernels of the tolk bench took longer for it, against 405384a7c1: a launch
    of 3.3 us took 1.24 times as long in Clang's code of `host/sin_wide` and
    1.30 in `X86`'s, and one of 2.7 took 1.11 in `X86`'s code of
    `host/first_not_positive`. Clang's of that row, whose launches take 4 or 14
    us from one process to the next on either side, took 1.16 at its fastest. A
    launch ends with its slowest block, the blocks are equal, and past 6 some
    run on slower cores: 8 blocks took 0.95 of the time they take on the slower
    cores alone, in three of these four kernels, the other too uneven to tell.
    The rule stays: which core runs a block is rig's to choose, and a count of
    blocks that read the host's cores would give a kernel another grid on each
    host. A loop of a prime number of iterations worth more than one block
    takes a block an iteration. rig hands each thread its blocks in runs, each
    an eighth of what the thread has left, so one of 1,000,003 calls its kernel
    about 80 times a thread, the last 15 or so for one iteration, and takes
    1.04 times as long as in few blocks. And a loop that may be empty, or run
    past the 2^32 - 1 an axis of rig's grid holds, runs whole on one core,
    where blocks that test for the loop's end split both. No recorded split may
    be empty. One could split again as a loop of its count or 1, whichever is
    more, inside a `LOOP` of `min(1, count)` trips.
- **Reason:** (d): sofo's and symo's training steps on the CPU (outside the
  repository), which ran each kernel on one core. On fudge the tolk bench's
  `lorenz/r_128_16_3_4_4_3_3_400_400/heuristic` takes 0.79 ms against 5.85 ms in
  one block. A block costs its threads' start and join, 1.3-1.5 us on all 14 of
  fudge's cores (rig's `launch/empty-all-cores`); 2^16 operations a block is the
  smallest at which no row of the rune or tolk bench lost. Bytes keep 2^18: at
  2^16 the 59 bench rows that change took 0.95 times as long on 10 threads,
  geometric mean, but ten of them ran 3 to 17% slower, those of 1 MiB in the
  caches the most. The gains of `eigh` and `svd` there, 0.51 and 0.64, are not
  the bytes': each is nearly all one kernel's, which gathers by a computed
  index, whose arithmetic `ops` leaves out. Neither count caps the other. A
  kernel of no more operations than bytes once took a quarter of the blocks, and
  bytes asked at most 8: a sum of 128,000 squares in 500 runs, 1,500 bytes past
  its operations, got 1 block where 7 were due, and the 33 bench rows whose
  launches change took 1.07 times as long on 10 threads, geometric mean.
  tinygrad deleted its CPU threading (`OptOps.THREAD`) at 4197f7423, before the
  pin.
- **Pinned by:** the Codegen suite: `host programs in blocks › a host program
  splits the loop each store's address reads`, `› of loops each store's
  address reads that fill a host, the one of most blocks of whole lines
  splits`, `› a split loop's estimates count its whole loop past 2^31`, `›
  a split loop's estimates count a loop of loaded int64 trips`, `› stores of
  separate loops split none`, `› a store of no loop splits none`,
  `› a reduction's loop is never split`, `› a loop in order is never split`,
  `› a loop splits where a grid can end where it does`,
  `› a loop shrunk by its guard splits at its shrunk end, unguarded`, `› a
  split loop of 2^25 iterations keeps 32-bit indices` and `› a split's bounds
  and a variable take slots of their own past buffers that skip one`; `calls
  and custom code beside host blocks › a loop beside one that does not depend
  on it does not split`, `› one beside a loop runs once`, `› a loop that one
  depends on splits, beside no store` and `› a loop that code depends on
  splits`; `lanes and threads › a range inside a back edge runs in no host
  block`; the Tolk_engine suite: `host programs in
  blocks › a launch runs a block per 2^16 operations or 2^18 bytes, whichever
  gives more`, `› a launch's grid is its loop, in the fewest blocks from what
  it is worth`, `› a program writes the same bits in any blocks`, `› a kernel
  that moves many bytes for few operations writes its values` and `› a run of a
  large kernel computes its sums`, `a variable named as a block's bounds is a
  variable like any other`, and `a kernel whose estimates fit no int › splits
  and runs`.

## D88. A float constant a comparison reads reaches the compiler as a value it cannot see

- **tinygrad:** `renderer/cstyle.py` (`ClangRenderer`, `MetalRenderer`, `CUDARenderer` and
  `HIPRenderer`, whose `string_rewrite` writes a float zero as a literal,
  `0.0f`).
- **tolk:** `Cstyle.float_constant`, `Cstyle.opaque`, `Cstyle.converts`,
  `Cstyle.converted_floats`, `Cstyle.llvm_floats`, `Cstyle.hidden_constant`,
  `Cstyle.opaque_constants`, `Cstyle.cuda_zeros`, `Cstyle.cuda_opaque`,
  `Cstyle.clang` (which
  adds the rule for each host target with its types), `Cstyle.cuda_lang`,
  `Cstyle.metal_opaque`, `Cstyle.metal_lang`, `Cstyle.cuda_kernel` and
  `Cstyle.hip_lang`.
- **Differs:** a float constant that a comparison reads renders in the
  comparison as an empty `asm` statement over a register holding it,
  `({float z = 0.0f; __asm__("" : "+w"(z)); z;})`, in a float for a narrow
  type and cast back to it: on arm64 any constant at float16, bfloat16,
  float32 and float64, on riscv64 a zero at float16, float32 and float64,
  on x86_64 a zero at float16, on CUDA a zero at float32 and float64, and
  on HIP a zero at float16, bfloat16, float32 and float64. On x86_64 and on
  CUDA, a zero is also hidden wherever the comparison's other operand, of
  float16, bfloat16, float32 or float64 and not a constant, is converted
  from another of those types or to one, itself or through a negation, a
  lane of a vector or the lanes a vector is built from, scalars and vectors
  alike. CUDA, whose NVRTC has no statement expressions, calls `tg_opaque`,
  an inline function over the `asm`, which a kernel defines where one of its
  comparisons needs it. The register class is the target's for a float: `w` on arm64, `x` on x86_64,
  `f` on riscv64, `v` on HIP, `f` and `d` on CUDA. A vector of constants
  that a comparison reads is built from its lanes, each hidden so where a
  scalar would be: `w` holds no vector of 32 bytes. Every other use of the
  constant, and every other constant, keeps the literal. These two forms are
  every float constant that reaches the renderer: `Ops.const` makes a cast
  of a literal, `Uop_weak.pm_cast_const` casts every literal still bare
  before linearizing, and `Spec.program` rejects a bare literal outside a
  cast. Metal has no inline `asm`. Each constant a float16, bfloat16 or
  float32 comparison reads passes through a volatile local of its own type.
- **Reason:** (b): backends lower a select of a value and a zero, by a
  comparison of the two, to a minimum or maximum that may keep the value's
  zero (`fminnm`/`fmaxnm` on AArch64, `fmin`/`fmax` on RISC-V, `fminf`/`fmaxf`
  at x86 float16); at float32 and float64 the x86 backend's `minss` and
  `maxss` pick as the select does. AArch64's `fminnm` and `fmaxnm` also
  return a quiet NaN for a signalling one, where the select returns the
  constant, a comparison with a NaN being false; x86's `minss` and RISC-V's
  `fmin` return what the select does. Under `Rune.jit` on arm64 under Apple
  clang 17, a clamp to [-80, 80] by two such selects gave a NaN, then -80,
  at a signalling NaN, where eager gives 80. Apple clang 17 lowers a select
  of a vector and a vector of constants so to `fminnm.4s`: a kernel whose
  upcast lanes compare against `80 + l`, as the host heuristics upcast a
  small one, gave a quiet NaN at a signalling one where the select gives the
  lane's constant. The backend forms the minimum only against an operand it
  knows to be a constant: Apple clang 17 keeps the comparison and select of
  `x < y ? x : y` for a parameter `y`, `(float)i` and `(float)i + 80.0f`.
  Under `Rune.jit`, `Nx.where (Nx.less x z) x z` gave `-0.` on arm64 where
  eager gives `0.`, and on x86_64 `Nx.where (Nx.less z x) z x` gave `0.` at
  a float16 `-0.`.

  LLVM's InstCombine, on every target, reads a select whose arm converts its
  compared value, or whose compared value converts its arm, as a minimum or
  maximum (`matchSelectPattern`'s casts outside a select pattern): it moves
  the conversion outside the select and rebuilds the comparison to pick the
  zero at a tie, `ogt` as `oge`, which holds only without signed zeros, and
  a kernel declares none (its functions carry only `"no-trapping-math"`).
  In clang 19 at `-O2`, `(0.0f < (float)h) ? 0.0f : (float)h` of a half `h`,
  whose comparison a second select or a store also reads, becomes `(h >= 0)
  ? 0 : h`, widened, `+0.` at `-0.`; where nothing else reads the
  comparison, InstCombine narrows it first and finds no such select. Under
  `Rune.jit` on x86_64, `Nx.where p z x'` of a float16 `x` widened to
  float32, `p` its comparison `z < x'` with `z = 0.`, gave `0.` at `-0.`
  wherever `p` had a second reader (a select, an output, a product),
  narrowed back or not, at lengths 1, 2, 32, 37 and 65536; so did float32
  through float64 and bfloat16 through float64, and in kernels of 4 lanes
  whose comparison is stored, selections whose arm converts the compared
  value to or from float64. On sm_89, NVVM 13.4 does the same to a float32
  through float64 (`setp.ge` and `selp` of the zero, where the hidden zero
  keeps `setp.lt.f64`), and under `Rune.jit` on the RTX 5000, without the
  rule, a batch of bfloat16 through float32 and float16 through float64
  selections gave `0.` at `-0.` at 32 elements. clang 19 for gfx1201 makes the
  same `fcmp oge` of a half and of a float from `(0.0f < (float)h)` and
  `(0.0 < (double)f)` read twice, and keeps the hidden zero's `fcmp olt`.
  A rule keyed on the select was not taken: one that selected at the narrow
  type where an arm converted the compared value missed vectors, selections
  left wide, and conversions LLVM finds through a second reader, and would
  have to follow which arms, predicates and casts LLVM's matcher reads,
  which change between releases. Keyed on the comparison, the rule hides
  the zero of every comparison of a converted float, so the select is never
  LLVM's minimum: under clang 19 on x86_64, 2,592 scalar forms of these
  selects (three widenings, six predicates, three constants, four arms, six
  readers, narrowed or not) and 2,400 vector ones (1 and 4 lanes, three
  widenings, five second readers) gave none wrong with the zero hidden. A
  literal zero compared with a lane of a converted vector, `v[1]` of `f4 v
  = __builtin_convertvector(h4, f4)`, gave `+0.` at `-0.` in plain C, as
  did one compared with `-(-v)`, which tolk keeps as two negations and
  LLVM folds to `v`: the rule looks through both.

  NVVM lowers a select of a float32 or float64 and a zero, by their
  comparison, to PTX's `min` or `max`, which order `-0.` below `+0.`, with
  no conversion in sight: NVRTC 13.4 makes `(v < 0.0f) ? v : 0.0f`
  `min.f32` for sm_89, `-0.` at `v = -0.` where the select gives `+0.`, and
  `(-0.0f < v) ? v : -0.0f` `max.f32`, `+0.` at `v = +0.`. tolk keeps the
  select: Max lowers to it before rendering, and no rewrite of tolk's makes
  one of it. Under `Rune.jit` on the RTX 5000, `Nx.where (Nx.less z x) x
  z` with `z = -0.` gave `+0.` at `x = +0.`, as did such selections of
  products of widened floats, compared as they are, at 1 and 32 elements.
  So CUDA hides every float32 and float64 zero a comparison reads. Any
  other constant is safe: `min` and `max` return the number beside a NaN,
  which is the constant the select picks. Clang 19 for gfx1201 lowers the
  same selects, of halves, bfloat16s, floats and doubles, to `v_min_num`
  and `v_max_num`, which RDNA4 defines as IEEE 754-2019's minimumNumber
  and maximumNumber, `-0.` below `+0.`: HIP hides every zero too.

  On an M1 Max running macOS 26.3.1 with fast math off, for `s = x * x`
  or `s = abs(x)`, Metal gives `s < 1.f ? s : 1.f` the result of
  `saturate(s)` at a NaN, zero. The comparison is false and selects one.
  Metal's `select` and a selection between the arms' integer bits give the
  same wrong result. Reading the comparison's constant through a volatile
  local gives one and leaves the other uses of the constant literal.

  The cost: on x86_64 a hidden zero keeps a select from becoming `maxps`.
  Hidden in every comparison at float32, it cost a maximum before a 64 × 64
  matmul 1.10 times its time (D166); hidden everywhere, it kept a routed
  MXFP4 product's select from becoming a mask, 1.17 times the time without
  the select against 1.05 with the literal. A float16 relu of 4096
  elements, computed at float32, has no `maxps` with the literal or without
  it (clang 19 works on the halves' bits); hidden, its compiled loop holds
  527 instructions against 494 (ten `vcmpltps`). On CUDA, the 84 kernels of kaun's decode
  bench compile to 43,854 PTX instructions for sm_89 against 43,821, with
  the same 1,196 `min` and `max`; kaun's relu over 2^20 float32s, which
  compiled to `setp.le` and `selp` before, compiles to 40 instructions
  against 24 and took 7.84 us a call either way on the RTX 5000.
- **Open:** The HIP rule is unrun on gfx1201.
- **Pinned by:** the Cstyle suite (`test/renderer/cstyle`): `clang ›
  selections by a comparison › a float constant a comparison reads is opaque to a
  backend that lowers it to an extreme, and a literal elsewhere › *`, `› a
  select of a value and a constant picks the constant at a signalling NaN,
  on the host`, `› a select of a value and a constant by their comparison
  picks the constant at every NaN, lowered whole, on the host › *`, `› a
  select of a value and a zero picks the zero at -0., on the host › *` and
  `› a select of a value and a zero, compared and selected at two types,
  picks as the select does, on the host › *`, whose rows marked `c read by
  a second select` and `c stored` give the comparison a second reader, and
  `of 4 lanes` compute 4 lanes, `› a select of a converted value reached
  through a lane or a double negation and a zero picks as the select does,
  on the host › *`, `metal › on Metal › a square below one selects itself
  and a NaN selects one`, and `render › writes each recorded kernel as its
  golden states ›` the rows of `cuda_*`, `metal_*` and `hip_*` whose `.tolk` names
  D88; the Codegen suite's `recorded kernels › to_program writes each
  recorded kernel's source as its golden states ›` rows of `*_cuda`, `*_metal` and
  `*_hip` whose `.tolk` names D88; rune's `rune jit` suite:
  `Numerics › a selection of a minimum against its constant is exact`, a
  selection on `minimum c x < c` at `c = 0.` over inputs holding `-0.`, in
  float16, float32 and float64, `Numerics › a selection of a value and a
  zero is exact › *` and `Numerics › a selection of a zero and a widened
  float or a product of them gives eager's bits`; rune's `Rune.jit on a
  GPU` suite: `16-bit casts › a selection of a zero and a widened float or
  a product of them gives eager's bits`; rune's
  `Lower_real` suite: `clamped operands › exp of an operand clamped to
  [-80, 80] gives eager's bits`.

## D89. A contraction of little reuse streams its operand of least reuse

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  matrix-vector case, which applies only when the first reduce's product has
  two loads as operands, the vector's index has the first weak reduce range
  as a term of its sum and its ranges are among the matrix's: that axis
  split into `MV_THREADS_PER_ROW` local threads, 8, the first global axis
  that 16 divides into `MV_BLOCKSIZE` local threads, 4, then
  `MV_ROWS_PER_THREAD` upcast lanes, 4, whatever the matrix's layout, size
  and reuse),
  `hand_coded_optimizations` (the tensor cores, tried first),
  `hand_coded_optimizations` (the upcasts of output axes), and
  `codegen/opt/postrange.py` (`apply_opt`, which refuses a local split of a
  reduce axis whose reduction runs inside a weak range that a reduction
  closes).
- **tolk:** `Heuristic.lanes` (`Renderer.t.simd_threads`), `Heuristic.rows`,
  `Heuristic.columns`, `Heuristic.sector_lanes`,
  `Renderer.t.local_threads_max`, `Renderer.t.stream_threads`,
  `Heuristic.in_flight`, `Heuristic.in_flight_held`,
  `Heuristic.row_in_flight`, `Heuristic.stream_first`,
  `Postrange.Scheduler.upcast_max`, `Postrange.Scheduler.unroll_max`,
  `Heuristic.summed`, `Heuristic_common.run`, `Heuristic.reuse_ranges`,
  `Heuristic.reuse`, `Heuristic_common.stride`, `Heuristic_common.accesses`,
  `Heuristic_common.reduces_in`, `Heuristic_common.contraction`,
  `Heuristic_common.contracted`, `Heuristic.units`, `Heuristic.main_access`,
  `Heuristic.layout`, `Heuristic.streamed`, `Heuristic.early`,
  `Heuristic.stream`, `Heuristic.streams` and their order in
  `Heuristic.hand_coded_optimizations`; `Postrange.Scheduler.split_axis`'s
  check of a group inside a reduce.
- **Differs:**
  - the contraction: of the kernel's reductions that sum a product of two
    computations of accesses, neither reading a reduction that runs in a range
    the sum closes, the one whose operands read the most bytes of their buffers,
    each once and at its largest size, one reading a buffer that is not a
    parameter first and of equal ones the first, on a renderer with local
    indices and shared memory. A tensor core, which `Opt.Tc`
    puts on the first reduction, is tried only where that is the contraction or
    the kernel has none. A kernel whose contraction comes second takes no core:
    a norm's sum fused before a bfloat16 product of a prefill falls to the
    general rules past a reuse of 32, where a core on the contraction would give
    it a core. An operand may read its loads through conversions (`CAST`,
    `BITCAST`), decode codes and scale a vector, and read a
    reduction of the outputs alone, which comes before the sum: a row's expert
    that an argmax over the experts finds is computed once a row. A reduction
    that reads a buffer is stored (`Fusion.stays_stored`);
  - the streamed operand: an operand's reuse `R` is the product of the sizes
    of the global axes it does not read, times `d` for each it reads only as
    its quotient by `d`. The operand of least `R` is streamed, `W`, the first of
    two of equal reuse. A gathered operand reads every row: `R = 1`;
  - the order against the tensor cores: up to `R = 32`, a contraction that
    sums at least 256 values an output, or a number not known, streams before
    the cores are tried; a shorter sum tries a core first and streams where none
    applies. Past `R = 16` the operand is read in `ceil (R / 16)` passes, and a
    core of two stages over a known count of workgroups (`Stage.tile`) takes the
    kernel first, whatever its threads: sm_89 was measured, the other CUDA parts
    of two stages, from sm_80, take the rule unmeasured, and AMD and Metal, of
    one stage, keep streaming. Past `R = 32` a core takes it where one applies,
    and the other rules where none does. A decoded operand takes a core past `R
    = 1` where one applies, and streams at any reuse where none does (D230);
  - the layout: `W`'s main access is the one with a range of unit stride
    whose terms of contracted ranges span the most bytes. When that range `u`
    is contracted (rows): `W`'s reuse axes are upcast, each by its share of
    the largest divisor of `R` up to 16 (D92's runs, as a term of `R`); `u`
    splits into up to 32 local threads, and when they take `u` whole and are
    fewer, the contracted range of the next stride into as many more as make
    32; at `R = 1` the workgroup's 4 SIMD groups split into `w` along a
    row's reduce and `4 / w` rows, of a global axis `W` reads and the other
    operand does not, else one both read, that `4 / w` divides or
    that pads to it within 6/5 of its size: where what the lanes leave of
    `u`, or else of the range of the next stride, exceeds its unroll at one
    SIMD group a row, so that the lanes would loop, `w` is the most of 4 and
    2 that divides it and leaves each SIMD group at least 8 of it, else 1. At
    `R > 1` 4 rows go to each thread's registers, padded likewise, and `w` is
    1. On an RTX 5000 Ada 858 rows by 8 columns over 768 so take 10 us for
    89, and products of at most 2048 outputs, which would group, lose: 14 to
    254 rows by 8 over 768 take 7-8 for 4-6, as the rows that 4 divides
    already do. What the lanes and SIMD groups leave is
    unrolled by its largest divisor up to 8, or 4 with rows held. A kernel
    of rows not held that runs `t`
    threads, fewer than `stream_threads` `S`, unrolls up to `ceil (8 S /
    t)`, at most `Postrange.Scheduler.unroll_max` (32, tinygrad's bound on
    an unroll): it keeps more loads in flight a thread toward the `8 S`
    that D89's constants keep a memory busy with, its bandwidth times its
    latency (Little's law); the bound binds below 8192 threads on sm_89.
    Rows held keep 4: their registers grow with the rows times the unroll,
    and no product of held rows in few threads was measured. When that
    range is a global axis (columns),
    after the reuse upcast it splits into 32 local threads and 2 upcast
    lanes, and the first contracted range into the threads, up to 32, that
    make `stream_threads` threads, halved until the workgroup's shared
    memory holds a slot for each output of each thread, which their sum
    passes through; with more outputs than `stream_threads` the kernel takes
    the other rules. An axis those threads and lanes do not divide is padded
    to a multiple of them within 6/5 of its size, the ratio D491 bounds a
    core's padded work by, its padded columns loading nothing and stored
    nowhere, where tinygrad's case takes only an axis 16 divides. `MV_BLOCKSIZE`, `MV_THREADS_PER_ROW`
    and `MV_ROWS_PER_THREAD` are gone;
  - few outputs: when the outputs are too few for the columns
    layout to run `stream_threads` threads, a workgroup of the renderer's
    `local_threads_max` threads (D484), 1024 on CUDA, takes fewer threads
    across them, down to 8, and more along the reduce, so that more
    workgroups share the outputs; 8 threads of 2 bfloat16 columns read a
    32-byte sector. `stream_threads` is 32768 on sm_89's parts, as D175's
    floor is: at 16384 the decode step's key and value projection
    (`stream/decode-kv`) is 1.16x slower. Metal takes 16384. rune's scatter
    plan, which `stream_threads` also sizes, is untimed;
  - a group inside a reduce: a reduce axis whose reduction runs inside a
    serial reduce, a weak range that a reduction closes, splits into local
    threads, each iteration of the outer reduce storing and reading the shared
    buffer between barriers. One inside an unrolled reduce, an upcast range
    that a reduction closes, is refused, as tinygrad refuses it; the lanes of
    a tensor core's K, which the core contracts and no reduction closes, take
    a group in both;
  - the constants: `lanes`, `in_flight`, `in_flight_held`,
    `stream_threads`, `stream_first`, `summed`, D175's `core_threads` and D479's
    `group_least` each move the order of a sum, `stream_threads` also through
    `Heuristic.group` (D479) and the unroll of a kernel of fewer threads. They
    are fixed per target, never read from a device, since the program key names
    the target alone (D170). `stream_threads`, D175's `local_workgroups` and
    `core_threads` are fields of the renderer, since a second reader (rune's
    attention lowering) or a second target's fit states another value. `lanes`
    reads the renderer's `simd_threads`: 64 on a CDNA (gfx9) wave, unmeasured,
    and 32 elsewhere. Routing does not order the two paths: across eight
    routings no kernel moves by more than 5% on AMD or 10% on CUDA, and a path
    chosen by data would make a row's bits depend on other rows' routes. A
    gather fused into the streamed product, its rows gathered again in each
    workgroup, costs 1.3x on CUDA, which the order does not weigh: an open
    cost.
- **Reason:** (d): gpt-oss-20b (`apps/gpt-oss`) on CUDA, and
  nx.quant's products (`Nx_quant.apply`, `Nx.map_segments` over it)
  compiled by rune, whose streamed operand tinygrad's layout reads from
  memory more than it multiplies. On fudge's RTX 5000 Ada, tolk's bench
  `stream/q8_0-1` goes from 1230-1240 to 291 us. Rows of stored values that
  share their matrices many times over stream too, where a core reads each
  matrix fewer times: no recorded program has them, and none is timed. Past `R =
  16` the stream reads its operand in two passes or more, and on sm_89 a core of
  two stages, its plan spread over the units, beat it on every shape measured,
  short of threads too; the rule reads no unit count, which would move a sum's
  order with one. Past `R = 32` float32 streamed loses to the tiles from `R =
  64`; narrower operands take the other rules past 32 until a tolk row confirms
  them streamed. Metal's `stream_threads` of 16384: Reason: none. It was fitted
  on an M1 Max (Apple7), other Apple parts unmeasured, but no machine a bench
  may run on holds a Metal device, so no row can pin it. The columns' pad: on
  fudge, TESSERA's distillation step's weight gradient of its 10-band input
  layer over 23040 tokens, 440 columns that 16 does not divide, took 1.43 ms a
  launch on the other rules (330 threads of 16 outputs, 14 GB/s) and 0.14
  streamed on 448 columns; its sums of 440-column products over the tokens,
  three of their five programs now streamed, 38.7 ms a call and 31.4; the
  step's kernels 1077.6 and 1058.3 ms a call (DEBUG=2), and
  `distil-step/medium` 1.069-1.070 s and 1.052-1.053 (thumper's medians,
  three alternated rounds under TIMING). A float32 row by `[4096; 1000]`
  (`vecmat_1000`) took 54.3 us and takes 38.9, 10 rows 231 and 85, 16 rows
  by `[2880; 440]` 172 and 58. The cost is the layout's own at few columns,
  whose workgroups are a 16th of them: bfloat16 products of 8 and 16 rows
  by `[2880; 440]` took 34-50 us on the other rules and take 48-63, the
  layout's time at 448 columns. The unroll of a kernel of fewer threads:
  gpt-oss-20b's router at a decode step, 32 rows of 2880 bfloat16 values in
  1024 threads, took 4.9 us a layer unrolled by 6 and takes 3.3 by 30 (nsys
  node trace of the decode step), 38 us a step; alone, with its matrices
  read from memory, 4.42 us and 2.88, where the other rules'
  kernel, 32 workgroups whose loop of 90 nvcc unrolls whole, takes 2.59.
  One row by `[n; k]` alone on CUDA, its matrices past the L2: bfloat16 8 by
  4096 5.70 us and 3.58, 64 by 1280 2.30 and 2.08, 256 by 2880 5.09 and
  4.42, 512 by 4096 9.79 and 9.25; float32 64 by 2880 4.54 and 4.07, 128 by
  4096 6.78 and 5.89, 384 by 384 even. Float32 gains less: bfloat16's
  unrolled loads, which the C source lists apart from the sum that reads
  them, ptxas issues before the first multiply-add, 60 at 70 registers for
  the router, where float32's interleave, about 12 in flight. The SIMD
  groups along a row: a thread's trips over its row run in turn, each
  waiting out a load's latency, so a product of few rows waits on latency
  for lack of SIMD groups. llama.cpp b13098's mmvq is the datapoint: on Ada
  4 warps take a row of one column (`mmvq.cu:494-510`), and
  `should_use_small_k` turns a row that the block covers in one loop
  iteration back into 4 rows a block (`mmvq.cu:1265-1269`). One row alone
  on CUDA, its matrix past the L2: Q8_0 260 by 8192 (qwen4's residual
  `down_inject`) 11.8 us and 6.3-6.5 at 4 groups, 2048 by 4096 20.7 and
  18.8, 512 by 2048 4.29 and 3.66, 12288 by 2048 52.5 and 51.9, the head,
  248320 by 2048, 1023 and 1018, 2048 by 512 3.68 and 3.58 at 2 groups;
  bfloat16 32 by 2880, gpt-oss's router, 2.37 and 1.63, 512 by 2880 7.42
  and 6.85; qwen4's decode step at depth 512 10.25 and 10.00 ms of device
  time, two alternations, 9.84 and 9.61. A row one unrolled trip holds
  keeps one group: split, Q8_0 260 by 512 took 1.57 us and 1.63, bfloat16
  1.41 and 1.60, 64 by 512 1.18 and 1.25, float32 1.22 and 1.28. The worst
  residue measured is float32 260 by 2048, two trips of a thread, 5.31 and
  5.44. gpt-oss-20b's decode rows, its weights loaded, 7.99 and 7.97 ms,
  `decode-q8_0` 5.98 and 5.93. Held rows keep one group a row: rows in
  registers with groups along took up to 2.9x (12288 by 2048 at 8 rows, 61
  and 175 us), yet held few rows are slow (260 by 8192 at 2 rows takes 25.8
  us, one row a thread with 4 groups along 8.0), an open cost. A layout
  whose next range is a K-quant block's two halves leaves 2 and keeps one
  group a row. Split along its outermost range instead, lone Q4_K 260 by
  8192 took 15.78 us and 5.54, 260 by 2048 3.84 and 2.24, 1024 by 8192
  16.90 and 12.06, Q6_K 260 by 8192 19.1 and 12.8, but qwen4's routed
  experts, gathered and fused, 0.890 ms a step and 1.100 (gate and up),
  0.467 and 0.528 (down), the step 9.608 and 9.900: lone K-quant products
  of few rows run 2-3x slower than split, an open cost. AMD and Metal take
  the groups unmeasured: each thread of the workgroup sums its 4 groups'
  partials, 128 steps, 256 on a wave of 64, where it summed 32, or 64.
  The contraction by bytes: qwen4's shared expert's down projection, fused
  with the routed combine (8 experts' weighted outputs, 64 KiB, before a
  Q8_0 product of 512 values a row, 1.1 MB), took the combine as its
  contraction, which `early` did not stream: 4.6 us a call against 3.5
  alone, and the step's shared down 0.191 ms where it takes 0.166-0.170
  streamed. A rule of most terms would take a norm's sum of 2048 squares
  fused before a product of 512. `tangent_products`' two sums of 4 terms
  take the second, over 51 KiB against 33.6, and move on the GPUs. A
  buffer of symbolic size counts at its largest, as the stream's choice of
  `early` reads it. Untimed:
  MXFP4 products of few outputs and routed experts, float16, AMD and
  Metal.
- **Pinned by:** the Heuristic suite: `hand_coded_optimizations ›
  the table's optimisations are the optimised kernel's`, cases `matvec_*`,
  `vecmat_*`,
  `gpt_oss_*`, `experts_down_*`, `routed_blocks_*`, `routed_own_*`,
  `routed_shared_*`, `routed_at_bound_*` and `routed_past_bound_*`,
  `shared_keys_*`, `rows_m{4,12,32}_*`, `q8_0_blocks_*`, `gguf_mxfp4_*`,
  `mxfp4_m12_*`, `rows_short_*`, `routed_by_argmax_*` and
  `tangent_products_*`; the Codegen suite's table of plans (`plans.tolk`);
  `streaming › a workgroup's SIMD groups
  split between rows and a row's reduce`, `› a product streamed by its rows
  splits its SIMD groups as recorded`, `› a kernel's contraction is its
  sum over the most bytes`, `› the
  streamed operand's reuse outside a thread is its reuse over its tile`, `› a
  SIMD group's load of an operand streamed along the reduce reads whole
  sectors`, `› the unroll is the largest divisor of its loop up to 8, 4 with
  reuse, more in fewer threads`, `› a product streamed by its rows of few
  threads keeps their loads in flight`, `› a contraction streams up to a
  reuse of 32, before a tensor core`, `› a contraction of several passes
  streams unless a two-stage core takes it` and `› a recorded contraction
  streams unless 16 rows or more read a decoded operand`, `› a product's
  workgroups hold at most a block's threads on every GPU`, `› a product streamed
  by its rows reduces over a SIMD group's threads`, `› a product streamed by its
  columns splits its reduce into threads` and `› a product streamed by its
  columns pads what its threads do not divide`, and the cases
  `vecmat_1000_{cuda,metal,amd}`; the Cstyle suite's
  `declarations › simd_threads and local_threads_max are each target's`;
  `hand_coded_optimizations › keeps a kernel's writes › experts_down ›
  experts_down_metal` (a group inside another reduce); the Postrange suite's
  cases `double_sum_group`, `double_sum_group_twice` and
  `double_sum_unrolled_group`; on fudge, tolk's bench `stream/*`
  (`stream/mxfp4-12` with its decode
  stored as float32, D163) and `gpt_oss/*` rows, kaun's `Quant/cuda/*` rows
  and rune's `Cuda/q8_0-decode-*`, `Cuda/bfloat16-decode-*` and
  `Cuda/q8_0-shared-down-*` rows.

## D90. A linked schedule resolves its launches at link

- **tinygrad:** `engine/realize.py` (`exec_kernel`, `_resolve`), which finds a
  call's buffers, launch dimensions and variable values on every run;
  `uop/ops.py` (`UOp._sym_fxn`, cached on the node, which `UOp.sym_infer`
  calls on each evaluation).
- **tolk:** `Tolk_engine.affine`, `Tolk_engine.computation`,
  `Tolk_engine.value`, `Tolk_engine.locate` and `Tolk_engine.launch`;
  `Shape.sym_compile`, and
  `Shape.sym_infer`, which is `Shape.sym_compile` applied once.
- **Differs:** linking a schedule turns each call into a launch per lane of
  rig's program (D146), whose buffers, offsets, scalars and grid are words of
  the run's ints or constants: each variable of the run is a word, a value
  computed from them a word the run computes once (`Shape.sym_compile`, which
  simplifies once and computes on `int`s, exactly where a value does not fit),
  and a value that moves with a loop's trips (an offset, a scalar, a grid or a
  loop's trips) a value of rig's program: the sum of trip words times constant
  factors.
  - A cast to an integer type that does not hold its operand's bounds keeps
    the operand's low bits wherever it sits in a value, as tinygrad's
    conversion of an argument to its parameter's type does for the whole
    value: `Tolk_engine.computation` reads it as a variable of the cast's type, which the run computes
    truncated. A link refuses such a cast where its operand moves with a
    loop's trips.
  - A cast to `uint64` keeps an `int`'s bits (`Tolk_engine.reading`): a
    scalar of 8 bytes and another cast read them as they are; where its
    number is read, under another operation or as an offset, a loop's trips,
    a grid or a split loop's count, a link refuses a constant past an `int`
    and the run a value it computes.
  - A scalar of 1, 2 or 4 bytes takes only a value its bytes hold, signed or
    unsigned: a link refuses a constant they do not hold, and the run a value
    of 4 bytes, where that conversion keeps the low bits.
  - A run refuses a binding outside its variable's bounds, which decide
    whether a cast narrows; tinygrad checks only where a variable is bound
    (`UOp.bind`, `uop/ops.py`).
  - A kernel is launched only with scalar arguments in the bounds its
    parameters state, for which it was compiled (`Tolk_engine.hold`): one
    whose own bounds lie in them is passed as it is, and of any other a link
    refuses a constant outside them and a value that moves with a loop's trips,
    and the run a value it computes, before its first launch. That holds of a
    split loop's count too, which its program may no longer read. tinygrad
    passes any value (`UOp.scalar_arg`, `exec_kernel`), so a count of 9 to a
    kernel of a count in `[0, 4]` writes past its buffer.
  - `Shape.sym_compile` ports `_sym_fxn` and `Shape.sym_infer` ports
    `sym_infer` (`uop/ops.py` `sym_infer`); a caller that evaluates an
    integer many times keeps the function `Shape.sym_compile` returns.
  - A `DEBUG` report of a call lists the run's variables that the schedule
    reads, where it listed every variable of the run.
- **Reason:** (c): rig's program takes words and values of them (D146), which
  a link resolves once, and refuses a scalar its width does not hold. Speed is
  not a reason: no fudge row can time tinygrad's per-run resolution through
  rig's program.
- **Pinned by:** the Tolk_engine suite (`test/engine/tolk_engine`): `link and
  run › a linked scan carries its storage across runs on each run's
  parameters`, `› a scan runs its body once per trip, carrying in place`, `› a
  schedule runs with each binding of its variables`, `› a narrowing cast's low
  bits reach the kernel as its scalar`, `› a cast to an unsigned type keeps its
  operand's low bits`, `› a narrowing cast under a quotient keeps its low
  bits`, `› a narrowing cast of a constant keeps its low bits`, `› a cast to
  uint64 past an int under another operation is refused at the run`, `› a
  cast to uint64 past an int as a loop's trips or a split loop's count is
  refused at the run`, `› a cast to uint64 past an int as an offset is
  refused at the run, which writes nothing`, `› a constant cast to uint64 past
  an int whose number is read is refused at link`, `› a cast to uint64 past
  an int as a 4-byte scalar is refused`, `› a narrowing cast in a split
  loop's count keeps its low bits`, `› a 4-byte scalar that 32 bits
  hold reaches the kernel`, `› a 4-byte scalar that 32 bits do not hold is
  refused`, `› a binding outside its variable's bounds is refused at the
  run`, `› a kernel is launched only with a count in its parameter's bounds`,
  `› a count that only a split loop reads lies in its parameter's bounds`,
  `› a loop's count wraps at its type`,
  `› a scalar that moves with a loop's trips lies in its parameter's bounds, or
  its link is refused`, `› a launch takes only an argument in the bounds of each
  member`, `› a narrowing of a value that moves with a loop's trips is refused`,
  `› a scalar's sums and products wrap at their type`, `› a uint64 past an int
  reaches the kernel as its bits, or is refused`, `› a sum that moves with a
  loop's trips lies in its type, or its link is refused`,
  `› a loop's trips move with an outer loop's trip`,
  `GPUs › <kind> › a call's grid moves with its loop's trips` and `› a count
  that only a grid reads lies in its parameter's bounds`, and `runs › runs
  of one schedule from two domains land as some order of them`; the Ops suite
  (`test/uop/ops`): `sym_compile › computes what exact arithmetic does,
  variables within 50`, `› within 2147483648`, `› at the int extremes`,
  `› computes exactly where int arithmetic overflows` and `› raises as exact
  arithmetic does where a value fits no int`.

## D92. On the host, a decoded operand's rows share its decodes as the registers allow

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  upcasts of output axes, which find reuse only on an axis that some access
  does not read, and take 3 or 4 values of it).
- **tolk:** `Heuristic_host.share_decodes`, `Heuristic_host.unbudgeted_rows`,
  `Heuristic_common.run`, `Stage.decoded` and `share_decodes`' place in
  `Heuristic.general`.
- **Differs:** on the host (`target.device = "CPU"`), before the other
  rules, each output axis along which `f > 1` outputs read each value of a
  decoded operand of the summed product of the contraction (D89) at one
  index, `f` the axis's size where the operand does not read it and `d`
  where it reads it only as `r / d`, is upcast, later axes first, by the
  largest amount up to 16 that divides the axis and one such operand's `f`
  and keeps the kernel within the host's budget (D186's registers and D241's
  conversions and iteration). The axis's lanes then share one decode of each
  value. An operand is decoded when its value converts integer codes into
  floats, by a cast or a bitcast, outside any access's address: integers
  that a load of integer storage gives, through integer arithmetic alone. A
  float's bits read as an integer, as ReLU of a bfloat16 selects its sign,
  are no codes, and such an operand takes no decoded rule here, in D230's
  stream or in D348's panel. A host renderer that does not know its
  registers takes at most 4. On a GPU a streamed contraction takes the same
  reuse as a term of the operand's reuse (D89), whatever the operand's type;
  one that does not stream takes no run.
- **Reason:** (d): on the host, where D163 inlines the decode into the
  product, tinygrad's 4 rows decode a value 16 times at 64 rows. On fudge's
  AVX2, one P-core, the kernels of kaun's
  `Quant/host/mxfp4-product-of-1024-{10,64}-bfloat16-tokens` take 2.90 and
  15.1 ms with 8 rows against 4.29 and 18.6 ms with 4; past the budget, 16
  rows by 4 columns took 13.7 and 54-56 ms at 64 rows and 512 tokens. Float32
  rows took 2.27 and 12.05 ms against 2.6 and 8.5 ms for the decode stored
  and the 4-row product, a gap D348's panel closes. Files of 32 registers (NEON, AVX-512) take 16 rows
  unmeasured.
- **Pinned by:** the Heuristic suite: `hand_coded_optimizations ›
  the table's optimisations are the optimised kernel's`, cases
  `routed_*_cpu` and `routed_*_avx2`; `the host's decodes`: the
  decodes of products of 1 to 512 rows on four register files and on a host
  without registers, blocks of 16 to 128 rows on four files, and a larger
  file decoding no more times; `streaming › a product of ReLU of bfloat16
  values is not streamed`; the Stage suite's `decoded › an operand that
  converts integer codes it loads is decoded`; `hand_coded_optimizations ›
  keeps a kernel's writes › routed_blocks`; on fudge,
  kaun's `Quant/host/mxfp4-product-of-1024-*` and
  `Quant/host/routed-product-64-tokens`, and rune's
  `Jit/experts-mxfp4-512x4of32-256`.

## D93. The where-closure rule leaves loads alone, and its slice queries walk no more than they need

- **tinygrad:** `uop/symbolic.py` (`fold_where_closure`, which asks
  whether the condition or a branch reaches an `INDEX`, then substitutes the
  condition in each branch and keeps the selection if neither changes);
  `uop/ops.py` (`op_in_backward_slice_with_self`, a walk of the slice that
  stops at the first match);
  `codegen/late/coalesce.py` (`memory_coalescing`, which addresses a
  load of several elements by a `SHRINK` of the buffer).
- **tolk:** `Shape.fold_where_closure`, `Ops.reaches`, `Ops.ops_reached` and
  `Ops.op_in_backward_slice_with_self`.
- **Differs:**
  - the load gate: a selection whose condition or branch reaches a `LOAD` is
    left alone, as one that reaches an `INDEX` is. This covers a load whose
    address memory coalescing made a SHRINK, valid included, and a register's
    read, the load of a reduction's accumulator. The goldens do not change;
  - the condition: the rule asks whether `t` or `f` reaches the condition, a
    scalar boolean, with `Ops.reaches`, a walk from the branch that enters no
    node built before the condition, after the INDEX and load gate, and
    substitutes only if one does. tinygrad substitutes without asking, and
    compares;
  - the gate's sets: each node keeps, as a property filled from its sources,
    the set of the operations of itself and of the nodes it reaches outside
    call bodies; a node whose set is a source's shares it.
    `op_in_backward_slice_with_self` reads that set, where tinygrad walks the
    slice on each call;
  - a branch that is itself a selection by the condition: it folds to the arm
    the condition picks whatever is read, an `INDEX` or a `LOAD` included, and
    keeps the selection's type and shape. Deeper in the branch the condition
    stays, as above.

  But for loads and those branches, the rule folds the same selections, and
  the answers are the same.
- **Reason:** (d): compile time. Without the load gate the rule assumed a
  condition read from memory down through every link of a jitted chain of
  `Nx.betainc`, copying the links: 4 links compiled cold in 172 s, and
  compile in 2.9 s with the gate (rune's compile bench row
  `special/betainc-chain-f32`). With the gate kept, tinygrad's boolean sets
  and whole slices make that row 8.05 and 7.75 s against 2.99 and 2.70 s,
  and they grow with the square of a chain of `Nx.sin`. A condition built
  before a long chain of selections still makes each search walk the chain
  below it, which the gate spares when the branches read memory. (d) too for a
  branch that is a selection by the condition: rune sets a piece in an array by
  padding it with 0 and choosing it where the padding is not, and a piece always
  reads memory. An arm in its selection's place changes no address, which
  tinygrad's gate is there for, and walks no branch. The kernel of rune's bench
  row `Jit/set-row-of-1024x1024-summed` takes 70 us instead of 245 in x86-64
  machine code, on one core of a loaded Core Ultra 5 235.
- **Pinned by:** rune's compile bench row `special/betainc-chain-f32`; the
  Shape suite: `symbolic › selections › the condition is not assumed in the
  branches`, its cases over a load of several elements, `› a branch that is a
  selection by the same condition is the branch that one picks, whatever is
  read` and `› the branch it picks keeps the selection's type and shape`; the
  Rangeify suite's `pad_reduce_safe_kernels.tolk` and
  `pad_reduce_unsafe_kernels.tolk`; the Symbolic suite:
  `sym › work › is linear in a chain of selections`, `› is linear in a chain of
  selections under one condition` and `› is linear in a chain of selections
  under one condition read from memory without an index` and tinygrad's
  `test_where_closure_folding*` goldens; the Ops suite (`test/uop/ops`):
  `reaches › is whether a node is the root or a source of a node the walk
  enters, through nodes other than it that the gate accepts` and
  `op_in_backward_slice_with_self › is whether an operation of the list is
  one of the slice's`, each under both treatments of calls.

## D95. A device's target follows from the device alone

- **tinygrad:** `helpers.py` (`_DEV`, the `DEV` setting, and
  `DEV.target`); `device.py` (`select_renderer`); `runtime/ops_cpu.py`
  (`CPUDevice`, whose arch, remote or not, is this machine's
  `platform.machine()` and `native`).
- **tolk:** `Tolk_engine.target`; `Device.renderer`; `Helpers.Target`.
- **Differs:** there is no `DEV` setting. `Tolk_engine.target` is a function
  of the device: its vendor's kind, which its driver declares
  (`Rig.capability`), and its `arch`, or the host's CPU target.
  `Device.renderer` takes the target and renders for it with the renderer
  of its kind. `Helpers.Target` keeps the record and its syntax, which tests
  and the goldens' generator write. `Tolk_engine.target` leaves `props`
  empty: tinygrad's `Device.target_for` fills them from the device it opens,
  and only parts tolk does not port read them: the runtime, the command
  queues (`codegen/hcq2.py` and the `hcq` renderer of
  `Device.renderer_for`) and viz. A host compiles for its `Rig.arch`: on
  x86-64 its psABI level and the features past it, such as
  `x86_64,x86-64-v3,avxvnni`, on arm64 `generic` with the features its arch
  names, as in `arm64,generic,fp16`, and on riscv64 `rv64gc` with its
  extensions; for Clang, this machine's host also tunes
  for its processor, as in `x86_64,x86-64-v3,avxvnni,tune=native`. Where a
  host's target names no renderer, tinygrad's is Clang; `Device.renderer`'s is
  `X86` on x86-64, as `DEV=CPU:X86` names, and Clang on arm64 and riscv64. Under
  `MACHINE_CODE=1` it is `ARM64` and `RISCV64` there, and under `MACHINE_CODE=0`
  Clang on every host. `X86` raises `Renderer.Uncomputable` on a processor below
  x86-64-v3, so that `Rune.jit` evaluates the program. Under the setting
  `GPU_RENDERERS`, a list of names, a GPU's target that names no renderer has
  the first in the list that its device has, where tinygrad's `DEV` names
  one renderer for each device it lists.
- **Reason:** (c). rig places values on devices, and a target read from the
  environment applies to every device of the process; a malformed `DEV`
  meant for another program failed every program linking tolk. A program
  records the arch it was compiled for, which `Rig_program.load` checks
  against the device's, and `native` would use instructions beyond the level
  it records; tuning adds none. `X86` by default: (d), over the
  programs of 50 ns or more among the 3,611 of raven's benches that were timed,
  its code takes 0.82 of the time of Clang's in the geometric mean, on one core
  of mochi, to re-measure on fudge.
- **Pinned by:** `Tolk.Setting › environment › DEV is read by no setting: a
  program starts whatever it holds`;
  `Tolk_engine on another machine's host › another machine's host compiles for
  its arch` and `› gives eager's bits`; `Tolk_engine › target › the host's names
  its arch, that Clang tunes for its own processor, …`;
  `Tolk.Compiler_cpu › half conversions`; `Tolk.Device › renderer › is each
  target's renderer or error as its golden states › renderers.golden` (each row
  renders for the target tinygrad's `DEV` gives the device) and `is made for the
  target it is given`.

## D100. A reduction of no axes that a broadcast ends is stored

- **tinygrad:** `codegen/rangeify.py` `count_uses`, which drops the removable
  stage of a value of no axes, so each element of a broadcast computes it.
- **tolk:** `Rangeify.count_uses`, which stages it, and `Fusion.store_broadcast`.
- **Differs:** a value of no axes that a broadcast reads, and whose value
  reduces storage, is stored as one element, as a value with axes is. One
  without such a reduction, such as an offset, is weighed as any value of one
  element (D163).
- **Reason:** (d): `Vega.Loss_scale.step`, whose `finite`, the conjunction
  of `Nx.all (Nx.isfinite g)` over every gradient, selects each update. On
  fudge's RTX 5000 Ada, rune's `Cuda/finite-selects-148-float16` takes
  295-302 us against 5.0 ms with each consumer reducing again.
- **Pinned by:** the Rangeify suite's `sum_all_broadcast` and `finite_checks`
  kernel goldens, and its `reduce_expand_child` and
  `preserve_multistage_reduce` kernel goldens. On rune: missing .

## D101. A group shares its threads with the kernel's other reductions

- **tinygrad:** `codegen/opt/postrange.py` (`apply_opt`: a local
  split of a reduce axis splits that axis alone, and sizes the shared
  memory as the split's amount times the first reduction's type, times
  every lane of every upcast axis that is not reduced and every thread of
  the warp and local axes, whether or not the reduction reads them).
- **tolk:** `Postrange.Scheduler.siblings`, `Postrange.Scheduler.smem` and
  its use in `Postrange.Scheduler.split_axis` and
  `Postrange.Scheduler.padto`.
- **Differs:** a local split of an axis of reductions that no reduce axis
  encloses also splits, by the same threads, one axis of each other such
  reduction: its first weak axis that the reduction closes and the amount
  divides, when only such reductions close it, and while every grouped
  reduction's buffer fits in shared memory. A reduction that reads a grouped
  one, or is read by one, joins: each final reduction of a shared buffer is
  a loop of its own, after the final reductions it reads
  (`merge_reduce_ends`). The shared memory checked is the sum of the grouped
  reductions' buffers, each counted in the threads and lanes of the warp,
  local and upcast axes it reads, an unrolled axis included: lanes of an
  axis it does not read compute one value, and the lanes of an unrolled
  axis it closes are combined before the buffer. The first output axis of
  the split axis's size that no reduction reads, a row's output along the
  row it reduces, joins last: its points read the reductions each thread
  combined, where a workgroup of each point would reduce the row again.
  The row layout (D511) is built on this group.
- **Reason:** (d): the kernel of D100's `finite`, whose 16 threads each ran
  the other 147 reductions whole. On fudge's RTX 5000 Ada, rune's
  `Cuda/finite-of-148-float16` takes 165-174 us against 1.45 ms with the
  group on the first reduction alone. A softmax's sum left out of its
  maximum's group runs whole in each thread, and a row's four maxima beside
  16 lanes of an output axis none reads were counted 65536 bytes for 4096.
  A row's reductions computed in the kernel that reads the row need both;
  their speed is measured where that layout is.
- **Pinned by:** the Postrange suite's cases `sibling_sums_group` (a
  reduction the amount does not divide stays out), `ten_sums_group` (eight
  of ten buffers fit) and `single_kernel_softmax_group` (the sum that reads
  a maximum joins), and its `workgroups › a group of an int32 sum splits the
  float sum beside it into its threads, one reading the other or not, …`,
  `› a group shares its threads with four maxima of a row beside 16 lanes
  of the output axis, which none reads` and `› apply_opt refuses a group
  whose buffers, in the lanes and threads its maximum reads, pass the
  shared memory` and `› apply_opt refuses an unroll of a sum's axis whose
  lanes a grouped maximum inside the sum reads, past the shared memory`;
  the Codegen suite's `two_grouped_stores_local` goldens,
  its claim that a barrier follows each local store, and its `groups on
  CUDA › a sum that reads a maximum shares the maximum's group, exactly`.

## D103. An integer constant is written as the value its type holds

- **tinygrad:** `renderer/cstyle.py` `base_rewrite` (the constant rules,
  which write a signed or 8- or 16-bit constant unwrapped).
- **tolk:** `Cstyle.int_const`.
- **Differs:** a constant of an integer type is written as the value the type
  holds: the integer part of a float, wrapped to the type's width, with the
  suffix or cast of its type.
- **Reason:** (b): rune compiles integer constants at every width's
  extremes; a float constant converted to an integer was written as a literal
  past 64 bits, which C refuses.
- **Pinned by:** the Cstyle suite: `clang › on the host › stores each
  integer constant as its type holds it` and `› stores an infinity or a NaN as
  its integer type holds it`; `clang_transcendental_f16.golden`; rune's `rune jit` suite:
  `Numerics › integer constants keep their bits and wrap`. On rune, a float
  converted to an integer past 64 bits: missing.

## D104. A value read widened from a narrower type is stored narrow

- **tinygrad:** `codegen/rangeify.py` `stage_to_store`, which stores a stage's
  value at its committed dtype.
- **tolk:** `Ops.widens`, `Indexing.stored_value` and `Rangeify.stage_to_store`,
  whose state is read through the widening cast. rune's `Loop.cut` keeps the
  same widening in a loop's body (`Ops.widens`), so the loop stores its source
  narrow, and rune's `Narrow.program` passes a loop the narrow value of a
  widening it reads.
- **Differs:** a stage that is not stored whole, whose value is a cast to a
  wider type that holds every value of its source (`Dtype.can_lossless_cast`,
  `bool` and the weak types excepted), stores the source at its own type, and
  each read of the buffer widens the value. Where the stage is placed and how it
  is laid out do not change.
- **Reason:** (d): rune widens a product's `bfloat16` operands to `float32`
  before multiplying them (D29), so gpt-oss-20b stored `float32` values of
  `bfloat16`, twice the bytes, which no CUDA tensor core loads. On fudge,
  kaun's former `GptOss/prefill-512` (random weights) took 132 ms against
  367-368 ms with each stage stored at its committed type, and the former
  `GptOss/prefill-512-Q8_0` (random weights) 141 ms against 1.35-1.36 s.
- **Pinned by:** the Heuristic suite's `projection_of_stored` kernel, whose
  golden reads the stored attention output as `bfloat16`, and its cases
  `projection_of_stored_{metal,cuda,amd}` (the tensor cores apply); gpt-oss's
  `prefill/512` and `prefill-q8_0/512`. rune's loop rule: the
  `Rune.Loop` suite's `a widening is passed narrow, but to a call`, and its
  GPU suite's `products › a scan whose step narrows its weights computes,
  unoptimised, its steps' bits` and `› … is within the bound of its
  products`. rune's narrow loop operands: the `Rune.jit` suite's `Loops
  and rules › a loop reads a value the program stores where it lies`, the
  `Rune.jit draws` suite's `a draw two operations read, passed to a construct,
  is stored once for it`, and its GPU suite's `draws › that draw passed to a
  construct is stored once for it`.

## D105. A tensor core takes rows that share the other operand's tile

- **tinygrad:** `codegen/opt/postrange.py` (`_apply_tc_opt`: M runs along a
  range of `in0` that `in1` does not read, N along one of `in1` that `in0` does
  not read), `Scheduler._apply_tc_opt` (the core multiplies the multiply's own
  operands), and `codegen/opt/heuristic.py` (`hand_coded_optimizations` tries
  the cores on a kernel of one reduce axis only, below `TC_OPT=1`).
- **tolk:** `Postrange.Scheduler.in_tiles`, `Postrange.Scheduler.try_core`'s
  `roles` and `Postrange.Scheduler.use_wmma`'s `own`.
- **Differs:** a range both operands read is the core's M (or N) range of one
  of them when the other reads it only as `r / d`, `d` a multiple of the
  core's M (or N): that operand reads one value over each tile of the core,
  and the core reads its bits of the range at 0. Either operand may be the
  core's A: the choices with `in0` as A come first, as tinygrad orders them,
  then those with `in1`. The choices are among the kernel's axes
  (`Postrange.Scheduler.rngs`): the void range of a loop a back edge repeats
  (`Ops.loop`), which is no optimisation's axis, is none of them, where
  tinygrad chooses among every range an operand reads. D450 tries the cores
  on any number of reduce axes. Blocks of up to 32 rows of a stored matrix
  stream before the cores (D89), and of a decoded one take them (D230).
- **Reason:** (d): `Nx.map_segments` over `Nx_quant.apply` on a prompt
  multiplies blocks of up to 16 rows by their expert's matrix,
  `W[owner[row / 16]]`, where tinygrad finds no M range, and the decoded
  bytes split the reduce into bytes and a byte's two values (D89), which
  tinygrad's heuristic leaves to the hand-coded path; a block of 8 fits
  CUDA's N of 8 and not its M of 16, so its rows are the core's B. On fudge,
  kaun's former `GptOss/experts-at-prefill-512` (random weights) took 4.66-4.68
  ms on the cores against 18.5-18.7 streamed. (e), the loop's range: a choice
  naming it was refused for what the range is not, its trips not known at launch
  or its size of one not padded, and numbered the choices after it apart from
  the kernel's axes.
- **Pinned by:** the Heuristic suite's cases `routed_tiles_{metal,cuda,amd}`
  (the cores apply to a product in blocks of 64 rows) and
  `routed_shared_{metal,cuda,amd}` (blocks of 16 rows sharing their
  experts' matrices), and its
  `streaming › a recorded contraction streams unless 16 rows or more read a
  decoded operand` over gpt-oss-20b's expert kernels; on fudge, gpt-oss's
  `prefill/512`; the Postrange suite's `tc_operands_swapped` (the second choice
  of a matmul makes its `in1` the core's A); the Codegen suite's `lanes and
  threads › a reduction inside a back edge takes no tensor core`, whose first
  choice takes the product's axes, not the loop. On rune, the values on a GPU:
  missing.

## D106. A value a reduction reads again at its outputs stays stored

- **tinygrad:** `codegen/rangeify.py` `count_buffers`, which inlines a stage
  that reads at most three buffers and reduces none, whoever reads it.
- **tolk:** `Fusion.stays_stored`'s `read_by_outputs` and `reread`, with
  `Fusion.reduced`, `Fusion.read_by_every_output`, `Fusion.mark_across` (through
  `Fusion.reread_across`, `Fusion.repeats` and `Fusion.data_reads`) and
  `Fusion.read_bytes`; `Rangeify.count_uses`, which marks such a value
  `Broadcast` where a broadcast reads it.
- **Differs:** a stored value that is broadcast and reads more than one buffer
  stays stored when a reduction reads it on its data path (not as a load's
  position or a selection's condition) along a range it sums, not one whose sum
  selects one trip, and the reduction's outputs run along a range the read does
  not: each output along it, as a product's output columns, would compute the
  value again. Outputs that differ in the digits a read drops (D163), as a
  batch's where its rows are joined to it, count so too where the value has
  other reads; a read alone shares them in its tiles. A read inside a sum that
  selects one trip counts where an enclosing sum reads it so. It must do work
  and hold no more bytes than it reads. A read in the value of such a stage, one
  neither kept whole, nor running a reduction of storage, nor read only by every
  output of reductions while it reads more than one buffer (stored at each read
  by the rule below), counts too where its index runs over at least as many
  points as the stage it reads holds: inlined, that stage is read again with it.
  A value whose elements times the work of each are within 360 operations, the
  budget that bounds an inlining's copies in nodes, is inlined, since storing
  costs a launch the schedule does not price and computing it again adds no more
  to each output than an inlining may. A value read only through the reduce
  ranges of its consumer stays stored without these gates, as a matrix-vector
  product reads its vector. On a device whose points run at once, an expansion
  (D77) is inlined despite both rules while its reads compute each element at
  most 64 times and 64 times 46 operations in all, the outputs at which a
  reduction reads it again counted: the mark holds the most such outputs, and
  passes them to the stages it spreads to. A value stored for consumers that
  read it at different indices, as the query, key and value projections read one
  normalised activation, is marked broadcast when they broadcast it, as D77
  marks a value that a broadcast ends. So is a gather's source that its gathers
  read at more positions than it holds (D77): a sum of such reads through its
  reduced ranges alone keeps a source of several buffers stored.
- **Reason:** (d): gpt-oss-20b on CUDA, whose projections computed the
  normalised activation again at each output, and whose experts' gathered rows,
  given the activation's buffers, were stored in its place. On fudge, the former
  `GptOss/decode-step-cache-1024` (random weights) took 10.2 ms against
  11.2-11.3 ms without the rule for a value every output reads. A stage every
  output reads is not read again through: the attention sinks' weights, which
  the map that weighs attention's output reads, are computed in that map (D77).
  An expansion on a GPU: D77's reason. Dropped digits: jera's
  `system-lanes-inverse-10k/compiled`, whose 10,000 systems of 2 by 2 join each
  right-hand side's rows to the batch, takes 6.12 ms on one core with the
  right-hand sides stored once for their readers, against 7.60; counted for a
  read alone too, they stored the routed weights of rune's
  `Cuda/experts-bfloat16-12x4of32-2880x5760`, 6.35 ms against 2.01 (mochi, to
  re-measure on fudge).
- **Pinned by:** the Rangeify suite's `normed_vecmat` (a normalised vector read
  by a product), `normed_vecmats` (by two products, stored once),
  `normed_matmul` (a normalised matrix, stored), `rope_decode`, `gather_rotary`
  and `prefix_sum_broadcast` (values within the budget, inlined) kernel goldens,
  `selected_scaled_kernels.tolk` (stored), `variable_read_twice` (a value two
  full reductions read, inlined), its `get_kernel_graph › gathers that read more
  than their table holds`, `get_kernel_graph › values a reduction reads again`
  (its `a scaled matrix read at joined outputs` for the dropped digits) and
  `get_kernel_graph › broadcast exponentials › a value of two storages a stored
  matrix reads where it broadcasts it is computed there`, its `get_kernel_graph
  › expansions where points run at once` (D77), and the rows
  `rms-norm-matmul-64x256x128` and `rms-norm-bfloat16-512x2880` of rune's bench.

## D111. A hung AM device is lost, never recovered in the process

- **tinygrad:** `runtime/ops_amd.py` (`_collect_interrupts`, whose `reset`
  resets the compute engines through `AMDev.recover`, and `on_device_hang`)
  and `AMDDevice.__init__` (`can_recover`, true under AM off a virtual
  function); `runtime/support/am/amdev.py` (`recover`).
- **tolk:** none: rig's AMD driver owns the GPU, and loses it on a hang,
  driver-less after its hang limit and under the kernel's driver when the
  driver reports one.
- **Differs:** a hang or fault loses the device under AM as under KFD. Every
  later operation on memory it can reach raises `Lost`, and the process does
  not reset the GPU. An open of the GPU then gives a fresh device under KFD,
  with new queues, and refuses it under AM; the next process that opens it
  resets it.
- **Reason:** (c): after a reset nothing the device held can be trusted, and
  nx's values are immutable, so a value must fail loudly rather than outlive
  its storage: after a fault every operation on the device's values raises,
  naming the device and the fault.
- **Pinned by:** rig's AMD fault suite (`packages/rig/test/amd/test_fault.ml`),
  on a GPU.

## D113. A compiled binary is kept under its compiler's identity

- **tinygrad:** `renderer/__init__.py` (`Compiler.__init__`, which drops
  `cachekey` when `CCACHE` is 0, and `compile_cached`: a binary is kept under
  its source in the table `cachekey`); `runtime/support/compiler_cpu.py` `ClangCompiler.__init__`,
  `runtime/ops_metal.py` `MetalCompiler.__init__`,
  `runtime/support/compiler_cuda.py` `NVRTCCompiler.__init__` and
  `runtime/support/compiler_amd.py` `HIPCompiler.__init__` (the tables, named by
  the compiler, the architecture and a key); `codegen/opt/search.py`
  `beam_search` (the beam search's key: the kernel, the width,
  `allow_test_size`, the device and the suffix).
- **tolk:** `Renderer.Compiler.v`'s `cachekey` (a function asked once) and
  `Renderer.Compiler.compile_cached`; `Compiler_cpu.statement`, and the
  tables: `Compiler_cpu.clang`'s, `Compiler_metal.table`,
  `Compiler_cuda.nvrtc`'s and `Compiler_amd.hip`'s; `C.identity`,
  `C.llvm_libraries` and `Compiler_cuda.headers`;
  `Codegen.program_key` and `Codegen.kept_on_disk`; `Search.beam_search`'s
  key and `Tolk_engine.part`.
- **Differs:** a table also names everything besides the source that
  determines a binary:
  - for Clang, the digest of what `clang -###` states it runs for a source,
    its version and installation first, of the command of its compiler proper
    that compiles a short and a long source, with the IR verifier on (D275:
    the processor and features `native` resolves to, every option), of the
    length between them (D167), and of the path, inode, size and modification
    time of its compiler proper and of LLVM's libraries that it loads, which
    another build of the same version replaces, with
    `-ffile-compilation-dir=.` keeping the working directory out. Clang runs
    once per process to state its command: the options depend on the LLVM
    release it states (D167), and a process asks first for those of the
    release the last process found, a hint kept in the disk cache's table
    `clang_llvm` while `CCACHE` holds, and again when Clang states another.
    The hint picks options only, and the table digests what Clang states for
    them, so a stale hint costs a second run and never an object of another
    compiler. A key on the binary's path, size and modification time alone
    would miss the processor `native` resolves to, Clang's configuration files
    and the environment its driver reads;
  - for MTLCompiler, NVRTC and comgr, the build of macOS or the library's
    file, inode, size and modification time, and the options, PTX or cubin
    included; for comgr also those of LLVM's libraries that it loads, and for
    NVRTC those of the libraries of builtins beside it and of the three
    headers that rendered kernels include. An upgrade writes these headers
    anew; a header they include that is replaced alone goes unseen.

  `ldd` states the libraries, and those whose file name holds `llvm`, `clang`
  or `lld` are LLVM's. The others are left out, so that an update of the C
  library keeps the kernels. LLVM may compute a function of a constant with
  that library: the functions that kernels for a CPU leave to Clang are
  exactly rounded, and those for HIP also call `sin`, `exp2` and `log2`, where
  a kept kernel may hold a constant with the last digits of the earlier
  library. Without `ldd`, as on macOS, or where it fails, their replacement
  goes unseen, and a line says so under `DEBUG=1`.

  The table is the compiler's identity whatever `CCACHE` holds: the keys of
  programs and searches take it, and `CCACHE`, read when a binary or a
  program is compiled, decides only whether the disk keeps it. A program is
  kept on disk under its compiler's table. The beam search's key adds the
  library's sources, the renderer, its compiler's table, the part of the
  device it times on (its arch, last-level cache and an AMD GPU's compute
  units, as rig states them: `Tolk_engine.part`), the search's argument
  `max_uops`, and the settings that shape compilation
  (`Setting.shaping`). `BEAM_STRICT_MODE` is not keyed:
  a strict search that completes finds what another finds.
- **Reason:** (b): raven's test suites and rune share the default cache, so a
  hit must answer the compilation it stands for. tinygrad's key answers a
  changed flag, an upgraded toolchain, another compiler of the same renderer
  name or a search under other settings with a binary or a search made for
  something else; with `CCACHE=0` two compilers that differ in their options
  alone share programs. Its search's key names the device kind alone, so a
  search timed on one part answers every part and arch of that kind with what
  was fastest on the first.
- **Pinned by:** `Tolk.Compiler_cpu › cache`, `Tolk.Compiler_metal › compiler
  › the table`, `Tolk.Compiler_cuda › nvrtc › the table`, `Tolk.Compiler_amd ›
  hip › the table`, `Tolk.Renderer › Compiler.v › asks for its table once,
  when first needed` and `› Compiler.compile_cached › compiles every time with
  ccache off`, `Tolk.C › identity` and `› llvm_libraries`, `Tolk.Codegen ›
  programs are kept › a program is not returned for a compiler of other
  options, with CCACHE=0`, `Tolk.Codegen › programs are kept on disk › a
  program is not read back for a compiler of another table`, `Tolk.Search ›
  beam_search keeps its choice › a search kept under one value is measured
  again under another, of ›` every row, and `Tolk_engine › target › a software
  device is the host's part`.

## D114. Every environment variable is one declared setting

- **tinygrad:** `helpers.py` (`getenv`, read where it is called, with that
  call's default) and `ContextVar`; `USE_TC` and `TC_OPT` (`TC`, default `1`,
  and `TC_OPT`, default `0`); `codegen/opt/search.py` `actions` (the actions,
  reading `getenv("TC", 1)` and `getenv("TC_OPT", 2)`);
  `codegen/opt/heuristic.py` `hand_coded_optimizations` (`TC_OPT`'s default, `2`
  during a search and `0` otherwise); `engine/jit.py` `_TinyJit.__call__`
  (`getenv("JITBEAM", BEAM.value)`); `codegen/compile.py` (`compile_linear`'s
  `profile`, `PROFILE or DEBUG >= 2` unless given, for `hcq_compile`);
  `codegen/__init__.py` `full_rewrite_to_sink` (`os.environ.get("DBGTV")`, read
  on each failure).
- **tolk:** `Setting.reach`, `Setting.shaping`, `Setting.t`,
  `Setting.jitbeam`; `Search.tc_opt_all`, `Search.actions` and
  `Search.beam_search`; `Heuristic.tensor_cores`; `Setting.dbgtv`;
  `Compile.compile_linear`; rune's `Compile.settings`.
- **Differs:** tolk reads no variable outside a setting: no module exports
  `getenv`. Each variable is declared once (`Setting`), with its type,
  default and reach. A setting reaches `Output` if a change of its value
  alone can change what a compilation that returns makes from its graph,
  renderer and compiler, for the same measurements, and `Process`
  otherwise. The caches key on every `Output` setting (`Setting.shaping`,
  D63).
  - `BEAM` and `JITBEAM` reach output: `compile_linear` writes the width
    into the kernels it searches. `JITBEAM` is a setting whose `None` stands
    for `BEAM`'s current value. A function compiled with an explicit width
    keys on that width in `BEAM`'s entry, without `JITBEAM`'s, since the
    width overrides both.
  - `MACHINE_CODE` reaches output: it chooses the host's renderer, and
    rune's jit keeps what it compiles by device alone. So does
    `GPU_RENDERERS`, of a GPU's.
  - `CC`, `CUDA_PATH` and `ROCM_PATH` reach the process: they are read when
    a compiler is made, and its table names the tools and options they pick
    (D113).
  - A variable that no user of tolk sets is no setting, and tolk takes one
    value of it. `TC=1`, `TC_SELECT=-1`, `TC_MIN_GLOBALS=0`, `MV=1`, `DMC=0`,
    `NO_MEMORY_PLANNER=0`, `TRANSCENDENTAL=1`, `SPLIT_REDUCEOP=1` with
    `REDUCEOP_SPLIT_THRESHOLD` 32768 and `REDUCEOP_SPLIT_SIZE` 22,
    `DEFAULT_FLOAT=FLOAT32`, `DEFAULT_INT=INT32`, `BEAM_UPCAST_MAX=256`,
    `BEAM_MIN_PROGRESS=0.01`, `EXPAND_SSA=0`, `DISALLOW_BROADCAST=0` and
    `MAX_KERNEL_BUFFERS=0` are tinygrad's defaults: no target of raven limits
    the buffers of a kernel. `DISABLE_FAST_IDIV` is whether a compiler takes
    the kernel (D553). `TC_OPT` is D491's
    levels in the heuristic and `2` in the search (`Search.tc_opt_all`), which
    admits every kernel the lower levels admit. `BEAM_LOCAL_MAX` is the
    renderer's `local_threads_max` (D484), and `EMULATED_DTYPES` the types a
    renderer lacks (`Renderer.t.native`). `BEAM_PADTO` is `0`,
    tinygrad's default: a search tries no pad. `BEAM_UOPS_MAX` and
    `BEAM_ESTIMATE` are `Search.beam_search`'s arguments `max_uops` and
    `allow_test_size`, at tinygrad's defaults.
  - `compile_linear` reads neither `DEBUG` nor `PROFILE`, since it makes no
    batch to stamp (D146): rig's profiles record each submission's span, and
    the engine makes each kernel a submission of its own from `DEBUG` 2,
    when it prints each kernel's time. There is no `PROFILE`.
  - A variable tinygrad reads on each use, such as `DBGTV`, is read when the
    program starts.
  - A library that compiles with tolk declares its own variables the same
    way, so rune's jit keys on its `Output` settings too, and beyond them
    only on what is not a setting of tolk.
  - `ALLOW_TF32`, default `false` as in tinygrad, is an explicit choice of
    precision: a TF32 core cuts each `float32` operand to 10 mantissa
    bits, so a contraction compiled under it may err past `Nx.contract`'s
    bound.
  - A variable set to the empty string reads as unset, on every system
    (`Setting.getenv`); tinygrad reads `""`, which an integer or float
    setting refuses. Windows' `GetEnvironmentVariable`, which
    `Sys.getenv_opt` asks, reads the two alike, and only the environment
    block that `unix` exposes tells them apart there: one rule on every
    system lets tolk read its settings without it.
- **Reason:** (b): rune's jit memo and tolk's program, schedule and search
  caches key on `Setting.shaping`, and a variable read outside a declaration
  is missing from every key. A setting read by
  compilation but classed `Process` must be keyed again by each caller that
  keeps what it compiles, as rune's jit did for `BEAM`, `JITBEAM` and
  `DEBUG`; `DEBUG` read by
  `compile_linear` would reach output and key every cache on verbosity.
- **Pinned by:** `Tolk.Setting › int › reads a variable as its golden
  states` and `› float ›` the same, at `input=""` (`env.tolk`), `› string ›
  starts from its default when its variable is empty`, `› int_option › is
  None for an empty variable`; `Tolk.Setting › constructors`, `› shaping`
  (every test)
  and `› tolk's settings › those that reach Output are the library's entries
  of shaping` and `› those that reach Output change their entry of shaping as
  they change`; `Tolk.Search ›
  beam_search keeps its choice ›`; `Tolk.Codegen › programs are kept › a
  program is made again under another value of ›` each setting, a setting its
  caller declares among them; `Tolk.Schedule › create_linear_with_vars ›
  schedules a body once › a body scheduled under one setting is scheduled again
  under another ›` the same; rune's `search.t`, a function
  given a width that compiles once under another `BEAM` or `JITBEAM`. On rune:
  missing.

## D115. A search linearizes a candidate before it compiles it

- **tinygrad:** `codegen/opt/search.py` (`_try_compile`: `to_program`,
  then the count of `prg.src[1].src` against `BEAM_UOPS_MAX`).
- **tolk:** `Search.try_compile` and `Codegen.linearize`.
- **Differs:** a candidate is linearized (`Codegen.linearize`), dropped if it
  has `max_uops` instructions or more, and only then rendered and
  compiled (`Codegen.to_program` completes the linearized program). The
  search keeps and drops the same candidates.
- **Reason:** (d): a beam search of lorenz_simple's step (`Rune.jit ~beam`),
  whose candidates past the cap are the largest unrolls, the slowest to
  compile. On two of fudge's cores, compiled by Clang, a width-1 search of one
  of the step's kernels whose cap of 800 drops its two largest candidates took
  0.64 and 0.66 s (medians of 11, interleaved runs) against 0.75 and 0.71 s
  when each candidate compiles before the cap drops it. A target written in
  tolk's own instructions gains little: on x86-64 the step's candidates are
  lowered in 3 to 9 ms and encoded in 0.1 to 0.3. At the default cap of 3000,
  a width-1 search of the step's three kernels dropped none.
- **Pinned by:** `Tolk.Search › beam_search compiles › compiles and times
  no candidate of max_uops instructions or more`; `Tolk.Codegen ›
  linearize and compile › compile completes linearize into the program
  to_program makes` and `› linearize compiles nothing`.

## D116. A search keeps no candidate's program

- **tinygrad:** `codegen/opt/search.py` (`_try_compile` calls `to_program`);
  `codegen/__init__.py` (`do_to_program` takes a sink or a program at any
  stage), `to_program_cache` and `do_compile` (calls `compile_cached`);
  `codegen/compile.py` (`_get_call_to_compile` takes a program not yet compiled).
- **tolk:** `Search.try_compile`, `Codegen.compile` and `Codegen.to_program`,
  and `Compile.get_call_to_compile`.
- **Differs:** a candidate is compiled by `Codegen.linearize` then
  `Codegen.compile`, through its compiler's disk cache
  (`Renderer.Compiler.compile_cached`); its program enters neither of
  `to_program`'s tables. A search keeps its choice, and the kernel compiled
  with it keeps its own program and binary, compiled apart from the
  candidate it was, since a candidate is named `"test"`. `to_program` takes
  only a kernel's sink, and `compile` only what `linearize` returns:
  `to_program ast ren` is `compile (linearize ast ren) ren`, kept. Every
  candidate compiles, and a binary timed before is dropped after its
  compilation, as in `codegen/opt/search.py` `beam_search`. tinygrad's
  `do_to_program`, and `lower_and_compile` with it, also resume a program
  from any stage.
- **Reason:** (a): tinygrad's worker processes (`get_worker_pool`) free the
  programs they kept when they exit after `BEAM_MAX_TASKS_PER_CHILD` tasks,
  where tolk compiles on domains of the calling process (D5), whose `to_program`
  table would hold every candidate of every search for the life of the process.
  A stage resumed by `to_program` is one reached by `Codegen.linearize` or
  `Codegen.compile`, so no caller loses one.
- **Pinned by:** `Tolk.Search › beam_search compiles › keeps each
  candidate's binary in its compiler's table, and reads it back` and `› keeps
  no candidate's program`; an absence:
  `Search.try_compile` calls `Codegen.linearize` and `Codegen.compile`, which
  keep nothing; `Tolk.Codegen › linearize and compile` (every test).

## D123. The engine runs a loop of calls while a flag holds

- **tinygrad:** `uop/spec.py` `spec_shared` (a `BACKEDGE` closes a bound-less
  range, inside a kernel), `engine/realize.py` `run_linear` (every call once,
  in order).
- **tolk:** `Spec.shared` and `Spec.kernel_graph` (a `Backedge` around
  calls, in the tensor and kernel-graph specs), `Schedule.is_loop` and
  `Schedule.scheduled` (`create_schedule` keeps a back edge of a call),
  `Memory.lives` (the plan counts its calls and flag), and
  `Tolk_engine.loop`.
- **Differs:** an `Op.Backedge` stands around a call of a schedule, or a
  linear of calls, with a loop range of at most as many trips and a flag, one
  boolean of storage the calls write, which the program makes or a caller
  binds. The schedule keeps it as an entry, and the engine makes it a loop of
  rig's program (D146) that reads the flag before each trip and runs the calls
  while it holds, its trip in a word of the run's ints, which a call's scalar
  argument reads too (D140). A range of one trip around a call folds to a
  constant, which `Shape.symbolic_simple` drops from the end, as tinygrad's
  `symbolic_simple` does, so the call runs once.
- **Reason:** (b). rune's `Rune.iterate` under `Rune.jit` stages a loop that
  stops on a condition of its carry as one body compiled once, which no
  schedule tinygrad makes can run.
- **Pinned by:** the Engine suite: `link and run › a loop runs its call while
  its flag holds, at most its trips`, `› a loop of one trip passes its call the
  trip as a scalar argument`, `› a loop's flag that views wider storage is
  refused`, `› a planned buffer a loop writes is not placed over one it
  leaves`, `› a loop's planned flag is not placed under a buffer before it`,
  `› a back edge whose flag is bound storage reads that storage` and `GPUs ›
  Metal › a loop runs its call while its flag holds, at most its trips`;
  `Tolk.Shape › symbolic › ordering › an end drops the ranges that became
  constants`; rune's `rune jit › Loops and rules › an iterate stops at the
  program's first failure` and the `rune iterate` suite.

## D124. A search times no compilation

- **tinygrad:** `codegen/opt/search.py` `timeout_handler`, and the alarm of
  `BEAM_TIMEOUT_SEC` that `_try_compile` sets and clears.
- **tolk:** `Search.try_compile`.
- **Differs:** a candidate's lowering and compilation run to their end.
  tinygrad drops a candidate when an alarm of `BEAM_TIMEOUT_SEC` (10 s) rings
  in its worker process; the alarm stops Python code and a Clang child, but
  comgr, NVRTC and MTLCompiler run in the worker through ctypes, so such a
  candidate is dropped only after its compile ends, and a compile that hangs
  hangs its search. tolk bounds a candidate by its size instead:
  one of `max_uops` instructions or more is lowered to its end and dropped
  before it is compiled (D115).
- **Reason:** (a): tinygrad bounds a candidate as one unit in a worker
  process. A tolk candidate is lowered on a domain (D5), which no
  signal stops, and a process with domains cannot fork; a limit would reach
  only the toolchain processes and promise what lowering does not keep.
- **Pinned by:** an absence; the bound tolk keeps is pinned by D115's
  `Tolk.Search › beam_search compiles › compiles and times no candidate of
  max_uops instructions or more`.

## D126. The transcendental functions are within one ulp

- **tinygrad:** `codegen/decomp/transcendental.py` `TRANSCENDENTAL_DTYPES`
  (float16 included), `cody_waite_reduction` (by half turns, whose float32
  parts are the first three of Sleef's split for FMA and the fourth of its
  other split), `sin_poly`, `sin_poly_small` and `sin_poly_large`, `xsin`, and `xlog2`.
- **tolk:** `Transcendental.transcendental_dtypes`, `Transcendental.radians`,
  `Transcendental.cody_waite`, `Transcendental.sin_kernel`,
  `Transcendental.cos_kernel`, `Transcendental.xsin`,
  `Transcendental.xlog2` and `Transcendental.exp2_from`, which `Codegen` takes
  for a renderer whose `Renderer.seeds` have an `exp2`.
- **Differs:** `xexp2`, `xlog2` and `xsin` are defined in float32 and float64;
  float16 computes at float32 and rounds once, as bfloat16 and the 8-bit
  floats did. Each is within 1 ulp of the correctly rounded result.
  - `xexp2` is tinygrad's, but on a target that has `MULACC`
    (`Transcendental.patterns`): there each step of its polynomial is one
    `MULACC`. The product of the remainder and `ln 2` is then not rounded
    before 1 is added, the larger part of tinygrad's error. On an x86-64
    processor without FMA, Clang's code calls the process's `fma` for each step,
    as for the sums that fuse (D178).
  - Both reductions remove quarter turns and return the remainder in two
    floats, the rounded remainder and the rest. Cody-Waite subtracts `q pi/2`
    in four parts whose products by a quotient below `2^15` are exact, and
    carries the rounding of the third difference to the last, where
    tinygrad's fourth term belongs to another split of pi and leaves
    `1.2e-10 q` behind; Payne-Hanek's
    remainder is summed and scaled in two floats (D31).
  - The sine and cosine of the remainder are fdlibm's kernels, which take the
    rest to first order, where tinygrad's is one polynomial on half turns
    evaluated as `d p(d^2)`. `xsin` returns a zero of either sign unchanged.
  - `xlog2` is fdlibm's `log2` (`e_log2.c`): `m` in `[1/sqrt 2, sqrt 2)`,
    `log (1 + f) = f - h + s (h + R)`, `f - h` split so that its product by
    the leading part of `1/ln 2` is exact, the exponent added last with its
    rounding carried, where tinygrad's is a polynomial in `(m - 1)/(m + 1)`
    whose rounding scales into the result.
  - In `Nvidia`'s instructions a float32's `exp2` is the processor's estimate,
    `mufu.ex2`, and `2^-24` times that of `x + 24` where the power is no normal
    number. It is within 2 ulps, where `xexp2` is within 1.
- **Reason:** rune computes its kinds with nx's sequences (rune's
  `Lower_real.unary`), reading no tolk `sin`; it reads tolk's `exp2` and its
  `log2` in attention. `xexp2`: (d), `gated-nv/powers-f64-4194304`
  (baseline to record), 206 us on an RTX 5000 Ada where it took 316. Against
  exact values there, 80,000 float64 powers from -60 to 0 are at most 0.78 units
  off where they were 1.02, and 7% of them are not the nearest where 10% were.
  A million float32 powers on x86-64 are at most 0.83 off where they were 1.08,
  and 6% are not the nearest where 10% were.
  `xsin`: (e), since tinygrad's float32
  `xsin` near a multiple of pi below 30 has no correct bit. Float16 through
  float32: (e), since on `accuracy.golden`'s float16 rows tinygrad's `xsin` is
  29 units off at `0x1.7f4p+15`, its `xexp2` 3 at `-0x1.65cp+4`, where it
  gives 0 for `0x1.8p-23`, and its `xlog2` 2 at `0x1.484p+0`. `xlog2`: (b),
  unconfirmed: rune's attention takes each row's `lse` from it (rune's
  `Lower_attention.lse_of`) within the bound rune states, where tinygrad's
  `xlog2` is 5 units off; no test shows the bound failing at 5 units.
  `exp2_from`: (d), `Cuda/rope-in-attention-512x128-own-instructions`. A
  renderer with an `exp2` of its own keeps it in tinygrad too, and NVRTC
  compiles `exp2f` to the same estimate, so a GPU gives the same 2 ulps by
  either renderer.
- **Pinned by:** the Transcendental suite
  (`test/codegen/decomp/transcendental`): `accuracy › exp2, log2 and sin are
  within an ulp of the values their golden states › accuracy.golden`,
  `exp2` with `MULACC` and without (mpmath's correctly rounded values,
  `test/gen/codegen/decomp/transcendental.py`), and `xsin ~fast` below 30,
  within an ulp of them; `exp2_from`, on the host from estimates as wrong as
  `Renderer.seeds` allows, and in the Exact suite on a GPU at every float32
  whose power is not 0, 1 or infinite;
  `special values › sin is NaN at the infinities and
  NaN, and a zero or a subnormal itself › <type> -0x0p+0` and the subnormal
  rows; `errors › <function> refuses a node of another type › f16`; the graph
  goldens and `values.tolk`; and rune's `rune attention › jit within the
  bounds of eager`, on the host.

## D132. A contiguous view's rewrite stops at the effects its storage waits on

- **tinygrad:** `uop/ops.py` `UOp.contiguous_view`, whose rewrite with
  `pm_mops` and `symbolic` visits every node the index reaches, the effects
  an `AFTER` orders its storage after included, and returns `out.src[0]`.
- **tolk:** `Prepare.pm_stop_at_effects` and `Prepare.contiguous_view`.
- **Differs:** the rewrite stops at void nodes, the effects storage is ordered
  after, and leaves them and what they compute as they are, so the storage it
  returns is the node of the view's graph. The effects decide nothing of where
  the view's elements lie. The graphs they compute hold rune's gathers (D73),
  which `pm_mops` moves through a reshape into an index whose shape repeats
  the gather's, and weak-integer arithmetic, on which `divide_by_gcd` raises.
  tinygrad's tensor graphs hold neither.
- **Reason:** (b): the kernel split calls `Prepare.contiguous_view` through
  `Schedule.view_of` (from `Schedule.pm_contiguous_views` and
  `Schedule.contiguous_mops_to_view`); rune calls neither. norn's NUTS warmup and sampling over
  sixteen chains, compiled as one function, raised in `divide_by_gcd` and on a
  reshape of a gather's index of four axes.
- **Pinned by:** the `Prepare` suite: `contiguous_view › a view of storage
  after effects is a view of that storage, whatever the effects compute`.

## D133. A greatest common divisor's coefficient is a scalar

- **tinygrad:** `uop/ops.py` `UOp.gcd` (`uops[0].const_like(...)`) and
  `uop/divandmod.py` `fold_divmod_general` (`divide_by_gcd`). Over terms with
  a shape a divisor of 1 is a broadcast 1, which divides no term:
  `UOp.stack(a, b) // 3` raises in `unwrap`.
- **tolk:** `Shape.gcd`.
- **Differs:** the coefficient is a scalar constant of the first term's type,
  whatever the terms' shape, so a divisor of 1 is the `CONST` 1, and a larger
  one divides each term as `divides` does.
- **Reason:** (b): the norn compile D132 names reached `divide_by_gcd`, before
  D132, on a weak-integer tensor of rune's gather positions, and raised there. The rule applies to any
  vector of index arithmetic.
- **Pinned by:** the Shape suite: `div_and_mod_symbolic › keeps each lane's
  value of a random division of vectors`.

## D137. Consumers of one domain share their loops

- **tinygrad:** `codegen/rangeify.py` `count_uses` (stages a value several
  uses read), `pm_add_ranges` (gives each store and each reduction ranges of its
  own), `count_buffers` (inlines such a stage into each consumer) and
  `split_kernel` (one kernel per store); `codegen/__init__.py`
  `merge_reduce_ends`. Its codegen compiles a kernel of one end over a group of
  stores (`test/runtime/test_custom_kernel.py`
  `TestCustomKernel.test_multioutput`).
- **tolk:** for stores, `Loops.join_stores`, through `Loops.joinable`,
  `Loops.read_alike` and `Loops.ordered`; for reductions,
  `Loops.share_reductions`; for products a core takes, `Loops.store_reductions`,
  through `Loops.products` and `Loops.core_product`.
- **Differs:** consumers of one domain take one set of ranges, so a node they
  share is indexed alike and computed once.

  Stores: once the graph is simplified and before its stages are decided, the
  stages it came with become stores (`Rangeify.store_kept`), and the stores that
  have a loop are grouped. The value of such a stage that another node reads too
  takes a removable stage both read (`Rangeify.insert_stages`), where tinygrad
  computes it in the stage and stages it for the others. Two join when:
  - they run over ranges of the same sizes, on one device, and write different
    storage;
  - the ranges they leave open, a loop of lanes' lane and trip (D513), are the
    same;
  - they read, through one another, a removable stage both read;
  - they read each stage they both read at the same elements, so two stored
    slices of one reduction stay two kernels;
  - neither reads the other or the storage the other writes, through
    anything;
  - neither waits for a write over storage that the other reads in a state
    before it;
  - neither reaches a reduction the other does not, since a kernel of two
    reductions can lose the optimisations each would take.

  Two groups join only when neither reads the other through the stores of a
  third. A group's stores take one set of loops and end as one end over a
  group of the stores, which the kernel split makes one kernel. Outputs that
  share only loads stay apart; finished calls may still share a launch (D404).

  Reductions: of the reductions one stored value computes, or one loop that a
  back edge repeats (D513), one that closes ranges of the same sizes as another
  closes the same ranges when the outputs of one are among the other's, neither
  reads the other, through anything, the loops of other groups included, and
  neither runs in the ranges the other closes. A group of a loop
  that several reductions close takes a buffer of shared memory for each (D101).
  Two ranges that reductions close merge in every reduction that closes them or
  not at all, as tinygrad merges ranges since df93a6cb8. A sum over a range its
  source does not read drops it (`pm_reduce_unparented`), so it can stop closing
  its group's ranges.

  Matrix products that a tensor core takes never share a kernel, a group of
  reductions or not (`Loops.store_reductions`, before the stores are grouped). A
  matrix product is an addition of products, through at most one cast, whose
  factors each read a range of the sum's output that the other does not read; a
  core takes it where one of its device's cores (`Heuristic.cores`, which the
  engine passes to `Schedule.create_linear ~cores`) multiplies both
  factors into the sum's type (`Tc.takes`, which `Postrange`'s `try_core` asks
  too) and fits its rows, outputs and block as the heuristic asks before it
  takes a core (`Heuristic.core_fits_shape`, which `Heuristic.core_fits` reads):
  a sum of 32 rows or fewer, which the heuristic streams, stays grouped. Each
  factor is asked as decoded where it converts integer codes into floats, as a
  Q8_0 matrix's, so a product whose streamed factor is decoded takes a kernel of
  its own where a core holds its rows (D230). Of two such products a stored
  value's kernel computes, neither reading the other, the later in the walk is
  stored: as the first narrowing cast its one consumer reads it through, past
  casts and the addition of an initial value that computes no reduction, or as
  itself where there is none. Sums of different lengths are covered, a product
  another reads is not, and there is no threshold beyond the core's own shape.
  The stored value is the value the kernel computed: bits equal the fused
  kernel's at the same optimisations; against main, within the contraction's
  bound, since a core sums each product in its own order. A device with no core
  for the products' types, as the host, keeps the grouping above.

  Reductions of one kernel that share a range still run as loops apart where one
  is inside another (D738).
- **Reason:** for stores, (d): `Nx_wide`'s high and low parts and rune's
  gradients of several arguments share one chain, and the real and imaginary
  parts of each step of `Nx.fft`, stages of their own, one product: kept apart
  they took rune's `Jit/fft-4096` 131 us against 76 us on mochi. Without the
  grouping, rune's `compile/special/betaincinv-grad-f32` row ran 593 kernels in
  place of one, with a first call of 29.7 s against 6.1 s on fudge. Through
  views, (b): rune's fully sharded training (RFC 0005's memory bound), where
  grouped slices were all live at once. The check costs kernel graphs up to 2%
  more words (tolk's `*/kernel_graph` rows). Outputs that share only loads stay
  apart though a core can overlap their chains in one loop, since nothing here
  weighs the registers the joined loop needs: the sine and the cosine of rune's
  `JitLoops/scan-two-carries-1024x1024-8-trips` take 5.6 ms on one core apart
  and 5.1 in one loop (mochi, to re-measure on fudge). For reductions, (d):
  reverse mode sums one reduction per broadcasting operation; on fudge, rune's
  `Jit/grad-broadcast-radius-float64-104x104` takes 215 us as one loop against
  383 us as 28, and on mochi the gradient of kaun's
  `Attention/causal-8x256x64-grad-compiled` sums its value products and its rows
  in one loop, 0.93 ms against 1.1. For products a core takes, (d):
  `Postrange`'s `use_wmma` takes a core for one reduction over its K, so a
  kernel of several products runs each without one; tessera's distillation step
  on an RTX 5000 Ada spent 596 ms of 1.55 s in the in-projection's input
  gradient, three products of one cotangent in one SIMT kernel. Splitting them
  is owed its GPU measurement.
- **Pinned by:** for stores, the Rangeify suite (`test/codegen/rangeify`):
  `get_kernel_graph › outputs that share a computation` (every test, `slices of
  one product through two views run as two kernels`, `slices that also share a
  computation run as two kernels`, `outputs that read a product through one view
  run as one kernel` and `outputs that store their own storage back are no
  kernel` among them); its recorded `read_around_assign_kernels` and
  `crossed_pairs_kernels`, and the Postrange suite's `where_max_multioutput`,
  `padto_where_multioutput` and `axes` cases. On rune: the
  `compile/special/betaincinv-grad-f32` bench row, and `rune jit › fully
  sharded` for the views . For reductions, the Rangeify suite:
  `get_kernel_graph › reductions that share a domain` (every test), and its law
  over generated programs, whose `sum k + max k` and `x - sum k` steps cover
  reductions that share a loop; its recorded `multireduce_*` and
  `ugly_reduceop_pairing` kernel graphs; its recorded `two_consumers`; the
  Postrange suite's `sum_and_max_grouped`, `ten_shared_sums_group` and
  `ten_shared_sums_group_unfit` cases, and the Codegen suite's
  `two_grouped_stores_local`. The Codegen suite's `reductions
  that share a range › a range two reductions close at two depths runs as two
  loops`. On rune: missing. For products a core takes, rune's Lower_reduce
  suite: `sums of products` (every test), and the Rangeify suite's
  `get_kernel_graph › products a core takes` (every test,
  `products of 24 rows by codes of 64 run a kernel each` and `products of codes
  of 24 by codes of 64 run a kernel each` among them).

## D138. A load's index is simplified without the loads in it assuming its gate

- **tinygrad:** `codegen/late/coalesce.py` `simplify_valid_load`, which
  simplifies a gated index with `uop/symbolic.py` `uop_given_valid` down into
  the loads the index reads; `uop/symbolic.py` `gated_given_valid`, which
  refuses an index that reaches an `INDEX`, and `simplify_valid`, which refuses
  such a condition.
- **tolk:** `Coalesce.simplify_valid_load`, `Symbolic.gated_given_valid`,
  `Symbolic.simplify_valid`.
- **Differs:** each load in the index, or the load that is the index, stands as
  a variable of its bounds while the gate simplifies the arithmetic around it,
  and is put back after, so a load keeps its own index and gate. Substituting
  into it would drop a gate the outer gate implies, such as a pad's, and the
  load, which runs whatever the outer gate, would read outside its buffer.
  `gated_given_valid` and `simplify_valid` refuse an index or a condition that
  reaches a `LOAD`, where tinygrad's refuse only one that reaches an `INDEX`:
  memory coalescing addresses a load of several elements by a `SHRINK` of its
  buffer, with no `INDEX`. A staged core orders the slot its reads take after
  its copies of the next trip's tiles, so the reads' gate, assumed in the slot,
  reached the copies' loads and dropped the gate that stops them at the last
  trip.
- **Reason:** (b): `Nx.concatenate` of a buffer and an `Nx.take` under
  `Rune.jit`, as nested sampling's evidence does, read before the start of
  the indices and faulted; `Nx.matmul` of float32 matrices of 16384 by 440
  and 440 by 1320 cast to bfloat16 under `Rune.jit`, tessera's widths, read
  28 rows past its second operand on CUDA and faulted on NV. A condition that
  compares a padded row read it outside its buffer.
- **Pinned by:** the Coalesce suite (`test/codegen/late/coalesce`):
  `indexing_simplify › a gather through a pad reads its indices only inside
  the pad`; the Symbolic suite's `is None if valid involves a load of several
  elements`; the `codegen` suite's `recorded kernels › every access of memory is
  gated or within its buffer`.

## D139. A kernel is checked between stages, not as its nodes are made

- **tinygrad:** `uop/ops.py` `UOpMetaClass.__call__` (checks each node against
  `spec_full` when `SPEC` is above 1, computes its shape above 2);
  `codegen/__init__.py` `full_rewrite_to_sink`, which checks the kernel it is
  given and the program it makes, and `spec_program`, which accepts storage read
  without a load, several places in an index, and an index of lanes.
- **tolk:** `Ops.v`, `Setting.spec`, `Spec.accesses` and `Spec.program`.
- **Differs:** `Ops.v` checks nothing and computes no shape, whatever `SPEC`,
  and there is no `spec_full`. `SPEC=0` checks nothing, and any other value
  checks the graphs passed between stages, as `SPEC=1` does in tinygrad. A
  kernel is also checked once its accesses are lowered, and `Spec.program` keeps
  what that check states.
- **Reason:** (a). A specification reads shapes, which read `simplify`, which
  builds nodes, so the check is defined above construction, and calling it from
  there needs a hook that holds only while every module is linked. The check of
  the accesses tells the stage that left a malformed node, which `spec_full`
  tells in tinygrad.
- **Pinned by:** the `Spec` suite: `construction › builds a node that breaks its
  specification, whatever SPEC`, `accesses`, and `verdicts.tolk`'s row `a stack
  of parameters`.

## D140. A call of a loop takes its trip as a scalar argument

- **tinygrad:** `codegen/__init__.py` `resolve_linear_call` (passes a call's
  variables alone in scalar slots), `engine/realize.py` `exec_kernel` (reads
  each scalar argument by its variable's name, or as a constant);
  `codegen/opt/search.py` `beam_search` (each scalar at the middle of its
  bounds).
- **tolk:** `Schedule.scalar_argument` and `Schedule.pm_resolve_linear_call`;
  `Hcq2.get_call_arg_uops` and `Hcq2.get_call_kernel_args`;
  `Tolk_engine.affine`.
- **Differs:** a precompiled call inside a loop may pass a scalar parameter of
  its body a weak integer expression of the loop's ranges, such as `r`,
  `2r + 1` or `n - 1 - r`, which the schedule keeps as the call's argument,
  no state. Each kernel of the body that reads the parameter takes
  it, unnamed, in a slot of its own, bounded by its type, and its call passes
  the expression there: `get_call_kernel_args` reads a nameless
  scalar parameter from its call's slot, and `get_call_arg_uops` leaves out
  every scalar argument, an expression as well as a variable. The value
  reaches the program as any variable's does, converted to the parameter's
  type at the ABI (D28): a launch inside a loop of rig's program reads it from
  a scalar of its parameters, the sum of the loops' trip words times constant
  factors (D90). The kernel's program depends on neither the range nor its
  trips, so that loops of any range and length compile one. A beam search
  times its candidates on values a call of the kernel passes, where tinygrad's
  takes each variable's middle value: a trip's parameter is bounded only by
  its type, whose middle would index before its buffer.
  `Compile.lower_and_compile` takes them for each program key from the
  first of its calls in the linear that a run makes, the arguments evaluated
  at the middle trip of an `End`'s ranges, the first trip of a back edge's, a
  bound variable's value and another variable's middle; a call inside a loop
  of no trips passes none. A key none of whose calls runs is compiled with
  its kernels asking for no search, under their own key, so that a later
  compile whose calls run still searches. `Codegen.to_program` passes them
  to the search as `Search.beam_search`'s `samples`, positional scalars by
  slot and named variables by name, kept out of the search's cache key, and
  raises when a kernel asks for a search and is given none; its `link`
  callback takes a complete call, with the samples in their slots and the
  launch sizes evaluated from them, and `Tolk_engine.link_call` links it.
- **Reason:** (b). rune's `Loop.repeat` and staged scans give each step its
  trip's index, which a kernel or a buffer of indices would otherwise compute.
- **Pinned by:** the `Schedule` suite: `create_linear_with_vars › loops of
  calls › a loop's call passes its kernel the trip as a scalar argument`; the
  `Spec` suite: `kernel_graph › loops of calls › accepts a loop's call whose
  scalar argument is an expression of its range`; the `Hcq2` suite:
  `get_call_arg_uops › is a call's storage arguments in order, without its
  scalar ones` and `get_call_kernel_args › is the call's argument in the slot
  of a scalar parameter`; the `Tolk_engine` suite: `link and run › a loop's
  call reads its trip as a scalar argument on each trip`, `› a back edge's
  call reads its trip on each trip, at most its trips`, `› a loop of one trip
  passes its call the trip as a scalar argument`, `› loops of any range and
  trips around one call compile one program`, `› a search is given the value
  a loop's call passes at a trip that runs`, `› a search is given the values
  a call passes`, `› a kernel whose loop ran no trip is searched once it
  runs`, `› a loop searched on a row copies its rows`, and the same on each
  GPU, with `› one kernel looped on the host and the GPU is searched for
  each`; the `Tolk.Codegen` suite: `beam search › the search is given the
  samples` and `› raises Invalid_argument when a kernel asks for a beam and
  is given no samples`; `Tolk.Search ›
  beam_search links › binds a positional size in its call and launch`, `›
  passes a positional scalar that only a host program's launch reads`, `›
  times each scalar on its sample, the positional by slot, n by name` and
  `› raises Invalid_argument for a scalar without a sample`; `Tolk.Search on
  the host › a search runs candidates on the named and positional scalars
  given`. On rune: `rune scan › a scan searched with beam 2 draws as it does
  unsearched`, forward and reverse, and the same in `Rune.jit on a GPU`.

## D141. The host computes upcast lanes as vectors

- **tinygrad:** `codegen/__init__.py` `do_devectorize` (splits every
  elementwise operation, load and store of several lanes into one per lane, on
  every target) and `lower_reduce` (a reduce's unrolled lanes indexed out of
  its source); `codegen/late/coalesce.py` (register memory never merges);
  `renderer/cstyle.py` `base_rewrite` (every conversion a C cast, for a vector
  a reinterpretation of its bits).
- **tolk:** `Renderer.t`'s `vector_lanes`; `Vectors.operation`,
  `Vectors.index`, `Vectors.pm_constants`, `Codegen.do_devectorize`,
  `Codegen.selected_lane` (a vector's lane at a masked index is 0, as a
  STACK's is), `Codegen.pm_byte_access` (tinygrad's rules of boolean storage,
  applied before lanes split, a load of a view as the view of a load),
  `Unrolled.slicer`,
  `Unrolled.widest`, `Unrolled.reduce` and `Vectors.transposes`;
  `Coalesce.memory_coalescing`; `Cstyle.mask_widths`, `Cstyle.clang_lanes`,
  `Cstyle.clang_vectors` and `Cstyle.clang_kernel`; `Decomp_dtype.emulates`;
  `Uop_weak.pm_commit_weak`'s cast over a stack.
- **Differs:** a renderer may compute on vectors (`Renderer.vector_lanes` past
  1; Clang's is 64). There an elementwise operation of several lanes on a type
  the target computes natively stays one operation on a vector of its lanes,
  on one axis, or past `vector_lanes` lanes vectors of that many and a last of
  the rest, the last `vector_lanes + 1` as two vectors where one lane would be
  left (D241), when:
  - each source holds them in order: a vector operation, or a view (reshapes,
    broadcasts, permutations, stacks, rows) of constants (a literal), of loads
    (an accumulator's in register memory among them), of lanes of vectors and of
    vector operations, a load or a lane in as many lanes as read it (a
    shuffle), or a scalar that every lane reads, whatever computes it, as the
    flag that selects a run of a masked product;
  - no two of its lanes read the same sources: a lane of a vector operation is
    its own, a lane of a stack its element.

  Otherwise, as when a source holds lanes computed apart, or lanes repeat,
  the operation computes each lane apart. Loads, stores, tensor-core products,
  calls, and operations on a weak type (an address) or an emulated one still
  compute each lane apart; an address is computed lane by lane through the
  vector operations it reads, so accesses still merge, register memory's too
  (D515; tinygrad merges memory's alone), but for a vector it reads at several
  lanes, itself or through a stack of values, as the maximum an index is
  computed from does: it merges with no other, and lane by lane it computed the
  vector again beside its readers. Integer lanes that differ by constants
  alone, as an unrolled loop's places do, are computed apart still: they
  simplify where they meet (rune's
  `top-k-4-of-4096x32` 259 µs against 501 on one core, mochi, to re-measure on
  fudge). A sum of products sums each run of
  its widest lane axis, the last of them on a tie (`Unrolled.widest`:
  the sum is rebuilt over its source with that axis last, its running sums
  held in that order and permuted back once summed), with the axes of one
  lane after it, as one vector: each unrolled lane's products of a run are
  one vector of the run's lanes, in their order, the operation on its
  operands' slices, through elementwise operations, views (reshapes,
  broadcasts, permutations, shrinks; `Indexing.apply_movement_op` moves each
  lane's index) of one whose lanes in the run are distinct elements of it,
  as the operation on its sources viewed alike, decided once for the view
  (a conversion that a product's rows share converts each run in the run's
  order, its loads' order where its value is stored along the run, where
  lanes a broadcast repeats along the run read it computed whole), and, in
  a run of at least 4 lanes, bitcasts that keep the lane count (as an MXFP4 code's
  decode), unless the run is narrower than a vector register
  (`Unrolled.register_lanes`: 8 float32 lanes on AVX2, 4 on SSE or NEON)
  and the bitcast's lanes fill whole registers of its type
  (`Unrolled.in_runs`), when it is computed whole and each run takes its
  lanes of it (fitted to the GGUF layout's MXFP4 product, 4 rows at a time, which
  in runs takes 1.15 times as long on a Core Ultra 5 235 in machine code and 1.50
  in C; kaun's Q6_K product would take 0.86 and 0.92 in runs); in a run
  of at least 4 lanes any other node's slice is then the stack of its
  lanes, and each
  multiply-add adds one into the run's running
  sums, which an accumulator holds as vectors; each lane keeps its terms,
  their order and their roundings. A sum that reads lanes of a vector product
  apart fuses each lane into its running sum, and computes its first lane,
  which it adds to nothing, as a product of scalars, so no vector product is
  left; a selection by constant conditions picks each lane. Any number of lanes up to 64 is one
  vector, which LLVM computes in the next power of two. Stacks that each take
  lane k of the same rows, c distinct vectors of u lanes (c and u powers of
  two, c > 2), two or more of them, are the columns of the matrix the rows
  hold and are computed together by an in-register transpose
  (`Vectors.transposes`): in pieces of 16 bytes (p lanes), each
  piece's rows concatenated by blocks of p, a pair of pieces as one shuffle of
  their two rows, then log2 (min c p) stages of zips
  within blocks of p lanes, every step a stack of lanes of two vectors; of fewer
  rows than p, each vector ends with p / c columns, one after another. A stack may
  hold several columns, one after another, as the 64 lanes of 4 unrolled terms
  by 16 outputs: the columns are then concatenated two vectors at a time.

  Clang writes the vectors as `ext_vector_type` values: a conversion is
  `__builtin_convertvector`, square roots, truncations and multiply-adds are
  `__builtin_elementwise_*` (where Clang has no `__builtin_elementwise_sqrt`
  or `__builtin_elementwise_fma`, before 18 and 17, the kernel names in their
  place overloads for its vector types that compute each lane with the scalar
  builtin, `Cstyle.lane_builtins`), a scalar operand of a builtin or a
  selection is splat, a stack of lanes of one or two vectors of one type is
  `__builtin_shufflevector` cast to its type (put together lane by lane, LLVM
  folds a shuffle of shuffles back into a gather from every vector they read),
  and a vector of booleans is a mask of -1 and 0 lanes as wide as the
  values it compares, converted to the width of the masks or values it meets;
  a lane of a mask is read as a `_Bool`, and a mask of one-byte lanes as
  signed chars. A cast of a stack of weak constants commits them at the
  cast's type, as each lane would be alone (`uop/weak.py` `pm_commit_weak`).
  Which lanes a host kernel takes is D188's.
- **Reason:** (d): RFC 0025's special functions on the host. Lanes as scalars
  made Clang compile each lane's copy of the body, in a time that grows faster
  than the copies (float64 `log_betainc`'s gradient in `a` took 174 s), and
  kept its loop vectorizer off; as vectors each lane computes the scalar
  kernel's bits, and on fudge every lane apart makes rune's
  `Jit/sin-float32-64K` 806 us against 82 us and the compile bench's
  `trig/sin-nested-8` 1.98 s against 0.74 s. A load filling each lane that
  reads it: nx.quant's MXFP4 decode stays a vector without branches, and on
  fudge kaun's `Quant/host/mxfp4-product-1-token` takes 0.91 ms against 5.03
  ms with a load filling one lane; lanes that other sources fill alike stay
  apart, since Q6_K's scale converted in each of its 16 lanes made the dense
  x86 kernel 33% slower on kimchi. A matmul's upcast products
  (`clang_matmul_upcasted*`) compute their first lane as scalars: as one
  vector, a conv kernel's 9 lanes made the conv rows' linearize stage 19%
  slower for the same instructions. Up to 64 lanes as one vector: jera's
  compiled Milstein march over 3 elements compiled in 57 s lane by lane, 14 s
  as one vector. A broadcast or permutation as a shuffle: rune's map of 3
  lanes whose lanes stop apart, with each float8 operation computed in float32
  (`maps › compiled, lanes stop apart at every dtype`), went lane by lane; the
  compile bench's `lanes/held-fp8-36` takes 3.2-7.2 s against 0.49-1.04 s.
  Committing a stack of weak constants, (e): committed apart, it took the
  narrowest type that holds them, and a complex128 signalling NaN became a
  conversion of floats, which quiets it. The cost: GGUF's q8_0, q4_k and q6_k
  host products become vectors read back lane by lane, with no range apart on
  fudge (kaun's `Quant/host/q8_0-product-1-token` 2.6-3.9 ms against 1.8-3.1
  ms unpinned), against the 2-7 s of Clang per kernel at each first call that
  lane by lane cost. A sum of products' lanes as vectors: on fudge's Clang
  19.1.7, which compiles without the straight-line vectorizer (D167), a
  3328 x 440 x 1792 float32 product ran scalar multiply-adds, 11.8 and 17.5
  GFLOP/s on one P-core with its matrix [in; out] and [out; in]; as vectors
  97.2 and 62.0, the instructions that vectorizer gives (locked, min of 5).
  The transpose: written lane by lane, Clang builds each column of the
  matrix [out; in] with a broadcast and a blend per lane, and folds a
  network written as vector literals back into that gather; the network of
  `__builtin_shufflevector`s takes its 8 x 8 x 4 tile (D188) from 88.0 to
  136.4 GFLOP/s (locked, min of 5), and in 16-byte pieces a float64 one from
  22.3 to 16.2 cycles a step (llvm-mca). A view of an elementwise operation
  sliced through it: a host product of bfloat16 operands widened to float32
  (`r_4_16_16_4_64_4`, 16 by 256 by 256) converted its matrix's 64 lanes of
  a step whole, in the order of its columns then its unrolled rows, gathered
  from 64 scalar loads, and took each run of 16 apart again with a shuffle;
  sliced, it converts each run of 16 in its loads' order, the matrix stored
  along the run, and a step of two such products through `tanh` takes 0.97 M
  instructions a call against 2.54 M (0.62 M over float32 operands,
  callgrind on fudge), with the same bits. Decided once: a bitcast that every
  row shares, sliced by runs since its 12 lanes leave a register part empty,
  judged again over the rows' 48 broadcast lanes, which fill registers, was
  computed whole and lane by lane, 12 scalar bitcasts and 32 scalar
  multiply-adds where the run's vectors take 8. tinygrad computes every lane
  apart, where lane order never arises.
- **Rejected:** a power of two of lanes per vector, made for Clang 18.1.3's
  crash on rune's uint4 sort (D167), which was not from its vector and gains
  no speed; an odd number as vectors of powers of two and its last lane apart,
  which made eight_schools' kernel `E_8_5_2` take Clang 8.9 s against 0.2 s;
  `#pragma clang loop vectorize(disable)`, which changes nothing on
  vector kernels; `-fno-vectorize` on scalar kernels and 16-byte registers,
  which trade replay for compile time (D167 takes `-fno-vectorize` for a
  source of more than 400 000 bytes).
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** the Cstyle suite's `render › writes each recorded kernel as its golden states ›
  clang_vector_*`, and `clang › on the host › every kernel the interpreter
  runs writes what it computes, whole, cut into pieces and for Windows`; the Codegen suite's `vectors in programs › a host program
  computes on vectors of its lanes` (every host case), `› an address that folds
  a host vector's lanes computes none apart`, `› nor does one of four places
  that are chosen and stored`, `› a gate on the distance of two unrolled places
  is computed ahead`, `› a gate on the distance of two places' bits computes none
  apart`, `› a host selection by
  stored masks computes no lane apart`, `› a host program of 6
  lanes computes one vector`, `› a host program of 48 lanes computes one
  vector`, `› a host program of 24 lanes computes one vector`, `› a host
  program of n lanes computes one vector`, `› a host program of 128 lanes
  computes vectors of 64`, `› a host program of 80 lanes computes vectors of
  64 and 16`, `› a host program of 65 lanes computes vectors of 33 and 32`, `›
  host operations of any lanes` (each of its four laws), `› a host selection by
  a broadcast of computed lanes computes no lane apart` and `› a host sum of a
  product's unrolled lanes multiplies vectors of its output lanes` (every
  case), `› a host sum whose last lane axis holds one lane multiplies vectors
  of the axis before it`, `› a host sum whose widest lane axis is not its last
  multiplies vectors of the widest`, `› a host sum of products converts a
  conversion its rows share one run at a time`, `› a host sum of products
  keeps a bitcast its rows share on vectors in runs narrower than a
  register`, `› a host sum of products reads a run of its range's values
  through views of their lanes`, `› a host product of operands stored along its
  sum gathers its vectors by a transpose of two-vector shuffles` (every case),
  `› a host vector of several columns is gathered by a transpose of two-vector
  shuffles` (every case),
  `› a host selection by a comparison of integers takes each lane's arm` (every
  table and case), `› a weak constant stored into four lanes of half on the
  host converts them` and `multiply-adds` (every test);
  `Tolk.Uop_weak › pm_commit_weak › a cast of a stack of weak constants
  commits each at the cast's type`; rune's `Lower › padded
  loads give eager's bits` (a complex128 signalling NaN fill); rune's `rune jit
  › Numerics › a uint4 sort along the last axis of every other row and
  column, flipped, gives eager's codes` and `› nx.quant's decodes compile`;
  rune's compile bench: `shaped-4k-3-lanes` and `lanes/held-fp8-36`; the bench
  row `host/select_mask/heuristic`. On rune, for views: missing. The Codegen
  suite's `under a Clang without elementwise builtins` (every case), whose
  kernels compile through the overloads.

## D146. The runtime is rig: no command queues, batches or host batches

- **tinygrad:** `codegen/hcq2.py` (`sched_batches`, the queue encoders it
  calls through `Compiled.pm_encode`, the host programs that submit them and
  the staging copies of `stage_copy`); `runtime/ops_*.py` (`pm_encode` and the
  queues); `codegen/compile.py` `compile_linear` (which ends in
  `hcq_compile`); `engine/realize.py` `link_linear` and `run_linear`;
  `runtime/ops_cuda.py` `CUDADevice.function`.
- **tolk:** `Compile.compile_linear`; `Tolk_engine.link`, `Tolk_engine.run`
  and `Tolk_engine.time`; `test/gen/engine/jit.py`, which stops tinygrad's
  `compile_linear` before it builds queues.
- **Differs:** `compile_linear` ends once the kernels are compiled: it batches
  no call, encodes no queue, makes no host program, splits no call into lanes
  and stages no copy. `Tolk_engine.link` turns the compiled calls into a
  program of rig (`Rig_program`):
  - a kernel is a launch on each lane's device, a host program's on its host,
    its parameters laid out as `hcq2.py`'s `layout_args` lays them out;
  - a copy is a copy part of a device that copies between its two sides, or
    else a move, a queued copy of rig's (`Rig.Buffer.submit_copy`);
  - a range or a back edge is a loop;
  - consecutive calls of one device are one submission.

  rig's drivers encode each vendor's queues, order the work across queues and
  devices by the memory it uses, stage what no device copies directly, and
  time the submissions where the driver can. A host program's entry is rig's
  (D28). Storage the schedule makes is the program's, or an input each run
  makes where it is linked per run (D173), and storage a caller binds is an
  input of each run. Each linked program loads its own images
  (`Rig.Image.load`), each call's binary again, so each image's module
  variables are its own and a program shares an image among its own launches
  alone; tinygrad loads a binary once per device and process.
- **Reason:** (c). rig owns each GPU's queues: two runtimes cannot share a
  GPU, and memory belongs to the runtime that made it. Sharing a binary without
  module variables across programs would save 1-1.5 ms of a 70 ms gpt-oss-20b
  first call on CUDA, 2.5 ms of 60 ms on NV, and 3.3-4.2 ms (1-4%) of its
  prefill and first step on an R9700, against a driver function and an image
  table (about 80 lines).
- **Pinned by:** the Tolk_engine suite: `link and run › each recorded program writes
  what its tensors compute`, `GPUs`
  (each recorded program, loop and refusal on Metal, CUDA, NV and AMD where
  the machine has one), `lanes and words` and `runs`; the jit goldens
  (`test/engine/jit/*_lowered.golden`), which `gen/engine/jit.py` makes
  without batches.

## D147. The x86 and arm64 hosts hold bfloat16 as its bits

- **tinygrad:** `renderer/cstyle.py` `ClangRenderer.type_map`, which keeps
  `CStyleLanguage.type_map`'s `__bf16` on every machine.
- **tolk:** `Cstyle.clang` (on x86 and arm64, bfloat16 as `unsigned short`
  and its constants as bits with `pm_bf16_ushort_const`).
- **Differs:** on x86 and arm64, a bfloat16 value, pointer or vector is
  written as `unsigned short`, and a bfloat16 constant as its bits, as OpenCL
  writes them (`renderer/cstyle.py` `OpenCLRenderer.type_map`,
  `OpenCLRenderer.string_rewrite`). The kernel's graph is tinygrad's; only its
  C types change. Every bfloat16 operation already computes in float32
  through `create_non_native_float_pats` and `pm_manual_bf16_cast`, so a
  bfloat16 value is only loaded, stored, selected and bitcast, which act on
  its bits. On arm64 a bfloat16 is no longer among the types whose compared
  constants are hidden from the backend: none is compared.
- **Reason:** (b). LLVM's x86 backend without AVX512-BF16 aborts on a
  selection between bfloat16 vectors ("Cannot select: v8bf16 =
  X86ISD::BLENDV") and truncates a gated load's merge, or a bitcast of stacked
  lanes, with compiler-rt's `__truncsfbf2`, which rig's host linker finds in no
  library of the process. rune compiles bfloat16 selections and loads on the
  host in `rune jit › Numerics ›` `a selection of a minimum against its
  constant is exact`, `a selection of a value and a zero is exact`, `a
  segmented contraction gives eager's values` and `experts applied give
  eager's values` (`Nx_quant.apply_experts`), each with bfloat16 among its
  dtypes. LLVM 18's arm64 backend, for `generic` and every processor
  (18.1.3 on GitHub's ubuntu-24.04-arm, 18.1.8 for `neoverse-n2`, `apple-m1`
  and `apple-m2`), selects no `fneg` or `fabs` of a bfloat16, scalar, of
  lanes or of SVE lanes, which LLVM folds from a flip or a clear of its sign
  bit ("Cannot select: bf16 = fneg"), and cannot split a bitcast of two
  stacked bfloat16 lanes ("Do not know how to split the result of this
  operator!", or "this operator's operand"). rune's `Rune.iterate`,
  `Rune.scan`, `jvp`, `jit` and `vmap` suites, `Lower_index › gathers and
  scatters` and `Lower_reduce › scans › float running sums and products hold
  their bound` failed so at bfloat16 on GitHub's arm64 runner, and
  `Lower_index`'s and `Lower_reduce`'s fail so under Clang 18.1.8 on an
  arm64 Mac; with bfloat16 held as bits each passes under it. LLVM
  19.1.7 and 21.1.8 compile the flipped and cleared sign bits, writing `eor`
  for a flip.
- **Pinned by:** the `Codegen` suite's `a selection between bfloat16 vectors
  takes each lane's arm` and `a gated bfloat16 load takes its alternative
  where its gate is false`, which run on the host and fail on x86 without
  AVX512-BF16 under `__bf16`; `Tolk.Compiler_cpu › arm64 › a sign bit of
  bfloat16s compiles for`, which fails under Clang 18 with `__bf16`.
  The x86 Clang goldens of bfloat16 kernels (`clang_*_bf16`).
  On rune: the tests above, on an x86 host without AVX512-BF16 and on arm64
  under Clang 18.

## D148. A selection keeps its guard of a conversion

- **tinygrad:** `uop/symbolic.py` `fold_where_closure` (assumes a selection's
  condition true in its true branch and false in the other, unless an `INDEX`
  is involved).
- **tolk:** `Shape.guards_partial` and `Shape.fold_where_closure`.
- **Differs:** the condition is not assumed in the branches where it reaches
  the operand of a conversion of a float to an integer in one of them:
  `where c (cast (where c q 0)) f` stays. A guard of an integer divisor,
  `where c (x // where c d 1) 0`, folds as tinygrad folds it: code generation
  guards a divisor whose bounds reach 0 after the last pass that folds so.
- **Reason:** (b). C leaves a conversion of an out-of-range float undefined,
  and Clang's vector selections keep the undefined lane, which LLVM folds into
  any value. rune guards the quadrant of a sine's reduction this way; without
  the guard the compiled sine of `[0; inf]` on x86 read `0x1.c9e8dep+97` for
  `sin 0`.
- **Pinned by:** the Shape suite's `symbolic › selections › the condition is
  not assumed in the branches`. On rune: missing.

## D150. The folder's sine, logarithm and powers are correctly rounded

- **tinygrad:** `uop/ops.py` `python_alu`'s `SIN` (`math.sin`), `LOG2`
  (`math.log2`), `EXP2` (`safe_exp2`'s `2 ** x`) and `POW` (`safe_pow`'s
  `pow`): the C library's; `uop/symbolic.py` `symbolic_simple` (`c ** x` as
  `exp2 (x * math.log2 c)`).
- **tolk:** `Ops.sine`, `Ops.py_log2`, `Ops.py_exp2` and `Ops.py_pow`, which
  `python_alu` calls, and the `c ** x` rule of `Shape.symbolic_simple`, which
  takes `log2 c` from `Ops.exec_alu`; `test/gen/generate.py`, whose child
  computes these folds correctly rounded with mpmath.
- **Differs:** `exec_alu` computes each on integers and rounds once, correctly
  rounded on every host. A sine's argument is reduced exactly by pi/2, held to
  1200 bits, and the sine or cosine of the remainder is summed in fixed point
  to 192 bits. A logarithm, a power of two and a power are summed in fixed
  point (`atanh` and `exp` series) with a bound on their error, at 64 bits,
  then 128, 256, ..., until both ends of the bound round to one double; a
  power of two `2^(e y)` and a power that a double or a midpoint between two
  can equal are computed exactly. A NaN operand of the sine gives `Dtype.nan`.
- **Reason:** for the sine, (b). rune's `sin` and `cos` are `SIN` nodes
  (rune's `Lower_real.sin`), which fold through `exec_alu`, and a fold must
  not depend on the host: on Windows `sin 1e300` folded to `0.979`, of the
  wrong sign. For the logarithm and the powers, (e): a C library's value one
  unit off is the wrong value, and differs between hosts (glibc 2.41's `log2
  0.86`, `2^-0.338`, `5.4 ** 0.8`).
- **Pinned by:** `Tolk.Ops › exec_alu › computes each operation as
  exec_alu_values.golden states › exec_alu_values.golden`, compared
  exactly: its `SIN` rows (`1e300`, `3.4e38`, pi, floats near multiples of pi
  and floats glibc misrounds) and its float64 `LOG2`, `EXP2` and `POW` rows
  (operands glibc misrounds, logarithms near 1, of subnormals and past the
  greatest double, powers of two that round to a subnormal or to 0, exponents
  near `2^60`, exact powers, one halfway between two doubles:
  `68718952449 ** 1.5`, `262143^3`); `Tolk.Symbolic › sym › makes each
  recorded simplification, within its recorded bounds › tests.golden`, row
  `class=TestWeakConstFolding test=test_float_unaries`, which folds
  `sin 4.0`; and
  `Tolk.Shape › symbolic_simple › powers › c ** x for an integer x reads x
  as a float, and log2 c correctly rounded`, row `0.86 ** x`.

## D151. An x86 kernel declares that it uses 512-bit vectors

- **tinygrad:** `renderer/cstyle.py` `kernel_typedef` (`void`) and
  `ClangRenderer.__init__`.
- **tolk:** `Cstyle.clang` (on x86, `kernel_typedef` is
  `__attribute__((min_vector_width(512))) void`).
- **Differs:** on x86, every kernel is marked as a function that uses 512-bit
  vectors, so on a processor with AVX-512 512-bit types are legal even where
  it prefers 256-bit vectors. A kernel whose vectors are no wider than 256
  bits compiles to the same instructions, and without AVX-512 the mark
  changes nothing.
- **Reason:** (b). The renderer writes vectors wider than 256 bits (D141), and
  Clang 18 segfaults splitting a negation, absolute value or copysign of more
  than 16 halves for an AVX-512 processor that prefers 256-bit vectors.
  `Rune.jit` writes float16 `Nx.neg` and `Nx.abs` on the bits, the sign bit
  flipped or cleared (`Lower_bits.negated`, `Lower_bits.magnitude`), and LLVM
  folds both back into a negation and an absolute value of halves: on fudge
  the kernel `E_2_16_2` that `Rune.jit` compiles for either over 64 halves,
  vectors of 32, crashes Ubuntu 24.04's Clang 18.1.3 and LLVM's 18.1.8 in X86
  instruction selection for `skylake-avx512`, `icelake-server` and
  `sapphirerapids` without the mark, and compiles with it. Clang 17 and
  Clang 19 and later compile them without the mark. LLVM folds every other
  rendering of the negation back into the same one. tinygrad computes each
  lane apart and writes no such vector.
- **Pinned by:** `Tolk.Compiler_cpu › AVX-512 › a kernel over more than 16
  halves compiles for`, which renders `half_neg`, `half_abs`,
  `half_copysign` and `half_min` (32 lanes each), and `› a sign bit of more
  than 16 halves compiles for`, which renders 32 halves' sign bit
  flipped and cleared as rune writes them, both for `skylake-avx512`,
  `icelake-server` and `sapphirerapids`, and failing under `CC` naming Clang
  18 without the mark; the x86 Clang goldens, whose kernels carry it. On rune:
  missing.

## D152. The disk cache holds at most CACHESIZE bytes

- **tinygrad:** `helpers.py` `diskcache_get`, `diskcache_put`: nothing removes
  a row but `diskcache_clear`, which no code of tinygrad calls.
- **tolk:** `Helpers.Diskcache.mark`, `Helpers.Diskcache.size_file`,
  `Helpers.Diskcache.count`, `Helpers.Diskcache.trim`,
  `Helpers.Diskcache.make_room` and `Helpers.Diskcache.put`; `Setting.cachesize`
  (5 GiB by default, `0` for no bound).
- **Differs:**
  - A put that would take the cache's files past `CACHESIZE` bytes first
    removes entries of every table and version, least recently used by file
    time first, until they would hold four fifths of it with its entry; it
    removes them before it writes, so that on a full disk the write finds
    their space. A put of an entry larger than the bound
    writes nothing. It also removes the writes killed processes left, last written an hour
    or more before, the age at which ccache removes its temporary files, so
    another process's write in progress stays.
  - A hit sets its entry's time through a descriptor shared for deletion
    (`lib/helpers_stubs.c`, `futimens` or `SetFileTime`), and on Windows a put
    renames with POSIX semantics (`tolk_rename`), so a put over an entry a
    read or a mark holds still wins.
  - Processes count each other's puts in the length of one file, to which
    each put appends a byte per KiB.
  - A put leaves the entries it cannot remove (on Windows, one another program
    holds open without sharing deletion) and the tables' directories.
- **Reason:** (b). Entries are keyed by the digest of tolk's sources (D63), so
  each change leaves the previous build's unread, about 0.6 GB for the tests
  of tolk and rune; the shared cache reached 96 GB on one machine, and a full
  disk fails the put of a compiled binary (`Renderer.Compiler.compile_cached`)
  and so the compile.
- **Pinned by:** `Tolk.Helpers › Diskcache › the files of the cache never
  hold more than cachesize`, `› a put past cachesize removes entries used
  least recently first`, `› a put past cachesize removes the writes a killed
  process left`, `› a put past cachesize keeps another process's write in
  progress`, `› a put that cannot write removes entries past cachesize
  first`, `› a put that cannot count the cache's size stores its entry`, `› a
  put past cachesize leaves the entries it cannot remove`, `› a put past
  cachesize keeps the files that are not entries`, `› a put replaces an entry
  that a read holds open`, `› processes putting in turn
  keep the cache within cachesize`, `› a cachesize of 0 keeps every entry` and
  `› a put under a negative cachesize raises Invalid_argument`;
  `Tolk.Helpers › Diskcache › behaves as a table of entries on two domains,
  whatever the order of the calls`.

## D154. A maximum over a range whose size may be 0 is its identity

- **tinygrad:** `uop/symbolic.py` `reduce_mul_chain` (an integer maximum of a
  product times the factor that ignores its ranges).
- **tolk:** `Symbolic.reduce_mul_chain`.
- **Differs:** an integer maximum of a product by a factor that ignores its
  ranges, over a range whose size may be 0, is its identity there, where
  tinygrad's identity times the factor wraps.
- **Reason:** (c). `Tolk_engine.run` binds a variable to any value of its
  range, its lower bound included, so a size of 0 is a binding the schedule
  must compute; with concrete shapes `Prepare` folds an empty value first.
- **Pinned by:** `Tolk.Codegen › reductions over a variable size`, which runs
  sums and maxima over sizes of at most 1 and 3 on the host at every size, an
  int32 maximum of `2 k` among them.

## D157. A C-style value read once is written into its reader only while its text is short and shallow

- **tinygrad:** `renderer/cstyle.py` `_render` (a value read once is written
  into its reader, `r[u] = l`).
- **tolk:** `Cstyle.max_nesting`, `Cstyle.nesting`, `Cstyle.max_inlined`, and
  `inlined` in `Cstyle.render_uops`, with its call there.
- **Differs:** a value read once is declared as a local variable when its
  expression nests more than 64 brackets, counting `(`, `[` and `{`, or is
  longer than 4096 characters. Two exceptions stay written at any length, as
  in tinygrad: a call of code written into its reader (`Ops.call ~inline`), at
  any depth too, and an address (an index, a shrink, a buffer passed by
  address, a pointer cast), whose brackets the nesting limit bounds. No golden
  changes.
- **Reason:** nesting, (b). Clang and Metal reject a statement past 256
  bracket levels (Clang's `BracketDepth`; HIP's comgr limit is unverified on
  hardware), and rune's float64 `fmod` (rune's `Lower_real.fmod`) nests about
  374: rune's `Lower_arith › exact kinds of two and three operands give eager's
  bits` (float64) and `Lower_real › exact › mod` failed on the
  host. Length, (d): compile time,
  since each reader copies and scans its operand's text; on fudge a host sum
  of 25,000 loads rendered in 15.5 s unbounded against 0.34 s bounded. The
  bound costs against holding long texts aside and writing them out once,
  with 120 more lines of code: `chains/render-sum`'s 8,000 loads allocate 48%
  more words (21.5 M against 14.5 M), and a cold first call of rune's
  `special/betaincinv-grad-f64` 196.7 M words against 195.8 M. No raven
  consumer builds a chain of inline calls.
- **Pinned by:** nesting, the Cstyle suite: `render › a chain of any length
  nests a bounded number of brackets`, which renders chains of 1 to 300 steps
  with each renderer, and `render › the host computes a chain too deep for one
  expression`. Length, tolk's bench `chains/render-sum`, on fudge, and the
  Cstyle suite's `render › a sum of any length writes statements of bounded
  length` and `render › the host adds a sum too long for one expression in
  order`.

## D159. A captured schedule tells the settings it compiles under

- **tinygrad:** `engine/jit.py` `_TinyJit.__call__` (reads `JITBEAM`, or else
  `BEAM`, and passes the width to `compile_linear`, binding no setting);
  `codegen/opt/search.py` `beam_search`, whose cache keys on no setting.
- **tolk:** `Jit.width`, `Jit.bindings`, `Jit.shaping`, and `Jit.jit_lower`,
  which compiles under `bindings`; `Setting.shaping_under`.
- **Differs:** `jit_lower ~beam` compiles with `BEAM` at its width and
  `JITBEAM`, read by then, unset, so the caches of what it compiles, which key
  on `Setting.shaping`, key on the width alone. `Jit.shaping ~beam` is
  `Setting.shaping` under those bindings, read without binding them
  (`Setting.shaping_under`): two lowerings whose `shaping` is equal compile
  alike, whatever `BEAM` and `JITBEAM` were. tinygrad has no such value.
- **Reason:** (b). rune's `Rune.jit ~beam` (rune's `Compile.shaping`) keys a
  compiled function's variants on the settings that shape its programs; with
  an explicit width, neither `BEAM` nor `JITBEAM` shapes them, and rune read
  the lowering's rule by repeating it.
- **Pinned by:** the `Jit JITBEAM` suite (`test/engine/jit`): `JITBEAM unset ›
  a width given and BEAM's alike compile alike` and `JITBEAM=3 › a width given
  and JITBEAM's alike compile alike`; and the `Tolk.Setting` suite:
  `shaping_under › is shaping in the context of its bindings` and `› binds
  nothing`.

## D160. A read no order keeps reads a copy of its state

- **tinygrad:** `codegen/__init__.py` `create_schedule` (a write-after-read
  edge to every other kernel writing over a state it reads; raises "cycle
  detected in assign graph", and "sibling AFTERs detected in assign graph"
  for two AFTERs over the state each names first);
  `test/runtime/test_assign.py::
  TestAssignOrdering::test_war_reader_already_depends_on_write` states the
  raise. A call given one buffer at two arguments, writing one, is ordered
  against no other kernel and races with itself.
- **tolk:** `Schedule.relation`, `Schedule.cuts`, `Schedule.copy_call`,
  `Schedule.copy_before_overwrites` and `Schedule.aliases`;
  `Prepare.sequence`; `Shape.written_params` and `Shape.custom_kernel`.
- **Differs:** one relation orders every kernel of the graph: a call of a
  kernel, of a copy, of a precompiled body or a custom kernel, and a loop of a
  call.
  - A kernel reads the states its arguments name, a join being the state
    under it (D202), and writes the states the Afters that list it are over,
    but for a kernel already on an earlier state of that storage, which orders
    the state and writes nothing over it, as tinygrad's (3bdafaedf).
  - It runs after the kernels that write the states it reads, and after the
    kernels of the write that made the state it writes over, so a reader of a
    state runs after every write under it, as tinygrad orders a state after
    the state under it (413ecebe6). It runs before every
    other kernel of each write over a state it reads (D330), whichever
    elements each touches.
  - Where these orders form a cycle, reads on it read a copy of their whole
    state, which a kernel of its own makes into call-local storage before the
    overwrite, and the schedule is made again with the copy. Kahn's order
    finds the cycle where no kernel is ready, walking back through the kernels
    not run. One step of it is cut, every read that holds its one kernel before
    the next: the step whose states not copied already have the fewest bytes,
    of storage that can be copied first. Where one kernel writes both moments
    of an Adam step and reads the parameters that another overwrites from the
    old moments, the parameters are copied. The walk is greedy,
    since fewest copies is NP-hard. A cycle in the graph made again raises as
    an internal error. A kernel graph whose kernels form no cycle gets no copy;
    grouping stores into one kernel can make one, so the promise is of the
    kernel graph `create_schedule` is given. Swaps, rotations and crossed
    reads compute, with a copy for each cycle. A kernel reading one storage in
    two states takes a parameter for each, and lies on a cycle, so no uncut
    kernel binds one buffer at two parameters.
  - A call given one state at an argument its body writes and at one it does
    not reads, as `memmove` reads its source, a copy made before it at the
    argument it only reads (`Shape.written_params`, at any depth through the
    calls the body makes); in a loop, the copy is made as each trip starts. A
    custom kernel orders after it only the arguments its body writes.
  - A write's prior state is the state before it on its storage's chain
    (`Prepare.sequence`, D473): beside `a = x.after(x.store(1))`,
    `x.after(a.store(2))` writes over `a` (D474). Two writes over one state,
    which no storage holds, and a call whose body does not show its writes given one state twice,
    raise `Invalid_argument` (D474).
  - A partial overwrite of elements a kernel does not read copies too, at a
    kernel and the state's size in storage.
- **Reason:** (e). tinygrad raises on valid graphs (a swap, a stale read
  beside its overwrite) and computes wrong values where it orders silently (a
  call given one buffer twice, the join cases of D202); rune's jit promises
  eager's values, and a program refused on a set without kernels raises. No
  raven suite schedules a cycle; jera's compiled gradient
  of an adaptive solve makes the one copy they reach (`Jera.Ode › march ›
  compiled grad equals eager grad`). The relation costs allocation in every
  schedule: on fudge `matmul/schedule` allocates 738 words against 613 without
  it, and `gpt_oss_decode/schedule` about 13.1 thousand against 11.6.
- **Pinned by:** the `Tolk.Schedule` suite: `create_schedule › a schedule
  copies a state iff its kernels form a cycle` and `create_linear_with_vars ›
  a schedule writes what its tensors compute`; `create_linear_with_vars ›
  writes what a program reading a state across its overwrite computes, with
  the copies it makes`, `› writes over states` and `› calls given one state
  twice`; `create_schedule › kernels that overwrite each other's inputs read
  one copy`, `› of two kernels that overwrite states the other reads, the one
  that reads fewer reads copies`, `› a kernel that waits for the
  overwrite of a state it reads reads it` and the rules beside it, for a copy
  two kernels share, a kernel with two copies, a copy of a state a rebuilt
  kernel writes and the copy's phase; the programs `assign_double_diamond`,
  `read_overwritten_through`, `read_beside_overwrite`, `swap_through_values`, `call_given_one_state_twice`,
  `after_older_write`, `readers_after_older_write` and
  `after_older_and_new_write`, whose recorded schedules and linears and whose
  values (`create_linear_with_vars › writes what each recorded program's
  tensors compute`); the kernel graph of `after_part_of_older_write`, whose schedule
  and linear differ by D182; and the `Tolk.Rangeify` suite's `get_kernel_graph
  › buffer states`.

## D163. An inlined value computes at most 360 nodes again

- **tinygrad:** `codegen/rangeify.py` `count_uses` (stages a value several
  uses or a broadcast read, removable, and drops the stage of a value of no
  axes), `count_buffers` (keeps a stage whose value reads more than three
  buffers or reduces one) and `pm_stage_to_store` (computes any other at every
  position and trip it is read at).
- **tolk:** `Fusion`: `stays_stored`, through `Indexing.extent`, `read_ranges`,
  `share` (the copies a read makes of a stage's value) and `place_reads`
  (the reads of each stage), with `Indexing.digit` (a range read through floor
  divisions and remainders); `collapses`, `selected` and `collapsed` (a sum that
  selects one trip: a read's is asked only where the answer changes a stage's
  decision, those of a value wherever it is weighed), through
  `Simplify.load_collapse`, which `Simplify.pm_load_collapse` applies;
  `on_copies`, `inline_budget`, `weight`, `spelled`, `threefry_work`,
  `transcendental_work`, `does_work` and `cost`; for values of one element,
  `store_broadcast` and `store_shared`, through `stored_once`. `Fusion.is_free`
  and `Rangeify.simplify_read`.
- **Differs:**
  - **The budget.** A stage whose reads make `c` copies of its value stays
    stored when `n * (c - 1) > 360`, where `n` counts the nodes of its value,
    its producers already inlined, that run again at each of its elements: in
    the stage's ranges, or in a loop that a reduction among them closes
    (`Simplify.running_in`). The others stay shared. A node that a reduction of
    the value runs counts at each of its trips, and so does the reduction's own
    operation; a sum computed at one trip runs its body once, and every node
    counts once at least. `c` sums over the stage's reads, so several windowed
    reads of one stage add up. A read makes one copy at each distinct index; in
    a reduction it makes one per trip `w` of the reduction ranges its index runs
    in, those a reduction of the graph closes, at most its trips per element of
    the stage, `t / e`, since a trip that computes no element again computes
    nothing that storing saves. A running sum's windows of `w` count `w`; a sum
    that reads each element once counts 1; a read whose index runs in no
    reduction range, as a broadcast through an expand, a reshape or padding,
    counts 1. Trips in padding count: inlined there, the value's loads are gated
    and its arithmetic runs. `e` and `t` leave out the axes the value does not
    vary along, and take a symbolic size at its largest. Inlined copies compound
    (`k` values each read at two positions are `2^k` copies of the first), and
    tinygrad has the same exponential behaviour and computes a value read in a
    window again at every trip. Since every read counts at least once, the code
    inlining adds is at most the work, 360 nodes. On a device whose points run
    at once, an expansion (D77) whose reads compute each element at most 64
    times counts each read once, whatever its trips: that bound weighs its work,
    and the budget the code its copies at distinct indices add. A stage read at
    one index, each element at most once, is inlined whatever its value is, as
    it adds no work and no copy. What its value reads is counted at that index,
    in the loops that end up computing it: a search's steps, each read twice by
    the next, are one chain in one loop.
  - **What is weighed.** A view of storage, a read whose index computes only
    positions, is inlined at any count, as tinygrad inlines it: stored, it would
    copy storage its readers load in place. Positions are weak integers and
    their comparisons, on no device. An elementwise operation, a reduction or a
    call on a device, a position loaded from storage, or a value of another type
    computes; each is weighed. A value of no device that runs no reduction and
    weighs less than an exponential is computed wherever it is read, as
    tinygrad, which keeps it weak, computes it: a mask of positions, or a
    range's, and so is one element that fills a stage kept whole. A
    `THREEFRY`, which code generation spells out after scheduling, is
    weighed as its spelled form in the nodes and in the work, here and across
    kernels, a transcendental operation (`EXP2`, `LOG2`, `SIN`, `POW`) as D77's
    float32 exponential, and a multiply-add as two: the scheduler keeps them
    whole, and as one node they would hide the most work an inlining copies. The
    other operations code generation spells out later count once: a floor
    division's or remainder's correction, a division by a constant spelled as a
    multiply and a shift, a maximum and a type the target lacks. Each is a small
    constant factor, they differ by target, and the schedule is made without the
    renderer's operations (`get_kernel_graph`'s cores carry its tensor cores and
    whether its points run at once).
  - **Dropped digits.** An output range of constant size that each component of
    the index reading it reads through one chain of floor divisions and
    remainders by positive constants, each dividing the size of what it is
    applied to, in components that read no other range, repeats the value across
    the outputs that differ only in the digits the chains drop: those outputs
    read it at one index. That reuse, the extent of such ranges over the extent
    of the stage axes their components index, divides `t / e`; the codegen
    splits a range at a remainder by a constant dividing it
    (`Simplify.pm_split_ranges`) and shares a quotient's repeats on a tensor
    core's `M` or a streamed operand's reuse, so a tile of those outputs shares
    the value as it shares a broadcast through a range the index does not name,
    which D77 and D106 weigh, D106 this reuse too where the value has other
    reads. A range that another component also reads, or that a sum selecting
    one trip runs in, stays counted; so do a window (`r // 16 + k`), a gather (a
    component reading a buffer), a framed read `(r // L) * h + r % L` and a
    digit sum `(r % m) + (r // m)`, which read a range twice in one component, a
    constant that does not divide its operand (`r // 16` of 50 rows), and a
    range of symbolic size, which is never split. Reduction ranges keep their
    count: the MXFP4 scales' `k // 32` counts 32. Rangeify counts without the
    target, and a target that shares fewer lanes computes the value again more
    often than counted. On a GPU the codegen owes that sharing, and states it:
    D230's bound of `ceil(R / 16)` decodes a value. On the host it shares a
    decode over as many rows as its registers hold (D92).
  - **Selections.** A sum over one range that selects one trip, where an index
    equals the range, counts that range as the ranges its selecting conditions
    read besides it: the kernel computes the value at that index alone
    (`Simplify.load_collapse`), once for each point of those, so a routed row
    decodes only its own expert's weights. A factor over another range inside
    the sum, `where (ids (j) = e) (v (e, d) * y (m)) 0` summed over `e`,
    broadcasts the selected value along `m`, which counts `m` neither; a sum
    with no such condition counts every range it runs in. The test is the
    collapse's own, run on the sum as its kernel holds it: reads of stages whose
    values read no storage are seen as those values, simplified as the cleanups
    simplify them. Counting the work after the substitution follows Mullapudi et
    al. 2016, §4.3.
  - **Across kernels.** A value of no range, whose stage tinygrad drops, is
    computed by each kernel that reads it. Here it is staged in one element and
    read by each where it holds a reduction, whatever its size, and several
    kernels read it (D512), and otherwise where the nodes computed again pass
    360: `(k - 1) n` for the `n` nodes of its value and the `k` kernels that
    read it. One walk, kernels first, decides each value after those that read
    it: a stored one is a kernel of its own, and one that is not is computed in
    its readers' kernels, which count for the values it reads. Among the
    storages a stage's value reads, of which more than three keep it stored, all
    its values of one element count as one, however many they read: the kernel
    loads them once, before its loops. Where a broadcast repeats the value, each
    counts, as work to repeat: GMRES's and BFGS's outer products of a row of two
    terms each (jera's `linear-gmres-convection-256/compiled` 2.27 ms against
    2.52 with the row inlined, mochi, to re-measure on fudge). A reduction of storage that a broadcast reads
    is always stored, so a value that reads it counts one load for it, and a
    matrix less its mean is inlined. A broadcast that reads a value of one
    element that reduces nothing reads that value's sources as often
    (`Fusion.store_broadcast`). Along a long chain of scalars, each read by a
    kernel of its own, the kernels of a value add up, so one is stored once in a
    while and the kernels stop growing. The 360 nodes bound each value alone:
    kernels that read the end of one chain of cheap values each compute the
    whole chain. A weak value is never staged, since it takes its readers'
    widths and has no storage of its own. The walk is linear in the nodes: a
    node's kernels are counted exactly to 361. A value with ranges is computed
    in several kernels only through a range they share; it is left as it is,
    since storing it would hold its extent alive between its kernels (RFC 0005's
    bound).
  - **The bound.** A program of `N` nodes makes kernels of at most `N` nodes
    plus 360 for each stage inlined, those of no range left in several kernels
    included; nodes with ranges that several kernels share, which
    no rule bounds, aside. D77 and D106 weigh the other recomputation inlining
    makes, across ranges a read's index does not run in, so they stay separate
    rules.
  - **Counting.** The reads of each stage are counted once, on the graph the
    decisions start from: a read that inlining another stage makes is not
    counted.
- **Reason:** (d). rune's compiled `Nx.associative_scan`, whose prefix circuit
  reads each level at two or three positions: jera's `scan/tridiagonal-100`
  compiles cold in 1.25 CPU-s and 34.4 M words against 2.08 s and 100.3 M with
  no budget. norn's nested sampling, a running sum over 100 × 1213 negated logs
  of uniform draws, took 0.87 s a call inlined against 0.18 s stored; running
  sums of `2x` in windows of 400, before D194, took 0.59 ms stored against 1.24
  ms inlined, and in windows of 16 `2x` is inlined. 360 is placed by the former
  `GptOss/decode-step-Q8_0-cache-1024` (random weights), whose MXFP4 block
  scale, 341 nodes past the first copy, runs 1.011 times as long stored as
  inlined, apart (so the bound is at least 341), while jera's
  `root-newton-kepler-1k/compiled`, 371 nodes, overlaps in one round of high
  load, so it does not decide, and its median asks for a bound under 371. A
  sum's terms weighed once, whatever its trips, let norn's nested sampling
  (`nested/gaussian5/400`) add the 12 totals of a running sum's blocks of 16
  again from their terms at each of 199 places: 110 nodes by that count and
  1,430 by its trips, some 40,000 divisions for 199. Stored, the sum takes 3.0
  us against 31.5 in tolk's x86-64 instructions, and 1.4 against 14.9 by Clang
  (one core of mochi). On a GPU, where storing costs a launch, no row tells what
  it takes: the count by trips changes no kernel of the 156 CUDA rows of the
  benches, and AMD's weren't run. tinygrad, which has no budget, computes them
  so. A `THREEFRY` weighed as one node let rune's log-sum-exp of every second
  column of a 256 by 256 normal draw compute the draw in each of the sum's
  kernels in place of storing it once. Dropped digits: counted as copies, they
  stored every decoded weight a quantised product of many rows reads, and the
  former `GptOss/prefill-512` (random weights) took 1.18-1.19 s against
  0.44-0.45 s. The count is the same on CUDA and AMD; inlined bfloat16 rows run
  slower on nonnormal's R9700 under the heuristic's kernels (64 rows 8.2-8.8 ms
  against 5.0-5.1 stored), where a search over tolk's optimisations finds the
  inlined kernels faster on both, so the count stands and the codegen owes its
  sharing (D230); float32 rows, which no core takes on CUDA, streamed (D230)
  take 4.98-6.68 ms at 64 rows, under the stored decode's 9.6; D230 takes the
  bfloat16 products of an MoE layer at 512 tokens to the tensor cores (4.66-4.68
  ms a layer). Values of no device: a one-hot gather's `arange`, stored, leaves
  the sum comparing a load with its range, which no kernel computes at one trip,
  and `Nx_quant.apply_experts` of gpt-oss-20b's gate and up projection at 512
  tokens on fudge took 1.49 s, against 26.4-27.6 ms. Across kernels, (d) too:
  ymir's `aperture-104/compiled-grad` computes a value of no range of about
  3,000 nodes in 18 kernels; stored where its copies pass the budget, its cold
  first call takes 22.7-25.9 CPU-s against 31.8-36.9 s, with the same bits; a
  chain of scalars each read by a kernel of its own, as rune's chain of outputs
  reads it, was quadratic in its length and is linear. A value of one element
  counted with all it reads kept the rows jera's delayed equations gather from
  their history stored, 500 doubles a stage to copy, where each reads one index:
  `ode-delay-tsit5-100-logistic/compiled` takes 39 µs against 46.5 (mochi, to
  re-measure on fudge). The row's wall-clock baseline is pending the scheduled
  re-record. An expansion's reads counted once: D77's reason.
- **Pinned by:** the Rangeify suite's `threefry_work`, and `copies of a stage a
  reduction reads › a draw read at the indices its weight allows is inlined` and
  `› a draw read at one index more is stored`; its `a matrix less its mean is
  computed where each element is read`, `so is one less a value of one element
  that reads its sum`, `a search's steps run as one kernel`, `a value of one
  element counts as one
  of the storages a stage reads` and `a row that an outer product repeats
  counts each of its values of one element`; rune's `rows › a row gathered along the first
  axis keeps its kernels`; the Rangeify suite's kernel goldens and their
  `.tolk`s: across kernels, `scalar_read_by_two` and `scalar_chain` (computed in
  each) and `long_scalar_read_by_two` (stored); `read_at_offsets` (stored),
  `windowed_chain` (stored), `windowed_pair` (stored), `windowed_scaled`
  (inlined), `windowed_scaled_long` (inlined into its windows of 16),
  `read_by_two` (inlined), `long_read_by_two` (stored), `routed_product_2`
  (inlined), `routed_product_64` (stored) and `routed_product_wide` (the
  gather's positions inlined), `selected_scaled_kernels.tolk` (stored by D106,
  which an enclosing sum's outputs decide), `blocked_product_16` (read at `r //
  16`, inlined) and `dense_decoded_64` (read at `r % 4`, inlined), `tiled_chain`
  (inlined) and `padded_pair` (inlined); the `copies of a stage a store reads`
  group: `a value of 1200 nodes read at one index is inlined`, `› a value of 600
  nodes outside its ranges read twice is inlined`, `› reads of a stage sharing a
  range are not the other's` and `› levels each read twice make kernels that
  stop growing with depth`; the `copies of a stage a reduction reads` group: `a
  value of 1200 nodes reduced once an element is inlined`, `› a cheap value
  reduced in windows is inlined`, `› a value of no storage reduced in windows
  past the budget is stored`, `› a sum of positions reduced in windows counts
  its trips`, `› a sum that selects one term counts one trip`, `› two windowed
  reads of a stage add up`, `› a value of symbolic size counts at its largest`,
  `› a value reduced in windows counts no axis it does not vary along`, `› a
  read counts at most the trips of its reductions`, `› a value reduced through
  padding counts the padding's trips`, `› a value inlined into a windowed stage
  counts in its copies`, `› a value broadcast through a reshape is inlined`, `›
  a value read through padding is inlined`, `› a view of storage read past the
  budget is inlined`, `› a gather at loaded positions read past the budget is
  stored` and `› a mask of positions is computed at each of 200 reads`; the
  Launch suite's
  `create_linear_with_vars › launches › on the host, the stores of one state
  write each piece's values` and `GPUs › CUDA › the stores of one state write
  each piece's values`, up to 101 stores on the host and 512 on each GPU; `an
  inlinable stage › is stored when its copies beyond the first pass 360 nodes`,
  over values read once, twice, in windows and by routed rows, its examples read
  twice and in windows of 16 either side of the budget; the `dropped digits`
  group: `a dropped digit's reuse is no copy` (every case), `› outputs of a
  symbolic size stay counted at their largest`, `› a read of merged outputs
  decides as one of them split` and `› a digit a selection runs in stays
  counted`; `selections › a read a sum selects decides as one at the selected
  index`;  `expansions where points run at once › an expansion read at indices
  past the budget stays stored`, `› … within the budget is inlined`, `› an
  expansion reduced in windows past the budget is inlined` and `› on the host,
  an expansion reduced in windows past the budget stays stored`; rune's
  `Lower_reduce › work › a Rows contraction's work is one slice's over 256
  contracted` and `› a scaled float4 Rows contraction's work is one slice's over
  256`; rune's `rune jit › Numerics › an associative scan over a tuple gives
  eager's bits` and `› a value stored or computed again in its readers gives
  eager's bits`; on fudge, the `scan/tridiagonal-100` row of rune's compile
  bench, the `Jit/cumsum-neg-log-uniform-8x1024`,
  `Jit/cumsum-reciprocals-float64-1024`, `Jit/experts-mxfp4-16x4of32-256` and
  `Cuda/sin-read-by-two-float64-1000` rows of its bench, jera's
  `root-newton-kepler-1k/compiled` and
  `root-bracket-kepler-1k/compiled`, gpt-oss's `prefill/512`, and kaun's
  `Quant/cuda/mxfp4-product-of-16384-*-tokens` and
  `Quant/host/mxfp4-product-of-1024-*-tokens`. Across kernels, the Rangeify
  suite's `get_kernel_graph › values that several kernels compute` (every test),
  and ymir's `aperture-104/compiled-grad` row.

## D165. A weak integer's maximum starts from int64's least value

- **tinygrad:** `uop/ops.py` `identity_element`, whose `Ops.MAX` identity is
  `dt.min`: for `weakint`, of bitsize 800 (`dtype.py` `DTypes.weakint`),
  `-2**799`.
- **tolk:** `Ops.identity_element`.
- **Differs:** a maximum of weak integers has as identity the least value of
  `int64`, which no weak integer that a target computes is below. Its
  accumulator starts from the least value of its own type (D756). A weak maximum
  arises where a pad's bare fill is all that remains of a committed
  maximum's operand. In tinygrad such a maximum, gated by an Invalid, takes
  `-2**799`, which `lift_reduce_gate` (`uop/symbolic.py` `lift_reduce_gate`)
  selects where the gate fails, and committing the selection's width
  (`cast_weak_srcs`, `commit_int`) raises "does not fit any int".
- **Reason:** (b). rune's compiled Fold (rune's `Lower_index.fold`) of a float64
  `[2; 2; 2]` by `lo [2; 2; 0]`, `hi [0; -1; -1]`, `interior [1; 0; 0]` and
  three windows maximises the uint8 marks of each element's terms; where no term
  reaches an element the mark is the pad's weak `0`, and compiling raised:
  rune's `a fold wraps integers and holds its float bound` failed.
- **Pinned by:** the `Codegen` suite (`test/codegen/codegen`): `a maximum of
  weak integers › is the greatest value it reduces` and `a reduction of weak
  integers holds each partial result`; `Tolk.Ops › identity_element › is each
  operation's identity as identities.golden states › identities.golden`; rune's
  `Lower_index › folds and assemblies › a fold wraps integers and holds its
  float bound`.

## D166. A minimum of a minimum against one value is one selection

- **tinygrad:** `codegen/decomp/op.py` `get_late_rewrite_patterns`, which has no
  rule for a nest of selections.
- **tolk:** `Decomp_op.extreme_of`, `Decomp_op.nested_extreme`,
  `Decomp_op.unwrapped`, `Decomp_op.holds`, `Decomp_op.keeps` and
  `Decomp_op.late_patterns`.
- **Differs:** a selection of a value and `c` by their less-than comparison, a
  minimum or a maximum against `c`, whose value is such a selection of the same
  kind against the same `c`, is rewritten to one selection: the inner one where
  it picks `c` where its comparison is false, at a tie or a NaN, or where the
  two pick alike, and otherwise `where (v < c) v c` or `where (c < v) v c` of
  the inner one's other operand `v`, cast to the outer one's type. Both are what
  the nest computes at every `v`, NaN and both zeros included. Values are
  matched through the casts that keep them (`Decomp_op.keeps`): a widening to a
  float type that holds the operand's, and a narrowing of a value its type holds
  (`Decomp_op.holds`), a constant, a selection of such values at any depth, or
  such a value widened. LLVM's InstCombine narrows a `float32` selection of
  widened `float16` values to a `float16` selection, which keeps every value,
  then folds the plain nest, and rune computes a `float16` minimum as a
  `float32` selection of widened operands, narrowed back, so a nest of them
  reaches that fold.
- **Reason:** (b): LLVM's InstCombine (`foldSPFofSPF`) folds a minimum of a
  minimum, or a maximum of a maximum, against one constant into the inner
  selection, though the two pick apart at a tie or a NaN: with `m = (0.0 < v) ?
  0.0 : v`, `(m < 0.0) ? m : 0.0` becomes `m`, `-0.0` at `v = -0.0` where the
  selection gives `0.0`, and with `1.0` for `0.0` NaN at a NaN where it gives
  `1.0`. It runs on every target from `-O1` in clang 19, at `-O3` for amdgcn,
  which HIP's comgr runs, and in NVRTC 13.4, and LLVM's main of 2026-10 keeps
  it; tinygrad on x86_64 computes these `-0.0` and NaN. Under `Rune.jit`,
  `Nx.where (Nx.less m c) m c` of `m = Nx.minimum c x` gave `-0.` where eager
  gives `0.` and NaN where eager gives `c`, and a reciprocal of it `-inf` for
  `inf`: rune's `a step over donated leaves keeps the values` failed. One
  selection keeps its lowering to one instruction: hiding the constant from LLVM
  in every comparison instead cost a maximum before a 64 × 64 matmul 1.10 times
  its time on fudge. LLVM can still form such a nest itself, as when it
  vectorises scalar minima of a vector minimum's lanes; no tolk kernel is known
  to.
- **Pinned by:** the `Decomp_op` suite (`test/codegen/decomp/decomp_op`):
  `late_patterns › rewrite each graph as its golden states ›
  late_nests_cmplt.golden`, `late_patterns › a nest of extremes against one
  value keeps its values › *` and `› a nest of 16-bit extremes through float32
  keeps its values › *`, which also holds the rule back where a narrowing
  rounds; rune's `rune jit › Numerics › a selection of a minimum against its
  constant is exact`, at `float16` and `bfloat16` too.

## D167. Clang's arguments: LLVM 18, 19 or 20 and Apple's Clang 17 for x86_64 without its straight-line vectorizer, a long source without its loop vectorizer, arm64 without the interleaved load combine, x86_64 without cmov conversion, every kernel without loop idiom recognition

- **tinygrad:** `runtime/support/compiler_cpu.py` `ClangCompiler.compile`
  (Clang's arguments at `-O2`, which runs LLVM's SLP and loop vectorizers).
- **tolk:** `Compiler_cpu.stated_release` (the release a Clang's `-###`
  statement names, LLVM's or Apple's), `Compiler_cpu.long_source`,
  `Compiler_cpu.compile_args`, which adds `-fno-slp-vectorize` when it is LLVM
  18, 19 or 20, or Apple's 17 for x86_64, `-mllvm
  -disable-interleaved-load-combine` for arm64, `-mllvm
  -x86-cmov-converter=false` for x86_64 and `-mllvm
  -disable-loop-idiom-all` for every Clang,
  `Compiler_cpu.without_loop_vectorizer`, and `Compiler_cpu.clang` (its `table`,
  which names both commands and the length); `Compiler_amd.hip`, whose
  compile's options carry `-mllvm -disable-loop-idiom-all`.
- **Differs:** a Clang of LLVM 18, 19 or 20, as it states its release or, where
  it states none, as its `__clang_major__` names it, compiles every kernel with
  `-fno-slp-vectorize`, after `-O2`, which would turn the vectorizer back on,
  and so does Apple's Clang 17 for x86_64. Every Clang compiles a source of more
  than 400 000 bytes without the loop vectorizer: its compiler proper runs
  without `-vectorize-loops`, as the driver runs it under `-fno-vectorize`.
  Every Clang compiles for arm64 without LLVM's interleaved load combine, and
  for x86_64 without its cmov conversion (`-mllvm -x86-cmov-converter=false`,
  which every LLVM release from 5 defines). Every Clang compiles without
  LLVM's loop idiom recognition (`-mllvm -disable-loop-idiom-all`, which every
  LLVM release from 12 defines), and so does comgr's compile for AMD GPUs. Otherwise every Clang, Apple's
  included, compiles with the arguments tinygrad passes. The table of objects
  names the command for either length, and the length (D113).
- **Reason:**
  - (b), the straight-line vectorizer: rune's `rune jit › Numerics › a uint4
    sort along the last axis of every other row and column, flipped, gives
    eager's codes` failed on CI runners with AVX-512 under Clang 18.1.3
    ("SmallVector unable to grow"): for `x86-64-v4`, `skylake-avx512` or
    `znver4` the vectorizer packs the clamped indices of kernel `r_3_2` and
    writes `sext <4 x i32> ... to <4 x i16>`, invalid IR, on which X86
    instruction selection crashes. Clang 19 has the same defect without the
    crash: for `x86-64-v3`, `x86-64-v4`, `arrowlake` or `znver4` (not
    `x86-64-v2` or `apple-m1`) it writes `trunc <4 x i8> ... to <4 x i32>` in
    the binary search `E_16_2_4` and compiles garbage rows, so rune's
    `Lower_reduce` test `rows in blocks give eager's integers and hold their
    bound` failed on fudge. Apple's Clangs state their own release, not LLVM's:
    Apple clang 17 writes the same for `E_16_2_4` for x86_64, on an Intel Mac
    or for another machine's x86-64 host, and compiles both kernels for arm64,
    where the vectorizer stays on: without it Apple Clang 17 adds 9.5%
    instructions over 466 kernels. LLVM 20, (e): its straight-line vectorizer
    narrows a signed lane that it converts to float as unsigned to too few
    bits, which computes wrong values, so tinygrad's arguments miscompile such
    a source: llvm/llvm-project#129244, a regression of LLVM 19, fixed on main
    by e1e20c07e4 (2025-02-28), which 21.1.0 holds and release/20.x never took,
    so every LLVM 20 through 20.1.8 has it. On fudge the issue's reproducer
    returns 3 under Clang 19.1.7 at `-O2` and 0 with `-fno-slp-vectorize`, and
    under Clang 18.1.3 and LLVM 23.1.5. Its case here was an attention kernel
    under ALiBi that converted each int64's 32-bit halves, which for
    `x86-64-v3` LLVM 19 and 20 narrowed to `uitofp <2 x
    i8>`. rune now casts a 64-bit integer to float32 with one `Ops.cast`
    (rune's `Lower_arith.to_float32`), and rune's attention suite passes under
    Clang 19.1.7 with the vectorizer on, so no raven kernel is known to meet
    the defect; the gate holds a cited miscompile of a release Clang that
    distributions still ship. Rewriting the source only moves what the vectorizer
    meets; disabling it for every Clang would change 44% of a sample of
    objects, so it stays on wherever it is correct. With the IR verifier on
    (D275), invalid IR from it is a compile error naming the kernel.
  - (d), the loop vectorizer: rune's test_special timed out at 60 s on Ubuntu CI
    compiling float64 `betainccinv`'s gradients, each one scalar loop kernel,
    `E_1021`, of 1.3 MB of C, whose loop vectorizer time grows faster than the
    body (about n^2.4): on fudge Clang 19.1.7 took 19.7 s on it with the
    vectorizer and 5.7 s without, at the cost of replay, 1.5-5.5 ms with it
    against 4.5-22 ms without, as D141 found 204 ms against 475 ms for
    `log_betainc`'s gradient. Of the kernels tolk's bench, rune's compile bench
    and rune's suites but test_special compile, the longest is 136 KB, and
    test_special's gradients past 400 KB took Clang 4.1-29.4 s, against 0.7-1.4
    s for those of 158-279 KB; the one other past 400 000 bytes,
    `special/betainc-chain-f32` (530 KB), has no loop, and its object is the
    same byte for byte. A `#pragma clang loop vectorize(disable)
    interleave(disable)` saves the same, but the renderer would write it before
    each loop of a source tinygrad writes without it, and the goldens with it,
    while the flag leaves every source as it is and the table keys the objects.
  - (b), the interleaved load combine: rune's `Lower_reduce › work › a
    Contracting contraction of 8 groups works in blocks` timed out at 60 s on
    macOS CI (Apple Clang 17, LLVM 19) after D240's upcasts: its kernel
    `r_23_4_16_4_16`, vectors of 1024 lanes put together by shuffles of 32
    loaded rows, took Clang 19.1.7 293 s for `apple-m1`, 274 s of them in the
    AArch64 `InterleavedLoadCombinePass`, and 8 s without it. Of the 1241
    distinct kernels the rest of that suite compiles for `apple-m1`, the objects
    are the same byte for byte without the pass.
  - (d), cmov conversion: the pass makes branches of the selections of a loop
    where its model finds that they pay, taking at most a quarter of them to be
    mispredicted. The data decides each round of a compiled `Nx.searchsorted`,
    and random keys mispredict half. On mochi, under Clang 19.1.7 on one core,
    65 536 float64 keys sought among 100 take 1574 us with the pass and 224
    without; other searches gain 3 to 7 times. The option changes 181 of 6113
    kernels of raven's benches. Over them, on random floats, the time without
    the pass is 1.06 of the time with it in the mean, above 1.05 for 76, and at
    worst 2.26 (0.61 to 1.38 us); on sorted floats 1.09, at worst 1.73. The
    kernels that lose are running maxima, which a branch predicts. In all they
    lose 129 us and the others gain 1317, nearly all of it in three kernels.
    `__builtin_unpredictable` on a search's selections, which would keep the
    pass elsewhere, leaves 52 of its 84 jumps.
  - (b), loop idiom recognition: rune's `Nx.eigh` under `Rune.jit` of a float64
    matrix of 24 rows took 8.5 s to compile under Clang 23, and of 32 rows
    (SOFO's subspace solve) did not finish in minutes, against 0.3 s under Clang
    19. From LLVM 22 the pass's CRC recogniser (`HashRecognize`) walks the
    operands of the running selection of `Lower_linalg.exponent`'s loop, for an
    innermost loop of one block whose constant trip count is a multiple of 8,
    without marking those it has seen, 2^31 paths. LLVM fixed the walk on main
    after the 23 branch (llvm/llvm-project#211711, #211887); `release/22.x` and
    `release/23.x` do not have it. The pass has nothing to do in a kernel: under
    `-ffreestanding` Clang marks its functions `"no-builtins"`, so LLVM offers
    it no `memset` or `memcpy`, its other idioms need a loop that exits on its
    data, which no kernel producer writes today, and no lowering renders a CRC;
    the objects of rune's linear algebra and suites are the same byte for byte
    without it under Clang 18, 19 and LLVM 23 for x86_64, and Clang 19 for arm64
    and riscv64. Every Clang compiles without it, Apple's included, since
    Apple's release is not LLVM's (Apple clang 17 is based mainly on LLVM 19 and
    Apple clang 21 on LLVM 21, and Swift's `main` builds on swiftlang's
    `stable/23.x`, which has the walk), and the CRC recogniser's own option is
    an error before LLVM 22. A gate to LLVM 22 and 23 would let a future
    superlinear addition to the pass show silently, as a compile that never
    ends, where a rename of the blanket option fails every host compile with
    Clang's message. The item is revisited when a kernel loop exits on its data
    (`Cstyle` renders a void range as `for (;;)`), and goes when tolk supports
    no Clang of LLVM 22 or 23 and Apple's bases are past 23.
  - comgr runs the pass too, under the same reasoning. ROCm 7.0.0's comgr (AMD's
    LLVM 20.0.0git) has no CRC recogniser; its pass turns a loop counting a
    word's bits into `s_bcnt1`, which no kernel producer writes. Compiled in
    two actions (bitcode without LLVM's passes, then optimization and code
    generation), the 1384 code objects rune's GPU suite and `Rune.jit` of
    `Nx.eigh` compiled for gfx1201 were the same byte for byte without it. A
    ROCm built on LLVM 22 or 23 would carry the walk, so comgr compiles without
    the pass, from every release.
- **Pinned by:** `Tolk.Compiler_cpu › the straight-line vectorizer › four
  clamped gathers compile for AVX-512 on` (`x86_64,x86-64-v4`,
  `x86_64,skylake-avx512`, `x86_64,znver4`), over `r_3_2`'s indices, which
  fails under Clang 18 without the flag; `› a binary search of four lanes
  compiles for AVX2 and AVX-512 on` (`x86_64,x86-64-v3`, `x86_64,x86-64-v4`,
  `x86_64,znver4`), over `E_16_2_4` reduced, which fails under Clang 19 and
  Apple's Clang 17 without the flag; rune's `rune jit › Numerics › a uint4 sort
  along the last axis of every other row and column, flipped, gives eager's
  codes`, under Clang 18 on an x86 host with AVX-512; rune's `Lower_reduce ›
  cases › rows of one group in a block at each batch index give eager's values`,
  under Clang 19 on an x86 host with AVX2. LLVM 20: missing (no raven kernel
  meets the defect, and fudge has no Clang 20). The loop vectorizer:
  `Tolk.Compiler_cpu › the loop vectorizer › packs a loop over a count it takes
  iff its source is at most 400000 bytes long:` (rows 400000 and 400001 among
  them); rune's compile bench `special/betaincinv-grad-f32` (914 KB), whose
  first call takes 3.88 s on fudge against 6.57 s with the loop vectorizer. The interleaved load combine:
  `Tolk.Compiler_cpu › arm64 › the compiler proper receives -mllvm
  -disable-interleaved-load-combine iff the machine is arm64:`, which reads the
  arguments a stand-in Clang's compiler proper receives: the objects are the
  same without the pass, so only its time shows it, and Clang 19 for apple-m1
  took 293 s on the contraction's kernel of 1024 lanes with the pass and 8 s
  without it; rune's `Lower_reduce` test above, on macOS CI. Cmov
  conversion: `Tolk.Compiler_cpu › cmov conversion › a search's selections by
  loaded keys stay selections`; rune's bench row
  `Jit/searchsorted-float32-64K-in-1K` (to record on fudge). Loop idiom
  recognition: `Tolk.Compiler_cpu › loop idiom recognition › the compiler
  proper receives -mllvm -disable-loop-idiom-all for` (`x86_64`, `arm64` and
  `riscv64` rows); `› a loop that exits on its data stays a loop for` (the
  same machines), which Clang 19 turns into `popcnt`, `cnt` and `cpop` with
  the pass; `› a host maximum of 32 float64 lanes in a loop of 32 trips
  compiles for` (`x86_64,x86-64-v3`, `arm64,apple-m1`), over `r_32_32`'s
  source; rune's `Lower_linalg › eigh ›
  compiled for 32 rows of float64 gives eager's eigenvalues`; rune's compile
  bench `linalg/eigh-f64-32x32`. These three fail without the fix only under a
  Clang of LLVM 22 or 23. comgr: `Tolk.Compiler_amd › hip › a loop that exits
  on its data is computed as written`, which ROCm 7.0.0's comgr turns into
  `s_bcnt1` without the option.

## D169. A scheduler reads its kernel's axes once

- **tinygrad:** `codegen/opt/postrange.py` `Scheduler.rngs` (and `full_shape`,
  properties computed at each access), `axes_of` (computes `reduce_ranges` and
  `rngs`, itself computing `reduce_ranges`) and `reduceops`.
- **tolk:** `Postrange.Scheduler.view` (`view_of`), which `slice`, `rngs`,
  `full_shape`, `reduce_ranges` and `reduceops` read.
- **Differs:** the kernel's slice, its reductions, the ranges they close, its
  axes and their sizes are computed when first asked after the kernel changes,
  and kept until it changes. tinygrad computes them at each query. The answers
  are the same. A scheduler rewrites no kernel to list its ranges, where
  tinygrad's `__init__` does, a copy's included: D744.
- **Reason:** (d): a beam search's rounds and the hand-coded optimisations of
  every kernel. With a range's reduce role read from the reductions, each axis
  query listed the kernel's slice up to five times, and each copy of a scheduler
  rewrote its kernel; with both changes the tolk bench's `search/actions/*` rows
  run 25 to 27% faster than before the role, and `matmul/codegen` within 1%,
  where it had taken 12% longer.
- **Pinned by:** `Tolk.Postrange › axes › a scheduler's axes answer as a fresh
  copy's, whatever came before`; `› axes › the axis queries after each recorded
  case's optimisations answer as its golden states`; the tolk bench's `search/actions/*` rows on fudge,
  and its `*/codegen` rows.

## D170. A kernel's parameters name no device

- **tinygrad:** `codegen/rangeify.py` `add_arg` gives each kernel parameter
  its buffer's device, and `codegen/__init__.py` `to_program_key` keys
  a program by `ast.key`, so each device makes its own program of one kernel.
  Copy detection and the check that a kernel spans one device read the kernel's
  parameters (`codegen/__init__.py` `assert_all_same_devices`,
  `copy_kernel_to_store`, `simplify_copy_kernel`), the renderer is picked from
  the call's device, which a call takes from its body (`codegen/compile.py`
  `_get_call_to_compile`), and the search names its parameters' device itself
  (`codegen/opt/search.py` `_try_compile`).
- **tolk:** `Rangeify.storage_param`; `Schedule.is_copy`,
  `copy_kernel_to_store`, `assert_all_same_devices` and `copy_call`; `Codegen.program_key`
  (`Program_key.v`); `Compile.get_call_to_compile`; `Search.timed_call`;
  `Spec.program`.
- **Differs:** a kernel's parameters name no device: the device is its call's
  arguments', where a kernel launches (`engine/realize.py` `exec_kernel`
  launches there too). Kernels of one expression on several devices of one
  target are one node, one key and one program, in memory and on disk. Copy
  detection and the one-device check read the call's arguments, the renderer is
  the target's of the call's first storage argument, where the engine launches
  the kernel, and `Spec.program` refuses a parameter that names a device. A
  search's timed call names its target's device, and its caller places it on a
  device of the target (rune's `search`). `test/gen/graph.py` `unplaced_kernels`
  writes a kernel body's parameters without a device, so the goldens carry this
  whatever tinygrad computes.
- **Reason:** (b): rune's compiled programs over several devices
  (`Compile.make`, `Pieces.split`) lower each device's operations on that
  device, so with the devices in the key a data-parallel step's first call over
  16 software devices compiled each kernel 16 times; with one program per target
  it compiles each once. A device kept in the kernel and erased for the key
  would hold one fact in two places.
- **Pinned by:** `Tolk.Schedule › create_linear_with_vars › devices › one
  expression on two devices of a target is one kernel`, `… › a kernel on
  buffers of two devices is refused` and `create_linear_with_vars › copies
  between devices`; `Tolk.Search › beam_search keeps its choice › a search
  kept for one device serves another of its target`; the Spec suite's
  `verdicts.tolk` rows `a named parameter on a device` and `a variable on a
  device`; rune's `Rune.jit over several devices`, `searches` among them.

## D172. An index of an Invalid value folds after construction

- **tinygrad:** `uop/ops.py` (`UOp.index`, which returns
  `UOp.invalid().expand(ret.shape)` when the indexed value's base is
  `Invalid`).
- **tolk:** `Ops.index`, which builds the `Index`; `Prepare.mop_index`, which
  moves it through the expansion to an `Index` of `Invalid`, and
  `Codegen.devectorizer2`'s rule for an `Index` without indices, which drops
  it.
- **Differs:** an index of a value whose base is `Invalid` is an `Index` node
  until the movement and devectorize rules fold it, where tinygrad folds it to
  an `Invalid` of the index's shape when it builds it. The kernels are the
  same: the kernel graphs, schedules and values of a selection no lane
  takes match tinygrad's.
- **Reason:** (a): `Ops` builds nodes without shapes, which `Shape` computes
  over `Ops`, so `Ops.index` cannot know the shape of the `Invalid` it would
  return.
- **Pinned by:** `Tolk.Rangeify › get_kernel_graph › makes each recorded
  program's kernel graph as its golden states › select_no_lane_kernels.golden`
  and `select_no_lane_rows_kernels.golden`; `Tolk.Schedule › create_schedule ›
  orders each recorded kernel graph as its golden states ›
  select_no_lane_schedule.golden`, `select_one_lane_schedule.golden`,
  `select_no_lane_rows_schedule.golden`; and `Tolk_engine › link and run › each
  recorded program writes what its tensors compute › select_no_lane` and its
  `select_one_lane` and `select_no_lane_rows` rows, which run the kernels on the
  host.

## D173. A schedule linked per run makes its arenas at each run

- **tinygrad:** `engine/jit.py` `CapturedJit`: the linked linear of a captured
  schedule holds its intermediates' buffers from its first call until
  `free_intermediates` drops it, so they outlive every run, and
  `_TinyJit.__call__` places them in arenas (`memory_plan_rewrite`).
- **tolk:** `Tolk_engine.link`'s `storage`, `Tolk_engine.per_run_storage`,
  `Tolk_engine.run_with`.
- **Differs:** a schedule linked `Per_run` is planned into arenas (D41), in the
  order by storage (D183), and makes each storage node no buffer is bound
  to before its run's first call and frees it after its last, its memory coming
  back once the work on it is done. A run is one program of rig's, which loads
  each image once per device. A run's submissions are those of the same schedule
  linked `Linked`: the order by storage interleaves devices, and under rig's one
  point per submission they are what cross-device overlap costs, since grouping
  a device's work into fewer submissions lengthens a GPU-faithful critical path.
  Linked `Linked`, the default, its storage is the program's, as tinygrad's. A
  run of either keeps none of the buffers it was given once it returns. In a set
  of a GPU and a host-run device, where the plan places host work over bytes a
  GPU copy touched, the run waits for the GPU's earlier work before it returns
  (D41): the plan keeps the bound and gives up that call's asynchrony.
- **Reason:** (b): rune's compiled programs over several devices
  (`Compile.variant`, for a split program) promise that a device holds between
  calls only the values its caller keeps, and RFC 0005 bounds what a fully
  sharded step holds within a call. Linked `Linked`, fully sharded training over
  two software devices held 4.75 layers on each device beside its share after a
  step (`rune jit › fully sharded`, d = 128). Each buffer made at its first call
  and freed after its last fails the bound on a GPU, which reuses freed memory
  only once its work is done while a run returns before it is: on fudge's RTX
  5000, eight chained products of 64 MiB, two live at once, held 640 MiB at the
  call's return, where planned into an arena they hold 320 MiB with the
  arguments and the result. That design also made one program of rig's per
  stretch between makes and frees, 1168 for a data-parallel step over 16
  software devices. Planned per run, rune's five `fully sharded` cases meet
  their bounds; copies in a lane of their own put each over its bound, since two
  arenas made for the whole run hold both lanes' peaks at once.
- **Pinned by:** `Tolk_engine › runs › a schedule linked per run holds no
  storage between runs`, `› a run holds its storage whole, no less than its
  buffers live at once`, `› a schedule linked per run does the work it does
  linked` and `› a run keeps none of the buffers it was given`; `Tolk.Memory ›
  memory_plan_rewrite › a copy's buffer and a call's of one device share bytes
  once their lives are apart` and `› each device has one arena of bytes`;
  rune's `fully sharded` tests, whose shares are exact after a step, and
  `Rune.jit on a GPU › memory › a split program holds at its return at most
  its result and its plan`.

## D174. A kernel's call bodies are functions of its own source on every target

- **tinygrad:** `codegen/__init__.py` (`LowerCallsCtx`, `lower_call`), which
  lowers a call's body to a program of its own (`to_program`, marked
  `KernelInfo.kernel=False`, so its arguments stay parameters) unless the
  renderer has an `inline_prefix`, and `renderer/cstyle.py` (`render`), which
  declares such a program `extern` and calls it with its arguments;
  `engine/realize.py` (`get_runtime`), which links it at load time by name
  (`runtime/support/elf.py`, `link_syms`). Only HIP has an `inline_prefix`
  (`renderer/cstyle.py` `HIPRenderer.inline_prefix`).
- **tolk:** `Codegen.lower_call`, which lowers every body to the lines of a
  function of the calling kernel and refuses a call of a compiled program, and
  `Cstyle.program`, which writes the function `static inline` with the
  language's `inline_prefix` (`""` for Clang and Metal, `__device__` for
  CUDA, HIP's for HIP).
- **Differs:** a body called inside a kernel is inlined into the kernel's
  source on every target, as tinygrad does on HIP alone. tinygrad compiles it
  apart on Clang, Metal and CUDA and links the two binaries when it loads the
  kernel, and so calls a compiled program too. A body is never a program, so
  no kernel information tolk makes is marked as called by another kernel
  (`kernel_info.kernel` stays `true`).
- **Reason:** (c): rig links a host object only against symbols of the process
  (`Rig.section-host_linking`: each symbol the object refers to and does not
  define is defined by the process), and loads each GPU image alone, so a
  kernel that refers to another program's symbol does not load.
- **Pinned by:** `Tolk.Codegen › calls in a kernel`, whose kernels run on the
  host with their bodies inlined, and `› a CUDA kernel defines the functions
  it calls, as device functions`, `› a Metal kernel defines the functions it
  calls` and `› a call of a compiled program is refused`.

## D175. The splits after a tensor core keep the target's threads in flight

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`, without
  `TC_MIN_GLOBALS`: after the core, M and N are upcast and N split into local
  threads, by the first size that divides them, whatever the workgroups left.
- **tolk:** `Renderer.t.core_threads`, `Renderer.t.local_workgroups` and
  `Heuristic.tensor_cores`.
- **Differs:** each upcast applies only while the kernel keeps at least
  `core_threads / Tc.threads` workgroups after it, the product of its global
  axes, or when that product is not known: 16384 threads, 512 workgroups of a
  CUDA or RDNA core of 32 threads and 256 of a CDNA core of 64, and on Metal
  32768, 1024 workgroups of its core of 32. An upcast leaves fewer threads to
  keep memory and the L2 busy (concurrency is latency times throughput, Volkov,
  UCB/EECS-2016-143 §3.1). The local split keeps the threads and leaves fewer
  workgroups to share among the compute units, so threads do not govern it: it
  takes the largest of 4 and 2 that divides N and leaves at least
  `local_workgroups` = 256 workgroups, or an unknown count, where tinygrad takes
  the first that divides. 16384 is a bound fitted to sm_89's parts, which every
  target takes until it fits its own; Metal takes 32768. A core whose operands
  are staged through shared memory takes neither these splits nor their floors
  but a tile of its own (D262), with the floor `core_threads / stages`. The
  floors are fixed per target: one read from the part would give two parts of
  one target different bits, since the floor moves the order of a sum (D89's
  constants).
- **Reason:** (d): gpt-oss-20b on fudge's RTX 5000 Ada, its products at bfloat16
  widened by a cast (D29). Since staging (D262), the key projection
  (`contract/bf16-512x512x2880`) and `stream/dense-bf16-64` no longer reach
  the floors, and the key projection's
  numbers below are those that set them; the row that still gains is
  `stream/decode-keys`, 7.4 against 7.8 us without the floors, 1.05x for about
  15 lines; gpt-oss-20b's routed experts take the unstaged path and reach the
  floors, which refuse nothing there. Past 16384 threads the splits lose reuse
  (at 65536 `matmul_half_1024` is 1.97x slower), and the decode step's keys took
  5.37-5.86 us at a floor of 100 workgroups (4096 threads) and 4.15 us at 16384,
  so fudge's window is (4096, 16384]. The local split as tinygrad's, unfloored,
  made the key projection 1.34x slower, and a decode step's attention values, 64
  by 64 outputs over 1024 slots, take 32 workgroups and 23.6 us where tinygrad's
  splits leave one and 68.9 us. A split is harmless where `ceil(W / (L U)) L <=
  ceil(W / U)`, for `W` one-warp workgroups, a split `L` and `U` units, which
  needs `U`, a fact of the part. 256 workgroups with the fall back to 2 is the
  floor fudge's rows admit, between 1.44 and 2.56 times its 100 SMs: against 512
  it takes a split by 2 that the key projection gains by (88-115 to
  78-96 us). On parts of 24 to 142 SMs it is a fit, not the test: unmeasured. On
  parts the size of an RTX 4060 (24 SMs, 272 GB/s) the model puts the window at
  about (1000, 3900] threads, where 16384 may cost 1.4-2x: unmeasured, and a row
  on a small part is owed. AMD takes the same value; its own is to measure on
  nonnormal's R9700. Metal's 32768: Reason: none. On an M1 Max (Apple7, 32 GPU
  cores), in GPU time, a float32 product of 1024 squared ran in 268 us against
  316 at 16384; other Apple parts are unmeasured, and the heuristic's
  `matmul_1000` and `scores`, whose splits 32768 changes, are untimed. No
  machine a bench may run on holds a Metal device, so no row can pin it.
- **Pinned by:** `Tolk.Heuristic`'s cases, on CUDA: `matmul_half_1024`,
  `matmul_half_512`, `matmul_half_256`, `attention_values` and
  `matmul_half_variable` (a variable counts the workgroups), with the layouts in
  the suite's `cases.tolk`; its `tensor cores › the tensor core's floor ›
  the splits after a tensor core are those that leave its floor of
  workgroups`, over every recorded core kernel, CDNA's included, with the
  local split's floor of 256 workgroups;
  the `routed_run` cases of D200 on CUDA, whose local split by 2 the floor of
  256 admits; its `Metal's renderer floors its cores at 32768 threads`, where
  `matmul_1000` and `scores` split otherwise at 16384; the tolk bench's
  `stream/decode-keys` row on fudge.

## D177. A name bound to several values is passed by each call that reads it

- **tinygrad:** `tensor.py` `Tensor.export` (raises "bind mismatch" when a
  function's externs bind one name to two values) and `engine/realize.py`
  `exec_kernel` (reads each variable a call passes by name, from the run's
  `var_vals`).
- **tolk:** `Schedule.export` and `Schedule.bindings`; `Tolk_engine.var_word`,
  and `Hcq2.call_value`, through which the grid and split size of
  `Tolk_engine.launch` read a nameless scalar from its call's slot.
- **Differs:**
  - A kernel takes each variable it reads as a nameless parameter of its range,
    as tinygrad's does, and its call passes the bound variable there. The engine
    reads each bound variable apart: a launch computes with its call's value,
    unless the run binds the name, where tinygrad reads the run's value alone. A
    name the graph binds to several values is not among the function's
    variables (`Schedule.bindings`), so each launch keeps its call's.
  - Each value a name is bound to is an extern of its own, which a call whose
    body reads it passes in a slot of its own, as tinygrad's `export_call`
    passes a name's one value. So no body the schedule splits into kernels binds
    a name: stores of one kernel (D137) and calls run as one launch (D404) read
    each value from a slot of their own.
- **Reason:** (b): rune's compiled programs over several devices
  (`Pieces.split`, `Compile.moving`) bind each device's window start, of a
  move or of a loop's coordinates, to a variable named by its bound, so that
  every device's kernel is one program (D170) and the data-parallel step
  takes as many programs over 2 to 16 software devices. A body's variables,
  (b): rune's loops (`Loop.cut`) keep the variables their steps bind in the
  loop's body, such as the start of each piece of an assembly
  (`Compile.region`), which binds one name to each piece's start; named in
  the body, two stores or calls
  of a trip that one kernel joined passed the name one value.
- **Pinned by:** `Tolk.Schedule › create_linear_with_vars › variables › two
  variables of one name bound to two values are passed by the calls that read
  them`, `› kernels that read two names bound to several values alike are one
  program, whatever order the schedule met the values in` and `› loops of
  calls › loops whose calls read one name at two values each pass their own`
  and `› a loop inside a loop's body passes the values of one name it binds
  apart`; `› launches › calls that bind one name to two values run as
  one`, `› loop bodies that differ in their bound values alone are one` and
  its law `calls and stores of a loop that bind one name to several values
  join, and no kernel binds a name to two`; `Tolk_engine › link and run › a
  scan's calls that read one name at two values carry each its own`, `› a
  scan's stores that read one name at two values store each its own` and
  `› a scan's custom kernel that closes over a bound variable runs as one
  with the scan's own and reads its value`, and `› custom kernels with
  variables › a custom kernel that closes over a bound variable reads its
  value`, and the same on each GPU; `Tolk_engine › link and run › one program
  launched on several devices computes each device's window at its start`
  and `› kernels whose sizes are one name of two values run each its own`,
  and the same on each GPU; rune's `rune jit › Compiled programs › two
  assemblies of alike pieces compile`, `Rune.jit over several devices › maps
  over a cut axis › per-device code's programs do not grow over 2 to 16`, `›
  programs › a data-parallel step's programs do not grow over 2 to 16`, `›
  coordinates › a step that reads its coordinates gives eager's bits`.

## D178. A Windows host's code is compiled for Windows' calling convention

- **tinygrad:** `runtime/ops_cpu.py` `CPUDevice.__init__` (the CPU's arch, its
  machine and `native`); `runtime/support/compiler_cpu.py`
  `ClangCompiler.compile` (compiles for `<machine>-none-unknown-elf` on every
  system); `renderer/cstyle.py` `base_rewrite` (an `int64` literal ends in
  `l`), `CStyleLanguage.abi` (`""`, which `ClangRenderer` keeps) and
  `CStyleLanguage.type_map` (an `int64` is a `long`).
- **tolk:** `Tolk_engine.target`, whose host arch on this machine under Windows
  names the system after its machine (`x86_64-windows,x86-64-v3,tune=native`,
  `arm64-windows,generic,tune=native`); `Compiler_cpu.clang` and
  `Cpu_arch.win64`; `Cstyle.clang`, whose language under `x86_64-windows` names
  a 64-bit integer `long long`, writes its literals with `ll`, and declares the
  kernel System V's; `Compiled_text.with_entry`, which declares the entry so
  there.
- **Differs:** a host target names Windows after its machine. Under
  `x86_64-windows` the object is compiled for `x86_64-w64-windows-gnu-elf`
  with `-mno-stack-arg-probe` and `-mno-red-zone`, so that it calls every
  function by Windows' convention, and its kernel and entry are declared
  System V's. Windows is LLP64, so a 64-bit integer is a `long long` and its
  literals end in `ll`. tinygrad compiles for no system everywhere, and its
  CPU arch names none. Every other target renders and compiles as before. The
  system comes from the device (D95): this machine's host runs this process's
  system. A remote Windows host's target names none, so its programs call by
  System V, until rig states a machine's system. A program's key holds its
  target (D113), so it holds the system.
- **Reason:** (c). rig calls linked code by System V and takes each symbol the
  object does not define from the process, whose functions follow the
  platform's convention (`Rig.section-host_abi`, `Rig.section-host_symbols`).
  Compiled for no system, the object called them by System V: `frexp` read
  its pointer from `rdx` where the kernel put it in `rdi`, and wrote the 32
  bytes above its return address that Windows lets a callee use, so `CG ›
  calls in a kernel › an external function writes through its pointer
  argument` crashed on windows-2025. Clang also calls functions the source
  does not name (`fma` and `trunc` without FMA or SSE4.1, `fminf` and `fmaxf`
  for a half selected against a constant, half conversions without F16C,
  `memcpy` for a large copy), which compiled for Windows follow Windows'
  convention, as `Rig.section-host_abi` states such code. rig commits
  a thread's stack before it runs linked code, so the code probes none, and
  Windows may write below the stack pointer.
- **Pinned by:** `Tolk.Cstyle › clang › x86_64 Windows`: every x86_64 Clang case
  renders with no LP64 `long` and as its golden but for its 64-bit types,
  literals and the kernel's `sysv_abi`; `› the kernel is declared System
  V's`; `› a 64-bit integer is a long long and its literals end in ll`; `›
  an object is compiled for Windows' triple and calls no stack probe`; and,
  on an x86_64 host, `› every kernel the interpreter cannot run compiles` and
  `Tolk.Cstyle › clang › on the host › every kernel the interpreter runs
  writes what it computes, whole, cut into pieces and for Windows`, where
  each interpreted case that calls nothing of the process runs through rig's
  host as Windows' object. `Tolk_engine › target › the host
  compiles C for Clang at its arch, tuned for its own processor, naming its
  system under Windows, whose functions follow a convention of their own`. On
  windows-2025 CI, `CG › calls in a kernel`.

## D180. A stored value of no device lives on each device that reads it

- **tinygrad:** `codegen/rangeify.py` `count_uses`, which places every stage
  of no device on the sink's device, the first device among its sources.
- **tolk:** `Rangeify.insert_stages`.
- **Differs:** a stage of no device, an arange or a table computed from
  constants that rangeify stores, takes the device of the nearest node above it
  that has one, the device of the kernel that reads it: so does one a user
  stages. Read by kernels on several devices, it is one stage per device, each
  computed there. A stage that no node with a device reads, or that only a store
  to a disk reads, lives on the sink's device. On a sink of one device the two
  rules agree.
- **Reason:** (b): rune's compiled programs over several devices
  (`Compile.lower` of `Pieces.split`) schedule one sink whose kernels each
  compute on one device. A constant table they share (the shifts that unpack
  a sub-byte bitcast, `Compile.unpack`, `Lower_arith`'s bitcast, or an
  `exp2` of an arange) was stored on the first device and read by the others'
  kernels, which `Schedule` refuses, so the call evaluated.
- **Pinned by:** `Tolk.Schedule › create_linear_with_vars › devices › a
  stored value of no device lives on each device whose kernels read it`; rune's
  `Rune.jit over several devices › values computed from constants`.

## D182. A store into a run of a buffer stores into a view of it

- **tinygrad:** `codegen/__init__.py` `pm_contiguous_views`:
  `contiguous_mops_to_view` makes a view of a buffer for a copy or a stage of
  movements of it, and for a store only into a bitcast of it. A store into a
  shrink of a buffer indexes the buffer at the shrink's offset in its kernel,
  so each offset is a program of its own.
- **tolk:** `Schedule.view_of`, through `Schedule.pm_contiguous_views`.
- **Differs:**
  - A store into movements or a bitcast of a buffer, or of storage the program
    makes, that select a contiguous run of its elements stores into a view of
    that run: the kernel takes the run as its buffer, and a copy stored there is
    a copy into it (`Prepare`'s rule for a copy stored into storage on its
    device). Stores of one shape into runs of one buffer at other offsets are
    one program.
  - A store into a run of a state of the buffer stores into a view of the run
    too: the states order the store (D473), and it writes the buffer as it
    runs.
  - A store whose value reads the buffer in its own kernel, short of the
    stored states of other storage, keeps indexing it, which the kernel split
    stages by the buffer's identity.
  - A run may start at bound variables, where it is one at every value they
    take (`Prepare.contiguous_view`), since programs that differ only in those
    values are one: a window that crosses a gap between rows at one start is
    none. A store into it stores into a view at that start, whose kernel knows
    the start modulo what the variables move it by (D54), so stores of one shape
    at starts of other alignments are one program too. A copy or a stage of a
    view still needs a constant start.
  - The program `after_part_of_older_write`, two stores into one element each
    of one buffer, is recorded as a kernel graph alone: its linear here is one
    launch (D404) over two one-element views, where tinygrad's indexes the
    whole buffer in a kernel per store.
- **Reason:** (b): rune's compiled programs over several devices
  (`Compile.assembled`) hold an assembly as a buffer filled by a store per
  piece, each at its device's offset. Indexed at the offset, a data-parallel
  step over 2, 4, 8 and 16 software devices made 19, 31, 55 and 103 programs,
  against rune's promise that they do not grow with the devices (D170);
  through views, 11 each, and 11, 13, 13 and 13 once rune reads a closing's
  own slot from storage of its own. A view at a constant start keeps that
  start's alignment, and a closing's parts lie at starts of several: a sum
  over an axis cut across 2, 4, 8 and 16 software devices made 4, 7, 9 and 9
  programs, and 4, 7, 7 and 7 with each device's own part stored at a bound
  start; indexing the whole buffer at that start held 3.02 MB per device in
  fully sharded training over two devices, against the 2.29 MB its bound
  allows and views keep.
- **Pinned by:** `Tolk.Schedule › contiguous_mops_to_view › stores into runs of
  a buffer at a bound start store into views of one alignment, whatever the
  start`, `› stores of one shape into two runs of a buffer share a kernel`, `›
  stores of one shape into two runs of storage the program makes share a
  kernel`, `› a store into a window that is a run at one start of its variable
  and not at another writes the window's cells`, `› a store into contiguous rows of a buffer stores into a view of them`, `› a store
  into rows of a buffer after a store stores into a run of that state`, `› a
  store repeated over a later state stores again`, `› a read of the run a store
  stores into reads the state`, `› a store into rows of a buffer of a value that
  reads it has no view`, `› a store into rows of a buffer of a value that reads
  it through other storage stores into a view` and `› elements that are not
  contiguous have no view`; `Tolk_engine › link and run › a store into rows of
  a buffer of a value read through other storage writes what it computes`;
  `Tolk.Schedule › create_linear_with_vars › launches › twice the outputs of
  two chains allocate at most 2.2 times the words to schedule`, and the program
  `setitem`; rune's `Rune.jit over
  several devices › programs` and `› partials › a fold, scan, gather or scatter
  over a cut axis gives eager's bits in programs that do not grow`, and `rune
  jit › fully sharded`.

## D183. A schedule's kernels run in an order that holds less storage

- **tinygrad:** `codegen/__init__.py` `create_schedule`'s linearize (Kahn's
  algorithm over a FIFO `deque`, so ready kernels run in the order they became
  ready).
- **tolk:** `Schedule.storage_order`, the one order of `create_schedule` and
  `create_linear`, and the storage it sees written; `Memory.taken`, the storage
  an entry takes as the memory plan counts it; `Tolk_engine.footprint`, which
  counts what a link of the order makes. `Ops.call_info`'s `makes` and `frees`,
  which tinygrad's `CallInfo` has not and `Ops.pp_arg` leaves out: the arguments
  whose storage a call of a body makes, and frees, in its schedule's order.
  `create_schedule` takes them as `makes` and `frees`, and `schedule_key` holds
  them. `Schedule.pm_schedule` schedules a call before the calls in its body,
  where tinygrad's rewrite reaches those first.
- **Differs:** a kernel's number is its place in the order `Ops.toposort` of
  the kernel graph meets it, so where the walk reaches a value's readers right
  after it, the value is made just before them. Of the ready kernels that make
  on each device no more than they free, the one that makes the least runs. If
  there is none, the lowest-numbered ready kernel N is next, and before it runs,
  to its end, the set (a kernel with all it waits for) that makes the least of
  those that on each device make no more than they free and no more than N
  makes. While the set runs no device holds more than N would make it hold if
  it ran then, and after it none holds more than before; later picks are
  promised nothing. Bytes are counted unrounded, by the buffer: the first
  kernel that takes a buffer a kernel writes makes all of it and the last frees
  it, through whichever views, and storage that only its maker takes is never
  freed. Storage only kernels read lives throughout, and so does storage the
  schedule is given: its externs, as a compiled program's arguments and results
  are, and its parameters. A call, or a loop of one trip, is inlined in its
  schedule, so its body also makes the parameters the call is the first to take
  there and frees those it is the last to take, each counted at the parameter's
  size: where a call takes storage through a view, what a body holds while a set
  runs is bounded by the view. Every schedule takes
  this order, linked once or made per run: one order is what `Rune.footprint`
  plans and what a run allocates.
- **Reason:** (b): tinygrad runs every kernel whose inputs are ready, breadth
  first. A closing slices its whole partial into every piece before any is
  copied or summed, and every independent chain starts before any ends. With
  copies landing in place, the backward call of one layer at d = 512 holds
  1.812, 1.531 and 1.391 layers beside its arguments over 2, 4 and 8 software
  devices, against the bound of 1.875, 1.562 and 1.406 (RFC 0005), where
  tinygrad's order held 2.625, 2.312 and 2.156 (`rune jit › fully sharded`). On
  the host, 4 independent chains of 4 remat'd blocks held 1,671,280 bytes in
  tinygrad's order and hold 557,168. By number alone the updates of an
  optimizer's step run after every gradient is made: an Adam step over two
  leaves, each gradient of 4,000 bytes, holds 10,000 bytes, and 6,000 in this
  order. The sets are for what no kernel frees alone. In a bfloat16 Llama step
  with remats every update waits for the step's count and its two corrections,
  16 bytes numbered after the backward pass. Without the sets a step of 32
  layers over 128 dimensions holds 10,279,728 bytes on the host, and
  2,071,600 with them. The float32 step with remats holds as much, and the one
  over float32 masters 32,768 bytes more at 8, 16 and 32 layers, 0.9% at most.
  Of 53 programs of a few layers 17 fall, by up to 27%, and none rises; of the
  401 arenas planned in five of rune's suites 19 fall and 3 rise, each by a
  block of 256 bytes, where the order holds 2 to 8 bytes more. With every
  parameter of an inlined body given instead, a scan of one trip over 4 wide
  layers held 10.5% more than by number: its body made a result before a
  temporary twice its size. Bounding a set by N is what keeps a closing piece
  by piece: the slices of a partial make as much as they free, and taken as a
  set they are all live at once.
  An order after Liu (1987), least on a tree of one memory, was tried: runs that
  hold the least on their way to where they began. It held up to 18% less in 18
  schedules over several devices, and needs the most held so far and each run's
  own order. This order leaves 6 units where 5 would do in a chain of 4 kernels
  beside a larger value, and 5 where 4 would do where a small value is numbered
  before a larger one that must be freed first.
  An earlier rule's effect was recorded here over 60 footprints of a Llama
  step. The program that measured them was not kept, so they are not restated.
  Cost: each pick looks at each ready kernel, and where none frees what it
  makes, walks each set that fits under N, reached forward from the ready
  kernels: O(k^2) a pick and O(k^3) a schedule of k kernels at worst, where a
  long chain waits behind large kernels and never frees all it makes.
  Making a schedule of 1,287 kernels takes 10 ms where it took 5.5, one of 2,274
  takes 23 where it took 7, and one of 1,616 over 16 devices 38 where it took 15:
  there 274 kernels are ready at a pick, 6 in the first, and each is asked
  again. A schedule read from the disk cache is not ordered again. A body is
  scheduled once for each set of arguments its calls make and free: a chain of
  calls, 3 or 300, schedules it for the first, for those between and for the
  last.
  The order interleaves devices. Preferring, among like kernels, one on the last
  kernel's device raised four of rune's five `fully sharded` cases over their
  bounds, and grouping a device's work at link keeps the bounds but lengthens a
  GPU-faithful critical path under rig's one point per submission.
- **Pinned by:** the Schedule suite (`test/codegen/schedule`):
  `create_schedule › a kernel that frees storage runs before one that only
  makes it`, `› a kernel that only frees runs before one that also makes
  storage`, `› a kernel that writes storage the schedule is given makes
  none`, `› a parameter that views storage the schedule is given is given`,
  `› an update that makes no storage runs once its gradient is made`,
  `› a body counts the storage its call makes and frees`,
  `› a loss runs before a gradient that makes more than it`, `› a loss of two
  sums runs before a gradient that makes more than they`, `› kernels that run
  before the next one run to their end`, `› kernels wait that make storage on a
  device where the next makes none`, `› the first kernel to write a piece
  of a buffer makes all of it`, `› pieces of one value are each read before the
  next is made` and `› chains the walk reaches whole run one after the other`;
  `create_linear_with_vars › schedules a body once › a buffer
  the program names is given, storage it makes is not`, `› a parameter that
  views a buffer is given`, `› a body whose call makes storage is scheduled
  apart from one whose call holds it, in its own order`, `› a body frees a
  result that only its call takes`, `› a chain of calls schedules its body three
  times, however long`, `› loops of calls ›
  a loop's body makes
  and frees its own storage`, `› a loop's body and the body called once on
  given storage are one` and `› a carry's read keeps its region's store after it,
  read directly or through storage`;
  rune's `fully sharded` tests,
  `rune remat › inside a jit › independent chains are computed one at a time`
  and, for a loop body's parameters, `› stacks read by rows hold what
  separate arrays hold`. The recorded schedules whose order differs carry
  this entry in their `.tolk`.

## D186. The host's accumulators take half its vector registers

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (upcasts
  of output axes: by 3 or 4, of an axis that some access does not index while
  it indexes every upcast axis, while 1024 elements remain and the kernel has
  fewer than 32 lanes; the unroll of the last reduce axis, whole when it is at
  most 32, by 4 otherwise, while the kernel has fewer than 64 lanes).
- **tolk:** `Heuristic.held_registers` (`held`,
  `computed_bytes`, `Heuristic_host.together`), `Heuristic_host.fits`,
  `Heuristic_host.stored_contiguous`, `Heuristic_host.upcast_contiguous`, and
  `Heuristic.upcast_more`'s and `Heuristic.unroll`'s use of them, with
  `Heuristic_host.contraction_unroll` and `Heuristic_host.whole_unroll`;
  `Renderer.registers`, which `Cstyle.clang` takes from
  `Cpu_arch.registers`.
- **Differs:** on the host (the `CPU` device of a renderer that knows its
  vector registers: 16 of 32 bytes on x86-64 with AVX, AVX-512 included, 16
  of 16 without, 32 of 16 on arm64), a reduce kernel's lanes are counted in
  registers, a register holding as many lanes of a reduce's type as fit, at
  4 bytes for a narrower type, and no more than its stores write at
  consecutive addresses (Clang packs a register only as wide as the stores it
  reads, D187). The accumulators a kernel holds at once, one for each output
  lane of a reduce, take at most the registers whose additions a core keeps in
  flight, or half the file where that is not known (`Renderer.accumulators`,
  half of each file so far): for each reduce, its own and those of the reduces it runs at once with (that close a range it
  closes, run inside a range it closes, inside whose ranges it runs, whose
  value its body reads or that read its value in their body), the most of
  those counts. A sum whose loop runs after another's, as a quantised
  product's remainder summed after its codes' loop, holds its accumulators
  once the other's are done; a sum with no loop, each of its ranges upcast or
  the last unrollable axis, of at most 32, which the unroll takes whole where
  no contraction takes it in its place, runs as straight-line code beside the
  results of the sums it is combined with, and holds its registers at once
  with every reduce. The budget is judged
  before each split: a later split that nests a stored term,
  `(a * 4 + b) * 3 + c`, reads as lanes apart afterwards, so
  `held_registers` can then exceed the half; reading through the nest admits
  more unrolls, and one rune kernel ran 1.7 times slower.
  The upcasts after the masked and shared ones
  (D92) and the unroll take the budget in place of tinygrad's lane counts:
  - the first output upcast takes the axis the stores write at unit
    stride, when every access that reads it reads it at unit stride, to a
    host vector of the accumulators' type (D188), the largest power of two
    that divides it and fits;
  - the upcasts by 3 or 4 follow while they fit, without tinygrad's 32
    lanes and 1024 elements (D240);
  - when none is left, an output axis not yet upcast is upcast by 2 if it
    fits and some access that indexes a serial reduce axis does not index it
    (the fill; among such axes, tinygrad's order: fewest accesses indexing
    the axis, then the least sum of their strides);
  - the unroll takes what fits, while the lanes upcast fill fewer registers
    than the target has, where tinygrad's take fewer than 64 lanes, 16
    registers of 4;
  - where the last unrollable axis is a sum's that does not run at once with
    the kernel's contraction and sums fewer terms than it, the unroll takes
    the contraction's last unrollable axis, whole where it fits and holds at
    most 32, by 4 otherwise, where tinygrad unrolls the last reduce axis; the
    upcasts before it leave room for 4 of its lanes, and count the sum it
    takes the unroll from as looping.

  Other devices, and a host renderer that knows no registers (riscv64's),
  upcast and unroll as tinygrad does, after D92's rows of a decoded operand,
  at most 4. The register file is the one the target's arch names (a level
  and the AVX features it lists; a processor model or `native` names SSE's),
  since an unroll moves a sum's order: a program's bits follow its target
  alone, never the part it runs on or the Clang that compiles it.
- **Reason:** (d): lorenz_simple's step (sofo-raven) and the host's
  contractions. Each accumulator carried around a loop is a dependency chain,
  and Intel's optimization manual asks for latency × pipes independent chains
  (8 vector accumulators on Golden Cove), with loop-carried values in
  registers before invariants. Timed on fudge, one P-core (`taskset -c 4`,
  the variants interleaved under the timing lock, loaded, three runs), a
  float32 matmul of 128³ (`host/matmul/heuristic`) takes 30.0-30.5 µs against
  69.8-71.9 on origin/main, under a budget of 32 lanes; the fill takes lorenz's
  four-sum kernel (`lorenz/r_128_16_3_4_4_3_3_400_400/heuristic`) from
  8.01-8.40 ms to 6.23-6.68.
  That budget was this one at a render that filled half of each float32
  register. Counted over the whole kernel, a quantised product and its
  remainder over blocks of 32, summed in loops one after the other, took half
  the tile its product holds alone, and the unroll took the remainder's axis,
  which left the product's loop one dependency chain an accumulator:
  Q4_K's centred form of 64 bfloat16 rows by a 4096 by 4096 matrix took
  70.6 ms against 14.8 decoded, and takes 22.5 (512 rows: 562 to 177). On
  fudge's cores 2 and 3, under the timing lock, three rounds, counting the
  sums held at once takes lorenz's `r_128_16_3_4_4_3_3_400_400` from
  5.18-5.30 ms to 2.93-3.07. Counted apart from its loop's sum, the 4-term
  sum that `r_32_256_50_4_4_2_4_4` unrolls whole let its rows double: it
  then loaded 32 vector registers at once and spilled, 4.40-4.45 ms against
  2.97-3.06; counted with it, the kernel keeps its rows. The contraction's
  unroll beside a sum of more terms took `r_32_3_2_4_3_400` from 8.6 µs to
  22.4, so a sum of at least the contraction's terms keeps it. A sum whose
  value another's body reads holds its lanes through that loop: counted apart,
  16 by 64 outputs of `Σ_r a[i, r] b[r, j] (Σ_q c[i, q] d[q, j])` took 4 by 16
  lanes and read 4 vector operands from the stack each trip of its loop;
  counted at once, they take 1 by 32 and read none. A remainder the
  contraction's unroll leaves looping counts as a loop whatever its terms:
  counted as unrolled whole, 32 terms beside 64 rows of 1024 by 512 took 1 by
  16 lanes, 0.91-0.94 ms, against 4 by 16 and 0.37 at 33 terms; both take 4
  by 16, 0.366-0.378 ms. The upcasts leave room for 4 of the contraction's
  lanes, the fewest its unroll takes: room for its block of 32 whole took
  Q4_K's 64 rows from 22.5 ms to 31.7. Of the plans the heuristic makes in
  one run of each suite, 2 of 6,706 in rune's `test_jit` change, 0 of 1,451
  in `test_lower_reduce`, 0 of 112 in kaun's decode bench and 1 of 28 in
  tolk's bench, `r_128_16_3_4_4_3_3_400_400`; none on a GPU.
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** the Heuristic suite: `held_registers › on AVX2 a kernel's
  accumulators hold` (every case), `the host's budget › the register
  budget › a kernel's accumulators take at most half the registers` and
  `› the kernels the budget is checked on have each of its shapes`, `the
  host's budget › on the host a larger register file never holds fewer output
  lanes` and `› on the host a reduce of doubles over a stored axis of a
  multiple of 32 takes half the lanes of floats, in the registers floats
  fill`, over every recorded kernel and lorenz_simple's, on files of 16 × 16,
  16 × 32, 32 × 16 and 32 × 64; `hand_coded_optimizations ›
  the table's optimisations are the optimised kernel's`, the `cpu` (16 × 16)
  and `avx2` (16 × 32) cases; the Cpu_arch suite's `registers › are the
  count and bytes the arch names:` (every case) and the Cstyle suite's `the
  vector registers of a CPU target › are its arch's, whatever Clang is run:`;
  the Heuristic suite's `the host's budget › the register budget › r_128 on
  AVX2 reads 8 registers once its stored term is nested` and `› r_32_256 on
  AVX2 holds its sum unrolled whole beside its loop's`, `the host's lanes ›
  on the host a contraction beside a sum` (every case), `› on AVX2 a
  contraction of 8 terms beside a sum of 4 unrolls whole`, `› on a host that
  knows no registers a sum of 4 terms unrolls whole`, `› on AVX2 a
  contraction beside a remainder of` (every case) and
  `held_registers › on AVX2 the accumulators of two sums` (every case); the
  tolk bench's `host/*/heuristic` and `lorenz/*/heuristic` rows and rune's
  `Jit/matmul-plus-remainder-float32-64x4096-by-512` on fudge.

## D187. The host's stores take a full vector register

- **tinygrad:** `codegen/late/coalesce.py` `memory_coalescing`'s lengths (4 or 2
  elements of float32, float16, int32, uint32 and the 8-bit floats, 8 of float16
  under `ALLOW_HALF8`, none of the others, bytes included; D261 makes that 8 the
  renderer's, for copies into local memory).
- **tolk:** `Coalesce.memory_coalescing`, through `Renderer.registers`.
- **Differs:** where the renderer knows its vector registers, loads and stores
  of float64, float32, float16, int32, uint32, the 8-bit floats, int8 and uint8
  merge into accesses of a power of two of elements up to one register: 8
  floats, 4 doubles or 32 bytes in AVX2's 32-byte registers, 4 floats, 2 doubles
  or 16 bytes on SSE and NEON. Register memory follows D515 instead. A store of
  doubles or bytes merges so only when each value is a load, each a constant, or
  each a lane of an elementwise operation on vectors (D141); doubles and bytes
  computed lane by lane are stored one by one, as tinygrad stores them. Stores
  of bfloat16 and of integers of 16 and 64 bits merge so when each value is a
  constant or such a lane; booleans never do, which C computes as masks. A group
  of byte loads any of which a computation reads alone is not merged, as
  tinygrad merges no bytes: LLVM's load combine folds an or of bytes in
  descending addresses, from vector loads, into a byte-swapped load at the
  address of the first byte's vector, the wrong one where that byte is not its
  vector's first, so a compiled running sum of a widening bitcast of flipped
  bytes read a byte off; Clang merges bytes that feed one lane each itself. On
  the CPU device a buffer is taken to start on a boundary of that width (D54).
  Other renderers merge as tinygrad does, but where the renderer writes bytes as
  words (D482).
- **Reason:** (d): the host's contractions and lorenz_simple's step. Clang's
  straight-line vectorizer packs values into registers as wide as the stores it
  reads them from: a float32 matmul's inner loop with its 16 stores as `float4`
  takes 65 instructions and spills 11 values, as `float8` 31 and none, and a
  load as wide as a register feeds it whole: `tangent_products` replays in
  51.0-55.6 µs against 190.5-193.5 µs with loads of 16 bytes. Cost: a kernel
  whose loads of a register are read lane by lane into a reduce along them takes
  longer (`host/max_rows/heuristic` 2.8 µs to 3.4-3.5,
  `lorenz/r_128_16_3_4_4_3_3_400_400/searched` 6.53-6.60 ms to 7.22-7.28), kept
  because the gains are larger. Doubles computed lane by lane, merged, made
  Clang pack the computations behind them: rune's float64 normal sampler
  (`host/normal_f64/heuristic`, rune's compile bench `rng/normal-f64`) replayed
  in 26.8-28.2 µs against 13.8-14.1 stored one by one. Floats computed lane by
  lane keep the merge: lorenz_simple's two-sum kernel stores them, and runs
  2.99-3.15 ms with it against 3.50-3.62 without. Bytes: an MXFP4 code's byte
  feeds two lanes, so its loads reach Clang as a vector built with one `vpinsrb`
  a lane; merged, kaun's `Quant/host/mxfp4-product-1-token` takes 6.48-6.81 ms
  against 9.89-10.45. Only the loads were measured, so bytes computed lane by
  lane are stored one by one, as doubles are. Timed as in D186. A constant has
  no computation for Clang to pack, and without its straight-line vectorizer
  (LLVM 18 to 20) Clang writes the 8 stores of an unrolled fill one by one: the
  two tapes of 16000 int64 that a step of jera's
  `ode-path-tsit5-100-pendulums/grad` fills take 9.4 µs so and 3.3 a register at
  a time, the row 690 µs and 594 (fudge). Lanes of a vector
  are packed already, and stored one by one each is taken out of its register: stored a register at a time, jera's
  `linear-cg-poisson-256/compiled` takes 231 µs against 248 and
  `ode-solve-tsit5-1k-lanes-budget-10k/compiled` 906 against 1022, and of int64,
  rune's `Jit/sort-with-positions-4096` 60 against 79 and
  `Jit/top-k-4-of-512x32` 15.8 against 28.7; a uint8 sum of two matrices of 1024
  by 1024 takes 38 µs on one core against 146, and a fill 18 against 42 (mochi,
  to re-measure on fudge).
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** `rune jit › Numerics › a running sum of a widening bitcast
  gives eager's bits`; the Coalesce suite's `lengths › thirty-two byte loads
  each read by a computation stay apart, on` and `› eight consecutive stores
  fill registers of` (every case), `› eight consecutive stores of lanes computed
  apart, on 32 bytes, are` (every case, bytes included), `› thirty-two
  consecutive loads of bytes fill registers of` (every case), `› eight
  consecutive stores of constants fill registers of 32 bytes of`, `› eight
  consecutive stores of a vector's lanes fill registers of 32 bytes of` (every
  case), `› without known registers, byte loads stay apart, on` (every case) and `›
  without vectors of eight halves or known registers, eight halves are two loads
  of four`, and its kernels' goldens for SSE's 16 bytes; the Stage suite's
  `panels › on the host a decoded product loads its codes a register at a time`
  and `› on the host a decoded product computes the product of the decoded
  codes`; the tolk bench's `host/*/heuristic` rows and kaun's
  `Quant/host/mxfp4-product-1-token` and `Quant/host/routed-product-1-tokens` on
  fudge.

## D188. A host vector spans 64 bytes

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcasts of output axes by 3 or 4; the unroll of the last reduce axis, and of
  a second one when both are at most 3; the upcast by 4 of a kernel that has
  none).
- **tolk:** `Heuristic_host.host_vector_bytes`,
  `Heuristic_host.parallel_operations`, `Heuristic_host.upcast_vectors`,
  `Heuristic_host.stored_contiguous`, `Heuristic_host.pad_waste`,
  `Heuristic_host.upcast_contiguous` and `Heuristic_host.unroll_vector`.
- **Differs:** on the host a group of lanes computed as one vector spans 64
  bytes of its widest type, two registers of AVX2. A kernel with no reduce
  takes, after its masked axes, one upcast of its last output axis that 2
  divides, by the largest power of two, at most 16, that keeps its lanes
  within 64 bytes of the widest type it reads, writes or computes, and again
  while they have room: 16 float32 lanes, 8 float64, 32 float16. It takes
  none when each stored value that computes holds 5 arithmetic operations or
  more for each of its longest chain (a sine is one operation when the
  heuristic runs), or when it computes a type the target emulates. A reduce kernel's first
  upcast takes its stored axis to 64 bytes of its accumulators (D186). In a
  kernel that sums products, an access may read that axis apart when it reads
  the last reduce axis it reads at unit stride, as a matrix stored [out; in]
  is read by its product, or a row of MXFP4 codes by its bytes: its lanes
  along the axis are gathered by a transpose (D141), where every reduce axis
  after that one is short enough to unroll whole; or when it reads the sum
  only in blocks of at least 16 consecutive terms, as a row's scales are read
  once a block of 32 codes: the run of the last reduce axis it reads times
  the terms of the reduce axes after it whose loops run around it, whether
  the blocks are a quotient of one axis or an axis of their own, as Q8_0's
  are. A sibling sum's terms make no block: in x1 W1ᵀ + x2 W2ᵀ, W1's rows
  are read on every term of their own sum.
  Such a gathered axis takes one register of lanes, and the output axis the
  gathering accesses do not read, or read only as a quotient by d, as a block
  of d routed rows reads its expert's matrix, is then upcast by the largest
  power of two that divides each d and fits the budget: a product of float32
  operands both stored along its sum takes 8 rows by 8 columns, BLIS's
  micro-tile with its B gathered, and so do a prompt's blocks of 64 routed
  rows against their decoded experts. In
  a kernel that sums products, a stored axis whose largest power-of-two
  divisor holds fewer than 16 bytes of lanes is first padded to a multiple of
  16 bytes, where that adds at most a third of its extent: a head of 110
  floats to 112, 9 to 12; 36, runs of 4, is left. So are the rows the
  gathering accesses do not read and that no access reads as a quotient,
  where they are more than half the most the budget holds and not a
  multiple of it: padded to a multiple of it, they take tiles of 8 rows on
  AVX2 where they took 3, 2 or 1 rows that 4 does not divide (57 rows to 64,
  7 to 8, 17 to 24) and 4 rows by 16 columns that it does (12 to 16); 3 rows,
  half a tile, take one pass already and are left. A tile laid out for a panel
  (D348) fills a vector whether its columns are gathered or not. A padded
  row's loads read the last real row (D502). When
  the last reduce axis is at most 3 and wholly unrolled and the next one is
  larger than 3, the next is unrolled by the largest power of two that
  divides it and keeps the unrolled lanes within 64 bytes of the reduce's
  type, if the budget holds: 8 beside a pair of float32 lanes, 4 beside 3.
  The budget holds a conversion to 64 lanes, counted, where a float sum of
  products computes it a run at a time (D141), one that differs along the
  run's axis with all its lanes, at the run's lanes: gpt-oss's routed MXFP4 product
  then takes 4 experts by 16 rows, 8 of them gathered, unrolling 4 bytes of
  codes beside their pairs. Where output axes tie for the widest, the run
  takes the last of them, and the budget counts a conversion by runs only
  where it differs along each with all its lanes, else whole: it may count
  more lanes than the kernel computes (a product by a bfloat16 weight stored
  across the run, both output axes upcast by 8, counts its conversion at 32
  lanes where the kernel converts 8 at a time), never fewer.
  Counted by runs, host products over narrow operands unroll their sums
  further than when every conversion counted whole: 4 rows by 16 columns
  over 16 float16 terms unrolls all 16, 2 rows by 256 columns over 3
  bfloat16 terms its 3, and a rune product of 64 by 16 int8 terms by 256
  columns runs in 117 k instructions a call against 185 k, its first call
  (compiling) taking 50.4 M against 47.4 M; 64 by 8 bfloat16 by 256, 68 k
  against 95 k and 67.1 M against 51.9 M (callgrind on fudge, Clang's own
  time outside these counts).
  tinygrad upcasts output axes by 3 or 4 while 1024 elements remain and fewer
  than 32 lanes, by 4 a kernel that has none, and unrolls the next reduce axis
  only when it is at most 3 too. On 16-byte registers, SSE's and NEON's, a
  vector is four of them, unmeasured. Whether memory-bound kernels take lanes
  at all is open.
- **Reason:** (d). A padded axis: x [3328; 440] by 110, 50, 22 and 6 outputs
  ran 1.6 to 2.7 times as fast padded to 4 floats, by 9 and 25 (odd) 1.2 to
  1.5 times, at wastes up to a third; padding runs of 4 (36, 44, 100) to 8
  ran 0.64 to 1.0 times as fast (fudge, locked, P-cores 2 and 3, max of 3).
  Padded rows (fudge, locked, P-cores 2 and 3, median of two rounds): a
  bfloat16 product of 57 rows by [5120; 2880] ran 1.22 times as fast
  padded to 64, of 25 and 50 rows 2.12 and 1.77 times, the o projection of
  57 rows 1.29 times; AION's CPU embed and generate 1.45 and 2.33 times,
  gpt-oss-20b's 57-token prefill 1.04 times. With a padded row's loads
  ungated (D502), every row count past half a tile pays (fudge, locked,
  P-cores 2 and 3, against the rule above with gated loads, two rounds where
  two are given): a bfloat16 product of 5, 7, 12, 17, 20, 36, 57 and 100
  rows by [5120; 2880] ran 2.48, 3.47-3.49, 1.19, 2.89, 1.31, 1.43, 1.45-1.46
  and 1.52 times as fast, the o projection of 57 rows 1.49 times; AION's CPU
  embed, posterior and generate 1.22-1.24, 1.14-1.16 and 1.20-1.21 times;
  TESSERA's encode/medium 1.13-1.17 times, its other sizes unchanged. 3 rows padded to 8 ran 1.1 times slower (untimed), and
  are left.
  A gathered axis: x [3328; 440] by a matrix [1792; 440] took
  4 rows by 4 columns, whose vectors span half a register and whose
  transposes no rows share; 8 by 8 runs at 136.4 GFLOP/s on one P-core
  against 62.7 (fudge, locked, min of 5), the same bits, and a 4 by 16 tile,
  two registers a column, at 82.2. Elementwise kernels (RFC 0025's special functions, D141):
  lanes give the core independent chains while each waits on its latency, and
  computed as vectors (D141) they compile once; eight nested float64 sines
  over 1024 elements replay 1.25 times as fast at 64 bytes as at 32 and as
  with none (fudge, one P-core); 128 bytes replay a further 1.05 times at 1.6
  times Clang's time. A kernel whose operations already run 5 at a
  time gains nothing from lanes and pays for them in compile time (`lgamma`,
  `log_betainc` and its gradients; 5 was measured on an M1 Max's cores, to
  re-measure on fudge). Values are asked apart because stores share a loop
  (D137): weighed together, the 17 values of a Tsitouras step's pullback held
  11 operations a step and took no lanes, 6.3 µs against 2.8 with 4 of
  float64, and jera's `ode-path-tsit5-100-pendulums/grad` 594 µs against 530
  (fudge). A reduce
  kernel's stored axis at 64 bytes runs a float64 matmul in 70.8-73.7 µs
  against 96.9-97.3 µs at one register. nx.quant's MXFP4 product
  reduces over a byte axis and the pair of codes each byte holds; unrolled to
  a vector, the dense product of a checkpoint's codes ran 2.6-3.0 ms against
  6.7-9.8 ms on an M1 Max. kaun's `Quant/host/*` rows hold the MXFP4 products;
  the tolk bench's `host/sin_nested_8/heuristic` and
  `host/select_zero/heuristic` the elementwise kernels, and rune's compile
  bench `trig/sin-nested-8` their compile.
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** the Heuristic suite's `hand_coded_optimizations ›
  the table's optimisations are the optimised kernel's`: the host cases
  `exp_float`, `exp_double`,
  `add_half`, `add_uchar`, `cast_to_double`, `compare`, `add_24`, `add_17`,
  `wide_tree`, `long_chain` and every host case without a reduce, and
  `vecmat_decoded`, `gpt_oss_gate_up`, `routed_blocks`, `routed_tiles` and
  `experts_down`, and the gathered axes of `scores`, `scores_biased`,
  `scores_biased_first`, `matmul_256_kt`, `matmul_256_kt_128`, `matvec`,
  `matvec_tall`, `rows_m4`, `rows_m12`, `rows_m32`, `rows_short`,
  `routed_by_argmax`, `q8_0_blocks` and `gguf_mxfp4`, the padded axes of
  `heads_projection` and `heads_projection_biased`, on `cpu` and `avx2`,
  with `the host's budget › the register budget › r_128 on AVX2 reads 8
  registers once its stored term is nested`, `the host's decodes › on AVX2
  decoded rows that no tile of rows divides pad to tiles of 8` and `› on
  the host a larger register file decodes a value no more times` (whose one
  exception, 17 rows of a narrow float on 32 registers of 64 bytes, says
  why), and `the host's lanes › on AVX2 a recorded host kernel of few
  outputs takes its lanes` (`matvec_tall`), `› the lanes of a kernel without
  a reduce whose values hold` (every case), `› on AVX2 a host product whose
  conversion runs along its output unrolls` (both cases) and `› on the host
  a matrix read on every term of its own sum is not gathered`; rune's
  `Jit/linear-float32-3328x440-to-1792`; the tolk bench's `host/*/heuristic` rows
  and rune's compile bench `trig/sin-nested-8` on fudge. On rune: missing for
  a quantised product decoding a checkpoint's codes 16 at once on the host.

## D189. A sum gated on an index read at its range is not collapsed

- **tinygrad:** `codegen/simplify.py` (`pm_reduce_load_collapse`'s
  rule for a sum of a value gated on an index equal to the range), which
  substitutes the index for the range in the value whatever the index
  depends on.
- **tolk:** `Simplify.pm_reduce_load_collapse`, through
  `Simplify.load_collapse` and `Fusion.collapses`.
- **Differs:** the rule declines an index that depends on the range. Such an
  index, as `b[r]` in `sum over r of (b[r] == r ? x[r] : 0)`, selects any
  number of trips, so the sum is no value at one index, and substituting an
  expression of the range for the range does not terminate. tinygrad raises
  "graph_rewrite stalled" on that program (`(b == Tensor.arange(n)).where(x,
  0).sum()`); tolk raised `Invalid_argument`.
- **Reason:** (b): rune's lowering of a contraction cut into blocks
  (`Lower_reduce`), whose sum `Fusion.collapses` asks about selects by a
  stage read at the summed range.
- **Pinned by:** the Simplify suite: `pm_load_collapse › a sum whose index is
  read at its range adds each trip it selects`; on rune, `Lower_reduce ›
  contractions › contracting pairs in blocks give eager's integers and hold
  their bound`.

## D190. A Clang before LLVM 23 compiles for x86_64 without AVX-512

- **tinygrad:** `runtime/support/compiler_cpu.py` `ClangCompiler`'s x86_64
  arguments (`-march=<cpu>` and its features); `runtime/ops_cpu.py`
  `CPUDevice.__init__` (the CPU's arch, its machine and `native`).
- **tolk:** `Compiler_cpu.flags` (`fixed` and `avx512_off`), which
  `Compiler_cpu.clang` takes, and
  `Compiler_cpu.clang`'s refusal (`keeps_avx512`), with the release `Compiler_cpu.stated_release` reads from the statement
  `Compiler_cpu.version` asks for.
- **Differs:** under a Clang that states an LLVM release before 23, or
  Apple's, or that states none, an x86_64 arch's arguments end with
  `-mno-avx512f`, after
  `-march` and the arch's features, so they win over what `native` or the
  arch enables. Under LLVM 18, 19 and 20 and Apple's Clang 17,
  `-mno-avx10.1-512 -mno-avx10.1-256` come first. The code is AVX2's, of the
  same values. The renderer plans for AVX's 16 registers of 32 bytes at
  `x86-64-v4` too (D186), so such code does not spill; AVX-512's 32 wait on
  a measurement under LLVM 23. Where the macros Clang defines under these arguments
  still state AVX-512F, as LLVM 21's do for an arch or `native` that names
  AVX10.1, a compile raises `Compile_error`. LLVM 23 and later take
  tinygrad's arguments, as does every other machine.
- **Reason:** (b): rune's `Lower_real › kinds › sinh of every narrow float
  gives eager's bits`, and `atan`'s and `erf`'s, failed at bfloat16 on GitHub's
  x86 runners whose processor has AVX-512 (`x86-64-v4`), under Ubuntu 24.04's
  Clang 18.1.3 and on Windows: 65280 of 65536 elements differ, `sinh(0x1p-133)`
  compiled to `0x0p+0`. Before LLVM 23, x86's instruction selection writes
  the wrong truth table for a ternary logic instruction under a write mask
  when it moves its memory operand last (LLVM issue 157929, PR 209782:
  `VPTERNLOG231_imm8` and `VPTERNLOG312_imm8` had their bodies swapped). The
  kernel's last step, `isnan x ? x : (r & 0x7fffffff) | (x & 0x80000000)`,
  became `vpternlogd $184` over a broadcast `0x80000000` under the mask of
  `x`'s order, which computes `(r & 0x80000000) | (x & ~r)`, wrong for
  every `x` but a NaN or a zero, 254 and 2 of bfloat16's 65536 values, and
  0 where `r` is near `x`. Clang 18.1.8, 19.1.7 and Apple's 17.0.0 write it for that
  kernel; 21.1.8 and 22.1.8 write a correct sequence for it, but the wrong
  immediates for LLVM's own `avx512-vpternlog-commute.ll` cases
  `vpternlog_v16i32_231_rmik` and `_231_rmbik`, which 23.1.5 writes
  correctly. The masked forms exist only with AVX-512, so without it no
  Clang meets the defect. Disabling AVX-512 also keeps LLVM 18 off AVX-512's
  half arithmetic, on which Clang 18.1.3 and 18.1.8 crash in machine
  loop-invariant code motion compiling rune's cast kernel `E_21_230` (rune's
  `Lower_arith › casts give eager's values` at `(float16, 11)` failed so on
  runners whose processor states AVX10.1). AVX10.1 implies AVX-512, and under
  LLVM 18 to 20 disabling avx10.1-256 alone leaves it on: avx10.1-512, then
  avx10.1-256, then avx512f must go. LLVM 21's feature map applies AVX10.1
  after every other feature, so that neither its driver's options nor
  `-Xclang -target-feature -Xclang -avx10.1-512` disable an AVX10.1 that an
  arch or `native` names: Clang 21.1.8 for `x86-64-v3,avx10.1-512` writes
  AVX-512 code under `-mno-avx512f`. Since such code can be wrong, nothing
  compiles, and the error says to name a processor or level without the
  `avx10.1` feature or `native`, or to use LLVM 22 or later; rig names an x86 host by its level, never `native`. A Clang that
  states no release, such as one built on Clang that names itself, is taken
  at the release its `__clang_major__` names; one whose release is unknown,
  as for `Compiler_cpu.flags` of such a version, could be of any release, so
  AVX-512 is off.
- **Pinned by:** `Tolk.Compiler_cpu › flags › under LLVM 18, x86_64 ends by
  disabling AVX10.1 and AVX-512:` (every row), `› x86_64,native ends by
  disabling AVX-512 before LLVM 23 and under a Clang that names no release:`
  (every row, `clang version 18.1.8` among them) and `› another machine under
  LLVM 18 takes its own arguments alone:`; `Tolk.Compiler_cpu › the compiler
  proper › under a Clang that states no release, the release its macros name
  picks the options:`;
  `Tolk.Compiler_cpu › AVX-512 › a Clang that keeps AVX-512 on where flags turn
  it off compiles nothing, saying so:`, whose AVX10.1 rows Clang 21 refuses,
  and `› a loop of half casts compiles with AVX-512's half arithmetic on`, which crashes Clang 18 without the flags;
  rune's `Lower_real` tests above, on an x86 host with AVX-512 under a Clang
  before LLVM 23; for the register file, `Tolk.Cpu_arch › registers › are
  the count and bytes the arch names:` at `x86_64,x86-64-v4`.

## D191. A count reads no load, and leaves out no work an index waits for

- **tinygrad:** `renderer/__init__.py` (`Estimates.from_uops`): its range
  multiplier, which counts a bound that reads no range as the bound
  itself, and `ignore_indexing`, which leaves out every node that an index
  reaches.
- **tolk:** `Renderer.Estimates.of_uops`.
- **Differs:** a bound that reads a load and no range, as `j < x[0]`,
  counts at its greatest value, as one that reads a range does; tinygrad's
  count then reads the load. Every consumer evaluates a count from the run's
  variables alone, before the kernel reads memory: the search's compute
  filter, the DEBUG=2 report, and a host launch's blocks (D80). On a count
  that reads a load, tinygrad's `sym_infer` raises, and so did tolk's
  `Shape.sym_compile`. Without the arithmetic of indices, a count keeps what
  an `AFTER` orders an index after: a store in a branch (D563) indexes its
  buffer after the work it waits for, which tinygrad's walk leaves out. A
  branch counts as taken, as a gated access does, so both sides count of a
  selection that became two branches, though a thread runs one: a float32
  contraction into 8 groups counts 2% more bytes than it moves.
- **Reason:** (c): a host launch takes its blocks from the count (D80),
  when it is linked, before the kernel reads memory; work left out takes
  blocks from it.
- **Pinned by:** the Renderer suite: `Estimates.of_uops › counts a range
  bounded by a value loaded outside any range at its greatest
  trips` and `› ignore_indexing counts the work that an index is ordered
  after`; the Tolk_engine suite: `a kernel whose estimates fit no int ›
  splits and runs, its loop bounded by a value loaded outside it`; the Search
  suite: `beam_search times › times candidates whose estimated operations fit
  no int`.

## D192. A call that accesses LOCAL memory is ordered by barriers

- **tinygrad:** `codegen/__init__.py` (`_is_local_store`,
  `add_raw_barrier` and `add_war_barrier`), whose walks of an AFTER's
  dependencies and of a loop's body do not enter call bodies.
- **tolk:** `Codegen.local_buffers`, which
  `Codegen.add_raw_barrier` and `Codegen.add_war_barrier` take.
- **Differs:** a call whose body, or a body that body calls, stores to LOCAL
  memory writes each of its LOCAL arguments' buffers, and one whose body
  loads from LOCAL memory reads them. A read of LOCAL memory ordered after
  such a writing call waits at a workgroup barrier, and a loop that writes a
  LOCAL buffer and reads it, by a store and a load of its own or by such
  calls, ends each trip with one. A body lowered alone orders only its own
  accesses. tinygrad's kernel reads before other threads' calls have written,
  and a trip writes before other threads' calls of the trip before have read.
- **Reason:** (e): a thread that reads an element another warp's call
  writes reads it unwritten; without the barrier, one run in three on
  fudge's RTX 5000 read wrong values.
- **Pinned by:** the Codegen suite: `calls in a kernel › a kernel reads
  what a call writes to local memory after a barrier`, `› a loop whose call
  writes local memory the loop reads ends with a barrier`, `› a loop whose
  call reads local memory the loop writes ends with a barrier`, `› threads
  read what other warps' calls wrote to local memory, on CUDA` and `› calls
  read what other warps wrote to local memory, on CUDA` (both skipped
  without a CUDA GPU).

## D194. A running operation scans chunks of 16 at every level

- **tinygrad:** `mixin/op.py` `_split_cumalu` (past 512 elements, chunks of
  256, the first padded before, scanned by windows, then the chunks' last
  elements scanned by one window each).
- **tolk:** `Shape.split_cumalu` and `Shape.cumalu`.
- **Differs:** past 16 elements an axis runs in chunks of 16 from its first
  element, and the chunks' last elements run through the same scan again,
  chunked in turn past 16 of them. The first stage runs over the axis's full
  chunks alone, whose loads are those of whole rows, and a tail of fewer
  than 16 elements runs as a chunk of its own, padded after, joined to them
  by the operation with its identity; the later stages, 16 times smaller,
  pad their last chunk after. An element's chunk at each stage, and so the
  order of its operations, depends on its index alone, but for operations
  with the identity, which change only the sign of a zero sum or a float
  maximum's result at a NaN (`Op.Max` gives it in its operands' order): the
  running operation of a prefix of the axis is the prefix of the axis's, bit
  for bit, as nx.mli promises of `Nx.cumsum`, whose sum of `-0` terms rune
  makes `+0`; rune computes extremes over integer keys. Padded after at the
  first stage, a chunk's loads would be gated each by its own element, which
  the host kernel loads one at a time. Each element reduces a window of at
  most 16 elements and combines once per stage, a tail's elements once more
  in the first and stored for that (D722), so the work is linear in the axis:
  estimated
  (`Hcq2.estimate_uop`) at 6 operations an element over 65536 float32
  elements against tinygrad's 285, whose window is 256 elements, or the whole
  axis below 513. An axis of `n` elements takes about `log₁₆ n` stages.
  Values are a reassociation of the same terms: integers, booleans and
  extremes are unchanged, and a float sum or product of `n` terms keeps
  rune's bound of `γ(n - 1)`.
- **Reason:** (e), the chunks aligned from element 0: a running operation's
  prefix is the prefix of the axis's, bit for bit, as `Nx.cumsum` promises;
  padded before, an element's chunk moves with the axis's length, and a float
  sum of a prefix rounds otherwise. (d), the chunks of 16 at every level:
  compiled running sums, `Nx.cumsum` under `Rune.jit`, as norn's nested
  sampling's error estimate takes, and rune's lowering of an extreme's
  position and of segments' starts (`Lower_reduce`). On fudge, chunks of 16
  took float32 over 100 × 400 in 55-66 µs against tinygrad's 2.75-5.00 ms
  (both padded before), and aligned chunks take it in 44-59 µs against
  44-47 µs for chunks padded before with one window up to 32 elements; 16 was chosen among 8,
  16, 32, 64 and 256, as fast as 8 and a stage fewer.
- **Pinned by:** rune's `Lower_reduce › work › a running sum's work per term at
  most doubles from 32 to 65536 terms` and `› scans › running scans along long
  axes give eager's values`; `rune jit › Numerics › a running operation's
  prefix is the prefix of its result`, on the host and, in `Rune.jit on a GPU`,
  on the GPU; the Rangeify suite's `long_cumsum`, `windowed_chain` and
  `windowed_scaled_long` kernel goldens, and
  the Codegen and Heuristic suites' `cumsum` kernels; on fudge, rune's bench
  rows `Jit/cumsum-float64-100x50500`, `Jit/cumsum-scaled-float32-100x400`,
  `Jit/cumsum-neg-log-uniform-8x1024`, `Cuda/cumsum-float32-100x400`,
  `Cuda/cumsum-float32-8x1024` and `Cuda/cumsum-float32-100x50500`.

## D195. Clang reinterprets a vector's bits by a vector cast

- **tinygrad:** `renderer/cstyle.py` `base_rewrite`'s `BITCAST`
  (`__builtin_bit_cast(T, (S)(x))` for every value).
- **tolk:** `Cstyle.clang_vectors`'s bitcast rule and `Cstyle.byte_mask`.
- **Differs:** on Clang, a bitcast between vectors, the host's lanes of
  D141, is the C cast `((T)((S)(x)))`, which reinterprets the bits of a
  vector of one size as another's, and a mask of one-byte lanes is read as
  signed chars by that cast. A bitcast with a scalar side stays
  `__builtin_bit_cast`. Each lane holds the same bits either way. Of the 339
  kernels of rune's compile bench, the 61 with a vector bitcast compile to
  the same object but two, whose vectors of 3 lanes Clang pads to 4 in
  memory: `__builtin_bit_cast`'s temporary copies the padding lane, and
  their instructions differ in order and by up to 7 of 4520.
- **Reason:** (d): rune's compile bench row `special/betaincinv-grad-f64`.
  Clang writes `__builtin_bit_cast` of a vector as a store and a load of a
  temporary; the row's one kernel, with 2495 vector bitcasts, spent 5.2 of
  Clang's 6.2 s of CPU removing them, and 0.08 s with casts.
- **Pinned by:** the Cstyle suite's `render › writes each recorded kernel as its golden states ›
  clang_vector_bitcast.golden` and `› clang_vector_byte_mask.golden`, and every host golden
  with a vector bitcast; rune's compile bench row `special/betaincinv-grad-f64`,
  its fudge baseline pending the scheduled re-record.

## D196. A schedule's host kernels compile in one run of Clang per domain

- **tinygrad:** `codegen/compile.py` `lower_and_compile` (each kernel's
  program, `to_program`, made apart on its pool's workers);
  `codegen/__init__.py` `do_compile` and `renderer/__init__.py`
  `Compiler.compile_cached` (one source at a time);
  `runtime/support/compiler_cpu.py` `ClangCompiler.compile` (a `clang`
  process per source, from standard input).
- **tolk:** `Codegen.to_programs`, which `Compile.lower_and_compile` calls
  for every kernel; `Shared_compiles.compile`; `Renderer.Compiler.batch` and
  `Renderer.Compiler.compile_all`; `Compiler_cpu.clang`'s `compile`, with
  `Compiler_cpu.cc1` and `Compiler_cpu.compile_files`.
- **Differs:** up to `PARALLEL` workers on `Worker.map` each take the
  kernels a schedule lacks, those `Codegen.read` does not find, and before
  them the programs that its launches in instructions call, one at a time,
  to lower and render until none is left, then compile their sources,
  each compiler's in one call (`Renderer.Compiler.compile_all`). A text
  two workers render, from kernels of two keys, is compiled by the first to
  reach its compile, and the other waits for its binary, compiling the text
  itself if that compile raised; tinygrad's workers each compile it unless
  the disk cache holds it when they look. Clang serves it with one run of its compiler proper (`clang -cc1`, the command
  Clang states for the options with `-###`, its IR verifier on, D275), each
  source the file `-` of a directory of its own, after a line marker that
  names it `<stdin>`, the files named in a response file. Each object is the
  one Clang's driver makes of the source alone from standard input, so the
  cache keys, tables and entries are unchanged. When a kernel asks for a
  beam search, each kernel compiles alone, in order. Only the compiler
  proper's own command saves the starts: Clang's driver starts a process for
  each of several sources (`clang -c a.c b.c` costs as many starts as
  `clang -c` per source).
- **Reason:** (d): rune's compile bench rows `scan/tridiagonal-100`,
  `devices/partials-16` and `model/schools-start`, which compile 38, 38 and
  26 host kernels, most under 8 KB, where Clang's start dominates. On fudge
  tridiagonal-100's 38 kernels took 1.31-1.38 s of CPU as 38 runs and
  0.54-0.56 s as one run of the compiler proper, and at fudge's default
  `PARALLEL` of 14 a schedule's kernels make at most 14 runs. A text
  compiled once across workers: (d), its time to measure on fudge, with no
  bench row yet: tessera's cold training step compiled 5 of its 165 sources
  twice at 2 workers, each a compile that makes a binary already being
  made.
- **Pinned by:** the Compiler_cpu suite's `several sources › each object is
  the one its source compiles to alone` and `› a rejected source among
  others raises its own diagnostics`; the Renderer suite's
  `Compiler.compile_all › compiles the sources the table lacks in one call,
  each once`, `› calls nothing when the table holds every source`,
  `› raises for the first source the toolchain rejects, keeping those before
  it` and `Compiler.compile_cached › behaves as a table of binaries`; the
  Codegen suite's `programs are kept › to_programs makes each kernel's program,
  compiled in at most a list per domain`, `› to_programs on one domain compiles
  every source in one call`, `› to_programs compiles once a text two domains
  render` and `› to_programs raises for a text two domains render that is
  rejected`; rune's compile bench rows above.

## D197. A program key orders commutative index operands by the kernel's ranges

- **tinygrad:** `uop/symbolic.py` `commutative` (orders the two operands of a
  commutative index operation by `tuplize`, a range's number among it);
  `codegen/rangeify.py` `split_kernel` (numbers a kernel's ranges from 0 after
  the symbolic rules ran over the whole graph); `codegen/__init__.py`
  `to_program_key` (keys a program by its kernel's `ast.key`).
- **tolk:** `Program_key`, which `Codegen.program_key`,
  `Codegen.to_program` and `Codegen.read` read.
- **Differs:** codegen orders the operands of each commutative index
  operation of a kernel by the kernel's own range numbers, as the symbolic
  rules order them, then keys that kernel and makes its program from it.
  Two kernels that differ only in the order the whole graph numbered their
  ranges are one kernel: one key, one source, one program, which computes
  either. The key cannot map two sources to one binary: it reads the very
  kernel the source is rendered from, and the disk cache keeps a binary by
  its source. The schedule's kernel itself is tinygrad's.
- **Reason:** (b): rune's compiled programs over several devices
  (`Pieces.split`) put every device's kernels in one graph, where one
  device's scan of its tile numbered its ranges in the other order: a
  cumulative sum over an axis cut across 2, 4, 8 and 16 software devices made
  5, 7, 8 and 7 programs, against rune's promise that they do not grow with
  the devices (D170).
- **Pinned by:** the Codegen suite: `programs are kept › kernels share a
  key where they render one source, as a sum of ranges in either order
  does`; rune's `Rune.jit over several devices › several devices › partials › a
  fold, scan, gather or scatter over a cut axis gives eager's bits in programs
  that do not grow`.

## D200. A tensor core's row upcast keeps a warp within a run of rows

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`
  (a tensor core upcasts the core's M range by the first of 5, 4, 3 and 2
  that divides it).
- **tolk:** `Heuristic.tensor_cores`, through `Heuristic.within_run` and
  `Heuristic.owner_run`.
- **Differs:** where the operands of the core's product read its M range
  only as its quotient by `d`, as blocks of `d` rows read their expert's
  matrix at `owner[r / d]`, and the first candidate dividing M would make a
  warp of tiles cross a run of `d` rows, M takes the first candidate
  dividing it whose warp, the core's tile times the upcast, divides `d`.
  Where none does, the operands read M otherwise, or the core padded M,
  tinygrad's candidate stands, and where tinygrad takes none, none. The
  rule takes M alone: rows routed onto the core's N cross runs as before.
- **Reason:** (d): a warp whose rows cross runs loads a tile of each run's
  matrix. rune's routed product (`Lower_reduce`) takes blocks of 64 rows, so
  the rule fires where the block count is a multiple of 5: gpt-oss-20b's
  experts at a prefill of 536 tokens (65 blocks), the former
  `GptOss/experts-at-prefill-536` (random weights), took 3.02 ms a layer on
  fudge against 6.96 ms without it (upcast 4 against 5). At blocks of 16 rows
  no candidate keeps a warp of 16-row tiles within a block, so tinygrad's
  candidate stands; an upcast of 5 over blocks of 16 is not measured.
- **Pinned by:** the Heuristic suite: the `routed_run_16`, `routed_run_32`,
  `routed_run_64` and `routed_run_128` cases on each renderer, and `a core's
  warp holds rows of one run where an upcast of the core's rows keeps it in
  one`.

## D201. A search's samples start from a clean, cold cache

- **tinygrad:** `codegen/opt/search.py` `_time_program` (asked to clear the
  L2 only where the device has `invalidate_caches`, NV's) and
  `engine/realize.py` `time_call` (invalidates NV's caches before each
  sample, and elsewhere realizes a tensor of 4 MB, which the search never
  asks for): CUDA, AMD, Metal and the host time warm.
- **tolk:** `Tolk_engine.scrub` (`device_scrub`, `scrub_kernel`,
  `cache_bytes`) and `Tolk_engine.time` (`read_scrub`); rune's
  `Compile.search`; `Rig.cache_bytes`.
- **Differs:** a search makes, beside the slots it times on, a scrub: for
  each device that runs the kernel and whose driver states its last-level
  cache's bytes, a buffer of twice those bytes, written once, and a kernel
  that reads it. Before each sample, outside its time, the kernel reads it
  and the time waits for the read. Where the scrub does not fit in memory,
  rune's search times warm. A read leaves clean lines, so the timed kernel
  finds none of its buffers cached and no line to write back. The drivers
  that state the size are CUDA, NV, AMD through amdgpu and the host; a Metal
  device and an AMD GPU over PCI are timed warm.
- **Reason:** (c): `Search.beam_search` promises each sample from cold
  caches where the device can, and rig gives no flush on CUDA, its default
  path on fudge, while AMD's L2 is invalidated on every submission and its
  memory-side cache is not; a read reaches every driver. A warm search times
  a state a model's run rarely gives a kernel whose operands other kernels
  evicted: on fudge's RTX 5000 Ada, before this change's floor, cold searches
  picked programs 1.09-1.85x faster from memory on `matmul_half_1024`. A write would leave the cache
  dirty, and a search timed after one picked a program 1.48-1.51x slower from
  a clean cache; a fill of the cache's own 64 MiB left 4 of 19 rows warm, by
  where their buffers lay, and 128 and 256 MiB evicted every row. The read costs about 0.25 ms a sample.
- **Pinned by:** the Tolk_engine suite's `timing › a time with a scrub
  reads it before the run` (the host, a software device, and CUDA, NV and AMD
  where present); rig's tests of `Rig.cache_bytes`. Whether the read leaves
  the cache cold no test times, since on a GPU other processes share a warm
  sample is not reliably warm; a bench row of a searched program would flap
  with the search's pick, so none holds it.

## D220. A loop's bound may be loaded, and no axis it reads runs as lanes or launches

- **tinygrad:** `uop/spec.py` `spec_shared` (an AFTER of a scalar or a
  computed value, a LOAD's among them, after any dependencies, which
  `spec_program` includes), which `codegen/__init__.py`
  `full_rewrite_to_sink` checks under `SPEC`, 1 by default;
  `codegen/late/linearizer.py` `add_control_flow` (wraps a nested loop's
  bound in an AFTER of the range or loop end it follows);
  `codegen/opt/postrange.py` `convert_weak_to_global`, `upcastable_dims` and
  `apply_opt`.
- **tolk:** `Spec.program`; `Postrange.Scheduler.read_by_bounds`,
  `upcastable_dims`, `apply_opt` and `convert_weak_to_global`;
  `Ops.known_at_launch`, which `Blocks.split` (D80) and
  `Renderer.Estimates.of_uops` (D191) read; `Heuristic.streams`.
- **Differs:**
  - a loop bounded by a load, as `j < x[i]`, compiles: a program's Spec
    accepts an AFTER of a scalar LOAD whose dependencies are ranges and loop
    ends, the linearizer's edges; a graph's Spec refuses one, as tinygrad's does. An AFTER of a
    load and a store is refused, where tinygrad's Spec accepts an AFTER of
    any scalar value: the linearizer orders the AFTER, not the load it holds,
    which would read before the store;
  - an axis that a range's bound reads, through a load or not (`j < i + 1`),
    is not upcastable, and an upcast of it is refused, where tinygrad makes
    the bound a vector that C compilers reject: a loop has one count of trips
    per thread;
  - a group and a tensor core are refused on a kernel where a range's bound
    reads an axis, since a group's barriers need every thread of the
    workgroup to run the same trips, and the heuristic streams no
    contraction there;
  - a weak range whose bound reads a range or memory, through a load or a
    bare index, as a scheduled kernel reads it, is neither made global nor
    split into host blocks, where tinygrad makes it global: a launch computes
    its counts before the kernel reads memory. An effect the bound is ordered
    after is no part of it. The estimates (D191) take the same test of a
    bound.
- **Reason:** (c): tolk's own interface builds such a loop, since
  `Ops.range` takes any bound and `Shape.shrink` any size, a loaded one
  included, and a graph that interface accepts must compute; without this,
  one with a loaded or row-dependent bound fails at Spec, at the C compiler
  or at launch.
- **Pinned by:** the Tolk_engine suite: `loops bounded by a loaded value`,
  on the host and each GPU present (CUDA and NV on fudge), every test. The
  Ops suite: `known_at_launch › is true of the ranges whose bound reads no
  range and no memory`. The Postrange suite: `loops bounded by an axis`, and `axes.tolk`'s
  `padto_reduction_bound`. The Spec suite: `verdicts.tolk`'s `a load after a
  store`, and `verdicts.golden`'s `an int32 load after a range` and `a range
  bounded by a load after a range`. The Codegen suite: `a loop whose bound reads memory stays a loop
  of a kernel on threads`.

## D230. A GPU kernel decodes a value R rows read at most ceil(R / 16) times

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`
  (tensor cores at `TC_OPT` 0, upcasts of output axes by 3 or 4) and
  `codegen/opt/postrange.py` `_apply_tc_opt` (a core pads only at level 2);
  it streams nothing (D89) and states no bound on how often a kernel decodes
  a value its outputs share.
- **tolk:** `Heuristic.stream`'s upcast of the reuse ranges,
  `Heuristic.hand_coded_with`'s `core_first` and late stream,
  `Heuristic.padded_within`, `Heuristic.core_fits` and `core_rows` under
  `~decoded`, and `Loops.core_product`.
- **Differs:** on a GPU, a decoded operand (D163) that a stream would read,
  the operand of least reuse, whose `R` outputs along one axis read it at
  one index:
  - past one row, takes a tensor core of its types before a stream. Past
    `upcast_max` (16) rows the core's pad of the axis the operand does not read
    is not counted against D491's 6/5, only PADTO's bound; up to 16 it is, so 12
    rows, which pad CUDA's 16 by 4/3, stream, and 14-16 take the core on its M.
    7-8 rows fit only CUDA's N tile of 8, which the core's three candidates
    reach over one reduce range, as Q8_0's partial form, or over two where K
    takes the last; tinygrad's MXFP4 graph, whose last range is a code
    byte's 2 halves, streams them where `core_fits` names a core. On
    sm_80 and sm_89 the staged tile's pad of N falls on a range of one
    trip, which staging refuses, so such a core runs unstaged. Pads of its
    own axes and of K count at any reuse;
  - with no such core, streams up to 16 rows in one pass, past them in
    `ceil(R / 16)` passes, the axis padded where they do not divide it.

  `core_fits` and `core_rows` take whether each factor is decoded, in the
  product's order, and decide by the heuristic's own rules
  (`Heuristic.streamed`, `core_from` and `pad_shared`): a core past 1 where the
  factor that streams is decoded, the first at a tie, and the pad of an extent
  past 16 that no decoded factor reads uncounted, so that rune writes such rows
  of a Q8_0 matrix in the partial form a core takes, and `Loops` gives a product
  of a decoded factor a kernel of its own where the core takes it (D137).

  A core decodes a value once a tile of its rows where its floor (D175)
  refuses their upcast, and once in each lane its fragment holds it (two on
  RDNA3). The host shares its decodes as its registers allow (D92).
- **Reason:** (d): each pass decodes and reads the operand again, and a
  padded core decodes it once; on fudge, MXFP4 products of 17 and 32
  bfloat16 rows run on the core at under half the stream's time, which
  tinygrad's heuristic exceeds 60-fold. Up to 16 rows a stream decodes once
  too, but multiplies each row on its lanes where a core does it in one
  instruction: 16 rows of MXFP4 and Q8_0 run 0.53 and 0.88 of the stream's
  time on the core.
- **Pinned by:** the Heuristic suite's `a GPU kernel decodes a value R rows
  read at one index at most ceil(R / 16) times its core's copies` (1 to 512
  rows of bfloat16, half and float32 on the CUDA, RDNA3, RDNA4, CDNA and
  Metal renderers), `a decoded product's optimisations keep its writes`
  (17 and 19 rows on a core, 64 float32 rows streamed), `core_fits › names
  the decoded products the heuristic takes a core of` and `core_fits › names
  the products of stored and decoded factors the heuristic takes a core of`
  (both factor orders, ties, one and two decoded factors); the Rangeify
  suite's `get_kernel_graph › products a core takes`, `products of 24 rows
  by codes of 64 run a kernel each` to `products of codes of 17 by codes of
  64 share one kernel`; the Heuristic suite's `a decoded operand of up to
  16 rows takes a core that holds them` (12 and 16 rows on five
  renderers), `core_fits › names the decoded products the heuristic takes a
  core of` (1 to 512 rows, 7-8 on CUDA streamed where it names a core) and `a
  contraction streams up to a reuse of 32, before a tensor core` (decoded blocks
  of 16 on a core); rune's GPU suite's `a Q8_0 product's rows take a tensor core
  where core_fits holds`; kaun's
  `Quant/cuda/mxfp4-product-of-16384-{7,8,12,14,16,17,32}-bfloat16-tokens`,
  `-64-float32-tokens` and
  `q8_0-product-of-16384-{7,8,12,14,16,17,32}-bfloat16-tokens`.

## D235. A tensor core's lanes are a warp of its threads

- **tinygrad:** `codegen/gpudims.py` `group_gpudims` (lays a kernel's warp
  and local ranges on the thread axes whatever its tensor cores need), and
  `codegen/simplify.py` `mark_range_mod` and `pm_split_ranges` (split a
  local range, never a warp, by its divisions, the most significant part
  taking the first thread axis).
- **tolk:** `Gpudims.group_gpudims`, through `check_lanes`.
- **Differs:** a kernel holding a tensor core of more than one thread raises
  `Invalid_argument` unless its first thread axis is a warp range of that many
  threads. A product's fragments are laid out by the hardware's lane, the
  thread's index within its warp, so the kernel's own lane index must be it,
  which only a warp range on the first axis gives. tinygrad's optimiser makes
  that range; a kernel written by hand may number its lanes with a local
  range instead, and tinygrad then computes another product: a local range
  of 128 threads read as `t // 32` and `t % 32` splits into those two parts,
  the warp's index takes `threadIdx.x`, and each lane reads another lane's
  elements.
- **Reason:** (e).
- **Pinned by:** `Tolk.Gpudims › group_gpudims › a tensor core's lanes › are
  refused from other ranges` and `› are a warp of its threads on the first
  thread axis`; on CUDA, `Tolk.Codegen › tensor cores written by hand › a
  warp per product, lanes a warp range, gives each warp's exact product`.

## D236. A bitcast that changes a vector's lane count stays whole

- **tinygrad:** `codegen/__init__.py` `do_stack_wmma` (replaces a tensor
  core's operand by the stack of its lanes) and `uop/movement.py`
  `mop_cleanup` (folds that stack back to the operand), so that a bitcast
  operand that changes the lane count, such as four words read as eight
  bfloat16, rewrites forever; `renderer/cstyle.py`
  `CUDARenderer.string_rewrite` (renders a bitcast with its scalar types, so
  that a bitcast of a vector does not compile).
- **tolk:** `Codegen.do_stack_wmma`, which keeps such a bitcast whole;
  `Cstyle`'s base rewrite renders a bitcast with each side's vector type on
  CUDA, which has no rule of its own.
- **Differs:** a tensor core takes such a bitcast as the vector it is, and
  CUDA renders it `tg_bitcast<nv_bfloat168>((uint4)(...))`. A scalar bitcast
  renders unchanged. tinygrad does not terminate on these kernels; tolk
  computes the right product.
- **Reason:** (e).
- **Pinned by:** `Tolk.Codegen › tensor cores written by hand › a tensor
  core's operand bitcast from words lowers for CUDA`, which needs no GPU; on
  CUDA, `› a warp per product, lanes a warp range, gives each warp's exact
  product`, whose rows with words read each fragment as words bitcast to
  bfloat16, and `› a bitcast of words to bfloat16 lanes takes each word's low
  half first, on CUDA`, and on the host.

## D238. A tensor core says whether its accumulator chains

- **tinygrad:** `renderer/tc.py` `TensorCore`, whose fragments hold the
  fact and whose comment states that the k bits may be permuted, identically
  in A and B, with no function that answers it.
- **tolk:** `Tc.chain`, `Tc.transpose`.
- **Differs:** `Tc.chain x y op` says whether `x`'s accumulator is `y`'s
  operand `op` without leaving its lanes, the permutation of `K` that takes,
  and whether both accumulators hold the same lines in each lane.
  `Tc.transpose tc` is the core of `Dᵀ = Bᵀ Aᵀ + Cᵀ`, which a program
  computes by giving `tc` its operands in the other order: an accumulator
  that chains only as `B`, as RDNA 4's and CDNA's, chains as `A` in the
  transposes.
- **Reason:** (b): rune's `Lower_attention`, the fused attention lowering,
  reads it to chain the scores' accumulator into the values' product, and
  takes a core that chains as `B` transposed.
- **Pinned by:** `Tolk.Tc › chain › chains a core's accumulator into itself
  as its fragments allow`, per shipped core, and `› chains iff some
  permutation of K reads the accumulator in place, and the chain reads it so`,
  against every map of the moved bits over every pair of shipped cores;
  `Tolk.Tc › transpose`, over every shipped core and every pair of each
  target's cores.

## D202. A join keeps its dependencies, and holds the state under it

- **tinygrad:** `uop/symbolic.py` `symbolic`'s ordering rule: an `AFTER`
  keeps among its dependencies only effects, ranges, ends, back edges,
  linears and stages, and replaces any other by its sources, an `AFTER`
  included. `x.after(y')`, where `y'` is `y` once assigned, becomes `x` after
  `y`'s kernel, which `codegen/__init__.py` `create_schedule` reads as a
  state of `x` that `y`'s kernel writes.
- **tolk:** `Shape.symbolic`'s ordering rule; `Ops.is_join`;
  `Prepare.sequence`; `Schedule.value_state`, `Schedule.swap` and the waits
  of `Schedule.relation`; `Rangeify.unjoin` and `Rangeify.add_argument`.
- **Differs:** an `AFTER` of global storage stays among an `AFTER`'s
  dependencies. An `AFTER` whose dependencies are all `AFTER`s is a join:
  it names no state of its own and holds the value of the state under it.
  `Prepare.sequence` replaces a join by that state (D473): its reader reads
  the state and waits for the state's writers, and the effects the join's
  dependencies reach still run, where the states they name order them, and
  an effect that reads the join runs after them, so it is no second write
  over a state they made (D474). A write over a join is a write over
  that state. In a kernel graph `Schedule.create_schedule` is given, a
  source read through joins reads the state under them, and its reader
  waits for that state's writers and for what each join waits for; the copy
  of a read through a join goes under the join, which keeps its waits; a
  kernel's parameter for storage read through a join is the state's, its
  call's argument waiting for the join's dependencies. Afters of registers
  and local memory still flatten, so no kernel's source changes: the
  goldens of every module regenerate unchanged.
- **Reason:** (e). Flattened, a reader of `x` once assigned, joined after
  `y`'s assign, did not wait for `x`'s assign and read `x` before it; a
  reader of `x` as it was, joined after a kernel that reads `x` once
  assigned, was not copied and read `x` after the assign. Both gave wrong
  values, and a kernel storing into `x` a value read through a join of `x`
  raised, as did one reading two joins over one state.
- **Pinned by:** the `Tolk.Schedule` suite: `create_linear_with_vars › joins › a
  reader of a join waits for the writer of the state it holds`, `› a reader of a
  join of an overwritten state reads it as it was`, `› a write over a join runs
  after the readers of the state it holds`, `› two joins over one state are no
  two writes` and `› a store reading its destination through a join takes it
  once`; and the programs `read_join_of_assigned` and
  `read_join_of_overwritten`, their recorded schedules, linears and values
  (`create_linear_with_vars › writes what each recorded program's tensors
  compute`).

## D250. Two stores of one value into one storage are two states

- **tinygrad:** `codegen/prepare.py` `earliest_rewrites` (removes two STOREs
  that store the same thing to the same place, for `test/null/test_schedule.py`
  `TestSchedule.test_dedup_assign`), which rewrites `a1.after(a1.store(v))`,
  where `a1` is `buf.after(buf.store(v))`, to `a1`: the program's second state
  becomes its first. A loop of a call that writes the second state and reads the
  first then takes one state at both arguments, and its schedule passes the call
  the storage at both, so the loop would read what each trip left (tinygrad
  renders no loop of a call, and runs none). Without the rule, the loop runs
  after the second store and before the overwrite of the first, a cycle, which
  tinygrad refuses (`codegen/__init__.py` `create_schedule`).
- **tolk:** `Prepare.earliest_rewrites`, which has no such rule.
- **Differs:** a store of the value the store before it stored into its
  storage runs, and the state it makes is a state of its own, after the one
  it overwrites. A call or a loop given both states reads each as the program
  names it. The cost is a kernel for each repeated store: the program of
  `test_dedup_assign` runs two stores where tinygrad runs one.
- **Reason:** (e). With the two states one, the loop above is given one state
  at the argument it writes and at one it reads, and reads at the second, as
  such a loop does (D160), the state each trip leaves, where the program reads
  the first state as it was: tolk computed `[24, -8, 48, 16]` for `[18, -6,
  36, 12]`.
- **Pinned by:** the `Tolk.Schedule` suite: `create_linear_with_vars › writes
  over states › a loop given two states of one value reads the older as it was`,
  and `› a schedule writes what its tensors compute`, whose programs repeat
  their statements, constants included; the `Tolk.Prepare` suite:
  `prepare_rangeify › from the leaves up › two equal stores into one storage are
  two states`.

## D255. A kernel whose loop's bound reads memory is not searched

- **tinygrad:** `codegen/opt/postrange.py` `apply_opts` (searches every
  kernel under BEAM); `codegen/opt/search.py` `beam_search` (times it on new
  buffers, their contents unspecified, and each variable at the middle of
  its bounds).
- **tolk:** `Postrange.apply_opts` (`bound_by_memory`), `Ops.bound_loads`.
- **Differs:** a kernel with a loop bounded by memory, read through a load
  or a bare index, as `j < x[i]` (D220), takes the heuristic's optimisations when a search is asked for, as
  without one. tinygrad refuses such loops.
- **Reason:** (e), following D220: the trips such a loop runs are what
  memory holds, which no sample the search makes knows. On unspecified bytes
  a search timed up to 2^31 - 1 trips a thread for an `int32` bound, each
  candidate for minutes or more, measured whatever the memory's last user
  left, and kept its choice in the disk cache keyed by the kernel alone. A
  call's own values are not the search's: it runs while the program
  compiles, and its choice serves every later call. Zero bytes usually give
  no trips, so the search would rank the kernel without its loop. No stated
  count fits every bound: the middle of an `int64` bound clamped at 0 is
  2^62.
- **Pinned by:** `Tolk.Search on the host`: `a kernel whose loop's bound
  reads memory is not searched, and takes the heuristic's optimisations`,
  through a load and an index.

## D210. A GPU merges bfloat16 accesses as float16's

- **tinygrad:** `codegen/late/coalesce.py` `memory_coalescing` (a GPU merges
  adjacent accesses of `float`, `half`, `int`, `uint` and the 8-bit floats into
  vectors of 4 and 2, and leaves `bfloat16` scalar); `renderer/cstyle.py`
  `CUDARenderer.render_kernel` (its 2-lane `bfloat16` vector, never merged
  there, has no constructor: it renders `make_nv_bfloat162(…)`, which
  `cuda_bf16.h` names `make_bfloat162(…)`).
- **tolk:** `Coalesce.memory_coalescing`; `Cstyle.cuda_kernel`.
- **Differs:** on a renderer other than the CPU device's, adjacent `bfloat16`
  accesses merge into vectors of 4 and 2 as `float16`'s do, and the CUDA
  renderer defines `make_nv_bfloat162` as `make_bfloat162` when a kernel holds
  a 2-lane `bfloat16` vector. The host is unchanged: its `bfloat16` accesses
  stay scalar. tinygrad states no reason for leaving `bfloat16` out, and its
  CUDA kernels could not build its 2-lane vector, a defect of its own.
- **Reason:** (d): a tensor core's `bfloat16` operands, each loaded as a
  2-byte scalar, made every bfloat16 product on fudge's RTX 5000 Ada about 1.5
  times slower than its float16 product of the same optimisations: 2048
  cubed took 480-482 us, and takes 310-325. Metal (`bfloat2`) and AMD (an
  `ext_vector_type` of `__bf16`) render the same merges, unmeasured, as fudge
  has neither.
- **Pinned by:** the Coalesce suite's `lengths › on a GPU, eight consecutive
  loads are two loads of four, of` bfloat16 and `› on the host, bfloat16 loads
  stay apart`; the Codegen suite's `bfloat16 vectors on CUDA › a bfloat16 sum
  of lanes loaded and stored together is exact` (2 and 4 lanes, on the
  machine's first CUDA GPU); the goldens generated from tinygrad with this
  rule; the tolk bench's `contract/bf16-2048` and
  `contract/bf16-512x5760x2880` rows on fudge, their baselines pending the
  scheduled re-record.

## D212. A contraction on a GPU's registers holds 8 by 8 outputs a thread

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcast loop takes each axis once, by 3 or 4, 3 first where both divide it,
  while fewer than 32 lanes are upcast; the unroll needs fewer than 64; the
  locals stop at 128 threads).
- **tolk:** `Heuristic.product_four_first`, `Heuristic.block`,
  `Heuristic.upcast_more`, `Heuristic.along_reduce`, `Heuristic.split_reduce`,
  `Heuristic.sector_bytes`, `Heuristic.split_trips`,
  `Heuristic.blocked_threads`, `Heuristic.locals` and `Heuristic.general`.
- **Differs:**
  - on a renderer with local indices, a contraction summed in 4 bytes or
    fewer whose upcast loop took two axes, each by 4 and leaving part of its
    axis, each unread by some operand of the product (a load after the
    reduce, as a bias, is none), where 2 divides both and what is left
    of them holds a SIMD group of threads in powers of two, unrolls its last
    unrollable axis by 4 where 4 divides it, and by nothing otherwise;
  - it takes a second upcast of each axis by 2, so a thread holds 8 by 8
    outputs, where those threads number at least two workgroups of 128 on
    each of the target's `units`, or are not known. Its workgroup takes
    tinygrad's bound of 128 threads, in D486's order, the later axis's split
    first as `lidx0`: the local loop's split where it lays a power of two of
    at least 2 threads along the later axis, else 16 or 8 there, whichever pads it less, and the rest
    along the other, each axis padded (PADTO) where they do not divide it,
    unless a pad is refused;
  - where one of the two upcasts took its axis whole, or left an odd part
    of it, the other output axis that the same operands of the product read
    takes its second upcast, where 2 divides it; an odd part with no such
    axis is padded (PADTO) to even and takes it, as whisper's 1500 frames
    leave 375 runs of 4;
  - where these rules block no contraction without padding, they run
    again with each output axis padded (PADTO) within `core_waste` (6/5)
    of its size, and block where they block so: a part 4 does not divide
    counts as padded to 4 for the 4 before 3 below, and the upcast loop
    pads it to 4 before taking 3; what is left of each axis holds its
    threads padded to them, which the workgroup's split pads, taking the
    local loop's split only where it fills a SIMD group;
  - where both operands of the product read the unrolled axis at unit
    stride, as a product by the transpose of a matrix stored `[outputs;
    inputs]` does, and so every float32 input gradient `dY Wᵀ` whatever
    `W`'s layout, attention's scores `q kᵀ` as a product, and on sm_75 a
    bfloat16 product no core takes, on a renderer that copies nothing
    asynchronously (on one that does, D497's staged tile takes it), what the
    unroll leaves of it splits, blocked or not, into the first local threads
    (`lidx0`), as many as read in their runs of 4 a 32-byte sector of the
    widest operand's row, 2 for float32 and 4 for bfloat16, halved while
    they do not divide it or leave each fewer than 16 trips; their partials
    meet through shared memory, as a group's do, and the reduce stays whole
    where they would not fit it: a slot for each output lane of each sum
    the split closes, for each of the workgroup's 128 threads; The later axis then takes
    the largest power of two of threads whose square the SIMD group's other
    lanes hold, 4 on CUDA, and the other the rest of the workgroup's 128,
    each padded as above, where tinygrad's 16 lanes across the columns each
    load 16 bytes of a row of their own;
  - a sum in 8 bytes is not blocked;
  - of the kernels that reduce, only for such a contraction, whose blocked threads, a 64th of its outputs,
    number at least the renderer's `core_threads`, does the upcast loop take
    an axis by 4 before 3 (a map does too, D501); of an
    output axis split into parts that the same operands read, as a
    projection's heads and their width, the innermost part counts there,
    which the loop upcasts and `block` doubles.
- **Reason:** (d): at equal registers, 8 by 8 outputs a thread in workgroups
  of 128 beat tinygrad's 4 by 4 on fudge's RTX 5000 Ada wherever each SM
  holds two of them, which at the 255 registers a thread may take fill its
  64K. The unroll by 4 on both sides of that floor keeps each output's sum
  in one order whatever `units` a target states, which moves speed alone,
  and so does the split of a reduce both operands lie along. That split
  serves TESSERA's students loaded from PyTorch's `[outputs; inputs]`
  weights, whose products ran at 8.3-8.7 TFLOP/s against 12.8-13.9 with the
  same weights in C order; its own gain is to measure on fudge (rune's
  `Cuda/matmul-float32-transposed-16384x440x1320` against
  `Cuda/matmul-float32-16384x440x1320`). A sum of three float32 products
  along their sum, blocked, holds 96 KiB of partials, past every target's
  workgroup: split, it failed the compile on sm_75, gfx1201 and gfx942,
  where no staged tile takes it first. A second upcast through the other
  part of an axis serves TESSERA's second embedding, whose day encoding
  splits its 440 columns into 220 pairs: blocked and staged (D497) it takes
  2.9 ms a call of 163840 rows on fudge's RTX 5000 Ada, against 17.1 at 4
  by 4 in 64 threads (rune's
  `Cuda/matmul-float32-transposed-pairs-16384x440x440`). The pad of an odd
  part, and the 4 before 3 of a projection into heads, serve whisper's
  encoder, whose products over 1500 frames ran at 4 by 3 from the L1, at
  4.1-4.5 TFLOP/s: staged, they run at 21.7-27.3, and large-v3-turbo's
  products take 85 ms a call against 446 (DEBUG=2). An encoder call takes
  114-116 ms against 478-487 for large-v3-turbo, 19.8-21.3 against
  64.1-65.6 for small and 4.7 against 5.7-5.8 for tiny, three alternated
  runs on fudge's RTX 5000 Ada (whisper's `bench_whisper.exe --recording`),
  where openai-whisper's PyTorch takes 111 ms for large-v3-turbo. The
  padded pass serves AION-1's projections into heads and their merges,
  which keep a batch's objects and their tokens apart, two axes that merge
  in no index: 858 tokens, which 4 does not divide, ran 4 by 3 at
  2.8-3.0 TFLOP/s; 580, whose 145 runs of 4 the batch doubles, 4 by 4 at
  2.5; 383 and 581 at 5.1-6.8. Blocked and staged they run at 22-28, 16
  objects of 858 tokens into 12 heads of 64 over 768 taking 0.58 ms
  against 5.49 (DEBUG=2, two alternated rounds), and an embed of 16
  objects with aion-base takes 172 ms a call against 370 (DEBUG=2), where
  AION-1's PyTorch takes 257. A layout that blocks without pads keeps its
  kernel: with the pads first, TESSERA medium's projections into 4 heads
  of 110 unstaged ran 7-10% slower padded to 112 than lending the heads'
  second upcast to the width.
- **Pinned by:** `Tolk.Heuristic`'s `a contraction in registers` cases
  (`matmul`, `matmul_256`, `scores`, `matmul_768`, `batched_768`,
  `two_batches_768`, `matmul_440`, padded, `heads_projection` and
  `heads_projection_biased`, and with D495 `batched_768_biased`,
  `scores_biased` and `scores_biased_first`, blocked on CUDA and AMD,
  which state no units; on sm_89's renderer `heads_projection` blocked and
  `matmul_768`, `batched_768` and `two_batches_768` held at 4 by 4;
  `two_batches_768_biased` and `batched_768_biased`, whose bias the
  batches do not read, optimised as without it; `matmul_1000` blocked
  padded to 1024; `matmul_48` not blocked; `scores_masked` and
  `scores_masked_1536` blocked, with D750; `a reduce
  split into threads keeps its partials within shared memory`, three
  products on sm_75 and gfx942), `a product along a reduce its unroll
  takes whole keeps its writes` (a reduce of 4 terms, blocked or short of
  the units, on every GPU target),
  `a batch's projection into heads` (16 objects of 858, 580 or 383 tokens
  and 8 of 581, staged on sm_89 and 8 by 8 a thread on sm_75, and a
  product of 88 by 88 that holds no SIMD group even padded), rune's
  `a batch's projections into heads, and their merge, its tokens padded,
  plus a bias, are within their bound`, `a product laid out along its reduce`'s
  `16384 by 220 pairs over 440`, `1500 by 1280 over 1280` and `1500 by 20
  heads of 64 over 1280`, rune's
  `Cuda/matmul-float32-transposed-pairs-16384x440x440` and
  `Cuda/matmul-float32-transposed-1500x1280x5120` on fudge, and
  `a contraction laid out along its reduce` (`matmul_256_kt_128`
  with its reduce split on CUDA, AMD and sm_75; `matmul_256_kt` and
  `scores`, under 16 trips, and `matmul_256` and `matmul_440` without),
  with the layouts in the suite's `cases.tolk`, and `a kernel's sums keep
  their order whatever units its renderer states`; rune's `test_jit_gpu`
  `a blocked product padded to its threads, plus a bias, is within its
  bound` and `a projection into heads, blocked over their width, is within
  its bound` and `a projection of 1500 frames into heads, its frames padded,
  plus a bias, is within its bound`, blocked on sm_89; the tolk bench's
  `contract/f32-2048` and
  `contract/qk-f32-2048` rows and rune's
  `Cuda/matmul-float32-16384x440x1320`,
  `Cuda/matmul-float32-transposed-16384x440x1320`,
  `Cuda/matmul-float32-transposed-16384x64x1320`,
  `Cuda/matmul-float32-input-gradient-16384x1320x440` and
  `Cuda/matmul-float32-heads-16384x440x4x110` on fudge, their baselines
  pending the scheduled re-record.

## D221. A part of a pattern that names nothing gives one naming

- **tinygrad:** `uop/ops.py` `UPat.match` (extends its result with a store
  for each ordering of each source pattern, so a store comes back once for
  each way a part that names nothing matches).
- **tolk:** `Ops.Upat.general`, `Ops.Upat.alternatives` and so
  `Ops.Upat.match_` and `Ops.Pattern_matcher.rewrite`.
- **Differs:** ways of matching that differ only within a part of the
  pattern that names nothing give one naming, where tinygrad gives the same
  store once for each. A rule's function is called once for that naming,
  where tinygrad calls it again after it declines. A rule's result is the
  same when its function's result depends only on the naming.
- **Reason:** (d): constant folding's rules, repeated over every source of
  an operation whose sources may each be a constant or a stack of them,
  enumerate orderings that name nothing. On fudge, a naming for each
  ordering makes rune's first compile of float64 `betaincinv`'s gradient
  (the compile bench's `special/betaincinv-grad-f64`) allocate 216.3 M words
  where one naming allocates 190.2 M.
- **Pinned by:** the Ops suite: `Tolk.Ops › Pattern_matcher › a part of a
  pattern that names nothing gives one naming`; the tolk bench's `sort/kernel_graph-fresh`,
  `gpt_oss_decode/kernel_graph-fresh` and `gpt_oss_prefill/codegen-fresh`
  rows.

## D240. Output upcasts have no floor of elements on the host, and in a GPU's map leave the device full

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`
  (upcasts output axes while the upcastable axes hold 1024 elements, and the
  last one by 4 where none is upcast, whatever they hold).
- **tolk:** `Heuristic.enough_work`, `Heuristic.has_spare_threads`,
  `Heuristic.upcast_more` and `Heuristic.upcast_one`.
- **Differs:** on the host (a renderer that knows its vector registers,
  D186), the contiguous upcast and the upcasts by 3, 4 or 2 apply however
  few elements the upcastable axes hold, bounded by the register budget
  (D186) and the conversions' and the iteration's lanes (D241) alone. Other
  devices, and a host renderer that knows no registers, keep tinygrad's
  1024 elements: on a GPU the outputs are its threads. A GPU's kernel that
  reduces nothing takes lanes by either rule only while its upcastable axes
  hold 4 times `Renderer.stream_threads`, 131072 elements on CUDA, NV and AMD
  and 65536 on Metal. Its masked axes (D750) are upcast whatever it holds:
  their lanes fold the mask and share what they compute.
- **Reason:** (d): a map's thread computes the output that a lane would, so
  lanes take threads. They pay where the threads left still fill the device,
  which then starts fewer workgroups, and elsewhere leave idle threads that
  would have run them at once. Eight nested sines of 1024 float64 values took
  27.6 µs in 256 threads and take 10.3 in 1024, on an RTX 5000 Ada. Of 17872
  recorded maps the floor changes 5874. A sample of 296 takes 0.90 of the time
  in the geometric mean by NVRTC and 0.91 in tolk's instructions: 0.95 and
  0.98 to 256 outputs, 0.82 and 0.80 to 4096, 0.87 and 0.88 to 16384, and
  1.01 and 1.03 to 65536, where some lose one tick of the card's timer,
  1 µs. Past 131072 lanes stay: 16 maps of 262144 outputs take 0.67 of the
  time that one lane does by NVRTC and 0.77 in tolk's instructions, and of
  4194304 0.49 and 0.52. One recorded kernel loses more: 57120 outputs that
  each pick one of 21 conversions of a value, whose lanes share nearly all
  their work, takes 12.1 µs for 6.2.
  Asked of tinygrad's masked axes too, those of a mask read from memory among
  them, the floor gains 0.89 to 0.95 to 1024 outputs and loses 1.04 to 1.09
  past 4096, up to 1.6. `stream_threads` is measured on
  sm_89; Metal's was fitted on an M1 Max and AMD's is not measured, and no
  map is timed on either.
  A launch's members are counted alone, since a member compiles once for any
  launch: 64 maps of 4096 outputs in one launch would fill the device with 4
  lanes each too, and take 12.6 µs without them for 9.5 with them
  (`launch/cuda/alike-64`).

  The host's: rune's host products of few outputs over long sums,
  gpt-oss's decode projections and lorenz_simple's step. On the host an
  upcast takes lanes that share a load and run independent chains, where a
  launch's blocks (D80) would each repeat the load. Against the 1024 floor,
  on one of fudge's P-cores, `gpt_oss_kv` took 1508-2293 µs, and takes 89-98.
  A floor counted in the split loop's iterations, at least 16 or the blocks
  the work fills, was slower than none on every kernel it bound. Measured
  under load only: whether a memory-bound product of few outputs loses its
  blocks on a quiet host is for the scheduled quiet re-record. The cost: the
  compiler's own passes allocate 1.3-2.9 times the words on the tolk bench's
  `linearize`, `render` and `warm` rows of its recorded programs.
- **Pinned by:** the Heuristic suite's `a GPU map takes lanes where the
  threads left fill the device` and its table's rows of this entry
  (`cases.tolk`, D240); the Codegen suite's table of plans (`plans.tolk`);
  the Heuristic suite's `the host's lanes › on AVX2 a
  recorded host kernel of few outputs takes its lanes` and
  `hand_coded_optimizations › the table's optimisations are the optimised
  kernel's`, the `cpu` and `avx2` cases, among them `matvec_tall`,
  `vecmat_long` and `column_sums`; the tolk bench's `host/gpt_oss_kv/heuristic`,
  `host/vecmat_1000/heuristic`, `host/matvec_tall/heuristic` and
  `lorenz/r_32_3_2_4_3_400/heuristic`, their fudge baselines pending the
  scheduled re-record.

## D241. A host conversion takes at most 64 lanes, an iteration 512

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcasts while fewer than 32 lanes and the unroll while fewer than 64, counting
  every lane of the kernel).
- **tolk:** `Heuristic_host.converted_lanes`, `Heuristic_host.conversion_lanes`,
  `Heuristic_host.iteration_lanes`, `Heuristic_host.unroll_lanes`,
  `Heuristic_host.lanes_after` and `Heuristic_host.fits`; `Cstyle.clang_lanes`
  and `Vectors.split_lanes`.
- **Differs:** on the host, the upcasts after the masked and shared ones
  and the unroll (D186) apply only while each conversion (`CAST`) computes
  at most 64 lanes: of the upcast axes its value reads, the lanes holding
  distinct values, `n / gcd n d` of `n` lanes read as a quotient by `d`,
  and none of a reduce's closed axes, whose lanes it sums first. They also
  keep an iteration within 512 lanes, the product of the upcast axes, the
  unrolled ones among them; an output upcast counts too the fewest lanes the
  unroll would take, the last unrollable axis whole when it holds at most 32
  and no contraction takes the unroll in its place (D186), 4 otherwise, as
  tinygrad's 32 output lanes leave room below its 64 for the unroll. Clang computes at most 64 lanes of a vector operation
  at once (D141's `Renderer.vector_lanes`): an operation of more lanes is
  vectors of 64 and a last of the rest, and the last 65 lanes are vectors of
  33 and 32, since a rest of one lane would be computed apart, which made
  Clang's loop strength reduction take seconds (D141).
- **Reason:** (d), one P-core of fudge's AVX2:
  - the conversions' bound: without it `gpt_oss_kv` takes an unroll of its
    sum and 408-429 µs against 218-228, on gpt-oss's decode path; it costs
    `conv_half`, a kernel of the Heuristic suite, 1.27 times. The lanes stand
    for the unroll's cost, whose cause is not measured;
  - the iteration's bound: Clang's time grows much faster than the lanes
    where they put together vectors from many loaded rows. rune's
    contraction of 8 groups (`r_23_4_16_4_16`, 16 by 4 output lanes by its
    16 rows unrolled whole) took Clang 5.3-5.6 s, and at 512 lanes takes 1.1
    s, runs as fast and keeps its rows' loads out of its output loop, which
    an unroll by 4 or none would load four times, past the byte bound of
    rune's `Lower_reduce › work › a Contracting contraction of 8 groups works
    in blocks` (73,600 estimated bytes against 153,088). It costs the Heuristic suite's `conv`, whose window
    unrolls by 3 alone, 1.12 times. 256 lanes would take the routed MXFP4
    decodes (`decoded_rows_*`, gpt-oss's experts) from their unroll by 8 to
    4; 1024 took three of rune's products from 16 output lanes unrolled whole
    to 32 lanes and no unroll, 2724-2726 µs against 2301-2310. With the vectors of 64 the bound still stays: without it a layer's
    float32 matmul goes to 64 by 32 lanes and rune's
    `Jit/grad-of-jit-mlp-float32` takes 215-226 µs against 201-204;
  - the vectors of 64: rune's compile bench row `products/segments-grad`
    takes 0.53-0.56 s cold against 1.45-1.46 s with run times held. Vectors
    of 16 made the compile bench's `lanes/held-fp8-36` 1.30-1.36 times as
    long.
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** the Heuristic suite's `the host's lanes › on AVX2 a
  recorded host kernel's conversions take their lanes` and `› on the host a
  conversion computes at most 64 lanes`, over every recorded kernel and
  lorenz_simple's on four register files, and the host cases of
  `hand_coded_optimizations › the table's optimisations are the optimised
  kernel's`; rune's compile bench row
  `products/vecmat-bf16` and the tolk bench's `host/gpt_oss_kv/heuristic`,
  their fudge baselines pending the scheduled re-record. The iteration: the
  Heuristic suite's `the host's lanes › on the host an iteration computes at
  most 512 lanes`, over the same kernels and rune's contraction of 8 groups
  (`contracting_groups.graph`), `› on AVX2 an output upcast leaves room for
  the whole unroll of an axis of at most 32` and `› an output upcast leaves 4
  lanes for the unroll of an axis past 32`; rune's `Lower_reduce › work › a
  Contracting contraction of 8 groups works in blocks`; rune's compile bench
  row `products/segments-grad` and the tolk bench's `host/conv/heuristic`,
  their baselines pending the scheduled re-record. The vectors: the Heuristic
  suite's `the host's lanes › on AVX2 rune's contraction of 8 groups
  declares vectors of at most 64 lanes`, and the Codegen suite's `vectors in
  programs › host operations of any lanes` (each of its four laws).

## D260. A tensor core accumulates its running sum at the reduce

- **tinygrad:** `codegen/__init__.py` `pm_wmma_add` (an add of a WMMA, of a
  permute of one, or of a permute of a reshape of one, folds the addend into
  the core's accumulator) and its use in `pm_expand_broadcast` and
  `pm_reduce_local`.
- **tolk:** `Unrolled.reduce`, with `Unrolled.into_core` and
  `Unrolled.core_at`.
- **Differs:** the reduce that builds a sum of cores' values feeds its
  running sum to each core as its accumulator, `D = A B + C`, through any
  chain of reshapes and permutes the expander leaves around the core, and
  chains the cores of a K axis unrolled past the core in K order:
  `wmma(a1, b1, wmma(a0, b0, acc))`. Only the running sum enters a core: an
  add after the sum, as rune's initial value, stays an add. tinygrad folds
  any addend by pattern, in three forms of four: a core behind a reshape
  alone adds the core's value to the sum, so whether a core accumulates
  depended on its lanes' shape, its upcasts and its unroll, and an unrolled
  K summed its cores apart before adding them.
- **Reason:** (d) and (e)'s bits: a core's sum is one sequence of the core's
  steps at any split, so a contraction's bits no longer change with its
  opts' unroll or with shared-memory staging. On Ada's cores, which
  truncate, the fold's error is 0.497 of `Nx.contract`'s bound on rune's
  adversarial rows (D29), within the bound. A core accumulating two steps a
  trip beat the same kernel unfolded by 1.06 to 1.14 on bfloat16 products of
  512 by 512 by 2880, 512 by 4096 by 2880 and 2048 cubed on fudge.
- **Pinned by:** the Codegen suite, `tensor cores on CUDA › a product summed
  in float32 has the same bits whether the core takes one or two steps of K
  a trip` (fails unfolded), `tensor-core accumulators › the running sum
  replaces a zero accumulator` (fails unfolded, on every target's cores),
  and `recorded kernels › … › matmul_{half,half_big,half_tile,bf16_tile,tc}_{cuda,hip}`
  and `matmul_tc_unroll_metal`; the cstyle and renderer goldens of each core.

## D261. 16-bit floats and bytes copied into shared memory merge to 16 bytes

- **tinygrad:** `codegen/late/coalesce.py` `memory_coalescing` (a GPU merges
  `half` accesses into vectors of 8 under `ALLOW_HALF8`, an environment
  setting off by default, and of 4 and 2 otherwise; it merges no GPU bytes).
- **tolk:** `Coalesce.memory_coalescing`; `Renderer.t.half8`, set by
  `Cstyle.cuda` and `Cstyle.hip`; `Renderer.t.byte_words` and `Cstyle`'s
  `word`, CUDA's.
- **Differs:** on a renderer that writes vectors of eight 16-bit floats (CUDA
  and HIP; Metal's vectors hold at most four), adjacent `float16` or
  `bfloat16` accesses of a group every access of which copies from global
  into local memory (loads of global memory whose only use is the value of a
  store into local memory, or those stores) merge into vectors of 8, 4 and 2,
  16 bytes at most; every other access of them merges into 4 and 2, as
  float16's do in tinygrad without `ALLOW_HALF8` (bfloat16 by D210). No
  setting changes it. On a renderer that writes bytes as integer words
  (CUDA), `uint8` accesses of such a group merge into 16, 4 and 2, and 16
  bytes print as four 32-bit words (`uint4`), read and built by shifts, as
  2 and 4 bytes print as one word.
- **Reason:** (d): a tensor core's operands staged through shared memory
  (D262) are copied 16 bytes a thread, which PTX's `cp.async` copies in one
  instruction (D263); 8 bytes at a time they take twice the copies and no
  asynchronous one. A decoded operand's codes and held scales (D262) are
  copied the same way, one `cp.async` each, where 4 bytes take four copies
  and no asynchronous one. Elsewhere 16 bytes gained as often as they lost:
  merged everywhere, they made gpt-oss-20b's attention product of
  probabilities by values 785-791 us against 562-564 on fudge. On RDNA4 the
  rule leaves unstaged operands alone: a lane's operand of the
  16-by-16-by-16 core is two runs of four 16-bit values, eight elements
  apart, so 8 bytes is the widest contiguous load. On nonnormal's R9700
  (gfx1201), float16 and bfloat16 products of 2048 cubed, weights in either
  layout, staged and unstaged, compile to the same HIP source and the same
  comgr instructions with every access merged to 16 bytes. RDNA3 and CDNA are unmeasured.
- **Pinned by:** the Stage suite's `operands › decoded › a staged dense MXFP4
  product …` (its codes copied 16 bytes at a time); the Coalesce suite's `vectors of eight
  16-bit floats` group (`the runs of eight 16-bit floats' loads and stores`,
  of `float16` and `bfloat16`; `half_cuda`, `half8_cuda` and
  `accesses_cuda`, generated from tinygrad with this rule); the Stage
  suite's `sources` (`cp.async`); gpt-oss's `prefill/512`.

## D262. A tensor core's operands are staged through shared memory

- **tinygrad:** none: no pass stages an operand. Its opt LDS, one a buffer, was
  reverted (#9669, #9691), and its hand-written kernels stage by a scheduler
  `STAGE`, which skips the heuristic. `uop/spec.py` (`spec_shared`: an AFTER of
  a scalar or a computed value only).
- **tolk:** `Stage.operands`, which `Codegen.full_rewrite_to_sink` runs after
  the opts, a search's candidates' included (D489); `Stage.depth`,
  `Stage.layout`, `Stage.tile` and `Stage.steps`;
  `Heuristic.staged_tile`; `Chains`, the blocks of a sum's running sums
  that codegen and the tile both read; `Renderer.t.staging`, `units`,
  `in_flight` and `l2`; `Opt.target`'s `Global`.
- **Differs:**
  - **Tiles.** After the opts, each core operand that reads global memory
    through an index whose terms reading the workgroup's threads and lanes
    form a dense box of strided dimensions is copied by every thread of the
    workgroup into shared memory, 16 bytes a copy where its innermost
    dimension is contiguous, in rows whose 16-byte chunks are permuted by an
    XOR with the row (`line` 128 bytes of 32 banks, `copy` 16 bytes,
    generalized to rows of any even count of chunks); the core reads its
    fragments back through the same layout.
  - **Computed operands.** An operand the kernel computes elementwise from
    loads and does not decode, as an attention output times the share of
    each head's row its sink leaves, has its loads copied where each through
    which it reads the threads and lanes has such a tile: those whose tiles
    step through the loops of its tile of most elements, where those are the
    loops of each operand that is a load; the others, as the per-head share
    while the core's loop runs within a head, stay loads, and the operand
    computes on the copies. A tile's loops are the serial ranges of more
    than one trip that its index reads, its rows' numbers included; a range
    of one trip, as K unrolled whole leaves, is no tile's loop, nor are the
    steps of a trip. A gate that a further loop moves stays at the read, and
    the copy is made without it. A core whose copied tiles step through
    different loops stays unstaged.
  - **Stages.** Two stages where the renderer copies asynchronously and they
    fit `shared_max`, the next trip's copy issued before this trip's reads
    and ordered so by the slot's offset, an AFTER of the trip at two trips,
    and the first trip's copy pinned, by an AFTER of their ranges, inside
    every serial loop the outermost loop runs in, so that each run of the
    loop copies it; one stage otherwise. A tile whose index steps through a
    nest of loops copies the next trip of the nest in two stages where one
    node closes the loops, their extents are constant and it closes no
    other loop of more than one trip inside the outermost: its trips are
    counted outermost first, the next trip's loops being its digits in their
    extents, the outermost without a remainder, so that the trip past the
    last fails the copy's gate; a tile whose loops are no such nest copies
    in one stage. The barriers are those the implicit rules place. A gated
    operand (PADTO's validity, or a core's selection of 0) copies 0 where
    its gate fails, its thread ranges rebuilt from the tile's coordinates.
  - **The staged tile.** A staged core takes its own tile: 2 by 2 warps of
    64 by 64, the warp tile halved, M then N, to 32 by 32 while the kernel
    keeps fewer than `core_threads / stages` threads, its stages planned as
    `Stage.operands` copies them, at the types its loads copy and beside the
    kernel's earlier cores' stages. Past that plan, where the renderer
    states `units` and `in_flight`, the core has two stages and the kernel's
    workgroups are known, it goes down to the core's own tile among plans
    whose accumulators a thread blocks (at most `Chains.held`, 320 bytes):
    the plan whose busiest compute unit copies the fewest bytes a value of
    K, ⌈workgroups / units⌉ workgroups at the bytes staging copies. K is
    unrolled to the least depth from 32 at which the busiest unit's copies
    of a trip reach `in_flight`, among the depths that keep the stages and
    the blocks of the sum's running sums where K is the sum's innermost
    range (`Chains`, whose walk codegen's blocks are), or the deepest that
    keeps them; K is unrolled to chunks of 32 elsewhere, and never split
    among a workgroup's warps. `in_flight` is Volkov's estimate of the bytes
    in flight that sustain nine tenths of a peak: 1.3 times a copy's least
    trip from memory on a small grid, 0.32 us, times one SM's peak fill from
    one workgroup's copies, 44 GB/s, 18304 bytes; `units` is the RTX 5000
    Ada's 100 SMs. Both are fixed for sm_89 and 0 elsewhere, which keeps
    the plans above. No sum's order follows the units: every plan the rule
    takes blocks its sums as the plan above does, and every depth keeps the
    blocks, so each output sums the same terms in the same order, and a part
    of another count runs the same programs, at another speed. Where no
    plan's upcast of N divides it, N is first padded to the full warp tile's
    upcast, and M likewise where no operand reads its rows in runs (D491).
    Its rows stay within a run of rows that read one value of an operand, a
    warp's tiles of rows falling by one until they fit it, so that a run of
    three tiles takes one warp, and the heuristic takes it only where
    `Stage.admits` the kernel as the core leaves it, so a core staging
    refuses keeps the unstaged splits.
  - **Groups.** Where the operand the faster workgroup axis walks is larger
    than the renderer's `l2` and the kernel's workgroups are the core's
    tiles of rows and of columns alone, more than one of each, the slower
    axis is split into groups of the most tiles up to 16 that divide it, a
    workgroup axis too (a split to `Opt.Global`, which tinygrad's
    `split_targets` cannot make), so that the launch walks a group's tiles
    across the faster axis before the next group: the operand stays in the
    L2 between them. `l2` is the RTX 5000 Ada's 64 MiB for sm_89 and 0
    elsewhere. Only the order the workgroups start in moves, so no sum's
    order does.
  - **Gathered rows.** One dimension of a tile may be rows gathered through
    a row map: a term whose only read of the box's ranges is one load of
    global memory, whose own index's terms form one dimension of the box,
    as a routed product's blocks read their rows (`rowmap[block, r] * k +
    c`), or a weight read at each block's expert (`owner[block] * k * n +
    c`). Each copy loads its row's entry and copies from that row, 0 where
    the gate on the entry fails (a pad row), and the core reads the row back
    at its place in the map. Such a tile is staged only where several warps
    read it, where a local range does not move its index. A core reading
    gathered rows keeps the unstaged splits.
  - **Decoded operands.** A decoded operand's loads (codes cast to floats
    through integer arithmetic) are copied where the renderer copies
    asynchronously and every copy of each is one 16-byte `cp.async`: its
    innermost dimension contiguous in whole copies, every other term of its
    address and its storage's start multiples of 16 bytes, its index split
    after `Symbolic.sym`, which reads MXFP4's scale index `(32 L + i) / 32`
    over lanes `i < 32` as the loop `L`; they copy in the stage of the
    core's other operand. A load of such an operand whose trip's copies are
    not so, whose one loop moves it by at most a line (128 bytes) over all
    its trips, and whose tile over the threads, lanes and that loop is one
    aligned run of 16-byte copies, as MXFP4's e8m0 scales, a byte a row a
    trip, is held: copied once before the loop into shared memory, in the
    room every core's stages leave, and read there each trip. The first
    trip's reads wait for the held copies at the stages' first barrier. A
    tile is held only where the operand has copied loads and each is
    staged. A core that keeps the unstaged splits has its `K` upcast by
    `Stage.steps`, so that each row staging copies a trip, where `K` steps
    the row along its innermost dimension, covers a 32-byte sector, the unit
    in which global memory is read: MXFP4's codes at 64 values a trip, where
    at 32 each sector is read at two trips. Q8_0's blocks of 34 bytes and
    GGUF's of 17 fail the copy's test and stay unstaged; a target whose
    copies are waited for (HIP, Metal) stages no decoded operand.
  - **Unstaged.** Other operands whose terms mix the box's ranges with
    others, a computed operand whose largest tile steps through another loop
    than an operand that is a load, a core whose operands step through
    different loops, a kernel with other shared memory, and every operand on
    a renderer whose `staging` is `Direct`, as the goldens compare with
    tinygrad, stay unstaged. A tile whose index or gate loads at a place its
    loops move, as a mask over the summed axis, copies in one stage, so that
    no load runs past the loop's bound; a number at a place no loop moves, as
    a routed product's rows and expert, allows two. Two stages may leave no room
    for a held tile, which the core then reads from global memory; those of
    gpt-oss-20b on sm_89 keep theirs.
- **Reason:** (d), GPU time on fudge's RTX 5000 Ada unless marked:
  - staging: kaun's former `GptOss/prefill-512` (random weights) 199.7-201.3 ms
    to 174.3-175.6 ms;
  - the warp tile's halving is a fit at two stages on fudge: the window
    lies between 5760 and 11520 threads, so a part of 142 SMs may leave SMs
    idle and one of 24 halve tiles it could keep;
  - groups: TESSERA's teacher FFN1, its 134 MB bfloat16 weight walked
    across 128 column tiles, 27.9 to 16.3 ms at 20480 rows and 44.6 to
    26.0 ms at 32768; a 4096 cubed bfloat16 product, its weight held by the
    L2 in either order, would lose 2.5% grouped, so it is not;
  - gathered rows: MXFP4 experts' gate and up at 512 tokens 1271 to 931 us.
    In two stages they ran slower, 1025-1034 against 935-958 us, while a trip
    read the codes from global memory itself; with the codes staged too, two
    stages take gpt-oss-20b's gate and up at 512 tokens to 0.95 and down to
    0.91 of the time in instructions, 0.97 and 0.95 in CUDA's C;
  - a core reading gathered rows keeps the unstaged splits: on the staged
    tile, its registers halving the warps an SM holds, bfloat16 experts'
    gate and up at 512 tokens ran 2276-2283 us against 2205-2212 unstaged,
    and the last wave that decides the sign follows the card's count of
    SMs, which no target fact states;
  - rows each warp reads alone save no load and add a wait and two barriers
    a trip: 2300-2310 us staged against 2199-2202 unstaged;
  - a run of three tiles in one warp: experts' down product in blocks of 48
    rows 1069-1081 us against 1103-1116 for three warps of one tile;
  - a computed operand: the tolk bench's `stream/output-projection-64`
    105.4-106.0 to 58.1-58.2 us;
  - a decoded operand only as 16-byte `cp.async`: copied through registers,
    Q8_0's output projection ran 1.34-1.43 times slower at 64 tokens;
  - held scales: with the codes copied by `cp.async.cg` and the scales
    held, at 32 values a trip, on real gpt-oss-20b weights and routing, gate
    and up at 512 tokens 775-798 to 737-758 us (to re-measure on fudge). A
    tile is held only where the operand has copied loads: its scales held
    with the codes left as loads ran the down projection at 64 tokens 19-20%
    slower;
  - `Stage.steps`, 64 values a trip against 32, scales held in both: the
    tolk bench's `stream/mxfp4-64` 74.2-74.9 to 63.0-67.2 us (to re-measure
    on fudge);
  - the nest, the spread and the depth: `stream/key-projection-64`
    39.7-39.8 to 15.7 us and `stream/output-projection-64` 57.8-58.0 to
    28.1-28.3.
    An `in_flight` one trip shallower ran L2-warm `contract/bf16-512x512x2880`
    faster, but the compiler cannot see which operand is resident, so the
    cold case, a model's weights read once a step, decides.

  AMD gfx1201 and Metal stage in one stage of register copies with CUDA's
  bank constants, gathered rows included, and state no `units` or
  `in_flight`; correct, unmeasured.
- **Pinned by:** the Stage suite: `staging › a staged kernel computes the bits
  of the same optimisations unstaged`, `operands › gathered rows › a staged
  product of gathered rows …`, `operands › decoded › a staged dense MXFP4
  product …`, `steps › a dense MXFP4 product's staged rows cover a sector a
  trip`, `operands › computed › a staged computed operand …`, `tile › a
  staged core's plans at two counts of units compute the same bits`, `tile ›
  a staged core's plans under another sum at any units …`, `staging › a
  nest of loops is staged in two stages …`, `staging › a core whose K its
  tile takes whole …`, `tile › a core reading gathered rows keeps the
  unstaged splits`, `operands › gathered rows › gathered rows each warp reads
  alone stay unstaged`, `operands › gathered rows › a staged product whose
  rows, address or gate follow a loop …`, `› a product whose gate follows a
  loop that its tile does not is exact`, `› a staged product keeps its stages
  under a gate …`, `› a staged product reads nothing past a buffer's end …`,
  `› gathered rows copy in one stage where two do not fit`,
  `staging › a core staged under a serial range …`,
  `staging › a staged kernel separates each store …` (on CUDA and on HIP's
  RDNA3 and RDNA4), `staging › races`
  (`compute-sanitizer`'s race checker in hazard mode on a kernel of each
  depth, one of gathered rows, one of a computed operand, one over a nest of
  loops, one whose gate a loop moves that its tile does not follow, and a
  dense and a routed MXFP4 product whose scales are held, each also exact in
  its own group), `depth`
  (`Stage.depth`), `a staged core's workgroups, threads and trips`, `a
  staged warp holds a block's rows of one matrix`, `the layout` and
  `sources`; the Heuristic suite's `tensor cores › a staged core's workgroups
  start in groups along its slower axis`; the tolk bench's `contract/bf16-*`
  rows, `bf16-512x4096x2880` and `bf16-512x512x2880` among them,
  `stream/output-projection-64` and `stream/key-projection-64`,
  `stream/mxfp4-64` and `stream/mxfp4-512`, rune's
  `Cuda/experts-bfloat16-64x4of32-2880x5760` and `-512x4of32-2880x5760` and
  `Cuda/experts-mxfp4-prompt-64x4of32-2880x5760`, their baselines pending the
  scheduled re-record.

## D263. CUDA copies 16 bytes from global to shared memory asynchronously

- **tinygrad:** `renderer/cstyle.py` (`CUDARenderer.barrier`,
  `__syncthreads()`), `base_rewrite` (a store is an assignment).
- **tolk:** `Cuda_plan.async_bytes`; `Cstyle.cuda` (`async_rewrite`,
  `cuda_async_lang`, `cp_async`); `Renderer.t.staging` `Async`, from sm_80.
- **Differs:** a store into shared memory of a 16-byte load from global
  memory prints as `cp.async.cg.shared.global`, a gated load with
  `ignore-src` where its gate fails, which copies zeros, and every barrier
  of a kernel holding one prints as `cp.async.wait_all; __syncthreads()`,
  since a thread waits only for its own copies. A kernel without one renders
  as tinygrad's. With at most one stage in flight, waiting for all copies
  waits for none too many, so no group is counted. An 8-byte load, which
  D497's tile copies, prints as `cp.async.ca`, the only form of that size.
- **Reason:** (d): the second stage of D262 overlaps the next trip's copy
  with this trip's cores only where the copy does not wait; its rows are
  D262's.
- **Pinned by:** the Stage suite's `staging › CUDA's source`, `staging ›
  races` and `sources`.

## D265. No axis a call reads runs as lanes

- **tinygrad:** `codegen/opt/postrange.py` `upcastable_dims` and
  `apply_opt`, which upcast an axis that a call's argument reads, of a body
  or of code in the target's language (an `Ops.NATIVE` that is a format);
  `codegen/opt/heuristic.py` `hand_coded_optimizations`, whose
  matrix-vector layout upcasts output axes; `test/runtime/test_call.py`
  (`test_call_loop_mini_opts`, `test_call_loop_split`, expected failures).
- **tolk:** `Postrange.Scheduler.read_by_opaque`, `upcastable_dims` and
  `apply_opt`; `Heuristic.streams`.
- **Differs:** an axis that a source of a call reads, as `i` in `f(&x[i])`,
  `f(i)`, the statement `{0}[0] += 1;` on `&C[i]` or the expression
  `__builtin_popcount({0})` on `x[i]`, is not upcastable, and an upcast of
  it is refused, as is a tensor core in a kernel with a call; the heuristic
  streams no contraction there. tinygrad upcasts such an axis and renders
  the call with a vector where it takes one pointer or value, which C
  compilers reject. tinygrad gates a pad's effects (18a86504f) and makes
  code in the target's language a call, an effect (b63ad7ead), so a pad of
  an axis a call runs along is refused there too. An expression is a call
  that its reader writes inline, an effect like any call, so D271 applies to
  it.
- **Reason:** (e): under the heuristic, `test_call_loop_mini`'s kernel and
  that code's over 16 `i` fail at the C compiler, as does
  `out[i] = __builtin_popcount(x[i])` as an expression over 16 `i` upcast by
  4 (Clang: "passing 'int4' to parameter of incompatible type 'unsigned
  int'"). An expression's text states no lanes: the target's builtins take
  one value. One call per lane, gated on its point, would keep the upcast,
  for a kernel no raven library builds yet.
- **Pinned by:** the Codegen suite: `calls in a kernel › a call in an
  optimised kernel runs once per element`, `effects run as often as written
  › code in the target's language in an optimised kernel runs at each
  step`. The Postrange suite: `axes a call or custom code reads`, each case
  a call of a body, a statement and an expression. The Heuristic suite:
  `streaming › a kernel whose call reads its output axes is not streamed`.

## D270. A range of a typed integer splits and pads as a weak one

- **tinygrad:** `uop/ops.py` `divides` (divides a `CONST` and no `CAST` of
  one, though `UOp.val` reads a cast constant as one constant);
  `codegen/opt/postrange.py` `Scheduler.apply_opt` (pads only a range whose
  bound is a `CONST`); `codegen/opt/heuristic.py` `hand_coded_optimizations`
  (gives threads only to such ranges and sums only a `CONST` stride);
  `codegen/simplify.py` `mark_range_mod` (splits only such ranges) and
  `mark_gated` (shrinks a range only to a `CONST` guard);
  `codegen/late/coalesce.py` `memory_coalescing` (reads only a `CONST`
  index or term as an access's offset).
- **tolk:** `Ops.is_literal`; `Shape.divides`; `Postrange.Scheduler.apply_opt`
  and its tensor core's tiles; `Heuristic.hand_coded_optimizations`, its
  strides, tiles and divisors; `Simplify.pm_split_ranges`;
  `Simplify.pm_simplify_ranges`'s guards; `Coalesce.memory_coalescing`'s
  offsets.
- **Differs:** a constant of a type other than the weak ones is a cast of
  one, as a range of `Int32` has for its bound. tolk reads it as a constant
  wherever these read a range's bound or a stride, tile or divisor of an
  index, so such a range is split, padded, given threads and split by a
  remainder as a range of the weak integer is, and a kernel indexed in
  `Int32` takes the optimisations of the same kernel in the weak integer.
  A range shrinks to a typed guard `r < c`, and accesses at typed constant
  offsets merge into vectors, as with weak ones. tinygrad refuses every
  split of it, and sums no typed stride.
- **Reason:** (e): tinygrad's heuristic raises on a kernel whose ranges are
  of `Int32`, `out[16i + j] = a[16i + j] + 1` over 64 `i` and 16 `j`: its
  checks read the bound through the cast and pass a split that `apply_opt`
  then refuses ("16 can't divide" the bound 16 on the host, "4 can't
  divide" it on CUDA), so a valid kernel does not compile, which no setting
  avoids but disabling the heuristic. The strides and tiles follow from the
  same reading: 119 of the heuristic's 431 recorded cases, indexed in
  `Int32`, took other optimisations, as a matmul upcasting its rows where it
  upcasts its columns, a routed product refusing its tensor core. A typed
  guard left its range whole, and loads at typed constant indices loaded one
  element each.
- **Pinned by:** the Heuristic suite: `a range of a typed integer is split
  as one of the weak integer` (`Int32`, `Int64` and `Uint32`, on the host
  and on CUDA), `a kernel indexed in a typed integer is optimised as in the
  weak one` (each recorded case). The Postrange suite: `apply_opt pads a
  range of a typed integer as a weak one`, and the golden case
  `split_int32_axis`, which applies. The Simplify suite: `pm_split_ranges ›
  a range of a typed integer splits as a weak one` and `pm_simplify_ranges ›
  a range of a typed integer shrinks to its guard as a weak
  one`. The Coalesce suite: `memory_coalescing › lengths › loads at typed
  offsets merge as at weak ones, for`.

## D271. No axis a call does not read takes threads

- **tinygrad:** `codegen/opt/postrange.py` `convert_weak_to_global`, which
  makes global every output range that each `STAGE` reads, and
  `Scheduler.apply_opt`, which splits any axis into threads and takes a
  tensor core in a kernel with an `Ops.CALL`; `codegen/opt/heuristic.py`
  `hand_coded_optimizations`, which ranks such axes for threads;
  `codegen/gpudims.py` `group_gpudims`, which masks only a global store, to
  the threads whose local indices it misses are 0.
- **tolk:** `Postrange.Scheduler.opaque`, `unread_by_opaque`,
  `convert_weak_to_global` and `apply_opt`; `Heuristic.streams` and the
  heuristic's local splits.
- **Differs:** an axis that the sources of some call, of a body or of code
  in the target's language, do not read stays a loop: it is not made
  global, a local split of it (a group, for a reduce axis) is refused, and
  the heuristic gives it no threads. A tensor core, whose warp is threads
  along axes no call reads, is refused in a kernel with a call, and the
  heuristic streams no contraction there. tinygrad gives such an axis
  threads, and every thread runs the call. An expression in the target's
  language is a call too (b63ad7ead), whose reader writes it inline.
- **Reason:** (e): `n[0] += 1` by a call or by code, beside `out[i] = a[i] +
  1` over 64 `i` on CUDA, runs in each of the 16 threads the heuristic
  gives `i`, and beside a sum over 4096 `r` in each of the 16 threads of the
  group it makes: `n` counts 16 for 1. A call can write anything, so masking it
  to one thread of each such axis, as a global store is, would keep the
  threads only where no other thread reads what it writes, and drop what it
  writes to a thread's own registers in the others.
- **Pinned by:** the Codegen suite: `calls, custom code and stores on CUDA ›
  one beside stores across threads runs once`, `› one beside a sum runs
  once` (they skip without a GPU). The Postrange suite, each case a call of
  a body, a statement and an expression: `axes a call or custom code reads ›
  unread_by_opaque is the axes its sources do not read`, `›
  convert_weak_to_global gives workgroups only to an axis its sources read`,
  `› apply_opt refuses a local split of an axis its sources do not read`,
  `› a group is refused over a reduce axis its sources do not read`, `› a
  tensor core is refused in a kernel with one`. The Heuristic suite: `a
  kernel whose call reads no axis takes no threads`, on CUDA's renderer.

## D275. Clang compiles with LLVM's IR verifier on

- **tinygrad:** `runtime/support/compiler_cpu.py` `ClangCompiler.compile`
  (Clang's driver with its defaults, which in a release build pass
  `-disable-llvm-verifier` to the compiler proper).
- **tolk:** `Compiler_cpu.cc1`, which drops `-disable-llvm-verifier` from
  the command Clang states, and `Compiler_cpu.clang`'s `table`, which
  digests the command run (D113).
- **Differs:** the compiler proper runs with the verifier on: it checks the
  IR Clang makes of the source before the optimizations, and again before
  instruction selection, and invalid IR stops the compile with a diagnostic
  that names the function, which `Renderer.Compiler.Compile_error` carries.
  On fudge it costs 0.5-2.2% of a kernel's compile (cachegrind's
  instruction counts). The verifier after every pass
  (`-llvm-verify-each`), which cost 6.6-36% and names the pass, not the
  function, is not used: both cases below survive to instruction selection,
  where the verifier above stops them.
- **Reason:** (e): an optimization that writes invalid IR goes unseen by a
  release Clang. LLVM 19's straight-line vectorizer wrote `trunc <4 x i8>
  ... to <4 x i32>` for rune's routed rows (D167), which compiled into
  garbage row numbers; LLVM 18's wrote `sext <4 x i32> to <4 x i16>` for
  `r_3_2`, which crashed instruction selection. D167 turns that vectorizer
  off for those releases and LLVM 20, whose wrong values were valid IR;
  other Clangs and Apple's are unchecked, and with the verifier on, a
  defect of their passes of that kind is a compile error instead of wrong
  values. With the verifier, Clang 18 rejects `r_3_2` naming it, and Clang
  19 `E_16_2_4`. tinygrad's own LLVM compiler verifies its input and runs the
  verifier after every pass (`runtime/support/compiler_llvm.py`
  `LLVMCompiler.__init__`, `LLVMCompiler.compile`).
- **Pinned by:** `Tolk.Compiler_cpu › the compiler proper › runs with LLVM's IR
  verifier on`, on every POSIX host, and `› a source that the straight-line
  vectorizer of LLVM 19 or Apple's Clang 17 makes invalid raises Compile_error
  naming its function`, under a Clang of LLVM 19 with that vectorizer turned
  back on.

## D280. An effect keeps its ranges when what it reads folds

- **tinygrad:** `codegen/__init__.py` `full_rewrite_to_sink` (simplifies a
  kernel's indices and ranges with nothing holding an effect's ranges),
  `uop/symbolic.py` `symbolic` (a value whose bounds meet folds to a
  constant) and `uop/ops.py` `UOp._ranges`, `UOp.ranges` (a node depends on
  the ranges its sources depend on).
- **tolk:** `Simplify.pin_effects`, `Simplify.pm_unpin_effects` and
  `Simplify.pinned`, called by `Codegen.full_rewrite_to_sink` and `Isa.select`.
- **Differs:** effects are pinned while values fold, and bare while structure is
  read. While a pass folds, stores and calls read their storage through an
  `After` of the ranges they depend on, and after it each of these ranges goes
  where the effect depends on it without the `After`. So one stays only where
  the pass removed it: from a place (`C[r // 8] += 1` over `r < 8`), a value
  (`x[0] = r // 8`) or a guard that folds once its range shrinks to it. tinygrad
  folds the index to `0`, and the effect, which no longer depends on `r`, runs
  once: it counts 1 where 0, 5 or 8 is wanted, and stores in a loop that runs no
  trip. Four stretches fold: indices and ranges before the expander, values and
  accesses after it, branches with the fold that follows them, and the selection
  of instructions, to which `x | -1` is a constant whatever branch `x` was
  loaded in. Nothing folds outside them: `Isa.select` is the last, and what
  follows it works on the list. `Branches.split` folds as it chooses, so it
  weighs a place by the loads of its offsets, which a pin is none of. Between
  the stretches the expander gives lanes by what an effect depends on,
  `Store_lanes` takes a store whose storage does not vary with the loop, and
  `Gpudims` tells a store that misses a launch index, which it masks, from one
  that a loop repeats. An `After` that stays is one of ranges alone, which
  places no barrier, even where a loop's bound was loaded after a shared store;
  a builder's own `After` of ranges alone places none either. One that a builder
  wrote loses the ranges the effect depends on without it, which places nothing
  differently. One on a register that an offset or a value reads, as the count
  of a loop at which a store of the loop stores, stays: that read runs by
  itself, and not where the effect does. The expander drops an `After`'s upcast
  ranges, so lanes of a range an effect reads only through the `After` would run
  it once: such a range, if weak, breaks its promise, which a store whose cells
  show it is refused for before any optimisation (D333), and a serial one takes
  no lanes.
- **Reason:** (e): an effect that runs once per step of its loops as built
  runs once, or runs in a loop of no trip.
- **Pinned by:** the Codegen suite's `effects at an index that folds run as
  often as written`; the shared instruction suite's `a loop of as many trips as
  it is told`, `a loop of no trip stores nothing, by`, `a row stores the side
  that its condition chooses` and `a loop loads what its trip stored`; the
  Selection suite's `a row's store is selected behind its test`, for every
  instruction set; the Simplify suite's `a store in a loop keeps a register's
  order on the loop where it reads the register as its`;
  `reg_placeholder_then_reduce`'s goldens, and the kernels the Heuristic,
  Postrange, Search and Simplify suites record where their passes receive them,
  which carry the `After`s.

## D285. A loop holding a barrier or a matrix instruction has a uniform bound

- **tinygrad:** `codegen/__init__.py` `full_rewrite_to_sink`, which places
  the implicit barriers and lowers the ranges to hardware indices with no
  check of the loops a barrier runs in; `codegen/opt/postrange.py`
  `apply_opts`, which runs the heuristic, or BEAM, on any kernel without a
  `STAGE`.
- **tolk:** `Uniform.varying`, `Uniform.check` and its call in
  `Codegen.full_rewrite_to_sink` after `pm_implicit_barriers`;
  `Postrange.apply_opts` (`threads_fixed`), `Compile.holds_threads` and
  `Heuristic.row`, through `Postrange.fixes_threads`.
- **Differs:** a kernel whose barrier, matrix multiply-accumulate, or call
  of a body holding one, runs in a serial loop whose trips may differ
  between a workgroup's threads is refused when lowered, naming the kernel,
  the operation and the loop, under `SPEC=0` too. Neither the heuristic nor
  a search optimises a kernel that holds, or calls a body that holds,
  workgroup storage, a barrier, a matrix multiply-accumulate or code in the
  target's language; the optimisations such a kernel lists still apply.
  Register storage is each thread's own at any split, and D340's rules keep
  the lanes and threads off the ranges its cells and readers depend on; it
  shares nothing between a workgroup's threads either, so a launch member
  holding it joins members of any threads (`Compile.holds_threads`). The row
  layout alone still takes no kernel holding it (`Heuristic.row`): its
  splits meet D340's rules only as they are applied, where a marked row
  kernel has no other layout.
- **Reason:** (e): a barrier some threads skip, or reach fewer times, hangs
  the workgroup or reads workgroup memory not yet written, and tinygrad
  compiles a barrier in a loop bounded by a thread index without a word.
  Its heuristic splits a hand-made kernel's axes into threads and lanes
  while the kernel's workgroup buffers stay sized for one workgroup: on
  CUDA, a kernel reading its neighbour's staged value computed 224 of 256
  values wrong, and one whose staging loop got its bound from
  `threadIdx.y`, around a barrier, once hung the GPU.
- **Pinned by:** `Tolk.Uniform` (`varying`, `check`); `Tolk.Postrange`'s
  `apply_opts › neither hand-optimises nor searches a kernel whose builder
  fixed its threads with`, `› hand-optimises a kernel through a register,
  each thread's own, into threads but no lanes` and `› applies the
  optimisations a kernel whose builder fixed its threads asks for`;
  `Tolk.Codegen`'s `kernels whose builder fixed their threads`, on CUDA;
  and the tolk, rune, jera and kaun suites, which lower every kernel
  through the check.

## D300. A streamed thread loads a pair of float32 values at once

- **tinygrad:** streams nothing (D89); its `codegen/opt/heuristic.py`
  `hand_coded_optimizations` unrolls the last reduce range whole when it is
  at most 32 and few lanes are upcast, which the stream's own unroll leaves
  no room for.
- **tolk:** `Heuristic.stream`'s rows layout (`unroll_together`,
  `Heuristic.vector_bytes`, `Heuristic.line_bytes`).
- **Differs:** after the lanes and the unroll of the loads in flight, each
  contracted range that no split has taken, other than the lanes', and
  along which the other operand is read at unit stride, is unrolled whole
  where its values there fit one 16-byte load and 32 lanes, stepping the
  other operand by its stride along the lanes' range, load across more
  than a 128-byte line. A byte's two MXFP4 values multiply the other
  operand at `2 b` and `2 b + 1`: in a loop of 2 trips 32 lanes load
  float32 values 8 bytes apart, over two lines a load with half of each
  unused; unrolled, each thread loads its pair as one 8-byte vector.
  bfloat16 activations, whose 32 loads 4 bytes apart span one line, keep
  the loop. A refused split is skipped, as the in-flight unroll's is.
- **Reason:** (d): kaun's `Quant/cuda/routed-product-512-tokens`,
  gpt-oss-20b's gate and up projection on float32 activations, takes
  24.4-25.9 to 12.6-12.9 ms on fudge. Unrolled for bfloat16 too, 12 and 17
  rows ran 1.1-1.15 times faster and 16 and 32 rows 1.1-1.2 times slower,
  so bfloat16 keeps the loop until a rule separates them. AMD and Metal take
  the same rule, unmeasured.
- **Pinned by:** the Heuristic suite's `streaming › no loop is left over
  the other operand's values of one load`, over the recorded streamed
  kernels, with the layouts in the suite's `cases.tolk`
  (`gpt_oss_gate_up`, `gpt_oss_down`, `mxfp4_m12`, `routed_blocks`,
  `vecmat_decoded`); kaun's
  `Quant/cuda/mxfp4-product-of-16384-64-float32-tokens` and
  `Quant/cuda/routed-product-512-tokens`, whose fudge baselines (the first
  recorded before D300, the second not yet recorded) wait for the
  scheduled re-record.

## D320. The CUDA device's kernels compile to a cubin

- **tinygrad:** `renderer/cstyle.py` `CUDARenderer.__init__` (gives
  `NVRTCCompiler` `ptx=True` for the device `CUDA`);
  `runtime/support/compiler_cuda.py` `NVRTCCompiler.compile` (then returns
  PTX); `runtime/ops_cuda.py` `CUDADevice.function` (whose
  `cuModuleLoadData` translates it for the GPU).
- **tolk:** `Cstyle.cuda`, which makes `Compiler_cuda.nvrtc ~ptx:false` for
  every device.
- **Differs:** NVRTC compiles the CUDA device's kernels to a cubin of the
  device's architecture, as it does the NV device's, and the disk cache
  keeps the cubin. The driver loads it as it is, where it would translate
  PTX at each load and keep its work only in its own cache, which a later
  process may miss: the cache is bounded and per user, keyed by the driver,
  and off under `CUDA_CACHE_DISABLE`. NVRTC is given the device's
  architecture in either form, and the disk cache keys binaries by it, so a
  binary is only loaded on a GPU of that architecture; one NVRTC does not
  know is refused in both. The GPU's code is that of NVRTC's assembler
  rather than the driver's, which differ where their versions do; PTX's
  semantics and `--fmad=false` fix the values either way.
- **Reason:** (d): a later process's first call, every binary read back
  from the disk cache and the driver's cache missing, on fudge: rune's
  `cuda/sin-nested-8` kernel loads in 40.7 ms as PTX and 0.19 ms as a
  cubin, and a two-layer gpt-oss-20b's 12-token prefill takes 710-1050 ms
  with PTX against 58-131 ms with cubins. A cold compile is no slower with
  cubins: a slowdown once found in whole calls timed under load did not
  hold interleaved.
- **Pinned by:** the Cstyle suite's `cuda › a device's kernel compiles to a
  cubin › CUDA`; rune's compile bench rows
  `cuda/sin-nested-8` and `warm/cuda/sin-nested-8`, whose processes run
  with the driver's cache off; their wall-clock baselines are missing until
  fudge's scheduled recording of every suite.

## D305. A reduce under a uniform gate runs its loop only where the gate holds

- **tinygrad:** `codegen/__init__.py` `full_rewrite_to_sink`, which runs the
  post-optimisation symbolic pass and then the expander: a reduce whose
  result a gate selects, or whose store a gate guards, runs every trip of
  its loops in every workgroup, where the gate fails too.
- **tolk:** `Uniform_gates.lift`, after the post-optimisation
  symbolic pass (`Simplify.optimized`), through `Uniform.varying`;
  `Shape.fold_where_closure`, whose assumption leaves each range whole
  (`Ops.assuming`);
  `Uniform_gates.by_memory` and its use in `Codegen.apply_opts`.
- **Differs:** a value computed by casts and arithmetic from one reduce,
  which `where (g, v, e)` selects where `g` holds (or where it fails) or a
  store through `where (g, i, Invalid)` writes, gets the reduce's outermost
  serial loop bounded by `where (c, n, 0)`: `c` the conjunction of the
  clauses of `g` that are the same for every thread of a workgroup and read
  only ranges the reduce runs inside. A workgroup whose clauses fail skips
  the loop and its loads; the reduce's identity it then holds is never
  read. Each arm of a selection is bounded alone. The rewrite declines when
  no clause is uniform, when the reduce has no bounded serial loop, or when
  a node of the reduce that computes from the loop is read outside it, as by
  a second reduce over the loop. A selection's condition, assumed within its
  arms, stops at a range: the lifted bound holds the condition, and
  rewriting the bound inside an arm would fork a second loop of the range's
  identity. A kernel that the rewrite, taking every value as uniform before
  the opts, would give a loop bounded by a value read from memory takes the
  heuristic's optimisations when a search is asked for, as a kernel whose
  loop's bound reads memory does (D255): the search times on storage of unspecified
  contents, where such a gate switches the blocks off. tinygrad searches
  every kernel. Routing data chosen for the search would make a kernel's
  program depend on one model's data.
- **Reason:** (d): rune's routed product (`Lower_reduce`, blocks of 64 rows
  of one group), whose blocks past the groups' hold only padding rows, which
  it states as `Invalid` and the gated store carries. kaun's former
  `GptOss/experts-at-prefill-512` (random weights) took 3.29 ms without the
  rewrite and 2.80 ms with it (minima of four interleaved rounds). Searched, the
  routed product at prefill 512 timed 6.84 us
  against 8810 us in the model, 94% of the step's loss under BEAM. Leaving a
  range whole in `fold_where_closure` is part of that
  rewrite: tinygrad makes no bound that holds a condition, and without it a
  lifted kernel with a load gated by the loop's own clause does not compile.
- **Pinned by:** `Tolk.Codegen`'s `reduces under a uniform gate` (on the
  host and CUDA); `Tolk.Shape › symbolic › selections › a range's
  bound keeps the condition whatever the branch`; the goldens
  `uniform_gate_reduce`, `uniform_gate_store` and `varying_gate_reduce`;
  rune's `rows in blocks give eager's integers and hold their bound`;
  gpt-oss's `prefill/512`, and the
  tolk bench's `gated/bf16-2048-5-of-16-blocks-off` and
  `gated/bf16-2048-all-on`; `Tolk.Search on the host`'s `a gate read from
  memory › a kernel whose sum a gate read from memory selects is not
  searched, and takes the heuristic's optimisations` and `› a kernel whose
  sum a gate of its indices selects is searched`.

## D315. A global store is masked by the workgroup indices it does not use

- **tinygrad:** `codegen/gpudims.py` `group_gpudims`, which masks a global
  store to the threads whose local indices its index misses are 0, and runs
  it in every workgroup.
- **tolk:** `Gpudims.group_gpudims`.
- **Differs:** a store to global memory whose index, its validity included,
  does not use a workgroup index is masked to the workgroups whose unused
  indices are 0, as it is to such threads. tinygrad runs it in every
  workgroup. The store alone is masked: a load through the same index, which
  tinygrad masks with it, reads its element in every thread.
- **Reason:** (e): where threads share a reduction that reads the element its
  store writes, all but the first read 0 for it. And `n[0] = n[0] + 1`, which no range holds, beside `out[i] =
  a[i] + 1` over 2^20 `i` on CUDA, runs in each of the 8192 workgroups the
  heuristic makes, and a workgroup that starts after another's write reads
  it: `n` counts 10 to 13 for 1. A store to global memory whose index does
  not read a thread range a builder wrote runs in the thread where that
  range is 0, as `Ops.Axis_type` defines it; under a weak range made
  global, such a store breaks the range's promise (D333).
- **Pinned by:** the Codegen suite: `calls, custom code and stores on CUDA ›
  a plain store beside stores across workgroups runs once`, `› a store
  whose folded index is bound to a loop runs once a step`, its storage read
  through an `After` of the loop (D280), `› a store valid at one point
  runs there` (they skip without a GPU). The Gpudims suite:
  `group_gpudims_masks_a_store_by_its_missing_global.tolk`, and for loads
  `writes what the kernel writes, each element once for each point of the
  indices its store uses`.

## D330. The kernels of one marked write are unordered whichever Afters list them

- **tinygrad:** `codegen/__init__.py` `create_schedule`'s write-after-read
  edges, which order a kernel reading a state before the other kernels of
  every `AFTER` over that state but the `AFTER` the read was listed under
  (`if a is u: continue`), and raise "cycle detected in assign graph" where
  those edges form a cycle. One kernel per store (`codegen/rangeify.py`
  `split_kernel`) lists each kernel under one `AFTER`, so its stores never
  meet the case.
- **tolk:** `Schedule.relation`.
- **Differs:** a kernel reading a state runs before every other kernel of
  each write over it. A kernel of a write marked disjoint (D405) that two
  `AFTER`s list, as one whose stores share their loops (D137) into `p` and
  `q`, reads `q` as the store it makes there, beside the other kernels of
  `q`'s write, and is ordered before none of them, as it would be listed
  under that write alone. tinygrad orders it, through its read listed under
  `p`'s write, before them. A kernel of an unmarked write has no such
  exemption: through an argument it does not write it reads the state
  before the write's other kernels, where tinygrad skips every read listed
  under the write. A launch of the kernels of one write holds them apart
  unless the write is marked disjoint (D405).
- **Reason:** (b): rune's split program `[a; b] - [b; a]`, two assemblies of
  the same computed pieces stored into their regions of two buffers, makes
  two kernels, each storing a column of both. Each was ordered before the
  other, and no copy cuts the cycle, since each read is the kernel's own
  store; the program was declined, and over a set without kernels it
  raises.
- **Pinned by:** the `Tolk.Schedule` suite: `create_schedule › a schedule copies
  a state iff its kernels form a cycle`, and `create_linear_with_vars › writes
  over states › stores crossed into two buffers write both`; rune's
  `Jit_devices › compiled programs › crossed assemblies of computed pieces give
  eager's bits`.

## D331. A reduce of no trip, and a range of no trip, compile

- **tinygrad:** `codegen/simplify.py` `merge_ranges` (merges a range of size
  0 into a range of the size it has, the same node, and substitutes its
  quotient for it); `codegen/opt/heuristic.py` `hand_coded_optimizations`
  (optimises a kernel that runs no trip of a range as any other).
- **tolk:** `Simplify.pm_simplify_ranges` and
  `Heuristic.hand_coded_optimizations`.
- **Differs:** a range known to run no trip merges with none (D723). A kernel
  holding a range of no trip takes no hand-coded optimisation, since it does no
  work along that range to share among lanes or threads: an unoptimised one
  writes the same values, a sum over no trip its identity.
- **Reason:** (e): tinygrad raises on kernels built by hand that compute a
  value. `out[i, j] = Σ_k a[i, k] b[k, j]` over no row `i`, `graph_rewrite`
  stalls, its substitution reaching itself; over no `k`, the heuristic's
  upcast of `j` by 4 merges loads of `b`, which holds no element, into a
  vector past its end ("invalid shrink"). tolk raised the same, and on CUDA
  its streamed product found no contracted range, and on the host over no
  column an upcast of rows put two lanes' stores at one address ("attempting
  multiple stores").
- **Pinned by:** the Codegen suite's `kernels of few trips › on the host,
  write what they compute node by node` and `› on CUDA, ...`, against the
  interpreter, with and without the heuristic, their indices in the weak
  integer or `Int32`.

## D333. A weak range is its builder's promise, refused where a store breaks it

- **tinygrad:** `uop/ops.py` `AxisType` (whose `WEAK` trips may run in
  parallel or be upcast, and `LOOP` ones run in order, with nothing said of
  the stores that allow it); `codegen/opt/postrange.py` `apply_opts` (which
  optimises a kernel whatever its stores) and `shift_to` (which splits a
  range whatever its bound reads, by any amount that divides it).
- **tolk:** `Ops.Axis_type.Weak`, which states the promise;
  `Postrange.apply_opts`, which refutes it before any optimisation
  (`refute_weak`); `Postrange.Scheduler.split_size`.
- **Differs:** a weak range is its builder's promise that two points of the
  kernel whose values of it differ never meet at a cell of global or
  workgroup memory that one of them writes, so its trips may become lanes,
  threads or host blocks; a value carried from trip to trip needs a `Loop`.
  Before any optimisation, a store to global or workgroup memory raises
  where it names fewer cells than it has points along one of its weak
  ranges, or along all of them together, its validity and gate reading none
  of them: an offset's cells are the multiples of the greatest common
  divisor of the constant factors of its terms that read the ranges,
  between those terms' least and greatest sums, and a range's points are
  counted over every value of the variables. Only a range whose bound is a
  constant or a variable is counted, its points at the bound's greatest
  value, which some launch reaches for every such bound at once. A range
  whose bound reads memory or another range is not known at launch, and no
  split makes it lanes or threads. tinygrad optimises such kernels as any
  other.
  - Silent, as broken promises whose result is unspecified: a store whose
    validity or gate reads the ranges; two stores whose cells meet across
    points (`A[r] = 1; A[r + 1] = 2`); a read at a cell another point writes
    (`C[r + 1] = C[r] + 1`); cells that memory names; the effects of calls
    and custom code; a store whose cells are few only at some value of the
    variables (`O[r // m]`).
  - A range whose points another range's bound restricts can be refused
    falsely (`O[max(i, 1) + 4 j]` over `j < i`).
- **Reason:** (e): at the pinned commit, `C[r // 8] += 1` over a weak
  `r < 16` upcast by 4 counts 2 a cell where 8 is wanted, and on a GPU its
  threads race; `C[i] += 1` over `j < 4 (i + 1)`, `j` upcast by 4, counts
  `[1; 2]` for `[4; 8]`.
- **Pinned by:** the Codegen suite's `weak ranges` group: the refusals of
  `C[r // 8] += 1` over a weak `r < 16` on lanes, in host blocks and on
  threads, and over `r < 8`, of `C[r + s] += 1`, `C[0] += 1` after `r`,
  `O[0] = r`, `O[r // 8] = 5`, `C[16 (r // 8)] += 1`, `O[2i + 2j] = 1` and
  workgroup memory staged under a weak range; the counts of the same stores
  over serial ranges; the kernels it does not refuse (a packed triangle, a
  store gated or valid at one point, loaded and variable bounds, bounds that
  share a variable, a range of no trip, a scatter to cells memory names);
  and the refused upcast of `j < 4 (i + 1)`.

## D335. A long arange is laid out in rows, typed by its last element

- **tinygrad:** `mixin/op.py` `arange`: its type is checked and chosen from
  `start` and `stop - step`, and its elements are the running sum
  (`_cumalu`, `OpMixin._cumalu`) of `n` steps, whose pool
  (`mixin/movement.py` `_pool`) repeats the input to `(n + 1)(2n - 1)`
  elements before it cuts the windows.
- **tolk:** `Shape.arange` and its `run`.
- **Differs:** up to 1518500249 elements, the most whose pool's views fit
  an OCaml `int`, an arange is tinygrad's running sum. A longer one of `n`
  elements lays them out in rows of `b`, the power of two with
  `b² <= n < 4b²`: an element is its row's first element, an arange by
  `b * step`, plus its offset along the row, an arange by `step`, each
  built the same way. A float arange that long is laid out in `Int64` and
  cast, so each element is its integer rounded once. An arange of more than
  `max_int - 2^30` elements raises. The type of a nonempty arange is
  checked and chosen from `start` and its last element,
  `start + (n - 1) * step`, where tinygrad reads `stop - step`, and its
  length and bounds are computed exactly.
- **Reason:** rows: (a): a shape is an OCaml `int`, 63 bits, where
  tinygrad's is a Python integer, and the pool's views past `max_int`
  elements raised. (b): rune's `Unique`, which numbers its rows by an
  arange, lowers up to `2^31` rows and raised past 1518500249. A row and a
  column of about `sqrt n` elements keep both aranges within an int's views,
  and their kernel is elementwise. Rows summed
  in a float type would round each part: `Float32` elements were off by
  hundreds near `10^10`. Bounds: (e): when `stop - start` is not a multiple
  of `step`, the last element passes `stop - step`, and `arange ~dtype:Int8
  ~step:2 129` wraps its last element, 128, to -128 in tinygrad.
- **Pinned by:** the Ops suite's `aranges › an arange's element i is start +
  i * step at any length`, over integer and float types; `movement ›
  arange raises for more than max_int - 2^30 elements`, `› arange counts its
  elements past an int's range` and `› arange's type holds its last
  element, past [stop - step]`; the Tolk_engine suite's `aranges › an
  arange past 2^31 elements holds start + i * step`, on the host and on
  each GPU; rune's `Lower_index › numbering › a Unique of 2^31 rows is
  lowered`.

## D340. Lanes keep registers apart and threads keep the code around them

- **tinygrad:** `codegen/opt/postrange.py` `convert_weak_to_global` (makes
  a weak output range global whatever the code around it), `shift_to`
  (splits a range into lanes whatever its register stores read) and
  `upcastable_dims`.
- **tolk:** `Postrange.Scheduler.threadless`, which `convert_weak_to_global`,
  the splits of `apply_opt` and `Heuristic`'s local splits read;
  `Postrange.in_backedges`, which `threadless`, `try_core` and `Blocks.split`
  read; `apply_opt` and `upcastable_dims` for lanes; `Shape.written_params`.
- **Differs:**
  - Lanes: the lanes of a range share one thread's registers, so a range
    takes no lanes where a register store's cells, value or gate, a register
    stage's cells, or the condition a back edge repeats on, depends on it in
    data, a register load
    by its offsets and gate alone, an `After` by its first source, a
    reduction by its value less the ranges it closes. Under the weak
    promise a step reads a register cell only after writing it, or one no
    step writes, so a register store that depends on no lane writes what
    each step would.
  - Threads: threads run unordered with the code outside their range, and
    an effect that does not depend on a thread range runs in one of its
    threads, so a weak range takes no threads (it stays weak, and a local
    split of it is refused) where an effect depending on it and one not
    depending on it access one storage of global or workgroup memory, one
    of them writing it, or the second reads a register the first writes. A
    range inside a loop a back edge repeats, one an operation running in the
    loop ends, takes no threads, nor a block on the host (D80): the loop's
    condition decides each trip for all of its steps.
  - Tensor cores: a core's instruction runs across its warp's threads
    together, so no core takes a reduction inside a loop a back edge repeats:
    the warp's threads may leave the loop at different trips.
  - Effects are stores, calls, which write the arguments their body writes,
    and code, which writes every pointer it is passed; a body lowered to
    lines inside a kernel writes what its stores write.

  tinygrad splits and makes global such ranges as any other.
- **Reason:** (e): over a weak `r < 8`, `R[0] = A[r] + 1; D[r] = R[0]`
  upcast by 4 stores `[4; 4; 4; 4; 8; 8; 8; 8]` for `[1; …; 8]`, on CUDA
  too once `r` is global, and `R[r // 4]` the same; `S[0] = T[r]` over a
  table each step fills stores `[0; 0; 0; 0; 4; 4; 4; 4]` for `[0; …; 7]`;
  a counter repeated while below `r + 1` or `T[r]` fails verification. On
  CUDA, `G[r] = A[r]` over 65536 steps then `D[0] = G[65535]` reads 0 for
  65535, by a store, a call or code; `R[0] = A[r]` then `D[0] = R[0]` reads
  0 for 7; `G[0] = 5` before `r`, read at every step, reads 0 in some
  workgroups. Over a weak `l < 64`, a loop adding 1 to a row of 256 over a weak
  `j`, repeated while `F[l]`, counted down, is above 0, got `j` split into 16
  threads, one of which wrote `F[l]` while the others read it for their own
  exit: on CUDA 10080 of the 16384 cells were wrong. On the host, the same loop
  over a row of 16384, repeated while its first cell is below `T[l]`, ran `j` in
  blocks of its own, each repeating its part of the row on a condition another
  block wrote, and left cells at 362 where 1 was due.
- **Pinned by:** the Codegen suite's `lanes and threads` group: the register
  kernels under a split, against their serial values, and the refusals of
  `R[0]`, `R[r // 4]`, `R[2x + y]` and `R[r]; R[r + 1]` scratch, a table read at
  `T[r]` or through an index valid where `r < 4`, a store valid where `r < 4`,
  counters to `r + 1` and `T[r]`, and a register written per step beside a
  reduction, upcast; the axes `upcastable_dims` leaves out; scratch over a range
  made global; the splits kept (a counter to 3, a register written from another,
  a register ordered after a store, a register beside or holding a reduction,
  its range unrolled); the ranges given no threads on CUDA under the heuristic
  and their values (reads after, a register read after, a write before, writes
  by a call and by code), the local splits refused, the range a read-only call
  keeps global, a lowered body's writes, and a range inside a back edge: given
  no threads on CUDA, refused a local split, its values on CUDA, and run in no
  host block, with its values on the host. `› a reduction inside a back edge
  takes no tensor core` pins the core's refusal message only: its condition
  reads `F[i n + j]`, so `lane_bound` already refuses the core's lanes. The case
  that tells the refusal apart, a register condition varying along `N` on RDNA 3
  and along `M` on Metal, which pass `lane_bound`, comes when a register no
  longer fixes a kernel's threads (`Postrange.fixes_threads`).

## D342. An integer operation is defined where C leaves it undefined

Two parts of one rule, `Cstyle.pm_wrap_signed` and
`Decomp_op.pm_defined_div_shift`, and a fold that keeps it, in
`Shape.symbolic_simple`: tolk's integers wrap at their width, `Ops.exec_alu`
states every value, and no operation is left to C's undefined behaviour or
folded to another value.

### A signed operation that may overflow computes in its unsigned type

- **tinygrad:** `renderer/cstyle.py` `code_for_op` (writes `+`, `-`, `*`, a
  unary `-` and `<<` whatever the integer type) and `pm_narrow_uint` (for an
  unsigned char or short alone); `runtime/support/compiler_cpu.py`
  `ClangCompiler.compile` (Clang, without `-fwrapv`); `codegen/decomp/op.py`
  `get_late_rewrite_patterns` (a product by a power of two becomes a left
  shift, of a signed operand too).
- **tolk:** `Cstyle.pm_wrap_signed`, in the extra matchers of
  `Cstyle.clang`, `Cstyle.cuda`, `Cstyle.hip` and `Cstyle.metal`.
- **Differs:** C computes an operation on a signed integer in `int`, or in
  `long long` for a 64-bit one, and leaves its overflow undefined, as it
  does a left shift of a negative value; CUDA, HIP and Metal follow C++,
  which does the same, and a compiler takes either for impossible. tolk's
  integers wrap at their width (`Ops.exec_alu`). An `Add`, `Sub`, `Mul`,
  `Neg`, `Shl` or `Mulacc` of a signed type computes in the unsigned type of
  `int`'s or `long long`'s width, its operands converted, and converts
  back, unless its operands' bounds (`Ops.operand_bounds`) keep its exact
  result in that type and, for a shift, the shifted value at or above 0 and
  the count below the width. An index, whose bounds chose its width, keeps
  tinygrad's source; a value loaded, or decomposed from a float's bits, does
  not. The conversion back of a value past the signed type keeps its low
  bits on every compiler tolk targets, as D17's narrowing does. `-fwrapv`
  would cover Clang alone: NVRTC's library holds no such option. On fudge,
  the kernels of the bench rows it changes (`host/sin_nested_8`,
  `host/normal_f64`, `gpt_oss/gpt_oss_decode_values`, `stream/decode-keys`,
  `stream/routed-argmax-16-bf16`) compile to the same machine code, Clang's
  and SASS, as before, and the stages that linearize and render such operations
  allocate up to 14% more words (`embedding/render`), for the casts.
- **Reason:** (e): at the pinned commit, a CUDA kernel computes
  `x + y < x` of int32 as `y < 0`, true where `x + y` wraps below `x`.
- **Pinned by:** the Cstyle suite's `a signed integer's sum, difference,
  product, negation and left shift wrap at its width, as Ops.exec_alu
  computes them`, on the host (`clang › on the host`) and on each GPU
  (`metal › on Metal`, `cuda › on CUDA` and `› on NV`, `hip › on AMD`, run
  on fudge's CUDA and NV); rune's `Numerics › integer arithmetic at its type's
  edges gives eager's values`, shifts included, and its GPU
  suite's `integers ›` the same law.

### A division that may overflow and a shift past the width are defined

- **tinygrad:** `renderer/cstyle.py` `code_for_op` (writes `/`, `%`, `<<`
  and `>>` whatever their operands).
- **tolk:** `Decomp_op.pm_defined_div_shift`, in the extra matchers of
  `Cstyle.clang`, `Cstyle.cuda`, `Cstyle.hip` and `Cstyle.metal`.
- **Differs:** C leaves undefined a signed division of the least value by
  -1, its quotient's and its remainder's, and a shift by a count at or past
  the width of the promoted operand; CUDA, HIP and Metal follow C++, which
  does the same, and a vector lane of a narrow type, which C does not
  promote, is undefined from its own width. x86 traps on that division,
  scalar or in a lane. tolk's integers wrap at their width
  (`Ops.exec_alu`), as nx states its values: the quotient is the least
  value, the remainder 0, a left shift and an unsigned right shift past the
  width 0, and a signed right shift 0 or -1.
  - A `Truncdiv` or `Truncmod` of a signed type whose operands' bounds
    (`Ops.operand_bounds`) reach the least value and -1 divides the
    magnitudes in the unsigned type of its width and takes the quotient's
    sign from the operands' or the remainder's from the dividend's.
  - A `Shl` or `Shr` whose count's bounds, in the count's own type (a
    `Uint32` count of a narrow value included), leave 0 to the width less
    one shifts by the count's low bits and selects 0 past the width, or for
    a signed right shift shifts by the count capped at the width less one.
    D342's shift reads its count so too.
  - An index's division by a positive constant and a shift by a constant
    count keep tinygrad's source.
  - A shift's count is a number of bits, read at no width.
    `Ops.operand_bounds` keeps a count's own bounds, and `Ops.exec_alu`
    takes a count of any size: a left shift's value is 0 at or past the
    width of a committed type, a right shift the floor at any size. A left
    shift nothing truncates, by more than `Ops.max_exact_shift` bits, has no
    value, where tinygrad's Python integer would exhaust memory. A count at
    or past the width keeps the `(x & mask) >> k` rule, which tinygrad
    applies, from dropping a mask that clears the sign. tinygrad's fold of a
    constant and a bare count (`uop/symbolic.py`) commits the count at the
    operand's type, which wraps it; `Symbolic`'s fold reads it as it is.
  - tinygrad's `uop/weak.py` `commit_srcs_at` commits a weak count at the
    operand's type too: a uint8 shifted left by 256 is itself. tolk's
    `Uop_weak.commit_srcs_at` saturates a literal count at or past the
    width at the width, which every integer type holds, as it does a weak
    expression count always past it, and a weak expression count the
    operand's type does not hold at its own committed type, then converts
    it to the operand's; one whose known bounds no 64-bit integer type holds
    (`Ops.fits_no_int`), and that is not always past the width, is refused,
    since wrapped it would shift by the wrong number. A shift of a weak
    operand has no such type and commits as any weak expression does. A
    weak count does not widen the type its shift computes at.
  - tinygrad's `codegen/decomp/dtype.py` `l2i` emulates a 64-bit shift from
    the count's low word: a count of 2^32 shifts by 0, a count of 64 or more
    by its low 6 bits, and a `Uint32` count fails. tolk's reads both words
    of the count, applies this rule past the width (0, or the sign fill for
    a signed right shift), and takes the low word of a `Uint32` count. A
    count whose bounds lie in 0 to 63 is read as tinygrad reads it.
- **Reason:** (e): at the pinned commit, the host's kernel of an int32
  division of the least value by -1 dies with SIGFPE, on the host's vector
  lanes a uint8 shifted right by 8 is itself, where it is 0, a masked
  negative int32 shifted right by 32 is -1, where it is 0, a uint16
  constant 1 shifted left by 65536 folds to 1, where it is 0, a uint8
  shifted left by a weak count of 256 is itself, where it is 0, and on a
  target emulating 64-bit integers a shift by a count of 2^32 is by 0,
  where it is past the width.
- **Pinned by:** the Cstyle suite's `a division by 0, the least value's by
  -1 and a shift past the width are what Ops.exec_alu computes`, on the
  host (`clang › on the host`) and on each GPU (`metal › on Metal`, `cuda
  › on CUDA` and `› on NV`, `hip › on AMD`, run on fudge's CUDA and NV),
  and `an 8- or 16-bit integer shifted by a uint32 count is what
  Ops.exec_alu computes`, beside them; the Codegen suite's `constants past
  the width › on the host › a shift by a literal or weak count of any size
  computes the shift`, compiled and through the interpreter, and `› on each
  GPU ›` the same; the Decomp_dtype
  suite's `pm_dtype_decomps › 64-bit integers › an emulated 64-bit shift
  reads the whole of its count`, compiled with 64-bit integers emulated, by
  counts of the operand's type, of `Uint32`, weak literals and weak
  expressions; and the Symbolic suite's `a
  shift of constants folds by its count, of any size` and `a masked right
  shift past the width keeps its mask's sign`.

### A committed quotient by itself is 0 at 0

- **tinygrad:** `uop/symbolic.py` `symbolic_simple` (`x//x -> 1`) and
  `symbolic` (an operation on two `WHERE`s of one condition).
- **tolk:** `Shape.symbolic_simple` (`x // x`) and `Shape.symbolic`
  (`Shape.of_branches`).
- **Differs:** a committed integer's `x // x` folds to 1 only where `x`'s
  bounds hold no 0: a quotient by 0 is 0 (`Op.Div`, `Ops.exec_alu`), which
  tinygrad's codegen keeps for every other dividend (`guard_zero_divisor`). A
  weak integer's division by 0 is unspecified, so its `x // x` folds to 1
  whatever its bounds, as tinygrad's does. So an operation moved into the
  branches of two committed selections takes each weak branch committed, where
  tinygrad divides the weak constants: `(c ? a : 0) // (c ? b : 0)` is 0 where
  `c` fails.
- **Reason:** (e): at the pinned commit, the host's kernel of an int32 `x // x`
  writes 1 where `x` is 0, where tinygrad's interpreter gives 0.
- **Pinned by:** the Cstyle suite's `a division by 0, the least value's by -1
  and a shift past the width are what Ops.exec_alu computes`, on the host
  (`clang › on the host`) and on each GPU (`metal › on Metal`, `cuda › on
  CUDA` and `› on NV`, `hip › on AMD`), with `a // a` among its operations; the
  Symbolic suite's `identities › x // x is 1 where x's bounds hold no 0` and
  `› a committed x // x stays where x's bounds hold 0`, and `sym › laws › keeps
  the value of an integer expression at a committed width, wrapping included`,
  whose quotients are of selections by one condition too.

## D348. On the host, a product reads its operand from a panel that row tiles share

- **tinygrad:** none: no pass stages an operand on the host, and
  `codegen/opt/heuristic.py` `hand_coded_optimizations` shares a decoded value
  only between the rows a tile upcasts; `codegen/late/linearizer.py` nests a
  kernel's output loops in the order of their axes.
- **tolk:** `Stage.panels` (`Stage.operand`, `Stage.choose`, `Stage.panel`,
  `Stage.grouped`, `Stage.joined`), `Stage.host_plan`, `Stage.reads_apart` and
  `Stage.decoded` (moved from `Heuristic`); `Stage.packs` and
  `Heuristic.general`, which asks it, with `Heuristic_host.upcast_contiguous`;
  `Stage.check_frame`, `Renderer.host_stack` and `Renderer.t.private_max`;
  `Codegen.full_rewrite_to_sink`, which runs them after `Stage.operands`, on
  a search's candidates too (D489).
- **Differs:** on the host (`target.device = "CPU"`), after the opts, a
  kernel whose output loops all have constant bounds, closed by one node,
  stages decoded operands of its sums of products (D92's `decoded`) of which
  one output loop of at least two trips does not read, and whose other ranges
  are its sum's ranges and upcast lanes of constant extents: its values over
  those ranges, its panel, go into a buffer of
  the register address space: a loop over fresh copies of the sum's ranges,
  the lanes upcast, stores them, and the product reads them back after it. The
  operand whose panel of the whole sum is largest stages first, a decoded one
  before any other, then the largest of the rest that read no output loop it
  does not, while the kernel's
  panels, with its other register storage, fit a thread's frame, 96 KiB on the
  host; of panels alike, the first operand's in the kernel's order; an operand
  past that is read in each row tile.
  - **Long sums.** Where the panels of whole sums do not fit the frame together,
    each sum of several blocks (`Chains`, D480) runs block by block: a group of
    row tiles copies the panel of one block, of at most 256 terms, adds that
    block to the totals of each of its row tiles, which wait in a register
    buffer, and goes on to the next. `Stage.host_plan` first gives the kernel the
    form `Codegen` gives it before its sums nest (`Simplify.optimized`,
    `Uniform_gates.lift`, `Chains.split`), so the blocks and their order are those
    of the sum unstaged, and a gate of a sum's result (D305) bounds the loop over
    its blocks. A sum that another sum holds, or whose loops a row tile bounds, as
    a gate that reads the rows does, stays in each row tile.
  - **Order.** The lanes the sums compute as vectors (D141's run, the widest
    output lanes) are the panel's fastest, so a step of the sum loads whole
    vectors of it.
  - **Loops.** The output loops are written as one weak range over the trips of
    those the first panel reads and the groups of the trips of the others, the
    row tiles, and a serial range over a group's row tiles. D80's launch splits
    the first. With s trips that the panel reads and t row tiles, a trip has max
    ⌈64 / s⌉ ⌈t / 128⌉ groups, as many as leave each at least 8 row tiles.
    Groups differ by at most one row tile.
  - **Plain operands.** One that is not decoded is staged as well where at least
    8 row tiles read its panel, the output loops it reads hold at least 8
    panels, and the sums' vectors fill a register and read it apart, in a sum of
    several trips: at unit stride along their lanes, its terms at least 1 KiB
    apart, as a wide matrix stored [in; out]; at unit stride along the sum, of
    more than 64 trips, as one stored [out; in]; or along neither, as where the
    lanes' axis is padded, whose lanes are clamped one by one.
  - **Tile.** The heuristic first lays a host contraction out for a panel: the
    stored axis padded to and upcast by a vector of 64 bytes, gathered or not,
    and the rows padded to and upcast by what fits beside it, 4 by 16 float32 on
    AVX2. It keeps that tile where the plain operands that repay a panel are
    then all staged, else D188's.

  The goldens run on renderers that state no frame (`private_max`), which
  stage no panel, and do not move.
- **Reason:** (d): D92's tile shares a decode between the rows it upcasts, 8 on
  AVX2, so 64 rows decoded each value 8 times, and the decode was the whole gap
  to a stored decode: kaun's float32 rows by an MXFP4 matrix of 1024 by 1024
  took 12.05 ms against 8.5 ms stored. On fudge's P-core, kaun's bfloat16 rows
  (`Quant/host/mxfp4-product-of-1024-{10,64}-bfloat16-tokens`) go from
  3.01-3.03 to 2.15-2.17 ms and from 16.3-16.5 to 10.5-10.6 ms, and float32
  rows of 64 from 13.2-13.3 to 9.8-10.4 ms, beside 10.2-10.3 ms for the
  stored decode. BLIS likewise packs and casts a panel
  reused across the other matrix's rows (Low et al., TOMS, §4.3.2; Van Zee and
  van de Geijn, TOMS, §5.1.3). A panel past the L1 still gains (64 float32 rows
  by 8192, a 128 KiB panel past fudge's 48 KiB L1: 749 ms decoded per tile
  against 532 ms staged), so the bound is the stack the panel lies on: rig's
  pool workers have 8 MiB, the calling thread its own, at its C library's
  default, the least of which, among the systems raven supports, is musl's
  128 KiB. A kernel's panels take at most three quarters of it, 96 KiB, leaving
  32 KiB to the frames that call the kernel. The scheduler stays target-free (D92): the panel is the
  host's codegen. One row and rune's `Jit/experts-mxfp4-512x4of32-256`, whose
  operand reads the rows' blocks, keep their kernels. Files of 32 registers
  (NEON, AVX-512) take 16 rows a tile (D92), so 64 rows take 4 tiles and share
  one panel: unmeasured, fudge has neither. A quantised product summed as its
  codes and a remainder over their blocks of 32 (Q4_K's centred form) has two
  decoded operands, which a rule of exactly one left decoded in each row
  tile: with D186's tile, 64 bfloat16 rows by a 4096 by 4096 Q4_K matrix
  took 22.4 ms centred against 14.7 decoded, and take 13.2-13.6 with both
  panels staged (512 rows: 177 to 107-108, against 101): a panel of 32 KiB
  and its remainder's of 1 KiB. A kernel's frame stays
  below rig's 256 KiB stack tail on Windows (`rig_edge_code.c`).
  - The order and the loops: on mochi (Core Ultra 5 235, Clang 19.1.7), times
    over those of a panel whose unrolled terms were its fastest lanes and whose
    launch split the largest output loop, geometric means at one thread and at
    14 of 9 products of 16 to 128 rows: MXFP4 0.85 and 0.79, Q8_0 1.00 and
    0.97, plain bytes stored [in; out] 0.55 and 0.54, and [out; in] 0.69 and
    0.65. Blocks of rows shared out apart from the columns left each thread
    the decode of every column; a group is one thread's panel. 64 groups keep
    the last of them to 1/64 of the launch, 128 row tiles repay a copy to
    within 3%, and a plain panel repays its copy from 8: 64 x 1024 x 128 took
    1.18 times as long as in place in groups of 4, and 1.05 in groups of 8. A
    decoded panel would repay it from 4: a floor of 8 leaves a product of one
    panel, which no recorded program has, on one thread (64 by 1024 by 8 MXFP4
    at 14 threads: 1.24 times).
  - A plain matrix read in place costs a gather of every column a tile, or a
    step across memory for each term. On mochi at one thread, best of
    interleaved calls, a 1024 x 1024 x 1024 float32 product takes 16.9 ms
    against 37.8, 3328 x 440 x 1792 by a matrix stored [out; in] 39.1 against
    43.8, and 1025 x 440 x 512, whose rows took 3, 2 and 1 a tile, 3.3 against
    9.4. Over 90 random products of 29 to 1200 rows, 33 to 1024 terms and 128 to
    1500 columns, a quarter beside a second, the geometric mean is 0.73 at one
    thread, the slowest 1.054, and 0.73 at 14.
  - The bounds. With 2 row tiles a copy costs up to 1.5 times, from 8 seldom
    more than 1.1; under 8 panels a launch has too few groups. What a matrix
    stored [in; out] gains follows the step between its terms, whatever their
    number: staged, products of 64 to 1024 terms take 1.01 to 1.05 of the time
    at 512 bytes, 0.89 to 1.05 at 1 KiB and 0.7 to 1 at 2. An efficiency core
    gains less, 1.03 to 1.07 at 1 KiB, 0.93 to 1.03 at 2 and 0.59 to 0.97 at 4.
    At 256 terms or fewer of a matrix stored [out; in], Clang spills an
    accumulator twice a step of the 4 by 16 tile, 1.17 to 1.26 times the
    gathered 8 by 8. Columns that 16 does not divide are padded to whole
    vectors, which the panel holds already clamped: products of 64 and 256 rows
    by 64 to 512 terms by 130 to 1030 columns take 0.46 to 0.69 of the time of
    runs of 2 to 8.
  - Beside a second sum, Clang spills one more of the 4 by 16 tile's
    accumulators at each step: 64 rows by 512 columns over 128 terms and 768
    took 1.13 times as long staged, and over 768 and 128 0.84.
  - Read in place, a sum too long for its panel is the dearest: each tile walks
    the matrix's whole height. On mochi at 1 and 14 threads, best of interleaved
    calls, 512 x 8192 x 512 stored [in; out] takes 37.1 ms block by block against
    107, and 4.3 against 8.6; stored [out; in], 30.7 against 51.3, and 4.2
    against 6.6. A sum that fits stays whole, since the totals are loaded
    and stored once a block: 512 x 512 x 512 takes 1.03 times as long in blocks,
    and 512 x 1536 x 512, whose panel is the whole frame, 1.06. A stored [out;
    in] matrix of fewer than 128 columns keeps D188's tile, whose 8 rows share a
    gather: in blocks it takes 0.72 to 1.08 of the time in place, least where its
    rows lie a power of two apart. An int8 matrix stored [in; out] that 2 row
    tiles read takes up to 1.3, as it does whole.
  - Where two sums do not fit together, both run in blocks: 512 x 512 over 2048
    and 1024 terms takes 0.42 and 0.61 of the time, at 1 and 14 threads, of
    staging one, and over 300 terms stored [in; out] and 2048 stored [out; in]
    0.83 and 0.79 of D188's tile, whose 8 columns left both panels room. Two sums
    of 2048 terms over one range, stored [in; out] and [out; in], take 0.27 of the
    time in place at one thread.
  - A long product under a gate that fails costs the group's totals alone: 512 x
    2048 x 512 takes 0.09 ms, against 8.0 where the gate holds. With one block of
    64 rows in 8 selected it stays in place, at 2.6 ms: staged, each group would
    compute every block.
  - The same three quarters of musl's stack is the host's
    `Renderer.t.private_max`, a thread's frame, which a kernel's panels
    share with its other register storage: a loop of lanes (D513) keeps its
    carries in rows of storage past it, and a kernel whose register storage
    passes it, as a loop of lanes' stage of a trip's values, which cannot
    move, is refused as it is compiled (`Stage.check_frame`), naming the
    device and the bytes. (e): such a frame overflows a thread's stack
    where a program starts the thread on musl, and nothing below tolk
    refuses it.
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** the Tolk_engine suite's `loops of lanes › a stage past a
  host kernel's frame is refused` and `› carries past a host kernel's frame
  lie in rows of storage`; the Stage suite's `panels`: `on the host a staged
  decoded product computes the bits of the same optimisations unstaged`
  (whole, block by block and refused at one row tile), `on the host a
  decoded operand read by several row tiles is decoded at most once for each 8`
  (on files of 16 and 32 registers), `on the host a long sum computes the bits
  unstaged, from panels, where` (every case), `on the host a launch shares the
  groups of row tiles of every panel` (every case), `on the host the groups of a panel
  differ by at most one row tile`, `with staging off, each row tile
  decodes the codes again`, `on the host a product of codes and a remainder,
  each staged, computes the bits unstaged`, `on the host each decoded
  operand of several row tiles is decoded at most once for each 8`, `on the host
  a kernel's panels take at most 96 KiB together` (every case), `on the host a
  product whose plain operand is staged computes the bits unstaged` (of the same
  optimisations; the tile chosen without staging may unroll a sum otherwise,
  and agrees within the bound of a float sum), `on the host a
  plain operand is staged where vectors read it apart` and `on the host each step
  of a sum reads whole vectors of its panel` (every case); rune's
  `Jit/matmul-f32-1024`, `Jit/matmul-f32-64x1024x128`,
  `Jit/matmul-f32-512x8192x512`,
  `Jit/linear-float32-3328x440-to-1792` and
  `Jit/linear-float32-1024x440-to-128`; on fudge, kaun's
  `Quant/host/mxfp4-product-of-1024-*-bfloat16-tokens`.

## D345. A store through a broadcast is refused

- **tinygrad:** `uop/ops.py` `UOp.store` (stores through any view);
  `tensor.py` `Tensor.assign` (stores into the view it is called on, an
  expand included); `codegen/opt/postrange.py` `convert_weak_to_global`
  (makes the store's rows threads).
- **tolk:** `Prepare.prepare_rangeify` (`refuse_broadcast_store`, among its
  earliest rewrites, after inline calls are inlined).
- **Differs:** preparing a tensor graph raises `Invalid_argument` where a
  store's destination is an `Op.Expand` that stretches an axis of one
  element to more, a selection whose mask does, or a movement, index,
  bitcast, selection or `Op.After` of one, whether the builder wrote it or
  an inline call bound a parameter its body stores into to such an argument,
  since several of the destination's elements are one cell of its storage,
  which the store would write once per element, in no order. A view of the
  broadcast that reaches each cell once, such as one row of it, is refused
  too; an expand that only adds axes of one, or empties one, or one of a
  constant, is no broadcast. tinygrad stores through it: the kernel of
  `row.reshape(1, 4).expand(4, 4).assign(y)` loops over `y`'s rows into
  `row`.
- **Reason:** (e): at the pinned commit that kernel keeps `y`'s last row
  on the host, where its rows run in turn; on a GPU its rows become
  threads, which race for each cell. No raven library stores through a
  broadcast: nx's in-place writes refuse an array that reaches an element
  twice (`Nx_array.set`, `Nx_array.transfer`, the door's
  `Repeated_elements`), and nx and rune write a donated value in place only
  where it is C-contiguous.
- **Pinned by:** the Prepare suite's `prepare_rangeify › broadcast stores`:
  the refusals of the broadcast, a broadcast to a symbolic size, its transpose
  and bitcast, a gated store, a broadcast of a state and a state of a
  broadcast, one row of it, an index of its first axis, and an inline call
  that writes a broadcast argument; the stores through an expand that only
  adds axes of one and through a transpose, against the values they write;
  and an expand that empties an axis, whose store is dropped.

## D347. Compiles run on as many domains as rig's host cores

- **tinygrad:** `helpers.py` `_get_cpu_count` (the CPUs of the process's
  affinity, at most the quota of `/sys/fs/cgroup/cpu.max` rounded down) and
  `PARALLEL`'s default, divided among pytest-xdist's workers, and `0` where
  that share is one CPU.
- **tolk:** `Setting.parallel`'s default and `Setting.cpu_count`, which
  reads `Rig_pool.cores` of `rig.pool`.
- **Differs:** `PARALLEL` defaults to the count rig's host pool sizes its
  jobs by: the CPUs of the affinity mask, at most the smallest CPU quota of
  the process's cgroup v2 and its ancestors rounded up and at most
  `RIG_CORES`, then at most the domains OCaml's runtime recommends; on
  macOS rig counts the physical
  cores, where tinygrad counts the logical CPUs. tinygrad reads the quota of
  the mount's root cgroup alone and rounds it down. tolk has no pytest-xdist
  to divide by. On one core the default is `1`, which compiles on the calling
  domain alone, as `0` does, and as tinygrad's `0` compiles in its own
  process.
- **Reason:** (c): compiles and rig's host launches share the host's cores,
  so one count, kept in rig's pool, bounds both. A process in a cgroup below
  the root, as each systemd scope or slice is, keeps its quota there, which
  the root's file does not state; a quota of 1.5 CPUs rounded down leaves a
  third of it idle.
- **Pinned by:** the Setting suite's `parallel is between one and the
  domains the runtime recommends`, which bounds the default alone, and rig's
  pool suite, which reads the count from trees of cgroup files (`a cgroup
  without cpu.max` and its neighbours). No suite sets a quota or an affinity
  on its own process, so none pins the default to the count.

## D350. A call compiled on its own writes through storage or is refused

- **tinygrad:** `codegen/rangeify.py` `count_uses` (stores whole each argument
  of a kernel's call that is neither storage, a state of it, a variable nor a
  constant, a written one included, and matches no lowered precompiled body)
  and `pm_split_kernels` (strips every movement of storage); `uop/ops.py`
  (`UOp.custom_kernel`, whose results are each argument ordered after the call;
  `call_with_outputs`, which makes a precompiled call's arguments contiguous);
  `uop/spec.py` `spec_kernel_graph` (no shrink).
- **tolk:** `Prepare.prepare_rangeify` (`call_storage`, among its earliest
  rewrites, which makes a run through any movements one shrink, or the storage
  where the run is its leading elements); `Rangeify.stored_arguments`, through
  `Rangeify.taken`, for a precompiled call's lowered body too;
  `Indexing.run_of_stored`; `Shape.run_of_storage`; `Rangeify.pm_split_kernels`
  and `Schedule.scheduled`, which keep a run as the call's argument;
  `Spec.tensor`, which leaves a call's arguments to it, and `Spec.kernel_graph`,
  which accepts the run, its bounds constants or variables outside loops.
- **Differs:** for a call compiled on its own, a kernel given as code or a
  precompiled call, scheduling passes storage, a state of it, a call's result, a
  load, a scalar of a precompiled call and a run of storage (a shrink of
  storage, of a state of it, or of a stage the graph came with, which is stored,
  whose elements are a run, on each trip where loops move it along), wherever
  the run starts, as they are, and stores any other argument whole. The run
  stays the call's argument in the kernel graph and the schedule, and the engine
  places it at its start. It raises `Invalid_argument` where the call writes
  such an argument (`Shape.written_params`, every argument where the body does
  not show its writes), and where it reads a constant or another value that
  loops move along. An argument passed as it is must start where its parameter
  assumes (D54, `Shape.storage_phase`): one that does not is stored whole,
  storage or a run of it the call only reads outside loops by preparing the
  graph (`call_argument`), and it raises, naming both starts, where the call
  writes it, where loops move it, and where the parameter assumes a start off
  the 16 bytes new storage starts on. The tensor graph's specification checks no
  call's arguments against its parameters, so these copies and refusals are
  reached; the kernel graph's still checks them. tinygrad stores any such
  argument whole and the kernel writes the copy: a kernel copying four floats
  into `a[2:6]`, `a[::2]`, the first four of `a`'s transpose or a broadcast of
  `a[0:1]` leaves `a` and the call's result all zeros, and a kernel reading
  `a[4:8]` reads a copy of it, one more kernel (`custom_kernel_of_views`: 2
  kernels, against tinygrad's 3). It passes a constant as it is, where the
  kernel expects storage. tinygrad's precompiled functions copy every argument
  first (`call_with_outputs`), so they write a copy; tolk's `Ops.call
  ~precompile:true` takes its arguments as a kernel's call does, writing through
  storage and a run of it, a loop's row among them, which rune's loops update in
  place.
- **Reason:** (e): the write landed in a copy, or at other elements, with
  no error, and a constant reached a kernel as no storage; with the
  specification checks off, a row off its parameter's boundary reached
  the call, whose vector accesses assume the boundary. A row a loop
  moves along is what rune's loops pass, and a run of an assembly's
  storage what its assemblies give the kernels of their pieces, each on
  16 bytes; its kernels write new storage, a state of it or such a run,
  so no raven library makes a refused call.
- **Pinned by:** the Prepare suite's `prepare_rangeify › calls compiled on
  their own`; the Launch suite's `create_linear_with_vars › calls of views`
  (by a kernel and a precompiled call; `› a call writes through a run of
  storage wherever it starts`); the Schedule suite's `create_linear_with_vars
  › calls of views` (the refusals, of a loop's column and of rows off 16 bytes
  among them, with the specification checks on); the Spec suite's `tensor ›
  accepts a call whatever its arguments' starts` and `verdicts.tolk`'s shrink
  rows, a shrink of storage in the kernel graph; the Rangeify suite's
  `custom_kernel_of_views` recordings.

## D356. A run's binding of a name holds over the value a call binds it to

- **tinygrad:** `codegen/hcq2.py` (`get_call_kernel_args`, which passes a
  variable its call binds as a constant of its value through
  `UOp.scalar_arg`); `engine/realize.py`
  `exec_kernel` (whose
  arguments and launch sizes read a call's bound values over the run's
  `var_vals`); `engine/jit.py` `_TinyJit.__call__`, where a capture unbinds its
  input variables so that each run binds them.
- **tolk:** `Hcq2.get_call_kernel_args` and `Hcq2.call_value`;
  `Tolk_engine.launch`, whose launch sizes and estimates read the variable
  as its arguments do (`Hcq2.call_values`);
  `Tolk_engine.var_word` and `Tolk_engine.reader`.
- **Differs:** a call that binds a variable a program reads by name, such as
  a custom kernel's (`Shape.custom_kernel`), passes the bound variable, and
  a run reads it, in the program's arguments, its launch sizes and its
  estimates, as the run's binding of its name, or else as its bound value.
  tinygrad passes the bound value, whatever the run binds. A schedule
  that was not captured keeps such a binding, and lists the name among the
  variables a run binds (`Schedule.bindings`).
- **Reason:** (c): a linked schedule runs many times
  (`Tolk_engine.link`, `Tolk_engine.run`), each run binding the
  schedule's variables, where tinygrad realizes a schedule once with the
  values it was built with.
- **Pinned by:** the Tolk_engine suite: `link and run › custom kernels with
  variables › a custom kernel reads the run's binding of its variable` and
  `› a custom kernel sized by its variable runs the run's binding`, and the
  same on each GPU; the Hcq2 suite: `get_call_kernel_args › is the
  variable a call binds to each name, in the program's order`, `› is the
  variable itself, at no slot, where the call leaves it free` and `› is the
  call's argument in the slot of a scalar parameter`.

## D357. A group's threads read consecutive addresses

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  grouping: the first of the first three reduce axes that splits by 16 into
  local threads from the top, `(16, AxisType.LOCAL, True)`);
  `codegen/opt/postrange.py` (`shift_to`, whose split from the top makes the
  new range the axis's outer part); `codegen/gpudims.py` `group_gpudims` (the
  workgroup's thread ranges in the order they were made, the first index 0).
- **tolk:** `Heuristic.group` and `Heuristic.group_threads`.
- **Differs:** the group's 16 threads take consecutive indices of the axis
  they split, its inner end, and of the first three reduce axes, one that a
  load reads at unit stride first. Where no load reads the axis the group
  takes at unit stride but one reads an output axis so, 16 threads first take
  consecutive indices of the first such axis whose split leaves the group
  one, padded first to a multiple of 16 (`PADTO`, its tail's loads and stores
  gated) where 16 does not divide it and the pad keeps within
  `Heuristic.core_waste`, and, made first, are the workgroup's fastest.
  tinygrad's group takes
  the outer end of the first axis, so that each thread sums a run of it and
  consecutive threads read a run apart: the threads of a sum of rows of 8192
  read 512 floats apart. The rule is the renderers' alike, as the SIMD group
  is every GPU target's unit of a load (CUDA C++ Best Practices Guide,
  §10.2.1; Apple's "Creating threads and threadgroups"). Kernels that
  stream, take a tensor core or no group keep tinygrad's choices; a sum's
  order changes with the threads' parts.
- **Reason:** (d): rune's compiled sums of few outputs on fudge's RTX 5000 Ada,
  as `Cuda/sum-rows-float32-2048x8192` (71.7-72.7 us against 23.7-23.8 us); no
  other `Cuda/` row moved past its range. The pad serves TESSERA's
  distillation step, whose gradients sum 23040 tokens of 440 columns, and of
  each head's 110, widths 16 does not divide: a workgroup a column read 32
  rows a load. tolk's kernels on fudge's RTX 5000 Ada, timed in a harness
  from DRAM: the bfloat16 sum of 440 columns 130-139 us and 49.0-49.2 padded
  to 448, the float32 one 134-143 and 80.9, a float32 sum of 16384 rows of
  1320 330-342 and 185. In the step (`distil-step/medium`), its three such
  sums took 33.2 ms of kernels a call and take 10.8 (DEBUG=2), and the row
  1.05-1.06 s and 1.03, three alternated rounds. Apple is untimed, since no
  machine a bench may run on holds a Metal device, and the Metal source is
  checked instead.
- **Pinned by:** the Codegen suite's `consecutive lid.x threads of the
  readout read one address or consecutive ones` (Metal, CUDA and HIP);
  `Tolk.Heuristic`'s `a group's fastest threads read at unit stride where a
  load reads a reduce or output axis so` and its `readout` cases, and its `a
  group's fastest threads take 16 across an output axis a load reads at unit
  stride, padded within the bound on a pad where 16 does not divide it`; the
  goldens generated from tinygrad with this rule; on fudge the rune bench
  rows `Cuda/sum-rows-float32-2048x8192`, `Cuda/sum-columns-float32-16384x2048`
  and `Cuda/set-row-of-1024x1024-summed`, their baselines pending the
  scheduled re-record, and tessera's `distil-step/medium` on CUDA.

## D403. A power's exponent is a number, read at no width

- **tinygrad:** `uop/symbolic.py` `symbolic_simple` (a casted constant and a
  bare one commit at the promotion), `uop/weak.py` (`commit_srcs_at`),
  `mixin/elementwise.py` `pow` (`_broadcasted`),
  `codegen/decomp/transcendental.py` (`xpow_int`'s `sb.eq(-1)`).
- **tolk:** `Ops.is_number`, which `Shape.fold_const_alu`, the fold of a casted
  constant and a bare one, `Uop_weak.commit_srcs_at` and `Uop_weak`'s cast rule
  read; `Ops.pow`; `Ops.exec_alu`, `Ops.exact_power` and `Shape.simplify_pow`;
  `Transcendental.xpow_int`.
- **Differs:** a weak integer exponent of an integer base keeps its value: it
  is not committed at or read through its base's type, and `Ops.pow` does not
  promote it; a float base reads its exponent in the float as tinygrad does.
  tinygrad commits it there, so the exponent wraps. With the exponent whole, a
  negative one on an unsigned base is reachable, and `xpow_int` gives its
  greatest value no special meaning of -1: an unsigned base has none. A power
  at no width whose exact value would not fit in memory has no value:
  `Ops.exec_alu` refuses it and the fold leaves it, where tinygrad's Python
  integer would exhaust memory; a base of 0, 1 or -1 folds at any exponent. A
  weak exponent expression of a committed integer base, whose known bounds no
  64-bit integer type holds (`Ops.fits_no_int`), is refused at lowering
  (`Transcendental.xpow_int`): its value cannot reach the kernel, where
  tinygrad computes it wrapped and takes a power by the wrong number.
- **Reason:** (e): at the pinned commit, `Cast(uint16, 0) ** 65536` folds to 1,
  where it is 0, and a uint8 to a weak exponent of 256 is 1.
- **Pinned by:** the Codegen suite's `a power by an exponent of any size
  computes the power`, compiled and through the interpreter, for each integer
  type; the Symbolic suite's `a power of constants folds by its exponent, of
  any size`, `a float power of a constant reads its exponent in the float`, `a
  power no width truncates stays a power past what it can hold` and `a power
  no width truncates folds for a base of 0, 1 or -1 at any size`; and the
  Uop_weak suite's `a weak exponent keeps its value past its base's type` and
  `a cast of a weak power computes it and leaves its exponent weak`; the
  Transcendental suite's `xpow_int › an exponent's bounds`.

## D413. An integer literal holds its operation's value from construction

- **tinygrad:** `mixin/elementwise.py` (`_broadcasted`, which keeps a weak
  constant weak under a committed operation), `uop/weak.py` (`commit_srcs_at`,
  which commits it late), and so every rule between the two reads the literal
  as written: `uop/symbolic.py` `symbolic_simple` (two stage folding),
  `codegen/decomp/op.py` (`floordiv_to_idiv`, `floormod_to_mod`,
  `powers_of_two`, the `fast_idiv` rules).
- **tolk:** `Ops.v`, which every constructor and `Ops.replace` goes through.
- **Differs:** a bare integer literal under an operation on a committed integer,
  or a cast to one, holds the value that type gives it, wrapped to its width,
  and stays a bare weak literal, so patterns still match it. A comparison reads
  it at the operands' meet, another binary or ternary operation at its own type,
  a cast at its target. A shift's count and a power's exponent are numbers
  (D342, D403), and floats are untouched. So `-1` under a `uint32`
  operation is `4294967295` in the graph, and a golden whose literal was
  written past its width differs from tinygrad's in that spelling.
- **Reason:** (e): each rule that read a literal as written computed a wrong
  value or crashed: on int8, `x // 200` gave 0 where -1 is due; on uint8,
  `max(max(w, 1), -3)` became `max(w, 1)` where the machine computes
  `max(w, 253)`; on int32, `(x * 65536) * 65536` made a shift by 32, which C
  leaves undefined; `x:i32 * 2^32` failed to compile. The literal has the
  value before any rule sees it, so no rule must know to read it so.
- **Pinned by:** the Ops suite's `v › a literal holds its value at the
  operation's integer type`, at every integer type, at -1, at the bounds,
  past the width and at the width's power; the Codegen
  suite's `constants past the width` (`a literal computes as its value at the
  operation's type`, every operation and type, `a product or conjunction by a
  literal that is 0 at its type is 0`, `a square of a product whose constant
  squares to 0 is 0`, `a weak divisor past the width divides as its value
  there`, `a shift by a weak expression count keeps the count whole`); the
  Symbolic suite's `committed constants hold their type's value`; the Decomp_op
  suite's `late_patterns › a product by a power of two shifts by less than its
  width`, `a quotient by a power of two reads it in its operand's type` and `a
  quotient by a weak divisor past its width reads it in its type`.

## D358. An object defines the half conversions Clang calls

- **tinygrad:** `runtime/support/compiler_cpu.py`
  (`ClangCompiler.compile`, which compiles the source alone).
- **tolk:** `Compiler_cpu.clang` (`half_conversions`, `converts_halves`).
- **Differs:** for an x86_64 processor without F16C and a riscv64 one without
  Zfhmin, each object whose source names `__fp16` or `_Float16` defines
  `__extendhfsf2` and `__truncsfhf2`, the conversions between halves and floats
  Clang calls there, rounding to nearest with ties to even. The rendered source is
  unchanged; the conversions follow it at compile, and a source's length
  class counts without them. A widened NaN is made quiet, as F16C's and
  arm64's conversions make it. Every half kernel the Clang renderer writes
  names `__fp16`; a source that names neither type gets no conversions,
  which on Clang 19 for `x86_64,x86-64` take 31.7 M of the 158.5 M
  instructions of compiling matmul's float kernel (callgrind of
  `clang -cc1`).
- **Reason:** (c). rig takes a symbol the object does not define from the
  process (`Rig.section-host_symbols`). The C math library's functions Clang
  calls on such a processor, such as `truncf` without SSE4.1 and `fmaf`
  without FMA (D178), are there, but compiler-rt's conversions are in no
  library a raven process loads, so every program with a half cast failed to
  link on such a processor: on another machine's x86_64 host, whose baseline
  `x86-64` has no F16C (D95). The conversions answer calls the backend adds,
  so the compiler that adds them defines them, and only for a source that
  can hold a half: in the renderer they would leave out a half source of
  any other producer, and the renderer's own avoidances of compiler-rt
  (bfloat16 held as integers, a double narrowed to a half through a float)
  rewrite the kernel's operations instead. Defined once in the process, they
  would need the executable to export them, and a process that loads
  libgcc_s could bind its own.
- **Pinned by:** `Rune.jit on another machine's host › half casts give
  eager's bits`; `Tolk.Compiler_cpu › half conversions › an object for a
  processor without F16C defines the conversions iff its source names
  __fp16 or _Float16`.

## D359. comgr compiles with LLVM's IR verifier on

- **tinygrad:** `runtime/support/compiler_amd.py` (`compile_hip`, the
  options of its one compile to a relocatable object, which a release
  comgr's Clang driver turns into a compiler command with
  `-disable-llvm-verifier`).
- **tolk:** `Compiler_amd.verified`, given from comgr 2.8
  (`Compiler_amd.verified_from`), and `Compiler_amd.hip`'s `table`, which
  digests both.
- **Differs:** from comgr 2.8 (ROCm 6.2, LLVM 18), the compile runs with
  `-fverify-intermediate-code`: LLVM's verifier checks the IR Clang makes of
  the source, and again before instruction selection, and invalid IR ends
  the compile's process with the verifier's finding, which
  `Renderer.Compiler.Compile_error` carries. comgr 2.7 and earlier, whose
  driver rejects the option, compile without it.
- **Reason:** (e), as D275: an optimization that writes invalid IR goes
  unseen by a release comgr, and compiles into wrong values or crashes
  instruction selection. In a compile of two actions, bitcode then code, the
  verifier cost 1.9% and 2.5% of the compile time in two runs of
  gpt-oss-20b's first call and a beam search (comgr 3.0, nonnormal), and
  changed no code object.
- **Pinned by:** `Tolk.Compiler_amd › hip › invalid IR raises
  Compile_error with the verifier's finding`, a call of an intrinsic with an
  argument it does not take, which comgr 3.0 compiles without the
  verifier.

## D416. The constant folder divides floats

- **tinygrad:** `uop/ops.py` (`exec_alu`, `python_alu`): no rule for `FDIV`, so
  a folded float division raises `KeyError`.
- **tolk:** `Ops.exec_alu`.
- **Differs:** `exec_alu` folds an `FDIV` as IEEE does, then rounds to the
  operation's type, as it multiplies: a zero divisor gives an infinity of the
  quotient's sign and `0. / 0.` is NaN.
- **Reason:** (e). A quotient the folder could not compute would differ from
  the one compiled code computes for the same constants, or stop the compile
  with a host-language exception.
- **Pinned by:** `Tolk.Ops › exec_alu › computes each operation as
  exec_alu_values.golden states › exec_alu_values.golden`, whose `.tolk`
  holds each `op=Ops.FDIV` row's quotient.

## D417. A round's stop compares two kernels timed again in turn

- **tinygrad:** `codegen/opt/search.py` (`beam_search`: the beam
  starts as `[(s, inf)]`, and a round ends when
  `beam[0][1]-opts[0][1] < min_progress`, the fastest's time of this round
  against the beam's first's from the round that kept it).
- **tolk:** `Search.beam_search` (`time_pair`).
- **Differs:** from the second round, once a round's candidates are timed,
  the beam's first kernel and the round's fastest are timed again in turn,
  three times each, and the stop and whether the fastest is kept alone
  compare their least times. The early stop (three times the beam's first's
  time), the ranking of the round and the next beam are tinygrad's. A time
  taken again that raises `Failure` is infinite, and two infinite times end
  the search, where tinygrad's `inf - inf < min_progress` goes on. The
  round's fastest keeps its linked program through the round, and the beam's
  first through the next. Each round from the second times six more runs.
  `beam_search times › chooses as its golden states, measuring as often`
  counts the first timings against tinygrad's measurements.
- **Reason:** (d), to re-measure on fudge. A device's clock follows its load,
  and a GPU idles while a round compiles, so times taken rounds apart ran at
  different clocks. On nonnormal's R9700 at the firmware's clocks, searches of a
  1024 by 1024 float32 product (`Rune.jit' ~beam:2 ~parallel:8`) stopped at
  round 5 under tinygrad's rule and reached round 7 under this one, choosing a
  kernel of 136.8-137.7 us of GPU time per call against 156-172 us. Timing both
  in turn keeps a near tie going on about half the time, as tinygrad's rule does
  between two minima of a round, where timing the beam's first alone sets one
  time against the least of a round's. No row on fudge holds the choice: a near
  tie at round 4 decides between kernels of 161 and 122 us per call under either
  rule.
- **Pinned by:** `Tolk.Search › beam_search times › goes on past a round
  whose clock is half the round before's` and `› chooses as at a steady clock
  when its device's clock changes between rounds`, which fail under
  tinygrad's rule; `› after a round, times the beam's first and its fastest
  again in turn, …`; `› a time taken again that raises ›` (`Failure` counts
  as infinite, for one or both, and `Exit` is raised).

## D404. Calls that interfere with no other run as one launch of bodies

- **tinygrad:** `codegen/rangeify.py` (`split_kernel`, one kernel per
  store or end), `codegen/__init__.py` (`create_schedule`, one call per kernel
  of the kernel graph); `sched_batches` (`codegen/hcq2.py`) only batches
  consecutive calls of a device into a queue program, D146's form.
- **tolk:** `Launches.group`, after the schedule cache and
  `Schedule.pm_copy_from_store`, over the finished schedule; `Shape.launch`,
  `Shape.launch_members` and `Shape.is_launch`; `Codegen.launch_kernel`,
  `Launcher.member`, `Launcher.program`; `Cstyle.outlined`,
  `Cstyle.program`'s qualifiers and the CUDA renderer's choices read from a
  program's bodies; `Shape.call_accesses` in `Shape.program_info_of_sink`;
  `Compile.split_launch` and `Renderer.t.launch_members`,
  `Renderer.t.launch_args` and `Renderer.t.launch_locals`;
  `Launcher.of_program`, `Launcher.runs`, `Codegen.pack_calls`,
  `Lines.code_of`, `Isa.t.joins` and `Nvidia`'s `entered`. The goldens record no
  program whose schedule holds a launch.
- **Differs:**
  - Calls of one device that run in either order run as one launch whose
    members are their kernels, each lowered and compiled as a kernel of its
    own and laid out with its workgroups end to end, gated by the launch's
    index (D305). Two calls interfere when one writes a byte the other reads
    or writes: a view's bytes are those of its run of storage, any other view
    its whole storage, a loop or a copy writes its storage whole, and on the
    state of one write marked disjoint (D405) two of its kernels do not
    interfere. A call joins only a launch of its device that starts after the
    last position it interferes with, so it moves up only past calls it does
    not interfere with.
  - At the top level a call of one element, or one joining a launch writing
    storage it writes, moves up only where no storage's life grows: past the
    first use of each storage it takes, unless the storage is given to the
    schedule or holds one element. A call of many elements that joins no such
    launch may join the launch of the call just before it, where no step from
    that launch's start would hold more of the schedule's own storage than its
    peak, as in a loop's body. The top level is tinygrad's schedule, one call
    a kernel, but for these launches of one state's stores, of calls of one
    element and of a call beside the one before it: the recorded linears hold
    none of the last. A call joins beside only where the call just before it
    is a member of its device's latest launch, so a data-parallel step whose
    devices' calls interleave makes as many programs at every count of
    devices. The peak bounds the bytes live at once, not the plan's arenas:
    best fit may place moved storage less tightly (random schedules of 6 to
    23 calls grew in 16% of cases, by up to 48%), while gpt-oss-20b's decode
    and prefill blocks plan the same arenas, 0.28 MB and 61.82 MB. A run of `k`
    calls each joining the launch of the one before checks about `k²/2`
    steps, 1.25 s at 4000.
  - A loop's body (D60) has no tinygrad schedule, and runs its calls every
    trip, its own storage planned within a trip (D476): a call there joins
    the earliest launch at whose start no step up to it would hold more of
    the body's own storage (`Memory.bytes`, each buffer from its first use to
    its last) than the body's peak before any call joined, storage that the
    schedule is given, that entries outside the body take or that one loop
    alone takes, which it places within a trip, not counting, and the storage
    of one element a call makes left out. Where the peak decides, no call
    joins a launch before a loop, at any level. The check counts what the call makes and leaves
    out what it frees by moving up. A capturer passes the storage it holds
    (`create_linear ~held`); without it every storage extern is
    held, which for `Tolk_engine.compile` would leave rune's loop rows and
    carries out of what a trip holds.
  - A member is a call of a kernel whose ranges, but its loops in order, have
    constant sizes and whose storage lies on one device that is no disk. A
    launch lays its members' workgroups, or on the host their split loops'
    iterations, end to end, so it must know how many each has; a loop in order
    (`Axis_type.Loop`) runs within a thread and becomes neither. On the host an
    iteration counts the operations estimated of it, at most a block's, which
    bounds what a loop of loaded trips or a member whose gate skips it takes,
    as both count whole. The launch splits over blocks, equal runs of those
    operations: with iterations counted alike, a member of few heavy ones falls
    to one thread, and a product of a 128 by 8192 matrix beside 400 sums takes
    twice as long on a Core Ultra 5 235. The arguments of a launch are
    its members', each once, storage first; a variable a member's call binds
    in its slot is read from that slot, as a launch binds each name once, so
    members may bind one name to several values.
  - What a target can run is the target's fact: `Compile.split_launch` splits
    a launch before it is compiled, into launches a target can run. A member
    that fixes its threads or reduces, which may share values between a
    workgroup's threads through workgroup memory and barriers, joins only
    members whose workgroups have as many threads, read from each member's
    lowered kernel (`Codegen.workgroup`, kept on disk, only for a launch of
    several such kernels on a target with workgroups, and lowered on several
    domains, the lowering then taken by the member's program,
    `Codegen.lowered`): the launch then selects the member by the
    workgroup index alone, uniform over the workgroup, so that every thread
    reaches each barrier of the member it runs (CUDA Programming Guide,
    §5.4.4.1 "Thread Block Synchronization Functions": a barrier is "permitted
    in conditional code, but only if the condition evaluates uniformly across
    the entire thread block"), whatever kernel or shape of threads the member
    has. A member placed with fewer threads than its launch is refused when
    lowered (D285). A member that asks for a beam search, on a target with
    workgroups, joins only members of its kernel: its threads are known only
    once it is searched. Where the target has no workgroups, as the host, all
    such members join one class. Each body declares its own workgroup memory,
    so a class splits where its bodies' memory, members of one kernel one
    body, passes `Renderer.t.shared_max`. Metal declares workgroup memory only
    in a kernel function, so there such a member runs alone
    (`Renderer.t.launch_locals`).
    A launch holds at most `Renderer.t.launch_members` members (CUDA's 64,
    where a launch runs fastest and past which NVRTC's time a member rises
    steeply, and Metal's 40, past which its compiler's rises) and
    `Renderer.t.launch_args` arguments (CUDA's 512, the 4 KiB of parameters a
    kernel takes). Every subset of a launch is a launch, so splitting one is
    always legal; past its member limit a CUDA launch runs as several, alike chunks
    one program.
  - In instructions a member's body is the program that its kernel is alone,
    which every launch that has the member copies: its lines are listed after
    the launch's own, once, on the host at a multiple of 64 bytes. A host's
    launch is a kernel like any other, whose calls write what a program reads in
    one block of its frame. With a call of rig's for each member instead,
    jera's `minimize-bfgs-convex-16/compiled` takes 1.43 times as long on one
    thread and `ode-solve-kvaerno5-robertson/compiled` 1.29, and 1.38 and 1.25
    times as long as Clang's launches.
  - In NVIDIA's instructions a launch jumps to the program that a workgroup
    runs, and the program ends the thread: it has no call to come back from, and
    no frame to keep. Its lines are those it has alone, but for three that
    differ by launch: it loads its arguments from where they start (`ldc`),
    which the launch puts in a register past the program's own, as it does its
    hardware indices. The members' programs are compiled before the launch is
    split (`Compile.join_programs`), so their threads, their registers and their
    arguments' bytes are read from them. A launch has the most threads of any
    member; a member whose threads meet at a barrier needs as many as its own.
    Here and in AMD's instructions, a launch lowered with a member that cannot
    run at its threads, for a barrier or for its registers, is refused
    (`Launcher.program`).
    One code for the members of one program takes no longer than one for each,
    whose arguments' places are constants: 12.7 us against 12.6 for sixteen
    products of a matrix and a vector, 19.1 against 18.9 for 64 rows of sines,
    on an RTX 5000 Ada. Those members are one run of workgroups, their arguments
    end to end, and one jump reaches each by its number: with a jump for each
    member, a launch of 64 took 28 ms to compile where it takes 5. The threads
    that enter a program do not meet the others again (`Isa.parting`): the
    program's own loops take the same convergence registers.
  - In AMD's instructions a program is as it is alone but for the two registers
    of its workgroup's index, which the system alone writes: it reads two
    scalars past its own instead. The launch adds to the arguments' address
    where the member's start, and writes the thread's index, in the registers
    that the program reads. The end of a program ends its wave, so the threads
    that a branch turned off have to be turned on again before the next member's
    branch (`Isa.meeting.waits`). No launch of them has run on an AMD GPU yet:
    HIP's renderer stays the default.
  - A launch's members have their own kernels, heuristics and gates: a member
    reading shared storage reads it as a parameter passed once; no arithmetic
    is shared across members, as fused kernels did, since `Schedule.schedule`
    keeps each kernel's own compute shared by D137 before kernels exist.
  - Under a beam width (`Compile.compile_linear`), each member asks for the
    search, as `pm_beam` asks of each called kernel, and is searched as a
    kernel of its own, timed outside its launch (`Codegen.launch_kernel`). The
    launch's own sink asks for none; its program is not kept on disk while a
    member asks for one (`Codegen.to_program`).
  - A schedule, ordered by its storage (D183), and a program made per run are
    launches of what they make: storage is live only from a member's first
    use, so a piece's store waits for the value it reads and no launch of them
    holds every piece's value at once.
  - Each member is its own body; alike members are one body, lowered once. A
    member of a power-of-two count of workgroups, laid at a multiple of it, is
    selected by an equality on the workgroup index, which Metal's front end
    threads into a switch after each call; for members whose count of
    workgroups is no power of two the cap costs launches and saves no compile
    time. On the host a launch compiles cold in 0.46 s against 0.09 s apart
    and costs nothing at run time.
  - A launch's program states its members' work: the sum of each member's
    estimates as its own program states them, a GPU member's counted under
    the hardware indices the launch passes it as parameters, so that a
    profile's line for the launch (`DEBUG=2`) gives its throughput.
- **Reason:** (d). On CUDA a launch costs about 1.3-2 µs, so a kernel's calls
  are its cost. At the top level, gpt-oss-20b's decode block on fudge's RTX
  5000 Ada runs its query and key rotations and its value copy, three kernels
  reading one product into three buffers, as one launch (1.94 µs against
  1.86 + 1.60 + 1.41), and its two cache writes as one (1.92 against 1.76 +
  1.62): the step's kernels 611 to 536, its decode at position 512 with Q8_0
  attention 6090 to 5995 µs over CUDA and 5889 to 5798 over NV (P-cores,
  three alternated rounds), with the same tokens. Further: on fudge's RTX
  5000 Ada 16 pieces concatenated along axis 1 under `Rune.jit` run as one
  launch, a median 7.2 µs a call, against 29-33
  with rune's mark removed, with the same bits. Reductions of different
  kernels and as many threads: two products of one input of 2048 values, by
  weights of 512 and of 64 rows, run as one launch, `Cuda/products-of-one-vector`
  11.4 µs a call against 13.0-13.5 with each reducing kernel apart, and at 512
  rows (`Cuda/products-of-one-input-512`) 75 µs against 105, under a load of
  1.1-1.5 on two cores; qwen4-35B-A3B's decode step at depth 512 runs 1,532
  kernels against 1,613, in 8.966 ms of device time against 9.062 with each
  launch plain and 9.254 against 9.365 in CUDA graphs, and from no cache,
  each kernel lowered once, its first step takes 2.31-2.42 s against
  2.21-2.29, its 23 reads 0.22 s of it before any program is made. The member
  caps: on fudge,
  256 alike pieces of 64 by 64 run fastest at CUDA's cap of 64, 25-26 µs a
  call, and NVRTC's time a member grows past it, 3.3 ms at 128 against 2.0;
  `launch/cuda/compile-256` and `launch/cuda/alike-64` pin it, their
  baselines at the scheduled re-record. Metal's cap of 40: Reason: none.
  On an M1 Max Metal's time a member of one or two workgroups was least at
  40 members and grew past them, and 878 such members did not build in 4
  minutes, but no machine a bench may run on holds a Metal device, so no
  row can pin it. In a
  loop's body, (b) and (d): rune's remat'd scan steps and NUTS. A remat's
  recompute reads only its step's arguments, so a call that joins any earlier
  launch makes its values at the trip's first launch, where the forward
  pass's live, and the remat saves nothing in a loop of two trips or more.
  A scan over chunks of 2048 rows whose carry sums the loss and the
  weights' gradients of four remat'd residual layers, 256 to 1024 to 256,
  holds at 2 and 4 trips what it holds at one and its trip's index,
  39,845,908 bytes on a Linux host, against 58,721,300 without remats
  (`rune remat › in a loop's step › a scan of a remat'd chain holds a trip's
  storage at any number of trips`). The first use as the bound in
  loops too ran NUTS's loop bodies as 105 dispatches a transition against
  31, counted out of the schedule's launches before the order of D183's
  loop clause, 1.6 ms a step against 1.03 on fudge's RTX 5000 Ada.
  The cost: the loop rule allows no byte above the trip's peak. A buffer of
  one element does not count, as at the top level (two chains of scalar
  additions in a loop's body run a call of each chain a launch). Counted on
  the host after `Compile.split_launch` with CUDA's caps, jera's loop bodies
  dispatch, against counting one element as a block of 256 bytes: test_ode
  774 against 832 (614 against 669 before the split), test_root 53 and
  test_sde 330 against the same, NUTS's transition 35 against the same (25
  out of the schedule's launches, before the split); the top levels and
  every byte of the remat probes and of rune's per-trip bounds are
  unchanged. Joining the device's latest group alone, past the conflict,
  dispatches more on test_ode (951), test_sde (354) and NUTS (40), one
  fewer on test_root (52), and holds more: test_remat's `in a loop's step ›
  stacks read by rows hold what separate arrays hold`, two chunks without
  remats, 1,998,996 bytes stacked against 1,853,204 apart. Small storage of
  several elements still runs apart; on the host a launch costs nothing at
  run time, so the rest matters for jera on a GPU only, which no row
  measures. Loops in order of symbolic counts: the derivative of rune's
  attention, whose kernels walk a row's tiles in one. A CUDA launch takes the
  registers of its widest member and the calls', known once it is compiled,
  so no limit of the split reads them: at 136 and 144 dimensions of bfloat16
  and float16 it holds 2 to 4 stack instructions more than its members.
- **Pinned by:** `Tolk.Launch_law` (`test/codegen/schedule`,
  `test_launch_law.ml`): `create_linear_with_vars › launches › a schedule's
  launches write what its graph states, in either order of their members` and
  `› an assembly's columns run as one launch only where their write is marked
  disjoint`; the `Tolk.Launch` suite
  (`test/codegen/schedule/test_launch.ml`): `create_linear_with_vars ›
  launches › on the host, the stores of one state write what their kernels
  apart write`, `› on the host, the stores of one write of kernels that reduce
  nothing run as one launch`, `› on the host, a launch's members write what
  they write apart across the blocks the engine splits it into`, `› on the
  host, calls whose loops in order have symbolic counts run as one launch,
  writing what each writes` and `› a launch holds no more values at once than
  the schedule`; `to_program › launches ›
  on the host, members of one kernel share their code`, `› in C, members of one
  kernel share their code` and `› on CUDA, members of one kernel share their
  code`; `lower_and_compile › launches › a launch splits past each limit of its
  target`, `› on the host, the members that reduce share one launch`, `› for
  CUDA, members that fix their threads run as one launch for each count of
  threads, each lowered`,
  its AMD case, `› for Metal, members that fix their threads run alone`, `› on
  the host, members that fix their threads run as one launch`, `› for CUDA,
  members that fix their threads and ask for a search run as a launch for
  each kernel`, `› members whose workgroup memory passes the target's run as
  two launches, for *`, `› kernels read for their threads are lowered once
  each, for *`,
  `› a launch of members of other counts of threads, one of which holds a
  barrier, is refused when lowered, for *` and `› a launch of too many threads
  for the registers of a member is refused when lowered`; `GPUs › CUDA › a
  member that reduces shares a launch only with members of as many threads`,
  `› members
  that fix as many threads in other shapes run as one launch, writing what
  each writes`, `› members that fix other counts of threads run as launches
  of each count, writing what each writes`, `› members whose workgroup
  memory is the target's run as one launch, writing what each writes`,
  `› members whose workgroup memory passes the target's run as two
  launches, writing what each writes` and `› a launch's kernels compile
  lowered once each, and each launch it splits into`; `GPUs › * › calls whose
  loops in order have symbolic counts run as one launch, writing what each
  writes`; `GPUs › CUDA › the stores of one state write what their kernels
  apart write`, `› sixteen products of one kernel run as one launch, writing
  what they write apart` and
  `› a state past the members a launch holds runs as two launches`; the
  `Tolk.Schedule` suite's
  `create_linear_with_vars › launches`; `Tolk_engine › a scan's merged calls
  carry in place as its calls apart do` and the custom-kernel cases of two
  values of one name, on each GPU present; `Jit › variables › merged custom
  kernels of one value read each run's` and `› of two values keep each its
  own`; rune's `Jit › fully sharded › *`. The members' search: `Jit JITBEAM
  › JITBEAM unset › every kernel is searched, in launches and loops too`, its
  `JITBEAM=3` case, `Compile › lower_and_compile with a beam search ›
  searches each launch's members with the widths they ask for, in order, one
  at a time` and rune's `search.t`. Metal's cap: `test_launch`'s case
  of 512 one-element pieces on Metal and rune's Set of rows at 878 written
  positions (`Row_sets.examples`). The members' work: the
  Tolk_engine suite's `host programs in blocks › a launch's members each write
  their values`, `loops bounded by a loaded value › a launch holds a loop
  bounded by a loaded count` and their cases in instructions, `› a launch of
  more operations than 32 bits hold`, `host programs in blocks › a launch counts
  the blocks that the engine runs`, the Codegen suite's `a host launch splits
  into blocks of its members' operations`. The rows `launch/host/*`,
  `launch/cuda/*`, `launch/lower-64`, rune's `Cuda/cat-16-columns-of-exp-64x64`,
  `Cuda/products-of-one-vector` and `Cuda/products-of-one-input-512`, and norn's
  `nuts/schools/4` and `nuts/schools-density-cuda/4`. The estimates: the
  Codegen suite's `a launch's estimates are its members' summed`, on CUDA
  and the host. The top level's beside
  rule: the Schedule suite's `create_linear_with_vars › launches › calls of
  many elements at the top level run as one`, `› a call of many elements at
  the top level joins the launch of the call before it only where no step
  holds more than the schedule's peak`, `› calls beside a loop's temporaries
  grow no plan`, the Launch_law suite's `create_linear_with_vars › launches ›
  a one-element store and a store of many run as one launch, whichever is
  listed or built first`, rune's `programs › a data-parallel step's
  programs do not grow over 2 to 16` and `Tolk_engine › custom kernels of
  many elements run as one that read one name at two values read each its
  own`. The loop body's rule:
  the Schedule suite's `create_linear_with_vars › launches › a call in a
  loop's body joins an earlier launch only where no step holds more than the
  trip's peak` and `› a loop's independent calls run as few launches`, the
  first failing with no bound and with the first use as the bound, the second
  with the first use, `› a loop's calls of one element run as one launch a
  step` and `› a loop's calls of one element run after the calls whose
  element they read or overwrite`; rune's `rune remat › in a loop's step ›
  stacks read by rows hold what separate arrays hold › a step that sums a
  gradient in its carry holds a trip's storage` and `rune remat › in a loop's
  step › a scan of a remat'd chain holds a trip's storage at any number of
  trips`.

## D405. A write marked disjoint is exempt on its state

- **tinygrad:** none. `codegen/__init__.py` makes no launches.
- **tolk:** `Ops.after_disjoint`, `Ops.is_disjoint`, `Schedule.tagged`,
  `Ops.call_info`'s `write`, read by `Launches.group`; rune's
  `Compile.assembled`.
- **Differs:** a maker that has proved the stores of one write write disjoint
  elements states it with `Ops.after_disjoint`; `Schedule` numbers each such
  write and tags each of its kernels with the number and the position of the
  state among its arguments (`call_info.write`, outside the program's and the
  call's key). In `Launches.group` two kernels of one such write do not
  interfere on that state. An unmarked `After` gets the byte relation (D404),
  so tolk's own API cannot make a race: overlapping stores of one unmarked
  write land in listed order (D427), and two stores of one state that may
  overlap are never given a launch on the mark's say-so; stores that break a
  mark's promise give undefined values, as `Ops.after_disjoint` states. The
  mark keeps through `Rangeify.get_kernel_graph`, every other rewrite
  keeps it as a node's argument, and the disk cache's codec holds both the
  mark and the tag.
- **Reason:** (d) of D404 and rune's own proof. A concatenation along a later
  axis writes columns, strided regions which no byte range separates; a
  variable start is unreadable too, and a stepped assembly's stores overlap as
  ranges while its regions never meet. rune's `states` (`meet`, step-aware)
  already proves it. Without the exemption the row of concatenating 16 pieces
  along axis 1 costs 29-33 µs on CUDA against a median 7.2. A box test of
  store destinations in the tensor graph, the other way, is three times the
  lines and reads fewer regions.
- **Pinned by:** rune's `Rune.jit on a GPU › assemblies`, `Tolk.Launch_law ›
  create_linear_with_vars › launches › an assembly's columns run as one launch
  only where their write is marked disjoint`, `› a schedule read back keeps a
  marked write's launch`, `› marked writes of two calls run in turn` and `› a
  marked write of no stores marks nothing`, and the
  `create_linear_with_vars › writes over states › stores crossed into two
  buffers write both` pin of D330.

## D418. A slot given to storage is taken

- **tinygrad:** `uop/ops.py` `UOp.new_buffer`, `UOp.alloc` and
  `UOp.placeholder`: a given number leaves `UOp.unique_num` where it was, and
  so does a graph unpickled (`UOp.__reduce__`).
- **tolk:** `Ops.new_buffer`, `Shape.alloc` and `Shape.placeholder` take a given
  slot (`Ops.take_unique`); `Graph.of_string` takes each slot and range axis of
  the graph it reads.
- **Differs:** a number given to one of them, or read in a graph, is never
  returned by a later `Ops.unique_num`.
- **Reason:** (e). Storage made later without a slot could draw the given number
  and, at the same size and type, be the same node: two storages as one, so a
  write to one reaches the other. A range made later could likewise be one of
  the graph's loops.
- **Pinned by:** `Tolk.Ops › new_buffer › given a slot, is no buffer made
  without one`, `Tolk.Shape › storage › an alloc given a slot is no alloc made
  without one` and `› a placeholder given a slot is no placeholder made without
  one`; `Tolk.Graph › of_string › every number unique_num returns afterwards is
  greater than each slot and range axis`.

## D419. Metal hides a bfloat16 product's operands from its compiler

- **tinygrad:** `renderer/cstyle.py` `MetalRenderer.render_kernel`: each
  product's matrices are of its own input type, simdgroup_bfloat8x8 for a
  bfloat16 product, in a helper the compiler may inline.
- **tolk:** `Cstyle.metal_wmma`.
- **Differs:** a product of bfloat16 matrices into float32 converts each
  lane's elements of `a` and `b` to float and multiplies
  `simdgroup_float8x8` matrices. bfloat16 has float32's exponents, so the
  product of two bfloat16 values is exact in float32 while it stays in
  float32's normal range, and the sums are float32's, as the bfloat16
  product's were: while every product stays in that range, the result is
  the same. A product into bfloat16 keeps its bfloat16 matrices, since
  widened its sums would round where float32's do; its helper is
  `__attribute__((noinline))` instead.
- **Reason:** (b): Apple7's compiler service (an M1 Max) crashes, with
  `XPC_ERROR_CONNECTION_INTERRUPTED`, building a kernel whose bfloat16
  product has an operand it knows, such as literal zeros, into float32 or
  into bfloat16, and Metal makes no pipeline. rune's attention derivative
  on Metal (`Lower_attention.derivative`) gives its products
  zeros where a tile holds fewer rows or keys than its steps, or where a
  score program does not read the score. The cost: the float32 product
  gives up the bfloat16 matrix type, and the bfloat16 product a call per
  product. Neither's speed is measured, since the Mac does not time.
- **Pinned by:** `Tolk.Cstyle › metal › a bfloat16 product with an operand
  of literal zeros holds the product`, into each type, which
  fails to build its pipeline on the M1 Max without it;
  `metal_tc_bf16_f32_8_8_8.tolk` and `metal_tc_bf16_bf16_8_8_8.tolk`.

## D426. A view of storage names its storage

- **tinygrad:** `codegen/__init__.py` (`create_linear`,
  `create_schedule`): a view of a buffer lifted into a parameter of its own, and
  a state keyed by the buffer alone, so a kernel reading a run and a kernel
  storing through it are not related.
- **tolk:** `Ops.whole`, `Schedule.view_param`, `Schedule.state_of`,
  `Schedule.value_state`, `Schedule.read_arguments`,
  `Spec.shared` and `Spec.kernel_graph`.
- **Differs:** a run of a buffer a store writes keeps a parameter of its own,
  which names its storage's parameter as a second source (`Ops.whole`). The
  link enters the schedule key by structure; a view's offset stays out, but a
  loop's read of a run is a value of its wrapper body (D437), whose offset is
  part of that body. A kernel reading through a view reads its storage's
  state, and a view it stores through names the storage and no state, so a
  load through it reads the state the write is over. A kernel of a write
  follows the writers of the state it writes over, whatever it is given
  (D160). An `After` over a view of a state is a write over that state, so two
  such `After`s are two writes over it, refused as tinygrad refuses them unless
  one reads what the other left (D474). A cut reads a copy of the view's own
  run; the per-trip copy of a loop is for a state the loop itself writes.
  Regions stay in the launch scan; ordering is over whole states.
  `Loops.joinable` compares storages: a kernel's slice now reaches the
  storage through the link, so a window store and a reader of a later state
  that share a value split into one more kernel, values equal.
- **Reason:** (e): `x[1:6] = 7` beside `y[:5] = x[1:6]` read 7 in `y`: the
  reader of a run and the store through it were not ordered. A schedule key
  holds a run's start only modulo its alignment, so a relation over regions is
  unsound on a cache hit; the relation is over whole states. tinygrad makes the
  same lift without the link. Cost: `*/schedule` words +1.7% on tolk's bench;
  rune's suite makes the same kernels and copies as without the link.
- **Pinned by:** `Tolk.Launch › create_schedule › states`, among them `a
  reader through the view a write stores into reads it as it was, in either
  listing`, `a reader of the first run of a chain of stores through views reads
  it as it was, in either listing`, `a loop reading an older run of its storage
  reads a copy of the run`; `Tolk.Schedule › rules`.

## D427. An unmarked After lands its stores in the order listed

- **tinygrad:** `codegen/__init__.py` (`create_schedule`): the stores of one
  `AFTER` are kernels in no order, and stores that overlap land in whichever
  order the kernels run.
- **tolk:** `Prepare.sequence`, `Schedule.relation` and `Schedule.cuts`,
  `Loops.join_stores`.
- **Differs:** an unmarked `AFTER` lists its effects in the order they land,
  the first over the state the `AFTER` names, an effect listed twice at its
  first place, each reading the states the graph names, older states as they
  were, so a later store wins where stores overlap. `Prepare.sequence` makes
  each listed effect a state of its own on its storage's chain (D473), so
  each kernel runs after the one listed before it; a store past the first
  that reads a state an earlier one overwrites reads it through a copy, made
  where those orders form a cycle (D160). Stores that share their loops
  (`Loops.join_stores`) keep the listing. A call or loop loading through
  an argument it stores through loads what the kernels listed before it left
  there: load and store are one parameter, which no copy can part.
- **Reason:** (e): overlapping stores of one `AFTER` landed in an unspecified
  order, so `after x [store (x 0..6) f(x); store (x 2..8) g(x)]` could read
  `g(f(x))` at 2..6. rune and jera emit no unmarked `AFTER` of several stores,
  so only programs that list overlapping stores pay a copy or a kernel; the
  pass that orders them is D473's cost.
- **Pinned by:** `Tolk.Launch › create_schedule › an After's stores`, among
  them `› a store listed twice lands at its first place`;
  `Tolk.Launch_law › create_linear_with_vars › launches › a schedule's
  launches write what its graph states, in either order of their members`.

## D428. A loop's call reads a fixed run of storage it writes each trip

- **tinygrad:** tinygrad's precompiled functions copy every argument before
  the call (`uop/ops.py`, `call_with_outputs`) and render no loop of a call;
  `codegen/__init__.py` (`pm_contiguous_views`) lifts a view for a copy, a
  stage or a store only.
- **tolk:** `Prepare.trip_reads`, `Schedule.copy_start`,
  `Prepare.reads_off_start`, `Rangeify.stored_arguments`,
  `Shape.reads_storage_written`, `Spec.kernel_graph`.
- **Differs:** a contiguous run at a constant offset that a loop's call only
  reads, of the state the call writes through another argument, is a value
  the call computes each trip (D437), in every scope: the call's wrapper takes
  the state whole, which is copied each trip beside the call that writes it,
  as a loop's whole-state read is (D160's per-trip copy). An argument off its
  parameter's start (D54) of storage the call writes takes no copy before the
  loop: scheduling makes the copy, per trip in a loop that writes the state, at
  the start new storage takes (`Shape.allocated_start`) where the state's own
  start does not fit the parameter, cycle or none
  (`Schedule.off_start_reads`). A read of an older state, or of storage
  written before the loop, stays stored once, as the graph names it. A fixed
  run of storage the loop does not write is stored once.
- **Reason:** (e): the loop read the run as it was before its first trip: a
  call storing row 1 of a buffer, plus one, into row `r` left `5,6,7,8` in row
  2 where the trips compute `6,7,8,9`. A stage made before the loop holds no
  trip's writes. rune and jera emit no read of this shape: their suites'
  schedules are the same with and without the rule.
- **Pinned by:** the `Tolk.Launch` suite's `create_schedule › states › a
  call's fixed read sees what its loop wrote`, `› a loop's fixed read off its
  parameter's start is read each trip`, `› a back edge's fixed read sees what
  its loop wrote`, `› a loop reads a flip of its written storage each trip`,
  `› a loop reads earlier states as they were`, `› a call reads storage it
  writes off its parameter's start, no after listing the storage`, `› a loop
  reads each run as its trip starts`, `› a loop's fixed read of an After state
  it writes is read each trip`, `› an After state's fixed run off its
  parameter's start`, `› an After state's fixed run under a back edge`, `› a
  fixed run of the state two stores deep`, `› a loop reads each run of an
  After state as its trip starts`, `› an After state's fixed runs at other
  offsets`, `› two fixed runs of an After state`, `› an After state's fixed
  run through a join`, `› a loop named by an older state, a run of the later`,
  `› a bitcast run of an After state read each trip`, `› an older state's run
  stays as it was`, `› two loops in sequence read their runs`,
  `› a loop's older run of storage leaves the state before it`.

## D430. Conversions of bfloat16 on their bits, on HIP and with another formula

- **tinygrad:** `renderer/cstyle.py` `HIPRenderer.extra_matcher` holds
  `create_non_native_float_pats((dtypes.bfloat16, *dtypes.fp8s))` and not
  `pm_manual_bf16_cast`, so Clang converts between float32 and bfloat16.
  `renderer/llvmir.py` `LLVMRenderer` holds `pm_manual_bf16_cast` except on
  gfx950. `cast_float_to_bf16`, which `ClangRenderer`, `MetalRenderer` and
  `OpenCLRenderer` also use, tests the exponent and the low 16 bits, and folds
  the zero-class and rounding cases together.
- **tolk:** `Cstyle.hip_extra_matcher` holds `Decomp_dtype.pm_manual_bf16_cast` on
  every HIP target, gfx950 included, and `Decomp_dtype.cast_float_to_bf16` is one
  formula for every renderer: `(x != x) ? bits | 0x400000 : bits + ((bits >>
  16) & 1) + 0x7fff`, then the top 16 bits.
- **Differs:** a conversion between float32 and bfloat16 is written on the
  float32's bits on HIP, and the narrowing's formula is another one on every
  target. The value is the same as tinygrad's where tinygrad's is defined: the
  low 16 bits round to nearest with ties to even, and a NaN stays a NaN with
  its sign, its quiet bit set.
- **Reason:** (b): LLVM's InstCombine folds `fptrunc (uitofp x to float) to
  bfloat` into `uitofp x to bfloat` where the first conversion is exact, through
  a negation, an absolute value, a truncation, a selection or a phi, and narrows
  a `zext` of an `i1`, and an `or` or `and` of such `zext`s, to the `i1`. AMD's
  backend selects no conversion to bfloat16 from an `i1`, and comgr aborts with
  "Cannot select ... bf16 = uint_to_fp". rune's `Lower_arith.store_real` casts a
  boolean array to bfloat16 through float32, so `Nx.cast Nx.bfloat16` of one
  fails to compile on gfx1201 (`test_jit_gpu`'s integer casts). clang 19
  reproduces the abort on gfx1100, gfx1201 and gfx942, and only for an `i1`: an
  8- or 16-bit source compiles. The `i1` comes from LLVM's own analysis, so
  `(int)a | (int)b` of two comparisons aborts though `Ops.vmin` and `Ops.vmax`
  do not bound it, and no rule that looks only at a conversion's source or at
  the float operations next to it covers every case; a rule that walked a whole
  kernel's slice would, at the price of the walk. gfx950's conversion
  instructions cover `fptrunc` only, and the abort is keyed on the integer
  source (`SITargetLowering`), so it most likely remains there; gfx950 is
  unverified, clang 19 having no such target. The formula is LLVM's own
  expansion of a narrowing to bfloat16: on gfx1201, in clang 19, tinygrad's
  takes 8 instructions a lane more than `fptrunc` and this one 3 more. The speed
  on a workload is to be measured on the R9700, and on fudge's host at the next
  re-record.
- **Pinned by:** `Tolk.Cstyle › hip › a bfloat16 conversion leaves LLVM no
  conversion to fold`, `› an integer converts to bfloat16 rounding once`, `› a
  bool converts to bfloat16 exactly`, `› a float32 converts to its nearest
  bfloat16`, `› a bfloat16 converts to float32 exactly`, each on gfx1100,
  gfx1201, gfx942 and gfx950; the `.tolk` files
  that name D430.

## D433. A store through a bitcast of storage stores into the run its bytes cover

- **tinygrad:** `codegen/prepare.py` (`earliest_rewrites`): a store into a
  `BITCAST` of a target, through reshapes or not, stores the value bitcast to
  the target's type, which strips the outermost bitcast only; `expand_bitcast`
  then rewrites any other bitcast between types of different sizes as shifts.
  `UOp.contiguous_view` reads a run through a bitcast at a constant offset
  only.
- **tolk:** `Prepare.store_into_run`, `Prepare.store_into_cut`,
  `Prepare.contiguous_view`.
- **Differs:** a store whose target is movements and bitcasts of storage, or of
  a state of it, whose elements are a run of whole elements of the storage
  (`Prepare.contiguous_view`), stores the value, flattened and bitcast to the
  storage's type, into that run: `x[1:4] as uint8 bytes 4..16 read as
  float32 <- v` writes `v`'s bits into elements 1 to 3, into the storage or
  into a state after other stores, from a constant or a bound start, the
  target 1-D or in rows, of float32 or of the type the bytes are viewed as, its
  value reading the storage or not. A run through a bitcast at bound variables
  is a run of the source where it starts and ends on whole elements at every
  value of them; in a call's body, a scalar parameter counts as such a
  variable. A store into a bitcast of storage itself takes tinygrad's
  rule. A run from a constant start that begins or ends inside an element of
  the storage stores the whole elements it touches, their bytes the run
  covers from the value and the others loaded from the target; a copy into
  such a run lands in storage of its own first. A target whose only resizing
  bitcast is the outermost, reshaped or not, takes tinygrad's rules too, the
  reshape and the bitcast moved to the value. Any other target through a
  bitcast to a type of another size is refused with a message: strided or
  reversed bytes such as columns of the storage's bytes, or a run whose end a
  bound variable places that may cut an element.
- **Reason:** (e), as D473: `Ops.store` through a view of storage and
  `Ops.bitcast` give the graph a meaning, and tinygrad raises an internal
  error on it ("UOp verification failed ... STORE [CAST u8, CAST u8]") once
  `expand_bitcast` has made the target a value: at the pin, `x.bitcast(
  dtypes.uint8)[4:16].bitcast(dtypes.float32).assign(v)` raises it on a
  realized buffer and on a state. No raven consumer emits such a store.
- **Pinned by:** `Tolk.Launch › create_linear_with_vars › stores through bytes
  › a store through whole elements of bytes viewed as another type writes the
  value's bits into them` and `› a store through a run of bytes that cuts
  elements writes the value's bytes into it, the others kept`, against
  `Tensors`, on the host and in each of its GPU groups (`GPUs ›`); `› a store
  through a bitcast of a view that is no run writes the value's bits through
  the view`; `Tolk.Schedule › create_linear_with_vars › stores through bytes ›
  a store through bytes that are no run, or that may cut elements where a
  bound variable places an end, is refused`; `Tolk.Launch_law ›
  create_linear_with_vars › launches › on the host, a schedule's launches
  write what its graph states` and the same on each GPU, whose programs store
  through bytes of states.

## D460. A compiled schedule is kept on disk whole

- **tinygrad:** `codegen/compile.py` `compile_linear` with `cache`, which keeps
  what it makes of an exported function, whole, in the process
  (`schedule_cache`) and on disk (table `linear_cache`, from `SCACHE=2`), under
  the function, its targets and the settings of `to_program_config` and
  `schedule_config`.
- **tolk:** `Tolk_engine.compile`, which rune's `Compile.link` calls;
  `Schedule.numbered`, `engine/dune`'s `engine_digest.ml` rule and
  `Setting.scache`.
- **Differs:** the cache is the engine's (table `compiled`), around
  `Schedule.create_linear` and `Jit.jit_lower`, and on disk alone: a process
  compiles a function once, which its caller keeps.
  - The key is the function up to its numbering of ranges
    (`Schedule.numbered`); which of its externs the run gives, which the link
    binds and which are variables, since they decide the plan; each device's
    name, renderer, target and compiler key; the digest of the library's and the
    engine's sources; and the settings that shape compilation (`Jit.shaping`).
  - The entry holds the schedule's text with each program reduced to what
    linking reads (its `Program` argument, a `Sink` holding its `Kernel`
    argument and no body, a `Linear` of its `Param`s, an empty source and a
    binary) and the binaries as bytes beside it, where quoting would grow them.
  - A call that asks for a beam search, under `DEBUG` or `CHECK_OOB`, or a
    compiler that names no toolchain, keeps nothing, and neither does one
    collected by `Compile.kernels`, since a hit makes no program to report.
- **Reason:** (d) gpt-oss's first call of 12 tokens in a later process
  (`apps/gpt-oss`'s bench, `first-token/12`; the figures below are the former
  `GptOss/first-call-12`'s, on zero weights). The schedule
  and program tables serve the kernels but still run the passes around them
  on every process start. On fudge, over the 24-block graph, the process's
  CPU time for the first call falls from 84.5 ms to 45.7 ms, and its
  allocated words from 12.40 M to 7.93 M.
- **Pinned by:** the `Tolk_engine.compile on disk` suite
  (`test/engine/tolk_engine/test_tolk_engine_disk.ml`): `a later process
  compiling an equal sink ›` each of its tests, `an entry of other sources is
  made anew, and replaced ›` the engine's digest is its own, of another engine
  and of another tolk, `nothing is kept ›` each of its tests, and `a damaged
  entry is made anew, and replaced ›` truncated and of another value, and `a
  whole entry that is no schedule is refused`.

## D465. A store's destination is read through no stage

- **tinygrad:** `codegen/rangeify.py` `count_uses` and `pm_insert_stages`, which
  stage the sources of a store's destination as any other value's.
- **tolk:** `Rangeify.insert_stages`, through its `destination`.
- **Differs:** a store's destination is rebuilt down to its storage, through
  movements, indices, bitcasts and states, with no stage on the way, whatever
  else reads the views it goes through. What its indices and states read may be
  staged. tinygrad stages such a view where a kernel given as code takes it as
  an argument, or where several values read it, and inlines the second kind
  unless it reads more than three buffers or reduces one.
- **Reason:** (e): a store through a reshape of a view that a call reads, or of
  a view at three variables that its value reads too, wrote the stage's storage,
  and its destination kept its old elements.
- **Pinned by:** the Launch suite's `create_schedule › states › a store through a
  reshape of a column a call reads lands`; the Rangeify suite's
  `get_kernel_graph › stores that read their destination › a store through a
  reshape of a view at variables writes the view`, and the hand-built `a loaded
  row updated by a product of it` of `writes what its tensor graph writes`.

## D436. A state of a bitcast is a bitcast of a state

- **tinygrad:** `codegen/prepare.py` (`pm_views`): only movements and indices
  move outside an `AFTER`, and a bitcast of storage is neither.
- **tolk:** `Prepare.sequence`, `Prepare.same_size_bitcast`,
  `Schedule.view_param`.
- **Differs:** an `After` whose first source is a bitcast of storage or of a
  state, or a movement over one, becomes that bitcast, and those movements,
  of a state of the storage on its chain, when the graph's effects are
  sequenced (D473): a state's first source is storage or a view of it,
  whatever type its readers take. A store through a movement of a same-size
  bitcast stores the value bitcast into the movement of the state, a weak
  value first taken at the view's type, a copy keeping its bitcast; one
  through a bitcast that resizes elements follows D433. A view of a loop's
  read of a state names that state in the form the movement rewrite leaves
  it, so the link stays a state through it.
- **Reason:** (e): `Ops.after` gives such a program a meaning, and it raised
  internal errors (a failed verification, a cycle detected, a Clang error) or
  the refusal of a loop's fixed read of the state. Every read then is a read of
  a state of the storage: the runs read each trip, and the older states read
  as they were, need no case of their own.
- **Pinned by:** `Tolk.Launch › create_schedule › states › a loop over a
  bitcast state writes an older name of its storage`, `› a call reads states
  of a bitcast and of its storage`, `› a later state over a bitcast is read
  each trip`, `› a loop reads a run of a state of a bitcast each trip`, `› one
  constant stored at two states through bitcasts`, `› a store through a run of
  a bitcast of a state`, `› a weak value through a run of a bitcast`.

## D437. A loop's read of a value of its state moves into the call's body

- **tinygrad:** tinygrad renders no loop of a call; a precompiled function
  copies its arguments once (`uop/ops.py`, `call_with_outputs`).
- **tolk:** `Prepare.trip_reads`, `Rangeify.stored_arguments`.
- **Differs:** an argument of a loop's call the call only reads, reading the
  state its write is over, that the call cannot take as it is (a run, a flip, a
  strided or reshaped view, a value computed from one or more reads) is
  computed inside a wrapper body each trip, in every scope: the schedule's and
  each body's, precompiled or inlined, before any body is scheduled. The
  wrapper takes that state whole, a row the loop moves as it is, and every
  other read as an argument decided by itself: an older state, or one older
  than the loop's listing, stored once. A plain body inlines into the wrapper,
  so the value fuses with its kernel; a kernel body is called with a stored
  value each trip. A run's offset is part of the wrapper, so runs at other
  offsets are other schedules. A value that
  moves with the loop and is no row, and a stage of a moving value, stay
  refused.
- **Reason:** (e): `Ops.after` gives these programs a meaning and they raised
  "reads storage the call writes".
- **Pinned by:** `Tolk.Launch › create_schedule › states › a loop's value of a
  state it writes is computed each trip`, `› a loop reads a value of several
  states each trip`, `› a loop's value read twice in the body, or sharing a
  leaf`, `› a loop's value through a bound variable`, `› a state over a view
  that is no run is read each trip`, `› a kernel body takes a value computed
  each trip`, `› a back edge's value is computed each trip`, `› a contiguous
  value of a written read is read each trip`, `› a loop reading a state older
  than its listing reads it as it was`, `› a loop reads a join of its own
  states each trip`, `› a loop in a body reads its parameter's run each trip`,
  `› a loop in a body reads its parameters as each trip starts`; the Schedule
  suite's `create_linear_with_vars › calls of views › a value moving with a
  loop in a call is refused` and `› a stored value moving with a loop is
  refused`.

## D466. A long host kernel is written as several functions

- **tinygrad:** `renderer/cstyle.py` (`CStyleLanguage.render`) writes a
  program's body as one function, compiled by `runtime/support/compiler_cpu.py`
  (`ClangCompiler.compile`).
- **tolk:** `Cstyle.cut_kernel`, `Cstyle.render_host` and `Cstyle.clang`, on
  the CPU device only.
- **Differs:** a Clang kernel for the CPU device of more than 20 000
  operations, those written into their reader counted, is written as a kernel
  that calls functions of at most 2 000 operations in order; a statement of
  more is a function of its own. Statements keep their order, but for the
  buffers the kernel declares, which move to its start. A block too long for a
  function stays in the kernel and is cut inside. A value read outside the
  function that declares it is held in a frame on the kernel's stack, one
  array per C type: it is written where it is declared and read where a
  function first uses it, and its slot is free once the last reader of its
  value has run; a value declared outside a loop and read inside lives to the
  loop's end, since its next trip reads it again. A kernel of 20 000
  operations or fewer renders unchanged, so no golden changes.
- **Reason:** (d). An elementwise program written as an OCaml loop is one
  kernel, and Clang's time on one function grows faster than the function. On
  fudge (Clang 19.1.7, user seconds, machine under load) a fixed-step pendulum
  of 400 steps over 64 float64 under `Rune.jit'` compiles in 308 s whole and
  14.0 s cut, and runs 1.2% slower cut, with the same bits. A value read at the
  top of its function instead of at its first use was live across the function:
  a sum of 1000 `exp (sin x)` ran 20% slower so. Clang 23.1.5, whose
  straight-line vectorizer tolk leaves on (D167), compiles the cut sum in 14.0 s
  against 148 s whole, and its vectorizer then speeds the cut sum by 3.4% at no
  compile cost on the pendulum; Clang 18.1.3 gains as 19 does. LLVM 20 to 22, Apple's Clang, arm64 and Windows are
  unmeasured. rune's gradients of float64 `betaincinv` and float32
  `betainccinv`, the longest kernels its suites build, stay whole.
- **Pinned by:** rune's `compile` bench `long/pendulum-200`, on fudge;
  `Tolk.Cstyle › clang › long kernels › a long kernel is written as several
  functions`, `› a GPU's kernel stays one function`, `› computes a long chain
  of values read once`; `Tolk.Cstyle › clang_in_pieces › writes what the whole
  kernel writes`, `› reads a value of the outer scope on every trip`, `› keeps
  a value read early in a loop for its next trip` and `› keeps two loops whose
  indices render as one name`; and the laws of `Tolk.Cstyle › clang › on the
  host`, which run every interpreted case cut into pieces.

## D450. A tensor core is tried on any number of reduce axes

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`: the
  cores only on a kernel of one reduce axis, below `TC_OPT=1`; its docstring
  gives no reason).
- **tolk:** `Heuristic.tensor_cores`.
- **Differs:** the cores are tried whatever the kernel's reduce axes:
  the core takes one and the others stay loops around it (`use_wmma`'s extra
  reduces), except those D471 unrolls. A convolution of tinygrad's
  shape moves onto a core: the `conv_half` and `conv` rows; rune's own
  `Nx.conv` of float16, measured at two sizes on fudge's CUDA, compiles the
  same kernels either way.
- **Reason:** (d): attention's output with sinks, scaled per head and row, is
  read apart along head and head dimension, so the out projection's two reduce
  axes cannot merge; only this gate kept it off the cores. On an RTX 5000 Ada a
  512-token prefill of 24 blocks, on the bench's random weights, takes
  96.4-101.8 ms against 124.0-136.1, decode steps within noise. Kernels of a
  tinygrad-shaped convolution are unmeasured.
- **Pinned by:** the Heuristic suite's `projection_two_axes_{metal,cuda,amd}`,
  `q8_0_partial_{metal,cuda,amd}` and `conv_half_{metal,cuda,amd}`,
  `conv_metal`; gpt-oss's `prefill/512`; the Stage suite's `operands ›
  computed › a computed operand whose loads step through another loop …`
  (D262); the
  Codegen suite's `tensor cores on each GPU › CUDA › a convolution of three
  reduce axes takes a core and is the exact result`.

## D451. A float32 cast of what a narrow core holds enters it

- **tinygrad:** `codegen/opt/postrange.py` (`_apply_tc_opt`: an operand is its
  own value, of the core's input type, or tolk's float32 cast of it, D29).
- **tolk:** `Tc.factor`.
- **Differs:** a float32 cast of a type that the core's narrow input holds
  exactly (`Dtype.can_lossless_cast`) enters the core at that input: an `int8`
  in `bfloat16`, an 8-bit float in `float16`. The cast through the narrow float
  is what a fold removed: `Cast(float32, Cast(bfloat16, int8))` is
  `Cast(float32, int8)`. A bool enters the first core too, which on RDNA 4 and
  CDNA is one of 8-bit floats. How CDNA's rounds is not known, so a long count
  may lose there what `float32` holds; no recorded graph has one.
- **Reason:** (d): a Q8_0 product's codes (rune's L9). An `int8` times a
  `bfloat16` is exact in float32 barring overflow, as the float32 product of
  the program is. On fudge's RTX 5000 Ada, kaun's former
  `GptOss/prefill-512-Q8_0` (random weights) took 141 ms against 2.11 s with the
  codes cast to float32 and the products off the cores. The decode step's Q8_0
  products take no core and are unchanged.
- **Pinned by:** the Tc suite's `factor`; the Heuristic suite's
  `rows_codes_{metal,cuda,amd}`, `q8_0_partial_{metal,cuda,amd}`; rune's
  `Jit_gpu › quantised products`; gpt-oss's `prefill-q8_0/512`.

## D467. A group pads a long reduce axis that 16 does not divide

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  grouping: the first of the first three reduce axes that splits by 16; none
  that 16 divides, no group); `codegen/opt/postrange.py` (`PADTO`, which only
  `BEAM` and the tensor cores apply).
- **tolk:** `Heuristic.group` and `Heuristic_host.unroll_whole`.
- **Differs:** of the first three reduce axes, those a load reads at unit
  stride first (D357), then the others, the group takes the first that splits
  by its threads (16, or D487's width), else the longest longer than 32 padded
  to a multiple of them by `PADTO`,
  its reduction's identity in the padded steps and its loads gated. So a
  unit-stride axis is padded rather than a strided one that 16 divides
  grouped. Axes of 32 or less are left to `unroll`, which unrolls them whole.
  The pad is tried on a copy and kept only where the group applies. An extreme
  or its position takes the same bits; a sum's order changes with the threads'
  parts, as any group's does. As with any group, no other split follows, so a
  second reduce axis of 32 or less that `unroll` would have unrolled stays a
  loop; no such kernel is measured. tinygrad leaves such a reduction to few
  threads that loop over the whole axis: `Prepare.split_reduceop` splits
  gpt-oss's 201088 logits, 2^7 x 1571 with 1571 prime, into 128 runs of 1571,
  one workgroup of 32 threads.
- **Reason:** (d): gpt-oss-20b's greedy decode step (`Layer_loop.greedy`), whose
  argmax over the vocabulary is two such reductions. rune's row
  `Cuda/argmax-bfloat16-201088` took 272 us and takes 29.5 us, one interleaved
  pair under load.
  Vocabularies of 151936 (2^7 x 1187) and 128256 (2^8 x 501) split the same way.
  AMD and Metal take the rule untimed. The longest of the axes that pad, not
  the first, serves a kernel whose reduces close axes of their own: whisper's
  timestamp rule sums 1501 exponentials beside the maximum of a split's 35
  partials, and with the 35 grouped each thread added all 1501: 79 us a
  decode step of large-v3-turbo on fudge's RTX 5000 Ada, and 9.4 us with the
  1501 grouped (DEBUG=2).
- **Pinned by:** the Heuristic suite's `max_vocab_{metal,cuda,amd}`,
  `sum_prime_{metal,cuda,amd}`, `sum_cols_prime_{metal,cuda,amd}` (16 threads
  first across the columns), `sum_33_{metal,cuda,amd}` (the shortest axis
  padded) and `sum_strided_prime_{metal,cuda,amd}` (a unit-stride axis padded
  before a strided one that 16 divides), and `a group's fastest threads read
  at unit stride where a load reads a reduce or output axis so` over them;
  `sum_17` and `matmul_half_ragged`, whose axes of 32 or less stay unrolled;
  `a group pads the longest of the reduces' axes`;
  rune's `Jit_gpu › an argmax or argmin over a length 16 does not divide is
  nx's position` and `› a sum and a product over a length 16 does not divide
  are exact`; rune's bench row `Cuda/argmax-bfloat16-201088` (baseline to
  record) and gpt-oss's `decode/512` and `decode-q8_0/512`, on fudge.

## D468. Ties of the linear order compare by structure

- **tinygrad:** `codegen/late/linearizer.py` `linearize` sorts the nodes by
  their priority alone, ties in toposort order.
- **tolk:** `Linearizer.linearize`, `Setting.tuple_order` and
  `Ops.structure_ranks`.
- **Differs:** nodes of equal priority compare by their structure
  (`Ops.compare_structure`: the operation, the argument's text, the type, then
  the sources), as tinygrad compared them before 57f9e9e. The kernel's nodes
  are numbered in that order once, by inserting them, sources first, into a
  treap over an order-maintenance list, where a node's sources compare by their
  numbers; ties then compare numbers. `TUPLE_ORDER=0` keeps tinygrad's order.
  `Linearizer.by_need` lists a kernel in instructions anew (D568).
- **Reason:** (d): the order of the statements reaches NVRTC's scheduler and
  Clang's, which keep much of it. On mochi's RTX 5000 Ada (to re-measure on
  fudge), in toposort order against this one: `stream/q8_0-512` 173 µs and 147,
  rune's `Cuda/wide-sum-1e6` 1.19 times as long,
  `Cuda/experts-mxfp4-4x2of8-14336x4096` 1.15,
  `CudaWords/remat-chains-2x4-grad-hit` 1.07 and
  `Cuda/matmul-float32-merged-heads-16384x4x110x440` 1.06.
  `Cuda/matmul-float32-heads-16384x440x4x110` (0.91) and
  `Cuda/logits-and-loss-2048x1024x8192` (0.95) lose by this one. Orders by
  height, by height then fewer sources, by level, and depth first each lose a
  row by 7% or more. Numbering is 40% to 48% of the linearize stage's
  instructions. No compiler schedules a kernel in instructions: by structure,
  a 6 x 16 tile of a product spills in its innermost loop, the 3,705 host
  kernels of the benches have 30% more accesses of the stack (499 thousand
  lines and 385), and one of 2.4 ms takes 1.9 times as long, though the mean
  of their times is the same.
- **Pinned by:** tolk's bench `stream/q8_0-512` and `chains/linearize`, rune's
  bench rows above; `Tolk.Linearizer › linearize › lists nodes that tie in the
  order of their structure`; `Tolk.Ops › structure_ranks › numbers a graph's
  nodes in compare_structure's order` and `› numbers NaNs of different bits
  alike`; the X86 selection suite, `a tile of a product stays in registers in
  its innermost loop`. The tests that compare with tinygrad's goldens take
  `TUPLE_ORDER=0`.

## D438. A gated load in a loop whose address a workgroup shares reads ungated on HIP for gfx12

- **tinygrad:** `renderer/cstyle.py` `CStyleLanguage.string_rewrite` renders a
  gated `LOAD` as `(gate?*(ptr):alt)`, on HIP as elsewhere.
- **tolk:** `Cstyle.pm_select_gated_loads`, in `Cstyle.hip_extra_matcher`
  for an architecture of the gfx12 family, rewrites a gated scalar load into
  an ungated load at index `clamp i 0 (n - 1)` and `where gate value alt`.
  The load must be from global or workgroup memory that is not volatile and
  holds a known n >= 1 elements, and its index `i` must satisfy two
  conditions:
  - `Uniform.varying` calls it the same for every thread of the workgroup;
  - it reads a serial loop's variable (`Loop` or `Weak`).
  `Uniform.varying` counts as the same in every thread: workgroup ids, loop
  variables of uniform bounds, kernel variables, constants, and loads of
  memory no thread of the launch writes, at such indices. The clamp is
  dropped where the index's bounds already lie in the buffer.
- **Differs:** where the gate fails, the thread reads the clamped element
  and the selection drops it; tinygrad reads nothing. That element is
  readable: a kernel's parameters and its workgroup memory are allocated
  whole, and a buffer of symbolic size is left as tinygrad renders it.
  - The clamp keeps the address the workgroup's under a gate each thread
    holds, as rune's SIMT attention's row gate; `where gate i 0` would make
    it each thread's.
  - Excluded loads, each left as tinygrad renders it:
    - A load at an index of a thread's id, or loaded at one: ungated, each
      holds its address and value in vector registers until used, and
      gpt-oss's expert matmul at prefill on gfx1201
      (`r_63_18_4_32_2_2_2_4_5_90_2`) took 10.7 ms ungated against 8.7.
    - A load whose index reads no loop variable: read ungated, each issues at
      the kernel's start and its value stays live until its use (float32
      attention under gpt-oss's mask on gfx1201, 66.6 µs against 50.8).
      Within a loop, such a load could be hoisted out with the same cost, and
      it has no trip's loads to issue with.
    - A vector load: a clamped index can start a vector the buffer does not
      hold whole, or off the alignment of its vectors.
    - A volatile buffer, which the host may change during a launch, so it is
      read only where the kernel reads it. tolk has no atomic load.
    - Every load on an architecture before gfx12: on gfx1100 the float32
      SIMT attention kernel spilled more scalar registers to vector lanes,
      and no RDNA3 or CDNA device has timed the rule.
  - Another thread may write the clamped element during the read. C leaves
    that race undefined; HIP compiles through LLVM, where a racing load yields
    an undefined value and has no other effect, and the selection drops it.
  - The values stored are tinygrad's.
- **Reason:** (d). C may not read `*(ptr)` where the gate fails, so Clang puts
  each gated load in a branch, AMD's backend puts the load's first use in that
  branch, and the loads go to memory one after another. rune's SIMT attention,
  which runs float32 attention on AMD, reads each key element of a tile through
  such a load; with this rule comgr (ROCm 7.0) issues a trip's 33 scalar loads
  under one wait on gfx1201. Whether LLVM loads them with scalar loads depends
  on its knowing the buffer is not written in the kernel. On the R9700,
  rune.thumper's `Amd/attention/jit-f32-decode-8x4096x64` took 174 µs where it
  took 468. `Amd/attention/jit-f32-8x2048x64-full` is unchanged, as are
  gpt-oss's decode attention, decode step and expert products, where no kernel
  takes the rule.
- **Pinned by:** `Tolk.Codegen › on AMD, a gated load in a loop is read
  ungated on gfx12 where a workgroup shares its address`; `Tolk.Codegen › a
  gated load takes its alternative where its gate fails` on every GPU and the
  host.

## D470. Variables of one name are one parameter

- **tinygrad:** `codegen/__init__.py` (`do_number_param`, `pm_number_params`)
  gives variables of one name one slot, each its own parameter, and
  `renderer/cstyle.py` (`CStyleLanguage._render`) names a parameter by its
  name and shape. A kernel that reads variables of one name stating different
  ranges declares the name twice: `Variable("s", 0, 2)` and
  `Variable("s", 0, 6)` read in one kernel render `const int s_, const int
  s_` for CUDA, which NVRTC refuses.
- **tolk:** `Codegen.pm_number_params`.
- **Differs:** variables of one name, whatever range or type each states, are
  the first one met, cast to each one's type: one parameter in the name's
  slot, of the bounds all of them hold (`Codegen.name_bounds`). A run binds the
  name to one value and refuses one outside those bounds, so it lies in the
  range of each and the cast is exact.
- **Reason:** (e): tinygrad renders a kernel that the compiler of every
  target naming its parameters (CUDA, HIP) refuses, for a graph whose value
  is defined; the host and Metal read both from the name's slot.
- **Pinned by:** `Tolk.Codegen › programs › variables of one name are one
  parameter, past the parameters`; `Tolk_engine › link and run › a kernel
  reads one name of two ranges as one value` and `› a kernel reads one name
  of two types as one value`, and the same on each GPU, and `› a run binds a
  name to a value in the bounds of each of its variables`; the law
  `Tolk.Launch_law › create_linear_with_vars › launches › on NV, a schedule's
  launches write what its graph states`, whose launches join members that read one name at two ranges.

## D471. A tensor core's trip reads a reduce axis inside its own K unrolled

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`
  returns after the core's upcasts and local split; its unroll of a small
  last reduce axis runs only on the path without a core, under
  `upcast_size() < 64`, which a core's upcasts exceed). `codegen/simplify.py`
  (`merge_ranges`) keeps two ranges apart when merging leaves a quotient or a
  remainder, as a 4-bit operand's bytes and a byte's two codes do.
- **tolk:** `Heuristic.unroll_beside`, after an unstaged core's splits (both
  branches of `Heuristic.tensor_cores`).
- **Differs:** on a kernel whose core takes one of several reduce axes
  (D450), each other reduce axis of `n` values that an operand reads at unit
  stride, and the core's own range at stride `n`, is upcast whole where `n`
  of the operand's values fit 16 bytes. A decoded MXFP4 operand splits the
  reduce into bytes and a byte's two codes, which the activations read at
  `2b + c`: the core takes the bytes, and its trip takes both codes, so a
  thread reads the four adjacent activations its fragment holds in one load
  where two trips read them two apart. A kernel of one reduce axis,
  tinygrad's, is unchanged; of the cases' kernels it reaches only the routed
  MXFP4 products (`routed_*`), on every GPU.
- **Reason:** (d): gpt-oss's `prefill/512`. kaun's former `GptOss/prefill-512`
  (random weights) on fudge's RTX 5000 Ada, CUDA (128-byte L2 fetches), 85.00 ms
  to 78.52 (medians of 4 interleaved rounds). Without 128-byte L2 fetches, which
  rig.nv does not request, the unrolled gate and up product of gpt-oss's experts
  ran 7% slower in a standalone harness (2 workgroups an SM at 174 registers,
  against 3). AMD and Metal take the same unroll unmeasured.
- **Pinned by:** the Heuristic suite's `routed_{tiles,shared,past_bound}`
  and `routed_run_{16,32,64,128}` on `metal`, `cuda` and `amd` (the recorded
  opts and kernels), and `tensor cores › the tensor core's floor`, whose
  model states the
  unroll and covers it; the Codegen suite's `tensor cores on each GPU › CUDA ›
  a product by 4-bit codes, the core on their bytes and a byte's two codes
  unrolled, is the exact result`; gpt-oss's `prefill/512`.

## D472. A reduction another reduces over is stored where its kernel is starved

- **tinygrad:** `codegen/rangeify.py` `count_uses`, which stages a reduction
  that several uses or a broadcast read; one another reduction alone reads runs
  inside its loop.
- **tolk:** `Loops.store_reductions`, through `Loops.nested`.
- **Differs:** a reduction of more than 32 terms an element
  (`Heuristic_host.unroll_whole`, the longest that is written out whole), which
  runs inside a range that another reduction of its kernel closes, is kept
  stored (`Whole`) with ranges of its own where that kernel has fewer outputs
  than fill its device: the threads that hide its loads on a GPU, 32 blocks on a
  host (`Heuristic.cores.fill`). The kernel of a reduction so stored is asked
  the same, by its own outputs. tinygrad runs the terms inside the reading
  reduction's loop.
- **Reason:** (d): a kernel of few outputs runs its loops in few threads. Its
  inner reduction stored has an output for each of its elements. On an RTX 5000
  Ada the mean squared error of a linear model, 128 x 32 outputs of sums over
  256, takes 475 us inlined and 14.5 stored in tolk's own instructions, and 348
  and 12.8 in NVRTC's code. On the host the sum of the squared row sums of
  2048 x 2048 takes 529 us and 25. What it costs is the inner result's buffer:
  the gradient of a residual layer's summed loss holds up to 1.38 times the
  storage where that result is as wide as the layer.
  A short reduction costs little inlined: Q8_0's sums of blocks of 32 codes,
  stored, took kaun's former `GptOss/prefill-512-Q8_0` (random weights) from 86
  ms to 250. A kernel that fills its device gains nothing sure.
  Of 25,038 recorded kernels 26 hold such a nest. In rune programs of their
  shapes storing it pays from about 2,900 terms an output, by both compilers.
  The smaller ones gain nothing sure and lose 2 us at most.
- **Pinned by:** the Rangeify suite's `get_kernel_graph › a reduction inside
  another's loop`; rune's `Rune.jit on a GPU › a reduction another reads › holds
  its bound` and `› over a broadcast stores no broadcast`; the rows
  `Cuda/sum-of-contraction-4096x512x4096`, `Cuda/squared-error-128x256x32`,
  `Cuda/levels-summed-float64-9x45x8` and `Cuda/sum-of-row-sums-4096x4096`, and
  gpt-oss's `prefill-q8_0/512`.

## D473. Effects are ordered by the states they name

- **tinygrad:** `codegen/prepare.py` (`prepare_rangeify`), which keeps the
  program's `AFTER`s as written, but for `pm_inline_calls`'s rule
  (`uop/ops.py` `resolve_returned_after`) that takes an `AFTER` of a call's
  output over the call's stores as that output after its one store there, or
  as the value stored where the store writes all of a private output in order;
  `codegen/__init__.py` (`create_schedule`), which orders a kernel after the
  states its arguments name, and an `AFTER` after its prior state, its joins
  and its kernels, a kernel already on an earlier state of the storage being
  no write of a later one.
- **tolk:** `Prepare.sequence`, run in `Prepare.prepare_rangeify` after the
  calls are inlined and in `Schedule.create_linear` before the views of storage
  become parameters; `Prepare.pm_inline_calls`, which leaves that rule out;
  `Schedule.view_of`; `Schedule.relation`; `Ops.after` and `Ops.sink`.
- **Differs:** a graph's stores, calls and loops of calls are its effects,
  each run once, ordered by the states they name alone: an effect runs after
  the state of each `After` listing it whose storage it writes, and after the
  effects whose states it reads. The order of a sink's items orders nothing.
  `Prepare.sequence` states that order in the graph. Each storage's states
  become one chain, each state listing the one effect, or the stores of one
  write marked disjoint, that makes it over the state before; every read
  names the state of the chain it reads; a destination, and an argument a
  call writes, names the state its write is over. A join, and a value ordered
  after effects, becomes the value under it (D202, D475), the effects it
  lists still run; an effect listed again over a state that already holds it
  lands at its first place (D427); an `After` listing no write of its storage
  names the latest state of it its effects read or run after (`Ops.after`),
  and orders nothing. The sink lists each chain's
  last state, the effects that write no storage, and its other items. Effects
  that no state orders keep the order a walk of the graph reaches them, which
  writes what any other order would, since two writes over one state are
  refused (D474): values and refusals do not depend on the order of a sink's
  items. Which kernels share a launch (D404) and which read a cut's copy
  (D160) follow that walk, so a sink listed in another order can group the
  same kernels into other launches. A store's destination is its storage as the store runs
  (`Schedule.view_of` drops its states), so a store into a run of a state
  stores into a view (D182); `create_schedule` orders the kernels along the
  chains (D160). `after x1 [store (x 2..4) (x1[0:2] + 1)]` stores over `x1`,
  and a call given `x` to write and `x1` to read, listed over `x1`, reads `x1`
  as `memmove` reads its source; `after x [store y v]` is `x` as it was.
  tinygrad's recorded `*_prepared` graphs differ wherever `sequence` changes
  a graph: chains where an `AFTER` lists several effects, an inlined call's
  stores as a chain where `resolve_returned_after` takes the stored value,
  and the sink listing the chains' ends. A program whose every effect is a store
  listed alone by an `After` over its storage, the only write of it, is left
  as it is, which `sequence` checks in one pass over the graph's nodes
  (`Prepare.chained`); any other pays the walk that sequences it.
- **Reason:** (b) and (e). rune's loops (`Loop`) pass a carry's first state
  to the call a loop runs and list the loop over the carry's storage, which
  needs an order taken from the states the program names (D474). tolk's own
  rules ordered a kernel listed over a later state than its arguments name by
  where a walk of the sink first met it, so a kernel writing `x` and `y`, listed by
  `after y [k]` and `after x1 [k]`, left `0 2 4 6` or `1 3 5 7` in `x` by the
  order of the sink's two items, and `after x1 [store (x 2..4) …]` and
  `after x [store y v]`, which `Ops.after` gives a meaning, raised internal
  errors.
- **Pinned by:** the `Tolk.Schedule` suite: `create_linear_with_vars › the
  order of a sink's items changes no result` and `› a schedule writes what its
  tensors compute`; `create_linear_with_vars › two writes over one state › an
  effect listed after another lands after it, whichever the sink reaches
  first`; `create_linear_with_vars › joins › a store naming an older state,
  listed over a later one, writes the later state`, `› a store through a run
  of a join stores into the state it holds`, `› an after listing only a store
  into other storage is that state` and `› stores into one other storage land
  as listed`; the `Tolk.Launch` suite's `create_schedule › states › a call
  given an older state to write and a later to read reads it before the call`,
  `› a kernel listed over two storages names the later state in either
  listing` and `› runs of one other storage land as listed in an after`;
  `Tolk.Launch › create_schedule › an After's stores › a store listed twice
  lands at its first place`; the `Tolk.Prepare` suite's `prepare_rangeify ›
  inline calls › what an inline call stores through a view of new storage is
  read there` and its recorded `*_prepared`
  graphs that `sequence` changes, whose `.tolk` files name this entry.

## D474. Two writes over one state are refused unless one runs after the other

- **tinygrad:** `codegen/__init__.py` (`create_schedule`), which raises
  "sibling AFTERs detected in assign graph" at a second `AFTER` over one
  state, the state `_unwrap_src` reaches through movements, so that `AFTER`s
  over views of one state count (c00c9ada9). An `AFTER` whose own state is
  taken is over the first free state of its storage that its kernels read;
  `test/runtime/test_after.py::TestAfterCounterexamples::test_sibling_afters_rejected`.
- **tolk:** `Prepare.sequence`; `Schedule.relation`; `Ops.after`.
- **Differs:** tolk follows tinygrad's refusal: two writes over one state, an
  `After` over a view of a state being a write over that state, raise
  `Invalid_argument` when the graph is prepared or scheduled, naming the
  storage's slot, both writes and the two ways to order them ("list one over
  the After of the other, or list both in one After"), whichever order the
  sink lists them in. `create_schedule` refuses a kernel graph whose two
  `After`s of one state list different kernels, `sequence` having made each
  write of a program a state of its own. A write no `After` of its
  storage lists is over the state its destination names, so two such stores
  into one storage are two writes over one state, refused in either order. In
  a program, a write is no second write over a state where it reads what the
  write that made the state left, or a value ordered after that write, where
  its destination or an argument it writes names that state, where an effect
  listed before it in its `After` made it, or where that state holds it
  already: `sequence` puts it over that state, a chain, before any kernel is
  made. tinygrad chains a write to a state its kernel reads or writes, and
  refuses the others.
- **Reason:** (b): each carry of a rune loop (`Loop`) is stored first as
  `first = s.after(s.store init)`, passed as the argument the loop's call
  writes, and named after the loop as `s.after(loop)`: two `AFTER`s over `s`,
  which tinygrad refuses, in every program with a loop.
- **Pinned by:** the `Tolk.Schedule` suite: `create_linear_with_vars › two
  writes over one state` (overlapping runs refused in either order, a read
  beside another write, the message, the same writes listed in one `After`, a
  write over a state beside one it reads the result of, writes no `After`
  lists refused, a write no `After` lists over the state its destination
  names, a kernel graph refused), and `› the order of a sink's items changes
  no result`,
  which covers refused and computed programs; the program
  `write_over_written`; `Tolk.Launch › create_schedule › an After's stores › an After of
  a state and one of a view of it raise, in either listing`; the `Tolk.Launch`
  suite's `create_schedule › states › a whole state holds the sibling store
  its own store reads`, and the refusals beside it
  in the `Tolk.Schedule` suite's `create_linear_with_vars › two writes over
  one state`: `› a read of a whole state beside a sibling After is refused`,
  `› a value reading a join of sibling writes is refused`, `› a loop reading
  a join of sibling writes is refused`, `› a loop reading a sibling state's
  run is refused` and `› Afters over runs of a bitcast of one state are
  refused`; rune's suites, whose loops write over their carries' first
  states.

## D475. A value ordered after effects is the value

- **tinygrad:** `uop/spec.py` `spec_kernel_graph`, which refuses an `AFTER` of a
  value held by no storage;
  `test/runtime/test_schedule.py::TestSchedule::test_value_order_dependency_requires_storage`.
- **tolk:** `Prepare.sequence`, which replaces such an `After` by its value
  before `Rangeify.add_argument`, whose refusal a sequenced graph does not
  reach; `Ops.after`.
- **Differs:** an `After` whose first source is no storage nor a state of
  it names no state: it holds that value, and the effects it lists run where
  the states they name order them (D473), and an effect that reads the
  value runs after them, so it is no second write over a state they made
  (D474). `UOp.const(1).after(c[0].store(5))` is `1`, and the store runs.
- **Reason:** (e), as D473: `Ops.after` gives the program a meaning, and
  tinygrad refuses it. No raven consumer emits it.
- **Pinned by:** the `Tolk.Schedule` suite's `create_linear_with_vars › values
  ordered after effects › a constant ordered after a store is the constant,
  and the store runs`; the `Tolk.Launch` suite's `create_schedule › states › a
  value ordered after effects is the value` and `› a state over a view a loop
  moves, ordered after effects, is read each trip`.

## D476. A buffer only one loop's calls take lives within a trip

- **tinygrad:** `codegen/memory.py` `memory_plan_rewrite`, whose lifetimes
  count entries of the schedule, each a call: no loop holds calls. It would
  take a loop's sources after the first, its ranges, so storage used inside
  the loop would live only where it is used outside it.
- **tolk:** `Memory.entry`, `Memory.arguments` and `Memory.lives`.
- **Differs:** an `END` or `BACKEDGE` of loop ranges around calls takes the
  storage of each call it runs, and a back edge first its flag, which it
  reads before each trip. The calls of a loop take steps of their own, in
  the order of one trip. A buffer that only the calls of one loop take,
  as call-local storage of the loop's call is, lives from the first of them
  that takes it to the last, so buffers of one trip whose lives do not
  overlap share bytes, and the loop holds its trip's peak for its whole
  run. A buffer that calls inside and outside a loop take, and a back
  edge's flag, live for the whole loop. The plan relies on no trip reading
  such a buffer that an earlier trip left, a precondition of
  `Memory.memory_plan_rewrite` it does not check: rune passes a loop's
  carries, rows and results as the call's arguments, stored before the
  loop or read after it.
- **Reason:** (b): `Rune.scan`'s staged loop schedules calls inside a
  range, and the calls after it read what they leave. The lives within a
  trip are for rune's compiled scans whose step takes a gradient, as
  gradient accumulation over chunks of a batch does, and remats inside
  such steps. The gradient of 8 remat'd blocks per chunk, scanned over 2
  chunks of a batch of 256 (width 32, hidden 256, on the host), held
  2,441,344 bytes, the sum of a step's buffers, and holds 360,576.
- **Pinned by:** the Memory suite (`test/codegen/memory`): `memory_plan_rewrite
  › buffers only one loop's calls take share bytes within a trip`, `› a buffer
  a loop's calls and a later call take lives the whole loop`, `› a buffer of a
  nested loop shares bytes within the outer trip` and `› a back edge's flag
  lives the whole loop`, and `› places buffers largest first, each at the start
  of the smallest gap that holds it` and `› buffers whose lives meet share no
  byte` over drawn schedules, whose calls run in loops nested two deep; the
  Engine suite's (`test/engine/tolk_engine`) `link and run › a planned buffer a
  range writes is not placed over one it leaves` and `runs › a run holds its
  storage whole, no less than its buffers live at once`; rune's `rune remat ›
  in a loop's step › a step that takes a gradient holds a trip's storage`, and,
  for the precondition, rune's scan law `compiled › carries through nested
  loops, branches and scatters`, which compiles drawn loops against eager.

## D477. Buffers are placed largest first, each in the smallest gap that holds it

- **tinygrad:** `codegen/memory.py` (`memory_plan_rewrite`: a
  `TLSFAllocator` per lane allocates each buffer as its life starts and
  frees it as its life ends); `runtime/support/memory.py`
  (`TLSFAllocator`).
- **tolk:** `Memory.place` and `Memory.pack`; tolk has no TLSF allocator.
- **Differs:** a lane's buffers are placed largest first, ties in the
  order they first appear, each at the start of the smallest gap that
  holds it between the buffers already placed whose lives meet its, else
  past the last byte of those (Pisarchyk and Lee, 2020, §5.2, Greedy by
  Size for Offset Calculation). The lifetimes, rounding, lanes and arenas
  are tinygrad's (D41, D476). Placing each buffer as its life starts can
  leave a gap below a long-lived buffer too small for a later, larger one,
  and the arena then exceeds the bytes live at once. Placing costs `O(b²)`
  for `b` buffers of a lane.
- **Reason:** (b): rune's compiled gradients of remat'd blocks, with the
  order of D183. On the host, the gradient of a chain of 8 remat'd blocks
  takes 557,056 bytes live at once; the TLSF placed them in an arena of
  786,432, and this placement in 557,056 (589,936 bytes allocated against
  819,312, over the 655,360 that `rune remat › inside a jit › a chain's
  backward pass computes one block at a time` allows). Over the 31 recorded
  tinygrad schedules no arena is larger than tinygrad's. On random schedules it
  is no promise: of 1,000, greedy was larger than TLSF on 15, by up to 20.6%.
- **Pinned by:** the Memory suite (`test/codegen/memory`):
  `memory_plan_rewrite › buffers are placed largest first`, `› places
  buffers largest first, each at the start of the smallest gap that holds
  it` (exact offsets against a reading of the rule), `› buffers whose lives
  meet share no byte` and `› a recorded plan's arenas take no more bytes
  than tinygrad's` (a row per recorded schedule); rune's `rune remat › inside a
  jit › a chain's backward pass computes one block at a time`; the
  recorded plans whose places differ carry this entry in their `.tolk`.

## D478. An output that stores a stage whole holds it

- **tinygrad:** `codegen/rangeify.py` `stage_to_store`, which gives every stage
  storage of its own (`UOp.alloc`); `codegen/prepare.py`
  (`forward_call_outputs`, which makes an output the storage of a `STAGE` stored
  into it, and of no other value). tinygrad's own outputs never meet this, since
  `Tensor.export` of `tensor.py` makes every reader of a realized tensor read
  its storage; an assign of a value another reader stores apart copies it:
  `out.assign(c)` of a contraction `c` realized with `c.sum()` is 4 kernels, `c`
  realized with its sum 3.
- **tolk:** `Rangeify.store_copied`, through `Rangeify.copied_stage` and
  `Rangeify.only_output`.
- **Differs:** a stage that an item of the graph, `AFTER(b, STORE(b, s))`,
  stores whole into `b`, in the stage's order, at its type and device, is stored
  into `b` where `b` is storage that nothing else in the graph reads or writes,
  its state after the store included, that the stage's value does not read, and
  where another item reads the stage; the store, then a copy of `b` into itself,
  is dropped, and the item names the state the stage's store leaves in `b`. The
  other stores of the copy's loops (D163) stay. A stage the store alone reads,
  as a maximum of a broadcast sum is once the maximum folds to the sum, keeps
  its own storage: dropped with its only reader, its store would be lost. A
  stage stored narrower than its readers read it (`Ops.widens`) keeps its
  storage. Where tinygrad stores the stage apart and copies it into `b`, tolk
  writes `b` once. Where `b` is a part of an output of several disjoint writes
  (`Ops.after_disjoint`), which takes a state once, after them all, or where
  something else reads the output once stored, the stage keeps its storage and
  the kernel that computes it writes `b` beside it. tinygrad's own fix, every
  reader of a returned value reading its output, belongs to rune's lowering,
  where it would make a reader of a cheap value read the whole output and wait
  for the output's kernel; the rule acts only where rangeify stores the value
  anyway. A stage the graph holds before rangeify, `Ops.contiguous`'s, is one
  such stage.
- **Reason:** (d): rune hands tolk each output as such a store into fresh
  storage, and its readers read the value, so a returned value that another
  reader needs stored was copied whole into its output. On fudge's RTX 5000
  Ada, rune's `Cuda/logits-and-loss-2048x1024x8192` takes 2.06 ms copied and
  1.83 stored once. A value reduced across devices is stored in each device's
  part of the result and read by the others: copied, a gather along a cut axis
  ran two more kernels over two devices.
- **Pinned by:** the `Tolk.Schedule` suite's `create_linear_with_vars ›
  outputs that hold a stored value`; the Rangeify suite's `get_kernel_graph ›
  writes what its tensor graph writes › for a generated function`, whose
  programs return values along the way, its examples `[2], then sum 0,
  expand, max 0` and `[4; 4], then sum 1, return, x - sum 0`, and the
  hand-built programs that return a stage (`a product of a two-sum's stages …,
  one returned`, `a returned stage of one column read by another`, `row sums
  returned as a column and read twice`); rune's
  `Rune.jit on a GPU › a reduction another reads › returned too gives each
  value as compiled apart` and `Rune.jit over several devices › several devices
  › partials › a fold, scan, gather or scatter over a cut axis gives eager's
  bits in programs that do not grow`; the row above.

## D479. A reduce starved of threads groups past 2048 outputs

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  grouping: at most 2048 outputs, 240 on QCOM, whatever the reduce).
- **tolk:** `Heuristic.group`, `Heuristic.group_least` and
  `Renderer.t.stream_threads`.
- **Differs:** a GPU kernel that neither streams nor takes a core also
  groups its reduce past 2048 outputs where its outputs are fewer than
  `stream_threads` (32768 on sm_89 and the targets that take its constants,
  16384 on Metal), each of its reduces sums at least `group_least` values an
  output, and it is not a contraction (`Heuristic_common.contraction`, D89's). One
  thread an output then leaves the part short of threads, and each runs its
  reduce as one serial chain at a load's latency (Larsen and Henriksen, FHPC
  2017, §2 and §3.1). The group's 16 threads each sum a 16th, then combine 16
  partials, so `group_least` is `16 * 16`, 256: the measured crossover lay
  between 128 and 512 values at 16384 outputs, and 256 took no measured
  loss. A contraction keeps tinygrad's rule, since a group drops the upcasts
  that reuse its operands: a float32 product of 128 by 4096 by 128 took 0.40
  ms and 0.89 grouped. rune casts each operand before the product (D29,
  `Lower_reduce.sum`), so its products are seen; a product summed through a
  cast, `REDUCE(CAST(MUL))`, is not, and groups. The predicate also takes a
  product without reuse, a sum of squares or a row's dot product, which
  keeps the rule where the stream's layout refuses it. An extreme or an
  integer reduction keeps its bits; a float sum's order changes with the
  group's partials, fixed per target as D89's constants are.
- **Reason:** (d): the reductions of a prefill of 2049 to 32767 tokens on a
  GPU. On fudge's RTX 5000 Ada (nsys kernel medians of a call), the row's
  maximum that starts `Nx.logsumexp`, `Nx.softmax` and `Nx.rms_norm`: at
  4096 rows of 2880 a logsumexp call took 171.5 us and 29.0. rune's election
  of a `Set` scatter of rows, which kaun's `Cache_index.put` runs for each
  layer's keys and values, is one reduce of `k` comparisons a row, which
  replaces rune's two kernels of about `√k` parts: at 512 rows 3.13 to 1.98
  us (grouped by tinygrad's rule), 2048 11.61 to 7.30, 4096 29.8 to 21.8,
  8192 even, and a call with its stores 1.24-1.33x faster. Sums of 8192 rows of 32
  and of 16384 rows of 256 do not move. The rule costs where the group gives
  up the reuse rune's parts kept by an upcast: elections of 16384 and 24576
  rows take 1.40 and 1.88 times as long a call, and an election at `p > 1`
  indices whose `p k` reaches `stream_threads`, no longer grouped, up to 3.5
  times (`p = 2`, `k = 16384`); no library caller elects at `p > 1`. A split
  decided where the renderer is known would close both. AMD and Metal take
  the rule untimed.
- **Pinned by:** the Heuristic suite's `past 2048 outputs` cases:
  `sum_rows_long_{metal,cuda,amd}`, `sum_rows_16384_{cuda,amd}` and
  `sum_rows_eight_{metal,cuda,amd}` (whose ranges together count past a
  machine integer) group; `sum_rows_short_{metal,cuda,amd}`,
  `sum_rows_240_{metal,cuda,amd}`, `sum_rows_pair_{metal,cuda,amd}`,
  `sum_rows_16384_metal` and `matmul_long_{cuda,amd}` do not; rune's
  `Rune.jit on a GPU › scatters › a Set scatter of rows compiles to eager's
  bits` (an election of 4096 rows); rune's bench rows
  `Cuda/scatter-4096-rows-into-donated-bf16-8192x512`,
  `Cuda/scatter-16384-rows-into-donated-bf16-32768x512` and
  `Cuda/logsumexp-float32-4096x2880` (baselines to record).

## D480. A float sum adds at most 256 terms into one running sum

- **tinygrad:** `codegen/__init__.py` (`lower_reduce`), which gives each
  reduce one register accumulator over all of its ranges, however many
  terms they take.
- **tolk:** `Chains.nest`, which `Codegen.full_rewrite_to_sink`
  applies after the expander, before `pm_reduce_local`; `Chains.split` and
  `Chains.nested`, which give a host's panels its blocks (D348); `Chains.chain`,
  `Chains.held`, `Chains.cut` and `Chains.divisor`, whose blocks staging
  keeps (D262, D497).
- **Differs:** a float `Add` reduce whose ranges, its unrolled lanes and a
  tensor core's products counted, take more than 256 terms a thread
  becomes an inner reduce over its innermost ranges, at most 256 terms from
  `+0`, inside an outer one over the rest, which adds the inner sums in
  order. A range that does not fit splits at its greatest divisor that
  fills at least half the room left, else at the room, the last block
  taking the trips left (`4096` trips of 4 lanes are 64 blocks of 64;
  `16381` trips are 64 blocks of 256, the last of 253). On the host the
  block's loop is bounded by its own trips, `where (o < ⌊n / d⌋, d, n mod
  d)`, so that every block runs the body of a full one. On a GPU it runs
  `d` trips, those past the range gated off, every index over the range,
  read or written, in any memory, as well as their terms, so that none
  reaches past its buffer. Every reduce
  over one range splits it alike, at the least room any of them leaves, so
  siblings keep one loop. A reduce whose lanes leave no room, past 128,
  nests with no range inside: each trip's lanes sum from `+0`, in blocks of
  256, and the outer reduce adds them. A long sum in the terms of another nests
  as well. A range a uniform gate bounds, `where (c, n, 0)` (D305), splits at its `n` trips, its blocks' loop
  bounded by `where (c, ⌈n / d⌉, 0)`, and a sum over it ends that loop and
  its block's, not the ranges the gate reads. Two kinds of sum keep one
  running sum, and their bounds are a single chain's: a sum over a range
  whose trip count no constant or gate's selection of constants states, as
  a count read from memory, and, on a renderer with local threads, any sum
  whose accumulators pass 320 bytes a thread, float32 past 80 and float64
  past 40, a staged tensor core's tile among them, since a second set would
  spill the thread's registers (on CUDA the staged tile's 128 float32
  accumulators take 228 registers alone, and nested 255 with 560 bytes of
  spills). The kernel's name, which its optimisations give, does not
  change.
- **Reason:** (e) and (b): nx's kernel contract bounds a float sum of `n`
  terms by `γ(β(n)) Σ|x|`, `β(n) = ⌈5 min(n, 256) / 4⌉ + ⌈n / 128⌉`, on
  every library (`Nx_kernel`'s error bounds), and one running sum exceeds
  it past 324 terms. The (b) consumer is outside this repository: tessera's
  `validate --training` derives its margins from that bound, and its float32
  weight gradients over 16384 rows sat at 0.975 of the old one. A bfloat16
  product of 1760 × 440 × 16384 on CUDA
  goes from a relative error of 2.37e-5 against float64 to 2.86e-7.
  The host's short last block is (d), to re-measure on fudge: gated, each
  lane is loaded alone under a selection, and a float32 product of
  256 x 300 x 512 took 18.9 ms on mochi against 0.70. A GPU keeps the gate,
  since a bound of its own took up to 1.4 times as long for float32 sums of
  one output a thread.
  The host's times are of Clang's code: to re-measure in `X86`'s.
- **Pinned by:** rune's `rune jit › Numerics › a long sum holds the blocked
  bound` and `› a weight gradient holds the blocked bound`, which fail with
  one running sum (terms that lose half an ulp each in it), and `Rune.jit on
  a GPU › a long sum and a weight gradient hold the blocked bound`; the
  `codegen` suite's `recorded kernels › every long float sum is in blocks of 256
  terms`, over every kernel it lowers, and its `› two sums, one in the terms of
  the other`; its `› every access of memory is gated
  or within its buffer › a sum whose last block is short, reading`, over a
  parameter, a tile held in shared memory on sm_89 and a panel in registers;
  its `multiply-adds › an output of a product has the same bits in any tile of
  outputs that fills a register` and `› an output of a product has the same bits
  in any tile of outputs › *`, and its `› a sum of products adds its terms in the
  order stated › *`, over any length; its `reduces under a
  uniform gate › a sum of 2880 terms a row runs in blocks, the gate bounding
  their loop`, `› a sum of 2900 terms, its last block short, reads within its
  buffers` and `› on the host` and `› on CUDA, equal the reference for any
  counts` (blocks that do not divide the trips, under the gate); the Stage
  suite's `operands › gathered rows › a staged core's padded trips read no
  global memory`, over a staged core's copies; the `codegen` goldens
  `readout_*`, whose `.tolk` hold the blocked loops;
  rune's bench row `Jit/matmul-f32-256x300x512`.

## D481. A stage the buffer limit kept is inlined into readers stored as they are

- **tinygrad:** `codegen/rangeify.py` `count_buffers`, which keeps a stage whose
  value reads more than three buffers, whoever reads it, once its producers are
  decided.
- **tolk:** `Fusion.reads_many`, with `Fusion.stored_readers`
  (whether every read of a stage is computed in a value stored as it is), and
  the `cover` of a `Fusion.share`, summed by `Fusion.cover`.
- **Differs:** a `Removable` stage whose value reads more than three buffers is
  inlined, the other tests of `stays_stored` applying, when every read of it is
  computed in a value stored as it is (a store, the sink, a stage kept `Whole`)
  and its reads compute each of its elements at most once in all. A read's cover
  is the unfloored count `Fusion.share` computes, the elements its index runs
  over by the stage's, `0.5` for a read of half of them, and infinite where a
  reduction runs the read. Inlined there, the value loads no buffer more often
  than storing it does, and no decision is left that its buffers could change: a
  reader that is a stage still to decide could be pushed past the limit by them
  and stored in its place, once for each reader, as `Nx_wide.sum`'s chunks would
  be. A `Broadcast` stage stays kept, since it is computed again along the
  ranges its index does not count, and the limit is the only bound on that (a
  4-buffer value broadcast along 4096 rows took 11.3 ms on the host inlined,
  0.64 stored); so does a value read in a reduction, which would move its work
  into the reduction (a sum of two halves of a 4-buffer value over 4096 rows of
  64 took 20.4 us on CUDA inlined, 13.4 stored). The decision stays in
  tinygrad's order.
- **Reason:** (d), to re-measure on fudge. gpt-oss-20b's prefill MoE block
  on CUDA stored gate_up's bias add, `Y[slot[r]] + bias[ids[r]]`, as a
  scatter of its own; inlined into its store, the block takes one kernel
  fewer and its bits are equal. The former `GptOss/experts-at-prefill-512`
  (random weights) went from 1.80 to 1.71 ms, its allocated words unchanged; no
  bench row times the block now. AMD and Metal take the rule unmeasured.
- **Pinned by:** the Rangeify suite's `get_kernel_graph › the storages an
  inlined stage reads` (a value of four storages a store reads in halves is one
  kernel, and one a materialisation reads in halves is computed there; one that
  stages read, one a reduction reads in halves and one read where it is
  broadcast stay stored).

## D482. CUDA merges byte loads and stores into words

- **tinygrad:** `codegen/late/coalesce.py` (`memory_coalescing`, which on a
  GPU merges `float`, `half`, `int`, `uint` and the 8-bit floats into
  vectors of 4 and 2 and leaves bytes scalar); `renderer/cstyle.py`
  (`CUDARenderer`, which writes a vector of bytes as a struct of `unsigned
  char` members).
- **tolk:** `Coalesce.memory_coalescing`, through `Renderer.t.byte_words`;
  CUDA's language in `Cstyle` (`word`, `render_dtype`, `render_index`, the
  `Stack` rule, `cuda_kernel`'s vector definitions).
- **Differs:** where the renderer writes bytes as words, CUDA's and so
  NV's, adjacent `uint8` loads and stores merge into accesses of 4 and 2
  under the alignment rule of the other merges. A vector of 2 or 4 `uint8`
  is an `unsigned short` or a `uint`: lane `i` is read as `(unsigned
  char)(w >> 8i)`, and a vector is built as an or of its lanes shifted by
  `8i`. An emulated 8-bit float's vectors of 2 and 4 bytes are words too.
  Loads of `int8` stay apart; the host keeps D187, and Metal and HIP merge
  no bytes.
- **Reason:** (d). A merged vector of bytes, in CUDA's struct form, needs a
  guard against LLVM's load combine, which folds an or of bytes in
  descending addresses, read from vector loads, into one load at the
  address of the first byte's vector, wrong where that byte is not its
  vector's first: upstream NVPTX and AMDGPU fold the struct form so, and
  NVRTC 13.4 does not, a compiler's behaviour. A word leaves no vector of
  bytes to fold, so it needs no guard. With rune's MXFP4 decode in
  `bfloat16` (D483), an MXFP4 core's lane reads its codes two bytes at a
  time; loaded byte by byte, gpt-oss-20b's prefill at 512 tokens on fudge's
  RTX 5000 Ada took 49.9 ms against 48.3. TESSERA's distillation step
  draws its dropout masks as bytes, four a thread over rows of 440: stored
  byte by byte its two draws of eight masks took 15.3 and 10.1 ms a step,
  as words 4.9 and 3.2. Metal and HIP keep bytes apart, unmeasured.
- **Pinned by:** the Codegen suite's `byte assemblies on CUDA › an int32
  assembled from bytes in descending addresses is exact` (on the machine's
  first CUDA GPU) and `› writes a thread's four bytes as a word read by
  shifts`; its `words of bytes on CUDA ›` `bytes copied from any start,
  stride and phase keep their values`, `› bytes stored at any phase keep
  their values`, `› a gated word of bytes is stored where the gate holds`,
  `› words of bytes read in descending addresses keep their values`, `› a
  gated word reads its bytes where the gate holds, zeros elsewhere`, `› an
  emulated float's selected lanes, stored as a word, keep each code` and the
  sources they write; the Coalesce suite's `lengths › on a GPU that writes
  bytes as words, eight consecutive` (byte loads, byte stores) and `› on a
  GPU that writes bytes as words, int8 loads stay apart`; gpt-oss's
  `prefill/512` row, and kaun's decode bench rows
  `Quant/cuda/mxfp4-product-of-16384-1-bfloat16-tokens` and `-512-`,
  their fudge baselines pending the scheduled re-record.

## D483. A renderer states whether its multiplies keep subnormals at full rate

- **tinygrad:** `renderer/__init__.py` (`Renderer`, which states no fact
  of subnormals).
- **tolk:** `Renderer.t.full_rate_subnormals`, true in `Cstyle.cuda`'s
  renderer (CUDA and NV), false elsewhere.
- **Differs:** the renderer states whether a float multiply takes a
  subnormal operand unflushed and as fast as a normal one. tolk reads it
  nowhere; rune's lowering builds an MXFP4 code's `bfloat16` through one
  (`Lower_reduce.e2m1_bfloat16`) only where it holds.
- **Reason:** (d), for rune's `Lower_reduce.entered`. On fudge's RTX 5000
  Ada the decode through the subnormal took gpt-oss-20b's MXFP4 gate and up
  product at 512 tokens from 919 to 831 us, where a decode free of
  subnormal operands took 888: two thirds of the gain lost, for one formula
  on every target. The model's prefill took 49.9 ms at 512 tokens against
  54.1 and 26.6 at 12 against 29.6. It is false for the host, where x86
  multiplies a subnormal through a microcode assist: the same decode made a
  routed product of 64 bfloat16 tokens on 8 experts of 512 by 512 take 5.0
  ms against 3.0; for Metal,
  whose specification lets arithmetic flush subnormal operands to zero (MSL
  4.1 §8.1, read, not run); and for AMD, unmeasured.
- **Pinned by:** rune's `Jit_gpu › products › an MXFP4 product of bfloat16
  rows decodes each code at each scale exactly` and its host twin in
  `Jit › classes`, for the values; for the speed, gpt-oss's `prefill/512` row on
  CUDA and kaun's decode bench row
  `Quant/host/routed-product-of-8-experts-of-512-64-bfloat16-tokens` on the
  host, their fudge baselines pending the scheduled re-record.

## D484. A renderer states the most threads a workgroup holds

- **tinygrad:** `renderer/__init__.py` (`Renderer.local_max`, a bound on
  each axis, and no bound on a workgroup's threads over all of them).
- **tolk:** `Renderer.t.local_threads_max`: 1024 in `Cstyle.cuda`'s
  renderer (CUDA and NV) and `Cstyle.hip`'s, 1024 in `Cstyle.metal`'s but
  512 on Apple2 and Apple3, 1 in `Cstyle.clang`'s; read by
  `Heuristic`'s columns layout (D89) and by
  `Postrange.Scheduler.apply_opt` (D488).
- **Differs:** the renderer states a workgroup's thread bound, which CUDA
  ("Maximum number of threads per block"), HIP (its hardware features) and
  Metal (its feature set tables, "Maximum threads per threadgroup") state
  apart from each axis's. The columns layout takes it in place of the 1024
  it held as the square of a SIMD group's 32 threads; `apply_opt` refuses
  a local split or pad past it, so no search candidate passes it. On CUDA,
  RDNA, Mac2 and Apple's GPUs from family 4 it is the 1024 both held
  before, so their kernels are unchanged; on Apple2 and Apple3 the columns
  layout's workgroup is 512 where it was 1024.
- **Reason:** (b), for rune's `Lower_index.workgroup`, which sizes a
  scatter's workgroup by the renderer: reading the x axis's `local_max`,
  unbounded on HIP and Metal, it built workgroups of more than 1024 threads
  there from 2^19 updates, past what either launches. The columns
  layout reads it as D89 states, where a CDNA wave of 64 threads, squared,
  would make workgroups of 4096.
- **Pinned by:** the Heuristic suite's `streaming › a product's workgroups
  hold at most a block's threads on every GPU`, gfx942 included; the Cstyle
  suite's `a renderer states its SIMD group's threads and a workgroup's
  most`; the Search suite's `get_kernel_actions › a candidate's workgroup
  holds at most its renderer's threads`; rune's
  `Lower_index › workgroups › a scatter's
  workgroups hold at most a block's threads on every GPU`. AMD and Metal are
  unrun.

## D485. Kernels whose sources differ in their names and comments alone take one binary

- **tinygrad:** `renderer/cstyle.py` (`CStyleLanguage._render`, which names the
  kernel's function after the sink's `function_name` and each parameter after
  its slot and shape, `data<slot>_<shape>`, and `base_rewrite`'s `SPECIAL` rule,
  which writes a hardware index's size in a comment, `/* 64 */`);
  `renderer/__init__.py` (`Compiler.compile_cached`, a binary kept under its
  source); `runtime/ops_cuda.py` and `engine/realize.py` (`get_runtime`), which
  find the kernel in its binary by `function_name`.
- **tolk:** `Compiled_text.v`, `Compiled_text.trades` and
  `Compiled_text.without_display`, `Renderer.symbol`,
  `Cstyle.param_name`; `Tolk_engine.launch`, which runs
  `Renderer.symbol` and labels the launch with the kernel's name
  (`Rig_program.Launch`'s `label`, `Rig.Submission.launch ~label`).
- **Differs:** the text compiled is the program's source, read as C's and
  C++'s tokens (comments, string, character and raw string literals,
  numbers with digit separators), without its comments and with the
  kernel's name and `Renderer.symbol` traded wherever either is an
  identifier, so every binary names its kernel `Renderer.symbol`. A source
  holding a line splice or `??`, which no renderer writes, keeps its
  comments and shares no binary. Each parameter's name and `tolk_argN`, `N`
  its slot (`data0_4096` and `tolk_arg0`), trade places the same way,
  unless the kernel's name is one of these names, when the parameters keep
  theirs. Two
  kernels whose sources differ in those alone, as an operation's kernels
  over two extents of a split host loop do (`E_4096_4`
  and `E_12288_4` on the host), or GPU kernels whose opts agree over two
  extents (the launch sizes in comments) or over buffers of two sizes (the
  parameters' names), compile to one binary, kept once in the compiler's
  table, and a link loads it once; each launch passes its own sizes and
  bounds, as before. The program keeps the renderer's source, with the
  kernel's and parameters' names and the comments, and profiles name a
  launch's work after its kernel.
- **Reason:** (d), to re-measure on a quiet fudge: tessera's distillation
  step (nano, 64 pixels, `--device cpu-jit`, cold) makes 222 programs whose
  binaries fall from 217 to 160, its process 24.6 s to 22.5 s, its loss
  unchanged. The parameters' trade reaches GPU kernels alone, a host
  kernel taking its arguments as bytes, and is unmeasured.
- **Pinned by:** the `Codegen` suite's `kernels of one source take one
  binary` (every test); the bench row is owed.

## D486. A workgroup's first thread index runs along its innermost local axis

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`'
  local splits: outside its QCOM branch, the ranked splits applied in
  ascending axis order, `sorted(to_local[:3], key=lambda x:
  k.rngs.index(x[0]))`); `codegen/opt/postrange.py`
  (`shift_to`, a new range numbered after every existing one);
  `codegen/gpudims.py` `group_gpudims` (local ranges sorted by number, the
  first index 0).
- **tolk:** `Heuristic.locals`.
- **Differs:** the splits that `locals`
  ranks are applied from the innermost axis out, so the split of the latest
  axis is numbered first and becomes `lidx0`, the first hardware thread
  index, as tinygrad's QCOM branch already does. Which axes take threads,
  and how many, is tinygrad's. A kernel's innermost axis is its output's
  unit stride, and a SIMD group holds consecutive values of the first
  thread index (CUDA C++ Programming Guide §2.3.2 and §3.2.2.2; HIP's
  "Hierarchical thread model": that x is the fastest index is read, which
  threads a wavefront holds is unread; Metal's order unread), so its lanes store and load consecutive elements,
  where in ascending order a two-axis map gave `lidx0` to the rows:
  `Nx.rms_norm`'s scaled map over 512 rows of 2880 bfloat16
  (`E_16_60_8_16_3_4`) spread a warp's 2-byte loads over 8 rows. Kernels
  that group, stream or take a tensor core keep their threads (D357, D89); a contraction
  takes the order as a map does, blocked or not: blocked in workgroups of
  128 threads (D212), rows on `lidx0` ran 2048 cubed and 4096 by 512 by
  4096 1.7 to 1.8 times as long.
- **Reason:** (d): gpt-oss-20b's norms and any map over rows of a wide
  output on CUDA. On fudge's RTX 5000 Ada, with bits equal, rune's
  `Cuda/rms-norm-bfloat16-512x2880` takes 28.6 to 18.7 us.
- **Pinned by:** the Codegen suite's `consecutive lid.x threads of a map
  over two local axes store one run after another` (every recorded GPU map
  whose workgroup spans two axes, on Metal, CUDA and HIP) and its table of
  plans (`plans.tolk`); the rows of the Heuristic suite's `cases.tolk` that
  name this entry; rune's `Cuda/rms-norm-bfloat16-512x2880` and
  `Cuda/attention/jit-grad-bf16-2048x40x1024-full` rows and gpt-oss's
  `prefill/512` row on CUDA, their baselines pending the scheduled
  re-record. AMD and Metal are untimed.

## D487. A group takes a SIMD group's threads along a long reduce

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (a
  group of 16).
- **tolk:** `Heuristic.group`.
- **Differs:** a group takes 16 threads along its reduce, doubled up to
  `Renderer.t.simd_threads` while the mean length of the kernel's reduces,
  each over the axes it closes, exceeds `2t²`; beside an output axis split
  across it keeps 16. Of each class of axes, unit-stride first (D357), the
  widest width that splits or pads one (D467) is taken. tinygrad's group is
  16 on every target.
- **Reason:** (d): a thread adds `n/t` terms and then `t` partials, and
  within a SIMD group a wider group costs no issue slot, so `2t` pays past
  `n = 2t²`. BEAM reaches the width's loads and cost in two local splits,
  `(16, LOCAL)` then `(2, LOCAL)` or `(4, LOCAL)`, but BEAM is not tolk's
  default, as it is not tinygrad's. On fudge's RTX 5000 Ada, rune's
  `Cuda/top-k-64-of-1x4096` takes 320-321 us to 218.
- **Pinned by:** the Heuristic suite's rows `sum`, `sum_prime`,
  `sum_strided_prime`, `sum_rows_eight`, `sum_rows_long`, `max_vocab`,
  `vecmat_1000` (CUDA, AMD, Metal), and
  `sum_cols_prime`, which keeps 16 beside an across split; stages'
  `sum_all_{cuda,hip,metal}`; the Heuristic suite's `a lone group takes the
  widest power of two threads from 16 up to its SIMD group whose square is
  less than twice its reduces' mean length`; rune's
  `Cuda/top-k-64-of-1x4096` and
  `Cuda/scatter-16384-rows-into-donated-bf16-32768x512`. AMD and Metal are
  unrun.

## D488. A local split or pad keeps a workgroup's threads and a sum's partials

- **tinygrad:** `codegen/opt/postrange.py` `Scheduler.apply_opt` (a split
  checks shared memory only, a pad nothing of a local axis);
  `codegen/opt/search.py` `get_kernel_actions` (`BEAM_LOCAL_MAX`).
- **tolk:** `Postrange.Scheduler.apply_opt`; `Search.get_kernel_actions`.
- **Differs:** a local split, a pad of a local axis or a tensor core is
  refused where the workgroup would pass `Renderer.t.local_threads_max`
  threads, and a local split or a pad of a local axis where a group would
  add more than `Chains.chain` threads' partials of a float sum, its
  siblings' included; a pad of a local axis checks the workgroup's shared
  memory as a split does. A hand-given opt raises at `Postrange.apply_opts`.
  tinygrad applies them all: its runtimes refuse a launch past the threads,
  and a group past 256 partials sums them in one running sum.
  `get_kernel_actions` bounds a candidate's threads by the renderer's too,
  where tinygrad's bound is `BEAM_LOCAL_MAX`.
- **Reason:** (b) and (e): `Search.get_kernel_actions`, whose candidates
  must launch on the target (D484), so on Apple2 and Apple3 at most 512
  threads; and `Nx_kernel`'s error bound, which a running sum past 256
  terms breaks.
- **Pinned by:** postrange's `ten_sums_group`,
  `ten_shared_sums_group_unfit` and
  `local_whole_axis_beyond_host_integers` (`cases.tolk`, refused); the
  Postrange suite's `workgroups › apply_opt keeps a workgroup's threads
  within its target's and a group's float sum within 256 partials, a pad's
  included` on sm_89, gfx90a and Apple2, a tensor core beside 32 and 64
  local threads on sm_89 and gfx90a; the Search suite's `get_kernel_actions ›
  every kernel reached through candidates holds its renderer's threads and 256
  partials a float sum`.

## D489. A search lowers each candidate as the compile lowers its chosen kernel

- **tinygrad:** `codegen/opt/search.py` `_try_compile` (compiles
  `get_optimized_ast`'s kernel through `to_program`, whose
  `full_rewrite_to_sink`, of `codegen/__init__.py`, runs with `optimize=False`,
  which skips only `codegen/opt/postrange.py`'s `apply_opts` and the passes
  before it) and `_time_program` (`get_test_global_size` on every program's
  global size).
- **tolk:** `Search.try_compile` (`Codegen.linearize ~optimize:true`);
  `Codegen.blocked_sums`, where a kernel that is `optimized` skips the
  simplification before the opts and `Postrange.apply_opts`; `Search.test_size`.
- **Differs:** a candidate is lowered as the kernel the compile optimises is
  lowered after `Postrange.apply_opts`, so D262's staging, D348's panels and
  D80's blocks apply to it, and the binary timed for a kernel's
  optimisations is the binary that runs with them. A host program in blocks
  is timed over its whole loop: its blocks are no workgroups, and its launch
  runs every iteration whatever its first global size.
- **Reason:** (d), with D80, D262 and D348, whose passes change a program
  after the opts: a search that timed its candidates without them chose among
  other programs than those it ships. Searched unstaged, the stream kernel
  `key-projection-64` ran 32.7 us against the heuristic's 13.3 us. No bench
  row runs a search; the law below pins the rule.
- **Pinned by:** `Tolk.Search › beam_search compiles › times the program
  each candidate compiles to, and returns it` (the host's blocks and decoded
  panels, staged tensor cores on Metal, CUDA and HIP) and `› beam_search
  measures on fewer workgroups › measures a host program's blocks over its
  whole loop`; `searches.golden`'s host rows, which count a
  host program's workgroups without its blocks.

## D491. A tensor core pads its extents by default, within a bound on the work

- **tinygrad:** `helpers.py` (`TC_OPT`, default `0`), `codegen/opt/heuristic.py`
  (`hand_coded_optimizations`: the core at `TC_OPT`'s level, `2` only in a
  search), `codegen/opt/postrange.py` (`_apply_tc_opt`: an axis the core's
  dims do not divide is padded only at level 2).
- **tolk:** `Heuristic.tensor_cores`, `Heuristic.core_waste`,
  `Heuristic.core_takes`, `Heuristic.core_fits`, `Heuristic.core_rows`,
  `Heuristic.staged_tile`, `Stage.tile`.
- **Differs:** the heuristic tries every
  candidate axis's core at level 0 before any at level 2, and
  records the level that applied, so a kernel some axis's core divides takes
  the core tinygrad's default takes, on the same axis. A padded core is taken
  only where its padded extents hold at most 6/5 of the work of the kernel's
  own (`core_waste`), and `core_fits` and `core_rows`, which rune asks for
  the form of a contraction, read the same bound, leaving out the pad that
  D230 leaves out of a decoded factor's, in place of divisibility. An extent
  the kernel holds as a range of one trip is no axis, and a core that would
  pad it is refused, where tinygrad's lookup of the axis raises. A staged core
  pads N and M alike, each to a multiple of its whole warp tile's upcast where
  neither that upcast nor its half divides it (`Stage.tile`, D262), on a
  padded or an unpadded core, beside the bound and each within PADTO's 4x; M
  only where no operand reads its rows in runs: rows in runs already have a
  plan, a warp's tiles falling to what a run holds, and a pad would gate the
  routed operand by rows its tile does not hold. A core that pads tries the
  product's first factor as its A, along M, first, so a pad of N alone could
  stage a product in one order of its factors and leave it on the core's own
  tile in the other. The pads are tried on a copy of the kernel before any
  applies: one refused, or on no axis of the kernel, leaves the core unstaged
  and no axis padded. Padding computes the padded steps' products of zeros:
  values stay within `Nx.contract`'s bound, and a kernel's bits move
  only where it pads.
- **Reason:** (d). On fudge's RTX 5000 Ada, against main on PROJ-2's staged
  plans, three interleaved rounds, each case on an empty GPU, minimum over
  rounds of the minimum of 10 calls: tessera's distillation step, bfloat16
  products from float32 parameters over 68608 rows a scan trip, ms, the 440
  by 440 weight gradient 25.57 to 2.26, the 1792 by 440 one 16.71 to 3.65,
  the 440-wide input gradient 3.29 to 1.07, the feed-forward products 10.68
  to 4.61 and 4.83 to 3.04. gpt-oss-20b's projections (L2 evicted, sums of
  kernel medians over 8 calls, us): q at 127 tokens 2070 to 56, at 100 1145
  to 115, at 68 480 to 103, at 40, 56, 72, 88, 104 and 120 tokens 0.27-0.58
  of main, k at 72 and 120 41.5 to 15.6 and 49.7 to 16.0, the attention
  block at 127 tokens 8236 to 290; at 128 tokens, which no core pads, the
  same kernels and bits. The default's backward of attention at a head of
  129, bfloat16, 0.61-0.89 of main's time. The bound is chosen, not
  fitted: products of 65536 rows by K by 512, bound by their float32
  output, took 0.32 and 0.88 of main's time at K = 440 and 136 and
  0.97-0.98 at K = 72 and 40 (1.11 and 1.2 times the work), while q at 100
  and 68 tokens, padded 1.12 and 1.18 times, gain 10x and 4.7x and a head
  of 129 (1.12) 1.1-1.6x; a padded core can lose by its
  own shape, K = 72 padded with an exp epilogue 1.23-1.29 times main's SIMT
  kernel, as main's core runs at K = 80 (TODO). The staged pad of N:
  products of 65536 rows by 512 by N took 0.28-0.83 of main's at N = 440,
  136, 72, 24 and 20 (tiles of 448, 192, 128 and 64 columns), and 0.99 at
  40; the 440 by 440 weight gradient, a split sum, takes about 2.27 ms
  staged against 1.78 with staging off (1.28x), both about 11 times
  faster than main. The staged pad of M: TESSERA's q, k and v weight
  gradients, the attention's cotangent through the split into 4 heads of
  110 by the layer's input, which rune multiplies cotangent first so that
  the heads lie along M (7 tiles of 16), took 1074 and 761 us at 23040 and
  34816 tokens on the core's own tile in workgroups of one warp, and take
  310 and 374 padded to 128 rows a head, where the same products with
  their factors swapped take 309 and 364; distil-step/medium went from
  1.064 s (1.064-1.066) to 0.952 (0.951-0.952), against 0.994 with rune's
  factors in the other order. It moves 58 of the census's 1490 renders on
  five targets, each padding M from 68 rows or more, by at most 1.88 times
  (68 to 128 rows). No product of 16 rows or fewer pads M: the 4x refuses
  one tile, and two of Metal's 8 rows, and two of CUDA's and AMD's 16 need
  none. The gpt-oss-20b q projections above, bfloat16 [tokens; 2880] by
  [4096; 2880], now pad M (medians of 15 calls): 44, 68 and 100 tokens take
  23.6, 30.7 and 30.7 us against 81.8, 106.3 and 117.6 on the core's own
  tile, beside 32.8 at 128 tokens, which pads nothing. A stream the staged
  tile now sends to a core of two stages, 48 rows by 4096 by 20, takes
  16.4 us against 16.3 streamed. AMD and Metal take the default unmeasured.
- **Pinned by:** the Heuristic suite's `tensor cores › a core pads what its
  tile does not divide, within a bound`, `core_fits › names the contractions a
  core takes`, `core_fits › reads the core settings`, `core_rows › names the
  fewest rows a core takes`, the cases `heads_projection_metal`,
  `heads_projection_biased_metal` and
  `matmul_half_ragged_{metal,cuda,amd}_tc_opt_2` (refused past the bound),
  the Heuristic suite's `a core of one tile of N is optimised without a pad
  of N` and `a product's workgroups hold at most a block's threads on every
  GPU` (a row of one trip), the Codegen suite's `conv_big_metal`, the
  Setting suite's defaults, the Stage suite's `sources › a float16 product
  whose core pads M and K`, its value law (`an axis the core pads`, `N
  padded to the staged tile`, `M padded to the staged tile`), its barriers
  law's HIP case of N one tile, its `a staged core's workgroups, threads
  and trips` at 110 by 440 and at 440 by 110 (M padded as N is, the same
  tile for a product and its transpose) and at 16 by 440 (M's pad on no
  axis, N left unpadded), its `a staged warp holds a block's rows of one
  matrix` at 49 blocks of 48 rows (rows in runs take no pad), and rune's
  `Jit_gpu › products › a sum a tensor core pads computes the bits of its
  operands with zeros appended` and `› a product whose N is one tile of
  the core, or whose M and N the staged tile pads, gives eager's bits`.

## D492. A kernel declares the type of every parameter it names

- **tinygrad:** `renderer/cstyle.py` (`uops_to_dtypes`, which lists the
  types of a kernel's values and leaves out its buffers' pointers, and
  `CUDARenderer.render_kernel` and `HIPRenderer.render_kernel`, which
  include `cuda_fp16.h`, `cuda_bf16.h` and `cuda_fp8.h`, or define `half`
  and the 8-bit floats, from that list).
- **tolk:** `Cstyle.uops_to_dtypes`, which `cuda_kernel` and `hip_kernel`
  read.
- **Differs:** the types a CUDA or HIP kernel declares are its values' and
  each parameter's and buffer's element type, as one lane, whether or not
  the kernel reads or writes it. tinygrad writes a type it never declared
  for a parameter that a kernel only hands to a function it calls, or
  whose store no thread reaches (D577). A kernel whose parameters' types
  are among its values' writes tinygrad's source.
- **Reason:** (e). NVRTC rejects a signature whose `nv_bfloat16*` it has no
  declaration of (`attribute "__global__" does not apply here`).
- **Pinned by:** the Cstyle suite's `render › declares the type of a
  parameter the kernel never reads or writes` (CUDA's 16-bit and 8-bit
  floats, HIP's `half`) and `› a CUDA kernel with a parameter it never reads
  or writes compiles` (NVRTC, where the machine has it).

## D493. A partial form's trip takes its block whole

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`: a
  core only for one reduce axis at `TC_OPT` 0; on the path without a core,
  a last reduce of at most 32 values unrolled whole and the loop around it
  kept).
- **tolk:** `Heuristic.tensor_cores` (`partial_trip`),
  `Heuristic_host.unroll_whole`.
- **Differs:** an unstaged core whose operand is decoded and whose sum runs
  another reduce axis beside its `K`, as a Q8_0 matrix's blocks, unrolls
  `K` whole where it holds at most 32 values, as a last unrollable axis.
- **Reason:** (d). Each trip of the blocks waits on its own loads: on
  fudge's RTX 5000 Ada, gpt-oss-20b's Q8_0 prefill takes 18.5 ms a step at
  64 tokens where it took 20.3, and 46.3 at 512 where it took 49.8.
- **Pinned by:** the Heuristic suite's `tensor cores › a partial form's trip
  takes its block whole` (sm_89, sm_80, gfx1100, Apple9), the cases
  `q8_0_partial_{cuda,amd,metal}` (`q8_0_partial_*.tolk`, `cases.tolk`),
  the tensor core floor's stated splits, tolk's bench row
  `stream/q8_0-core-64` and kaun's gpt-oss row `prefill 512, Q8_0`.

## D494. A 64-bit integer cast to float32 on the host rounds once

- **tinygrad:** `renderer/cstyle.py` `ClangRenderer.extra_matcher`, which
  leaves the cast to C: `(float)x`.
- **tolk:** `Cstyle.clang_extra_matcher`, through `Decomp_dtype.narrow` at
  `Float64`.
- **Differs:** a cast of an `Int64` or `Uint64` whose bounds pass `2^53` to
  `Float32` converts to a double rounded to odd, then to float32. Within
  `2^53` the cast stays C's.
- **Reason:** (e). LLVM IR's `sitofp` and `uitofp` round once: "If the
  value cannot be exactly represented, it is rounded using the default
  rounding mode" (LLVM Language Reference, `sitofp .. to` and `uitofp ..
  to` Instructions, Semantics), and the default environment assumes "the
  round-to-nearest rounding mode" (Floating-Point Environment). LLVM's
  vectorizers pack the scalar casts of an upcast kernel, and the AArch64
  backends of Apple clang 17 and of LLVM 18 and 19 miscompile the packed
  conversion: doubles rounded to nearest, then narrowed, two roundings.
  `2^53 + 2^29 + 1` becomes `2^53`, where one rounding gives `2^53 + 2^30`.
  LLVM 21 to 23 convert each lane once. The rewrite holds whatever the
  compiler, since whether a loop is packed is the compiler's choice, and
  the kernel's source does not depend on which Clang compiles it. Within
  `2^53`, as every 32-bit integer is, the double is exact and even the
  miscompiled lowering rounds once, so those casts stay C's. Cost: about
  twenty operations a lane in place of one, unmeasured; rune's bench row
  `cast-int64-float32-1M` times it.
- **Pinned by:** `Tolk.Codegen › a 64-bit integer rounds once to float32 on
  the host`, in 1, 2, 4 and 8 lanes; rune's `Lower_arith › casts of bounded
  64-bit integers give eager's values` and `rune jit › Numerics › an integer
  cast to a float gives eager's bits`, under Apple clang 17.

## D495. A GPU's upcasts count the loads a reduce repeats

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcast loop takes an axis where some buffer of the kernel, `k.bufs`,
  every load and store, has stride 0 on it).
- **tolk:** `Heuristic.upcast_more`.
- **Differs:** on a renderer with local indices, in a kernel that reduces,
  only a store or a load that reads a reduce range offers an axis it does
  not read. A load read once an output, as a bias or an additive mask
  after a product, offers none: the batches or heads it does not read,
  which both operands of the product read, are not upcast for it.
- **Reason:** (d): upcasting an axis that a load does not read shares the
  load among the axis's lanes. A load whose index reads a reduce range is
  repeated at every trip, so sharing it saves a load each trip; one whose
  index reads none, as a bias after the product or a value the reduce
  holds fixed, is loaded once an output, so sharing it saves almost
  nothing. Counting it took a biased product's batches by 4, which left
  D212 nothing to block. A store stays counted: one whose index is a bare
  range offers it, as tinygrad's count does, which keeps every kernel
  without such a load as it was. On fudge's RTX 5000 Ada, the tolk bench's
  `contract/scores-masked-f32` (attention's float32 scores of 32 heads at
  1024 positions over 64, plus an additive mask) takes 306 us against 535
  under tinygrad's count. The host keeps tinygrad's count: its gain is
  unmeasured.
- **Pinned by:** `Tolk.Heuristic`'s `a contraction in registers › a bias
  the batches do not read leaves a batched product's optimisations as
  without it` (`two_batches_768` and `batched_768` on CUDA, AMD and sm_89)
  and `on a GPU, both upcast axes reused, a thread holds 8 by 8 outputs in
  a workgroup of 128 threads` (`batched_768_biased`, `scores_biased` and
  `scores_biased_first` on CUDA and AMD), with the layouts in the rows of the
  suite's `cases.tolk` that name D495; the tolk bench's
  `contract/scores-masked-f32`
  and `contract/batched-biased-f32` rows on fudge, their baselines pending
  the scheduled re-record. AMD is untimed.

## D496. A where rebuilt on an Invalid branch keeps its committed type

- **tinygrad:** `uop/ops.py` `RewriteContext.unified_rewrite` (a node whose
  sources were rewritten is rebuilt as `UOp(op, new_src, arg)`, its type derived
  again), with `uop/symbolic.py` `pm_data_invalid` (a where of an Invalid
  condition is Invalid) and `codegen/rangeify.py` `gate_index` (a pad's zero is
  a weak constant).
- **tolk:** `Ops.graph_rewrite`, through `kept_where_type`.
- **Differs:** a where whose type is committed and whose rebuild on its
  rewritten sources derives a weak type commits its weak constant branches
  at the type it had. tinygrad rebuilds it weak: a pad's weak zero beside a
  branch that folded to Invalid, which states no width.
- **Reason:** (e). A value read on the outer padding of a value padded twice
  is `where(False, where(Invalid, x, 0), 0)`; once the inner where is
  Invalid the outer one, and the zero it folds to, are weak. A bitcast of it
  then reads no width: at the pin,
  `Tensor([1.0], dtype=float64).pad((0, 1)).pad((1, 0))[0:1].bitcast(int64)`
  commits the zero at float32 and clang refuses the kernel (`source size
  does not equal destination size (4 vs 8)`), where tolk raised in
  `Prepare.expand_bitcast` (`no unsigned integer of 100 bytes`). Committing
  the pad's zero where the pad becomes a where instead fails 20 of the
  schedule suites' recorded tests.
- **Pinned by:** the Ops suite's `Tolk.Ops › graph_rewrite › a where
  rebuilt on an Invalid branch keeps its committed type` (both passes, both
  orders) and
  the engine suite's `link and run › a bitcast of a float64's outer padding
  reads its bits` (padding of zero and of one).

## D497. A product in registers whose operands lie along its sum is staged through shared memory

- **tinygrad:** none: no pass stages an operand (D262), and
  `codegen/opt/heuristic.py` `hand_coded_optimizations` upcasts a contraction's
  output axes by 3 or 4 and unrolls its reduce, each thread reading its operands
  from global memory. Its hand-written kernels stage through local memory by an
  `Ops.STAGE` of the scheduler (`extra/gemm/amd_uop_matmul.py`
  `hand_spec_kernel3`: 128 by 128 by 8, 4 by 4 outputs twice a thread, `A`
  transposed on its store into local memory).
- **tolk:** `Heuristic.staged_product`, `Heuristic.general`;
  `Stage.product_tile`, `Stage.stages_product`, `Stage.products`,
  `Stage.staged_products`, `Stage.stages_every_product`, `Stage.staging`,
  `Stage.before`, `Stage.deepen`, `Stage.nest` and `Stage.trip_steps`,
  beside D262's `Stage.operands`;
  `Coalesce.memory_coalescing` (an index ordered after effects);
  `Cuda_plan.async_bytes` and `Cstyle.cp_async`.
- **Differs:**
  - **The tile.** On a renderer that copies asynchronously, two stages
    fitting, a contraction that D212 blocks, blocked or short of the units,
    whose operands both read its unrolled reduce at unit stride, as `x · wᵀ`
    with `w` stored `[outputs; inputs]` and every input gradient `dY · Wᵀ`,
    takes 16 threads along M and 8 along N, the threads splitting each axis
    first so that adjacent threads hold adjacent rows, 8 by 8 outputs a
    thread (4 by 4 short of the units), or along an axis the least power of
    two with which the threads hold all of it, where that is fewer, each axis
    padded to the tile, and its reduce unrolled by a copy of 16 bytes, 4
    float32 values, or where 16 bytes do not divide the sum, of 8 bytes, where
    D212 unrolls by 4 and splits the reduce into threads.
  - **Staging.** A sum of products in registers (a `Mul` a `Reduce` of `Add`
    sums) is staged as D262 stages a core's operands, where each staged
    tile's innermost dimension is the sum's lanes and every other dimension
    moves first with a thread: a quarter of a SIMD group reads 8 adjacent
    rows, 16 bytes along the sum, which `Stage.layout` places on 8 slots of
    a line. The loop of the sum takes trips of several steps
    (`Stage.trip_steps`): the deepest of at most 32 values, leaving two
    trips, keeping the running sums' blocks whole (D480) and two stages
    within `shared_max`; the steps are a loop inside the trips, part of the
    tile, so each output adds the same terms in the same order as the
    unstaged loop. A sum over a nest of loops, as a projection's heads and
    their dimensions, takes the steps in its innermost loop, and its two
    stages step through the nest. A copy of 8 bytes is PTX's
    `cp.async.ca`, the only form of that size (`.cg` takes 16). D212's
    layout, the C-order `[K; N]` operand and every kernel with other shared
    memory stay unstaged.
  - **Shared tiles.** A load that an earlier core or staged product of the
    kernel copies is copied once: the later one reads that tile, which takes
    none of its own stages' room, as a SwiGLU's two projections of one
    input read one tile of the input. A kernel of several products halves
    N's outputs a thread until a thread holds at most 64 accumulators over
    them all, one blocked product's, and takes that tile only where every
    product stages with its trips of several steps
    (`Stage.stages_every_product`); it takes one product's tile otherwise.
  - **Reads merge.** A staged tile's reads, ordered after the next trip's
    copies, merge into vector loads as unordered reads do: 16 bytes of
    float32 a step, and pairs of 16-bit values of a core's fragments (D262).
  - tinygrad's tile is the heuristic's; its hand-written kernel's store
    through registers transposes `A`, as CUTLASS's SIMT products of operands
    laid along K do (`TransposePitchLinearThreadMapSimt`, one element a
    load).
- **Reason:** (d): TESSERA's students, whose linear layers store their
  weights `[outputs; inputs]`, run their products at 15-17.5 TFLOP/s from
  the L1 where cuBLAS's SIMT kernels run 26-30 (perf_500, RTX 5000 Ada).
  Staged, TESSERA's products of 16384 rows run at 23.9-30.1 TFLOP/s against
  15.4-18.5 split, and perf_500's model time falls from 43.0 to 32.5 s for
  the medium student and from 75.6 to 54.1 s for the large, below
  PyTorch's 35.4 and 56.6. The tolk bench's `contract/qk-f32-2048` takes
  283 us against 336-341 and `stream/q8_0-64` 2.56 ms against 3.00.
  Copies of 8 bytes and a nest's trips stage the medium student's output
  projection, a sum over 4 heads of 110: perf_500's model time falls from
  29.6-30.1 to 28.4-28.5 s. They serve a short sum too, where the split was
  faster: 16384 rows by 36 bfloat16 values, a shape no recorded program has,
  take 18.4 us against 14.3-15.2. Shared tiles: AION-1's SwiGLU, `silu (x·W1ᵀ) *
  (x·W3ᵀ)` in one kernel, of 16 × 383 rows from 768 to 2048, 2.28-2.32 to
  1.32 ms, where one product into 4096 columns takes 1.29; aion's
  `cuda/generate/base/16` 920-946 to 778-781 ms.
  Fewer outputs, on an RTX 5000 Ada: aion's products of 22 rows, padded to 32
  where 64 left half of each thread's sums to no output, 36-39 us against 53-57
  in `Nvidia`'s instructions, and 35-38 either way by NVRTC, which drops such
  sums itself (tolk's bench row `gated-nv/matmul-transposed-16x22x768x768`); 128
  matrices of 22 rows, at 2 by 8 outputs a thread where the pad to 128 rows left
  them at 4 by 4, 241-246 against 387 us, and by NVRTC 226-231 against 260.
- **Pinned by:** `Tolk.Heuristic`'s `a product laid out along its reduce`
  (`is staged where the renderer copies asynchronously`, `is not staged
  laid out along its columns, or on sm_75`, `holds no more outputs a thread
  than hold an axis`) and `a contraction laid out along its reduce` on sm_75; the Stage suite's `stages_product ›
  products in registers in trips of several steps …` (over 110 in
  copies of 8 bytes too) and `a product summed over heads of 110 copies
  runs of 8 bytes …`, and their race checks, and `a load two products read
  is copied once`; `Tolk.Heuristic`'s `on sm_89 two products of one input
  take the staged tile, each at 8 by 4 a thread`; the Stage suite's `sources`
  (`bf16_2048.cu`, `f16_padded.cu`,
  merged reads); `Tolk.Coalesce › memory_coalescing › loads at indices ordered
  after a store merge as at their values, at` (every row); the tolk bench's
  `contract/qk-f32-2048` and
  `stream/q8_0-64` rows and rune's
  `Cuda/matmul-float32-transposed-16384x440x1320`,
  `Cuda/matmul-float32-input-gradient-16384x1320x440` and
  `Cuda/matmul-float32-merged-heads-16384x4x110x440` on fudge; aion's
  `cuda/generate/base/16`.

## D498. A GPU's contraction pads an axis 4 does not divide, to upcast it

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcast loop takes an axis only where 3 or 4 divides it, and stops when
  none is left).
- **tolk:** `Heuristic.padded_to_four`, `Heuristic.upcast_more`.
- **Differs:** on a renderer with local indices, a contraction summed in 4
  bytes or fewer whose upcast loop finds no axis that 3 or 4 divides takes
  one that 4 does not divide, where a load the loop counts does not read
  it, padded (PADTO) to a multiple of 4 within `core_waste` (6/5) of its
  size, where tinygrad's loop stops. D212 then blocks it.
- **Reason:** (d): the sums of attention's derivative over a head's keys
  or rows at 110 dimensions, 2048 of them over 8 heads, stopped at one
  upcast by 4 and ran 6.7 ms (the sum over the keys, its rows read 16
  bytes a row) and 1.07 ms; padded to 112 and blocked, 1.00 and 0.60 ms on
  fudge's RTX 5000 Ada. A float32 product of 16384 rows by 2048 into 110
  columns took 5.30 ms so, 4 outputs a thread, and takes 0.66 padded.
- **Pinned by:** `Tolk.Heuristic`'s `a contraction pads an axis 4 does not
  divide to upcast it`; rune's `Cuda/matmul-float32-16384x2048x110` on
  fudge.

## D499. An integer within 2^24 converts to bfloat16 through float32 on CUDA below sm_90

- **tinygrad:** `renderer/cstyle.py` `CUDARenderer.extra_matcher` (no rule
  for the cast) and `CStyleLanguage.render_cast`: `(nv_bfloat16)(x)`.
- **tolk:** `Cstyle.pm_int_to_bf16`, in `Cstyle.cuda_extra_matcher` below
  sm_90.
- **Differs:** below sm_90, a cast to `Bfloat16` of an integer or a bool
  that is not a constant, whose bounds (`Ops.vmin`, `Ops.vmax`) lie within
  `2^24`, is a cast to `Float32` then to `Bfloat16`:
  `(nv_bfloat16)((float)(x))`. A wider integer, and every integer from
  sm_90, stays CUDA's cast. Below sm_80 `Bfloat16` is emulated and no such
  cast reaches the renderer.
- **Reason:** (d). Below sm_90, `cuda_bf16.hpp`'s `__int2bfloat16_rn`, which
  `nv_bfloat16`'s constructor calls for an `int`, a `char` and a `bool`,
  converts three times, rounded up, down and towards zero, then compares
  and selects; sm_90 has `cvt.rn.bf16.s32`. An integer within `2^24` is
  exact in float32, so one conversion there rounds once, as CUDA's does. A
  Q8_0 product decodes its codes to bfloat16 for a tensor core: on sm_89 a
  kernel of int8 casts runs 4 conversions a thread where it ran 12, and no
  compare or select. On fudge's RTX 5000 Ada, gpt-oss-20b's Q8_0 query,
  key and value projection at 512 tokens took 160.8 us against 192.6, its
  output projection 136-141 against 183.3 (probe, cold); the bench row's
  baseline is pending. A wider integer would need its float32 rounded to
  odd (`Decomp_dtype.narrow`), twice the instructions of CUDA's own
  rounding to odd, so it is left.
- **Pinned by:** `Tolk.Cstyle › cuda › below sm_90 an integer within 2^24
  converts to bfloat16 through a float32 › sm_80` and `› sm_89`, and `› an
  integer converts to bfloat16 rounding once › *` (every integer type, and
  int32s of 24 and 25 bits, on sm_80, sm_89 and sm_90); rune's `Rune.jit on a GPU ›
  integers › every integer of 16 bits and the ties of wider ones cast to
  bfloat16 give eager's bits`; tolk's bench rows `stream/q8_0-core-64` and
  `stream/q8_0-512`, the latter's baseline pending the scheduled
  re-record, and kaun's gpt-oss row `prefill 512, Q8_0`.

## D500. A large reduction splits along a padded axis where no divisor divides it

- **tinygrad:** `codegen/prepare.py` (`split_reduceop`: a reduced axis's
  divisors from `min(256, 2**22 // prod(reduce.shape))` down to 8; none, no
  split).
- **tolk:** `Prepare.split_reduceop`.
- **Differs:** where none divides, the longest reduced axis of at least 8
  times the largest split is padded with the reduction's identity to a
  multiple of it and split so: at most an eighth more work.
- **Reason:** (d): whisper's vocabulary of 51866 is twice a prime, so each of
  a decode step's seven reductions over its logits ran in one workgroup of
  32 threads looping 1621 times, 111 to 244 us. Split, a minute of
  large-v3-turbo's decoding spends 8.8 ms in them against 205 (DEBUG=2,
  fudge's RTX 5000 Ada).
- **Pinned by:** the Prepare suite's `split_prime` (`.tolk`) and `a split pads
  with its identity an axis no divisor from 256 to 8 divides`; rune's
  `Jit_gpu`'s argmax, argmin, sum and product over 51866 and 65537, and its
  bench row `Cuda/log-softmax-float32-51866` on fudge (358 us to 27.5).

## D501. An axis pads to its threads, and a map's innermost takes them first

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (each
  ranked axis takes the first of `[32] * (axis == 0) + [16,8,4,3,2]` that
  divides it within 128 threads; the upcast loop's choices,
  `itertools.product(k.upcastable_dims, [3,4])`, sorted, so 3 before 4 of
  one axis).
- **tolk:** `Heuristic.locals`, `Heuristic.four_first` and
  `Heuristic.vector_axis`.
- **Differs:** an axis takes the first candidate that divides it or that it
  pads to (PADTO) within `core_waste` (6/5) of its size, its masked tail
  idling threads. A blocked contraction pads by its own plan alone (D212), and
  a streamed one by its layout's, rows and columns (D89). In
  a map the innermost axis takes its threads before the axes tinygrad ranks
  first, which share what is left of the 128: its threads are `lidx0`'s
  (D486), consecutive in a SIMD group. Its upcast loop takes an axis that both
  3 and 4 divide by 4, not 3, where a store reads the axis at unit stride, in
  a type whose accesses the target merges by 4 (`Coalesce.merges_four`) and
  has natively: a thread's run of it is then one vector of 4 elements, where 3
  move one by one. Other axes, the types a GPU does not merge (float64, 64-,
  16- and 8-bit integers) and a type the target emulates, as bfloat16 before
  sm_80, keep 3 first. Unit stride is not alignment: a store into rows 2883
  elements wide keeps its scalar accesses, and so loses only threads.
- **Reason:** (d): the concurrent accesses of a warp coalesce into as many
  transactions as the 32-byte sectors they touch (CUDA C++ Best Practices
  Guide §10.2.1), and a launch starts its workgroups at a fixed rate, about 2
  a ns on an RTX 5000 Ada, whatever each does. A head of 110 channels,
  TESSERA's, takes 2 threads under tinygrad's candidates, so a bfloat16
  transpose `[r; h; t; d] → [r; t; h; d]` spread each warp's accesses over 16
  runs of 4 bytes: 235 GB/s, where runs of 16 bytes take a contiguous add's
  519; 16 threads on 112 channels take 516. An axis of 12625, which no
  candidate divides, ran a workgroup a row: a cumsum of 100 rows of 50500
  float32 takes 233 us of kernels so and 107 padded, of 1025 by 1025 528 and
  34, and a map of 2049 by 2049 225 and 48. Innermost first serves AION's
  image codec, which scales each image's channels by a factor of its own: in
  `[16; 96; 96; 128]` float32 the spatial axes, ranked first as the factor
  does not index them, took the 128 threads and left the channels none, so
  each warp stored 32 values 1.5 KiB apart, 1.08 ms a launch, and 0.40 with 4
  threads along the channels. The upcast by 4: gpt-oss-20b's norm of 512
  tokens by 2880 in bfloat16, its scaled output `E_16_60_16_8_3_4` 9.91-10.45
  us to `E_16_45_16_8_4_4` 5.02-5.33 (DEBUG=2, three rounds), 49 of them a
  prefill; its prefill of 512 tokens over NV 42.59 (42.39-42.64) to 42.24
  (42.16-42.29) ms and 42.52 (42.50-42.57) to 42.11 (41.95-42.12) on its bench
  row, four alternated rounds, its Q8_0 prefill over both, and over CUDA 42.79
  (42.47-42.99) against 42.60 (42.44-42.63), within the ranges; its decode on
  the bench's rows, AION's rows and whisper's on CUDA within theirs, whisper
  large-v3-turbo's 680.71 (679.88-680.94) to 677.86 (677.39-679.15). AMD and
  Metal are untimed.
- **Pinned by:** the Codegen suite's `a head transpose's lid.x threads store
  16 bytes together` and its table of plans (`plans.tolk`); the
  heuristic suite's `add_odd`, `matmul_half_ragged`, `pad_7x7` and
  `sum_5_by_3` rows of its table (`cases.tolk`, D501), and its `a map's
  innermost threads store 16 bytes together, its channels padded where 16
  threads do not divide them` and `a GPU map upcasts by 4 an axis it stores as
  a vector`; the tolk bench's `gpt_oss/gpt_oss_prefill_norm`,
  rune's `Cuda/cumsum-float32-100x50500`, tessera's `distil-step/medium` row
  and AION's `codec/image/16` on CUDA.

## D502. A padded range no reduce sums is loaded at its last index on the host

- **tinygrad:** `codegen/opt/postrange.py` `Scheduler.apply_opt`'s `PADTO`
  (every access whose index reads the padded range takes its validity, a
  load as a store: `i.get_idx().valid(valid&i.get_valid())`).
- **tolk:** `Postrange.Scheduler.apply_opt`, `Padding.idle`'s `unwritten`.
- **Differs:** on a renderer of the `CPU` device, where no reduce of the
  kernel sums the padded range, a load whose index reads it reads the
  padded steps at the range's last real index, `where (r < n) r (n - 1)`,
  ungated: what it reads reaches only the padded outputs, whose stores keep
  their gate. Tinygrad's gated loads stay where a reduce sums the range, its
  source selected under the gate already; where a loop's bound reads it, or an
  effect is ordered into the load's index, which the substitution would
  rebuild apart from the kernel's own; for a load of an index a store
  writes; and on a GPU.
- **Reason:** (d): the host renders a gated load as a select of each lane
  in every step of the reduce around it, a third of a padded product's
  time. Where the rows pad either way, 57 rows of a bfloat16 product by
  [5120; 2880] ran 1.45-1.46 times as fast loaded at the last row (24.10 to
  16.67 ms, 24.03 to 16.49), by [2880; 4096] 1.49 times, the same bits (fudge, locked, P-cores 2
  and 3); D188 has the rows the pad then reaches. The clamp is a lane's own, so lanes adjacent in
  memory whose gate does not fold load apart where tinygrad's load them as
  one gated vector (`padto_idiv_upcast`: two gated pairs, four loads): the
  pads the heuristic takes are of a product's rows, a row apart, and of a
  stored axis, whose last lanes alone (2 of 16 at 110 to 112) keep a gate.
- **Pinned by:** the Postrange suite's `padding › on the host a padded
  range no reduce sums is loaded at its last index, ungated, and stored
  under its gate`, `› on the host a padded range a loop's bound reads
  keeps its loads gated, and one loop` and `› on a GPU a padded range's
  loads and stores are gated`, and the host's padded goldens of `apply_opts optimises a kernel
  as recorded` (`padto_*`, `cumsum_unrolled_padded`; `.tolk`); the bench rows
  of D188's padded rows.

## D503. A GPU kernel's upcasts and reduce unroll take no lanes past a thread's registers

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (the
  upcast of masked axes of at most 7, the upcast loop, `while
  resolve(prod(k.full_shape[i] for i in k.upcastable_dims) >= 1024) and
  k.upcast_size() < 32`, the unroll of a reduce of at most 32 whole or by
  4, and the upcast by 4 of the last upcastable axis where none is upcast,
  whatever the kernel's size; `codegen/opt/search.py`'s `BEAM_UOPS_MAX`,
  3000, bounds only BEAM's candidates; tinygrad has no register limit).
- **tolk:** `Renderer.t.thread_registers` and `Heuristic.live_registers`,
  which `Heuristic_host.fits` and `Heuristic_host.within_thread` ask of the
  count `Heuristic_host.thread` makes once a decision, weighed as
  `Heuristic_host.count` says.
- **Differs:** on CUDA and NV, which state a thread's 255 registers, and in
  the instructions tolk writes for AMD, which state 256, the masked
  upcasts, the upcast loop, the unroll
  of a reduce and the upcast by 4 take a split only while the kernel's
  values, each counted in the lanes it runs in and in as many more as the
  split makes where it runs inside the split axis, hold at most that many
  32-bit registers at once in the order the linearizer lists them. In a
  GPU's contraction the upcast loop
  counts each value other than a load that no reduce reads, what the
  contraction computes from its results to store, in one lane, and its
  results in their lanes until the last such value reads them. The layouts
  that fix their own lanes keep their rules: the row layout (D511), whose
  thread holds at most 16 values of the row and is taken only where those
  values of each reduction fill at most the stated registers; the
  contraction rule, blocked
  or short, which the count overcharges (blocked, its 8 by 8 outputs a
  thread count 341 to 343 and compile to 128 registers without spilling;
  short, a product by a polynomial of degree 17 of one operand, `wide 16`
  in the heuristic suite, upcast by 4 by 4 and unrolled by 4, counts 313
  and compiles to 80), blocks only where what it stores, so counted with
  its results in their doubled lanes, fits; staged products, which hold at
  most 64 outputs a thread; tensor cores, whose fragments the hardware
  fixes; and streams, whose layout fixes a thread's rows. Metal, comgr's
  kernels and the host state no budget and split as tinygrad does; the
  host keeps its own vector budget. The count is not an allocation: a compiler
  reschedules a long scalar chain into fewer registers (a map of 3905
  operations counts 258 where ptxas allocates 28), and a transcendental,
  one operation until it is decomposed, counts fewer than it takes.
- **Reason:** (d): past 255 registers ptxas spills to local memory, and a
  spilling kernel compiles and runs many times slower. The count parts no
  spilling kernel from the rest: of 47 recorded ones whose lanes count past
  255 on sm_89, ptxas spills 4, counted 302 to 1743, and none of the
  others, counted up to 6402. Of the 44 timed, lanes of outputs, 6 reduces
  and 4 maps, take 1.9 to 2.0 times as long, and are rightly declined.
  Lanes of a reduce would take 0.90 times as long by NVRTC and 0.69 in
  tolk's instructions over 32 kernels, and 1.4 to 4.9 times over the 2
  largest, by their code's size, which no plan can count: the decline
  stays. The count overcharges contractions 2.5 to 4 times, which is why
  the contraction rule is exempt, and index arithmetic, which it counts in every lane where the compiler folds it to
  literals: tinygrad's 49 lanes of `pad_7x7` count 265 and compile to 42
  registers without spilling, and are declined. Counted in every lane, a
  contraction stored through a map is overcharged by the map, which ptxas
  runs a lane at a time: qwen4's 260-output projections, stored through
  silu and a sigmoid, count 301 and 274 at 16 lanes and compile to 104 and
  80 registers. Counted a lane at a time, a product of 1024 by 1024 by
  1024 stored as `where (j < 512) (wide m s) s`, `m + 1` values live a
  lane, takes 4 by 4 up to `wide 220`, 255 registers, and blocked at 2048
  up to `wide 180`, 255, none spilling; blocked, `wide 200`, beside 64
  results, spilled 1728 bytes, and stays short. Operands stay counted in
  their lanes: blocked, a product whose operand runs `wide 62` spilled 32
  bytes. Counting costs a linearization only where a budget is stated: on
  a map of 40040 nodes the heuristic takes 21 ms on CUDA against 34
  before, as the declined lanes leave its later rules less to do, and 31
  ms on Metal and 11 on the host as before, while `Nx.Rng.binomial`'s
  first call on CUDA spends 3.7 s in NVRTC against 32. An AMD
  instruction names a vector register in 8 bits. Of 9652 kernels in the
  instructions tolk writes for gfx1201, split without a budget, 12 of
  the 9213 that count under 256 spill, 13 of 272 under 416, 12 of 78
  under 512 and 42 of 89 past it: no count parts them as on sm_89, and
  256 is the most a thread has: one of a workgroup past 320 threads has
  fewer (`Code_object.max_vectors`), but the heuristic asks before the
  workgroup has a size. The float64 map of 8000 operations that asked
  for it takes 102708 lines, where 4 lanes took 419472 and 3.9 GB to
  compile. A map that is refused its lanes without need takes about 1.2
  times the lines an element.
- **Open:** Metal loses gradually where an upcast grows a thread's
  registers, 1.15 to 3.9 times at 977 to 3905 operations (M1 Max), with
  no register budget its specification states. No kernel is timed on an
  AMD GPU with its budget and without, in tolk's instructions or in
  comgr's: until one is, what comgr compiles states none.
- **Pinned by:** the heuristic suite's `live_registers`, `a split makes
  lanes only while they fit the thread registers`, `a contraction stored
  through a map takes the upcasts it takes raw` and `a blocked contraction
  whose stored map passes the registers stays short`, its table's
  `thread_registers` and the case `pad_7x7_cuda` (`cases.tolk`, D503); rune's bench rows
  `Cuda/binomial-float32-64K`, `cuda/binomial-f32`,
  `Cuda/stack-64-sines-of-64`, `Cuda/cat-unequal-64-sines` and
  `Cuda/stack-8-sines-of-1024` on fudge.

## D504. A kernel in a data type its target lacks is refused before compiling

- **tinygrad:** `codegen/compile.py` `_get_call_to_compile` (a kernel compiles
  for its device's renderer whatever its data types; Metal's writes a float64 as
  double, which Metal's compiler rejects).
- **tolk:** `Compile.get_call_to_compile`'s `computable`.
- **Differs:** a kernel with a node of a data type outside its renderer's
  `Decomp_dtype.computes`, in a launch's members too, raises
  `Renderer.Uncomputable`, naming the type and the device, before any kernel
  of the schedule compiles. tinygrad compiles it, and the target's compiler
  fails on the source.
- **Reason:** (b): `Rune.jit` declines and evaluates a program its devices
  cannot compute (`Compile`'s `tolk`). A float64 or complex128 call on Metal
  raised `Compile_error` at the call, as test_jit_gpu's float64 scatter,
  cast and attention cases did.
- **Pinned by:** the Compile suite's `lower_and_compile › refuses a float64
  kernel where the target lacks float64, before any kernel compiles`, and
  test_jit_gpu's `declines › a call in float64 where the GPU's kernels lack
  it raises at the call, naming float64`.

## D505. A Clang before LLVM 16 compiles nothing

- **tinygrad:** `runtime/support/compiler_cpu.py` `ClangCompiler` (any Clang
  compiles).
- **tolk:** `Compiler_cpu.clang`'s refusal (`wrong_zeros`), with the release
  `Compiler_cpu.macro_release` reads from the macros Clang's preprocessor
  defines (`Compiler_cpu.dumped`).
- **Differs:** under a Clang whose `__clang_major__` is before 16, or before
  15 where `__apple_build_version__` is defined (Apple's numbering), a compile
  raises `Compile_error` naming the Clang, its version and the oldest Clangs
  that compile, before Clang compiles anything, on every machine. Under a
  Clang that runs but whose preprocessor gives no macros, it raises naming
  why; a failed run is asked again by the next compile.
- **Reason:** (e): before LLVM 16, InstCombine reads a selection between a
  value and a zero, under a strict comparison of the value with a zero of the
  other sign, as a minimum or a maximum and writes it again with a comparison
  that holds at zero: `x > 0.0f ? -0.0f : x` becomes `x >= 0.0f ? -0.0f : x`,
  `-0.0` at `x = +0.0`. rune's `Numerics › a selection of a value and a zero
  is exact` failed so at bfloat16 under Ubuntu 22.04's Clang 15 (rows 28 and
  32: `where (c < x) c x` at `c = -0.0` gave `-0.0` at `x = +0.0`), where LLVM
  moved the kernel's selection of storage bits onto floats. Clang 14.0.0 and
  15.0.6 write the wrong selection; 16.0.4, 17.0.6, 19.1.7 and Apple's 17.0.0
  the right one. Which selections meet it depends on the order of LLVM's
  rewrites, so no source avoids it. No option turns it off:
  `-ffp-exception-behavior=maytrap` hides the comparison from it, but makes
  every kernel scalar, and Clang 15 crashes on it for halves. LLVM fixed it
  (LLVM issue 57357) in August 2022, after LLVM 15 branched. Apple's Clang 15
  (Xcode 15) is built on LLVM 16, its 14.0.3 on LLVM 15.
- **Pinned by:** `Tolk.Compiler_cpu › a Clang before LLVM 16 › a compile
  raises Compile_error naming the Clang and the oldest:` (every row), `› LLVM
  16, Apple's 15 and later are not refused for the wrong zero:` (every row),
  `› a compile names a preprocessor's failure, and the next runs it again` and
  `› a selection between a value and -0. keeps each zero's sign, at` (every
  row) and rune's test above, under every Clang that
  compiles.

## D507. A weak integer node computes in machine integers

- **tinygrad:** `uop/weak.py` `lower_weak_node`, `cast_weak_srcs`;
  `dtype.py` `commit_int`.
- **tolk:** `Uop_weak.pm_lower_weak` and `Uop_weak.pm_commit_weak`
  (`machine_width`, `committed`).
- **Differs:** where an integer node's widths meet only at a float, as a
  64-bit unsigned and a signed integer do, tinygrad computes it in the
  default float. Here a node whose result does not read its operands'
  signedness (a sum, a product, a selection) computes at the 64-bit type of
  its own width's signedness, and a comparison, maximum, division, remainder
  or right shift at the 64-bit type that holds every operand's bounds, or at
  `Int64` where none does. An expression whose bounds are one value no 64-bit
  integer holds commits at `Int64` here, as one of wider bounds does;
  tinygrad's `commit_int` raises, taking equal bounds for a constant. D44's
  integer cast computes at the same 64-bit type.
- **Reason:** (e) for the float: tinygrad computes `u * 2` with a weak `u`
  near 2^63 in float32, which drops its low bits. The one-value case follows
  from D13 and takes its reason (b): bounds here read a weak operand wrapped at
  a committed operation's width, so `max(-1, u).cast(float).cast(int)`, with a
  weak `u` near 2^63, is bounded by the one value 2^64, where tinygrad bounds
  it within 64 bits and lowers it. Raising there would refuse that graph.
- **Pinned by:** the Uop_weak suite: `pm_lower_weak › computes an integer
  node in integers`, `pm_lower_weak › keeps the value of a node over a 64-bit
  unsigned and a signed operand` (named examples `(u + v < 3).where(1, 0)`,
  `(u + v) // 2`, and `u // 2`, `u < 2^63`, `u * 1` and `u + w1` at each of
  `u`'s bounds), `pm_commit_weak › keeps the value of a cast over a 64-bit
  unsigned and a signed operand`, `pm_lower_weak › an expression whose
  bounds are one value no 64-bit integer holds commits at Int64` and
  `pm_lower_weak › a weak integer whose bounds wrap to one value no 64-bit
  integer holds commits at Int64`.

## D508. An 8-bit float overflows as nx stores it

- **tinygrad:** `dtype.py` `float_to_fp8` (an e4m3 infinity is its NaN, an e5m2
  value past 57344 saturates to it); `codegen/decomp/dtype.py` `f2f` (the same,
  with `sat`, which only its mock GPU turns off); `renderer/cstyle.py`
  `CUDARenderer`'s casts and constants (`__nv_fp8_e5m2`'s saturating
  constructor) and `HIPRenderer`'s `f32_to_fp8` (clamps a finite value, and
  hands an infinity to the hardware's conversion).
- **tolk:** `Dtype.encode_format`, behind `Dtype.truncate`;
  `Decomp_dtype.f2f`; `Cstyle.cuda_fp8_rewrite`; the `f32_to_fp8` of
  `Cstyle.hip_kernel` on an OCP GPU.
- **Differs:** past the greatest finite value, a rounded value or an
  infinity is `Fp8e5m2`'s infinity of its sign, from 61440, the tie to even
  past 57344, and `Fp8e4m3`'s ±448, an infinity included, folded, emulated
  and native alike. tinygrad saturates e5m2 to ±57344 and makes an e4m3
  infinity a NaN in its folder, emulation and HIP, and saturates both
  formats on CUDA, an e5m2 infinity constant included. CUDA converts to e5m2
  with `__nv_cvt_float_to_fp8` or, from a double, `__nv_cvt_double_to_fp8`,
  under `__NV_NOSAT`, constants and casts alike, and keeps e4m3's
  constructor. HIP's helper saturates every e4m3 value but NaN and gives an
  e5m2 value from 61440 its infinity before the hardware converts. The fnuz
  formats, which nx lacks, keep tinygrad's values: a finite value saturates
  and an infinity is the NaN.
- **Reason:** (e): nx stores a float into `float8_e4m3fn` saturated to ±448,
  an infinity included, and into `float8_e5m2` as an infinity past its
  greatest finite value. At the pinned commit, the folder casts an e4m3
  infinity to NaN and 61440 to e5m2's 57344, and a CUDA kernel casts an e5m2
  infinity to 57344, so one cast gave one value folded and another computed.
  rune encodes its 8-bit floats itself and hands tolk none.
- **Pinned by:** the Dtype suite's `Casts › truncate › past an 8-bit float's
  greatest value is Fp8e5m2's infinity from 61440 and Fp8e4m3's greatest
  value, an infinity included` and `› rounds an 8-bit float's greatest value,
  the tie past it and an infinity`; the Decomp_dtype suite's `f2f › a float
  with infinities is an infinity from its greatest value plus half an ulp`, `›
  a float without infinities overflows to its greatest value, and an infinity
  is that value in e4m3 and the NaN in fnuz`, `› narrowing a
  NaN to e4m3 gives the NaN of its sign, and an infinity the greatest value of
  its sign` and `pm_dtype_decomps › narrow floats › an infinity and an
  overflow are e5m2's infinity and e4m3's greatest value; an fnuz format
  saturates an overflow and makes an infinity its NaN`; the Codegen suite's
  `casts to an 8-bit float › on the host › give the value Dtype.truncate
  gives, at the formats' bounds`, emulated, and `› on each GPU ›` the same,
  native on fudge's CUDA and NV, from float32, float64, float16 and int32,
  with e5m2 infinity constants; the Cstyle suite's `cuda_*fp8e5m2`,
  `cuda_constants` and OCP `hip_*` goldens' `.tolk` files.

## D509. An integer past the greatest double converts to an infinity

- **tinygrad:** `dtype.py` `DType.const`, whose `float(val)` raises
  `OverflowError` for an integer of magnitude 2^1024 - 2^970 or more, for
  every float type, before its `truncate`.
- **tolk:** `Dtype.const` and `Dtype.truncate`, through `Bigint.to_float`
  (`Dtype.Value.to_float`) at `Float64` and the weak float, and
  `Dtype.float_of_integer` at a narrower float.
- **Differs:** such an integer converts. 2^1024 - 2^970 lies halfway
  between the greatest double and 2^1024 and rounds to even, past the
  greatest double: from it on, an integer is the infinity of its sign in
  `Float64` and the weak float, and one less is the greatest double. A
  narrower float takes the value its overflow gives: the integer reaches it
  as the greatest double, so it is an infinity, ±448 in `Fp8e4m3` (D508), or
  an fnuz format's greatest finite value of its sign. Only a weak integer
  holds such a value.
- **Reason:** (e): tinygrad raises on a graph that computes a value. nx
  converts an integer to a float by rounding its exact value once, an
  infinity past the format's greatest finite value, so `2^1024`, a weak
  constant, cast to a float64 is an infinity, where tinygrad's
  `DType.const` raises `OverflowError`.
- **Pinned by:** the Dtype suite's `Casts › truncate › converts an integer
  to a double's infinity from 2^1024 - 2^970, and one below to the greatest
  double`, at `Dtype.truncate` and `Dtype.const`; the raised rows of
  `truncation.golden` and `const.golden`, at every float type, through the
  test's `as_tinygrad`, and of `conversions.golden`, through its
  `to_infinity`; the Bigint suite's
  `to_float n is an infinity of n's sign iff abs n >= 2^1024 - 2^970`.

## D510. A value read in parts through maps is stored mapped

- **tinygrad:** `codegen/rangeify.py` `count_uses` (stages a value several uses
  read as it is) and `pm_stage_to_store` (computes each part's map in the part's
  reader).
- **tolk:** `Mapped.store`, the first step of `Rangeify.get_kernel_graph`.
- **Differs:** a value `d` that runs a reduction, every reader of which is
  a box of it of integer bounds, the boxes pairwise disjoint, at least one
  read through a map of it alone, is stored as `where in_1 (f_1 d) (where
  in_2 (f_2 d) d)`, and each box's readers read their box of that. A map
  is the elementwise nodes of its box's shape that read the box and
  constants alone, each a scalar or of the box's shape, read elsewhere
  through one node, of `d`'s type. Each map is computed at every element
  of `d`, where every elementwise operation gives a value: a committed
  integer's quotient by 0 is defined, and code generation guards it. A box
  read raw and through a map, or through a map that fails these, is
  read raw; any other reader of `d` (an output, an `After`, a gradient's
  read of `d` itself, a box of symbolic bounds) leaves `d` as it is. Each
  map then runs once an element of `d`, in `d`'s kernel. tinygrad stores
  `d` raw and runs each map in its reader; tolk stored a map apart where
  its reader is a reduction that would compute a transcendental again at
  each output (D77), a kernel of its own. A map's value inside its box is
  the one its reader computed; outside it the `where` drops it.
- **Reason:** (d). Qwen4's residual block reads its down projection's 260
  outputs as 256 through silu, into the up projection, and 4 through a
  scaled sigmoid: on fudge's RTX 5000 Ada
  `Cuda/packed-projection-two-maps` runs 3 kernels in 14.4 µs a call
  against 4 in 15.05 µs, under a load of 0.6-1.9 on two cores. In
  qwen4-35B-A3B's decode step at depth 512, with D404's launches, 1,422
  kernels against 1,532, in 8.716-8.719 ms of device time against
  8.843-8.847 in CUDA graphs and 8.823-8.832 against 8.961-8.971 with each
  launch plain. Its prefill of 512 tokens takes 2.46 s as before: the two
  260-output projections of a layer, mapped, take the optimisations their
  raw forms take (D503), 145 µs against 141 and 655 against 652 a call
  with their maps' work, and their maps' kernels go.
- **Pinned by:** the Rangeify suite's `get_kernel_graph › parts stored
  mapped › *`; rune's `rune jit › Parts stored mapped › *` and `Rune.jit on
  a GPU › parts stored mapped › *`; the rows
  `Cuda/packed-projection-two-maps` and
  `Cuda/packed-projection-two-maps-512`.

## D511. A row's reductions are computed in the kernel that reads them

- **tinygrad:** `codegen/rangeify.py` (`count_buffers`, which keeps every stage
  whose value reduces a buffer), `codegen/opt/heuristic.py`
  (`hand_coded_optimizations`, no row rule), `codegen/opt/postrange.py`
  (`apply_opts`, no kernel the search skips) and `codegen/simplify.py`
  (`pm_split_ranges`, which splits a range only on a remainder).
  `test/runtime/test_softmax_fusion.py` skips `test_fuse_softmax_dtype`, "needs
  RANGEIFY>1"; its single-kernel softmax target computes the row again at each
  output, under NOOPT.
- **tolk:** `Heuristic.row`, the one layout function; `Rows.inline`, called in
  `Rangeify.get_kernel_graph` once the stages are decided, which then are again;
  the mark `Ops.kernel_info.row`, `Heuristic.lay_row`, first among
  `Heuristic.hand_coded_optimizations`' rules, `Postrange.apply_opts` and
  `Simplify.pm_split_row_ranges`.
- **Differs:** a stage on a device whose kernels run their points at once,
  that holds a reduction and is used only by reads, is computed where it
  is read when each kernel reading it, with it computed in place, is a row
  kernel whose layout fits (`Heuristic.row`) and whose threads' copies of
  its value past the first, one for each element of the row a thread
  takes, hold at most 8192 nodes (`Rows.copies_max`, weighed as D163
  weighs them): its reductions each close
  one range of one extent `n`, at most one other range of the kernel of
  extent `n` (or a flat range of rows and their elements, read by the
  reductions as `r / n`) is its output along the row, no reduction is
  computed again at a range around it it does not read, it has an output
  or a reduction reads another's value, and the row is the last index of
  its store and of every load, alone as a term of it, or, in a load whose
  last position has no other term that is a range or a flat output's row
  (`r / n`), times 1 or -1, that term is computed from values read from
  storage, reaching ranges only through them, and no term of the position
  reads data at a range other than the row's that the last position of the
  store or of a load takes as a term, times 1 or -1: a gather (as a router's top values
  read through the indices its sort decodes). A layout of `t`
  threads holds at most 16 elements a thread: `n <= 16` takes one thread
  a row, else `t` is the fewest multiple of 32 up to 256 dividing `n`
  whose partials fit in shared memory, with lanes of 4 where `4 t`
  divides `n`. Each round inlines the stages that read no stage inlined in
  the same round, so a softmax's maximum joins its sum, then both the
  division. Each kernel reading an inlined stage is marked a row kernel,
  through its kernel's `kernel_info`: the kernel that computes a reduction
  closing a range an inlined stage's reduction closed, wherever later steps
  place it, and whose kernel the same function still fits
  (`Heuristic.kernel_row`), so that a kernel storing another piece of the
  same storage is not marked. A kernel a later step changed so that the
  layout no longer fits is left unmarked, to the general rules; no program
  known reaches that case, and the check keeps the heuristic's raise to
  kernels the function fitted. A kernel holding a node made for its
  builder's threads (`Postrange.fixes_threads`) is no row kernel. The
  heuristic lays out a marked kernel as the same function says, before any
  other rule: the row's ranges split by the lanes, the first reduction's
  by `t` into a group that the others and the output join (D101), the rest
  unrolled; a marked kernel that the function refuses, or whose split
  `apply_opt` refuses, raises naming the kernel, and an unmarked kernel
  never takes the layout. A marked kernel is laid out so under BEAM too,
  unsearched: the row it computes where it is read is worth that only in
  its layout. In a marked kernel, a reduction over `n` that reads a range
  it does not close as its quotient by `n` splits the range
  (`pm_split_row_ranges`), so the kernel the heuristic sees has the output
  range the schedule saw. Without optimisations no stage is inlined.
- **Reason:** (d): on fudge's RTX 5000 Ada, Qwen4-35B-A3B's decode step
  at depth 512 runs 1,229 kernels for 1,422 and keeps the GPU busy 8.49 to
  8.64 ms for 8.70 to 8.86 (nsys, two alternated runs of each); its prefill
  of 512 and gpt-oss-20b's decode and prefill at 512 are within their
  noise. The fused kernels do the unfused kernels' work twice at most
  besides the combine of `t` partials, where tinygrad's target is
  quadratic in the row. The copies are bounded since a thread computes
  each element it takes in code of its own: `Nx.Rng.dirichlet` over rows
  of 8, whose draw reads its row's least concentration, made one kernel of
  8 copies of 16,834 nodes, 758 KB of source that NVRTC compiled in 5.6 s
  of processor time, and stores its draws from one of 93 KB, 0.5 s. The
  bound lies below the break-even, measured on that GPU over 4096 rows: a
  softmax over Gumbel noise in rows of 8, 7,805 copied nodes, takes 10 us so
  and 23 stored; a softmax plus three noises in rows of 16, 13,275, takes 16
  either way; plus five, 20,415, it takes 29 so and 18 stored. NVRTC takes up
  to 1 s of processor time for a kernel at the bound, and as much for the
  three kernels that store its value. The copies of the softmaxes and norms
  of the suites and benches hold 2,865 nodes at most, and those of the least
  Dirichlet draw 31,773.
- **Pinned by:** rune's `Lower_reduce › rows › *` (fused programs one
  kernel, refusals the kernels made where no row fits, and the cost law) and
  `Rune.jit on a GPU › rows › *`; `Tolk.Simplify › pm_split_ranges ›
  with pm_split_row_ranges, a sum over 8 reading a range it does not close
  as its quotient by 8 *`; `Tolk.Heuristic › rows › *` (the layout's
  threads and lanes, its refusals, a marked kernel laid out and one that
  does not fit raising); `Tolk.Rangeify › get_kernel_graph › rows › *`
  (where a decoded expansion meets a row, a row's sum read across the
  rows, and a long value that reads a row's reduction); the Postrange case
  `single_kernel_softmax_group` and the Codegen `two_grouped_stores_local`
  goldens; rune's bench rows `Cuda/jit-rms-norm-*`, `Cuda/jit-softmax-*`
  and `Cuda/jit-layer-norm-4x2880` time it.

## D512. A reduction several kernels read is computed once

- **tinygrad:** `codegen/rangeify.py` `count_uses`, which drops the removable
  stage of a value of no axes, so each kernel that reads it computes it.
- **tolk:** `Fusion.store_shared`, through `Fusion.stored_once`, of the
  stages `Rangeify.insert_stages` places on each device.
- **Differs:** a value of no range that holds a reduction, of any type and
  size, is staged in one element on each device where two kernels or more
  compute it, and read by those kernels, so one kernel on that device computes
  the reduction; D163 weighs only values without one against its budget. A
  value of no device, computed from constants and positions alone, is a
  candidate where it holds a reduction, and its stage lives on the device of
  the kernels that read it, one stage a device, as D180 places a stage; a
  device where one kernel reads it computes it in that kernel, since a stage
  there would add a launch and save no work. Values are weighed from the
  kernels down as D163 weighs them: a value whose reductions all lie in values
  staged below it holds none, and within the budget is computed in its
  kernels again. tinygrad computes each such reduction in every kernel that
  reads it.
- **Reason:** (b) rune's Numerics (`rune.mli`), which gives every operation of
  a compiled call that reads a value the same bits. tolk orders a float sum's
  terms per kernel, by the reductions beside it (D101's group, D186's
  registers, D480's blocks), so two kernels computing one sum gave its readers
  two roundings: a compiled `(v + Σy, 2 v)` over 64 cancelling float64 terms
  broke `2 a = b` in 49 of 50 draws on the host. The entry follows from D101,
  D186 and D480. An integer, boolean or extreme reduction is exact in any order;
  it is staged for its work, which grows with what it reads, where the stage
  costs one element and at most one launch.
- **Pinned by:** rune's `rune jit › Numerics › a sum two results read is one
  value` and `Rune.jit on a GPU › a reduction another reads › a sum two
  results read is one value`; tolk's `get_kernel_graph › values that several
  kernels compute › a value of no range that holds a reduction is computed by
  one kernel and stored in one element, whatever its size`, `› a value cheap
  above a stored reduction is computed in each`, `› a reduction of positions
  alone that two kernels read is stored on their device`, `› a reduction of
  positions alone that kernels on two devices read is stored once on each`,
  `› a reduction of positions alone that one kernel on each device reads is
  computed in each`, `› a reduction of positions alone is stored on a
  device two of its kernels read it on, and computed where one does` and
  `› a reduction of positions alone that a stored one and a kernel read is
  stored once`, `› a reduction of positions alone under a value computed again
  is stored on each device two of its kernels compute it on` and `› a
  reduction of positions alone that two kernels of a device read among
  hundreds is stored there`;
  the Rangeify suite's `reduce_same_size_kernels`,
  `reduce_multiple_paths_kernels`, `reduce_ext_reduce_child_kernels` and
  `partial_fuse_kernels` `.tolk`s, and the Schedule suite's
  `reduce_multiple_paths_linear.tolk`.

## D513. A loop of lanes is one kernel

- **tinygrad:** none: `codegen/prepare.py` `resolve_function` inlines a
  call into stores each run once over all its ranges, and no back edge runs
  outside a kernel; `codegen/rangeify.py` `count_uses` stages a value in
  global memory, `add_arg` makes each state of storage a kernel's argument,
  `fix_store_hazard` stages a value over every range it is computed over, and
  `count_buffers` stages past the buffer limit; `codegen/opt/postrange.py`
  `apply_opts` hand-optimises no kernel holding a `STAGE`.
- **tolk:** `Prepare.loop_of_lanes`, `lane_steps`, `check_lane_writes`,
  `check_lanes`, `overwritten`, `read_apart`, `run_step`, `lane_storage`,
  `lane_kernel`, `inline_lanes` and `prepare_rangeify`
  (`~cores`, `Heuristic.cores.private_bytes`), `Prepare.argument` (a weak
  scalar argument cast to its parameter's type); `Schedule.schedule_key`
  (a thread's private bytes) and `pm_export` (the buffers a step names are
  checked before they become its arguments); `Prepare.pm_inline_steps` (every
  tensor call a lane's step reaches is no call of its own);
  `Prepare.trip_reads` (no host loop wraps a lane's back edge);
  `Indexing.runs_inside` (the states and effects that are a part of the
  kernel reading them), `in_backedge` and `is_register`, which `Loops`
  (nothing stored apart from a back edge; a trip's stores join, and its
  reductions share loops, as those of one kernel, D137), `Fusion` (registers count as no storage, one kernel's stores as
  one) and `Rows` read; `Rangeify.stage_to_store` (a stage under an open
  range lies in registers), `fix_hazards` (over the ranges the store's ends
  close) and `add_argument` (registers are no parameter);
  `Heuristic.prod_at` (a product past an int); `Stage.check_frame`;
  `Spec`'s back edge; `Postrange.apply_opts` (the stage gate).
- **Differs:**
  - An end over one weak range `l`, or the `0` a range of one lane
    simplifies to, of a back edge of a call is one kernel over the lanes,
    the call's body inlined (`Ops.end_` states the contract and its
    refusals), where D60 refuses an end around a back edge and tinygrad has
    no back edge outside a kernel. Carries lie in registers while they fit
    `Renderer.t.private_max` (the host's D348 frame), smallest first, and
    in rows of new storage past it. A kernel whose carries fit, but whose
    register stages then pass the frame, is refused, and its carries are
    not moved.
  - A trip writes a copy of each carry. A write over a state of a carry, or of
    the step's own storage, that another effect of the trip reads is over a
    copy of that state too, so each read sees the state it names, whatever
    runs first.
  - A weak scalar argument takes its parameter's type when a call is
    inlined, as a weak value takes its use's: a lane step's trip index, the
    trip counter cast to the loop range's weak type, binds to a strong
    parameter. tinygrad has no weak types.
  - A product of a kernel's sizes in the heuristic saturates at `max_int`,
    where tinygrad's Python ints do not overflow: a loop of lanes' kernel
    runs loops in turn, whose sizes multiply past an int.
  - The heuristic is withheld from a kernel staging in workgroup memory,
    not from one staging in registers; register storage does not fix a
    kernel's threads (D285), and the ranges a register stage closes take no lanes
    (D340).
- **Reason:** (b): rune's lanes loop runs a solver's step at each lane
  until the lane's flag stops it (the photon step of `_science/transport`,
  tsit5's adaptive step). Inlined as tinygrad inlines, the step's stores
  run once over all trips; as D60's loop, each trip is a launch over every
  lane. As one kernel, 10.24M photons take 28.5 ms on mochi's RTX 5000
  Ada against 29.3 ms for `slab.cu`, timed in one window. To re-measure on
  fudge.
- **Pinned by:** the Tolk_engine suite's `loops of lanes › *` on the host,
  and on CUDA and NV for the rows that run (the lanes apart, a product of
  each lane's row by a matrix in at least 3 host blocks, one lane of 0, 3
  and 1 trips, a trip's carries read in either order, a row passed twice, a
  row reversed in place, a write at the trip's index, a step's own storage,
  each lane's and each trip's, steps drawn at random whose effects read states
  written over, a last state listed through a view, a nested call of tensors,
  a loop that reads what another leaves, two loops over one range of lanes,
  photons, tsit5), past 2^31 trips, carries past or filling the frame but for
  the count, a stage of a slice of rows, a state read from before the loop, and
  its refusals (a nested loop, code, a store into storage not passed, a flag of
  two booleans, two ranges of lanes, a shared write, a row written twice, a
  whole read and a neighbour's row of written storage, a row over bytes, rows
  that overlap, a back edge whose flag moves), a value several
  carries read in one loop, sums that read each other, `› a loop of lanes
  past 2^31 elements indexes them in 64 bits`, `› the photon step's loop of lanes renders for` HIP and Metal, and the
  frame rows (D348); the Codegen suite's `full_rewrite_to_sink › a kernel
  that buffers values in registers takes the heuristic's` and `› … in
  workgroup memory takes none of the heuristic's`; the Postrange case
  `apply_opts › hand-optimises a kernel through a register, each thread's
  own, into threads but no lanes`.

## D514. A tool receives each argument whole

- **tinygrad:** `helpers.py` `system` splits a command at white space.
- **tolk:** `Helpers.system` takes the program and a list of arguments.
- **Differs:** spaces in a path stay in the path. An empty argument reaches
  the program.
- **Reason:** (b): `Helpers.cpu_objdump` and `Compiler_cuda.cuda_disassemble`
  pass a temporary file to a tool. Where the temporary directory's name
  contains a space, splitting gives the tool two paths in place of one.
- **Pinned by:** the Tolk.Helpers suite's `Programs › system preserves empty
  arguments and white space` and `Programs › cpu_objdump prints the
  instructions of an object`.

## D515. An accumulator moves as its lanes are computed

- **tinygrad:** `codegen/late/coalesce.py` `memory_coalescing` (register memory
  never merges: each lane is loaded and stored alone).
- **tolk:** `Coalesce.memory_coalescing`; `Cstyle.clang_vectors`.
- **Differs:** where the renderer computes vectors (D141), the lanes of an
  accumulator move by one vector register's lanes, then the rest as one vector,
  of any type and count. Clang moves a vector of 3 lanes as 4, so an accumulator
  whose last 3 move so is declared with a fourth, which nothing reads, and 3
  lanes elsewhere move as 2 and 1. They move alone, as tinygrad moves them,
  where an elementwise operation reads one of them alone, so that its sums are
  computed lane by lane, and where they are booleans: C computes a vector of
  booleans as a mask, which is not how it stores them, and moving one as bytes
  would need a conversion at each load and store. This replaces D187's lengths
  for register memory, by which the rest moved in halves of a register down to
  one lane, doubles and bytes merged only where their stores were loads, and
  int64 never.
- **Reason:** (d): a lane left alone lies in a general register and crosses to a
  vector one and back at each trip, and a vector computed lane by lane is taken
  apart and put together at each. On fudge, 3 to 7 runs a side on ten cores: the
  4 greatest of each of 4096 rows of 32 (`Jit/top-k-4-of-4096x32`, int64
  accumulators that moved alone) take 49 to 50 µs against 81 to 85, a decode
  step of attention (`Attention/jit-f32-decode-8x4096x64`, float32 ones computed
  apart that moved by 8) 86 to 95 against 117 to 123, and the greatest of each
  of 3 channels (`Jit/max-float32-of-8x3x224x224`, which moved as 2 and 1) 38
  against 46 to 48. Cost: a kernel whose lanes are computed apart holds a load
  and a store for each: the tolk bench's `conv/warm`, which reads a
  convolution's program of 24 such lanes back from the disk cache, takes 403 to
  411 µs against 371 to 382, `conv/linearize` 376 to 388 against 316 to 324, and
  `conv/render` 454 to 461 against 393 to 406. The kernel itself takes 208 ns
  against 207. The entry would go if tinygrad merged register memory as it
  merges other memory, or if Clang kept a lane alone in a vector register.
- **Pinned by:** the Coalesce suite's `memory_coalescing › register memory
  merges by a register of 32 bytes, then the rest, of` (every case), `› 3
  elements that do not end register memory merge as 2 and 1` and `› register
  memory an operation reads a lane of alone stays apart`; the Codegen suite's
  `accumulators of 3, 5, 6 and 7 lanes side by side hold each lane's greatest
  value, of` (every case); rune's bench rows `Jit/max-float32-of-8x3x224x224`,
  `Jit/top-k-4-of-512x32` and `Attention/jit-f32-decode-8x4096x64`.

## D516. A call of outside code may state the arguments it writes

- **tinygrad:** `uop/ops.py` `NativeInfo`, the argument of a `NATIVE`, which
  holds its code and `fmt`, and `UOp.custom_kernel`, which orders every argument
  after its kernel.
- **tolk:** `Ops.native`'s `writes`; `Shape.written_params`.
- **Differs:** `writes` gives the positions of the arguments the code writes,
  and a call of it only reads the others: its kernel reads them where they lie,
  in views of storage other kernels read too, and only the written ones are
  ordered after it. The positions are part of the node's key. Without `writes`
  every argument is taken as written, as tinygrad orders them.
- **Reason:** (b): rune's `Lower_linalg.hosted` calls nx.cpu's matrix routines
  on operands it must not write. Taken as written, each operand needs a copy of
  its own first.
- **Pinned by:** the `Shape` suite's `written_params is the slots a body writes,
  or None where it does not show them › a call of code that states its writes`
  and `reads_storage_written holds of an argument only read, whose storage
  another writes`; rune's `Linalg › inside › a routine over its own operand`.

## D517. A fold of a value ordered after effects keeps them

- **tinygrad:** `uop/symbolic.py` `symbolic_simple`, which has no rule lifting
  an `AFTER` out of an operation's sources; `test/runtime/test_effect.py`
  `TestEffectRetention`, `test_fold_keeps_each_operand_effect_once` and
  `test_fold_keeps_effect_on_unloaded_value`, both marked `expectedFailure` ("a
  fold of a value drops the effects it reached").
- **tolk:** `Shape.lift_value_after`, the first rule of
  `Shape.symbolic_simple`.
- **Differs:** a scalar computed from values ordered after effects is
  computed from the values, after the effects, so a fold of the computation
  keeps them, each once. `B[0] = (A[0] + 1).after(A[1] = 7) * 0` stores 7
  into `A[1]`, where tinygrad folds the product to 0 and drops the store. A
  selection of an invalid value stays as it is.
- **Reason:** (e): tinygrad's fold drops a store the program makes, and the
  storage keeps the value it held.
- **Pinned by:** the Codegen suite's `hand-written kernels on the host ›
  folds keep each operand's store, once` and `› a fold keeps the store a
  value is ordered after`, against the stores they state.

## D518. A bitcast of a byte to a boolean folds only for 0 and 1

- **tinygrad:** `uop/symbolic.py` `fold_bitcast`, and `dtype.py` `bitcast`,
  which reads a byte as a boolean with `bool`, so a constant byte 2 bitcast
  to a boolean folds to `True`.
- **tolk:** `Shape.loses_byte`, used by `Shape.fold_bitcast` and by
  `Shape.sym_infer`'s evaluation.
- **Differs:** a bitcast to a boolean of a constant whose byte is neither 0
  nor 1 stays, and `sym_infer` refuses one of a variable: a boolean holds
  whether its byte is zero, and a bitcast back reads the byte, which no
  boolean constant holds.
- **Reason:** (e): folded, `bitcast (bitcast 2 bool) uint8` computes 1 where
  the program reads back 2.
- **Pinned by:** the Shape suite's `symbolic_simple › casts › a bitcast to a
  boolean of a byte neither 0 nor 1 stays` and `sym_infer › a bitcast to a
  boolean of a byte neither 0 nor 1 is rejected`.

## D519. A CDNA product's builtin is named by its own size

- **tinygrad:** `renderer/cstyle.py` `HIPRenderer.render_kernel`, whose
  `type_map` each CDNA product rewrites for the products after it.
- **tolk:** `Cstyle.hip` (`cdna_suffix`, `hip_wmma`).
- **Differs:** each product of a CDNA program calls the builtin its own size
  and input type name. In tinygrad a float16 product of K 16 after one of K
  32 calls `__builtin_amdgcn_mfma_f32_16x16x16_f16`, and an 8-bit float
  product of K 32 after one of K 128 calls
  `__builtin_amdgcn_mfma_f32_16x16x32_f8f6f4`; neither builtin exists. A
  program of one size renders as tinygrad's.
- **Reason:** (e): a launch of several members (D404) or a call holds the
  products of several kernels in one program, which would not compile.
- **Pinned by:** the Cstyle suite's `hip › a CDNA product calls the builtin
  of its own size`.

## D520. A split onto more than three axes drops only axes of 1

- **tinygrad:** `codegen/gpudims.py` `_split_dims`, which lays more than three
  sizes on as many axes and then keeps only the first two whenever the third
  is 1.
- **tolk:** `Gpudims.grouped_dims` (`split_dims`).
- **Differs:** after a split onto more than three axes, the third axis and
  those after it are dropped only if all their sizes are 1. tinygrad drops
  them when the third is 1, whatever the others: loops of sizes (32, 1, 1, 5)
  under four bounds of 16 take two axes of 16 and 2. Three axes or fewer
  split as tinygrad's.
- **Reason:** (e): the 32 points of those two axes run the first 32 of the
  loops' 160 iterations, and the rest never runs.
- **Pinned by:** the Gpudims suite's `grouped_dims › a split onto four axes
  drops the third and those after only if all are 1`.

## D521. Workgroups are bounded by the threads of each launch axis

- **tinygrad:** `codegen/gpudims.py` `group_gpudims`, which bounds the
  workgroups on each axis by `global_prod_max` over `hw_local`, the sizes of
  the thread loops that keep their own axis.
- **tolk:** `Gpudims.group_gpudims` (`launch`, `global_bounds`).
- **Differs:** tolk divides `global_prod_max` by the size of each thread axis
  the launch lays out. tinygrad's `hw_local` drops each axis of merged or
  split loops, so its sizes shift onto other axes or are missing: thread
  loops of (4, 4, 4, 4) under 16 take axes of (16, 4, 4), and
  `hw_local` is (4, 4).
- **Reason:** (e): a launch that passes `global_prod_max` on an axis is not
  run as written. In that case, under a `global_prod_max` of 1024, tinygrad
  lays 256 workgroups of 16 threads on x, 4096 threads. On HIP the bound is
  the 32-bit grid size of a dispatch, which counts threads.
- **Pinned by:** the Gpudims suite's `group_gpudims › keeps workgroups times
  threads on each axis within global_prod_max`, and
  `group_gpudims_bounds_globals_by_threads.tolk`,
  `group_gpudims_bounds_globals_by_merged_threads.tolk` and
  `group_gpudims_bounds_globals_by_threads_alone.tolk`.

## D522. A gate that runs in no range stays when an index is reshaped

- **tinygrad:** `uop/symbolic.py` `drop_and_clauses`, which drops from a gate
  each clause that shares no range with the gated index, one that runs in no
  range among them.
- **tolk:** `Symbolic.pm_drop_and_clauses`, which `Indexing.apply_movement_op`
  applies to a reshape.
- **Differs:** a clause that runs in no range, such as one on a loaded index,
  stays. `Rangeify.moved` holds each loaded index as a parameter, which runs in
  none (D73).
- **Reason:** (e): a store of rows at loaded indices, invalid where one lies
  outside the storage, lost its gate when the storage's rows were laid flat, and
  wrote rows that were to be dropped over others.
- **Pinned by:** `Tolk_engine › a store through a gather › writes each row at
  its loaded index and drops an invalid one`; the Symbolic suite's
  `pm_drop_and_clauses › keeps a clause that runs in no range`.

## D523. A state that stores nothing is the state it is over

- **tinygrad:** `codegen/rangeify.py` `pm_stage_to_store`, which makes a store
  of a value into itself a `NOOP` that waits for what the value waits for, and
  leaves the `AFTER` that lists it.
- **tolk:** `Rangeify.pm_simplify_graph`.
- **Differs:** an `After` of a state lists no effect that state already waits
  for, and one left with none is that state.
- **Reason:** (e): the schedule orders a read before the writes over the state
  it names. With `s1` the state of `s0` stored into itself, a read of `s0` was
  ordered before no write over `s1`, and ran after it: a wrong value, with no
  error.
- **Pinned by:** the Launch_law suite's `create_linear_with_vars › launches › a
  schedule's launches write what its graph states, in either order of their
  members`, whose examples store a state into itself.

## D525. A value inlined is simplified at the indices it is read at

- **tinygrad:** `codegen/rangeify.py` `pm_stage_to_store`, which puts the
  indices a removed stage is read at into its value and leaves the arithmetic
  to code generation.
- **tolk:** `Fusion.fuse`, through `Fusion.simplify`.
- **Differs:** what an inlining rewrites, the value at its new indices and the
  nodes that read it, is simplified by `Shape.symbolic`, so kernel graphs hold
  simpler arithmetic than tinygrad's, with sums in their canonical order.
- **Reason:** (d): code generation splits the ranges a remainder reads before
  it simplifies, so `(65536 o + 256 i + k) % 2`, a packed weight's code under
  the order of its experts, kept `k` whole. The cost rules also count what they
  inline (D77, D163), and counted 45 operations for a decode of 41, past an
  exponential's 42. rune's `Jit/experts-mxfp4-16x4of32-256` stored the decoded
  weights, 2.6 million floats, and took 203 us against 111 us, and 180 us
  decoded in the product with `k` whole. tolk's `*/kernel_graph` rows take the
  same time with it as without.
- **Pinned by:** the Rangeify suite's recorded `shared_view`, `conv`,
  `maxpool`, `long_cumsum`, `padded_pair`, `padded_twice`, `windowed_pair`,
  `windowed_scaled` and `conv_bn_relu` kernel graphs; rune's
  `Jit/experts-mxfp4-16x4of32-256` bench row.

## D526. Storage placed in an output is placed wherever it is named, unless either is written again

- **tinygrad:** `codegen/prepare.py` `forward_call_outputs`, whose one walk
  substitutes no node of what it puts in a node's place.
- **tolk:** `Prepare.forward_call_outputs`.
- **Differs:** storage a function makes for a value it stores into an output
  becomes that output, also in what takes the place of another node, as in the
  value of an output that a later output reads. tinygrad leaves the first
  storage there, so the kernel that makes it runs twice, once for each storage.
  The storage stays its own where another effect writes the output too, as a
  loop writes the storage its first state is stored into, where an effect writes
  the storage past the state the output takes, and where a parameter views it.
  tinygrad places it in each case.
- **Reason:** (e): a kernel that writes such storage and another was two writes
  over one state of the other, which tolk refuses (D474), so a compiled gradient
  through a `Rune.cond` raised. A value placed where a loop's carry starts, and
  read in its trips, was read as the trips left it: a chain of scans that each
  read the one before computed a wrong value. Two values swapped through one
  storage left the first its own old value, which the storage holds last.
- **Pinned by:** the recorded `placed_after_read_prepared`; `Tolk.Schedule ›
  create_linear_with_vars › outputs that hold a stored value › storage the
  program makes, placed in an output, is read there by what reads the output`
  and `› storage the program makes, stored where a loop starts, holds its value
  in every trip` and `› storage the program makes, stored in an output and then
  written again, leaves the output its value`; `› contiguous_mops_to_view ›
  stores of one shape into two runs of storage the program makes share a
  kernel`; the Tolk_engine suite's `loops of lanes › a state is read as its
  write left it, whatever writes over it`; rune's `rune grad › conventions › a
  construct gives +0. where its function reads none` and `rune scan › compiled ›
  scans in a chain each run once`.

## D527. The clauses of a load's gate stand in one order

- **tinygrad:** `uop/symbolic.py` `where_on_load`, which multiplies the clauses
  a load's index already requires by the ones it moves, as the selection states
  them.
- **tolk:** `Symbolic.where_on_load`, through `Symbolic.by_priority`.
- **Differs:** the clauses are ordered as `simplify_valid` orders them, then by
  structure, so two selections that state the same clauses in different orders
  give one load. tinygrad loads the element twice, once under each gate.
- **Reason:** (d): a value read through two paddings carries the gate of each,
  and its readers state them in different orders. A compiled max-pool's
  gradient loaded each cotangent twice: kaun's
  `Conv/max-pool-grad-compiled-8x56x56x64-3x3s2` takes 1.47 ms with one order
  and 1.83 ms without, on an Intel Core Ultra 5 235.
- **Pinned by:** the Symbolic suite (`test/uop/symbolic`):
  `pm_move_where_on_load › gates a load alike in whatever order its clauses
  stand` and `› drops a clause the index already requires`; kaun's bench row.

## D528. An instruction set is a value, and its programs are encoded from their listing on

- **tinygrad:** `renderer/x86.py` `ISARenderer`, a class of renderers;
  `codegen/__init__.py` `do_assemble`, which writes a program's source, its
  graph's text, and its binary at once, and `pm_to_program`, which renders
  where a line is no call of native code.
- **tolk:** `Isa.t` and `Renderer.t.output`; `Codegen.do_render`,
  `Codegen.do_compile`, `Lines.refuse`.
- **Differs:** a renderer outputs source for a compiler, or an instruction set.
  `do_render` writes the listing as any source, by `Renderer.t.render`, and
  `do_compile` encodes a program of the latter. A renderer with an instruction
  set compiles no program, whatever its lines. A kernel that calls a body is
  refused where selection meets the call, before any node of the body.
- **Reason:** (a): `Renderer.t` is a record, and each instruction set makes one.
  (c): programs are kept on disk up to their source, so one function encodes a
  program made and one read back.
- **Pinned by:** the Codegen suite's `instructions` (every test), `programs are
  kept on disk › a program in instructions is read back by the next process`, and
  each selection suite's `raises Invalid_argument on a call with › a kernel
  compiled on its own`.

## D529. An index past a shaped index's axes selects its element first

- **tinygrad:** `uop/movement.py` `mop_cleanup`, whose rule on an index of an
  index by a shaped index asks for as many indices as that index has axes.
- **tolk:** `Shape.mop_cleanup`.
- **Differs:** the indices past those axes index the storage's further axes.
  tinygrad leaves both indices.
- **Reason:** (e): a value staged in registers whose reduction is unrolled keeps
  an axis of one element for each unrolled one, and the reader unrolled over the
  stage indexes it so. The two indices reached `Coalesce.memory_coalescing`,
  which takes one: a step of a loop of lanes that stores a product of 2 or 3
  rows and the product's sum raised "an index of memory needs a buffer and one
  index".
- **Pinned by:** the Shape suite's `mop_cleanup › indexes storage indexed by a
  shaped index by the element it selects, then by the other indices`; the
  Tolk_engine suite's `loops of lanes › a small product and its sum run in one
  trip`.

## D540. A store waits for the loads of what it writes that come before it

- **tinygrad:** none: `codegen/late/linearizer.py` `linearize` ranks the loads
  of a depth before its stores, whatever orders them, and `add_control_flow`
  chains two loops in no order.
- **tolk:** `Order.check` and `Order.loads_first`, before
  `Linearizer.add_control_flow` in `Codegen.full_rewrite_to_sink`, and
  `Order.loads_first` after a store is split in `Branches.split`.
- **Differs:** a store runs after each load of its storage that does not depend
  on it, through an `AFTER` of its index or of the loop it runs in, unless the
  two start at two constants from one base. A load that follows a store depends
  on it already, so any other reads what was there before. In storage that the
  kernel makes nothing was, so a load there that follows no write is refused
  unless `SPEC=0`. Where a store of memory that a workgroup shares depends on
  barriers that a load of that storage does not, one of them runs after the
  load.
- **Reason:** (e): that a store follows a load shows only where its value reads
  the load, which lowering can fold away while another node still reads it. An
  instruction has no rank, so selection could run the store first, and the load
  read the new value. A pass that drops the `AFTER` of a load would leave the
  kernel wrong with no word of it. Two loads tie in `linearize`'s order, so that
  of a kernel that stages two buffers in shared memory, reads one, and after a
  barrier reads the other and replaces the first, C text reads both after the
  barrier, where another thread may have stored. tinygrad's code writes that
  kernel so at 57f9e9e89. `Linearizer.by_need` does the same for other kernels,
  as it lists a load where its first reader is.
- **Pinned by:** the Order suite (`test/codegen/late/order`); the Linearizer
  suite's `a workgroup's kernel`; the Codegen suite's `a load of registers`, `a
  load that no store orders reads what was there before` and `a body's load that
  no store orders reads what was there before`; the Selection suite, the kernels
  named `… in place` and `… swapped`.

## D541. Every instruction set readies register buffers and gates alike

- **tinygrad:** `renderer/x86.py` `pre_isel_matcher`, `gated_load` and
  `gated_store`, with the rules of its `extra_matcher` that gate a register's
  access and make a register buffer of several elements scratch storage; its
  `isel_matcher`, which stores to a register with its own moves; `alloc_vregs`.
- **tolk:** `Isa.ready`, `Isa.defined`, `Isa.copy` and `Isa.label`.
- **Differs:** the rules are in `Isa` and name no x86 instruction, and a store
  into a register and a loop's label are instructions of every machine. An
  instruction set says which registers a value may take. A register buffer whose
  accesses start at constants and reach disjoint runs of its elements becomes
  one register for each run, of several lanes where the run has several. Gated
  loads of one constant alternative share its place in the frame, and the stores
  of one type and length the place a failed gate sends them to. The frame is
  memory of its own, `Dtype.Private`, where tinygrad's scratch storage is
  `AddrSpace.LOCAL`.
  tinygrad keeps every register buffer of several elements in memory. A gated
  load or store of a register reads it on each trip of the loops around it,
  where tinygrad's may read it once, before them. A store of memory whose gate
  has read its place stores there again what it read where those clauses fail,
  and selects its address by the others alone, in a kernel with no call and no
  barrier. A register that has a gated store is given zeros at the kernel's
  start, where tinygrad's holds what the machine left there until its gate
  holds once.
- **Reason:** (a): an instruction set is a value (D528), so what two of them
  share is a value beside its type. (d) for the windows: in memory, each
  accumulator of an unrolled sum is loaded and stored at each step. (e) for the
  trips: a step whose gate fails gave the register back what it held before the
  loop. (d) for the store of what a gate read: the next trip's load of the place
  waited for the address to be selected, `host/scatter_most` in
  `bench/bench_tolk.ml`. (e) for the zeros: D542 refuses a register read before
  any write. (b)
  for the frame, `Rune.jit` on a GPU without its vendor's compiler: `LOCAL` is
  there the memory a workgroup shares, and its threads would write over each
  other's frames.
- **Pinned by:** the Isa suite (`test/renderer/isa`), `readies a kernel`; the
  Selection suite, `a kernel reads and writes in its frame`, `a register is
  stored where a gate holds, the first step`, `a register is read on each trip
  whose gate holds` and `a register keeps its sum on the trips whose gate
  fails`; the Uniform suite, `memory of the thread's own`; the X86, Arm64 and
  Riscv64 selection suites, `a tile of a product stays in registers in its
  innermost loop`; `host/*` in `bench/bench_tolk.ml`.

## D542. An allocated list computes what it did on virtual registers

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`.
- **tolk:** `Regalloc.allocate`.
- **Differs:** a value's slot comes from its eviction, and its register is
  stored there after each write of it, the first included, from which a path
  reaches a fill before another write. tinygrad gives a slot at the first fill.
  A register is live where a path reads it before writing it, a path skipping a
  branch, or running a loop's trips again; tinygrad's ranges run from the first
  write or read to the last. A register that a path reads before any write is
  refused. Registers holding no value
  still to be read are taken first, and of those the ones that no line must write
  while the value is read. What an instruction defines is in distinct
  registers, those of the fewest choices first, and each is stored where it has
  a slot, where tinygrad stores the first alone.
- **Reason:** (e): a register written before a branch, evicted, written again in
  the branch and read after it must be found in its slot when the branch is
  skipped, and when it runs.
- **Pinned by:** the Regalloc suite (`test/codegen/late/regalloc`), `values`,
  whose lists compute the same before and after allocation and pass
  `Allocation.check`.

## D543. Copies are merged before the scan

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, which
  merges no registers: an instruction may take its first operand's physical
  register.
- **tolk:** `Regalloc.allocate` (`merge_units`).
- **Differs:** the two registers of a copy become one where neither is written
  while the other holds another value still to be read, and the copy leaves the
  list. So do, after the copies, those of an operand and the result of an
  instruction that may write over it, where the operand's is written more than
  once, or, where the machine must write over that operand, either is. Of two
  operands that may trade places, the result is written over the one read last.
- **Reason:** (d): without the merge each step of a sum computes in a second
  register and moves it back, and a sum that ends a trip in another register
  than it began is stored and loaded. Without the choice an operand still to be
  read is copied where the other's register is free.
- **Pinned by:** the Regalloc suite, `registers`; the X86, Arm64 and Riscv64
  selection suites, `a tile of a product stays in registers in its innermost
  loop`; `host/*` in `bench/bench_tolk.ml`.

## D544. x86-64 instructions compute vectors, selected by one function

- **tinygrad:** `renderer/x86.py` `extra_matcher`, `isel_matcher` and the
  functions they call.
- **tolk:** `X86.renderer`: `extra_matcher`, `gather`; `Lines.isel_matcher`.
- **Differs:** tinygrad's arithmetic computes one lane, and a rule selects each
  operation and type. tolk's computes vectors of up to 32 bytes. A node is
  taken by what it is, an operation on a general register, on lanes, on masks or
  on memory, which looks its row up by the width of its elements and of the whole;
  an operation with no row for it is computed lane by lane, and one that has none
  either is refused by name. A vector made of lanes is one instruction where one
  gives it, and otherwise its first half and the rest, joined; tinygrad inserts
  one lane after another. Booleans in lanes are masks as wide as what they were
  computed from, and a reader of another width converts them. A float loaded alone
  fills every lane of its register, so lanes that each read it take no other
  instruction. An operation is one instruction, or a few, where x86-64 has them:
  a selection of the least or the greatest of two floats, of zero or of all ones,
  a rotation, which every set of instructions recognises alike
  (`Selection.rotation`), a product of 64-bit lanes by those of their halves, a
  signed shift of 64-bit lanes by an unsigned one, a comparison `<=`. An integer made of a float's bits stays in a vector register.
- **Reason:** (d): a vector of eight float32s in place of one. (e): every
  operation and type that a kernel may hold has a value.
- **Pinned by:** the Selection suite (`test/renderer/selection`), which runs the
  host's instructions, and the X86 selection suite
  (`test/renderer/x86/test_selection.ml`), which lists them.

## D545. x86-64 kernels give the values `Ops.exec_alu` does

- **tinygrad:** `renderer/x86.py` `extra_matcher`, `isel_matcher`.
- **tolk:** `X86.renderer`.
- **Differs:** a negation flips the sign bit, where tinygrad subtracts from
  -0.0, which quiets a signalling NaN. A bfloat16, which tinygrad leaves out, and
  a float16 compute in float32 and round once, and are selected, negated and
  moved as their bits, where tinygrad selects a float16 through float32. A
  float64 becomes a float16 in one rounding, where tinygrad rounds to float32
  first. A division by a possible -1, and a shift by a count past the width, are
  first made to stay clear of both, as for C (`Decomp_op.pm_defined_div_shift`).
- **Reason:** (e).
- **Pinned by:** the Selection suite, `an operation is what the interpreter
  computes`; the C suite, `the host's instructions`.

## D546. An x86-64 kernel is entered with the trips to run

- **tinygrad:** `renderer/x86.py`, whose kernel takes one argument, the address
  of the packed ones; `X86LinearContext`.
- **tolk:** `Codegen.pack_args ~split`, `X86.renderer`.
- **Differs:** the entry is rig's, with the first trip and the one after the last
  as arguments of their own, which a launch's grid keeps within the loop (D80)
  and the kernel does not check. The frame
  starts on a multiple of 32 bytes and holds the stack pointer it was entered
  with, so that a whole vector register is stored and read inside one line of the
  cache. A kernel that wrote a vector register clears the upper halves before it
  returns. It is an ELF object of one function, which rig links; tinygrad's is
  the code's bytes.
- **Reason:** (c): rig launches a kernel in blocks (D80). (d) for the frame's
  start and the upper halves: an access across two lines, and an instruction of
  SSE after a kernel, each cost.
- **Pinned by:** the Tolk_engine suite, `host programs in blocks › a run
  writes each of its iterations once, in instructions`; the X86 selection
  suite, `a kernel leaves the machine's state as it found it`.

## D547. Where tolk fills vector registers, accesses of every type merge

- **tinygrad:** `codegen/late/coalesce.py`, which merges for an instruction set
  what it does for C; `renderer/x86.py` `isel_matcher`, which reads a lane that a
  vector repeats from the loaded vector.
- **tolk:** `Coalesce.memory_coalescing`.
- **Differs:** where tolk fills the target's vector registers
  (`Renderer.fills_vectors`):
  - consecutive loads and stores of any type merge up to a vector register, in
    any number where one instruction moves it (`Isa.t`'s `any_length`, on
    riscv64), and else in powers of two;
  - they merge from any element, whatever the index they start at is a multiple
    of, unless the index may wrap inside the buffer;
  - loads that scalar operations alone read stay apart;
  - an accumulator's lanes merge as far as one vector is stored in them;
  - a load of a float that only fills whole registers merges with nothing,
    unless the machine's operations read one lane of a register for all of their
    own (`Isa.t`'s `reads_lanes`).
- **Reason:** (d): Clang packs the accesses that tolk leaves apart for it, and
  nothing packs them after an instruction set. A machine loads an element into
  every lane without a shuffle. Taking a lane that a scalar reads out of its
  register is an instruction, and two vectors that are accumulated apart and move
  as one are put together and taken apart on every trip. `host/matmul`,
  `host/gpt_oss_kv`, `host/row_sums` and `host/sum_of_matmuls` in
  `bench/bench_tolk.ml` measure it. An instruction's access starts at any
  element, and rows cut alike are moved to columns together: blocks of 34 bytes,
  a scale and 32 weights each, were read two bytes at a time, and
  `host/decode_8_bits` takes 0.61 times as long since they merge, on one x86-64
  machine. A riscv64 vector has the length it is given, and 3 elements loaded as
  2 and 1 were joined by a slide: `a * b + c` on 3 float64 values in one vector
  takes 12 instructions of 27. x86-64 and arm64 move 3 elements by two
  instructions, and values computed apart would be joined only to be parted.
- **Pinned by:** the Coalesce suite, `the rows of a matrix of odd rows are`,
  `where instructions are selected, 16 bytes move as one from the second
  element`, `eight consecutive loads of floats, each repeated in a vector of 32
  bytes, are`, `a run of any length is one access where one
  instruction moves it` and `3 elements from an index of 8 bits that wraps after
  the first stay apart`; the Riscv64 selection suite, `a vector of any length is
  one access`; the X86 selection suite, whose rows for lanes of 8, 16 and 64 bits
  `every row is selected` reaches.

## D548. A loop that tests as it ends keeps its `Backedge` until it is a list

- **tinygrad:** `codegen/late/linearizer.py` `linearize` and
  `add_control_flow`, which place a loop's body by the `Ops.BACKEDGE` that ends
  it. `renderer/x86.py` has no rule for one.
- **tolk:** `X86.renderer`, `Arm64.renderer` and `Riscv64.renderer`;
  `Lines.before_allocation`.
- **Differs:** selection replaces the condition of a `Backedge` by the jump, and
  the jump takes the node's place once the instructions are a list.
- **Reason:** (e): the linearizer keeps a loop's body together by the node that
  ends it. Without it, a node of the loop may be placed outside.
- **Pinned by:** the Selection suite, `a loop runs again while` and `a loop
  counts in a register`.

## D549. A table of constants follows a kernel's code

- **tinygrad:** `renderer/x86.py`, which has no rule for an `Ops.BINARY`.
- **tolk:** `Lines.listing`.
- **Differs:** the bytes of a table stand after the function's return, under a
  label of their own, and the kernel takes their address from its own.
- **Reason:** (e): a kernel of a constant table has a value. In the code's
  section, the object needs no relocation.
- **Pinned by:** the Selection suite, `a kernel reads its table`; the X86 and
  Arm64 suites, `gives data as it is`; the Riscv64 suite, `bytes after a label
  start at a multiple of 8`.

## D550. An access that surely lies outside its buffer is none

- **tinygrad:** `codegen/late/coalesce.py`, which keeps such an access under its
  gate.
- **tolk:** `Coalesce.pm_drop_outside`, in the symbolic rewrite before
  `Coalesce.memory_coalescing`.
- **Differs:** a gated index whose bounds lie outside its buffer is invalid, so
  the load is its alternative and the store is nothing.
- **Reason:** (e): the gate of such an access never holds, or the kernel has no
  value. Merged with its neighbours, its view of the buffer was refused: a
  gather of the rows of a table of one row raised `invalid SHRINK bounds`.
- **Pinned by:** the Coalesce suite, `pm_drop_outside makes a gated index outside
  the buffer invalid, at`; the Codegen suite, `an access outside its buffer,
  whose gate never holds, does nothing`.

## D551. Where instructions are selected, a kernel without a reduce has its lanes

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`, which
  upcasts an output axis for the host as for any renderer without threads.
- **tolk:** `Heuristic_host.upcast_vectors`, `Scheduler.cut`.
- **Differs:** a compiler makes vectors of the loops that a kernel of many
  independent operations, or of axes of odd lengths, keeps. Where the renderer
  selects instructions, the first takes the lanes of one register. An axis of at
  most 16 that the lanes hold is upcast whole, and the next fills the rest,
  unless a loop within it takes vectors of its own (D576). Another that the
  lanes do not divide is cut: blocks of 8 vectors, the last followed by one
  vector of the lanes left over, unless one loop over it waits for another. A
  `cut` is no `Opt.t`.
- **Reason:** (d): nothing makes vectors after selection.
  `host/multiply_add_1027` in `bench/bench_tolk.ml` measures it. A short axis
  was cut too, into one register's lanes and a rest, and each row waited for the
  one before: 3 by 3, 5 by 5 and 7 by 3 chains of 200 float32 operations took
  0.43, 0.67 and 0.91 µs, and take 0.14, the time of one chain. 1024 rows of 7
  take 0.23 of the time in float32 and 0.46 in float64, and 7 by 7 float64
  outputs 0.74. rune's `Jit/selected-series-f32-1024x7` measures it.
  3 to 11 rows around a loop that carries a value take 0.11 to 0.42.
  The costs: copies of 7 by 11 and 7 by 12 take 5 ns more, of 17 to 18, and
  float32 copies of 4097 by 7 and by 13 take 1.15, where no second axis fills
  the lanes. A scan in one kernel that stores a state of 3 to 7 float32 values
  takes 1.16 to 1.62 at two operations a step and 1.03 to 1.09 at twenty, since
  the state moves between a register's halves; it was made by hand, and states
  of 3, 5 and 7 in jera's solvers and norn's samplers take 0.97 to 1.02. arm64
  and riscv64 are not timed.
- **Pinned by:** the Postrange suite, `cut keeps the kernel's writes`; the X86,
  Arm64 and Riscv64 selection suites, `a kernel of any length computes vectors`;
  the Heuristic suite, `a host's short output axis is upcast whole, and the next
  fills the lanes` and `a host's short axis is upcast whole but around a loop of
  vectors`.

## D552. Where tolk fills vector registers, places and booleans are vectors

- **tinygrad:** `codegen/__init__.py` `do_devectorize`, which computes each lane
  apart.
- **tolk:** `Vectors.operation`.
- **Differs:** a conversion of places that are the same terms and a constant
  each, as a counter's, is computed as the terms in every lane plus a vector of
  the constants. Booleans computed lane by lane are gathered into a mask. For a
  compiler both stay lane by lane.
- **Reason:** (d): as for D551. `host/normal_f64` in `bench/bench_tolk.ml`
  measures it.
- **Pinned by:** the X86, Arm64 and Riscv64 selection suites, `a kernel of any
  length computes vectors`, their rows of places.

## D553. Instructions divide by a constant with a multiplication

- **tinygrad:** `codegen/__init__.py`, whose `DISABLE_FAST_IDIV`, 1 by default,
  holds for every renderer.
- **tolk:** `Codegen.full_rewrite_to_sink`.
- **Differs:** a renderer that selects instructions rewrites the division, and
  one whose source a compiler takes leaves it. There is no setting (D114).
- **Reason:** (d): the default leaves the rewrite to the compiler, and x86-64's
  division takes tens of cycles and has no vectors.
- **Pinned by:** the Selection suite, `an operation is what the interpreter
  computes`.

## D554. An instruction's operand may be read from its slot

- **tinygrad:** `codegen/late/regalloc.py`, which fills a register for every
  operand.
- **tolk:** `Regalloc.allocate`, `Isa.t`'s `from_memory`; `X86.on_memory`.
- **Differs:** an operand in no register is read from its slot by the
  instruction itself, if the machine has a form for it, where each register it
  could take holds a value wanted sooner, as each does where the instruction
  writes the operand's register anew. The scan orders evictions by each loop's
  end too, where the next trip reads a register before writing it.
- **Reason:** (d): a fill evicts a value of the loop that is then filled again.
  `host/sin_nested_8` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Regalloc suite, `values`, whose cover `an operand in a slot`
  counts them; the X86 suite, whose rows have their memory forms.

## D556. A loop of instructions is tested at its end

- **tinygrad:** `renderer/x86.py` `lower_range`, `lower_end`, whose loop tests
  its count first and ends in a jump to the test.
- **tolk:** `Isa.select`.
- **Differs:** the count is compared after its step, and the loop jumps back
  while it is below the bound. A loop that may run no trip is tested before its
  first too.
- **Reason:** (d): one jump a trip in place of two. `host/select_mask` in
  `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Selection suite, `a loop counts in a register`.

## D560. An x86 instruction is a row, encoded and written from the same arguments

- **tinygrad:** `renderer/x86.py` `X86Ops`, the sets of `X86GroupOp`, `encode`
  and `encodings`.
- **tolk:** `X86.rows`, `X86.assemble`, `X86.print`.
- **Differs:** an instruction is one value for each choice of its operands'
  kinds, which states them, their places in its bytes and whether the first is
  read. tinygrad names an instruction, lists in seven sets how its operands are
  read, and takes their widths from the nodes' types as it encodes. The encoder
  takes registers, addresses, integers and labels, where tinygrad's takes nodes,
  and refuses each it cannot encode: tinygrad reads an index rsp as none. The
  same rows print the listing, where tinygrad's source is the bytes in hex.
  Moves and arithmetic between general registers, small immediates, arithmetic
  on rax and shifts by one take the encoding LLVM's assembler chooses, so that
  bytes compare equal. An instruction with a VEX prefix keeps its row's opcode
  and the order of its operands, where the assembler may change either to
  shorten the prefix.
- **Reason:** (b): the suite enumerates the rows and reads their text, to hold
  each encoding to an assembler's. (e): an instruction encoded from the types of
  its nodes computes something else where one is wrong, with no error.
- **Pinned by:** the X86 suite, every test.

## D561. Instructions call a function at an address

- **tinygrad:** `renderer/cstyle.py` `base_rewrite`, whose call of a
  `NativeInfo` of no code writes C's call through a pointer, the function's
  address the first argument. `renderer/x86.py` has no rule for one.
- **tolk:** `Ops.Address`, that `NativeInfo`; `Lines.isel_matcher`, `Host.own`.
- **Differs:** the IR and the C are tinygrad's. x86-64, arm64 and riscv64 write
  the call too, as an instruction that writes every register a function may, on
  x86-64 by System V on every system, as rig calls a kernel. The frame's stack
  pointer is where a call needs it.
- **Reason:** (b): rune's `Lower_linalg.hosted` calls nx.cpu's matrix routines,
  which no object links by a symbol, from kernels in instructions.
- **Pinned by:** the Codegen suite, `a call of a function at an address keeps
  what the kernel holds`, `what is loaded before a call of an address that
  writes it is kept` and `a call of an address writes the registers it is
  passed`, with either renderer; rune's Linalg suite, which also runs with
  instructions and no compiler.

## D562. A selection by an integer comparison bounds a branch on its side

- **tinygrad:** `uop/ops.py` `UOp._min_max` (a `WHERE` spans both branches,
  but for the minimum `where(a < b, a, b)`).
- **tolk:** `Ops.vmin` and `Ops.vmax`.
- **Differs:** a selection by an integer comparison `a < b` bounds a branch
  that is `a`'s value plus a constant, neither sum wrapping, on that branch's
  side of `b`: where `a < b` holds, `a` is at most `vmax b - 1`, and where not,
  at least `vmin b`. A clamp `where (x < k) k x` is at least `k`; a remainder
  `where (x < c) x (x - c)` stays in `[0, c)`. check_oob proves a load through
  a range gated below its storage's end, and a load from a local buffer
  within its end, which tinygrad cannot. `dependent_loop_bound` renders on
  CUDA, HIP and Metal as tinygrad does; clang's keeps D151 alone.
- **Reason:** (d): an index whose lower bound is known non-negative stays in
  signed arithmetic, where one whose bound falls below 0 moves into unsigned
  arithmetic under C's rules (D342) and costs a cast at each use.
- **Pinned by:** the Ops suite's `vmin and vmax › of an integer selection by
  x < k narrow a branch that is x plus a constant to x's side of k` and `›
  hold the value of a selection by a comparison of x of x plus constants,
  each sum possibly wrapping`; the Spec suite's `bounds.golden` rows `a load
  over a guarded range` and `a load from a local buffer within its end`; the
  Symbolic suite's `random_expressions.tolk`.

## D563. A gated store is in a branch that pays

- **tinygrad:** in C, `codegen/__init__.py` `pm_linearize_cleanups`, which puts
  each gated store alone in an `if` and computes what it stores outside; in
  instructions, `renderer/x86.py` `gated_store`, which stores at an address that
  `X86Ops.CMOVNE` selects, the buffer's or scratch storage's, with no jump.
- **tolk:** `Branches.split`; `Isa.select`; `Linearizer.linearize`.
- **Differs:** a gated store of memory runs in a loop of one trip where its gate
  holds and none elsewhere, with what computes for it alone, if that is a loop
  or 64 operations. Else the branch is of those clauses of the gate that read
  from memory in the innermost loop only what the store's address does, and the
  others gate the store in it, if the branch spares more accesses of global
  memory, by the loads it leaves out and the stores it leaves without a gate,
  than its jump costs: one where a workgroup's threads may part at it, and none
  where they do not or where a workgroup is one thread, as on a host. Where none
  may part, a store of the greatest value has a branch on its place being in
  bounds, around the load of what the place holds. In no loop, that is asked of
  a workgroup's threads: whether a clause is the same for each. A loop that
  every thread of a workgroup runs alike is in the branch of the one thread that
  stores its result. Other stores are gated as tinygrad's. The stores of a loop
  share the branch of what their gates have in common, which goes around the
  loop where it does not change there. The branch is listed and given registers
  as any other loop, as an `If` and an `Endif` without a counter: an `if` in C,
  a jump in instructions, which place in it what it alone reads, constants
  included.
- **Reason:** (d): a trip whose gate fails did all the work of one whose gate
  holds, for a store that writes nothing. A branch a processor predicts costs no
  more than the selection, and one it does not up to ten times a lone store.
  `host/scatter_add`, `host/scatter_rows`, `host/scatter_most` and `host/store_mask` in
  `bench/bench_tolk.ml` measure it.
  A compiler does this for a value that one store reads, and NVRTC does not for
  a loop whose results several gated stores read, as the sum over a workgroup's
  parts that one thread stores: every thread ran it. By NVRTC on an RTX 5000 Ada
  133 of 200 recorded kernels have a branch, and take 0.83 times as long in
  geometric mean, thirteen of them at most 0.26 times; they compile in 7.2 s
  against 7.5. A `float32` product of 16x256 by 256x16 loses 3%. Timed on NVIDIA
  alone: HIP's and Metal's sources change as well, and a store that a thread's
  flag selects between is two branches in HIP too (D565), untimed.
  `matmul-float32-8x64x32` in rune's `bench/bench_rune.ml` measures it.
  Threads that part at a jump wait for each other after it. On the same GPU
  `gated-nv/steps-apart-4x256x1048576` takes 258 us with its lone stores gated
  and 323 with each in a branch. Of `last-steps`, whose threads take each jump
  alike, the branches save a fifth. Accesses of any other memory count for
  nothing: a recorded attention kernel had 30 jumps around stores to shared
  memory, which a group's threads take alike. With both kinds of jump gone, the
  largest attention kernels of two of the aion app's programs take 0.93 and 0.95
  times what they did, in tolk's instructions.
- **Pinned by:** the Branches suite (`test/codegen/late/branches`); the
  Linearizer suite, `what only a branch reads is in it`; the Selection
  suite, the kernels named `rows of … gated`.

## D565. A store of a selection is two stores

- **tinygrad:** nothing. Its compilers take the selection out of the loop.
- **tolk:** `Branches.split`.
- **Differs:** a store to memory whose value selects by clauses that its
  innermost loop does not change, or in no loop the threads of its workgroup,
  becomes a store of each side, in a branch each, if that leaves out 8
  operations of the loop's stores, or of the threads', loads included, not
  counting what the threads run together. Of several such selections the one
  that leaves out most alone splits the store.
- **Reason:** (d): both sides were computed on every trip, for one of them. A
  solver's kernels compute a step's 40 terms where a row has not converged and
  copy it where it has. `host/gather_or_nan`, `host/choose_by_flag` and
  `host/log_prob_or_inf` in `bench/bench_tolk.ml` measure it.
  C takes the split because the pass is one for every renderer, and by NVRTC
  gains nothing by it: of 200 recorded kernels it splits a store in 23, whose
  times on an RTX 5000 Ada are level but for two. One goes from 23.4, 23.7 to
  24.4, 24.5 us. Another goes from 62 to 6, where the sum of a workgroup is also
  in the branch of one thread (D563).
- **Pinned by:** the Branches suite, `a store of` and `a branch`; the Selection
  suite, the kernels named `rows of … chosen by a column`.

## D566. Where instructions are selected, comparisons lose what cancels in them

- **tinygrad:** nothing. Its compilers fold them.
- **tolk:** `Decomp_op.uncompiled_patterns`, `Decomp_op.pm_select_max`.
- **Differs:** the complement of a selection or a conversion of complements is
  the selection of what they complement. The comparison of a constant with a
  selection of constants is the selection of the comparisons, which fold. Of an
  equality of integers one selected constant is enough. A maximum stays one
  operation until they have, and is then a selection, as is the least of two
  integers, which is the complement of the greatest of their complements. The
  greatest of a maximum and one of its operands is one maximum of the same
  value. An order of two complements that is no maximum keeps its complements.
- **Reason:** (d): a sort key or a three-way comparison selects constants to
  compare them again. A maximum that was a selection by then was taken apart by
  what compared it, and computed twice where its value was read too:
  `host/first_not_positive` in `bench/bench_tolk.ml` took 1.12 times as long.
  `host/median_5` times the least of two integers.
- **Pinned by:** the Selection suite, the kernels named `64 of … of
  complements` and `… statuses of …`, and the operations named `… is less than
  …` and `MAX …`; the X86 selection suite, `an equality with a choice of
  constants is not chosen`, `an extreme that is stored and compared is not chosen
  twice` and `a maximum of a maximum and its operand is chosen once`.

## D567. A constant is read from the code, and made again rather than kept

- **tinygrad:** `renderer/x86.py`, which moves a constant into a general
  register and from there into a vector, and `codegen/late/regalloc.py`, which
  spills it as any value.
- **tolk:** `Regalloc.allocate`; the `address` of a table in `X86`, `Arm64` and
  `Riscv64`.
- **Differs:** the constants of vectors follow the code, and instructions read
  them there. An instruction that reads constants alone, as the address of a
  table, runs again where no register holds its value, or, on x86-64, the
  instruction that reads it reads the constant from memory. No constant takes a
  slot of the frame.
- **Reason:** (d): a kernel of more constants than registers stored each and
  filled it on every trip, and a short one spent as long making its constants as
  computing. `host/normal_f64` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Regalloc suite, `values`; the X86 suite, `assemble`; the
  X86, Arm64 and Riscv64 selection suites, every kernel.

## D568. Where instructions are selected, a block runs the chains that keep a processor busy

- **tinygrad:** `codegen/late/linearizer.py`, whose order is every renderer's.
- **tolk:** `Linearizer.by_need`, `Linearizer.add_control_flow`, `Isa.Holds`.
- **Differs:** between two ends of loops or branches, the lines are put in the
  order of Sethi and Ullman: each line after what computes it, of its sources the
  one that holds the most values first. A branch that gives a value, as a
  division has for its rare operands, is one line of that order, and is not
  chained to the loops beside it. A target may state how many instructions its
  processor holds while they wait, how many of them it starts a cycle, and the
  latency of each. Of the lines to list, the first are then taken whose last
  `held / starts` cycles have `held` instructions, or all. What they need from
  before those cycles is listed first, by the same rule, what must end first
  before the rest. Then they are, in one of two orders: by need, or by time, where
  lines with no cycle to spare come by the cycle by which they end, any other, or
  one that can start at once, where it is read, and stores and calls in the order
  they had by need, or in that of the graph, in which each line follows its
  sources, taken as they stand. By need, by time with the first and by time with
  the second, each replaces the one before where no file of registers then holds
  more than with that one and more than it has.
- **Reason:** (d): tinygrad's order lists the loads, then the operations, which a
  compiler orders again. Allocated as it stands, a block held every value it
  loads at once. `host/sin_nested_8` in `bench/bench_tolk.ml` measures it.
  By need alone, a chain of lines comes after another, and a processor that
  holds less than one of them runs them one at a time. `host/sin_wide`, two sines
  of 4 `float64` each, takes 1.2 times as long so listed as with the two beside
  each other. Beside each other, more chains take more registers: no more are
  than keep the processor busy.
  The order matters among lines that the processor holds whole, too.
  `host/gpt_oss_prefill_router`, whose two divisions came 100 lines apart, takes
  0.86 of the time by time, and rune's `Jit/matmul-f32-1024`, eight sums, 0.91.
  Stores by time would alternate between buffers. A kernel of jera's
  `quad-cubature-3d-4-budget-2k` took 1.4 times as long so, and as long with
  only its stores put so. A store leaves nothing held to sort it by, so they
  keep the order of the graph where registers allow. A row of one axis then goes
  up in memory, as a processor fetches ahead: of 11 `float64` under a gate, with
  its data outside the first cache, it takes 0.74 of the time that it did with
  its last 3 stored first, as by need. rune's
  `Jit/downdate-lower-float64-256x11x11`, a rank-one update of lower triangles,
  measures it. In whole programs that hold such rows, the gradient of a batch's
  log determinant and a Gaussian process of 256 chains, the gain is below noise.
  Lanes of two axes are not in the order of memory in the graph. Of 4,178
  recorded kernels 100 change: 55 have fewer stores below the one before, 117 to
  56 in all, and `91a13ebf` has 5 for none. It takes 1.34 times as long, 4 ns,
  and `271f7986` 1.17, 0.4 ns. All 100 take 1.00 (geometric mean), their data in
  cache.
  Chained, the branches of divisions run those that depend on the fewest others
  first, and no line moves past one. `Nx.betainc` on NVIDIA, 401 divisions and
  roots, then holds 253 registers and stores 491 more, for 146 and none.

  Only x86-64 states these. They are those of LLVM's model of Lunar Lake: 180
  instructions on vectors, 4 a cycle. The rule counts every instruction by them.
  On a Core Ultra 5 235, whose performance cores LLVM takes for Lunar Lake's,
  1,553 of 7,219 recorded kernels are listed otherwise than where blocks over 512
  instructions kept tinygrad's order, and take 0.85 of the time in all. 18 take
  over 1.05 times as long in each of four passes, the worst 1.18, at 1 us. Five of
  them, of 1 to 4 us and at 1.06 to 1.10, are unexplained: 5c508618, 1acdd433,
  df3ec533, 2097ecf7 and 117cf4fa. The others keep more values on the stack, as
  more chains hold them. `host/sin_nested_8` is one, at 1.06: its loop is 6%
  longer, and at 127 KB was past the 64 KB of the instruction cache before.
  Listed by time where that holds no more, 1,184 of the benches' programs of over
  1 us take 0.98 of the time that they did by need (geometric mean). 21 take over
  1.05 times as long, the worst 1.19, and 10 of them store more on the stack.
  Where both orders hold more than there are registers, the most that they hold at
  once doesn't tell which stores more: a program of jera's
  `quad-adaptive-kronrod7-100_grad` is at 1.09 for it. Why the others lose isn't
  known, `host/polar_angles` among them, at 1.07. In one of the worst, at 1.17, one
  loop loses it all, with as many instructions, and stores put back early regain a
  third.
  `matvec_f64` of `bench/bench_tolk.ml` is another, at 1.16: a sum that a loop
  keeps for its next trip is not counted, so one of its two is kept on the stack.
  Three other rules mend it: counting such a sum; taking of a row's two orders the
  one that would store less; and allocating the whole list in both, to keep the one
  with fewer lines at the stack in loops. Each changes about 1,000 programs, level
  in the mean. Of those over 1 us, 23 to 32 then take over 1.05 times as long and
  13 to 16 under 0.95. Fewer lines at the stack don't tell which order is faster:
  11 of the 23 slower by the last rule have fewer.
  Kernels listed so for other processors of x86-64 are untimed.

  arm64 and riscv64 state nothing, as neither is timed, and are listed by need.
  Such a row under a gate is still stored from its end there.
  They lose tinygrad's order past 512 instructions, which put some chains beside
  each other: long blocks may be slower there. arm64's kernels take 0.9% fewer
  instructions without it, and riscv64's with vectors 3.5%.
- **Pinned by:** the Linearizer suite, `by_need`, and `branches › it is a line of
  its block to by_need, and stays whole`.

## D569. Where instructions are selected, a division by a power of two is a product

- **tinygrad:** `codegen/__init__.py`, which leaves a float's division by a
  constant to the renderer.
- **tolk:** `Decomp_op.late_patterns`, by `~fast_idiv`.
- **Differs:** a float divided by a power of two whose reciprocal the type holds
  is multiplied by that reciprocal. The result is the same, bit for bit.
- **Reason:** (d): a division takes three to four times a product, and no compiler
  after tolk makes one of the other. `host/eighths` in `bench/bench_tolk.ml`
  measures it: 1.4 times as long divided. A GPU has no division at all, and
  takes an estimate, some ten more instructions and a branch
  (`gated-nv/eighths-32x4194304`, on an RTX 5000 Ada: 21.6 us as products, 69.6
  divided).
- **Pinned by:** the Selection suite, the operations named `FDIV by 2^…` and `a
  division by a power of two is a product`.

## D570. Where instructions are selected, a shift whose low bits are kept is as narrow

- **tinygrad:** `uop/symbolic.py`, which shifts in the type a shift is written in.
- **tolk:** `Decomp_op.uncompiled_patterns`.
- **Differs:** lanes of a narrow integer that are widened, shifted by a constant
  and cast back to a narrow type are shifted in that type.
- **Reason:** (d): lanes of 8 bits decoded in 32 took four registers and as many
  shuffles to come back, and Clang did this for the C renderer.
  `host/decode_2_bits` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Selection suite, the operations named `SHL by … in 32
  bits to …` and `SHR by … in 32 bits to …`.

## D571. A signed division by a constant multiplies too

- **tinygrad:** `codegen/decomp/op.py`, `fast_idiv`, which leaves a dividend that
  can be negative to the compiler after it.
- **tolk:** `Decomp_op.fast_idiv`, `Decomp_op.late_patterns`.
- **Differs:** a dividend that can be negative is multiplied as it is where 32
  bits, or its type if wider, hold the product, and the quotient of a negative
  dividend, which the shift rounds down, gains one. Where they don't hold it,
  the multiplier less the power of two above it is multiplied, and the dividend
  added before the last shift. An int32 that neither serves is multiplied in 64
  bits, and the high half of the product shifted in 32, as AVX2 has no signed
  shift of 64 bits. An int64 of any magnitude is still divided by the
  instruction that divides. A remainder by a power of two is the low bits of the
  dividend, biased as its quotient biases it, less the bias. The bias is chosen
  in the dividend's type, where tinygrad chooses it between weak constants,
  which int32 computes. A division by a negative constant, but for the type's
  least value, is by its magnitude, and its quotient negated.
- **Reason:** (d): D553's. In `bench/bench_tolk.ml`, `host/remainder_100_i8`
  times the product and `host/remainder_200` the high half. An int8 multiplied in
  int16 is faster on x86-64 and up to 1.3 times slower on an NVIDIA GPU, so one
  width serves every target.
- **Pinned by:** the Decomp_op suite, `fast_idiv x d rounds a dividend of any
  sign towards zero`, `fast_idiv divides every int8 by every positive one but
  the powers of two`, `fast_idiv divides at the bounds of a dividend that can be
  negative`, `a remainder by a power of two is low bits, at every int8` and `a
  division by a negative int8 is by its magnitude`; x86's Selection suite, `a
  quotient and a remainder by one negative constant divide once`; the Codegen
  suite, `in instructions, by -3 multiplies and shifts as by 3`; the Selection
  suite, the operations named `TRUNCDIV by …`.

## D572. Where instructions are selected, a reduction of integers unrolls two vectors

- **tinygrad:** `codegen/opt/heuristic.py`, which unrolls a long reduction by 4
  where 4 divides its length, and keeps the whole loop elsewhere.
- **tolk:** `Heuristic_host.unrolled_lanes`, `Heuristic_host.cut_long_reduce`,
  `Scheduler.cut_reduce`.
- **Differs:** where a kernel's reductions combine integers or booleans in any
  order (D736), the unroll takes the lanes of two registers where they divide the length,
  or half as many, down to 4. Lanes with running values of their own must fit the
  registers together, where a loop has several. An axis longer than 32 values
  that 4 does not divide is cut, and its last values reduced by a loop of their
  own. The cut is no `Opt.t`.
- **Reason:** (d): Clang made vectors of the loops left, of any length, and
  unrolled them. The greatest of 201 values took 21 times its time.
  `host/most_201` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Postrange suite, `cut_reduce keeps the kernel's writes`; the
  X86, Arm64 and Riscv64 selection suites, `a reduction of any length combines
  vectors`.

## D573. Where tolk fills vector registers, a vector holds lanes stored together

- **tinygrad:** `codegen/__init__.py` `build_range_map`, which orders the vector
  axes as the kernel's ranges first stand in it.
- **tolk:** `Codegen.build_range_map`.
- **Differs:** in a kernel without a reduce, the vector axes stand by how far a
  step of each moves the store that it moves least, the farthest first. One that
  moves no store by a constant comes before the others, and axes as far as each
  other keep tinygrad's order.
- **Reason:** (d): Clang moves a permutation of every operand and of the result
  out of a computation, and nothing does after selection. `host/complex_rows` in
  `bench/bench_tolk.ml` measures it, 1.2 times as long in tinygrad's order.
  Where the axis of consecutive stores is shorter than a register, the next
  nearest fills it: a vector of 8 lanes holds two whole matrices of 2 by 2,
  where it held a row of each of four. `host/covariances`, 1,000 such matrices,
  takes 0.78 of the time so. 2,000 are past the first cache and take 0.97, and
  in rune a call of 2,000 or of 20,000, which threads share, takes as long as
  before.
  Of 4,178 recorded kernels, against an order that only puts the axis of
  consecutive stores last, 54 change on x86-64, 33 on arm64 and 53 on riscv64
  with vectors. Their lines, weighed by the loops that hold them, go from 25,971
  to 24,122, from 22,989 to 22,729 and from 40,020 to 35,442. On one core of a
  Core Ultra 5 235 the 54 take 0.84 of the time (geometric mean), one of 1.5 us
  0.64. Three are over 5% slower: `26338374`, 1.09 times at 65 ns, `453024a3`,
  1.18 at 4.5 ns, and `05331564`, 1.12 at 1.7 ns. The first two read a buffer
  along another axis than they store. That alone doesn't explain it, as the
  first and the third have fewer instructions than before, 79 for 88 and 35 for
  39. By lines the third is the worst on riscv64, 86 for 66, which is not timed.
  With several stores the nearest decides. The sum of an axis's distances would
  let a far store undo a near one. A vote of each load and store changes 5
  kernels on x86-64 from this order: `e193e245` has 6% fewer lines by it,
  `82f5de50` 3% more.
  A reduce may read its operands along another axis, so a kernel with one keeps
  tinygrad's order. Ordered so too, 277 change on x86-64, 126 to more lines and
  119 to fewer. They are not timed.
- **Pinned by:** the X86, Arm64 and Riscv64 selection suites, `a vector holds
  lanes a store writes at consecutive addresses`.

## D574. A bitcast between integers of one size has its source's bounds

- **tinygrad:** `uop/ops.py` `_min_max`, which gives each bitcast its type's
  bounds, and `uop/symbolic.py` `parse_valid`, by which `bitcast x < c` bounds
  the bitcast alone.
- **tolk:** `Ops.vmin` and `Ops.vmax`; `Symbolic.uop_given_valid`.
- **Differs:** the bounds of a bitcast between integers of one size are its
  source's where its type holds them. A signed integer as an unsigned one of its
  size or a wider one, by a bitcast or a cast, is bounded from 0 too where the
  unsigned one is below a constant that the signed type holds. A bound on an
  integer cast to a type that holds it is one on the integer.
- **Reason:** (d): a masked read of `nx` compares a position's bits as an
  unsigned integer to the size, and clamps the position. The clamp was kept under
  the mask, two comparisons and two selections a lane, which Clang dropped.
  `host/masked_take` in `bench/bench_tolk.ml` measures it: 1.5 times as long with
  the clamp. A position known from 0 when the mask is made has the mask compare a
  cast of it (D647), and is unbounded once a kernel loads it.
- **Pinned by:** the Ops suite, `are those of the integer a bitcast reads, where
  both types hold them`; the Symbolic suite, `assumes a signed integer from 0
  where its unsigned bits are below`, `assumes what a bound on an integer cast
  to an unsigned type says` and `keeps a clamp's value under a bound on an integer
  in any type`; the goldens whose `.tolk` names D574.

## D575. Where instructions are selected, light kernels take four vectors

- **tinygrad:** no counterpart: its heuristic upcasts no kernel without a reduce
  but its masked axes and its last axis by 4.
- **tolk:** `Heuristic_host.upcast_vectors`.
- **Differs:** a kernel without a reduce whose values are each a copy, a constant or
  one chain of operations takes the lanes of four registers, unless it reads at
  positions it loads. An axis not taken whole (D551) is cut by the most lanes it
  is longer than, where they do not divide it.
- **Reason:** (d): Clang unrolls such loops four times. One vector a trip spends as
  long on the loop as on the copy: a fill of 10,000 bytes took 3.6 times Clang's
  time. Lanes read at loaded positions gain nothing and hold registers.
  `host/zeros_10000` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the X86, Arm64 and Riscv64 selection suites, `a copy takes four
  registers a trip`.

## D576. Where tolk fills vector registers, loops that only store take vectors

- **tinygrad:** no counterpart: a kernel's optimisations give lanes to one of
  its loops, and none to a range that is no axis of it. The compiler makes
  vectors of the others.
- **tolk:** `Store_lanes`.
- **Differs:** a loop whose trips threads cannot share, of a constant number of
  trips that stores consecutive elements, of one buffer or of several, computed
  from elements loaded the same way, from buffers it does not store or the place
  it writes, takes a register's lanes a trip, and the trips left over a loop of
  their own, which reads and writes its storage after the loop of vectors:
  where a trip updates what it stores, each of the two loads what the other
  stores, and `Order.loads_first` has no order for them.
- **Reason:** (d): nothing makes vectors after selection. An attention that fills and
  copies its 64 outputs so took 8.5 times Clang's time, and a loop of lanes copies
  its carries so each trip. A solver's step over lanes that stop apart is several
  such loops, of which one took lanes: 9.3 times Clang's time, and 1.07 with each.
  `host/loop_of_rows` and `lanes/heun-64` in `bench/bench_tolk.ml` measure it.
- **Pinned by:** the Store_lanes suite; the X86, Arm64 and Riscv64 selection
  suites, `a loop that only stores takes vectors`; the Selection suite, the
  kernels named `loops of rows of …` and `a loop writes what its trips do in
  turn`.

## D577. What is left of a store that writes nothing holds nothing it read

- **tinygrad:** `uop/symbolic.py`, where a store to no place becomes an `AFTER`
  of a `NOOP` that waits on its sources, and an `AFTER` or a `SINK` of that takes
  over the sources; `pm_clean_up_group_sink` in `codegen/__init__.py`'s passes.
- **tolk:** `Shape.idle`, which `Shape.pm_data_invalid` and `Symbolic.sym` make
  of such a store; `pm_data_invalid`'s rules for the end of nothing, and for an
  `AFTER` of it.
- **Differs:** the store becomes a `NOOP` where it stood, after the effects
  before it and in the trips it ran in, and its loads and its address go. In a
  schedule, what follows waits for the states the store read, as in tinygrad,
  and the storage it names keeps its state. The end of a `NOOP`, or of a group
  of them, is a `NOOP` after those effects and the ones that its ranges' sizes
  wait for, in the loops around it, ended over those of the ranges that an
  effect runs in, under `symbolic_simple` too. tinygrad drops the effects that
  the sizes wait for.
- **Reason:** (e): a sink that took over a load or an address of a loop's trip
  left the loop open, and the kernel was refused. A group of effects takes them
  over in any pass that simplifies, so the store never holds them.
- **Pinned by:** the Shape suite, `a store to an invalid index is a no-op in its
  trip, after the states and effects before it` and `the end of nothing is
  nothing, and nothing waits for it`; the Schedule suite, `names no writer of
  its storage, whose state after it is`; the Selection suite, the kernels named
  `… stored outside` and `… kept`; the Codegen suite, `nothing is left of a
  store that no trip reaches`, `nothing is left of what a store that no trip
  reaches read` and `the effects that the length of a loop of no effect waits
  for stay`, its laws `a trip's statements run in turn` and `a nest of loops
  stores what its trips do`; the Store_lanes suite, `a copy beside a store that
  writes nothing`.

## D578. An access at no place is dropped through a shrink too

- **tinygrad:** `uop/symbolic.py` `pm_data_invalid`, which folds a load and a
  store whose `INDEX` is invalid.
- **tolk:** `Shape.pm_data_invalid`.
- **Differs:** so is one through a `SHRINK` at an invalid place, whose load is 0
  in each lane.
- **Reason:** (e): memory coalescing addresses several lanes by a `SHRINK`. Where
  its gate folded to false after that, the place was rendered, and the kernel
  refused.
- **Pinned by:** the Codegen suite, `nothing is left of a store that no trip
  reaches`, its 2 constants.

## D579. A bound in a loop of no trips is within any axis

- **tinygrad:** `uop/ops.py` `UOp._shape`, which raises for a `SHRINK` whose
  bounds may leave their axis.
- **tolk:** `Shape.shape_opt`, for a `PAD` and a `SHRINK`.
- **Differs:** a bound that a loop of no trips computes is taken to fit.
- **Reason:** (e): where the condition that a store was split by (D565) folds to
  false, the branch is a loop of no trips. The least value of its counter is
  past the greatest, and so were the bounds computed from it.
- **Pinned by:** the Selection suite, the kernels named `… gated by their
  choice of 40 terms`.

## D580. An x86-64 boolean is 0 or 1 in its whole register

- **tinygrad:** `renderer/x86.py` `isel_matcher`, whose `X86Ops.SETL` and its
  like write the low byte of a register, and whose readers compare that byte or
  extend it.
- **tolk:** `X86.renderer`.
- **Differs:** the register is cleared before `setcc`. A boolean is then an
  integer and a mask without `movzx`, its negation is `xor` by 1, and the
  conjunction of two is tested by `test`.
- **Reason:** (d): `setcc` waits for whoever wrote the rest of the register, so a
  loop's trips waited for each other where nothing in the kernel makes them.
  `host/binary_search` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Selection suite, `an operation is what the interpreter
  computes` and the kernels named `… between bounds`.

## D641. A riscv64 kernel is compiled without relaxation or jump tables

- **tinygrad:** `runtime/support/compiler_cpu.py`: `-march=rv64g` alone, whose
  objects hold a relocation that lets a linker shorten each address and call,
  and two for each entry of a jump table, whose difference it is.
- **tolk:** `Compiler_cpu`: `-mno-relax` and `-fno-jump-tables` too.
- **Differs:** the object holds the relocations that fill in an address, which
  are those `Rig.Image.load` links, and no other.
- **Reason:** (b): `Rune.jit` on a riscv64 host.
- **Pinned by:** `Tolk.Compiler_cpu › flags › another machine under LLVM 18
  takes its own arguments alone:` (its riscv64 row) and `objects › a switch on
  riscv64 takes no relocation rig does not link`.

## D642. A riscv64 kernel names no extension its Clang refuses

- **tinygrad:** `runtime/support/compiler_cpu.py`: the arch's features as they
  are, in `-march`.
- **tolk:** `Compiler_cpu.flags` (`fixed`, `unnamed_extensions`).
- **Differs:** `-march` leaves out `zvfhmin` under LLVM 17, and `zvfh` too under
  LLVM 16, Apple's Clang and one of unknown release, which end a compile that
  names them. Vectors of halves are computed lane by lane there, by Zfh or
  Zfhmin, with the same values.
- **Reason:** (b): `Rune.jit` under Clang 16 and 17 on a riscv64 host whose
  processor has Zvfh, which its arch states.
- **Pinned by:** `Tolk.Compiler_cpu › flags › a riscv64 arch's half vectors are
  named to a Clang that has them:`.

## D643. An instruction may write apart from what it reads

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, where an
  instruction's result may take the register of any operand that it reads last.
- **tolk:** `Regalloc.allocate`, `Isa.t`'s `writes`.
- **Differs:** an instruction may say that its result is in no register it
  reads. Its operands then stay live until it has written.
- **Reason:** (e): riscv64 refuses a vector that is widened or gathered into a
  register it is read from.
- **Pinned by:** the Regalloc suite, `values`, whose lists have such an
  instruction; the Riscv64 suite, `refuses a result over an operand where the
  manual does`, which each kernel of the selection suites passes.

## D645. A selection or a boolean that folds keeps its shape and type

- **tinygrad:** `uop/symbolic.py` `symbolic_simple`, where a selection between
  equal values is that value, one by a constant the branch it picks
  (`fold_const_where`), and `x & c` or `x | c` the constant `c` where it
  decides.
- **tolk:** `Shape.symbolic_simple` (`Shape.in_shape_of`,
  `Shape.fold_const_where`).
- **Differs:** a value that lacks lanes the selection or the boolean operation
  has is expanded to its shape, so that a sum over those lanes still adds each
  of them, and a reshape of them still has them. The branch that a constant
  picks from a selection of a committed type is committed to that type, whatever
  it is, where tinygrad commits a constant only.
- **Reason:** (e): where only the condition or the other branch indexed by an
  expanded axis, such a sum was wrong, or its kernel refused; a condition that
  folded to its constant in lanes refused (`cannot reshape () to (16, 1)`). A
  weak value left in a committed selection's place has no width, which a bitcast
  of it needs.
- **Pinned by:** the Shape suite, `a selection that folds keeps its shape`, `a
  selection by a constant keeps the selection's type` and
  `a boolean that folds to its constant keeps its shape`, and the Selection
  suite, `a sum selected by a load of no element` and `a condition that
  folds`.

## D646. A launch computes a kernel's values in its types

- **tinygrad:** `uop/ops.py` `UOp.sym_infer`, which renders the expression as
  Python and evaluates it on Python's integers, of any size.
- **tolk:** `Shape.sym_infer`, `Shape.sym_compile` and `Shape.sym_compile_z`.
- **Differs:** a kernel's value, as a loop's trips, takes each node's value in
  its type: an integer of committed width wraps at it, as the kernel's
  instruction does, and a weak integer stays exact. A count, as an estimate,
  stays exact in every type, and a bitcast in it reads the bits its operand's
  type holds.
- **Reason:** (e): where an `int32` wraps in a kernel, as `v + 2^31 - 3` does,
  the exact value is not the kernel's, and a bitcast of it to `uint32` raised
  at launch. Estimates keep tinygrad's form, in the kernel's types, whose
  products pass 2^31.
- **Pinned by:** the Shape suite, `an integer of a committed width wraps at
  it, as a kernel's does` and `a count is exact in any type, and a bitcast
  reads its bits`.

## D647. A bitcast between integers that keeps the value is a cast

- **tinygrad:** `uop/symbolic.py`, which keeps every bitcast.
- **tolk:** `Shape.symbolic`.
- **Differs:** a bitcast between integers of one size, of a value that both types
  hold, is a cast, which folds with the casts around it.
- **Reason:** (d): an `int64` narrowed to `int32` by its bits is a cast, a
  bitcast, a cast and a bitcast. A loop's count passed through them was no longer
  known to be one, so a sum over it did not collapse, and lanes were narrowed
  through 64 bits. `host/first_row` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Shape suite, `a bitcast between integers that keeps the value
  is a cast`.

## D648. Where tolk fills vector registers, every reduction runs along its lanes

- **tinygrad:** `codegen/__init__.py` `lower_reduce`, which combines the lanes
  one by one, each a value of the output's shape, and `do_devectorize`, which
  then makes each operation one for each element of the output.
- **tolk:** `Unrolled.reduce`, `Unrolled.widest` (`Unrolled.in_vectors`).
- **Differs:** what D188 has a sum of products do on vectors, any reduction to at
  least 4 lanes does: each step combines a vector of them, along their widest
  axis. Lanes narrower than a register that would gather what they read are
  computed whole, and each step takes its own from them, unless the sum fuses
  products that no selection holds (D25). The lanes of a running sum, which leave
  out different elements, are combined one by one, as each goes on from the one
  before.
- **Reason:** (d): nothing makes vectors after selection, so each lane was a chain
  of scalars. `host/invert_permutation` in `bench/bench_tolk.ml` measures it: 5
  times as long lane by lane. That gathered lanes are computed whole is fitted to
  reductions of flags over 4 rows of float64 values: in runs, `host/rows_flagged`
  takes 2.1 times as long on a Core Ultra 5 235. It costs two log densities of
  rows of 8 float64 values, `host/log_prob_or_inf` and the same with a location
  that is no product: with neither this nor `Unrolled.in_runs` (D141) they take
  0.64 and 0.68 times as long. The exception is fitted to products of `bfloat16`
  and `float16`.
- **Pinned by:** the Selection suite, the kernels named `columns of`, `columns
  apart of`, `running rows of` and `windows of`.

## D649. Where instructions are selected, a multiply-add takes opposites

- **tinygrad:** `codegen/decomp/op.py` `get_late_rewrite_patterns`, which makes
  an `Ops.MULACC` of a product and a sum where a renderer has one.
  `renderer/x86.py` has none.
- **tolk:** `Selection.negation_of_bits` and `Selection.multiply_add`; the
  multiply-adds of `X86`, `Arm64`, `Riscv64`, `Nvidia` and `Amd`.
- **Differs:** a multiply-add whose factor or term is an opposite is the
  instruction that negates the product or the term. NaNs may differ in their
  sign.
- **Reason:** (d): the opposite was an instruction and a register for its
  constant. `host/tanh_4096` in `bench/bench_tolk.ml` measures it: 1.07 times as
  long.
- **Pinned by:** the Selection suite, the operations named `MULACC … of`; the
  X86, Arm64, Riscv64 and Amd suites, the encodings.

## D650. A gated load takes a selection's other value only where it is one to read

- **tinygrad:** `codegen/late/gater.py` `pm_move_gates_from_index`, where a
  selection between a load and any value under the load's own gate is the load
  with that value for its alternative.
- **tolk:** `Gater.pm_move_gates_from_index`.
- **Differs:** the selection stays where its other value is `Invalid`, and its
  gate moves onto the access that it is the index of. It stays too where the
  other value has another shape than the load.
- **Reason:** (e): an access whose index held an `Invalid` lost its gate, and no
  target renders an `Invalid`, so the kernel was refused. tinygrad has dropped
  the inner load's gate before (D138). A load of one element with an alternative
  of several lanes, a row's element where an unrolled column's stand beside it,
  is one that C refuses and that tolk's instructions computed wrong.
- **Pinned by:** the Gater suite (`test/codegen/late/gater`): `leaves no invalid
  value in the address of an access of one index`, `keeps each load's value and
  each store's writes`, `keeps each lane of a selection between a gated load and
  another value` and `moves.golden`; the Codegen suite, `an element at a place
  read under the element's gate is`.

## D655. Where instructions are selected, comparisons joined select in turn

- **tinygrad:** `renderer/x86.py`, which puts each comparison in a register,
  joins them there and tests the result.
- **tolk:** `Selection.in_turn`, in the `computed` of `X86` and `Arm64`, with
  the `by_flags` of each.
- **Differs:** a scalar chosen by several comparisons joined by `and` or `or` is
  chosen by one, one of whose sides is chosen by the next, where nothing else
  reads the condition, no loop holds it, and the selection made still reads
  flags: on x86-64, one of constants chosen by floats is in a vector register.
- **Reason:** (d): a selection reads the flags that a comparison sets.
  `host/wrapped_axpy` and `host/grid_cells` in `bench/bench_tolk.ml` measure it:
  1.3 and 1.2 times as long.
- **Pinned by:** the Selection suite, the kernel `24 elements at places chosen
  by comparisons` and the selections by comparisons of floats; the X86 and
  Arm64 selection suites, `selections share a condition, and one alone selects
  in turn`.

## D656. A quotient by a power of two adds nothing to a number that is not negative

- **tinygrad:** `codegen/decomp/op.py` `get_late_rewrite_patterns`, which shifts
  `x + (c-1 if x < 0 else 0)`, with the condition a constant where the bounds of
  `x` decide it.
- **tolk:** `Decomp_op.late_patterns`.
- **Differs:** where `x` is never negative, `x` itself is shifted.
- **Reason:** (d): the zero is committed to the type of `x` before it folds, and
  the sum stays. C compilers drop it, and nothing does where tolk selects
  instructions. `host/binary_search` in `bench/bench_tolk.ml` measures it.
- **Pinned by:** the Decomp_op suite, `late_cdiv_shr.golden`,
  `late_cdiv_shr_fast_idiv.golden` and `late_cdiv_shr_fast_idiv_narrow.golden`.

## D657. A truncating division folds where a floor division does

- **tinygrad:** `uop/symbolic.py` `symbolic_simple`, which folds a floor
  division by 1, and a floor division or remainder whose bounds meet, alone.
- **tolk:** `Shape.symbolic_simple`.
- **Differs:** a truncating division by 1 is its dividend too, and a truncating
  division or remainder whose bounds meet is that constant: `x rem 1` is 0.
- **Reason:** (d): rune's integer division truncates, and nothing folds it where
  tolk selects instructions.
- **Pinned by:** the Shape suite, `x + 0, x lxor 0, x lor 0, x lsl 0, x lsr 0, x
  * 1 and x // 1 are x` and `symbolic_simple folds a node whose bounds are equal
  to that constant`.

## D651. A test that a constant divides an index compares two parts of it

- **tinygrad:** `uop/divandmod.py` and `uop/symbolic.py`, which compute the
  remainder and compare it with 0.
- **tolk:** `Shape.pm_multiples`, once a kernel's lanes are chosen
  (`Codegen.full_rewrite_to_sink`).
- **Differs:** where an expression congruent to the index reaches one multiple
  of the constant, the test is that the terms it adds equal those it takes away.
- **Reason:** (d): the places of an identity matrix's ones are such a test.
  `host/identity_16` in `bench/bench_tolk.ml` measures it: 3 times as long.
- **Pinned by:** the Shape suite, the group `pm_multiples`.

## D652. Where tolk fills vector registers, places are compared as vectors

- **tinygrad:** `codegen/__init__.py` `do_devectorize`, which makes an operation
  on a vector one operation a lane, of places and their comparisons too.
- **tolk:** `Vectors.masks`, once types are settled.
- **Differs:** the lanes of a vector of booleans that compare a counter and a
  constant each are one comparison of vectors, unless a gate reads one too.
- **Reason:** (d): each lane was moved to a vector register, compared there and
  joined to the others. `host/identity_16` in `bench/bench_tolk.ml` measures it:
  1.6 times as long.
- **Pinned by:** the Selection suite, the kernels named `where i`.

## D653. A reduction is cut where its value's comparisons turn

- **tinygrad:** `codegen/simplify.py` `pm_reduce_collapse`, whose rules take a sum
  of a value selected where the range is below a bound, at or above one, or
  between two. The bounds may be symbolic.
- **tolk:** `Simplify.cut_at_turns`, in `Simplify.pm_load_collapse`.
- **Differs:** a reduction whose value only compares the range's count with
  constants, by any comparisons, equalities among them, becomes the reductions
  of at most 4 pieces, in each of which the value is constant, so that no loop
  is left. It may be a maximum or an integer product as well as a sum. A float
  product keeps its loop, as a piece raised to its size overflows at ordinary
  values, and so does a value invalid in some trips. The sums of
  `pm_reduce_collapse` stay, for their symbolic bounds, which no constant
  orders.
- **Reason:** (d): the greatest of a step's error and of -inf at every other step
  ran the whole loop. `host/first_of_2000` in `bench/bench_tolk.ml` measures it:
  470 times as long. Clang folds such a loop itself.
- **Pinned by:** the Simplify suite, the group `pm_load_collapse`, `keeps a
  reduction of comparisons and leaves no range`, `keeps a float reduction of
  comparisons` and `a float product with a factor 0 is 0 where its others
  overflow`; the kernels `invalid_lanes` that `test_codegen.ml` records.

## D682. A register is a run of units, in one of several files

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, whose
  registers are whole, of one file, and spill to the stack.
- **tolk:** `Regalloc.allocate`; `Isa.reg`, `Isa.part`, `Isa.result`,
  `Isa.join`, `Isa.listed` and `Isa.t`'s `files`.
- **Differs:** a register may be several units in a row, which are read,
  written and stored one by one; where one goes fixes the others. A run starts
  at a multiple of the power of two that holds it. A join is a copy of several
  operands, and what computes one writes it in its unit where it can take that
  unit's places and leaves enough to the other registers of any line. Each file
  is allocated in turn and overflows into the frame, into a register of a later
  file, or nowhere, which refuses a list that needs more. What the ways to the
  end of a branch would leave in two places leaves its register instead, so a
  branch may write a register that was written before it. x86-64, arm64 and
  riscv64 have one file, which overflows into the frame.
- **Reason:** (b): `Rune.jit` on a GPU without its vendor's compiler (`Nvidia`,
  `Amd`). A number of 64 bits takes two of its registers in a row, and
  its predicates and scalars cannot be stored in memory.
- **Pinned by:** the Regalloc suite, `runs` and `lists of runs`, whose lists
  have runs of one to four units, physical runs on lines of their own, loops,
  branches that write what is read after them, and predicates that overflow
  through scalars into integers; the Allocation suite; the Isa suite, `runs`;
  `test/renderer/nvidia/test_allocated.ml`, whose kernels run on a GPU.

## D700. A target may divide and take roots from seeds

- **tinygrad:** `codegen/decomp/op.py` and `codegen/decomp/transcendental.py`: a
  target without `FDIV` keeps its reciprocals, and one without `SQRT` takes a
  root as `xpow(d, 0.5)`. An integer's `TRUNCDIV` and `TRUNCMOD` are left to the
  target.
- **tolk:** `Exact.lower`, which `Codegen` runs for a renderer with
  `Renderer.seeds`.
- **Differs:** a quotient, a reciprocal and a root are computed from the
  processor's estimates of `1/x` and `1/sqrt x` and from multiply-adds, rounded
  once, subnormals kept. Operands near the ends of the exponent range, and zeros,
  infinities and NaNs, are computed in a loop of one trip or none. An integer
  quotient is truncated from the estimate of `1/x` in float32 and corrected by
  its remainder. `Nvidia` and `Amd` have seeds, and the C renderers keep their
  compilers' division.
- **Reason:** (e): a GPU has no instruction that rounds a quotient or a root
  once, or that divides integers, and a power is not a root rounded once.
- **Pinned by:** the Exact suite (`test/codegen/decomp/exact`), against the
  host's operations, and `Bigint`'s for integers: with seeds as wrong as
  `Renderer.seeds` allows on the host, with NVIDIA's on CUDA, and in the
  instructions of `Nvidia` and of `Amd`.

## D722. A reduction read through padding is stored

- **tinygrad:** `codegen/rangeify.py` `count_uses`, where a padding is one use
  of its source, as a reshape is.
- **tolk:** `Rangeify.count_uses` (`Padded`).
- **Differs:** a reduction that one value reads, through elementwise operations
  and movements, under a padding to at least twice the padding's source takes a
  removable stage. `Fusion.stays_stored` then decides it as any other: it is
  stored where it reduces storage, and computed where it is read if its index
  reads each element at most once, as where the padding is cropped again.
  tinygrad computes it at every output of the padding, its loads gated. The
  bound of twice is the one `count_uses` has for a broadcast. A padding to
  fewer, and an elementwise value under any padding, are as in tinygrad:
  weighed as a broadcast's, a sum's cheap padded operand and an exponential
  that padding only strides would each be stored.
- **Reason:** (d): the tail of a running operation (D194), up to 15 elements,
  was reduced again at each output. On one P core of mochi, under load 78,
  float64 sums of 100 rows of 3103 terms, as norn's nested sampling takes, run
  in 0.61 ms against 2.78 in machine code and 0.36 against 0.85 by Clang;
  float32 sums of 4096 rows of 31 in 0.24 ms against 0.41 and 0.21 against
  0.29. At 17 terms, whose tail is one, the times are within 6%.
- **Pinned by:** the Rangeify suite's `get_kernel_graph › reductions read
  through padding` and `normed_vecmats` kernel golden (the second product,
  padded to 3 times its columns, stored); rune's `Lower_reduce › work › a
  running sum loads at most twice what one of the next multiple of 16 terms
  does`; rune's bench rows `Jit/cumsum-float32-4096x31` and
  `Cuda/cumsum-float32-4096x31`.

## D723. Two ranges merge where their sizes' product counts their steps

- **tinygrad:** `codegen/simplify.py` `merge_ranges`, which multiplies any two
  sizes.
- **tolk:** `Simplify.pm_simplify_ranges`.
- **Differs:** two ranges merge only if neither size can be negative nor is
  known to be 0, and their greatest product fits a 64-bit integer and the
  sizes' type.
- **Reason:** (e): sizes read from memory. Of -7 and -1, the merged loop runs 7
  steps where the two run none, and stores outside its buffer. Of a known 0, the
  quotient and remainder by 0 fold to 0, no range is left and the store runs
  once. Two `int32` sizes of 100,000 multiply past `int32`.
- **Pinned by:** the Simplify suite's `pm_simplify_ranges`: ranges that merge,
  whose sizes may be negative, that are known to run no trip, and whose
  sizes' product may leave their type.

## D724. A reduction counts its steps as a number

- **tinygrad:** `codegen/simplify.py` `reduce_unparented` and
  `pm_reduce_collapse`, which multiply the value by the sizes, or raise it to
  them, in the wider of the two types.
- **tolk:** `Simplify.pm_reduce_unparented` and `Simplify.pm_reduce_collapse`.
- **Differs:** a size counts as a weak integer, and as 0 where it is negative,
  so that the reduction stays in its own type. Sizes that are no constants fold
  one after the other, where their product could pass 64 bits.
- **Reason:** (e): sizes read from memory. A `uint32` product over an `int32`
  size is computed in `int64`, which does not wrap, and a comparison after it
  reads the high bits; two negative sizes make a positive count, where the
  reduction is its identity.
- **Pinned by:** the Simplify suite's `pm_reduce_unparented › a reduction keeps
  its value and type at any sizes` and `pm_reduce_collapse › a selected sum
  keeps its value and type at any size`.

## D725. A kernel's loops have an identity each

- **tinygrad:** `codegen/__init__.py` `full_rewrite_to_sink`, which lowers two
  ranges of one argument as they are. It numbers each range of a body that it
  makes a function (`uop/ops.py` `pm_renumber_slots`). Where their bounds fold
  to the same trips they are one node, and an assertion refuses the kernel
  (`codegen/late/linearizer.py` `add_control_flow`). It lowers a range that
  nothing ends too, and renders C without the loop's closing brace.
  `codegen/gpudims.py` `get_grouped_dims` numbers the ranges of workgroups and of
  threads by their axis, from 0 each, as another loop may be.
- **tolk:** `Own_ranges.clash`, at the start of `Codegen.full_rewrite_to_sink`,
  and `Own_ranges.check`, before `Gpudims.pm_range_to_special`;
  `Gpudims.grouped_dims`.
- **Differs:** a kernel two of whose ranges have one identity is refused,
  whatever their axis types, naming the kernel, the identity and the bounds. So
  is one that leaves a range other than of lanes open, and one that lowering
  leaves with two of one identity or with a range that has not exactly one end,
  under `SPEC=0` as well. The hardware ranges of `Gpudims` have -1 or -2
  before their axis, which still names their index: no loop's identity starts so.
- **Reason:** (e): a range's index is named by its identity, so where one such
  loop is inside the other, the source reads the inner's index for both, and in
  instructions the two loops' branches take one label. Where the bounds fold to
  the same trips, the two are one loop, which stores part of what it should. An
  axis type doesn't tell two apart, as
  `Postrange.Scheduler.convert_weak_to_global` changes it. A range of two ends
  would start after the first of them.
- **Pinned by:** the Codegen suite's `full_rewrite_to_sink › a kernel two of
  whose loops have one identity is refused` and `› a kernel that leaves a loop
  open is refused`, the Own_ranges suite's `check`, and the Gpudims suite's
  `gives each hardware index an identity that no other loop has`, whose goldens
  are read with the axes alone.

## D726. A rewrite is bounded by the graph it is given

- **tinygrad:** `uop/ops.py` `RewriteContext.unified_rewrite`, which refuses a
  stack of more than `REWRITE_STACK_LIMIT` entries, and follows a node's
  rewrites before its sources until one comes back.
- **tolk:** `Ops.graph_rewrite`.
- **Differs:** the work list may hold an entry for each node of the graph given,
  and `REWRITE_STACK_LIMIT` more. The rewrites that follow each other at one
  node before its sources are bounded alike.
- **Reason:** (b) and (e). Raven's benches compile a float64 kernel of 2,641
  divisions, whose selection into NVIDIA's instructions passes 250,000 entries
  and settles. A rule before the sources that makes a new node at each rewrite
  never comes back to one, and runs without end in tinygrad.
- **Pinned by:** the Ops suite's `graph_rewrite › rewrites a graph of more nodes
  than rewrite_stack_limit` and `rejects a rule that makes new nodes without
  end`.

## D727. Lanes repeat a value that they only order

- **tinygrad:** `codegen/simplify.py` `reduce_unparented`, which keeps each
  range that the value runs inside, one that only orders it among them, and
  `codegen/__init__.py` `expand_reduce`, which reduces the axis that the value
  has for each range of lanes.
- **tolk:** `Simplify.pm_reduce_unparented`, by `Simplify.data_ranges`.
- **Differs:** a reduction counts the steps of a range in lanes that its value
  is not computed from, as it does those of a range that the value does not run
  inside. A register that each step starts again is such a value: it has no axis
  for the lanes. tinygrad reduces one lane of it where another range in lanes
  gives it an axis of one, and refuses to permute the axis otherwise. A value
  that waits for what each lane stores in a register is refused, as the lanes
  share it.
- **Reason:** (e): the sum over 8 steps, 4 in lanes, of the greater of such a
  register and an element read in other lanes is a quarter of what the loop
  adds.
- **Pinned by:** the Simplify suite's `pm_reduce_unparented, over a range that
  only orders its value`; `lanes sum` of the Codegen suite and of the shared
  instruction suite.

## D728. A reduction that leaves no lanes has no axis for them

- **tinygrad:** `codegen/__init__.py` `expand_reduce`, which leaves an axis of
  one for each axis of lanes it reduces.
- **tolk:** `expand_reduce` of `Codegen`.
- **Differs:** where no lanes are left, the result has the axes of its value
  alone, and is a scalar where the value was. The count of a loop and the
  condition that repeats it must be scalars: tinygrad refuses a loop whose count
  or condition sums in lanes. An operation on vectors that reads such a sum
  reads one scalar in every lane, and stays whole.
- **Reason:** (e): a loop that sums in lanes to know its trips is refused,
  though it compiles without lanes.
- **Pinned by:** `lanes sum` of the Codegen suite and of the shared instruction
  suite; `linearizer_fail_1_metal.tolk`.

## D729. A machine's program keeps its lines alone

- **tinygrad:** `codegen/__init__.py` `do_linearize`, whose list keeps every node
  of the linearized graph through allocation.
- **tolk:** `Codegen.allocate_registers`, `Codegen.do_linearize`, `Isa.is_line`.
- **Differs:** where a renderer has instructions, the orders, constants, casts
  and parts of registers leave the list before allocation, and the `Noop` of each
  copy or constant that allocation takes out leaves it after. The program's sink
  then has no sources, where tinygrad's holds the kernel as it was selected.
- **Reason:** (d): such a line reaches the instructions as they were before
  allocation, so a program held both. Lowering, assembling and writing 25
  float64 divisions for NVIDIA GPUs (`chains/compile-divisions-float64-fresh`)
  allocates 36.8 M words, where it allocated 41.5 M. Its baseline is still to be
  recorded.
- **Pinned by:** `Allocation.checked` (`test/support`), which every suite of an
  instruction set compiles its kernels through.

## D730. Where a thread waits for what it reads, lines that need not come up

- **tinygrad:** `codegen/late/linearizer.py`, whose order is every renderer's.
- **tolk:** `Linearizer.by_wait`, `Isa.Waits`.
- **Differs:** a target may state that a thread waits, and how long after an
  instruction another can read what it returns. Its lines are then ordered once
  more, after `by_need` (D568): where the next would wait, the first that would
  not comes up, if nowhere up to its old place a file then holds more registers
  than a thread's room. The room is what a thread has of the file, or what lets
  as many of the launch's groups of threads run at once as the whole list does
  in the order of `by_need`. Of the lines that could come next, the first that reads at no
  cost what the line before it kept comes before any other. A branch that gives
  a value is one line of these, as in `by_need`, and its own lines are ordered
  likewise. NVIDIA's threads wait. A processor that holds instructions (D568)
  runs others while one waits, and its lines are left as they are.
- **Reason:** (d): `by_need` lists a load where it is read, so a thread waits
  for each load alone. On an RTX 5000 Ada, 200 recorded kernels took 1.52 times
  as long as NVRTC's code (geometric mean) before the pass and 1.17 with it, and
  61 more than 1.25 times as long, where 114 did. Four of under 5 us took up to
  0.6 us longer. With the unroll of D735 and the branches of D191 as well, they
  take 1.08 times as long, and 45 more than 1.25. No line is too far to come up:
  those near the one that waits may wait for the same loads.
- **Registers:** what they cost is warps. Each quarter of a processor runs up to
  12 warps and has 512 registers for each of 32 threads, so that 512 / r warps
  fit, with r the registers the code names and 2 more, rounded up to 8. On an
  RTX 5000 Ada, two kernels made to state more registers, their code the same,
  take these times what they do as they are, medians of three rounds:

  | r | 80 | 88 | 96 | 104 | 128 | 136 | 168 | 176 | 256 |
  |---|---|---|---|---|---|---|---|---|---|
  | warps | 6 | 5 | 5 | 4 | 4 | 3 | 3 | 2 | 2 |
  | one that names 32 | 1.01 | 1.06 | 1.06 | 1.15 | 1.15 | 1.37 | 1.37 | 1.92 | 1.92 |
  | one that names 71 | 1.00 | 1.10 | 1.11 | 1.15 | 1.21 | 1.42 | 1.42 | 1.90 | 1.79 |

  Within the table's scatter, about 6%, they cost nothing until one warp fewer
  fits. The second kernel takes 19 us, and the card's clock ticks every 1 us.
- **The launch:** a warp that never comes costs nothing. On the same card, of
  100 processors, 56 recorded kernels of 10 us or more were timed with all the
  registers of a thread and with the warps of `by_need`'s order kept. The six
  that gained over 10% from keeping them bring a quarter over 5 warps. Of the 40
  that bring it 4 or fewer, none gained over 7% and 21 lost over 10%, one of
  which took 3.3 times as long. The code of one kernel, 2 warps or 3, over parts
  of its launch, us:

  | workgroups, each one warp | 600 | 901 | 1100 | 1300 | 1597 | 2048 |
  |---|---|---|---|---|---|---|
  | 2 warps | 27.6 | 54.2 | 52.2 | 53.2 | 55.2 | 85.0 |
  | 3 warps | 28.4 | 29.4 | 29.7 | 54.3 | 53.2 | 59.1 |

  The time goes by rounds, the warps of a quarter by those that fit. A launch's
  share is counted over 144 processors, the most of a chip that runs these
  instructions, so that the code is the same for every card. On one of 100, a
  launch of 801 to 1152 warps then gets no third warp where 2 rounds become 1.
  Any count from 64 to 200 would give the 56 kernels the same mean time, within
  0.2%.
- **Shared memory:** a warp doesn't come either while its workgroup has no room
  in shared memory, of which a processor has 100 KiB. On the same card, a kernel
  made to state more bytes a workgroup, its code the same, takes these times:

  | KiB stated | 16 to 18 | 19.1 to 24 | 32 | 34 to 48 |
  |---|---|---|---|---|
  | workgroups that fit, with 1 KiB each for the driver | 5 | 4 | 3 | 2 |
  | us | 50 | 60 | 72 | 99 |

- **Sources kept:** a register is read by one instruction at a time, unless the
  one before has kept it, so a processor that its warps fill waits for reads. A
  product of matrices multiplies each value by several of a row. On an RTX 5000
  Ada, putting those products in turn takes 0.96 to 0.97 of the time of the
  three programs of the aion app, 0.92 to 0.98 of that of their long products,
  and 0.986 in the mean of the 41 recorded kernels of 10 us or more whose code
  moves.
- **Pinned by:** the group `by_wait` of the linearizer suite; `scattered`,
  `products_in_turn`, `room_for_groups` and `blocks_at_once` of NVIDIA's
  selection suite;
  `gated-nv/sum-of-quotients-16384` and `gated-nv/matmul-16x383x768x768` in
  `bench/bench_tolk.ml`, and `chains/lower-apart` there for the time the pass
  takes.

## D731. The barrier that ends a trip waits for the condition's loads

- **tinygrad:** `codegen/__init__.py` `add_war_barrier`, whose barrier follows
  the body of the loop alone, and which keeps a barrier already there.
- **tolk:** `add_war_barrier` of `Codegen`.
- **Differs:** where the condition of a backedge loads workgroup memory that the
  loop stores, the barrier follows that load too, one already there included. A
  loop whose condition alone reads the memory gets a barrier. Where its trips
  differ between threads, each reading the element it stored itself, no thread
  waited for another, and the kernel ran. It is refused now, as it was where
  the body reads the element.
- **Reason:** (e): a thread that goes on stores the next trip's value over the
  one that another has yet to read. That one stops, and the first waits at a
  barrier that the other never reaches.
- **Pinned by:** the linearizer suite's `ends a trip once its condition read
  what the next one writes`.

## D732. An expression simplified for one reader leaves its loops whole

- **tinygrad:** `uop/ops.py` `simplify`; `uop/symbolic.py` `uop_given_valid`,
  which assumes nothing inside a range (`pm_keep_range`), then calls `simplify`;
  `codegen/indexing.py` `apply_movement_op`, a pad's and a reshape's index. Each
  rewrites the bounds of the ranges it meets.
- **tolk:** `Shape.simplify`, which `Symbolic.uop_given_valid`,
  `Indexing.apply_movement_op`, `Prepare.move_index`, the tiles of `Stage` and
  every movement's sizes simplify with; `Simplify.pm_simplify_ranges`.
- **Differs:** the simplification leaves each range whole, its bound included,
  but a range of the constant bound 1, which is 0. `pm_simplify_ranges`, which
  simplifies a kernel whole, rewrites with `Shape.symbolic` itself, bounds
  included. `Gpudims` simplifies the sizes of a launch as it makes its ranges.
- **Reason:** (e): the expression came to read a range of one bound where the
  rest of the graph and the end of the loop read another. A kernel whose offset
  did so held two loops of one identity, and was refused. A sum over a reshape
  or a pad did not vary with the range it ended, so it became a product by the
  size, in no kernel: the kernel graph was refused, or with `SPEC=0` the sum was
  not written. Both hold reads as variables or parameters while they simplify,
  so `Shape.fold_where_closure`, which declines where memory is read, rewrote a
  loaded bound (D220) for the expression alone. tinygrad returns the second
  range too: for `r + a // 5` where `a < 3` and `r` is below `(a * 4 + 4) // 4`,
  and from a reshape or a pad of a range below a selection that asks one
  condition twice.
- **Pinned by:** the Shape suite's `the loop whose count is read is the loop
  read in`; the Symbolic suite's `uop_given_valid › leaves the bound of a loop's
  range as it is where it simplifies u`; the Indexing suite's `apply_movement_op
  › leaves the loops of its index whole through`; the Rangeify suite's
  `get_kernel_graph › a sum of as many rows as storage says`; the Codegen
  suite's `a loop whose loaded bound selects twice by one condition`, both
  tests.

## D733. What stands for a value is no variable of the program

- **tinygrad:** `codegen/simplify.py` `reduce_collapse` and `uop/symbolic.py`
  `uop_given_valid`, which put variables named `f"in{n}"` or `f"fake{n}"` for
  values, simplify, and put the values back.
- **tolk:** `Ops.hold` and `Ops.release`, by which `Simplify.collapse_range`,
  `Symbolic.uop_given_valid`, `Coalesce.indexing_simplify` and
  `Indexing.hold_reads` (D73) do so.
- **Differs:** what stands for a value is a `PARAM` of `AddrSpace.ALU` with
  bounds and no name, in a slot below 0 and below each the expression reads. A
  variable's slot is -1 and an argument's from 0 up. The values are put back in
  one pass, which leaves what they read alone.
- **Reason:** (e): a program's variable of that name, type and bounds was the
  same node. In tinygrad the sum over `r < 8` of `in0` where `r < a * 2` is
  `a * a * 4`, and `fake0 * 10 + a * 2` where `a * 2 < 3` is `a * 22`. Where the
  value reads that variable, the rewrite does not terminate. The slots are
  counted from what the expression and the values read since holds nest: a
  movement holds an index's reads while `uop_given_valid` simplifies it.
- **Pinned by:** the Ops suite's `hold`; the Simplify suite's `pm_reduce_simplify
  › a sum reads the program's variable of any name` and `› a sum reads a value
  of the program's variable of any name`; the Symbolic suite's `uop_given_valid ›
  keeps a program's variable of any name apart`, `› keeps a variable of any name
  in the expression a clause bounds` and `› keeps the parameter of an outer hold
  apart, read by`; the Coalesce suite's
  `indexing_simplify › keeps a program's variable of any name apart from`.

## D734. A sum over a range of a computed size has a closed form

- **tinygrad:** `codegen/simplify.py` `reduce_collapse`, which puts a variable
  for each value the sum's part reads from outside, in the value alone, and then
  reduces it over the range as it was.
- **tolk:** `Simplify.collapse_range`; `Simplify.hold_around`, by which
  `Fusion.collapses` asks whether a sum is computed at one trip.
- **Differs:** what stands for the values is put in the reduction whole. In a
  sum that holds another, which only `Fusion` asks about, what runs in the inner
  one's range is read from inside.
- **Reason:** (e): the size of the range is one of those values unless it is a
  constant or a variable. The value then read a range of one bound and the
  reduction closed another, so no closed form applied, and the loop stayed.
- **Pinned by:** the Simplify suite's `pm_reduce_simplify › a sum over a range
  of a computed size has a closed form`; the Rangeify suite's `get_kernel_graph
  › dropped digits › a matrix that 4 rows select stays stored among` and `› a
  matrix whose every trip sums loads counts the trips, read at`.

## D735. A GPU's thread that holds one output unrolls a long reduce further

- **tinygrad:** `codegen/opt/heuristic.py` (`hand_coded_optimizations`, which
  returns once a reduce is grouped, and unrolls a long axis by 4 elsewhere).
- **tolk:** `Heuristic.hand_coded_optimizations`: `long_lanes`, and `unroll`
  after `group`.
- **Differs:** the unroll of the last reduce axis follows the grouping: a
  thread's share of at most 32 trips is unrolled whole, as in a kernel that is
  not grouped. A group that takes a whole axis and leaves no other is unrolled
  no further. A longer axis of a kernel with no output axis upcast, grouped or
  not, takes the largest divisor of its trips up to `Heuristic.row_in_flight`,
  the loads that a thread of a streamed row keeps in flight (D89), 8 to 32.
  Where that divisor is under 8, the axis is padded and takes the fewest lanes
  that make as few trips as those loads would: 37 terms are two trips of 19.
  Where the kernel's registers so counted pass a thread's, the axis stays a
  loop. A float sum's order changes: each trip adds its lanes in order, then to
  the running sum.
- **Reason:** (d): a thread that loads one value a trip waits for each load in
  turn. tinygrad leaves the loop to LLVM or NVRTC, and tolk's own instructions
  have no compiler after them. Of 200 recorded kernels on an RTX 5000 Ada 33
  change. In the geometric mean tolk's instructions take 0.93 times what they
  did, and go from 1.01 times NVRTC's time to 0.96; NVRTC's text takes 0.98
  times what it did. One kernel gets slower by NVRTC, 29.7 to 31.7 us. The
  instructions tolk writes for the 200 grow by 12%; for the most grown, from
  1,546 lines to 13,456, compiling takes 0.85 s where it took 0.10. Falling back
  to the lanes that fit was tried on two kernels: 172 us became 140, and 2.5 ms
  became 5.3, with 646 spills for 233. AMD and Metal take the rule untimed. 313
  terms, a prime, have no divisor to unroll by. The pad changes 27 of 25,038
  recorded kernels, all grouped: by tolk's instructions they take 0.39 times
  what they did in the geometric mean, 44 us going to 6 in the slowest that
  gains, by NVRTC 0.54 times, 22 going to 5, and none is slower by a step of the
  card's timer, 1 us. Five of them had 2 lanes and now have none, as the padded
  count does not fit their registers. No recorded kernel without a group
  changes; 48 made for it, 3001 to 65,537 rows of 37 to 251 terms, take 0.35
  times what they did by tolk's instructions and 1.07 by NVRTC, which unrolls
  some of these loops itself: 10 are slower there by 1 us or more, 65,537 sums
  of 157 terms the most, 25 us going to 33. Where a divisor of 8 or more makes
  more trips than the fewest, it stays: padded instead, 42 more kernels change,
  41 stay level and 768 sums of 65,536 exponentials take 354 us for 331, and 182
  for 190 by NVRTC. Cut in two, as a host's long reduce is, shares of 313 and
  157 terms take 8.9 and 7.2 us, where padded they take 6 and 4: the terms left
  over take a barrier and a combine of their own. Most of the time that the 200
  save, 8.4 of 8.6 ms by tolk's instructions and 1.2 of 1.2 by NVRTC, is that of
  two sums over 128 by 32 by 256 values, and loads in flight are only part of
  its cause. The share written out there is the axis of 32 around the loop that
  the group splits, so 32 sums take that loop, its barrier and the combine of
  its partials together, 128 times in place of 4096, and share one of the two
  loads of a trip. How much each of these saves is not measured. A kernel
  outside the 200 is slower by NVRTC: the reduction of rune's
  `Cuda/finite-selects-148-float16`, which tests whether 148 float16 arrays are
  finite, takes 81.9 us, and 75.8 without the unroll. Its loops test 18 or 19
  arrays each, and the one of 32 trips is written out, 608 loads. The binary has
  7629 instructions for 2958, and stores to the thread's stack 287 times where
  the loops never do. In sums made to tell, lanes began to lose to loops between
  5000 and 9000 instructions; which of the two costs the time here is not known.
- **Pinned by:** the rows of the Heuristic suite's `cases.tolk` that name D735,
  and its `a group's thread unrolls a long share by 32, or not at all past its
  registers`, `a group that takes a whole axis leaves none to unroll` and `a
  thread pads a long reduce whose divisors leave under 8 lanes to the fewest
  lanes of as few trips as 32`; the Codegen suite's `on CUDA, each adds a trip's
  lanes, then the trips`, `a share that ends inside a trip loads its terms
  alone` and `on CUDA, a share that ends inside a trip reduces its terms alone`;
  tolk's bench rows `gated-nv/greatest-magnitude-f64-16384` and `-10000`.

## D736. A host's unrolled lanes have running values of their own

- **tinygrad:** `codegen/__init__.py` (`lower_reduce`: an unrolled reduce
  combines its lanes with each other, then with its one accumulator);
  `codegen/opt/heuristic.py`, which unrolls a long reduce by 4.
- **tolk:** `Chains.nest`, `Chains.apart` and `Chains.halves`;
  `Heuristic_host.unrolled_lanes`; `Renderer.registers.chains`, which
  `Cpu_arch.registers` states.
- **Differs:** on a host that states its vector registers, a float sum in a loop
  whose outputs leave part of a register empty, as 1 to 3 of float64 or 1 to 7
  of float32 do in 32 bytes, holds a running sum for each unrolled lane, as one
  vector. The lanes' sums are added by halves after the loop, which the kernel
  states as reduces of two lanes, one inside another. Its unroll takes
  the lanes of two registers, or half as many, down to 4, where they divide its
  length and the running sums of its loop fit those that keep a core's
  multiply-adds in flight, 8 registers on x86-64. Lanes that would take more are
  added as tinygrad adds them. Where tolk fills the registers itself, integers
  and booleans take the same rule, which changes no bit of theirs; Clang finds
  their lanes by itself. Integers whose lanes have no running values of their
  own, as where the outputs fill registers or the lanes would not fit, still
  combine two registers of lanes within a trip (D572), those of a scalar by
  halves. Clang takes the float sums as tolk's own instructions do, since the
  order of a sum is the target's. Float sums keep tinygrad's order on an x86-64
  without a multiply-add, which calls a function for each, and on arm64 and
  riscv64, where nobody has timed the rule: arm64's waits for a run on a Mac.
  Extrema of floats keep it everywhere.
- **Reason:** (d). One running value waits for an operation a trip and leaves
  the rest of its register idle, and combining a trip's lanes takes shuffles. Of
  4,327 recorded kernels 121 change. Those that took 0.5 us or more, on one
  P-core of a Core Ultra 5 235, take 0.50 times what they did in tolk's
  instructions, 42 of them, and 0.58 in Clang's, 40 of them. norn's gradient of
  the inverse gamma density at 100,000 values went from 1,043 us to 351. A sum
  of columns that waits for memory takes 36.5 us where it took 34.9, in the
  medians of 14 runs. A small sum whose length 4 divides and 8 does not can
  lose: 300 products of float64 from 0.05 us to 0.07, since its one register of
  lanes waits for a multiply-add where it waited for an addition. That form
  gains up to six times on longer sums, so it stays. The most roundings a term
  passes does not grow (D480). Integers of few outputs take the rule untimed on
  arm64 and riscv64. On an x86-64 without a multiply-add, kernels took up to 1.9
  times as long with it.
- **Pinned by:** the Codegen suite's `multiply-adds › a sum of products adds its
  terms in the order stated` and `› a sum of products of few outputs errs within
  the kernel contract's bound`; the Heuristic suite's `on AVX2 a loop's sums
  unroll by two registers whose values fit`; the Selection suite, the kernels named
  `64 of …`; the rows of the heuristic's `cases.tolk` that name D736; tolk's
  bench rows `host/any_10000` and `host/row_norms`.

## D737. A host takes a running operation's chunk whole

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations` (upcasts
  whole each axis that a selection's condition reads, of at most 7, their
  product at most 49, on every target).
- **tolk:** `Heuristic_host.gated_whole`, which
  `Heuristic_host.upcast_contiguous` asks before it fills a vector (D188).
- **Differs:** on a host that states its vector registers, the axis the stores
  write at consecutive addresses is upcast whole, up to the 16 lanes an upcast
  takes, where its lanes and those of the unroll, taken whole too, decide a
  condition that reads both, and the budget (D186) holds both. It is the axis of
  a chunk of 16 that a running sum, product or maximum reduces by windows
  (D194). Tinygrad's rule runs before it unchanged, and its lanes count in that
  budget. GPUs keep that rule alone: nobody has timed this one there, where it
  would take an axis of threads.
- **Reason:** (d). A vector of 64 bytes holds 8 `float64` or `int64` lanes, so a
  chunk of 16 ran as two trips, and one read down a column took no vector at
  all: each trip then chose the address of each term. With both
  axes in lanes each term's condition is a constant: the terms before the chunk
  go and the others are loaded ungated. No number of a processor enters, and a
  kernel computes fewer terms, so arm64 and riscv64 take the rule untimed. Of
  7,204 recorded kernels 57 change, to the same bits. On one P-core of a Core
  Ultra 5 235, shared with other work, they take 7.0 ms in all where they took
  12.6 in tolk's own instructions, none longer, and 7.8 where they took 11.2 by
  Clang, whose code for three near 100 us takes 1.1 times as long.
  A condition that reads the axis alone chooses what a lane computes, as the
  pieces of a stack. It is left, as tolk's instructions compute unlike lanes one
  by one: of 15 such kernels, all scalar once whole, 5 took 1.18 to 1.44 times
  as long. Clang's code gained on all 15 (0.51 to 0.93), so the limit can go
  once tolk packs such lanes. Neither the
  7 dropped nor every decided condition taken pays: together they made some
  kernels up to 11 times slower.
- **Pinned by:** the Heuristic suite's `on a host a running sum's chunk is taken
  whole where it fits`; rune's `Lower_reduce › scans` and `rune jit › Numerics ›
  a running operation's prefix is the prefix of its result`; rune's bench row
  `Jit/cumsum-float64-100x50500` (baseline to record).

## D738. Each loop has a range of its own before reductions are lowered

- **tinygrad:** `codegen/__init__.py` `merge_reduce_ends`, which runs once the
  reductions are lowered: it merges the ends of the same ranges in one context,
  gives an end at another depth a range numbered past every other, and leaves
  the ends of a range unmerged where one reaches another, which over a loop
  `codegen/late/linearizer.py` `add_control_flow` refuses. `uop/render.py`
  writes an unbounded loop by the first part of its identity.
- **tolk:** `Own_ranges`, which `Codegen.full_rewrite_to_sink` applies before
  the first loop is lowered and `Codegen.merge_reduce_ends` reads;
  `Codegen.pm_reduce_lanes`;
  `Ops.copy_range`; `Render`.
- **Differs:** the reductions, ends, stages and back edges that close a range
  are first told apart into loops. Reductions and ends run as one loop where
  they close the same ranges within the same loops and none would wait for
  another; a stage and a back edge are loops of their own. Two loops over a
  range that runs in order (`LOOP`), one loading what the other stores while
  neither comes after the other, are refused before (`Own_ranges.unordered`): as
  one loop, `o[j] = x[j]` beside the sum of `o[3 - j]` over the same `j` has its
  last trips load what the first stored. No two trips of a weak range meet at a
  cell that one of them writes. Of the loops over one range the first keeps it
  and each other takes a copy, in one walk from the sink that knows the ranges
  it is in, so a loop inside two others is copied for each. The threads' ranges
  are left alone. The ends merge by the same loops. The reductions of lanes
  alone are lowered before, in a pass of
  their own, so that a loop that reads some of their values reads the ranges of
  those lanes alone. A kernel compiles where a sum holds two that each close one of its
  ranges and read the other, where two sums each read one over the other's
  range, and where two stages close one range.
  A copy's identity is the range's with a number after it, below that of any
  trips of a block (D480), so the copy runs inside the loops that the range runs
  inside, and around those it runs around. tinygrad's runs inside every loop its
  end closes. No node or field is new: an identity is a list of integers, a
  copy's ends in a negative one, and every other number that extends an identity
  is zero or more. An unbounded loop is written with its whole identity, as any
  other range is, which tells a copy from its loop.
- **Reason:** (e). Once lowered, the reductions read each other through their
  accumulators, and which nodes a loop holds can no longer be told from its
  sources. As for the copy's place: a sum over rows and columns, beside one over
  the rows alone, would add column by column, its float terms in another order
  than the kernel states, and a row apart in memory. Compiled with and without
  that place for CUDA, NVIDIA, AMD and the host, none of 25,038 recorded kernels
  adds float terms in another order.
- **Pinned by:** the Own_ranges suite; the drawn kernels' `loops over one range
  write what the interpreter computes with a range for each, or do not compile`;
  the Codegen suite's `reductions that share
  a range` (every test), `two sums that share a loop, one over a loop inside it
  too, each add their terms in order`, `effects run as often as written › a copy
  reads the copy ended before it`, over upcast and loop ranges, apart and
  shared, `› a copy that reads an end of its range along another range runs that
  end once`, `full_rewrite_to_sink › each loop has an identity where a range
  bounds another`, and over threads `lanes and threads › an end reading the
  stores of an end of its threads runs after it on CUDA`; the recorded kernels
  whose `.tolk` names D738; the Ops suite's `copy_range`; the Render suite's row
  `loop_of_parts`; the shared instruction suite's `a loop repeats at each step`;
  rune's Jit suite, `reductions of one axis give eager's values where a sum's
  last block is short`.

## D739. Where tolk writes a GPU's instructions, trips of a loop run as one

- **tinygrad:** `codegen/__init__.py` (`lower_reduce`, one loop for each range
  of a reduce).
- **tolk:** `Trips.run_together`, which `Codegen.full_rewrite_to_sink` applies
  to the loops told apart (D738) once reductions are lowered to accumulators.
- **Differs:** where the instructions tolk writes state that a thread waits for
  what it reads (`Isa.Waits`, today NVIDIA's), an innermost loop runs `k` of its
  `n` trips as one: `n / k` trips of `k` copies of its body, then the `n mod k`
  trips left, written out. No loop is left where `k` is `n`. A loop around one
  that is written out is then innermost. `k` is the most whose copies load at
  most 32 values (`Postrange.Scheduler.unroll_max`), counting those that wait
  for no other trip, store at most as often to one storage, those of a loop
  written out inside included, and hold values that fit a thread's registers
  with those that live across the loop. These run as tinygrad's do: a loop that
  loads no such value, one whose size is no constant, one around a loop that is
  left, and one whose trips store to a group's shared memory, read volatile
  storage or act beyond loads and stores.
  A copy reads and writes a storage after what the copy before it stored there,
  so every bit is that of the loop.
- **Reason:** (d): a thread that loads one value a trip waits for each load in
  turn. tinygrad leaves the loop to LLVM or NVRTC, and
  tolk's own instructions have no compiler after them. A bound of 8 loads in
  flight, the first here, was for the bandwidth of memory, and held back trips
  of narrow loads. Without it 252 of the 773 kernels that the benches run change
  on an RTX 5000 Ada, their words grow by 4%, and a Q4_K product by one token
  takes 0.56 times what it did. The plan's own unroll (D735) stays: it unrolls
  axes that hold loops, whose lanes then run together, and NVRTC's text has the
  same lanes. AMD's instructions state no pace, and take the rule once they do.
- **Pinned by:** the Trips suite; tolk's bench rows
  `gated-nv/q4_0-product-1x4096`, `gated-nv/sums-of-columns-u32-384x32768` and
  `gated-nv/centred-8-73536x64`.

## D740. A loop that reduces booleans joins bytes

- **tinygrad:** `codegen/__init__.py` (`lower_reduce`), whose running value is
  a boolean stored as a byte: each trip compares the byte with 0 and casts the
  result back.
- **tolk:** `Codegen.expander`.
- **Differs:** the greatest of booleans over a range that stays a loop is the
  greatest of their bytes, compared with 0 once after the loop, and their
  product whether that of the opposite bytes is 0. Lanes that no loop is left of
  join as booleans, as tinygrad's do.
- **Reason:** (d): on a host a boolean in lanes is a mask as wide as what it was
  compared from, so joining it to a stored byte widens the byte and narrows the
  result on each trip. The tolk bench's rows `host/rows_flagged` and
  `host/any_10000`, to re-measure on fudge. A GPU joins bytes too: on a CUDA
  card the calls that hold a greatest take the time they took, within 2%, and
  no card has timed a product in this form.
- **Pinned by:** the Codegen suite's `a loop finds one that is not 0 in each
  row` and `a loop finds that none is 0 in each row`.

## D741. A host writes out a reduce of three inside the loop whose lanes it took

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`, which
  upcasts a second reduce axis of at most 3 terms only where the last has at
  most 3 too.
- **tolk:** `Heuristic.unroll`.
- **Differs:** where the last reduce axis is too long to upcast whole and took
  lanes, a host also upcasts whole the last reduce axis of at most 3 terms that
  a reduce inside its loop closes, within the budget of registers. A GPU takes
  tinygrad's choice, and is owed: no card has timed the other.
- **Reason:** (d): the inner reduce starts a running value in memory's form on
  each trip of the long one. ymir's bench row `galactic-lat-1m/compiled`, to
  re-measure on fudge.
- **Pinned by:** the Heuristic suite's `a reduce of a few terms inside a long
  one's loop`.

## D742. A register is chosen by its bank among those a list has named

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, which
  takes the first of the registers wanted last.
- **tolk:** `Regalloc.allocate` (`apart`); `Isa.file`'s `banks`, 2 for NVIDIA's
  general registers and 1 for every other file.
- **Differs:** where the register that a value of one unit would take is free,
  it takes another free one that the list has named, if the next line to read
  the value reads fewer registers of that one's bank beside it. A list of single
  units evicts nothing for it and names no more registers; beside longer ones a
  unit may break a row that a later value wants. A file of one bank is allocated
  as before.
- **Reason:** (d): a thread of an NVIDIA GPU reads one register a cycle of each
  parity. AMD's vector registers have four banks too, and stay at 1 until a card
  has timed them.
- **Pinned by:** the Regalloc suite (`test/codegen/late/regalloc`), `registers`,
  whose laws draw the banks for lists of single units: `a list whose registers
  fit the files spills none` and `a list names no more registers for its banks`;
  `two values read together lie in two banks`; `values › a list computes the
  same in registers of two banks`; the NVIDIA suite `test_allocated`, whose
  lists hold pairs and overflow, on the card.

## D743. An operation that only clears bits goes where they are clear or unread

- **tinygrad:** `uop/symbolic.py` `symbolic_simple`, which drops a mask before a
  right shift that drops the same bits, and leaves the others to the compiler
  after it.
- **tolk:** `Shape.symbolic_simple` (`uncleared`, `bits_read`).
- **Differs:** a mask, or a conversion to a narrower unsigned type and back, is
  its operand where every bit it clears is clear by the operand's bounds, or is
  dropped by the operation that reads it: a left or a right shift by a constant
  below the width, or a conversion to a narrower integer. A mask or a count is
  constant where its bounds are one number. No reader further away is asked.
- **Reason:** (d): no compiler follows tolk's instructions, and one that does
  follow doesn't know the bounds of a kernel's loops. The bfloat16 values of
  gpt-oss's router were masked and packed before a shift that dropped what the
  mask cleared: `host/gpt_oss_prefill_router` in `bench/bench_tolk.ml` takes
  0.88 times as long without, on one core of an x86-64 machine.
- **Pinned by:** the Shape suite's `cleared bits`, whose law compares values
  over every integer type.

## D744. An end lists its loops, and who replaces a loop names those that run

- **tinygrad:** `codegen/simplify.py` `flatten_range` and `pm_flatten_range`,
  `uop/ops.py` `UOp._ranges` and the split of an `END`: a pass substitutes an
  expression for a range, in an `END` or a `REDUCE` too, which then closes every
  range that the expression runs in.
- **tolk:** `Ops.rerun`, given by `Ops.split_loop`, `Ops.join_loops` and
  `Ops.on_threads` what a range's readers read and which ranges run instead;
  `Ops.closed_ranges` and `Spec.tensor`, which refuse an end or a reduction over
  anything computed from a range. Nothing flattens a range. To port a change of
  tinygrad's that substitutes a range, as `gpudims.py` does, give what it
  substitutes to `rerun`.
- **Differs:** every op means what it does in tinygrad. An `END` or a `REDUCE`
  lists ranges in every pass, where tinygrad's may list an index over them from
  the substitution until its ends are split; the split ends are the same. No
  pass finds an end's loops in arithmetic: a range that only the bound of a loop
  reads, or the length that divides a merged one, stays open. A reduction over
  the constant that a range of one trip folds to closes none, where
  `reduce_unparented` asserts ranges. A `STAGE` lists the places it stores at,
  and closes the ranges they count.
- **Reason:** (e): an `END` over the counter of `j < n[i]` closed the loop over
  `i` too, and what follows it in the trip of `i` lay outside. So did one over
  the two parts of a loop of `2 * (i + 1)` trips, which two loops merged to:
  every row ran the trips of the last.
- **Pinned by:** the Ops suite, `rerun`; the Codegen suite, `two loops in one
  end run as many trips as their row says`; the Shape suite's `the end of
  nothing is nothing, and nothing waits for it`; `range_to_special_splits_its_ends`
  and the six `group_gpudims` graphs whose `.tolk` names this entry. No golden
  records `flatten_range`, nor the split of an end over an expression or over
  another end.

## D745. A store reads its positions and its mask before it overwrites them

- **tinygrad:** `codegen/rangeify.py` `fix_store_hazard`, which looks for reads
  of the destination in the stored value alone.
- **tolk:** `Rangeify.fix_store_hazard`.
- **Differs:** a position, or a condition on it, that reads the destination at
  another element than the one written is staged, as such a value is.
- **Reason:** (e): `t[t[i]] = x[i]` in one kernel reads positions that earlier
  points have overwritten, and may write outside `t`.
- **Pinned by:** the Rangeify suite's `a destination that reads its storage at
  another element is staged`.

## D746. NVIDIA's tensor cores of 8-bit floats are left out

- **tinygrad:** `renderer/tc.py` (`cuda_sm89`; `amd_rdna4`'s order).
- **tolk:** `Tc.cuda`, `Tc.amd_rdna4`.
- **Differs:** `sm_89` has the cores of `sm_80`. A product of 8-bit floats
  widened to `float32` enters the `float16` core (D451). One that multiplies in
  the 8-bit type, and so rounds each product, takes no core; AMD's 8-bit cores
  take it, as tinygrad's do, and do not round each. RDNA 4's cores of 8-bit
  floats come first, so that they still take these products; its indices
  (`Opt.Tc`'s `tc_select`) differ from tinygrad's.
- **Reason:** (e): NVIDIA's 8-bit core drops of each product what is below 2^-13
  of the running `float32` sum, and one core's sum goes into the next. On an RTX
  5000 Ada, entries of 16,384 terms, with factors drawn evenly from 0 to 1, came
  out 25% low. A program that asks for a `float32` sum does not expect it. RDNA
  4's core truncates near 2^-26 of the sum, so it stays. A product of 2048 by
  2048 in `fp8e4m3` takes 0.20 ms on the `float16` core with NVRTC against 0.18
  on the other, and 0.23 against 0.16 in tolk's instructions.
- **Pinned by:** the Tc suite's `targets`; the Postrange suite's
  `tc_cuda_{6,7}_basic`; on CUDA and NV, the Codegen suite's `a product of
  matrices of 8-bit floats › keeps its small terms`.

## D747. The operands of an idempotent operation are listed once

- **tinygrad:** `uop/ops.py` `split_uop`, which walks a tree of one operation
  and gives an operand as often as it is met.
- **tolk:** `Ops.split_uop`, `Symbolic.simplify_valid`.
- **Differs:** of an `AND`, an `OR` or a `MAX`, each operand is given once, at
  its first place, and each node is entered once. A gate's clauses are ordered
  by how many of them depend on each (`uop/symbolic.py` `_valid_priority`),
  where a repeated clause counts once, so some gates state them in another
  order. `simplify_valid` finds a repeated clause by the number of the gate's
  nodes.
- **Reason:** (e): a gate that selections make holds the gate before it twice,
  and `pm_data_invalid`'s rule for a reduction lists its clauses and builds a
  chain of them. A maximum of three at `float4_e2m1fn` had a gate of 20 clauses,
  listed 301,939 times, and compiling it raised that the rewrite does not
  terminate.
- **Pinned by:** the Ops suite's `gives an operand of an idempotent operation
  once, at its first place` and `gives each clause once of conjunctions that
  share theirs`; the Shape suite's `a gate grows by as many nodes at each
  selection under a reduction`; rune's `nested maxima of padded 4-bit floats
  give eager's bits`.

## D748. An instruction is no function of its name

- **tinygrad:** `uop/ops.py` `UOp.ins`, which makes an instruction a call of a
  `NativeInfo` of its name, as `UOp.native` makes a function.
- **tolk:** `Ops.code`'s `Instruction`, `Ops.ins`, `Isa.code`.
- **Differs:** the two are different codes. A graph's text writes an
  instruction's with `ins=True`, and its canonical form with `ins=true`.
- **Reason:** (e): a kernel that called a function of C named `exp2`, `copy` or
  `ret` ran the instruction of that name, and `exp2` on NVIDIA is an estimate.
- **Pinned by:** the Isa suite's `operations › a function named as an
  instruction is refused`; the Graph suite's laws over every argument; the Ops
  suite's `builds each instruction as instructions.golden states`.

## D749. A reshape's index takes no remainder along its outermost axis

- **tinygrad:** `codegen/indexing.py` `_apply_reshape`, which gives the index
  along every axis of the source as a remainder by its size, for the bounds of
  the index to fold.
- **tolk:** `Indexing.split_flat`, which `Indexing.apply_movement_op` applies to
  a reshape.
- **Differs:** along the outermost axis of more than one element, the index is
  its quotient alone. A valid index is at least 0 and below the number of
  elements, so the quotient lies in the axis. Where the index is not valid, the
  quotient may lie outside it, and the gate holds the access. A clause that a
  reshape drops shares no range with the index, which is then the one of a trip
  where the clause holds.
- **Reason:** (d): the row of a gather is loaded, and a load has no bounds, so
  the remainder stayed in every read of the rows that gpt-oss-20b's experts take
  of a prompt, in 64 bits, and no tile of `Stage` held them: gpt-oss's
  `prefill/512` took 137 ms against 41. rune clamps the row for its bounds, but
  the clamp folds while the row is a stage, which has the bounds of its value,
  and the storage of the stage has none.
- **Pinned by:** the Indexing suite's `apply_movement_op › a row loaded from
  storage takes no remainder` and `movement_reshape_symbolic.tolk`; the Rangeify
  suite's `variable_staged_kernels.tolk` and
  `variable_flipped_store_kernels.tolk`; the Prepare suite's `contiguous_view ›
  a run of rows of a symbolic number is found`; `Tolk_engine › a store through a
  gather › writes each row at its loaded index and drops an invalid one` and `a
  load through a gather › reads each row at its loaded index and zeros at an
  invalid one`; rune's
  `Cuda/experts-relu-mxfp4-512x4of32-2880` and gpt-oss's `prefill/512`.

## D750. A condition on memory or a variable masks no axis

- **tinygrad:** `codegen/opt/heuristic.py` `hand_coded_optimizations`, which
  upcasts whole each output axis of at most 7 that the condition of any
  `Ops.WHERE` runs in, to 49 lanes in all.
- **tolk:** `Heuristic.upcast_masked`.
- **Differs:** the axes are those of the terms of a condition, a conjunction,
  that read no memory and no variable, a loop's bound included. Other axes are
  left to the other rules.
- **Reason:** (d): a lane is worth writing out where its mask folds, as a pad's
  or a stack's piece, since it then computes one side. A term that reads memory
  or a variable folds in none, each lane computes both sides, and no budget of
  the host's bounded the copies. A sum over 16 nodes of one of two series of 50
  operations, picked by a value, for 5 by 5 outputs, was 400 copies of both: on
  a host it compiles in 34 ms for 525. jord's conservative averages, whose edges
  are all such selections, make their 17 first calls in 1.9 s for 9.9, and a
  later call of 7 by 7 cells takes 20 µs for 90.
  A term over a longer loop too, `i < j`, need not fold either, but keeps its
  small axes. Left out, rows of 4 and 7 take 0.61 to 0.86 of the time on a host
  at 64 to 524288 columns `j`, and 0.78 to 1.12 on an RTX 5000 Ada; but
  `Jit/fft-4096` takes 1.29 on one core, since its twiddles `w^(i j)` are
  constants in the lane at `i = 0`.
  On an RTX 5000 Ada, by NVRTC and in tolk's instructions, a masked product's
  scores take 0.28 to 0.81 and 0.37 to 1.05 of the time, now blocked (D212), and
  takes of 4 and 7 rows 0.92 to 1.02 where the timer resolves them.
  The costs: a take of 2 rows of 2097152 outputs takes 11.1 µs for 7.2, as it
  does under the same two plans without its mask; by NVRTC a sum of 16 terms of
  100 operations takes 1.03 to 1.22 where a warp's threads disagree on the
  sides, and 0.92 to 1.04 where they agree; on a host a map of 7 by 7 float64
  outputs runs each row as a vector of 4 and a rest of 3, one after another,
  where 49 lanes ran 13 vectors at once, and takes 1.05 of the time at 100
  operations and 1.5 at 200. No AMD or Metal GPU is timed.
- **Pinned by:** the Heuristic suite's `a condition's small axes are upcast
  whole but for memory and variables`, `a thread holds 8 by 8 outputs of one
  head under a mask in memory` and its table's `scores_masked` and
  `scores_masked_1536` (`cases.tolk`, D750); the Codegen suite's table of plans
  (`plans.tolk`), its `embedding`, `fancy_index`, `llama_embedding` and
  `llama_vector_scale`; rune's bench rows `lanes/selected-sums-5x5`,
  `Jit/selected-series-summed-f64-16x5x5`, `Jit/selected-series-f64-7x7` and
  `Jit/fft-4096`.

## D751. A range that an inner node closes is that node's own

- **tinygrad:** `uop/symbolic.py` `uop_given_valid` and `fold_where_closure`,
  which substitute a fact's node wherever the value holds it.
- **tolk:** `Ops.at_trip` and `Ops.assuming`.
- **Differs:** where a range is read at one trip, or a fact read from it is
  assumed, a reduce or an end inside that closes the range keeps it, and what
  it reads of it.
- **Reason:** (e): several loops may share a range until a kernel's axes are
  chosen. Over 35 trips `k`, a maximum of `max_k (k < 2 ? 2 k : 0)` taken where
  `k < 2` is 2, and 68 with the inner condition assumed at every trip.
- **Pinned by:** the Ops suite's `at_trip` and `assuming › assumes nothing of the
  range of a node inside that closes it`; the Codegen suite's `a loop inside
  another over its range runs trips of its own, by instructions`.

## D753. Sizes and offsets of 8 or 16 bits compute in a wider type

- **tinygrad:** `mixin/movement.py` and `uop/ops.py`, which add, subtract and
  compare a movement's offsets and sizes in their own types; `codegen/decomp/dtype.py`
  `reindex`, which computes the place of a long's words in its index's type.
- **tolk:** `Shape.unwrapped`, in `Shape.Sint`, `Shape.smax`, `Shape.smin` and
  `Decomp_dtype.reindex`.
- **Differs:** an operand of an integer type under 32 bits is cast first, to a
  weak integer or, once weak integers have their types, to `int32`. One of 32
  bits keeps its type, which counts every axis of less than 2^31 elements: cast,
  a shrink from `o` to `o + 3` would no longer be known to hold 3. An emulated
  long is two words, so the places of 2^30 longs or more still wrap in 32 bits.
- **Reason:** (e): beside a constant an offset wrapped in its own type, where 256
  is 0. At a `uint8` offset of 254 a pad of 3 elements into 300 held zeros alone,
  and a shrink from 3 on, shrunk again, read the elements 1 to 3 for 257 to 259.
  3 elements padded by 200 before and 100 after were 47, from an offset of 0 to
  256 were 0, and a run of 3 of 256, its offset known to be under 100, raised
  `invalid SHRINK bounds`. Under `EMULATED_DTYPES=long` the long at a loaded
  `uint8` 200 was the 72nd, and one at an `int8` past 63 lay outside its buffer.
- **Pinned by:** the Indexing suite's `at an offset of a type that does not count
  the axis`; the Shape suite's `an index of a narrow type reaches an axis of more
  elements than it` and `a run past the last element raises, whatever its index's
  type`; the Decomp_dtype suite's `an emulated long lies where an index of a
  narrow type says`.

## D754. What leaves its register is chosen by what it costs

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, whose
  `alloc` takes the register of the value whose next use is furthest.
- **tolk:** `Regalloc.allocate`.
- **Differs:** the lines up to its next mention are divided by the instructions
  that its leaving adds: a fill, and a store too where the loop around the line
  writes the value, until that loop puts it out of a register or fills it. What
  was written before the loop is stored once, there, and what is computed from
  constants alone is not stored.
- **Reason:** (d): in a loop, a running value left its register for a constant
  and was loaded and stored on each trip.
- **Pinned by:** the Regalloc suite, `a constant leaves before a value read at
  most twice as far ahead`, `a loop's constants leave before its running value`,
  `they do where the value left its register before the loop` and `a value that a
  loop only reads leaves before one it writes`; the choices that
  `test/support/allocation.mli` states, which every list of that suite keeps.

## D755. A loop puts a register back by a copy where another holds its value

- **tinygrad:** `codegen/late/regalloc.py` `LinearScanRegallocContext`, which
  fills each register that a loop started with from its slot.
- **tolk:** `Regalloc.allocate`.
- **Differs:** at a loop's end a value in another register is copied from there,
  after what stands in its place is put back. Where the places form a ring, one
  of the values goes through its home.
- **Reason:** (d): a value that a trip moved was stored where it is written and
  loaded at the end of each trip, and so was the one that stood in its place.
- **Pinned by:** the choices that `test/support/allocation.mli` states, which
  every list of the Regalloc suite keeps.

## D756. A sum of weak integers computes at the width of its bounds

- **tinygrad:** `codegen/__init__.py` `lower_reduce` and `uop/ops.py`
  `UOp.alloc_like`, whose accumulator takes `strong_dtype` of the reduction's
  type, `int` for a `weakint`; `UOp._min_max`, which has no case for a `REDUCE`.
- **tolk:** `Ops.running_bounds` and `Codegen.held`, which commits an
  accumulator and a local stage; `Shape.alloc` and `Shape.placeholder`, which
  refuse a weak type, so that what stores a weak node names `Ops.commit_dtype`
  of it.
- **Differs:** a sum or a maximum of weak integers over ranges has bounds, a
  sum's holding each partial result, and is computed at the type they commit it
  to, as every weak node is: `int32` where that holds them, and `int64` where
  nothing bounds them, as for a product. The accumulator states the bounds,
  which its reads have, and what reads it still reads a weak integer. `Spec`
  refuses storage that states bounds its type does not hold, as the words of a
  decomposed `int64` would. In tinygrad the accumulator is an `int`, and so is
  all that is computed from it.
- **Reason:** (e): `sum (r < 4) of (i s + r)`, stored as an `int64`, was `6,
  -2147483642, 6, -2147483642` for `s = 2^29`. tinygrad wraps the same kernel.
  Read without its bounds, a sum that indexes storage would index in 64 bits.
- **Pinned by:** the Codegen suite's `a reduction of weak integers holds each
  partial result`, `a sum of weak integers indexes storage` and `a stage of weak
  integers holds them past 32 bits`; the Ops suite's `vmin and vmax › hold a sum
  and a maximum of weak integers, at any count of terms` and `are those that
  storage states, at a read of it`; the Shape suite's `alloc and placeholder
  refuse a weak type` and `launch passes a weak scalar at a type that holds its
  bounds`; the Rangeify suite's `an argument of weak integers is stored at a
  type that holds them`; the Spec suite's `refuses storage that states bounds
  its type does not hold`; the Decomp_dtype suite's `the words of 64-bit storage
  state none of its bounds`.

## D757. A power asks of the float whether its exponent is an odd integer

- **tinygrad:** `codegen/decomp/transcendental.py` `xpow`, which casts the
  exponent to `int` and back, and takes the parity of the `int`.
- **tolk:** `Transcendental.xpow`.
- **Differs:** the exponent is an integer where it is its own truncation, and
  odd where its half is not.
- **Reason:** (e): an `int` holds neither an infinity nor an exponent of 2^31 or
  more, and a cast of one gives any value. In tinygrad `(-2) ** inf` is `-inf`
  for a half and NaN for a float and a double, where IEEE 754 gives `inf`, and
  `(-0.5) ** (2**53)` is NaN for a double, where it gives `0`.
- **Pinned by:** the Transcendental suite's `a negative base is NaN, and has a
  sign, where the C library's power is and has`, `pow_values.tolk`,
  `xpow_*.tolk`, `patterns_none_*.tolk`, `patterns_exp2_log2_float.tolk` and
  `patterns_sqrt_bfloat16.tolk`; the Codegen suite's `pow_*.tolk`.

## D758. An infinity converted to an integer is 0

- **tinygrad:** `dtype.py` `DType.const`, which gives an infinity the integer
  type's greatest or least value, and a NaN 0.
- **tolk:** `Dtype.const`.
- **Differs:** an infinity is 0 of an integer type of known width, as a NaN is.
- **Reason:** (e): a conversion of a float that the type can't hold is left open
  (D148), but one program must give it one value. A finite constant wraps to the
  type's width, so a step through a wider integer type changes nothing. An
  infinity did not: `i8(inf)`, stored by a kernel of 2 lanes and by one of 16,
  was -1 and 127, by which of the laws reached the conversion first.
- **Pinned by:** the Dtype suite's `const › of an integer type is one through
  any wider integer type` and `const.tolk`; the Shape suite's `symbolic_simple ›
  constants › a cast of an infinity or a NaN to an integer is 0`.
