# tolk tests

## Layout

- `<path>/` holds the suite of `lib/<path>.ml`, one executable named after
  the file: `dtype/test_dtype.ml`, `uop/op/test_op.ml`. A suite
  tests its module through its interface, and its goldens sit beside it.
- `support/` is the `tolk_test` library that every suite links: its
  `Golden` module turns goldens into tests, and it holds what several suites
  need and is hard to get right: reference interpreters, witnesses and
  generators over tolk types. A suite states its laws with windtrap's verbs,
  through no harness of its own. `tolk_run` (running kernels through the engine,
  and `Selection_suite`, what every renderer that writes instructions must compute),
  `tolk_gpus` (the GPUs), `tolk_spawn` (the compilers' child processes)
  and `tolk_simplification` (the value law of rewrites, for Shape's
  and Symbolic's suites) sit beside it, for the suites that need them. Its goldens
  `differs`, `kept_diff`, `kept_graph`, `lattice`, `listing`, `stale` and
  `stale_table` are fixtures of `Golden`'s suite; `programs/` holds tinygrad
  output (`gen/support/programs.py`) and feeds the bench.
- `compiles/` holds the executable CI runs before the tests. It fails where
  the host's default renderer or Clang does not compile for it, so that a job
  that has both fails instead of skipping the tests that need them.
- `gen/` generates the goldens from tinygrad.
- `REGRESSIONS.md` lists the tests of tinygrad that have no counterpart here,
  each with why. `../DIVERGENCES.md` lists where tolk differs from tinygrad.

A suite's stanza:

```lisp
(test
 (name test_dtype)
 (package tolk)
 (libraries windtrap tolk tolk_test)
 (deps
  (glob_files *.golden)
  (glob_files *.tolk)))
```

## Running

`dune build @packages/tolk/runtest` runs every test. A setting is read
once per process, so a suite whose tests need a setting of their own tags
them and runs twice: once without the tag, then with the variable set and
only the tag.

```lisp
(action
 (progn
  (run %{test} --exclude-tag assert-compile)
  (setenv
   ASSERT_COMPILE
   1
   (run %{test} --tag assert-compile))))
```

A stanza excludes a tag only to run it in another process, so `runtest`
leaves no test out, and a tagged run that selects nothing fails, so no
stanza names a tag its suite dropped. The suites that need a GPU skip
without one; Metal's run on macOS alone.

A suite's host kernels run in the instructions tolk writes on x86-64, and
through Clang on arm64 and riscv64. `MACHINE_CODE` chooses
(`Setting.machine_code`), for the suites of every package that compiles: run its
executable with the variable set to `1` or `0`, from its directory under
`_build/default`. `runtest` runs the suites that compile and run the most host
kernels both ways: their second run takes the renderer that is not the host's
default (`support/other_code`). A test of what a C program alone does takes its
renderer from `Run.clang`.

## Hardware checks

What no machine of the default run could check, to verify on the hardware
named:

- **NVIDIA:** a CUDA kernel stores an infinity converted to e4m3 or e5m2 as
  the format's greatest finite value of its sign, and `__half` and
  `nv_bfloat16` operations compute in their own type, as `cuda_fp16.hpp` and
  `cuda_bf16.hpp` declare (D17).
- **Contraction (D25):** a CUDA kernel compiled with `--fmad=false` and a HIP
  kernel compiled with `-ffp-contract=off` compute `a*b + c` with two
  roundings: `(1 + 2^-12)^2 - (1 + 2^-11)` is 0, not `2^-24`.
- **Widened tensor-core operands (D29):** on CUDA and HIP, a `float32`
  matrix product of `half` and `bfloat16` values widened first, run on the
  narrow-in, `float32`-out core, is within `Nx.contract`'s bound of the same
  product computed exactly.
- **Division (D50):** a CUDA kernel compiled by NVRTC and a HIP kernel
  compiled by comgr, at their default flags, divide floats with `/` as IEEE
  does, rounding once: `3 / 7` is `0x3edb6db7`, where the product by the
  reciprocal is `0x3edb6db8` (`division`'s operands).
- **The engine on each GPU:** the Tolk_engine suite's `GPUs` group runs
  recorded programs, loops, a gather and the `DEBUG` reports on Metal, CUDA,
  NV and AMD through rig, each skipping where the machine has no such GPU.

- **AMD's instructions:** no kernel that `Amd.renderer` writes has run on a
  GPU. The `on AMD` group of `renderer/amd/test_selected.ml` runs them on a
  gfx1200 or a gfx1201 beside comgr's code for the same kernels, which must
  write the same bits.

## Coverage and mutation

The library carries windtrap's coverage and mutation backends, which do
nothing until a build asks for them. For one module, here `Op`:

```sh
# Coverage: run the suite instrumented, then report each file's uncovered code.
dune build @packages/tolk/test/uop/op/runtest --instrument-with ppx_windtrap.coverage
dune exec windtrap -- coverage -u

# Mutation: each SURVIVED block is a change to the module that no test noticed.
dune exec --instrument-with ppx_windtrap.mutate \
  packages/tolk/test/uop/op/test_op.exe -- --mutate=packages/tolk/lib/uop/op.ml
```

A suite reads its goldens beside its executable, where dune copies them when
the suite runs, so run it once with `runtest` before running it with
`dune exec`.

Each mutant runs in a child forked after a dry run of the suite, so a module
that memoises its results (Shape's `fold_divmod_general`) answers the
mutant from the dry run's cache: its survivors and unevaluated mutants are not
verdicts. Rerun each with `--arm <site>`, which starts with an empty cache.

## Goldens

A golden is output recorded from tinygrad, in a file `<name>.golden` holding
its body and a final newline. A golden check is one line:

- **Text**, such as a listing of UOps or a rendered source: `Golden.text` is
  the test, named after the golden, that a text equals its body. Its failure
  prints the diff.

  ```ocaml
  Golden.text "elementwise_add.golden" (fun () -> listing kernel)
  ```

- **Table**: cells separated by tabs, the column names first, then one line
  per row. A cell is the text tinygrad prints for its value (`dtypes.f16`,
  `True`, `inf`). `Golden.cases` makes one test per row, named by its key
  cells (the first column by default), and gives the check the row's `cell`
  function. A failure names the row, and one bad row hides no other.

  ```ocaml
  Golden.cases "least_upper.golden" ~key:[ "a"; "b" ] (fun cell ->
      equal dtype (dtype_of_cell (cell "least_upper"))
        (Dtype.least_upper [ dtype_of_cell (cell "a"); dtype_of_cell (cell "b") ]))
  ```

  `Golden.columns` and `Golden.rows` give the table itself, for a claim about
  the whole table, such as that it has no column the suite does not check.

A group of golden tests is named by the `.mli` value it checks and the claim,
never by its reference: `create_schedule › orders each recorded kernel graph
as its golden states`, under which the rows keep the names `Golden` gives
them. A test's name carries no label of its source, such as `X › recorded`,
and never "as tinygrad does": a row with a `.tolk` beside its golden is not
tinygrad's output.

A golden is tinygrad's output, with each kernel body's parameters written
without a device (`gen/graph.py`, D170), and is never edited by hand. When a divergence
changes an output, the test that compares it states the difference in code and
names the entry, and it is that entry's pinning test.

Where tolk differs from tinygrad on purpose, `x.tolk` beside `x.golden` holds
tolk's output, and `Golden` reads it instead. Its first line names the entries
of `../DIVERGENCES.md` the difference belongs to. `support/golden.mli` states
its format, when it fails and what `-u` writes. Its rules:

- It holds tolk's output on the golden's own input and names the differences
  of its suite's stage alone, so it exists only where that stage differs. A
  stage that cannot read the golden's input keeps its own, and its test says
  why.
- Its entries are written by hand, also in a file that `-u` made.
- A table's `.tolk` holds the whole table. `Golden.cases ~differs` lists the
  rows that differ; where most do, a column names each row's entries, as
  `entries` in the Heuristic suite's `cases.tolk`.

## Graphs

A test's input graph is built with the UOp constructors, or read from an
**input golden**: a generator runs a tinygrad `Tensor` program and records the
graph that the program hands to the compiler (`graph.boundary`), or any graph
it builds. An output golden of a UOp graph (G-list) uses the same format, so
tolk has one text form of a graph.

In a suite, `Golden.sink "matmul.golden"` is the graph of an input golden, and
`Golden.graph "kernel.golden" (fun () -> sink)` is the test that a graph is an
output golden; its failure is a diff of the two texts. The library's
`Graph.of_string` and `Graph.to_string` read and write the text itself, which
is also the form of the programs and schedules the disk cache keeps. Reading a node checks that
its written dtype is the one tolk derives from its op, sources and arg.

### The graph format

The body of a graph golden lists the nodes under a sink, one per line, in
topological order:

```
<index> <op> <dtype> [<sources>] <arg>
```

```
4 Ops.CONST dtypes.weakint [] 16
5 Ops.BUFFER dtypes.f16 [4] ParamArg(slot=1, dtype=dtypes.f16, device="CPU")
6 Ops.CAST dtypes.f32 [5] dtypes.f32
7 Ops.REDUCE dtypes.f32 [6] (Ops.ADD, 1)
```

- **index** is the line's position, from 0. A node comes after its sources
  and after the nodes that its arg holds. Sources are visited first, in order,
  so a graph whose args hold no node is in `UOp.toposort` order.
- **op** prints as `Op.pp` does, and **dtype** as `Dtype.pp` does. A node's
  dtype follows from its op, sources and arg; it is written so that a reader
  can check that it derives the same one.
- **sources** are indices of earlier lines.
- **arg** is left out when it is `None`. It is a value:

| Value | Written as |
|---|---|
| none, booleans | `None`, `True`, `False` |
| integer | decimal, of any size: `-3`, `340282366920938463463374607431768211456` |
| float | the shortest decimal that reads back as the same double, as Python's `repr` writes it: `1.0`, `-0.0`, `1e-05`, `1e+16`, `inf`, `-inf`; `nan` for the positive quiet NaN, and any other NaN as its bits in hex: `nan(0xfffffc0000000000)` |
| the invalid constant | `Invalid` |
| string | in double quotes; `"`, `\`, newline and tab escaped as `\"`, `\\`, `\n` and `\t`, and every other byte outside printable ASCII as `\xHH` |
| bytes | as a string, prefixed with `b`: `b"\x7fELF"` |
| data type | as `Dtype.pp` prints it: `dtypes.f16` |
| enumeration | `<Enum>.<NAME>`: `Ops.ADD`, `AxisType.WEAK`, `AddrSpace.GLOBAL` |
| node | `%` and its index: `%12` |
| tuple | `()`, `(v,)`, `(v, w)` |
| record | `<Name>(<field>=<value>, ...)`, fields in declaration order, each field left out when it holds its default |

A record's fields that are runtime state are never written: `ParamArg.buffer`
holds a device buffer, which `tolk.engine` owns. A graph whose `CallInfo`
holds a gradient function cannot be written, since tolk does not
differentiate.
Node metadata, a side table of debugging names outside the node, is not
written either.

Hash-consing makes each node unique, so a graph has one text: two equal
graphs are two equal goldens, and a diff starts at the first node that
differs.

### Arg kinds

These are the args tinygrad's operations take. The list is the union of a
reading of `uop/ops.py` and `codegen/*` with a count of every arg built while
tinygrad's tests run: all of `test/null` but `test_disk_cache`, and `test_ops`,
`test_tensor` and `test_symbolic_ops` of `test/runtime` on
the CPU. The writer wrote every sink, linear and program those runs built,
about 330,000 graphs, and refused none.

| Op | Arg |
|---|---|
| the ALU ops, `INDEX`, `SHRINK`, `STACK`, `RESHAPE`, `EXPAND`, `PAD`, `GROUP`, `END`, `BARRIER`, `IF`, `ENDIF`, `BACKEDGE`, `DETACH`, `CONTIGUOUS_BACKWARD` | none |
| `AFTER` | none, or tolk's own `True`: its stores write disjoint elements (D405) |
| `LOAD`, `STORE` | none, or a string: a flag of the access, such as `"nontemporal"` |
| `CONST` | an integer, a boolean, a float or `Invalid`; its dtype follows from the kind: `dtypes.weakint`, `dtypes.bool`, `dtypes.weakfloat` and `dtypes.bool` |
| `CAST`, `BITCAST` | the target data type |
| `PERMUTE` | a tuple of integers, the order of the axes |
| `REDUCE` | `(<op>, <count>)`: the reducing operation and how many leading axes it reduces, as `(Ops.ADD, 1)` |
| `RANGE` | its `AxisType`, then the axis id, one or more integers: `(AxisType.LOOP, 0)`, `(AxisType.WEAK, 1, 0)` |
| `NOOP` | none, or tolk's own: as `RANGE`'s, that of the range whose branch, or meeting of threads, ends at this place in a program's instructions |
| `SPECIAL` | a string, the name of the launch dimension: `"gidx0"` |
| `COPY` | a device |
| `LINEAR` | none, or a string |
| `NATIVE` | `NativeInfo` |
| `SOURCE` | a string |
| `BINARY` | bytes |
| `WMMA` | `((<N>, <M>, <K>), <input data type>, <threads>, <upcast axes>)`, the upcast axes a tuple of tuples of `(<range argument>, <size>)` pairs, a range argument as a `RANGE` writes it |
| `PARAM`, `BUFFER`, `ALLOC`, `EXTERN` | `ParamArg` |
| `CALL` | `CallInfo` |
| `SINK` | none, or `KernelInfo` |
| `STAGE` | none, or `StageOpts` |
| `PROGRAM` | `ProgramInfo` |

The records, with their fields in order:

| Record | Fields |
|---|---|
| `ParamArg` | `slot` integer, `dtype`, `vmin_vmax` a pair of constants, `name` string, `addrspace` `AddrSpace`, `device` a device, `volatile` boolean, `val` a constant, and tolk's own `phase` and `align` integers (D54, never in tinygrad's goldens); `image` and `spec` are excluded, `buffer` and `bind_on_realize` are runtime state, and none is written |
| `KernelInfo` | `name` string, `applied_opts` and `opts_to_apply` tuples of `Opt` (the second may be none), `estimates` `Estimates` or none, `beam` integer, `optimized` and `kernel` booleans; tolk's own `split`, a triple of a size and two integers (D80), and `row` boolean (D511) |
| `Opt` | `op` `OptOps`, `axis` integer or none, `arg` an integer, a tuple, or none |
| `Estimates` | `ops`, `lds`, `mem`: each an integer or a node |
| `ProgramInfo` | `global_size` and `local_size` tuples, each item an integer or a node, `params` a tuple of nodes, `globals`, `outs` and `ins` tuples of integers, `target` `Target` |
| `Target` | `device`, `renderer`, `arch`, `interface`, `indices`, `props`: strings |
| `CallInfo` | `grad_fxn` (never written), `precompile`, `precompile_backward` and `inline` booleans, and tolk's own `loop` boolean and `write` pairs of integers; a `CallInfo` carrying `hcq` does not read, and one whose `precompile_backward` is `True` does not read, since tolk does not differentiate |
| `NativeInfo` | `code` string, `fmt` boolean, and tolk's own `ins` boolean, that the code names an instruction (D748) |
| `StageOpts` | `device` a device or none, `addrspace` `AddrSpace`, `removable` boolean, and tolk's own `broadcast` boolean (D77) |

A device is a string. The enumerations are `Ops`, `AxisType`, `AddrSpace` and `OptOps`.
`PYLITERAL`, `REWRITE_ERROR` and the operations of
several devices (`MSELECT`, `MSTACK`, `UNSHARD`, `ALLREDUCE`) are excluded
operations, and the arg kinds of the excluded ISA path (register
records, integer instructions) are not part of the format.

The format serves the G-list goldens too, in place of the listing
`uop/uir.py` prints. That listing drops information: it inlines constants
into their users, leaves out fields equal to their defaults, and writes
objects inside an arg as their repr. A golden in the graph format pins the
whole graph, and a mismatch reads as a diff of nodes. The listing is `Uir`'s
own output, and its goldens test `Uir`.

## Generating goldens

`gen/<path>.py` generates the goldens of `<path>/`. It declares
each golden as a function, named after the golden, with the decorators of
`gen/golden.py`:

```python
from golden import listing, table, text
from tinygrad.dtype import dtypes, least_upper_dtype

@table
def least_upper():
    return ["a", "b", "least_upper"], [(a, b, least_upper_dtype(a, b)) for a in ... for b in ...]
```

`@table` returns the columns and the rows, whose values it prints with
`repr` (strings stay as they are). `@text` returns the text, and
`listing(uops)` is the listing tinygrad prints for a list of UOps. `@graph`
returns a sink, which `gen/graph.py` writes in the graph format;
`graph.boundary(*tensors)` is the sink a `Tensor` program hands to the
compiler:

```python
from golden import graph
from graph import boundary

@graph
def matmul():
    a, b = Tensor.empty(4, 8, device="CPU"), Tensor.empty(8, 3, device="CPU")
    return boundary(a @ b)
```

A codegen pass's input is recorded where the pipeline hands it over:
`graph.kernels(*tensors)` is the kernels a `Tensor` program compiles, and
`graph.stage(name, kernel, renderer)` is the sink that compiling `kernel` for
`renderer` hands to the pass `name`: a `graph_rewrite` by its name,
`"apply_opts"` (the kernel that kernel optimization receives) or
`"linearize"`.

A golden's file is its body and a final newline. The tinygrad commit the
goldens come from is `TINYGRAD` in `gen/generate.py`. `gen/manifest` records
it on its first line, and below it, as `# tinygrad COMMIT MODULE`, the commit
of each module regenerated alone since `TINYGRAD` last moved.

`gen/generate.py` runs each generator in a fresh interpreter, with a scrubbed
environment, and makes each golden in a process forked from it, so that no
golden sees the state another left in tinygrad, such as its buffer numbering.
It runs against the tinygrad checkout `_tinygrad_next` of the main working
tree, which must be clean and at the commit the script pins: a golden is the
output of unmodified tinygrad. `--tinygrad DIR` names another checkout: in a
new repository, `git fetch --depth 1 https://github.com/tinygrad/tinygrad.git
COMMIT`, `COMMIT` being `TINYGRAD`, then `git checkout FETCH_HEAD`, gives one.
No golden needs a GPU or its toolchain: the compilers of Metal and CUDA
renderers are stand-ins with the real ones' cache keys that compile nothing.
`codegen/prepare` runs a host kernel, which off x86-64 needs a `clang` on
`PATH`. tinygrad folds a sine, a logarithm and the powers with the host's C
library, so goldens are recorded on Linux with glibc: another C library moves
the few that fold one in its last bits. No Python runs at test time. To
regenerate:

1. `uv run packages/tolk/test/gen/generate.py --check` writes nothing,
   prints the diff of every golden that would change, names every golden no
   generator declares, and fails if there is one of either.
2. `uv run packages/tolk/test/gen/generate.py` writes the goldens and
   `gen/manifest`, and removes every golden no generator declares. `MODULE`
   arguments, such as `dtype` or `uop/op`, limit the run to those generators.
3. Review every changed golden with `git diff` before committing it, and
   explain each change from tinygrad's source.

To move to another tinygrad commit, check it out in `_tinygrad_next`, change
`TINYGRAD` in `gen/generate.py`, and regenerate: the diff shows what moved. A
golden tolk no longer matches is a port bug or a divergence to record. A run
of some modules records the new commit for them alone, so the goldens can move
module by module, each checkable with `--check MODULE`; a run of all of them
leaves one commit on the manifest's first line.

`uv run packages/tolk/test/gen/record.py entries` fails if an entry of
`DIVERGENCES.md` cites a file or a name that tinygrad or tolk has not. With the
commit the pin moves from as its argument, it lists the entries whose
definitions in tinygrad changed, each to read again. `record.py tests` does the
same for `REGRESSIONS.md`: with that commit, it lists the tests of tinygrad that
changed, less those that have no counterpart in tolk.

### Instruction encodings

`renderer/x86/encodings.txt`, `renderer/arm64/encodings.txt`,
`renderer/riscv64/encodings.txt` and `renderer/amd/encodings.txt` hold an
instruction a line: its bytes, a tab and its text. No tinygrad output is in them:
each suite writes the texts from its module's rows (`Encodings`), and
`gen/assemble.py` the bytes, which are Clang's. After a change to the rows:

1. Run the suite's executable with `-u`, which writes the new lines without
   bytes.
2. `uv run packages/tolk/test/gen/assemble.py` fills them, and with `--check`
   fails if a line's bytes are not Clang's.

No assembler reads NVIDIA's instructions, so the words of
`renderer/nvidia/encodings.txt` come first: `gen/ptxas.py` compiles kernels in
PTX and keeps the words ptxas gives them, and the suite writes their texts.
After a change to the rows, add a kernel to the script that has the new
instruction, then:

1. `uv run packages/tolk/test/gen/ptxas.py` writes the words, and with `--check`
   fails if ptxas no longer gives one of them.
2. Run the suite's executable with `-u`, which writes their texts and drops the
   words that are of no row.

`renderer/amd/kernels.txt` holds whole kernels as LLVM compiles them for
gfx1201, with the instructions that wait. The suite of AMD's waits holds its
checker and tolk's own waits to them. `gen/amdgpu.py` writes the file from the
HIP goldens of `renderer/cstyle` and a few kernels of its own, and with `--check`
fails if Clang gives another. It needs Clang 22, which `--clang` names: earlier
ones do not know every rule.
