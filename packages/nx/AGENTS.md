# nx

n-dimensional arrays as values on device sets: a dtype, a shape and a
placement over the set the value's brand names, and operations that the
set's kernel library computes where their operands lie. Everything else in
raven exchanges `Nx.t` values and `Nx.Ptree` structures.

## Structure

- `nx` is `nx.mli` over private modules. `nx.array` holds dtypes, layouts
  and arrays over rig buffers, with the door of `nx_array.h` through which
  C kernels claim arrays. `nx.kernel` holds `Nx_kernel.S`, the contract a
  kernel library implements, its programs (`Prog`) and `nx_kinds.h`.
- `nx.cpu` computes on memory the host addresses, `nx.cuda` on NVIDIA
  GPUs of sm_89, `nx.amd` on AMD GPUs of RDNA4 and `nx.metal` on Apple
  GPUs of the Apple7 family or later. No kernel library uses another's
  code; `nx.cuda` and `nx.amd` share `lib/gpu` (`nx_gpu`): device headers
  each compiles into its own code object, the Fourier transforms' tables,
  made on the host, and padded loads' descriptors (`Pad`). A GPU set
  computes eagerly when `Nx.devices` mints it with `~kernels`; other sets
  of GPUs compute under `Rune.jit`.
- `nx.cuda`'s device code is compiled into committed sm_89 cubins:
  regenerate them with `uv run packages/nx/lib/cuda/kernels/gen.py`, check
  them with `--check`.
- `nx.amd`'s device code is compiled into a committed gfx12-generic code
  object and `kernels.ml`: regenerate them with
  `uv run packages/nx/lib/amd/kernels/gen.py`, check them with `--check`.
- `nx.quant`, `nx.ragged` and `nx.wide` build on `Nx` and `nx.array`
  alone, `Nx.Prim` included, with no C and no kernels. `nx.io` reads a
  file's bytes into host values and writes values of any set to a sink,
  with no file and no `unix`; `nx.io.unix` joins it to the disk's files.

## Boundaries

- nx defines no derivative and no compiler. `Nx.Prim`'s interpretations
  give operations other meanings; rune answers nx through them from
  outside. nx's docs name rune's functions only as examples.
- An operation computes where its operands lie. `Nx.place` moves a value;
  a mismatch raises naming the `place` to write. Between devices an
  operation moves only bytes no placement could have put where its result
  lies: a fold's partials and the parts of the result they close into,
  which don't exist before the fold; and on a set of mixed architectures,
  the result windows one device computes and copies to the others. A
  gather's or a scatter's positions that the operation cannot read where
  they lie also move, as `nx.mli`'s Routing section states, so the values
  they index keep their cuts, though a placement could have put them
  there. Anything else a placement could have arranged in advance is the
  user's `Nx.place`. A product asked for its sum
  (`~sum:true`) leaves one that `Nx.place` closes, and an operation not
  linear in a sum raises.
- A set's kernels are fixed when `Nx.devices` mints it: nx.cpu for
  host-run devices, else none unless `~kernels` names a library. On a set
  without kernels a creation is made on its devices with the host form's
  bits; every other
  operation that makes elements raises. After a kernel declines, nx
  raises. Nothing computes on the host in a set's place.
- rig holds bytes; a kernel library computes. A dependency edge that adds
  link weight to every user of a device blocks a design.
- A kernel library's `.mli` states what it computes on, the cases it
  declines, the associations, algorithms and bounds the contract leaves
  to it, and whether domains may call it concurrently, then includes
  `Nx_kernel.S`. Nothing is added to `Nx_kernel.S` without being asked.
- tolk is the only compiler. Kernel libraries never generate code at run
  time, and implement operation families: no kernel for a named formula
  (RoPE, AdamW, SwiGLU, a norm's tail).

## Semantics

- Floats narrower than `float32` compute in `float32` and round once;
  8- and 16-bit integers compute at 32 bits and wrap. Floats keep IEEE NaN
  and infinities.
- nx.cpu computes each kind by its function in `nx_kinds.h`: one
  polynomial, fma where written, `-ffp-contract=off`, no `-ffast-math`,
  subnormals kept, so its bits, NaNs aside, match on every target. The
  coefficients come from `test/kernel/gen/kinds.py`.
- On nx.cpu, layout and thread count never change a bit of a result, except
  a NaN's sign and payload where `Nx_kernel.Prog` leaves them unspecified:
  tests compare such NaNs as a class.
- One Threefry generator, `Nx.Rng`. Its key is an `int32` array, so it can
  be a structure's leaf, a jit input or a vmap axis. A draw is a program of
  kinds and integer arithmetic, and `dirichlet`'s row sums are integer
  sums, so a draw has the same bits on every kernel library, at every
  placement and under `Rune.jit` on the host and NVIDIA GPUs.
- A value made from numbers is a host value; `_at` and `_like` forms make
  it at a placement. Code for every set makes its constants at `Nx.beside`
  of its operands, under a locally abstract set type.
- `Nx.donate` lets one consumer write over the donor's memory, only where
  it reads that memory at the result's own index and the memory is
  C-contiguous, unshared, and of the result's shape and dtype. The result
  is the same either way.
- A fix that changes results or random draws takes the correct version.
  The commit body states the change.
- No public `Nx` renames. Departing from a name or behaviour array users
  expect needs a clear win. Linear algebra and FFT live at `Nx`'s top
  level.

## Kernels and performance

- Contraction runs at vendor parity (ratio at most 1.02) in every kernel
  library; every other kernel within 1.5x of the vendor. Vendor libraries
  are measured outside the repo, never linked.
- Close a gap from a permissive reference (BLIS, libxsmm, SLEEF, CUTLASS,
  CK), writing our own code. Check its licence first; never GPL. Never read
  the instruction stream of a proprietary library. Code that follows
  LAPACK, ReLAPACK or pocketfft keeps its `LICENSE-*` notice.
- On x86-64 every nx.cpu unit but `target.c` is built for nx.cpu's floor,
  AVX2, FMA, F16C and BMI2 (`probe/avx2.ml`), which is no psABI level.
  Code that runs before `target.c` checks the host stays there.
- nx.cpu's C compiles under OCaml's `-fno-strict-aliasing`: a store through
  any pointer may change a field, so gcc keeps scalar a loop whose bound or
  array is read through a pointer (`e < c->dv`, `g->hash[q]`). Read both into
  locals first.
- A kernel's external is never `[@@noalloc]`: the door may run OCaml.
- Benches are `bench/array`, `bench/kernel` and `bench/nx`. A baseline
  comes from thumper's bless proposal, never by hand.

## Tests

- `test/test_*.ml` for `nx`, `test/<library>/` for each sub-library.
  Generators under `gen/` run through `uv run` and make the goldens.
- `test/kernel/` runs its laws on nx.cpu (`Nx_kernels_support`) and on the
  GPUs of `Cuda_kernels`, `Amd_kernels` and `Metal_kernels`.
  Contraction and linear algebra, which differ by target table, run on
  every table the host runs (`cpus`), base first.
