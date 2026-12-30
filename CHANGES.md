# Changelog

All notable changes to this project will be documented in this file.

- Only document user-facing changes (features, bug fixes, performance improvements, API changes, etc.)
- Add new entries at the top of the appropriate section (most recent first)

## [1.0.0~beta1] - Unreleased

raven now compiles OCaml functions of nx arrays into kernels for CPUs and GPUs.
In alpha3, arrays computed on the CPU alone and rune had no compiler.
`Rune.jit` records a function's nx operations, `tolk` turns them into kernels
and `rig` runs the kernels on the device. All three are part of raven, down to
the code that talks to NVIDIA's and AMD's kernel drivers. `tolk` writes the
machine code of x86-64 hosts itself. By default, compiling a kernel for another
device still needs the device's compiler. Clang compiles the kernels of arm64
and riscv64 hosts, and NVRTC, ROCm's comgr and Apple's MTLCompiler compile GPU
kernels; `tolk` loads those three at run time.
[The release post](https://github.com/raven-ml/raven/blob/main/docs/blog/2026-11-23-raven-beta1.md)
goes into more detail.

Highlights:

- Our gpt-oss-20b app has no kernel written by hand, and decodes 126 tokens a
  second on an NVIDIA RTX 5000 Ada, against vLLM's 122
  ([measurements](https://github.com/raven-ml/raven/blob/main/apps/gpt-oss/PERFORMANCE.md)).
  Its speed on AMD GPUs is not measured yet (Tolk).
- `rig` drives NVIDIA GPUs through CUDA or through NVIDIA's kernel driver
  alone. Through the kernel driver, gpt-oss-20b decodes 132 tokens a second on
  the RTX 5000 Ada, 4% faster than through CUDA. We have run `rig` on an M1
  Max, an RTX 5000 Ada and a Radeon AI PRO R9700. None of our test machines
  runs Windows (Rig).
- An nx array's type names the set of devices it lies on. nx computes eagerly
  on NVIDIA GPUs of sm_89, AMD GPUs of RDNA4 and Apple GPUs of the Apple7
  family or later, and other GPUs compute only under `Rune.jit` (Nx).
- A model's parameters can be a record of the program's own type, and
  `[@@deriving ptree]` can write that type's `walk`. `Rune.grad` returns their
  gradient as that record and a `vega` optimizer steps it. The program writes
  its own training loop (Rune, Vega, Kaun, Ppx_ptree).
- `jera`'s solvers, minimizers and integrators run under `Rune.jit` and rune's
  derivatives, and a whole `norn` run, warmup included, compiles as one
  program. No test runs `norn` on a GPU (Jera, Norn).
- On the 12 models of our parity tests, from GPT-2 to gpt-oss, `brot` gives the
  same ids as Hugging Face's `tokenizers` 0.23.1. alpha3 gave other ids for
  GPT-2, BERT and Llama (Brot).

beta1 needs OCaml 5.5, where alpha3 needed 5.2. `brot` and `lz` still build on
5.2, and `munin` on 5.4. Code written for alpha3 has to be ported, and the
APIs will keep changing until 1.0. We rewrote `nx`, `rune`, `kaun`, `fehu`,
`hugin`, `talon` and `quill`, and `brot` ports mostly by renames. Where alpha3
code still builds or runs, ported or not, and now gives other results, its
package's section lists it first, since no compiler error points to it.

Eight packages are new: `tolk`, `rig`, `norn`, `vega`, `jera`, `ppx_ptree`,
`munin` and `lz`. `opam install raven` installs every package below except
`ppx_ptree`. `munin` replaces `kaun-board`, `vega` holds kaun's optimizers,
`Nx.Ptree` replaces `Kaun.Ptree` and `lz` replaces `nx.zip`. `mynd` replaces
`sowilo` and lives in
[`contrib/`](https://github.com/raven-ml/raven/blob/main/contrib/README.md),
whose packages release on their own schedule. beta1 releases no `kaun-board`,
`sowilo` or `mynd`, and alpha3's `sowilo` requires nx 1.0.0~alpha3. `nx-oxcaml`
moved to a repository of its own.

raven builds and installs with no system library beyond OCaml, where alpha3's
`nx` needed OpenBLAS, LAPACKE, zlib and pkg-config and `hugin` needed Cairo and
SDL2. On x86_64, `nx.cpu` needs AVX2, FMA, F16C, BMI2, SSE4.2 and POPCNT.
[Installation](https://github.com/raven-ml/raven/blob/main/docs/manual/installation.md)
sorts platforms into tiers. A bug on Linux (x86_64 and arm64, with glibc),
macOS on arm64 or Windows on x86_64 (mingw-w64) blocks a release, and
big-endian and 32-bit systems are unsupported.

### Nx

N-dimensional arrays as values on device sets.

We rewrote `nx` for beta1 around `rig`'s devices. An array is a value of type
`('v, 's, 'd) Nx.t`, where `'d` names the device set it lies on. Nothing
changes an array once it is made. `Nx.devices` mints a set, `Nx.place` moves
an array to it, and an operation computes where its operands lie. `nx.cpu`
computes on the host, `nx.cuda` on NVIDIA GPUs of sm_89, `nx.amd` on AMD GPUs
of RDNA4 and `nx.metal` on Apple GPUs of the Apple7 family or later. Other
GPUs compute only under `Rune.jit`.

Code written for alpha3 has to be ported. Host code that creates arrays,
computes on them and reads them back mostly builds as it was. `create`,
`zeros`, `arange`, arithmetic, reductions, `slice`, `reshape`, `matmul`,
`item` and `to_array` keep their names and arguments, except `?out`.

These calls build unchanged, or after the port in the next list, and now
behave differently:

- `mean` of complex numbers divides each part of the sum by the count, so an
  infinite part no longer makes the other part NaN.
- `Nx.tensordot a b` without `~axes` sums `a`'s last two axes with `b`'s first
  two, so two matrices of one shape give a 0-d value. alpha3 computed
  `Nx.matmul a b`.
- `Nx.qr a` gives the reduced factors, `q` of `[m; k]` and `r` of `[k; n]` for
  `k = min m n`. alpha3's code gave the complete ones, `[m; m]` and `[m; n]`,
  though its doc named `` `Reduced `` the default. Pass `~factors:Complete`.
- `Nx.standardize x`, `Nx.fftshift x` and `Nx.ifftshift x` work along the last
  axis, where alpha3 took every axis. Pass every axis in `~axes`.
- `Nx.solve` and `Nx.inv` of a matrix with a zero pivot, and `Nx.cholesky` of
  one that is not positive definite, give NaN where alpha3 raised
  `Invalid_argument`. Test the result with `Nx.isnan`.
- `Nx.maximum`, `minimum`, `maximum_s`, `minimum_s` and `clamp` give NaN where
  an operand is NaN. alpha3 compared with `>` and `<`, so `maximum nan 1.` was
  `1.`, a ReLU written `maximum_s x 0.` turned NaN into `0.` and `clamp`
  turned it into a bound. `where (greater a b) a b` is alpha3's `maximum a b`.
- ``Nx.correlate ~padding:`Same`` with a kernel of even length `k` reads `x`
  (of length `n`) from `i - k / 2` for value `i`, where alpha3 read from
  `i - (k - 1) / 2`. For `x` the numbers 1 to 7 and the kernel
  `[|1.; 10.; 100.; 1000.|]`, it gives `2100., 3210., ..., 765.`, where alpha3
  gave `3210., 4321., ..., 76.`. A kernel longer than `x` gives `k` values,
  where alpha3 gave `n`. For a real kernel, alpha3's values are the `n` values
  of `` `Full `` from value `k / 2`. Under every padding, a complex kernel is
  now conjugated.
- `Nx.mean` of no element is NaN over floats, where alpha3 gave `0.`. Over
  integers it is the exact mean truncated toward zero, where alpha3 divided a
  sum that wraps. An integer mean over an empty axis raises.
- `Nx.cast` from a float to an integer dtype truncates toward zero and
  saturates, and NaN gives `0`. alpha3 used C's conversion, which is undefined
  for NaN and values out of range.
- Integer `Nx.div` by zero gives `0`, and integer `Nx.mod_` by zero gives the
  dividend. alpha3 aborted the process.
- `Nx.take` reads zero at a position outside its axis, a negative one
  included. alpha3 counted a negative position from the end, and by default
  raised at one outside the axis.
- `Nx.Infix.(-x)` is `Nx.neg x`. It was `Nx.logical_not x`.
- `Nx.of_bigarray b` copies `b`, so later writes to `b` no longer reach the
  array. `Nx.Host.wrap` reads a flat bigarray in place.
- A seed draws other numbers. A key was an `int` that an integer hash split,
  and is now two 32-bit words that Threefry-2x32 splits.
  `Nx.Rng.with_key (Nx.Rng.key 42) f` builds in both versions and draws
  another stream.
- `Nx.set idx v x` returns `x` with `v` at `idx`. alpha3's `set indices t v`
  wrote `v` into `t`. The two arrays have one type, so alpha3's `set [ i ] x v`,
  ported as `Nx.set [ Nx.I i ] x v`, builds. It then raises `Invalid_argument`
  as it runs, since `x` does not broadcast to a selection of `v`.

The changes most ported code meets:

- `('a, 'b) Nx.t` is `('v, 's, 'd) Nx.t`. An array made from numbers lies on
  the host, whose set is the type `Nx.host`. The aliases take the set, so
  alpha3's `Nx.float32_t` is `Nx.host Nx.float32_t`.
- `?out` is gone, and so are `blit`, `set_item`, `set_slice`, `put`,
  `index_put`, `put_along_axis`, `.%{}<-` and `.${}<-`. `Nx.set` and
  `Nx.scatter` return the updated array, a copy unless the target is given up
  with `Nx.donate`. `set_item [ i; j ] v x` is
  `Nx.set [ I i; I j ] (Nx.scalar_like x v) x`.
- Draws are `Nx.Rng`'s. `Nx.rand` and `randn` are `Nx.Rng.uniform` and
  `normal`. `randint`, `bernoulli`, `categorical`, `permutation` and
  `truncated_normal` move into `Nx.Rng`, with bounds and probabilities as
  arrays. `Rng.run ~seed f` is `Rng.with_key (Rng.key seed) f`.
- Positions are `int64`, in `take` and `take_along_axis` and from `argmax`,
  `argmin`, `argsort`, `argwhere`, `nonzero` (now a list), `matrix_rank` and
  `lstsq`'s rank.
- Dtype constructors are `Nx.Dtype`'s, as `Nx.Dtype.Float32`. `BFloat16` is
  `Bfloat16`, each `UInt` constructor is `Uint` (`Uint8`), and `Float8_e4m3` is
  `Float8_e4m3fn`. The new `Float4_e2m1fn` and `Bit` break exhaustive matches.
- `svd`, `svdvals`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `slogdet`, `lstsq`,
  `cond`, `rfft`, `irfft`, `fftfreq` and `rfftfreq` take their result's dtype
  first, as in `Nx.svd Nx.float32 a`. alpha3 fixed it, `float64` for most.
- Options are variants: `cholesky ?upper` and `eigh ?uplo` are
  `?triangle:(Lower | Upper)`, and `qr ?mode` and `svd ?full_matrices` are
  `?factors:(Reduced | Complete)`. `fft ?axis ?n` is `fft ?axes ?s`.
- `concatenate` requires `~axis`, where alpha3 flattened without it, and
  `unsqueeze` requires `~axes`. `einsum "ij,jk->ik" [| a; b |]` is
  `einsum (Nx.Pattern.v "i j, j k -> i k | j") [ a; b ]`.
- `nx.core` and `nx.buffer` are `nx.array`, `nx.backend` is `nx.kernel` and
  `nx.c` is `nx.cpu`. `nx.effect` is gone, and a library that handled its
  effects interprets `Nx.Prim` instead. `nx` needs OCaml 5.5 and drops OpenBLAS,
  LAPACKE, zlib, pkg-config, `dune-configurator` and `logs`. On x86-64, `nx.cpu` needs AVX2,
  FMA, F16C, BMI2, SSE4.2 and POPCNT, and raises `Failure` as it initialises
  without them.
- `Nx_io` opens no file. `Nx_io.load_npy path` is
  `Nx_io_unix.load path Nx_io.Npy.decode`, from the new `nx.io.unix`, and an
  error is `Error msg` where alpha3 raised `Failure`. `Nx_io.Npz.decode` and
  `Nx_io.Safetensors.decode` give an `Nx_io.Archive.t` where `load_npz` and
  `load_safetensors` gave a `(string, packed) Hashtbl.t`, with `to_list` and
  `find` for `Hashtbl.fold` and `Hashtbl.find_opt`. `Nx_io.Image.decode`
  keeps the file's channels, from 1 to 4, where `load_image` gave three.
- `Nx_io.Safetensors.decode` refuses a file whose metadata gives a key twice,
  naming the key: the format disallows it. Alpha3 loaded such a file.

New:

- GPU kernels, passed to `Nx.devices ~kernels`. `nx.amd`'s have run on a
  gfx1201 alone. `nx.metal`'s are checked on the Apple7 and Apple8 families,
  have no float64 or complex128 arithmetic and read float32 and bfloat16
  subnormals as zeros. A process's first call of a family of Metal kernels waits
  while Metal compiles them, up to about 0.3 seconds on an M1 Max. Where kernels
  decline a case, the operation raises `Invalid_argument` naming the `Nx.place`
  onto a set that computes it. A small `Nx.svd` on `nx.cuda` and `nx.amd`
  stops once a sweep's rotations lie within what their own rounding leaves,
  where it could trade two states of a column until its limit and give NaN.
- An array can be cut across a set's devices (`Nx.Placement.split ~axis`,
  `Nx.Placement.mesh`), and each device computes its window of a result.
- An operation returns once its work is submitted. `Nx.sync`, a read and a
  `place` onto the host wait for it. `Nx.check` raises where a condition on
  data fails, at the call on the host and at the next wait elsewhere.
- A row of a batch keeps its bits whatever the other rows hold, at fixed
  shapes, eagerly and under `Rune.jit`.
- `Nx.Ptree` describes a structure of arrays by its `walk`, to map, place,
  cast and save a model's parameters. It replaces `Kaun.Ptree`.
- `Nx.Prim` holds `nx`'s operations as data, and `Nx.Prim.interpret` gives them
  another meaning, as `Rune.grad` and `Rune.jit` do. Its operations may change
  in any release before nx 1.0.
- `Nx.contract` and `rearrange` over `Nx.Pattern`, `conv`, `conv_transpose`,
  `attention` over dense or paged keys and values, `lu`, `solve_triangular`,
  `dct`, `dst`, `stft`, `top_k`, `unique`, `searchsorted`, `quantile`,
  `histogram`, `reduce_segments`, `associative_scan`, special functions such
  as `lgamma` and `gammainc`, and the `float4_e2m1fn` and `bit` dtypes.
- `Nx.logit_ndtr`, `logit_gammainc` and `logit_betainc` give the normal, gamma
  and beta distribution functions as log odds, one number that holds both tails
  however small. `logit_ndtri`, `logit_gammaincinv` and `logit_betaincinv` are
  their inverses.
- `Nx.extract_patches` and `combine_patches` default `?stride` and `?dilation`
  to ones and `?padding` to none, as `conv` does. alpha3 required them.
- `Nx.Rng` samples `exponential`, `gamma`, `beta`, `poisson`, `binomial`,
  `dirichlet` and others, with the same bits on every kernel library and at
  every placement.
- `Nx_io` reads GGUF, PyTorch checkpoints and FLAC, and reads and writes
  TIFF, WAV and HDF5. A load maps the file's pages, and an array aligned in
  them is read in place. `Nx_io.Hdf5.encode` writes groups, datasets
  contiguous or chunked and compressed, and attributes, strings among them
  as the variable-length strings h5py writes a `str` as, in the form
  libhdf5 writes by default, and libhdf5 reads, copies, appends to and
  rewrites the file.
  `Nx_io.Hdf5.strings` reads fixed-length and variable-length strings, the
  form h5py writes a `str` in, and an attribute of strings reads as strings.
  `nbytes` of `Nx_io.Npz`, `Image`, `Tiff` and `Hdf5` gives the bytes a decode
  or a read will return, so that a program can refuse a large file first.
- `nx.quant` holds weights in GGUF's Q8_0, Q4_K, Q6_K and IQ4_NL formats and in
  MXFP4, as matrices that products and kaun's layers read from their bytes
  (`Nx_quant.matrix`), `nx.ragged` rows of varying lengths over `int64` offsets
  and `nx.wide` double-word numbers, pairs of floats that carry 106 significand
  bits at float64.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/nx/doc/index.md)
starts from a first program, and
[the I/O page](https://github.com/raven-ml/raven/blob/main/packages/nx/doc/04-io.md)
covers files.

### Tolk (new)

- `Rune.jit` compiles two gathers it reads as one where one position is loaded
  at the other, as `xs[parent[parent[i]], parent[i], 1]`. It raised
  "graph_rewrite does not terminate".
- An infinity cast to an integer type folds to 0, as a NaN does. It was the
  greatest or the least value of the type that the cast was folded in.
- A float power of a negative base by an infinite exponent, or by an even one of
  2^31 or more, is the power of its magnitude, where it was NaN or had the wrong
  sign.
- A comparison of a float cast to a signed integer no longer folds as if every
  value past the type were its greatest or least: they convert to any.
- On CPUs, the last sum or maximum of lanes for each of two or more outputs
  runs on vectors, as the error norms of a solver do. On one core of a Core
  Ultra 5 235 an L-BFGS minimisation over 64 unknowns takes 0.93 of the time and
  the gradients of a depthwise convolution 0.92.
- A sum or a maximum of weak integers, those of ranges and sizes, no longer
  wraps at 32 bits: it computes at the width its bounds need, as other weak
  integers do.
- With `GPU_RENDERERS=NVIDIA`, a constant added to a uint32 index cast to int32 no
  longer reads or writes 2^32 elements away where the index is 2^31 or more.
- With `GPU_RENDERERS=NVIDIA`, a field of bits takes a shift and a mask. On an RTX
  5000 Ada one token takes 0.96 of the time through MXFP4 weights, 0.90 through
  routed experts; gpt-oss's prompt of 512 takes 1.01, as it stores more sums.
- With `GPU_RENDERERS=NVIDIA`, bits are rotated, combined and tested in fewer
  instructions. A `bernoulli` mask of 4096 by 4096 takes 0.90 of the time on an
  RTX 5000 Ada.
- With `GPU_RENDERERS=NVIDIA`, float32 arithmetic that `Nx.where` keeps only where
  a condition holds is skipped elsewhere, as in powers of two. On an RTX 5000 Ada
  bfloat16 attention over 2048 tokens takes 0.94 of the time.
- With `GPU_RENDERERS=NVIDIA`, a thread runs as many trips of a loop at once as
  its registers hold, up to 32 values loaded, where it stopped at 8 loads and
  left a loop that stores alone. It waits once for them all. On an RTX 5000 Ada a
  Q4_K product by one token takes 0.56 of the time.
- On an NVIDIA GPU, a bfloat16 or float16 matrix product that also sums a
  further axis under `Rune.jit` no longer returns wrong values where `Nx.where`
  masks both factors along that axis. Its tensor cores read rows that were
  masked for another step of that axis. Nor do they read a mask along the
  contracted axis past its end. The fix also changes the speed of such products:
  on an RTX 5000 Ada, one of 1024 cubed over 4 steps takes 0.62 to 0.78 of the
  time it took before, and 1.13 where the mask drops whole steps.
- On CUDA, a tensor core that gathers its rows by numbers read before its loop, as
  a mixture of experts' does, copies a trip's operands while it computes the trip
  before. gpt-oss-20b reads a prompt of 512 tokens in 0.98 of the time on an RTX
  5000 Ada, 0.96 with `GPU_RENDERERS=NVIDIA`.
- A loop with more values than registers keeps a running value in its register and
  reads a constant again instead, which needs no store.
- A gate that compares a signed position as an unsigned integer bounds the
  position from 0 whether it reads its bits or casts it, so the needless clamp
  goes and the place is computed in 32 bits. A Q4_K product routed to 8 of 256
  experts takes 0.85 to 0.95 of the time on an RTX 5000 Ada.
- With `GPU_RENDERERS=NVIDIA`, instructions are listed by when a thread's loads
  come one after another, so fewer waits stay empty. With the next entry,
  gpt-oss-20b reads a prompt of 512 tokens in 0.96 of the time on an RTX 5000
  Ada.
- A kernel with more values than registers reads fewer of them back from memory,
  on x86-64 and with `GPU_RENDERERS=NVIDIA`: its instructions are listed by how
  many reads find their value outside of the registers.
- With `GPU_RENDERERS=NVIDIA`, fewer warps run at once where a kernel's loads
  then all find registers to go ahead of what reads them. A product of twelve
  rows of Q8_0 takes 0.77 of the time on an RTX 5000 Ada.
- Lowering a kernel to machine code allocates 6% less.
- A kernel on short axes, as one over a batch of 2 by 2 matrices, fills a CPU's
  vector registers with whole matrices, and shuffles less. Scaling them by row
  and column takes 0.78 of the time on one core, where they fit its first cache.
- A riscv64 target's processor is read as an instruction set's name, so that
  `riscv64,rv64gcv` and the profile `riscv64,rva23u64` compile to vectors. They
  compiled to scalar code. `Cpu_arch.of_string` refuses a name it does not know,
  and `Riscv64.renderer` a processor without floats, as `riscv64,rv64imac`.
- A value read after a call, a shift or a division takes a register that those
  leave alone, where one is free, and goes to memory less often.
- A sum, product or bitwise operation of integers on x86-64 is computed over the
  operand that is read last, so a kernel no longer copies an operand it still
  needs where the other's register is free.
- A kernel whose selections are nested, each `where` a side of the next, compiles
  in time that grows with their number, for every target. One of 2,000 lowers to
  NVIDIA's instructions in 0.9 s, where it took 25 s, and one of 43,000 to
  riscv64's in 27 s, where it had not ended after 30 minutes.
- A loop that reads many values made before it compiles faster to machine code:
  the time to give them registers grows with their number, not its square. One
  that selects by 4,000 loaded flags takes 1.6 s for riscv64 and by 8,000
  3.6 s, where they took 2.4 and 6.9.
- A kernel for the host where a loop over a row waits for another over the same
  row no longer raises because vectors leave elements of the row, as
  `graph_rewrite does not terminate` or `attempting multiple stores`. Where one
  of them also loads what a later loop stores, a kernel may still raise the
  first, and a few that compiled now do.
- `Shape.pad` and `Shape.shrink` at an offset of 8 or 16 bits no longer give
  wrong elements or sizes in an axis longer than its type counts, and with
  `EMULATED_DTYPES=long` a kernel no longer reads or writes a wrong 64-bit
  integer, or past its buffer, at an index of 8 or 16 bits.
- On NVIDIA, AMD and Metal GPUs, a float sum of more than 256 terms no longer
  gives a wrong value to what else its loop computes: another reduction over the
  same axis, such as `max` or an integer sum, or a cell that each step stores
  to, which kept what a step past the last one computed.
- A kernel whose loop holds another over the same range gives what its loops
  say. A maximum of terms picked by the range's count and a sum over that range
  came out wrong, and so did a value read after a loop over it; a sum after such
  a loop, or one under a gate, raised or left stores out.
  `Ops.at_trip` is a node in one trip of a range.
- Kernels on a CPU whose last output axis is short and no power of two, such as
  1024 rows of 7 values, run up to 4 times as fast: their rows no longer wait
  for one another.
- A kernel whose `where` picks by loaded values compiles faster where it has an
  output axis of 7 or fewer: tolk no longer writes both sides out for every
  output. A sum of 16 such terms for 5 by 5 outputs compiles on a CPU in 34 ms,
  where it took 525.
- Attention's scores of few batches and heads under a mask in memory run up to 3
  times as fast on an RTX 5000 Ada. Their sums add in another order, so the
  last bits change.
- With `GPU_RENDERERS=NVIDIA`, mixture-of-experts layers of MXFP4 weights run
  faster: a sum keeps one register through all its steps, a weight takes fewer
  instructions to decode, and one instruction computes two float16s or
  bfloat16s. On an RTX 5000 Ada gpt-oss-20b reads a prompt of 512 tokens in
  48 ms, where it took 75, and in 42 ms with NVRTC.
- Two loops over one range that runs in order (`Axis_type.Loop`), neither after
  the other, are refused by name where one loads what the other stores. Such a
  load could read what earlier trips had stored: a sum of `o[3 - j]` beside an
  `Op.End` that stores `o[j]` did. Store after the loop that loads
  (`Ops.after`); where each loads what the other stores, load a copy. Two ends
  that swap elements in place compiled, and are refused too.
- `Op.Div` of a committed integer by 0 is 0 where both operands are selections
  by one condition with constant branches. `(c ? a : 0) // (c ? b : 0)` was 1
  where `c` fails.
- With `DEBUG=3`, a refused graph that calls a kernel is printed, its calls'
  bodies included, and the refusal follows. Printing it raised `Not_found`,
  which hid both.
- Mixture-of-experts layers of long prompts run faster on GPUs: a kernel no
  longer divides each loaded row by the number of rows. On an RTX 5000 Ada
  gpt-oss-20b reads a prompt of 512 tokens in 41 ms. Such a layer's sums may
  add in another order, which changes the last bits of its results.
- On an x86-64 host, `Rune.jit` needs no compiler: `tolk` writes the machine
  code of its kernels itself, where Clang compiled them from C. `MACHINE_CODE=0`
  has Clang compile them.
- `Rune.jit` compiles nested maxima, and other nested selections, of padded
  values that are computed from their places, as an odd count of 4-bit floats
  is. It raised `Invalid_argument` ("graph_rewrite does not terminate"), and
  took seconds where the selections were fewer.
- Where tolk writes a kernel's instructions itself, a kernel that calls a C
  function by a name that is also an instruction's, such as `exp2` on NVIDIA
  GPUs or `copy` on any device, is refused. It ran the instruction, and gave its
  value.
- Where tolk writes a kernel's instructions itself, the `Invalid_argument` of a
  kernel that calls C code, or a kernel compiled on its own, names the setting
  that compiles it, such as `GPU_RENDERERS=CUDA`.
- A matrix product under a mask runs on vectors on CPUs where one flag selects a
  term for several outputs, as a padding mask's or a causal one's does. A
  `float32` product of 256 by 512 by 256 takes 0.9 ms on one core of a Core Ultra
  5 235, where it took 6.5, and with `MACHINE_CODE=0` 1.2, where it took 7.7.
- A `float32` or `float64` sum of products adds each product rounded once also
  where the sum is padded, a mask selects its products against 0 or their lanes
  are computed in several vectors, as `Codegen` states. The last bits of such
  sums change: on GPUs, of products longer than 256 terms whose length no block
  divides, whose last bits also depended on how many outputs a thread computes;
  on every device, of masked products; on x86-64, of a few unrolled products for
  several outputs.
- A graph written with `Ops` that multiplies matrices of 8-bit floats, each cast
  to `float32`, runs on the tensor core of `float16`, which holds them exactly,
  on NVIDIA GPUs, and on AMD GPUs that have no core for them. NVIDIA's own core
  of 8-bit floats drops of each product what is below 2^-13 of the sum: entries
  of 16,384 terms came out 25% low. A product of 2048 by 2048 in `fp8e4m3` takes
  0.20 ms on an RTX 5000 Ada, where it took 0.18.
- With `GPU_RENDERERS=NVIDIA`, a product of matrices of `float32` under
  `ALLOW_TF32`, or of 8-bit floats, runs on the tensor cores, as it does with
  NVRTC. On an RTX 5000 Ada, one of 2048 by 2048 takes 0.24 ms in `float32`,
  where it took 0.67 ms, and 0.23 ms in `fp8e4m3`, where it took 3.84 ms.
- A kernel that stores a value made by many selections compiles faster, for every
  target. One of 16 stores that select 576 ways takes 0.95 s to write in
  NVIDIA's instructions, where it took 2.45 s.
- `tolk` compiles many kernels at once faster on many cores: under
  `MACHINE_CODE=1`, 1,600 host kernels take 4.6 s where they took 5.0 on 14
  cores, and a seventh less processor time. The domains no longer stop each
  other each time one makes a long array.
- In the machine code `tolk` writes for GPUs, a store by itself keeps a gate,
  with no branch around it, where the threads of a workgroup may part, and so
  does one to memory they share. On an RTX 5000 Ada, with
  `GPU_RENDERERS=NVIDIA`, the two largest attention kernels take 0.93 and 0.95
  times what they did in the aion app's run.
- In a graph written with `Ops`, a store through a mask or a padding of a
  broadcast (`Ops.where`, `Shape.pad`) is refused, as one through the broadcast
  is. It wrote several values to one element, in no order.
- In a graph written with `Ops`, a store whose positions or mask read the
  storage it writes, as `t[t] = x`, reads them before it overwrites them. It
  could write outside `t`. `Rune.jit`'s scatter already copies such positions
  first.
- Two nested loops run as many trips as their row says where the inner one's
  length depends on it, as `i + 1`, and nothing reads their counters. Every row
  ran as many as the last.
- In a loop, a statement after a store that writes nothing, such as one of a
  cell's own value, reads what its trip finds. It could read what the first trip
  found on every trip, and the loop left a wrong value.
- In the machine code `tolk` writes for hosts, an index computed in 64 bits and
  cut to 32 is read as it was, where the cut keeps its value. A search over
  sorted ranks takes 0.84 times what it did on x86-64.
- In the machine code `tolk` writes for NVIDIA GPUs a load or a store of a
  workgroup's shared memory adds the buffer's place itself, where a register held
  the sum. Of 377 recorded kernels 74 are shorter, by 0.4% of all lines, and the
  54 changed ones of 10 us or more take 0.8% less time.
- In the machine code `tolk` writes for hosts, a kernel with an inner loop that
  updates a row in place compiles whatever its length. It was refused where
  vectors left two elements or more, as at 18 float32 on x86-64.
- On x86-64, chains of instructions run beside each other in short kernels as in
  long ones, where the registers allow. A routing step of gpt-oss takes 0.86
  times what it did and a `Nx.matmul` of 1024 by 1024 float32 0.91. In the mean
  of 1,184 programs it is 0.98; 21 take 1.05 to 1.19.
- An effect that only the length of a loop waits for runs where the loop does
  nothing, as where its one store never writes. It was dropped with the loop, so
  its buffer was left unwritten.
- A kernel whose loop may run no trip compiles where a store in it never writes
  and shares an inner loop that is cut in two. What that store read was kept past
  the end of the loop, so Clang and `tolk`'s own machine code refused the kernel.
- `Ops.exp2` and a float `Ops.pow` are more accurate on a host and in the
  machine code `tolk` writes for GPUs, by multiply-adds, so results may differ in
  the last digit. Of a million float32 powers of two on an x86-64 host 6% are not
  the nearest float where 10% were, and the worst is 0.83 units off where it was
  1.08. Of 80,000 float64 ones from -60 to 0 on an RTX 5000 Ada the worst is 0.78
  off where it was 1.02, and 4 million take 206 us where they took 316.
- Kernels lose masks and narrowing round trips of integers that clear only bits
  that are clear already or that a shift or a cast drops next. In the machine
  code `tolk` writes, the router of gpt-oss-20b's prefill takes 0.88 times what
  it did on one x86-64 core.
- In the machine code `tolk` writes, a launch of many different kernels compiles
  faster, its kernels on up to `PARALLEL` domains: one of 1,600 takes 4.6 s on
  the 14 cores of an x86-64 host.
- With `GPU_RENDERERS=NVIDIA` or `AMD`, a float divided by a constant power of
  two is a product, as on the host. On an RTX 5000 Ada, 32 divisions by 8 of
  each of 4 million values take 21.6 us where they took 69.6.
- With `GPU_RENDERERS=NVIDIA`, a kernel starts its loads as early as its
  registers allow. One that loads only from shared memory looked 30 instructions
  ahead. On an RTX 5000 Ada ten large matrix products of the aion app take 0.89
  to 0.97 times what they did.
- With `GPU_RENDERERS=NVIDIA`, instructions that read one register follow one
  another where they can, as the second reads it at no cost. On an RTX 5000 Ada
  the aion app's three programs take 0.96 to 0.97 times what they did. Lowering
  a kernel allocates about 7% more.
- A compiled `Nx.scatter` of integers with `~combine:Max` or `Min` loads the
  element a position names only where the position is in bounds. In the machine
  code `tolk` writes for x86-64, 22 recorded ones take 0.73 times what they did
  on one core, in the geometric mean.
- A running sum of values computed from their positions, as the weights of
  norn's nested sampling, adds the total of each block of 16 once, where each
  result added it again from its terms. The sum over 199 places takes a tenth of
  the time it took.
- On x86-64, values are narrowed to 16 or 8 bits in fewer instructions. A
  normalization of bfloat16 rows takes 0.86 times what it did, and a cast of
  float32 to bfloat16 0.79.
- With `GPU_RENDERERS=NVIDIA`, the values that an instruction reads together lie
  in registers that the processor reads in the same cycle, where one that the
  kernel already uses is free. On an RTX 5000 Ada the aion app embeds, infers
  and generates in 0.95 times the time.
- On GPUs, a kernel that computes each output on its own runs one output a
  thread unless it has enough of them to fill the device four times over. On an
  RTX 5000 Ada 296 recorded kernels take 0.9 times what they did in the
  geometric mean.
- A program whose results wait for one another compiles faster. A step of folds,
  gathers and scatters over an axis cut across 16 devices allocates half as much
  while compiling, and takes about half the CPU time.
- A reduction inside another's loop is computed first and stored where the
  outer one has too few results to fill the device, as in a loss computed
  without its gradient. On an RTX 5000 Ada the mean squared error of a linear
  model over 128 rows goes from 348 us to 13, and on a CPU a sum of squared row
  sums of 2048 x 2048 from 529 us to 25. It takes a buffer for the inner result.
- On hosts, a kernel compiled by Clang stores the bfloat16 values and 16-bit
  integers it computes in vectors a vector at a time, where it stored many of
  them one by one. 112 recorded kernels take 0.77 times what they did in the
  geometric mean.
- With `GPU_RENDERERS=NVIDIA`, a loop that sums, multiplies or finds an extremum
  loads the values of up to 32 of its trips at once, where it waited for each
  trip's. On an RTX 5000 Ada, 73 of 200 recorded kernels change and take 0.85
  times what they did in the geometric mean. No result changes. A loop that
  loads only what its workgroup shares does so however many threads there are:
  one of the aion app's layer norms takes 40.8 us where it took 48.1.
- A host kernel's loop runs in blocks that end where it does, and its code no
  longer tests for the end. A count with few divisors takes more blocks than its
  work is worth, and a loop whose count may be 0, or pass 2^32 - 1, runs on one
  core.
- A kernel written with `Ops` compiles where a reduction holds two others that
  each close one of its ranges and read the other, where two reductions each read
  one over the other's range, and where two stages close one range. All three
  raised `Invalid_argument`.
- A compiled program holds less memory where a few small kernels free many
  large values. A `bfloat16` Llama training step of 32 layers of 128 dimensions
  with `Rune.remat` holds 2.1 MB beside its arguments where it held 10.3, and a
  loss is computed before gradients that hold more than it does. The same step
  over `float32` masters holds 33 KB more, of 11.5 MB.
- With `GPU_RENDERERS=NVIDIA`, attention computes its weights with the
  processor's own power of two, as with NVRTC, and faster. So do `exp2` and the
  float powers of a kernel written with `Ops`. At `float32` it is within 2 ulps of
  the exact power, where it was within 1, and exact at whole numbers.
- On x86-64, a kernel that reads rows of 3, 5 or 6 values by their columns
  gathers these in fewer instructions: the squared norms of 1024 rows of 3
  `float32` values take 0.40 us where they took 0.81.
- In a kernel written with `Ops`, a float sum over rows and columns beside a sum
  over the same loop of rows adds row by row, as the kernel states. It added
  column by column, so its last digits may differ from an earlier version's.
- `tolk` compiles a kernel anew after CUDA's headers, NVRTC's builtins or the
  LLVM that Clang or comgr loads are replaced where they are. It ran the binary
  kept from before. Kept kernels and beam searches are done once more after this
  update.
- With `GPU_RENDERERS=AMD`, kernels that do not wait for each other run as one
  launch, as they do with comgr. No launch of these has run on a GPU yet.
- On x86-64, a kernel that computes several rows of a matrix at once transposes
  them in fewer instructions: a `float64` matrix of 128 rows by a vector takes
  1.35 us where it took 1.77.
- On the CPU, compiled running sums, products and maxima (`Nx.cumsum`,
  `Nx.cummax`) of `float64` and `int64` values over a long axis take about half
  as long on x86-64, and some a tenth. They compute less on arm64 and riscv64
  too, where nobody has timed them.
- With `GPU_RENDERERS=NVIDIA`, kernels that do not wait for each other run as one
  launch, as they do with NVRTC. Each had a launch of its own: 16 products of a
  matrix and a vector take 12 us a call on an RTX 5000 Ada where they took 40.
- On x86-64 with AVX2, a float sum that gives few values, such as the sums of
  250 rows of squares, takes about half as long. Its last digits may differ from
  those of an earlier version; the bound on its error does not grow.
- On x86-64, a kernel whose computations are long runs as many of them beside
  each other as keep the processor busy, where it ran one after another. The
  1,553 kernels among 7,219 of raven's that this changes take 15% less time in
  all on a Core Ultra 5 235; one of 23 ms takes 29% less.
- `DEBUG=2` counts all the operations of a kernel that `tolk` writes in the
  GPU's instructions. It left out those that a store in a branch waits for,
  more than half of them in 517 of 25,032 recorded kernels on NVIDIA GPUs.
- On a GPU, the threads of a workgroup no longer all compute the sum that one
  of them stores. A `float32` product of 8x64 by 64x32 compiled by NVRTC takes
  20 us on an RTX 5000 Ada where it took 61. Of 200 recorded kernels thirteen
  take about a quarter of their time or less.
- In the machine code `tolk` writes, for a host or under `GPU_RENDERERS`, a
  kernel with a branch, as a loop that may run no trip has, is read from the
  disk cache. A program that shared such kernels with an earlier one compiled
  them again.
- On x86-64, a kernel that shifts `int64` elements right shifts them in vector
  registers, without taking each through a general one. The 27 such kernels
  among 7,219 of raven's take up to 18% less time.
- A sum over a loop of a computed size, such as `a + b` steps, is replaced by
  its closed form where it has one, as over a constant size.
- A kernel built with tolk that names a variable `in0`, `fake0`, `load0` and so
  on no longer computes a wrong sum or index, or is refused, where a value tolk
  held under that name has the variable's type and bounds.
- With `GPU_RENDERERS=NVIDIA`, a kernel with several divisions, or other
  operations that branch to a rare case, loads ahead of them what it reads
  after them. The sum of 16384 `float32` quotients takes 53 us on an RTX 5000
  Ada where it took 105.
- With `GPU_RENDERERS=NVIDIA`, the least or the greatest of two integers of 32
  bits or fewer takes one instruction where it took a comparison and a
  selection. A kernel of integer clamps takes 92 us on an RTX 5000 Ada where it
  took 111.
- With `GPU_RENDERERS=AMD`, the least or the greatest of two integers of 32 bits
  or fewer takes one instruction, where it took a comparison and a selection.
  No kernel of it has run on an AMD GPU.
- On a GPU, a thread that computes one output of a long reduction, or a share of
  it, loads several of its values at once. On a GPU of sm_89 the greatest
  magnitude of 16384 `float64` takes 16 us where it took 78 with
  `GPU_RENDERERS=NVIDIA`, and 16 where it took 17 with NVRTC; of 200 kernels
  compiled by NVRTC one is slower, by 7%. The place of the first zero among
  10,000 `int32`, whose threads have 313 values each, takes 6 us where it took
  44, and 5 where it took 22 with NVRTC. A sum of floats so computed adds its
  terms in another order, so its last bits can differ from those of earlier
  builds.
- `Tolk_engine` refuses to launch a kernel with a scalar outside the bounds that
  the kernel's parameter states, at link where it is known and at the run
  otherwise. A count of 9 for a loop of at most 4 wrote past its buffer.
- `Tolk_engine` passes a kernel the wrapped value of a sum or product of a run's
  variables that passes its integer type, as the kernel computes it. Cast to a
  wider type, `x + y` in `int32` at `2^30` each reached the kernel as `2^31`.
- `Schedule.create_schedule` refuses a store that no kernel holds. With `SPEC=0`
  the write was dropped and nothing said so.
- A loop as long as loaded values say compiles where that count selects twice by
  one condition, and the loop is read by a gate or through a reshape or a pad.
  It was refused: `Shape.simplify` rewrote the bound for one reader alone, which
  made a second loop. With `SPEC=0` the result of a sum was not written.
- With `GPU_RENDERERS=NVIDIA` or `AMD`, a kernel that sums in the threads of a
  workgroup runs faster: the one thread that stores the sum adds up the threads'
  parts, where every thread did. On a GPU of sm_89, a product of a 4 by 64 and a
  64 by 128 matrix, plus a bias, takes 6 us where it took 29. None has been
  timed on an AMD GPU.
- On a GPU, a kernel given to `Codegen` that repeats a loop while a value in
  workgroup memory says so no longer hangs or runs a wrong number of trips where
  each trip writes that value again: every thread reads it before the next trip.
- `tolk` compiles in less time and memory with `GPU_RENDERERS=NVIDIA`: lowering
  and assembling `Nx.betainc` in `float64` takes 4.0 s where it took 5.0, and
  the heap reaches 522 MB where it reached 736.
- In the machine code `tolk` writes for hosts, a kernel that reads or writes
  consecutive elements at an unsigned index reaches the first element again
  where the index wraps inside the buffer, as a `uint8` one over 256 elements
  does. It went past the buffer.
- In the machine code `tolk` writes, for a host or under `GPU_RENDERERS`, a
  kernel reads the right element at a signed index `x + c`, `c` a constant,
  where `x` or the sum wraps. It could read far outside the buffer.
- With `GPU_RENDERERS=NVIDIA`, a kernel compiles where it adds a constant to an
  index of its shared memory or its frame, and the constant's bytes need more
  than 32 bits. It was refused.
- `tolk` ignores 26 environment variables that only its tests set, and compiles
  as their defaults did: `TC`, `TC_SELECT`, `TC_OPT`, `TC_MIN_GLOBALS`, `MV`,
  `STAGE`, `TRANSCENDENTAL`, `SPLIT_REDUCEOP`, `REDUCEOP_SPLIT_THRESHOLD`,
  `REDUCEOP_SPLIT_SIZE`, `NO_MEMORY_PLANNER`, `MAX_KERNEL_BUFFERS`, `DMC`,
  `EMULATED_DTYPES`, `DEFAULT_FLOAT`, `DEFAULT_INT`, `DISABLE_FAST_IDIV`,
  `DISALLOW_BROADCAST`, `EXPAND_SSA`, `ROWS`, `BEAM_PADTO`, `BEAM_UOPS_MAX`,
  `BEAM_UPCAST_MAX`, `BEAM_LOCAL_MAX`, `BEAM_MIN_PROGRESS` and `BEAM_ESTIMATE`.
  A beam search bounds a workgroup's threads by what the target holds, 512 on
  Apple2 and Apple3 GPUs, where it took 1024 for all. `Search.beam_search`
  takes `~max_uops`.
- A program whose instructions `tolk` writes itself holds and stores less:
  `Nx.betainc` in `float64` with `GPU_RENDERERS=NVIDIA` keeps 16 MB in memory
  where it kept 190, and 10.9 MB on disk where it took 52.9. A beam search
  counts fewer instructions, so it may choose another kernel.
- `tolk` compiles a large kernel that stores the results of many divisions under
  a gate in far less time and memory: with `GPU_RENDERERS=AMD`, one of 1,344
  `float32` divisions takes 13 s and 0.8 GB where it took 88 s and 8.5 GB.
- `Codegen` refuses a kernel two of whose loops have one number, and names them.
  Such a kernel compiled, at times with wrong values: the two are one loop where
  they run as many trips.
- On a GPU, a kernel given to `Codegen` whose workgroup stages two buffers and
  then replaces one no longer reads, in one thread, what another thread stored
  after the barrier: a barrier now runs after such a load (`Order.loads_first`).
- A kernel's store or call runs once per trip of its loop where the value or
  place it takes turns out the same on every trip. It could run once, even in a
  loop of no trip, and leave a wrong value. With `GPU_RENDERERS=NVIDIA`,
  an int64 computed as `x lor -1` and stored where a condition holds no longer
  replaces the one stored where it does not.
- In the machine code `tolk` writes for hosts, a kernel compiles on x86-64 where
  a loop with a condition runs at each of as many steps as lanes don't divide,
  such as 3 or 7. It was refused.
- A kernel's sum in lanes counts every lane of a value that is the same in each,
  as a register that each step starts again. It counted one, or was refused.
- A kernel compiles where the count or the condition of a loop is a sum taken in
  lanes. It was refused.
- In the machine code `tolk` writes for hosts, a kernel that takes the least of
  a vector and one constant compiles, where it was refused. So do, on x86-64, a
  selection of constants by an integer and a float comparison joined, and a lane
  of floats' bits at a loaded place.
- With `GPU_RENDERERS=AMD`, `Rune.jit` compiles for AMD's RDNA4 GPUs (`gfx1200`,
  `gfx1201`) without AMD's compiler: `tolk` writes their machine code itself, as
  for a target that names the renderer (`AMD:AMD:gfx1201`). It is off by
  default. No kernel of it has run on an AMD GPU yet, nor been compared with
  comgr's.
- With `GPU_RENDERERS=NVIDIA` (`Setting.gpu_renderers`), `Rune.jit` runs on
  NVIDIA GPUs of compute capability 8.0, 8.6, 8.7 and 8.9 without NVIDIA's
  compiler: `tolk` writes their machine code itself, as for a target that names
  the renderer (`CUDA:NVIDIA:sm_89`). It is off by default. It has run on a GPU
  of 8.9 alone, where 200 kernels take 1.08 times as long as NVRTC's in the
  geometric mean, and one 2.5 times. A kernel of many divisions takes longer to
  compile than with NVRTC, and more memory: a first call of `Nx.betaincinv` in
  float32 takes 5.0 s and 0.7 GB against 3.5 s and 0.4 GB, and in float64 11.4 s
  and 1.6 GB against 6.7 s and 0.4 GB.
- `tolk` no longer refuses a large kernel as a rewrite that never settles: the
  bound grows with the kernel. A rule that makes new nodes without end now
  raises where it is tried before a node's sources too, instead of hanging.
- On the CPU, `Rune.jit` of a float sum with a maximum and a minimum of one axis
  no longer raises where the axis has 257 to 32767 elements and no divisor from
  128 to 256, as 257 and 2049 do.
- On a GPU, a compiled `Rune.scan` or `Rune.iterate`, or a call with a donated
  argument, no longer gives wrong values where an element's next value is a
  reduction that reads that element, as in a descent or a chain of its own over
  data: all but one thread of a workgroup read 0 for it.
- On CUDA, the first call of a compiled `Nx.Rng.dirichlet` over rows of up to 16
  elements takes about 3 s where it took 24 to 51, and a later one 42 µs over
  `[| 4096; 16 |]` against 138: its draws are stored before their rows are
  reduced, where one kernel held a copy of the draw for each element.
- A kernel built with `tolk` keeps the fractions of a `Weak_float` value cast to
  a committed type in vector lanes: in the machine code `tolk` writes for hosts
  they were dropped, and `0.5 + i` was stored as `i`. No program of `Rune.jit`
  is known to be affected.
- A compiled `Nx.cumsum`, `cumprod`, `cummax` or `cummin` along more than 16
  elements computes those past the last multiple of 16 once, where it reduced
  them again at each result: 100 rows of 3103 float64 sums take 0.36 ms on one
  core against 0.85. So does any reduction read through padding to at least
  twice its elements.
- A program whose kernel computes an `int32` trip count or offset that wraps,
  as `v + 2^31 - 3` does at `v = 3`, runs: a launch computes the kernel's
  values in their types, as the kernel does, where it raised that a value was
  out of the range of `int32`. `Shape.sym_infer` and `Shape.sym_compile` wrap
  at a committed width.
- A kernel whose condition folds to `false` or `true` where it has lanes, as
  the negation of a comparison that holds nowhere, compiles: the constant keeps
  the lanes, where a reshape of them refused it with "cannot reshape".

Compile array programs into kernels for CPUs and GPUs.

In alpha3 we removed rune's JIT and its LLVM and Metal backends, to bring them
back with a proper ML compiler. `tolk` is that compiler, tinygrad's compiler
ported to OCaml. Most programs never call it themselves. `Rune.jit` records a
function's nx operations and hands them to `tolk`, which fuses them into
kernels, optimizes them and compiles them for the device. A set of GPUs that
`Nx.devices` makes without `~kernels` computes only this way.

Our gpt-oss-20b app has no kernel written by hand. `tolk` generates all of
them, and the app decodes 126 tokens a second on an NVIDIA RTX 5000 Ada,
against vLLM's 122.

On an x86-64 host, `tolk` writes a kernel's machine code itself, and `Rune.jit`
needs no compiler. The CPU must be of level x86-64-v3 or above, with AVX2, FMA
and BMI2: on one below, `Rune.jit` runs a program with nx's eager kernels. On
one core of a Core Ultra 5 235, the 3,611 programs of raven's benches that were
timed take 0.82 times as long as Clang's code, in the geometric mean over those
of 50 ns or more, and 99 of them take over 1.25 times as long. On one core, the
first call of 26 functions of rune's compile bench, which compiles them, takes
0.59 times the CPU time it takes with Clang in the geometric mean, each at the
best of three runs. Two take more: a gradient of `Nx.betaincinv` in `float32`
1.63 times, and a pendulum of 200 steps written as an OCaml loop 1.03 times.

By default, every other device needs its compiler on the machine;
`GPU_RENDERERS` has `tolk` write a GPU's machine code. The kernels of arm64
hosts and, under Linux, riscv64 ones are C, compiled by the `clang` on `PATH` or
the program `CC` names, which must be Clang 16 or later (Apple's Clang 15 or
later). `tolk` can write their machine code too: run a program with
`MACHINE_CODE=1` (`Setting.machine_code`). `MACHINE_CODE=0` has Clang compile an
x86-64 host's kernels as well.
Apple GPUs take Metal, compiled by MTLCompiler, which only macOS has. NVIDIA
GPUs take CUDA C++, compiled by NVRTC, and AMD GPUs take HIP, compiled by
ROCm's comgr. `tolk` loads these three at run time, so raven builds and runs
without Metal, CUDA or ROCm. A compile that needs a missing one raises
`Failure` naming the variable that locates it (`MTLCOMPILER_PATH`,
`NVRTC_PATH`, `COMGR_PATH`). `Tolk_engine.compiles` tells beforehand whether
a device's compiler runs on this machine.

`tolk` keeps compiled programs and search results on disk, in `tolk/cache`
under `$XDG_CACHE_HOME`, or else under `~/Library/Caches` on macOS and
`~/.cache` elsewhere. A later process that compiles the same program reads it
back and runs no compiler. For gpt-oss-20b, an empty cache adds about 1.7
seconds to the first token, once. `CACHEDB` moves the cache, `CACHESIZE`
bounds it (5 GiB by default) and `CACHELEVEL=0` turns it off.

`Rune.jit ~beam:n`, or `JITBEAM=n` in the environment (`BEAM=n` when
`JITBEAM` is unset), picks each kernel's optimizations by timing candidates on
the device. A search compiles hundreds of programs per kernel, so the first
call takes much longer. The cache keeps what it found for later processes.
`DEBUG=2` prints each kernel's time and throughput as it runs, and `DEBUG=4`
its source as `tolk` compiles it.

A compiled program runs on the devices of one machine. `tolk` compiles no
float64 or complex128 kernel for Metal. `Rune.jit` runs such a program with
nx's eager kernels instead, or raises on a set without them.

[Compilation](https://github.com/raven-ml/raven/blob/main/packages/rune/doc/06-compilation.md)
in rune's guide documents `Rune.jit`, and `tolk`'s
[README](https://github.com/raven-ml/raven/blob/main/packages/tolk/README.md)
covers its two libraries and where it departs from tinygrad.

### Rig (new)

Run compiled work on a machine's GPUs, with no dependency outside the OCaml
distribution.

`rig` runs both `nx`'s eager GPU kernels and the programs `Rune.jit`
compiles. Most programs meet it once, when `Rig_gpus.open_all` opens the
devices a user names and the program passes them to `Nx.devices`. `rig`
orders each piece of work by the memory it reads and writes, so a program
never names an event or a fence.

`rig` drives Apple GPUs through Metal (`"metal"`) and AMD GPUs through
Linux's `amdgpu` (`"amd"`). It drives NVIDIA GPUs through CUDA (`"cuda"`) or
through NVIDIA's kernel driver alone (`"nv"`). Only the CUDA path loads
NVIDIA's `libcuda`. The `"nv"` and `"amd"` paths need no CUDA or ROCm
installed, and `"amd"` needs only membership of the `render` group. On Linux,
`rig` also boots NVIDIA and AMD GPUs that no kernel driver holds (`"nv-pci"`,
`"amd-pci"`), with firmware that `rig firmware` fetches. The process that
opens such a GPU holds it alone.

We have run `rig` on an M1 Max, an NVIDIA RTX 5000 Ada (kernel driver
releases 615 and 620) and an AMD Radeon AI PRO R9700 (gfx1201). On the RTX
5000 Ada, gpt-oss-20b decodes 132 tokens a second through NVIDIA's kernel
driver, 4% faster than through CUDA, and prefills within 1.5% of CUDA's
speed. We have not tested:

- AMD GPUs other than gfx1201, though `rig`'s AMD driver covers gfx942,
  gfx950, GFX11 and GFX12.
- NVIDIA kernel driver releases 570, 580 and 610.
- Two GPUs of one machine reaching each other's memory.
- Windows, which none of our test machines runs. The `rig` command runs on
  Linux and macOS only.
- A riscv64 processor: we have run host kernels on riscv64 Linux under QEMU
  alone. `Rig.arch` names such a host's extensions and vector length, as
  `riscv64+v+zba+zvl256b`.

A GPU on another machine opens through `rig agent`, running on that machine,
and takes the same calls as a local one. The command
`rig run --on A,B -- PROG` starts a job across machines. Jobs across machines
are at an early stage. A job checks a shared key when it connects and
authenticates or encrypts nothing after that, so its machines need a network
that only they reach.

[The guide](https://github.com/raven-ml/raven/blob/main/packages/rig/doc/index.md)
shows how to install `rig` and run a kernel on a GPU.

### Rune

Derivatives, maps, loops and compilation of functions over nx arrays.

We rewrote `rune` for beta1. In alpha3, a transformation took one array or a
list of arrays. It now takes a structure (`Nx.Ptree.t`) for each value whose
arrays it reads, so parameters can be a record of the program's own type, and
their gradient comes back as that record. `Rune.jit` is new. It traces a
function into a program, which `tolk` compiles for the devices its arguments
lie on.

Code written for alpha3 has to be ported where it calls `rune`. A loss written
with `nx` operations needs no change. A function of one array ports
with a prime: `grad f x`, `value_and_grad f x`, `jvp f x v` and `vmap f x` are
`Rune.grad' f x`, `value_and_grad' f x`, `jvp' f x v` and `vmap' f x`.

These calls build after the port in the next list, and now behave differently:

- `Rune.grad` and `value_and_grad`, primed or not, raise `Invalid_argument`
  where the objective has more than one element, as in
  `"Rune.grad: the objective must return a real scalar, got float64 [2]"`.
  alpha3 gave the gradient of the result's sum. Apply `Nx.sum` to the result.
- An array the function captures has no gradient, even where it is the
  argument. `Rune.grad p (fun _ -> loss model) model` is zero. alpha3 found a
  gradient by the array's physical identity, so a captured parameter received
  it. Write `Rune.grad p loss model`.
- Where the operands of `Nx.maximum` or `Nx.minimum` tie, each takes half the
  derivative, so `Nx.maximum_s x 0.` has the derivative `0.5` at `0.`, where
  alpha3 gave `0.`. `Nx.where (Nx.greater a b) a b` differentiates as alpha3's
  `Nx.maximum a b`. Tied elements of `Nx.max` and `Nx.min` share the
  derivative, so `Rune.grad' Nx.max` at `[1.; 1.]` is `[0.5; 0.5]`, where
  alpha3 gave `[1.; 1.]`.
- `Nx.abs` has the derivative `1.` at `0.` and `-0.`, where alpha3 gave `0.`.
  `Nx.mul x (Nx.sign x)` differentiates as alpha3's `Nx.abs x`.
- `Rune.grad' Nx.prod` at `[2.; 0.; 3.]` is `[0.; 6.; 0.]`, where alpha3 gave
  `[0.; nan; 0.]`. The gradient of `Nx.sum (Nx.cumprod x)` at `[2.; 3.; 0.]` is
  `[4.; 2.; 6.]` (alpha3: `[1.; 2.; 6.]`), and of `Nx.sum (Nx.cummax x)` at
  `[3.; 1.; 2.]` is `[3.; 0.; 0.]` (alpha3: `[1.; 0.; 0.]`). `Nx.pow x y` has a
  zero derivative along `x` where `y` is zero and along `y` where `x` is zero.
  At `x = 0.`, alpha3 gave NaN or an infinity.
- Reverse mode transposes a `Rune.custom_jvp` rule's tangent map, which must be
  linear in its tangents. alpha3's `grad` ignored `~jvp_rule` and
  differentiated `~fwd`.
- `Rune.jvp` through a `custom_vjp` raises `Invalid_argument`, except around a
  reverse mode that applies the rule's pullback, as in a Hessian-vector
  product.
  alpha3 differentiated `~fwd`.

The changes most ported code meets:

- A list of arrays is the structure `Nx.Ptree.(list tensor)`, so `grads f xs`
  is `Rune.grad Nx.Ptree.(list tensor) f xs`. The other list forms (`vjps`,
  `vmaps`, `custom_vjps` and the rest) fold into their plain names likewise. A
  record's structure is `Nx.Ptree.instantiate` of an `Nx.Ptree.S` module, and
  `[@@deriving ptree]` writes that module's `walk`.
- `vjp f x v` is `let y, pb = Rune.vjp' f x in (y, pb v)`.
- `value_and_grad_aux` takes a structure for its auxiliary value, where alpha3
  took any OCaml value. `jvp_aux` is gone. Return the auxiliary arrays as part
  of the function's result.
- `custom_vjp ~fwd ~bwd` and `custom_jvp ~fwd ~jvp_rule` each take one
  function, which returns the result and its pullback or tangent map.
- `Rune.vmap s f` maps axis 0 of every array of `f`'s arguments, where `s` is
  `f`'s signature, as `Nx.Ptree.(tensor @-> tensor @-> returns tensor)`.
  `?in_axes`, `?out_axes` and `?axis_size` are gone. Capture what alpha3 marked
  `NoMap`, and move another axis to 0 with `Nx.moveaxis`.
- `no_grad f` is gone. Apply `Rune.detach` to the arrays `f` returns.
- `check_gradient f x` is `Rune.check_grads Nx.Ptree.tensor f x`, which
  returns a `result`. `finite_diff` and `finite_diff_jacobian` are gone.
- `debug f x` is `Rune.pp_program` of `Rune.program a b f x`.
- `rune` needs OCaml 5.5 and depends on `tolk` and `rig`. It drops
  `dune-configurator`.

New:

- `let g = Rune.jit s f` must be bound once, and `g` traces `f` once per key,
  which holds the dtypes, shapes and placements of its arguments among other
  things. `RUNE_JIT_DEBUG=1` prints why a call traced again. Inside a traced
  function, `Nx.item` of a traced value and a draw without `~key` raise. On
  the host and NVIDIA GPUs, a compiled call keeps the accuracy `rune.mli`
  states. Apple GPUs flush float32 subnormals, and AMD GPUs are not measured.
- With `RUNE_JIT_EVALUATE=0` in the environment, a call of a compiled function
  raises `Invalid_argument` where the compiler declines its program, naming the
  reason, and is never evaluated eagerly instead. A program that runs a callback
  is still split around it, and each part held to the same.
- A compiled call consumes the arguments donated to it (`Nx.Ptree.donate`), and
  a result takes their memory where it fits.
- The loops `Rune.scan` and `iterate` and the branches `switch` and `cond` have
  derivatives in both modes and a map under `vmap`. An eager `scan` over small
  arrays costs more per operation than its steps written out, and `jit`
  removes the difference.
- `Rune.root` differentiates a solver's result through its residual, which
  runs only inside a differentiation, and `remat` computes a function again in
  the backward pass.
- A compiled function that `Rune.root`'s `linear_solve` calls runs compiled in
  an eager gradient, where nx evaluated it. On an x86-64 core, a solve of 100
  operations over 65536 `float64` takes the gradient 0.19 ms instead of 2.7.
- A compiled `scan` or `iterate` writes only the updates of an array its step
  changes by scatters, even where the step reads the array to choose them, as a
  heap, a queue or `Quad.cubature`'s partition does. Before, each step copied
  the whole array.
- A compiled `Nx.scatter` of many updates into few positions does less for each
  update. On an RTX 5000 Ada, 1048576 `float32` updates into 16 positions take
  31 us to add where they took 64, and 20 to set where they took 162. On one
  x86-64 core they take 0.62 times what they did to add.
- A compiled `Nx.scatter` of complex numbers by `Max` or `Min` may give a NaN of
  two NaN parts where an update had one, as `Nx.max` does. `Nx.scatter` states
  that which NaN it gives is unspecified.
- In a compiled function, `Nx.maximum`, `minimum` and `clamp` of floats by a
  constant take one comparison a bound, or two by the zero that wins a tie, on
  every device. On one x86-64 core a clip of 4,096 float32 takes half the time.
- Compiled `Nx.sin`, `cos` and `tan` choose the bits of 2/pi that reduce a large
  angle as 32-bit words. On one x86-64 core the sine and the tangent of float64
  take 0.8 times as long, of float32 0.87.
- A compiled `scan` or `iterate` neither stores nor computes the carries and
  outputs that nothing reads.
- A compiled loop stores what its steps share once along each axis an
  expansion adds, held `vmap` lanes of an `iterate` included: norn's SMC with
  Hamiltonian moves over 5 galaxies took 22 s a temperature instead of 3.
- Every nx operation has a derivative, factorisations and special functions
  included, except the complete factors of a tall `Nx.qr` or a non-square
  `Nx.svd` and a block scale of `Nx.contract` that depends on the parameters.
  Their tangents raise `Invalid_argument`.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/rune/doc/index.md)
starts from a first gradient, and
[`rune.mli`](https://github.com/raven-ml/raven/blob/main/packages/rune/lib/rune.mli)
states each derivative at its kinks and the accuracy of a compiled call.

### Norn (new)

Bayesian inference over structures of the user's own type.

`norn` turns a log density into draws and their diagnostics. The unknowns are a
structure that `Nx.Ptree` describes, such as a record of arrays, and draws and
diagnostics come back as values of that structure, so
`(Norn.Diag.rhat params draws).loc` is the R-hat of the field `loc`. A density
gives the log density of one point, a 0-d tensor, and `norn` maps it over its
chains with `Rune.vmap`. A `Rune.vmap` around a whole run solves many
independent problems, each with its own data and key. Gradient samplers
differentiate the density with `rune`. `Norn.with_gradient` gives a density a
gradient of the user's own. A density runs under that map, so a gradient rule
that reads the values it receives, as an adjoint solver does, raises.

Most programs write the density as a model. `Norn_model.v`, in the `norn.model`
library, reads one OCaml function that draws each random variable with
`Norn_model.sample`. From it come the posterior's log density over unconstrained
coordinates, a start for each chain, prior draws, simulated data, predictions
and the map from draws back to values. A model's sites cannot depend on random
values. A `sample` inside a loop raises naming the site. Latent variables must
be continuous, and `Norn.Dist.mixture` and `Norn.Dist.hmm` sum discrete states
out of a density.

`Norn.Dist.log_mass` is the log probability between two bounds, for continuous
families and counts: the CDF, the survival function and p-values, finite where
the probability underflows. `Norn.Dist.quantile` and `upper_quantile` invert it,
and `Norn.Dist.truncated` restricts a continuous family to an interval.

`Norn.Nuts` runs the No-U-Turn sampler and tunes a step size and geometry for
each chain in warmup. `Norn.Hmc` shares one step size, trajectory length and
geometry across chains, which suits a posterior whose scale is much the same
everywhere. `Norn.Ensemble` uses the stretch move and needs no gradient. It
mixes a hierarchical model's hyperparameters slowly.

`Norn.Nested` (nested sampling) and `Norn.Smc` (tempered sequential Monte Carlo)
estimate the log evidence with a standard error. `Norn.Gaussian` fits a Gaussian
by Pathfinder or ADVI, or builds a Laplace approximation from the precision at a
mode. Whether a fit holds shows in the Pareto k-hat (`Norn.Diag.psis`) of the
weights that `Norn.Gaussian.importance` gives its draws. `Norn.Diag` also
computes R-hat, effective sample sizes, E-BFMI, calibration ranks and
leave-one-out cross-validation. `Norn.Summary` returns what they show (an R-hat
above 1.01 or divergences, for instance) as data, and prints no warning.

A whole run, warmup included, compiles under `Rune.jit` as one program that
takes the key and the data as arguments. A later call with another key or other
data, at the shapes and placements of an earlier call, runs that program without
compiling again. If an argument is laid out otherwise in memory, as a view can
be, the program compiles once more for that layout. `Nuts` runs chains cut
across a set's devices along the chain axis. `Hmc`, `Ensemble`, `Nested` and
`Smc` read across chains, and raise unless each device holds whole tensors.

Our tests check that NUTS recovers the means and standard deviations of
posteriordb's reference posteriors for dogs and the non-centred eight schools,
and that `Hmc`, `Ensemble`, `Nested` and `Smc` recover those of dogs.
`Norn.Diag`'s R-hat, effective sample sizes, E-BFMI and Pareto smoothed
importance weights agree with ArviZ's. The tests run on the host and on two
software devices, and none runs `norn` on a GPU.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/norn/doc/index.md)
starts from a first model, and ten
[examples](https://github.com/raven-ml/raven/blob/main/packages/norn/examples/README.md)
cover each part on small problems.

### Hugin

Figures from nx tensors, written to PNG, SVG and PDF in OCaml.

We rewrote `hugin` for beta1. alpha3 drew through `hugin.ucairo` and
`hugin.usdl`, C bindings to Cairo and SDL2, so installing it needed both
libraries on the system. `hugin` now writes PNG, SVG and PDF itself, depends
on `nx` and `lz` alone and needs OCaml 5.5. A figure's SVG and PDF are the same
bytes on every system, and its PNG the same image within a few levels per
channel.

A figure is a value of type `Hugin.t`, made of marks that bind channels to
roles, as `line ~x:(num steps) ~y:(num losses) ()`. Each channel reads a scale
found by name, and axes and legends follow from the scales. Code written for
alpha3 has to be ported, since every mark but `image` takes channels where it
took tensors. `title`, `grid`, `image`, `pp`, `Theme.default`, `Color.green`,
`Color.blue` and `Color.mix` build as they were, except `image ?extent`.

These calls build unchanged, or after the port in the next list, and now
behave differently:

- A mark without a colour channel paints with the theme's accent, and `rule`
  and `text` with its ink. Two ported `line`s in one `layer` share the accent,
  where alpha3 gave each the next colour of the palette. A category per
  line, as `~stroke:(strings [| "a" |])`, or one tensor read with
  `~stroke:(dim 0)` colours them apart, with a legend.
- `title s f` aligns the title with the left edge of the data areas, where
  alpha3 centred it. ``title ~align:`Center s f`` centres it.
- `title s f` over one cell of several in a grid sets the title as an axis
  title, regular at the theme's size. alpha3 set every title in bold, larger
  than axis titles, as `hugin` still sets the whole figure's.
- `grid rows` shares every scale but its cells' positions and facets, so a
  category takes one colour in every cell under one legend. alpha3 drew each
  cell as a plot of its own, with its own legend and its palette starting at
  the first colour.
  ``share [ ("color", `Independent) ] (grid rows)`` gives each cell its own
  colour scale and legend.
- `grid rows` lines up the data areas of each row and column, and the axis
  titles of neighbours, and a title longer than its panel breaks at its spaces.
  alpha3 cut the figure into equal cells, inset each plot by its own
  labels and let a long title run into the next cell.
- `grid ~gap` is the room between cells, in em, beyond what their axes and
  titles take, where alpha3's was a fraction of the figure's size.
- A y title reads from bottom to top in every format, where alpha3's PNG and
  PDF read it from top to bottom.
- `image px` covers 0 to its width on x and 0 to its height on y, row 0 at the
  top, with square pixels and no axes. alpha3 stretched it over the plot area
  between axes in PNG and PDF, though its doc said it kept the aspect ratio.
  `image px |> coord (Coord.cartesian ~aspect:1. ())` shows its axes.
- A scale fits its data's range rounded outward to a round step, so values from
  0.13 to 0.97 give 0.1 to 1, where alpha3 padded 5% a side to 0.088 to 1.012.
  `Scale.linear ~nice:false ()` keeps the data's range.
- `Theme.default` draws no grid lines, on white paper, in Inter at 10 points,
  with Tableau 10 darkened for white as its palette. alpha3's drew grid lines
  on off-white paper, in the system's sans-serif, with Okabe and Ito's colours.
  `layer [ f; axis ~grid:true "x"; axis ~grid:true "y" ]` draws the grid lines.
- `pp` prints a summary such as `Figure of line marks` inside a `quill` display
  tag that holds the figure as SVG, where alpha3 printed a PNG data URI. A
  formatter that ignores tags gets the summary without a dark drawing or SVG.
- `Color.green` and `Color.blue` are the sRGB primaries, where alpha3's were
  Okabe and Ito's `#009e73` and `#0072b2`, which `Color.of_hex` reads.
  `Color.mix` blends in Oklab, so a mix of white and blue stays blue in hue.
  alpha3 turned the hue from white's 0° and passed through other hues.

The changes most ported code meets:

- `line ~x ~y ()` is `line ~x:(num x) ~y:(num y) ()`. `num` reads a host tensor
  of any real dtype, where alpha3 took `float32` alone, and one of shape
  `[5; 200]` draws five lines. `layers` is `layer`, and `hstack fs` is
  `grid [ fs ]`.
- `point` is `dot`. `bar`, `hist`, `heatmap`, `hspan` and `vspan` are `rect`;
  `hline`, `vline` and `errorbar` are `rule`; `fill_between` is `area`.
  `hist ~x` is `Stats.histogram x` drawn by `rect`, with `1 + ceil (log2 n)`
  bins by default, where `hist` took 10.
- `~color c` is `~stroke:(const c)` or `~fill:(const c)`, and `~alpha a` is
  `~opacity:(const a)`. `area` and `rect` are opaque by default, where
  `fill_between` drew at 0.3 and the spans at 0.2.
- `~label:"sin"` is `~stroke:(strings [| "sin" |])`. Its legend stands right of
  the panels, where alpha3 put it inside the upper-right corner;
  ``layer [ f; legend ~side:(`Inside `Top_right) "color" ]`` puts it back.
- `xlabel s` is `~title:s` on the channel given to `~x`, `xlim lo hi` is
  `~scale:(Scale.linear ~domain:(lo, hi) ())` on it and ``xscale `Log`` is
  `Scale.log ()`. An `xtick_format` that printed percents, SI prefixes or
  exponents is a `~notation`; other formats have no counterpart.
- `render_png file f`, `render_svg` and `render_pdf` are `save file f`, which
  takes the format from the extension. Sizes are in points. `save` draws
  `Size.figure 360. 240.` at 2 pixels a point, a PNG of 720 × 480 pixels, where
  alpha3 wrote 1600 × 1200. `show` and its SDL window are gone.
- `Theme.t` is abstract, made by `Theme.v`, and `with_theme th` is
  `save ~theme:th`. `Cmap` is `Scheme`, given to a scale's `~scheme`.
- `Color.rgb ~r ~g ~b ()` is `Color.v r g b` and `Color.hex` is `Color.of_hex`,
  which returns a `result`. `Color.oklch` is `Color.of_oklch`, with the hue in
  radians, so a hue ported in degrees builds and gives another colour.

New:

- `~fx` and `~fy` on any mark split it into panels, which `Scale.band ~wrap`
  wraps into rows. `rect ~stack` and `area ~stack` stack bars and areas.
  Scales are linear, log, symlog, pow, custom, band and temporal, and a
  temporal axis ticks at calendar boundaries.
- An axis has two labels or more wherever two fit, and labels zero, or 1 on a
  log scale, wherever its range holds it and another label fits beside it. A
  log axis of many decades steps by whole exponents, as 1, 10³, 10⁶.
- A solid `line` without fill, straight or stepped, of more than four rows per
  pixel column is reduced with nx before its rows are read. Each column keeps
  its first, last, lowest and highest row. A `dot` mark of more than 20,000
  rows in a panel is painted as one image, in SVG and PDF too.
- `hugin.vg.raster`, `hugin.vg.svg` and `hugin.vg.pdf` render pictures, and SVG
  and PDF keep text as text. The bundled faces, Inter in four styles and Noto
  Sans Math, cover Latin, Greek and mathematical notation, without Cyrillic or
  CJK. A title or tick label holding a character no face has raises
  `Invalid_argument`, and a category label draws it as a box with a warning.
  `Font.of_file` loads another face for `Theme.v ~fonts`. Scripts whose letters
  join, change places or run right to left, such as Arabic, Hebrew and
  Devanagari, are not shaped: each letter is drawn alone, with a warning. A
  combining accent stands on the letter before it, so `"σ\u{0302}"` draws σ̂,
  and `Text.sub` beside `Text.sup` sets one under the other. Korean
  letters, as macOS writes them in file names, are drawn as syllables where a
  face has them.
- `Size.figure w h` fixes the page and `Size.panels w h` each data area.
  `Size.v ~width:(Page 240.) ~height:(Panels 60.)` fixes a length per side, as
  for a column of a paper, whose figure is as tall as its rows ask.
- A point of a `line` with a missing one on each side, or alone in its series,
  is a dot as wide as the line.
- `isoline` strokes the lines of a field sampled on a grid at levels in the
  field's units, on the colour scale of a `contour`'s fills.
  `Scale.linear ~steps` steps a colour scale, and its bar, at its ticks or at
  values of its own.
- A constant outside the range of its role, such as `~opacity:(const 2.)`,
  raises `Invalid_argument` when the mark is made. A value from data outside
  it, as `map_range` can give, drops its row with a warning.
- On a fitted `Scale.log`, bars, areas and stems start at least half a power of
  the base below the least value, so that the least one shows. The least
  `~size` shows too. `Scale.log ~zero:false` starts at the data.
- `inset ~at f` draws a figure over a part of another's panel, with its own
  scales, axes, legends and titles:
  `layer [ curve; inset ~at:(Box2.v 0.5 0.5 0.5 0.5) tail ]`. Its `~fx` and
  `~fy` choose the facet panels it lies in: `inset ~fx:(const "south") ~at f`.
- `within c outer` is a position of bands within bands, for grouped bars:
  `rect ~x:(within (dim 0) (dim 1)) ~y:(num scores) ~fill:(dim 0) ()`, their
  error bars and labels alike.
- `time` reads integer counts since the Unix epoch, and `instants` an array of
  `Time.t`: `rule ~x:(instants [| release |]) ()` marks one on a time axis.
- `rect ~x:(centers (num xs)) ~y:(centers (num ys)) ~fill:(num z) ()` is a
  heatmap whose cells are centred on the points a field is sampled at, evenly
  spaced or not. `edges` takes the bounds of the cells instead.
- Dots, lines and labels at the end of a domain are drawn whole inside the
  frame, so a label past the end of the longest bar makes the bars shorter.
  alpha3 cut them at the plot's edge.
- `Mark.v` makes a mark of your own from channels and a function that draws a
  panel's rows. The function sees no row with a missing value, and
  `Mark.series` gives each line as the runs those rows cut it into.
- The key of a category in a legend is drawn by the marks that show it, so
  dots of "data" and a line of "fit" are keyed by a dot and a line, and
  `unkeyed c` keeps a channel's marks out of its legend's keys.
- `Hugin.pp_with ~id` replaces the earlier display of `id` in a notebook cell,
  so a figure printed in a loop redraws in place. `resolve`, `layout` and
  `draw`, the stages `save` runs, each reuse their previous output (`?prev`).

The [guide](https://github.com/raven-ml/raven/blob/main/packages/hugin/doc/index.md)
starts from a first figure.

### Vega (new)

Gradient-descent optimizers that step a whole structure of parameters.

In alpha3, optimizers were kaun's `Kaun.Optim` module. We moved them into
`vega`, which depends on `nx` alone and takes gradients as values. An optimizer
is an `*_init` and a `*_step` over any value an `Nx.Ptree.t` describes, such as
a model's record of layers. Its state is a structure too, so `Rune.jit`
compiles a training step into one program, from the forward pass to the
update. The state saves under paths such as `mu.l1.w`.

Code that used `Kaun.Optim` has to be ported. `sgd`, `adam`, `adamw`, `rmsprop`
and `adagrad` keep their formulas and defaults, and `Vega.Schedule` keeps
`cosine_decay`, `warmup_cosine` and `exponential_decay` with their arguments.

Ported one for one, these behave differently:

- A step reads its schedule at the number of completed steps, from `0`, where
  alpha3 counted from `1`. Over 100 steps from `0.` to `1e-3`,
  `Vega.Schedule.linear` gives the first step a rate of `0.`, where alpha3's
  `warmup_linear` gave `1e-5`. `~lr:(fun t -> s (Nx.add_s t 1l))` gives
  alpha3's rates.
- `Vega.rate` and the schedules give float32 rates. Under
  `Vega.sgd_step ~lr:(Vega.rate 0.1)`, a float64 `1.` with gradient `1.`
  becomes `0.8999999985098839`, where alpha3 gave `0.9`. A rate exact at
  float64 is
  `let r = Nx.scalar Nx.float64 0.1 in fun t -> Nx.place (Nx.beside t) r`.
- Every step raises `Invalid_argument` on a float8 parameter, where alpha3
  rounded updates below half a spacing away. `adam_step`, `adamw_step`,
  `rmsprop_step` and `adagrad_step` raise on a float16 one too. alpha3 stepped
  it at float16, where `eps` rounds to zero and an element whose squared
  gradients underflow becomes NaN or infinite. Keep the parameters at float32
  and cast them in the loss.
- A step raises `Invalid_argument` on a gradient of another shape than its
  parameter, naming the parameter's path. alpha3 broadcast one against the
  other, so a gradient of shape `[4; 2; 3]` turned a parameter of shape
  `[2; 3]` into one of shape `[4; 2; 3]`.
- A float16 or bfloat16 parameter is computed at float32 and stored with
  stochastic rounding, so an update below half a spacing still moves it on
  average. alpha3 rounded each operation to nearest. The draws come from
  the counter and the leaf's path, so a checkpoint resumes bit for bit.

The changes most ported code meets:

- `Optim.init (Optim.adam ~lr ()) params` is `Vega.adam_init model params`, and
  `Optim.update algo st params grads` is
  `Vega.adam_step model ~lr st ~params ~grads`, with `model` the parameters'
  `Nx.Ptree.t`; likewise for the other four. `Optim.step` and `apply_updates`
  are gone.
- A schedule maps a scalar `int32` tensor to a scalar `float32` one, where
  alpha3's mapped an `int` to a `float`. `~weight_decay` takes one too, as
  `~weight_decay:(Vega.rate 0.01)`. `Schedule.constant v` is `Vega.rate v`,
  `warmup_linear` is `Vega.Schedule.linear`, and `Vega.Schedule.eval s n`
  reads a schedule at a host step. It rejects a negative `n` or one above
  `Int32.max_int`.
- `Optim.sgd ~nesterov:true` is `Vega.lars_step ~nesterov:true` with `~adapts`
  and `~decays` that reject every parameter, at the same `~momentum`.
- `Optim.clip_by_global_norm n g` is
  `Vega.clip_by_global_norm model ~max_norm:n g`, and `Optim.global_norm g` is
  `Nx.Ptree.norm model Nx.float32 g`, a scalar tensor.
- `state_to_trees` and `state_of_trees` are gone. A state saves with
  `Nx_io.Archive.of_value ~prefix:"optim" (Vega.adam_ptree model) st`.

New:

- LARS, Muon, RAdam, LAMB, Adan, Lion, Adafactor and L-BFGS. L-BFGS steps at a
  fixed rate. The L-BFGS of `Jera.Minimize` searches its step length. Muon
  raises on a leaf of fewer than two axes, on one of more without `?stacks`,
  and on one cut across devices along both axes of its matrices.
- The schedules `polynomial_decay`, `warmup_cosine_decay`,
  `cosine_decay_restarts`, `one_cycle`, `piecewise_constant` and `join`.
  `warmup_cosine_decay` and `one_cycle` can omit either phase. Runs with the
  same phases share a compiled program across rates and lengths.
- `?decays` on the steps that decay (`lars_step`, `muon_step`, `adamw_step`,
  `lamb_step`, `adan_step`): a rule on a leaf's path and shape that can leave
  biases and norm scales undecayed. By default every leaf decays. Nothing
  checks the rule against the model, so a field name the model does not use
  matches no leaf.
- `Vega.clip_by_value`, and `Vega.Loss_scale` for float16 training, which skips
  a step whose gradients hold a NaN or an infinity.
- Complex parameters step as their real and imaginary parts. A leaf that is
  neither a float nor a complex, such as an RNG key, passes through unchanged.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/vega/doc/index.md)
starts from a first optimizer, and
[Optimizers](https://github.com/raven-ml/raven/blob/main/packages/vega/doc/02-optimizers.md)
covers choosing one and stepping parts of a model apart.

### Jera (new)

Solve equations, find minima, integrate and interpolate over nx arrays.

`jera` computes eagerly and compiles nothing itself, so each call runs
unchanged under `Rune.jit`, `Rune.vmap` and rune's derivatives. A problem is
an OCaml function over arrays, and a state is any structure of arrays that
`Nx.Ptree` describes. `norn`'s Hamiltonian samplers, Pathfinder and SMC
build on it.

A linear system is given by its operator as a function. `Linear.dense` builds
the matrix from the operator's products and suits up to some thousands of unknowns, and
`Linear.cg` and `Linear.gmres` iterate on the products alone. `Root` finds
zeros per element and `System` the zero of one system, where `System.broyden`
suits up to some hundreds of unknowns. `Minimize` finds minima, within
optional bounds. `Quad` integrates in one dimension, with endpoint
singularities or over infinite ranges, and over boxes of 2 to 10 dimensions
(`Quad.cubature`) or up to 1111 (`Quad.qmc`). `Piecewise` interpolates
samples or a function, or fits a function to a tolerance (`Piecewise.adapt`),
and `Grid` interpolates samples or a function over a grid of any dimension.
`Ode` solves ordinary equations and delay equations with constant lags, and
`Ode.kvaerno5` stiff equations and DAEs of index 1 from a consistent initial
state. The error an
ODE solve reports sums its steps' local estimates, and `tol` does not bound
the global error. `Sde.march` integrates SDEs in fixed steps only, and `Split`
integrates separable Hamiltonians by symplectic splittings.

A call whose answer can miss a tolerance or a budget is a solve. It returns a
`Solution.t` with a status per lane: `Converged`, `Budget_spent`,
`Not_bracketed`, `Not_finite` or `Stalled`. No tolerance, budget or dtype has
a default, and a solve takes a budget only where no bound can be derived.
`Solution.get` raises `Failure` on the first lane that did not converge, with
a report that names its data, the budget it used and what to change.
`Solution.best` returns the estimate in every lane. Under `Rune.jit`, `get` returns `best` and
the compiled call raises for a failed lane, at once on the host and at the
next wait on another device set.

A solve searches on detached values, then states its answer by its equation,
and rune differentiates that statement. A zero or a minimum is stated through
`Rune.root`, an integral by its rule over the final partition and an ODE
solution by its accepted steps. Those run again only inside a
differentiation, so a solve outside one costs its search, whatever its budget.
The zero `x` of `x³ − c` that `Root.bracket` finds has the derivative
`1 / (3 x²)` in `c`, whatever steps
the search took. A lane that did not converge has a zero derivative, and
`Minimize.nelder_mead` gives none. When the function that `Root.bracket`
searches runs `Ode.event`, `Rune.grad` through the solve raises
`Invalid_argument`, with a message that the function is not elementwise.
`Rune.jvp` gives the right derivative.

`Root`, `Minimize.bracket` and `Quad`'s one-dimensional integrals solve each
element as its own problem, with its own status. `System.lanes` solves many
small systems, and `Rune.vmap` gives each lane of any other solve its own
problem and status. `Root`, `Minimize.bracket`, `Minimize`'s `bfgs`, `lbfgs`
and `nelder_mead` without a box, and `System.anderson` without memory decide
the same eagerly and compiled, bit for bit, for the same values of the user's
function. A solve that factors a matrix, calls a `Linear` solver or takes a
prefix sum may decide differently compiled. The methods for stiff and implicit
equations are among them. A random key or `Sde.Brownian` path goes to a
compiled function as an argument. One that the function captures is a
constant and draws the same numbers on every call.

[The guide](https://github.com/raven-ml/raven/blob/main/packages/jera/doc/index.md)
starts from a cube root and its derivative, and
[the examples](https://github.com/raven-ml/raven/blob/main/packages/jera/examples/README.md)
take each family in turn on a small problem.

### Ppx_ptree (new)

Derive the `walk` of a structure of arrays from its type.

`Nx.Ptree`, which replaces `Kaun.Ptree`, reads a model's parameters through
one function, `walk`, that visits a value's arrays and the integers and cases
a compiled program depends on. `Rune.grad`, `Rune.jit`, vega's optimizers and
checkpoints all run it. A hand-written `walk` that forgets an integer or a
case still compiles. `[@@deriving ptree]` writes it from the type, and the
derived walk visits every part once and reports every case. raven's own
packages write their walks by hand, and our aion and tessera apps derive
theirs. The two are interchangeable.

A derived type has at most two parameters, read by position: the payload, then
the device set of its fixed arrays; a type of one parameter takes the set. The
deriver walks records, variants, tuples, options, lists, OCaml arrays and
tensors. A part whose type has its own walk, such as a `Kaun.Linear.t` field,
goes through that walk. An optimizer's state over a model,
`(('a, 'd) Mlp.t, 'd) Vega.Adam_state.t`, is walked with
`Nx.Ptree.Walk.under`.

An `int` or `bool` part needs an attribute. `Rune.jit` compiles a program per
value a walk reports, and a value left out stays what the first trace saw.
`[@ptree.int]` reports it, as for a window or a block size. `[@ptree.skip]`
leaves a part out, as for a name or an array on the host, and
`[@ptree.walk f]` walks it with `f`. The deriver reports an error at the
source location of each part or type it cannot walk: a function, a GADT
constructor, an array on a set other than the type's and a type of more than
two parameters, among others.

The deriver generates no description (the `Nx.Ptree.t` that `Rune.grad`
takes), since a description is fixed to one dtype and one set. A program makes
one where it uses it, with `Nx.Ptree.instantiate (module M)` for a type of two
parameters and `Nx.Ptree.v M.walk` for one of one parameter or none.

`ppx_ptree` needs OCaml 5.5 and ppxlib 0.38 or later. The code it generates
uses `nx`, and the deriver adds no runtime dependency.

The [README](https://github.com/raven-ml/raven/blob/main/packages/ppx_ptree/README.md)
gives the walk of each kind of part and the errors, and points to an example
that trains a derived record with `Rune.grad` under `Rune.jit`.
[Structures](https://github.com/raven-ml/raven/blob/main/packages/nx/doc/06-structures.md)
in nx's guide writes a walk by hand, then derives it.

### Munin (new)

Track a program's runs in plain files, and watch them in the terminal.

`munin` replaces alpha3's `kaun-board`. A run records its params, its metrics
step by step, readings of the machine and its devices, the files it logs and
versioned artifacts such as checkpoints, with the command, git commit and
uncommitted diff that produced them. A store is a directory of JSON and text
files that `Munin.Store_format` specifies, so `jq` and `tail -f` read it as
well as `munin` does, with no server or account. `munin` depends on no other
raven library and needs OCaml 5.4.

A program creates a run with `Munin.Session.start ~experiment ~params ()`,
declares each metric once with `Session.metric` and logs a sample with
`Session.log m ~step v`. Another process sees each record once the call
returns, and the record survives a crash of the program. `Session.within`
runs a function and ends the run as finished when it returns, as killed when
it raises `Sys.Break` and as failed when it raises anything else. The session
holds a lock on the run. For a log without an end record, a held lock
signals a running process and a free lock under the same boot identity
signals a crash.
`Session.resume run ~step` continues a crashed run from a step the program
saved, and readers leave out the metric samples and files it had logged after
that step.

`munin.sys` reads the machine's CPU, memory, swap and disks and the process's
CPU and resident memory, and `Session.sample s ~every` logs such readings from
a thread of its own. `munin` reads no device. A program builds a device's
reading with `Munin_sys.device` from what the device's library reports, such
as `Rig.allocated`. `Session.log_artifact` publishes a file or directory as a
numbered version of a named artifact, stored once under its BLAKE2b-256
digest.

The `munin` command lists, shows and compares runs, prints a metric's series
and changes tags, notes and aliases. Each command prints tab-separated lines
without a header. `munin` alone on a terminal opens a dashboard of the store's
runs, and `munin watch RUN` follows one run as it trains. The dashboard reads
the store once a second and never writes it.

A `kaun-board` program ports this way:

- `Kaun_board.Log.create ~experiment ~config ()` is
  `Munin.Session.start ~experiment ~params ()`. A param is a `Munin.Value.t`,
  as `` ("lr", `Float 0.001) ``, where `config` took a `Jsont.json`.
- `Log.scalars log ~step [ ("train/loss", v) ]` is `Session.log loss ~step v`
  after `let loss = Session.metric s "train/loss"`. `?epoch` has no
  counterpart. Log the epoch as a metric of its own.
- `Log.close` is `Session.finish`, or `Session.within` around the loop. A
  write to a finished session raises `Invalid_argument`, where `kaun-board`
  ignored it.
- `kaun-board`'s dashboard read the CPU and memory of the machine it ran on.
  `munin`'s shows only the readings the run logged, so a program that wants
  them calls `Session.sample s ~every:15. [ Munin_sys.host () ]`.
- `kaun-board [RUN_ID]` is `munin watch [RUN]`, and `--base-dir` is `--root`.
  `$RAVEN_TRACKING_DIR` names the store where `$RAVEN_RUNS_DIR` named
  `kaun-board`'s, and the default store is `raven/munin` under
  `$XDG_DATA_HOME` or `~/.local/share`, or `%LOCALAPPDATA%` on Windows.
  `munin` reads no run that
  `kaun-board` wrote.

On Windows and FreeBSD, `munin` cannot yet tell that a run crashed. A run
whose writer died there without an end shows as `silent`, as a run read from
another machine does. Once a silent run's writer is gone, `munin end RUN` ends
the run as killed. On a network file system whose locks hold within one
machine only, such as NFS mounted with `nolock`, a resume from another machine
can write beside a live writer. `Munin_sys.host` gives no load average on
Windows and only the load average on FreeBSD, and it reads the disks' busy
share on Linux alone.

[The guide](https://github.com/raven-ml/raven/blob/main/packages/munin/doc/index.md)
starts from a first run, and
[x-kaun-mnist](https://github.com/raven-ml/raven/blob/main/packages/munin/examples/x-kaun-mnist/main.ml)
tracks a `kaun` training loop.

### Lz (new)

Lossless compression between bigarrays.

`lz` implements raw deflate and its zlib and gzip wrappers, Zstandard, LZ4
blocks and frames, Snappy blocks and CRC-32, and decoders for TIFF's LZW and
for LZF. Each format is a C kernel distributed with `lz`, so it needs no system
library, and `lz` builds with OCaml 5.2 or later. Most programs meet it through
the files raven reads and writes: npz, PNG, TIFF and HDF5 in `nx.io`, Parquet
and Arrow in `talon`, PDF in `hugin`.

`Lz.Zstd.decode src dst` decodes into a destination the program sized, usually
from the container's header, and allocates nothing but its result. Every format
decodes this way. Deflate, zlib, gzip and Zstandard also have a `decoder` and
an `encoder`, which take input in steps for a stream whose size is not known,
and LZ4 and Snappy take whole buffers only. A deflate, zlib, gzip, Zstandard,
LZ4 or Snappy call releases the domain lock before it has done 288 KiB of work,
and holds it when it does less than 4 KiB.

`lz` also distributes `lz.bytesrw`, an optional sub-library of four bytesrw
filters over any `decoder` or `encoder`:
`Lz_bytesrw.decompress_reads Lz.Gzip.decoder r`. It builds only where bytesrw
0.4.1 or later is installed.

A decode that refuses its input returns `Error { at; why }`, with the reason
and the offset of the first byte of what is wrong, and a whole-buffer decode
never writes past its destination. A decoder holds a bounded amount of memory
and passes on all the output a stream encodes, so a program reading untrusted
input counts the bytes it receives. `Lz.Zstd.decoder ~window` caps the window
a frame may ask for (128 MiB by default).

On our benchmarks (the Silesia corpus, one thread on an Intel Core Ultra 5
235), decoding runs at 0.87 (LZ4) to 1.01 (Zstandard level 3) times the speed
of the reference implementations (libdeflate, zstd, lz4 and snappy), and
deflate decodes about 2.7 times faster than the system zlib. Encoding runs at
0.86 (LZ4 blocks) to 1.13 (zlib and gzip at levels 7 and 8) times their speed.
We measured these on 2026-10-30, at commit 6efdd8b5ee. On 8 MiB of
incompressible bytes, Zstandard level 12 encodes at 0.30 times zstd's speed,
since each `Lz.Zstd.encode` of 4 MiB or more allocates 40 MiB of match tables
for the call. A program that encodes many such buffers steps one
`Lz.Zstd.encoder` over them, which keeps its tables.

`lz` declines dictionaries (zlib's preset ones, Zstandard's and LZ4's), LZ4's
legacy frame and LZW codes packed least significant bit first, each as
`Unsupported`. It has no LZW or LZF encoder, no Snappy framing format and no
xz, bzip2 or Brotli, and Zstandard's levels stop at 12. An `encode` writes the
same bytes on every machine, and a later version of `lz` may write other bytes.

`nx.zip`, alpha3's vendored `camlzip` bindings to zlib, is removed:

- `Zlib.compress` and `Zlib.uncompress` are `Lz.Zlib`'s `encoder` and
  `decoder`, or `Lz.Deflate`'s for `~header:false`. A decoder's step
  returns `Error` where camlzip raised `Zlib.Error`.
- `Gzip.open_in_chan` and `Gzip.open_out_chan` are
  `Lz_bytesrw.decompress_reads Lz.Gzip.decoder` and
  `Lz_bytesrw.compress_writes Lz.Gzip.encoder` over a reader or writer of the
  channel.
- `Zip` has no replacement. `Nx_io` reads and writes npz files, which alpha3
  did with it.

[The guide](https://github.com/raven-ml/raven/blob/main/packages/lz/doc/index.md)
starts from a first program, and
[the bench README](https://github.com/raven-ml/raven/blob/main/packages/lz/bench/README.md#lz-against-the-vendors)
times each format and level against its vendor.

### Kaun

- `Loss.softmax_cross_entropy` ignores a class whose target is 0 at a logit of
  `-∞`, as `softmax_cross_entropy_sparse` does. It returned NaN.
- `Kaun_hf.local_safetensors dir` reads each tensor from the shard its
  index names. Llama fine-tuning and Qwen4 now use it for local weights.
- The Llama example reads all parts of a local GGUF checkpoint with
  `Kaun_hf.local_gguf`. A separate output head in a later part could
  otherwise be mistaken for a tied head.
- `Kaun_hf.load_safetensors` rejects ambiguous weight indexes before
  fetching shards. An index must have one `weight_map` with distinct,
  nonempty tensor names other than `__metadata__`.
- `Kaun_datasets.mnist` raises `Failure` on truncated IDX headers and
  rejects splits with different numbers of images and labels.

Layers, losses and minibatches for neural networks over records of arrays.

We rewrote `kaun` for beta1 around nx's structures of arrays (`Nx.Ptree`). A
layer is a record of arrays with an `apply` function, such as `Linear`'s
`{ w; b }`, and a model is a record of layers with a `walk` that names each
array. `Nx.Ptree.instantiate` makes the model a structure, which
`Rune.value_and_grad` differentiates, a `vega` optimizer updates and
`Nx_io.Archive` saves. The program writes its own training step and loop.
`kaun` depends on `nx` alone. The optimizers moved to `vega`, whose section
lists their changes, and `munin` replaces `kaun-board`.

Code written for alpha3 has to be ported, since every model went through the
removed `Layer` and `Train`. `Loss.mse`, `Loss.mae` and `Metric.accuracy` of
class scores keep their names and results.

After the port in the next list, these calls build and compute something
other than the alpha3 calls they replace:

- `Conv.apply` pads nothing by default, so a 3×3 filter over 28×28 gives
  26×26, where `Layer.conv1d` and `conv2d` padded to `` `Same `` and kept
  28×28. Pass `~padding:[| (1, 1); (1, 1) |]`, or `Nx.ceil_padding`, alpha3's
  `` `Same `` at any stride.
- `Pool.max` and `Pool.avg` step by their window by default, so a 2×2 window
  over 28×28 gives 14×14, where `Fn.max_pool2d` and `avg_pool2d` stepped by 1
  and gave 27×27. Pass `~stride:[| 1; 1 |]`.
- `Embedding.apply` returns the table's rows, where `Layer.embedding` scaled
  them by `sqrt dim` by default. `Embedding.init` draws from `N(0, 1)`, where
  alpha3 used a standard deviation of 0.02. Scale with `Nx.mul_s`, and pass
  `~init:(Init.normal ~stddev:0.02)` to `Embedding.make`.
- `Attention.init` gives each of its four projections a bias, where
  `multi_head_attention`'s had none. `Attention.make ~bias:false` has none. A
  query whose mask hides every key gives the output projection of a zero
  vector, where alpha3 masked scores with `-1e9` and averaged every value.
- `Data.batches2` keeps a last, smaller batch by default, where `Data.prepare`
  dropped it. In batches of 128, 60,000 examples give 469 batches, where
  alpha3 gave 468. Pass `~drop_last:true`.
- `Nx_io.Archive.to_value`, which replaces `Checkpoint.load`, raises `Failure`
  for a missing entry, another shape or dtype, and an entry under its prefix
  that the model does not name. `Checkpoint.load` raised `Invalid_argument` for
  the first two, cast dtypes and ignored extras. Load at the file's dtype and
  convert with `Nx.Ptree.cast`.
- `Metric.accuracy` reads the last axis as the classes, so predictions of shape
  `[batch]` raise `Invalid_argument`, where alpha3 thresholded them at 0.5.
  `Metric.accuracy (Nx.stack ~axis:(-1) [ Nx.full_like p 0.5; p ]) y` is
  alpha3's value. A NaN prediction raises too, where alpha3 counted it as
  below 0.5.

The changes most ported code meets:

- `Layer`, `Train`, `Grad`, `Optim`, `Ptree`, `Context`, `Checkpoint` and
  `Activation` are gone. `Grad.value_and_grad f x` is
  `Rune.value_and_grad p f x`, where `p` is the model's structure.
- A layer's `init` draws its arrays from a key, where alpha3 drew from the
  `Nx.Rng` scope. `Layer.linear ~in_features ~out_features ()` is
  `Linear.init ~key ~inputs ~outputs`. A norm's `init` takes the placement of
  its arrays, as in `Layer_norm.init ~dim Nx.Host.on`.
- `Conv`, `Pool` and `Batch_norm` take channels last, `[batch; s…; channels]`,
  as `Kaun_datasets` now gives images. A convolution's `w` is
  `[out; k…; in / groups]`, `Nx.moveaxis 1 (-1)` of alpha3's `[out; in; k…]`.
- `Checkpoint.save` and `load` are `Nx_io.Archive.of_value` and `to_value`,
  over `Nx_io.Safetensors` and `Nx_io_unix`. Arrays are named `w`, `b`,
  `gamma`, `beta`, `table`, `mean`, `var`, `q`, `k`, `v` and `out`, as
  checkpoint files name them. `Linear`'s `w` is the transpose of
  `Layer.linear`'s weight, so a square alpha3 weight loaded unchanged multiplies
  by its transpose.
- `Activation.relu`, `gelu` and five more are `Fn`'s, `swish` is `Fn.silu`,
  `sigmoid` and `tanh` are `Nx`'s, and the other fifteen are removed.
- `Loss.cross_entropy`, `cross_entropy_sparse` and `binary_cross_entropy` are
  `softmax_cross_entropy`, `softmax_cross_entropy_sparse` and `sigmoid_bce`.
  Labels and ids are `int64`, where alpha3 took `int32` or any integer dtype.
- `Metric.tracker`, `eval`, `binary_accuracy` and `Weighted` are removed.
  `Metric.precision Macro` is ``Metric.precision ~average:`Macro``.
  `precision`, `recall` and `f1` count class indices directly, without one-hot arrays.
- `Data.batches` and `batches2` replace `Data.t` and cut arrays into a `Seq.t`
  of views. A shuffled epoch takes the dataset in an `Nx.Rng.permutation`'s
  order.
- `Attention.apply ~head_dim` reads the head counts from the projections'
  widths. `~is_causal:true` is `~mask:Nx.causal`, `Context`'s padding mask is
  `?lengths` or `?mask`, and `~rope:true` is
  `~rope:(Rope.make ~head_dim ~context ())`.
- `Kaun_hf.load_weights ~model_id ()` is `Kaun_hf.load_safetensors repo_id`,
  which returns an `Nx_io.Archive.t` and reads only the files' headers. Files
  are cached by commit, a branch standing for the commit it named first
  (`Kaun_hf.resolve_revision`), so files alpha3 cached under a branch's name
  are fetched again.

New:

- `Attention.cached` attends a call's tokens over a key-value cache, for
  decoding. Over `Cache_index.whole` it is a model's training forward pass. A
  `Cache_index` lays tokens out in lanes, pages, shared prefixes, beams, packed
  sequences, sliding windows or trees of draft tokens, and `Kaun_engine`, in
  `kaun.engine`, keeps the books of many sequences that one model state
  serves. `kaun` has no recurrent or cross-attention layer.
- `Rope` builds rotary schedules, Llama 3's and YaRN's among them, and
  `Delta_rule.apply` applies the gated delta rule to a prompt or a decoded
  token.
- `Lora` trains low-rank adapters of a model's matrices and merges them in.
  Only `Linear.apply` and `Embedding.apply` read an adapted matrix, and any
  other nx operation on one raises. `Kaun_hf.Peft` reads and writes PEFT
  directories and refuses variants such as DoRA.
- `Conv_transpose`, and `Conv` and `Pool` over any number of spatial axes.
- A layer's type names the devices its arrays lie on, as `('a, 'd) Linear.t`.
  `Linear.apply ~sum` leaves a tensor-parallel projection's partial sums for
  the caller to add.
- `Batch_norm`'s running statistics have a dtype of their own, float32 from
  `Batch_norm.init`. At half precision and the default momentum they stop
  following their target up to 5% (float16) or 39% (bfloat16) away from it.
- `Dropout.apply ?key` draws its mask from a key, as a compiled step needs.
- `Loss.huber`, `Metric.top_k_accuracy`, `confusion_matrix` and `auc_roc`, and
  `Fn.keep_top_k` and `keep_top_p` for sampling. The mean over batches of
  `auc_roc` or of a macro average is not the dataset's value.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/kaun/doc/index.md)
builds a model, its step and its loop from a first program, and
[the PyTorch comparison](https://github.com/raven-ml/raven/blob/main/packages/kaun/doc/05-pytorch-comparison.md)
maps modules and training loops.

### Fehu

Reinforcement learning as values over nx.

We rewrote `fehu` for beta1, and no alpha3 program builds against it. In
alpha3 an environment was a handle over mutable state, stepped from OCaml one
call at a time, and `Vec_env` stepped a list of them in turn. Now an
environment is a record of two pure functions, a reset and a step, and a lane
steps one through its episodes and restarts it in the step that ends one. A
lane is an `Nx.Ptree` structure, so `Rune.vmap` steps many lanes, `Rune.scan`
steps them over time and `Rune.jit` compiles the rollout. Stepping lanes on a
device set other than the host's is untested. Every draw is addressed by the
lane's key, its episode and its step, so a lane meets the same initial states
and noise alone or among many lanes, and in one rollout or several. `fehu`
still depends on `nx` alone.

CartPole, MountainCar, GridWorld and RandomWalk keep their dynamics and the
meaning of their actions. After the port in the next list, these calls build
and compute something other than the alpha3 calls they replace:

- The environments cut no episode, where alpha3 cut CartPole's at 500 steps
  and the others' at 200. Pass `Fehu.Lane.start ~limit:500` for CartPole and
  `~limit:200` for the others.
- `Fehu_envs.Cart_pole` rewards 1 on the step that terminates, where alpha3
  gave 0, so an episode that terminates after n steps scores n instead of
  n − 1. Subtract 1 from the reward where the row's `discount` is 0.
- `Cart_pole` and `Mountain_car` draw their initial states from the lane's
  keys and step in float32, where alpha3 drew from the `Nx.Rng` scope and
  stepped in OCaml floats, so the same actions reach other states. Neither has
  a float64 variant.
- An environment that draws without a key, as alpha3's resets did with
  `Nx.rand`, raises `Invalid_argument`, since a lane runs it in a scope that
  gives no keys. Draw from the key that `reset` and `step` take.
- `Fehu.Return.lambda ~lambda:1.`, which replaces `Gae.returns`, bootstraps
  from `~next_value` a cut row and a rollout's last row that did not
  terminate, where alpha3 added nothing after them. At `~gamma:0.9`, two rows
  of reward 1, the second cut, with next values of 10 give 10 and 10, where
  alpha3 gave 1.9 and 1. Zeros as `~next_value` give alpha3's returns.

The changes most ported code meets:

- `Env.create ~observation_space ~action_space ~reset ~step ()` is a record
  `{ Fehu.Env.reset; step; walk_state; walk_observation }`, whose `step` maps
  a key, a state and an action to the next state, its observation, a rank-0
  reward and whether it terminated. What alpha3 put in `info` goes in the
  observation.
- `Env.reset env ()` and `Env.step env a` are `Fehu.Lane.start env key` and
  `Fehu.Lane.step env lane a`, which returns the next lane and a row. alpha3's
  `terminated` is the row's `discount` at 0, and `terminated || truncated` its
  `last`. `Env.time_limit ~max_episode_steps:n` is `Fehu.Lane.start ~limit:n`.
- `Space`, `Info`, `Value` and `Render` are gone. A discrete action is a
  rank-0 int64, where alpha3 took int32, and an environment's module exports
  the number of actions, as `Fehu_envs.Cart_pole.actions`. A wrapper is a
  record built from another, such as `{ env with step = … }`.
- `Vec_env.create` is `Rune.vmap` of `Fehu.Lane.step` over lanes started from
  the rows of `Nx.Rng.split_batch`, and its `"final_observation"` is the row's
  `next_observation`. `Collect.rollout` is `Rune.scan` of that step, which
  gives rows of shape `[T; N; …]`.
- `Buffer` is `Fehu.Replay`, a ring of `[capacity; lanes; …]` arrays that
  `add` returns updated. `sample` is `Replay.uniform ~window:1` then `take`.
- `Gae.compute` is `Fehu.Return.lambda`, which gives the returns, and the
  advantages are the returns minus the values. Its `~next_value` is the value
  of each row's own `next_observation`. `Gae.normalize` is gone.
- `Eval.run` is `Fehu.Lane.first_episodes` of lanes just started with
  `~limit` and stepped at least `limit` times.
- `Fehu_envs.Cartpole.make ()` is `Fehu_envs.Cart_pole.env`, and each other
  `make ()` is its module's `env`. GridWorld's observation is the cell
  `row * 5 + column`, a rank-0 int64, where alpha3 gave int32 `[row; col]`.
  `fehu` needs OCaml 5.5.

New:

- `Fehu.Return` computes λ-returns and V-trace from rows as segmented scans.
  Its functions bootstrap at a cut and read nothing past an episode's end.
- `Fehu.Replay` keeps the last rows of each lane in a ring and draws windows
  of consecutive rows from it, uniformly or by the program's priorities
  through `Nx.inverse_cdf`. A ring and its draws are arrays, so they go
  through `Rune.jit`.
- `Fehu.Pool` steps simulators with effects, such as a C library, as lanes,
  with a lane's bookkeeping and keys. A pool's arrays lie on the host, and one
  domain uses it at a time.
- `Fehu_envs.Pendulum`, Gymnasium's Pendulum-v1, never terminates, so its
  lanes need a limit (Gymnasium's is 200).
- The examples carry the algorithms, from REINFORCE, DQN with prioritised
  replay and PPO to IMPALA and SAC. Each learns from key 0 to the threshold its
  header states, and `dune build @learn` in `packages/fehu` fails when one
  stays below it.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/fehu/doc/index.md)
steps a first lane call by call, and
[the Gymnasium comparison](https://github.com/raven-ml/raven/blob/main/packages/fehu/doc/04-gymnasium-comparison.md)
maps Gymnasium's, Stable-Baselines3's and PureJaxRL's names.

### Brot

Tokenizers for language models, from Hugging Face's `tokenizer.json` files and
tiktoken's rank files.

In alpha3, `brot` gave different ids from Hugging Face's `tokenizers` for the
files of GPT-2, BERT and Llama, and refused those of Llama 3, Qwen, gpt-oss and
T5. For beta1 we tested `brot` against `tokenizers` 0.23.1. On the 12 models of
our parity tests, from GPT-2 to gpt-oss, a `tokenizer.json` now gives the ids,
offsets and decoded text that `tokenizers` gives. `brot` classifies characters
by Unicode 18.0.0, newer than the data `tokenizers` reads, so a character whose
data changed can encode differently.

Code written for alpha3 has to be ported, mostly by renames. `encode`,
`encode_ids`, `encode_batch`, `decode`, `padding`, `truncation`, the `Encoding`
accessors and the constructors `bpe`, `wordpiece`, `word_level` and `unigram`
keep their names and arguments, except `?specials`.

These calls build unchanged, or after the port in the next list, and now behave
differently:

- A large `To_multiple` could silently leave a row unpadded. Brot now raises
  `Invalid_argument` if the padded result exceeds its representation's limit.
- `Post_processor.bert`, `roberta` and `template` reject token IDs outside
  `[0, 2^31)`. Encoders reject a `pad_id` outside that range too. Larger IDs
  could change value in the `int32` buffer of `encode_batch_ids`.
- The encoders match added tokens in the text. With GPT-2's file, `encode_ids`
  of `"Hi<|endoftext|>"` gives `[|17250; 50256|]`, where alpha3 encoded the
  marker as ordinary text. Encode text from a user with
  `~match_special_tokens:false`, which encodes a special token's text like the
  text around it.
- A loaded BPE model keeps the file's `byte_fallback`, `fuse_unk`,
  `ignore_merges` and `dropout`, which alpha3 ignored. Llama's file spells a
  character outside its vocabulary as `<0xNN>` byte tokens, where alpha3 gave
  `<unk>`. `Brot.unigram` takes the cut of highest total score, where alpha3
  took the longest piece at each position.
- `~truncation` leaves room for the post-processor's special tokens. With BERT's
  file and `truncation 5`, `"the quick brown fox jumps"` gives
  `[CLS] the quick brown [SEP]`, where alpha3 gave `[CLS] the quick brown fox`.
  `Encoding.truncate` of an encoding made without `~truncation` cuts as alpha3
  did.
- `Encoding.offsets` are byte spans of the text passed in. With BERT's file,
  `au` in `"Café au lait"` spans `(6, 8)`, where alpha3 gave `(0, 2)`, its place
  in its word.
- `Normalizer.replace` replaces a string, where alpha3 read `~pattern` as a PCRE
  regular expression. `Normalizer.replace_regex` takes one.
  `Normalizer.strip_accents` no longer decomposes, so it keeps a precomposed
  `é`, which `Normalizer.(sequence [ nfd; strip_accents ])` strips.
  `Normalizer.lowercase`, and the lowercasing of `Normalizer.bert`, map
  `"Straße"` to `"straße"`, where alpha3 case-folded it to `"strasse"`.
- `Pre_tokenizer.metaspace ()` and `Decoder.metaspace ()` mark spaces with `▁`
  (U+2581), where alpha3 used `_`. Pass `~replacement:"_"` for alpha3's marker.
- `decode` without a decoder puts a space between two tokens, where alpha3
  joined them with nothing, word-level models aside. `~decoder:Decoder.fuse`
  joins them. `~skip_special_tokens:true` drops only the added tokens marked
  special, and keeps an `unk_token` given to a constructor, which alpha3
  dropped.
- `encode_batch` and `encode_batch_pairs` encode on the calling domain, where
  alpha3 spawned domains for four texts or more. `~exec` spreads a batch over
  the program's domains. The results are the same.
- A pair encoded with `~add_special_tokens:false` keeps its second text, which
  alpha3 dropped. Without a post-processor, the pair's tokens follow the text's
  with type ID 1, where alpha3 raised `Invalid_argument`.
- The trainers count the pretokens of their own `~normalizer` and `~pre`, where
  alpha3 cut every text at spaces. `~pre:Pre_tokenizer.whitespace_split` gives
  alpha3's words. `train_wordpiece` adds no `[UNK]`. Pass it in `~added_tokens`,
  or a word the vocabulary cannot cover raises `Failure`.
- A `tokenizer.json` that alpha3 saved with a byte-level, byte-fallback or
  WordPiece decoder no longer loads. Rename the decoder types `Byte_level`,
  `Byte_fallback` and `Word_piece` to `ByteLevel`, `ByteFallback` and
  `WordPiece` in the file.

The changes most ported code meets:

- `brot` reads and writes no file. `from_file`, `save_pretrained`,
  `from_model_file` and `save_model_files` move to the new `brot.unix` library,
  the last as `Brot_unix.save_model_files ?prefix t ~folder`. `Brot.of_string`
  and `to_string` read and write a `tokenizer.json`'s text, and `from_json` is
  `of_json`.
- `special` is `added_token`, its `token` field `content`, `?specials` is
  `?added_tokens` and `specials` is `added_tokens`. `add_tokens` takes added
  tokens and works on every model, where alpha3 took strings on word-level ones.
- The trainers take a `string Seq.t`: `` `Files paths `` is
  `Brot_unix.lines paths`, whose lines keep their line feed. `train_wordlevel`
  is `train_word_level`. `?show_progress`, and `train_wordpiece`'s
  `?end_of_word_suffix`, are gone.
- `train_unigram` is removed, with no replacement. It kept the most frequent
  whole words. Train a Unigram model with Hugging Face's `tokenizers` and load
  the file it saves.
- `encode_pairs_batch` is `encode_batch_pairs`, and `decode_batch t l` is
  `List.map (Brot.decode t) l`. `export_tiktoken` is removed.
- Stages without arguments are values: `Pre_tokenizer.whitespace`,
  `whitespace_split`, `bert` and `unicode_scripts`, `Decoder.byte_level`,
  `byte_fallback` and `fuse`, and `Normalizer.byte_level`, which drops
  `?add_prefix_space`. `Post_processor.bert ~sep ~cls` drops its `()`.
- `Pre_tokenizer.char_delimiter`, both `metaspace`s and
  `Decoder.strip ?content` take a string where alpha3 took a `char`.
  `Decoder.metaspace ?add_prefix_space` is `?prepend_scheme`. `Decoder.strip`'s
  flags `?left` and `?right` are `?start` and `?stop`, the number of
  occurrences to remove at each end. It strips each token, where alpha3 joined
  the tokens and stripped every occurrence at the ends of the text.
- The `truncation` record has a `stride` field. `Encoding.concat a b` is
  `Encoding.concat [ a; b ]`, and `concat_list`, `token` and `from_tokens` are
  gone.
- `brot` needs re 1.14.0, and uunf and uucp 18.0.0, or later. Its license adds
  Unicode-3.0, for the Unicode data it carries.

New:

- Files with a `Split` on a regular expression (Llama 3, Qwen2.5, DeepSeek-V3,
  gpt-oss, Phi-4, Mistral NeMo) or a `Precompiled` normalizer (T5, ALBERT,
  XLNet) load. `Pre_tokenizer.split_regex` and `Normalizer.replace_regex` raise
  `Invalid_argument` on a lookbehind, a backreference or another construct they
  do not support, and name it.
- `Brot.of_tiktoken` reads a tiktoken rank file, such as cl100k_base's,
  o200k_base's or Whisper's, and gives tiktoken's ids on valid UTF-8.
- `decode_stream`, `decode_step` and `decode_finish` decode ids as a model
  generates them, and give out each piece of text once no later id can change
  it.
- `encode_batch_ids` gives a batch's ids in one `int32` bigarray with each row's
  length. It drops truncation's overflow windows.
- `truncation ~stride` overlaps the windows of `Encoding.overflowing`, and each
  window goes through the post-processor.
- In native code on little-endian machines, encoding runs its hot loops in C.
  Bytecode and big-endian machines run their OCaml versions, which give the same
  ids. `Brot.bpe` needs 63-bit integers and raises `Invalid_argument` under
  js_of_ocaml and wasm_of_ocaml.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/brot/doc/index.md)
starts from a first program, and
[Pretrained tokenizers](https://github.com/raven-ml/raven/blob/main/packages/brot/doc/03-pretrained.md)
loads Hugging Face and tiktoken files.

### Talon

Tables of named, typed columns, queried with typed expressions.

We rewrote `talon` for beta1 around queries. A column is an Arrow array over
nx buffers with a bitmap of its nulls, so every type has one null, distinct
from NaN. A `Query.t` is a plan over a table or a file, built with verbs such
as `filter`, `aggregate` and `join` over typed expressions (`Expr`). A verb
raises one `Invalid_argument` naming every problem before any data is read,
and `Query.run` returns the rows or an `Error.t` naming the file and line, or
the step and row, where the data failed.

Code written for alpha3 has to be ported. Of its calls, only `Talon.pp` builds
unchanged, and it now prints at most a table's first and last five rows.

These ports build and give other results:

- `Query.join ~on right left` and `Query.append rest q` take their first input
  last, to read as `left |> Query.join ~on right`. alpha3's `join df1 df2`,
  ported as `Query.join ~on q1 q2` over their queries, keeps `q2`'s rows, and
  ``concat ~axis:`Rows [ a; b ]``, ported as `Query.append a b`, gives `b`'s
  rows first.
- A null stays null through an expression, and `Query.filter` drops a row where
  its predicate is null. alpha3's `Row.bool` read a null as `false`,
  `Row.string` as `""` and `Row.number` a float null as NaN, so
  `filter_by df Row.(map (bool "ok") ~f:not)` kept the null rows that
  `Query.filter Expr.(not (Col.bool "ok"))` drops. `Expr.coalesce` restores
  alpha3's value.
- NaN comes after every number in talon's order, so
  `Query.filter Expr.(x > float 15.)` keeps the rows where `x` is NaN, which
  alpha3's `fun x -> x > 15.` dropped. Add `&& x <= float infinity`.
- `Expr.std` and `Expr.var` divide by n - 1 and are null over fewer than two
  values, where alpha3's `Agg.std` and `Agg.var` divided by n. Over 1, 2, 3
  and 4, `var` is `1.6667` where alpha3 gave `1.25`. `Kit.describe`'s `std`
  follows.
  Over no value, `mean`, `median` and `quantile` are null where alpha3 gave NaN.
- `Expr.max` of numbers none of which is positive is their greatest, where
  alpha3's `Agg.max` gave `min_float`, about `2.2e-308`.
- `Talon_csv` infers types from the first 16,384 records: `int64` and `float64`
  where alpha3 took `int32` and `float32`, and `bool` only from `true` and
  `false`, so a column of `0` and `1` reads as `int64`. Only an unquoted empty
  field is null, where alpha3 also took `NA`, `N/A`, `null`, `NULL`, `nan` and
  `NaN`. Pass them as `~nulls`. A field that does not read as its column's
  type fails the read with its line and column.
- `Query.sort` is stable and puts nulls last in both directions. alpha3's
  `sort_values` was unstable and, ascending, put nulls first, though its doc
  said last. `Order.nulls_first` puts them first.
- A `Full` join gives an unmatched right row its own key, which alpha3's
  `` `Outer `` left null, and `int32` keys match `int64` ones.
- `Expr.n_unique` and `Kit.value_counts` count null as one value, where
  alpha3's `Agg.nunique` and `value_counts` skipped it.
- `Kit.distinct` compares values, where alpha3's `drop_duplicates` compared
  printed text, so `0.1 +. 0.2` and `0.3` were one row.
- `Talon.to_tensor` raises `Invalid_argument` on a null, where alpha3's `to_nx`
  gave NaN for a float null.

The changes most ported code meets:

- `Row` is `Expr` over column handles: `Row.float64 "x"` is `Col.float "x"`,
  `filter_by` is `Query.filter`, `with_column df "y" dt r` is
  `Query.derive Expr.[ "y" := e ]`, and an OCaml function applies as
  `Expr.(const f $ x)`. alpha3's `Col.float64 a` is `Column.v Type.float64 a`.
- `group_by` and `Agg` are `Query.aggregate ~by:[ "k" ] Expr.[ "m" := mean x ]`,
  with groups in order of first appearance. `~by:[]` reduces the whole table.
- `join df1 df2 ~on:"k" ~how ()` is
  `Query.(of_table df1 |> join ~kind ~on:(Join.keys [ "k" ]) (of_table df2))`.
  `` `Outer `` is `Full`, and `` `Right `` is `Left` with the sides swapped. A
  name on both sides raises, where alpha3 added suffixes.
- `drop_duplicates`, `melt`, `pivot`, `rename_column` and `drop_columns` are
  `Kit.distinct`, `longer`, `wider`, `rename` and `drop`, ``concat ~axis:`Rows``
  is `Query.append`, and `fill_null` is `Expr.coalesce`.
- `Talon_csv.read path` is `Talon_csv.file path`, a source for
  `Query.of_source`. `?na_values` is `?nulls` and `?dtype_spec` is
  `with_type`. `talon` needs OCaml 5.5 and depends on `bytesrw` and `lz`.

New:

- `talon.parquet` reads and writes Parquet files. It reads a file mapped in
  memory and skips the row groups whose statistics show no row passes. It
  refuses encrypted files and the LZO, Brotli and Hadoop LZ4 codecs.
  `talon.arrow` reads and writes Arrow IPC except big-endian data and some
  field types such as unions. `talon.json` reads and writes JSON and NDJSON.
- `Query.run` optimizes the plan: filters move into the sources, each source
  reads only the columns the plan uses, and a `slice` of a `sort` selects its
  first rows. `Source.v` makes a program's own format a source.
- Types for integers of 8 to 64 bits, `float16`, categoricals, `binary`, dates,
  times of day, durations, datetimes, lists, records, tensors and extensions.
- `Expr.over`, `Expr.window` and `Expr.per_list` compute over partitions, the
  rows around each row and lists. `Expr.Str` matches regular expressions in
  RE2 and Perl syntax, and `Expr.Temporal` takes zones read from TZif files.
- Joins on comparisons and periods (`Join.lt`, `Join.inside`,
  `Join.overlaps`), `Semi` and `Anti` joins, and `Kit.join_asof`.
- `Column.of_tensor` and `Column.to_tensor` share memory with nx arrays. A query
  runs under `Rune.grad`, `Rune.jit` and `Rune.vmap`. Under `jit` and `vmap`, a
  step whose size depends on the data, such as a `filter` on a traced column,
  raises.
- `talon.top` prints tables and plans in a toplevel or a notebook.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/talon/doc/index.md)
starts from a first query, and
[the pandas comparison](https://github.com/raven-ml/raven/blob/main/packages/talon/doc/05-pandas-comparison.md)
translates pandas code into talon.

### Quill

- A runner that `quill` keeps under `~/.cache/quill/runners` takes 59 MB where it
  took 194, for a notebook that declares nx and hugin. Each runner is built anew
  once, in a new folder; the folders from before can be deleted.

Notebooks that are Markdown pages.

We rewrote `quill` for beta1 around the notebook file. A notebook is a
Markdown file whose ```` ```ocaml {.run} ```` blocks are cells. `quill run`
stores each cell's outputs under it, in `output` and `error` fences, and its
figures as SVG or PNG files in `NAME.figures/`, so the notebook reads as a
finished page on GitHub and its diff shows what a change did. `quill check`
writes nothing and exits 1 when a run would change the file.

alpha3's terminal notebook (`quill`, `quill FILE`) and web notebook
(`quill serve`) are gone, and so are the web notebook's completion, type hints
and diagnostics. A notebook is edited in any editor, or in the live page of
`quill open`, which replaces `quill serve` and `quill run --watch`.
`quill html` replaces `quill build`, and `quill clean` has no replacement.
Cells still run in order in one OCaml toplevel, and an output still holds the
toplevel's answers, such as `val x : int = 42`, and what the cell printed.

These notebooks and commands run unchanged and now behave differently:

- `quill run nb.md` writes the outputs into `nb.md`. alpha3 printed the
  notebook with its outputs on standard output, and wrote the file only with
  `--inplace`, now gone.
- A notebook written by hand for alpha3, whose cells are ```` ```ocaml ````
  blocks, runs no cell, since an `ocaml` block without `{.run}` is a listing.
  `quill run` prints `quill: nb.md: 0 cells, 0 figures` and exits 0, and
  `quill check` passes. Add `{.run}` to each cell's fence.
- A cell that fails stops `quill run` with exit code 1, and the notebook is
  not written. alpha3 stored the error, ran the cells after it and exited 0. A
  cell meant to fail is `{.run .fails}`, and its error is stored.
- Cells run in the notebook's directory, so `open_in "data.csv"` reads the
  file beside it. alpha3's `quill run` ran them in the directory quill
  started in.
- Cells see only the libraries the first cell declares and what those link.
  alpha3 loaded `nx.c`, `rune`, `kaun`, `hugin`, `talon` and others into
  every notebook, when installed. A cell naming `Nx` in a notebook that
  declares nothing now fails with `Unbound module Nx`. Start the first cell
  with `#require "nx"`.
- Math between bare dollars, `$x$` or `$$x$$`, is an error. Write `` $`x`$ ``
  inline and a ```` ```math ```` fence for a displayed equation. Raw HTML
  other than comments is an error too.

The changes most ported notebooks meet:

- `quill` refuses a notebook that alpha3's quill wrote, with exit code 2, and
  reports each comment starting `<!-- quill:`, `<!-- /quill:` or
  `<!-- out:` as "a marker of quill's beta format". Delete each
  `<!-- quill:cell … -->` line and each block from `<!-- quill:output -->` to `<!-- /quill:output -->`, add
  `{.run}` to each ```` ```ocaml ```` fence, and run `quill run`. This POSIX
  `sed` does so from `old.md` to `nb.md`, and also marks an ```` ```ocaml ````
  line inside another fenced block:

  ````sh
  sed -e '/^<!-- quill:output -->$/,/^<!-- \/quill:output -->$/d' \
      -e '/^<!-- quill:cell /d' \
      -e 's/^```ocaml$/```ocaml {.run}/' old.md > nb.md
  ````

- A `quill.conf` project is now a book: an `index.md` whose lists link its
  chapters. `quill build DIR` is `quill html DIR/index.md -o DIR/build`.
  `quill html` runs no cell and refuses a notebook changed since its last run.
- `--prelude FILE` is gone. Its code goes in the first cell.
- The runner links `LIB.top` for each library `LIB` it links, so a library's
  printers come with it. `nx.top` installs `Nx.pp`, where alpha3 installed
  `Nx.pp_data` itself.
- `quill.markdown`, `quill.top`, `quill.tui`, `quill.server`, `quill.book`,
  `quill.project` and `Quill`'s `Cell`, `Doc`, `Kernel`, `Eval` and `Session`
  are gone.
- `quill` needs OCaml 5.5, where alpha3 needed 5.2, and no longer depends on
  `mosaic`, nor on `bytesrw` and `jsont` outside its tests.

New:

- A notebook that declares libraries runs in a runner that links exactly
  those. `quill` builds the runner with the `dune` on `PATH` and keeps it under
  `$XDG_CACHE_HOME/quill/runners` or `~/.cache/quill/runners`, and rebuilds
  it when an installed library it links gains, loses or changes a `.cmi`, such
  as a module's `.cmi` installed after the library's archive. `--runner EXE`
  names one built elsewhere.
- `quill open FILE` serves a live page on 127.0.0.1. Once the page has run,
  saving the file runs it again from the first changed cell, from a
  checkpoint the runner kept. Restoring the checkpoint leaves a library's
  globals, such as a counter, as they are. `quill open` is not supported on
  Windows.
- `Quill.Input` reads values a reader sets with controls on the live page;
  `quill run` stores what their defaults compute.
- `.hide` leaves a cell's code off pages, `#id` and `caption="…"` make its
  figures one figure, numbered when it has a caption, and `.states` shows them
  one at a time.
- `quill html nb.md` writes one file that loads nothing from the network. A
  book's site numbers chapters, sections, figures and equations.
- An ```` ```html {.island} ```` block after a captioned cell holds HTML and
  JavaScript. A page runs it in a sandboxed frame in place of the cell's
  figure, from the JSON the cell gave `Quill.data`.

The [guide](https://github.com/raven-ml/raven/blob/main/packages/quill/doc/index.md)
starts from a notebook of one cell, and
[Islands](https://github.com/raven-ml/raven/blob/main/packages/quill/doc/islands.md)
covers islands.

## [1.0.0~alpha3] - 2026-03-14

This release reshapes raven's foundations. Every package received API
improvements, several were rewritten, and two new packages — nx-oxcaml and
kaun-board — were built as part of our Outreachy internships.

### Highlights

- **Unified tensor type** — `Nx.t` and `Rune.t` are now the same type.
  Downstream packages no longer need to choose between them or convert at
  boundaries. Rune is now a pure transformation library (grad, vjp, vmap)
  over standard Nx tensors.
- **nx-oxcaml** (new, Outreachy) — Pure-OCaml tensor backend using OxCaml's
  unboxed types and SIMD intrinsics. Performance approaches the C backend —
  in pure OCaml.
- **kaun-board** (new, Outreachy) — TUI dashboard for monitoring training
  runs in the terminal. Live metrics, loss curves, and system stats.
- **quill** — Rewritten from the ground up with two interfaces: a terminal UI
  with syntax highlighting and code completion, and a web frontend via
  `quill serve` with a CodeMirror 6 editor, WebSocket-based execution,
  autocompletion, and diagnostics.
- **brot** — The tokenization library formerly known as saga. Complete rewrite
  with a cleaner API. [1.3-6x faster than HuggingFace Tokenizers](packages/brot/bench/)
  on most benchmarks.
- **nx** — Redesigned backend interface, RNG with effect-based scoping.
  Einsum **8-20x** faster, matmul dispatch at BLAS parity with NumPy.

### Breaking changes

- **nx**: Redesigned backend interface with new `Nx_buffer` type. Removed
  `nx.datasets` library. Moved NN functions to Kaun (use `Kaun.Fn`). Renamed
  `im2col`/`col2im` to `extract_patches`/`combine_patches`. RNG uses
  effect-based implicit scoping instead of explicit key threading. Removed
  in-place mutation operations (`ifill`, `iadd`, `isub`, `imul`, `idiv`,
  `ipow`, `imod`, `imaximum`, `iminimum` and `_s` variants). Removed
  `Symbolic_shape` module; shapes are concrete `int array` throughout.
  Removed `Instrumentation` module.
- **rune**: `Rune.t` no longer exists — use `Nx.t` everywhere. `Rune` no
  longer re-exports tensor operations; use `open Nx` for tensor ops and
  `Rune.grad`, `Rune.vjp`, etc. for autodiff. Remove any `Rune.to_nx` /
  `Rune.of_nx` calls. Removed `enable_debug`, `disable_debug`, `with_debug`;
  use `Rune.debug f x` instead.
- **rune**: Removed JIT/LLVM backend. This will come back in a future
  release with a proper ML compiler.
- **kaun**: Rewritten core modules API, datasets, and HuggingFace integration.
  Removed `kaun-models`.
- **brot**: Renamed from saga. Rewritten API focused on tokenization.

### Nx

- Unify `Nx.t` and `Rune.t` into a single tensor type. A new `nx.effect` library (`Nx_effect`) implements the backend interface with OCaml 5 effects: each operation raises an effect that autodiff/vmap/debug handlers can intercept, falling back to the C backend when unhandled. `Nx.t` is now `Nx_effect.t` everywhere — no more type conversions between Nx and Rune.
- Make transcendental, trigonometric, and hyperbolic operations (`exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `sigmoid`) polymorphic over all numeric types including complex, matching the backend and effect definitions.
- Make `isinf`, `isfinite`, `ceil`, `floor`, `round` polymorphic (non-float dtypes return all-false/all-true or no-op as appropriate).
- Redesign backend interface with more granular operations (e.g. dedicated unary and binary kernels). This improves performance by letting backends optimize individual ops directly, and prepares for the JIT pipeline which will decompose composite operations at the compiler level instead of the frontend.
- Rewrite `Nx_buffer` module with new interface. The backend now returns `Nx_buffer.t` instead of raw bigarrays.
- Add new C kernels for unary, binary, and sort operations, and route new backend ops to C kernels.
- Add scipy-style `correlate`, `convolve`, and sliding window filters.
- Generalize `unfold`/`fold` to arbitrary leading dimensions.
- Remove neural-network functions from Nx (softmax, log_softmax, relu, gelu, silu, sigmoid, tanh). These now live in `Kaun.Fn`.
- Rename `im2col`/`col2im` to `extract_patches`/`combine_patches`.
- Remove `nx.datasets` module. Datasets are now in `kaun.datasets`.
- Simplify `Nx_io` interface. Inline vendor libraries (safetensors, and npy) directly into nx_io.
- Move the `Rng` module from Rune into Nx with effect-based implicit scoping. Random number generation uses `Nx.Rng.run` to scope RNG state instead of explicit key threading.
- Reduce matmul dispatch overhead to reach BLAS parity with NumPy.
- Fix Threefry2x32 to match the Random123 standard.
- Fix `save_image` crash on multi-dimensional genarray.
- Pre-reduce independent axes in einsum to avoid OOM on large contractions.
- Make Nx backends pluggable via Dune virtual libraries. The new `nx.backend` virtual library defines the backend interface, with the C backend (`nx.c`) as the default implementation. Alternative backends (e.g., `nx-oxcaml`) can be swapped in at link time. The `Nx_c` module is renamed to `Nx_backend`.
- Fix `.top` libraries failing to load in utop with "Reference to undefined compilation unit `Parse`".
- Fix OpenMP flag filtering in `discover.ml`: strip `-Xpreprocessor -fopenmp` as a pair on macOS to prevent dangling `-Xpreprocessor` from consuming subsequent flags and causing linker failures. (@Alizter)
- Add missing bool→low-precision cast support (f16/bf16/fp8) in the C backend.
- Add UInt32/UInt64 dtypes, rename complex dtypes to Complex64/Complex128, and drop Complex16/QInt8/QUInt8/Int/NativeInt as tensor element dtypes.
- Remove in-place mutation operations (`ifill`, `iadd`, `isub`, `imul`, `idiv`, `ipow`, `imod`, `imaximum`, `iminimum` and `_s` variants). Use functional operations instead.
- Remove `Symbolic_shape` module; shapes are now concrete `int array` throughout.
- Remove `Instrumentation` module. Nx no longer wraps operations in tracing spans. Debugging tensor operations is handled by Rune's effect-based debug handler.
- Fix critical correctness issue in fancy slicing (`L`) where permutations were ignored if the number of indices matched the dimension size (e.g., `slice [L [1; 0]] x` returned `x` unmodified).
- Rewrite `slice` implementation to use `as_strided` for contiguous operations, reducing overhead to **O(1)** for view-based slices and separating gather operations for better performance.
- Optimize `set_slice` by replacing scalar-loop index calculations with vectorized coordinate arithmetic, significantly improving performance for fancy index assignments.
- Improve `einsum` performance **8–20×** with greedy contraction path optimizer (e.g., MatMul 100×100 f32 207.83 µs → 10.76 µs, **19×**; BatchMatMul 200×200 f32 8.78 ms → 435.39 µs, **20×**)
- Rewrite `diagonal` using flatten + gather approach instead of O(N²) eye matrix masking, reducing memory from O(N²) to O(N)
- Improve error messages for shape operations (`broadcast`, `reshape`, `blit`) with per-dimension detail and element counts.

### nx-oxcaml (new)

New pure-OCaml tensor backend that can be swapped in at link time via Dune virtual libraries. Uses OxCaml's unboxed types for zero-cost tensor element access, SIMD intrinsics for vectorized kernels, and parallel matmul. Performance approaches the native C backend — in pure OCaml. Supports the full Nx operation set: elementwise, reductions, matmul, gather/scatter, sort/argsort, argmax/argmin, unfold/fold, pad, cat, associative scan, and threefry RNG. (@nirnayroy, @tmattio)

### Rune

- Unify tensor types: `Rune.t` is now `Nx.t`. Rune no longer re-exports the Nx frontend — it is a pure transformation library exporting only `grad`, `grads`, `value_and_grad`, `vjp`, `jvp`, `vmap`, `no_grad`, `detach`, and debugging/gradcheck utilities. All tensor creation and manipulation uses `Nx` directly.
- Remove `Tensor` module and `Nx_rune` backend. Effect definitions moved to the new `nx.effect` library shared with Nx.
- Remove `Rune.to_nx` / `Rune.of_nx` (no longer needed — types are identical).
- Remove `Rune.enable_debug`, `Rune.disable_debug`, `Rune.with_debug`. Use `Rune.debug f x` to run a computation with debug logging enabled.
- Remove JIT compilation support from Rune. The `Rune.Jit` module and LLVM/Metal backends have been removed and will be re-introduced later as a standalone package.
- Update to new `Nx_buffer.t` type.
- Propagate new backend operations through effects and autodiff.
- Rewrite `Autodiff` module to fix critical JVP correctness issues, enable higher-order derivatives (nested gradients), and introduce `vjp` as a first-class primitive.
- Fix pointer-based hashing in autodiff, correcting nested JVP handler behavior.
- Add autodiff support for `as_strided`, enabling gradients through slicing and indexing operations
- Add autodiff support for `cummax` and `cummin` cumulative operations
- Add autodiff support for FFT operations
- Add autodiff support for some linear algebra operations: QR decomposition (`qr`), Cholesky decomposition (`cholesky`), and triangular solve (`triangular_solve`).

### Kaun

- Simplify and redesign the core API for better discoverability and composability. Layers, optimizers, and training utilities now follow consistent patterns and compose more naturally.
- Add `Fn` module with `conv1d`, `conv2d`, `max_pool`, `avg_pool` — neural network operations that were previously in Nx now live here with a cleaner, more focused API.
- Redesign datasets and HuggingFace integration with simpler, more composable APIs.
- Remove `kaun-models` library. Pre-built models now live in examples.
- Reinitialize dataset each epoch to avoid iterator exhaustion (#147, @Shocker444, @tmattio)

### kaun-board (new)

TUI dashboard for monitoring training runs in the terminal. Displays live metrics, loss curves, and system stats. Extracted from kaun's console module into a standalone package. (#166, #167, #170, @Arsalaan-Alam)

### Brot

- Rename the library from saga to brot.
- Simplify brot to a tokenization-only library. Remove the sampler, n-gram models, and I/O utilities. The sampler is rewritten with nx tensors and moved to `dev/mimir` as the seed of an experimental inference engine.
- Merge `brot.tokenizers` sub-library into `brot`.
- Remove dependency on Nx.
- Use `Buffer.add_substring` instead of char-by-char loop in whitespace pre-tokenizer.
- Compact BPE symbols in-place after merges, avoiding an intermediate array allocation.
- Replace list cons + reverse with forward `List.init` in BPE `word_to_tokens`.
- Use pre-allocated arrays with `Array.blit` instead of `Array.append` in encoding merge and padding, halving per-field allocations.
- Avoid allocating an unused `words` array in post-processor encoding conversion.
- Reduce WordPiece substring allocations from O(n²) to O(n) per word by building the prefixed candidate string once per position.
- Add `encode_ids` fast path that bypasses `Encoding.t` construction entirely when only token IDs are needed.
- Add ASCII property table for O(1) character classification in pre-tokenizers, replacing O(log n) binary search for `is_alphabetic` (600 ranges), `is_numeric` (230 ranges), and `is_whitespace` (10 ranges). Yields 12-27% speedup on encode benchmarks with ~30% allocation reduction.
- Add inline ASCII fast paths in all pre-tokenizer loops, skipping UTF-8 decoding and using `Buffer.add_char` instead of `String.sub` for single-byte characters. Combined with the property table, yields 20-30% total speedup and 36-55% allocation reduction vs baseline.
- Parallelize batch encoding with OCaml 5 domains.
- Optimize BPE merge loop with open-addressing hash, flat arrays, and shift-based heap.
- Add trie-based WordPiece lookup and normalizer fast path.
- Remove dependency on `str` library.
- Generate unicode data offline, removing runtime dependency on `uucp`.
- Remove unused `Grapheme` module. Grapheme cluster segmentation is not needed for tokenization.
- Remove `uutf` dependency in favour of OCaml `Stdlib` unicode support.

### Fehu

- Simplify and redesign the core API. Environments and training utilities now follow consistent functional patterns that are easier to use and compose.
- Remove `fehu.algorithms` — fehu now only depends on rune, and users bring their own algorithms. Examples provided for well-known RL algorithms like DQN and REINFORCE.

### Sowilo

- Cleaner public API — internal implementation split into focused submodules while the public surface stays small.
- Faster grayscale conversion, edge detection, and gaussian blur.

### Quill

Rewritten from the ground up. Terminal UI with syntax highlighting, code completion, and a compact single-line footer. Web frontend via `quill serve` with a CodeMirror 6 editor, WebSocket-based execution, autocompletion, and diagnostics. Markdown notebook format shared across both interfaces.

Interactive REPL: `quill` with no file argument launches a toplevel with syntax highlighting, tab completion, persistent history, smart phrase-aware submission, and piped mode.

### Hugin

Rewritten from the ground up with a declarative, composable API. Plots are
built by combining inert mark descriptions (`line`, `point`, `bar`, `hist`,
`heatmap`, `contour`, `errorbar`, etc.) with `layers`, decorating them
(`title`, `xlabel`, `legend`, etc.), and laying them out (`grid`, `hstack`,
`vstack`). A compilation pass resolves data to a Scene IR that separate
backends render.

- New declarative specification API replacing the imperative figure/axes/artist
  architecture. Marks compose with `layers`, decorations chain functionally,
  and grid layouts nest arbitrarily.
- **ucairo** — Minimal Cairo FFI bindings (36 C stubs) replacing the `cairo2`
  opam dependency.
- Dual-backend rendering: Cairo (PNG, PDF, interactive SDL window) and SVG from
  a shared Scene IR.
- OKLCH perceptual color space with `Color.oklch`, `Color.hex`, named CSS
  colors, and alpha support.
- Curated colormaps (`Cmap.viridis`, `plasma`, `inferno`, `magma`, `cividis`,
  `turbo`, `coolwarm`, `spectral`).
- Theme system with `light`, `dark`, and `minimal` presets.
- Linear, log, and symlog axis scaling with automatic tick generation.
- Legend placement with configurable location and multi-column layout.
- Interactive `show` with SDL window resizing, Escape/Q to close.
- Rewritten examples and documentation.

### Talon

- Remove `jsont`, `bytesrw`, and `csv` dependencies from Talon. CSV support is now built-in via the `talon.csv` sub-library with a minimal RFC 4180 parser.
- Remove `talon.json` sub-library.

## [1.0.0~alpha2] - 2025-11-03

We're excited to announce the release of Raven 1.0.0~alpha2! Less than a month after alpha1, this release notably includes contributions from Outreachy applicants in preparation for the upcoming _two_ internships.

Some highlights from this release include:

- NumPy-compatible text I/O with `Nx_io.{save,load}_text`
- Lots of new functions in Nx/Rune, including neural-net ones `dropout`, `log_softmax`, `batch_norm`, `layer_norm`, and activation functions like `celu` and `celu`, and generic ones like `conjugate`, `index_put`, and more.
- Addition of `.top` libraries for `nx`, `rune`, and `hugin` that auto-install pretty-printers in the OCaml toplevel. You can run e.g. `#require "nx.top"`.
- Addition of a visualization API in Fehu via the new `fehu.visualize` library, supporting video recording.
- Redesign of Kaun core datastructure and checkpointing subsystem for complete snapshotting.
- Many, many bug fixes and correctness improvements.

We've also made numerous performance improvements across the board:

- Nx elementwise ops: 5–50× faster (e.g., Add 50×50 f32 88.81 µs → 1.83 µs, **48×**; Mul 100×100 f32 78.51 µs → 2.41 µs, **33×**).
- Nx conv2d: **4–5×** faster on common shapes; up to **115×** on heavy f64 batched cases (e.g., B16 C64→128 16×16 K3 f64 1.61 s → 13.96 ms).
- Rune autodiff: **1.2–3.7×** faster on core grads (e.g., MatMulGrad Medium 34.04 ms → 11.91 ms, **2.86×**; Large 190.19 ms → 50.97 ms, **3.73×**).
- Talon dataframes: big wins in joins and group-bys (Join 805.35 ms → 26.10 ms, **31×**; Group-by 170.80 ms → 19.03 ms, **9×**; Filter 9.93 ms → 3.39 ms, **3×**).
- Brot tokenizers: realistic workloads **4–17%** faster (e.g., WordPiece encode single 136.05 µs → 115.92 µs, **1.17×**; BPE batch_32 24.52 ms → 22.27 ms, **1.10×**)

We're closing 8 user-reported issues or feature requests and are totalling 30 community contributions from 8 unique contributors.

### Nx

- Fix einsum output axis ordering for free axes (e.g., `i,jk->jki`, `ij,klj->kli`) by correcting final transpose permutation and intermediate left-axis reordering.
- Add `Nx_io.Cache_dir` module with consolidated cache directory utilities respecting `RAVEN_CACHE_ROOT`, `XDG_CACHE_HOME`, and `HOME` fallback, replacing project-specific cache logic across the whole raven ecosystem (#134, @Arsalaan-Alam)
- Add `Nx_io.save_txt` / `Nx_io.load_txt` with NumPy-compatible formatting, comments, and dtype support (#120, @six-shot)
- Optimize `multi_dot` for matrix chains, reducing intermediate allocations and improving performance
- Add public `index_put` function for indexed updates
- Clarify `reshape` documentation to match its view-only semantics
- Provide `nx.top`, `rune.top`, and `hugin.top` libraries that auto-install pretty printers in the OCaml toplevel and update Quill to load them
- Add `ifill` for explicit in-place fills and make `fill` return a copied tensor
- Speed up contiguous elementwise ops via vectorized loops
- Fast-path contiguous single-axis reductions to avoid iterator fallback
- Speed up float reductions with contiguous multi-axis fast paths
- Fast-path padding-free `unfold` to lower conv2d overhead
- Move neural-network operations (softmax, log_softmax, relu, gelu, silu, sigmoid, tanh) from Kaun to Nx
- Add public `conjugate` function for complex number conjugation (#125, @Arsalaan-Alam)
- Fix complex vdot to conjugate first tensor before multiplication, ensuring correct mathematical behavior (#123, @Arsalaan-Alam)
- Update comparison and conditional operations to use boolean tensors (#115, @nirnayroy)
- Add support for rcond parameter and underdetermined systems to `lstsq` (#102, @Shocker444)
- Fix `matrix_rank`/`pinv` Hermitian fast paths to use eigen-decomposition and match NumPy for complex inputs (#96, @six-shot, @tmattio)
- Optimize matmul BLAS dispatch for strided tensors, improving matrix multiplication performance
- Fix slow builds reported since alpha1 (#88, @tmattio)
- Fix macOS ARM crash when loading extended bigarray kinds
- Add float16 and bfloat16 support to safetensors I/O, including precise conversions that preserve denormals/NaNs (#84, @six-shot, @tmattio)
- Refined `View` internals for leaner contiguity checks and stride handling, cutting redundant materialization on hot paths
- Merge `Lazy_view` into the core `View` API so movement ops operate on a single composed view
- Documented the reworked `View` interface
- Documented the `Symbolic_shape` interface
- Added Accelerate framework flag when compiling on macOS, fixing issues in some environments (#129, @nirnayroy)

### Hugin

- Fix random `SIGBUS`/bus errors on macOS when closing `Hugin.show` windows by
  destroying SDL windows with the correct pointer in the finalizer.
- Let `Hugin.show` windows close cleanly via the window button or `Esc`/`q`, avoiding frozen macOS REPL sessions

### Rune

- `Rune.jit`'s Numerics table states `Nx.log_softmax`'s bound,
  `(β + |d| + (2L + 2) ln n + 2E + 1) u + u|r|`, as it does `Nx.softmax`'s.
- Add `Rune.no_grad` and `Rune.detach` to mirror JAX stop-gradient semantics
- Improve gradient performance slightly by replace the reverse-mode tape's linear PhysicalTbl with an identity hash table
- Fix `Rune.Rng.shuffle` flattening outputs for multi-dimensional tensors; the
  shuffle now gathers along axis 0 and keeps shapes intact
- Replace `Rune.Rng.truncated_normal` clipping with rejection sampling so
  samples stay inside the requested interval without boundary spikes
- Add support for categorical sampling with `Rune.Rng.categorical` (#89, @nirnayroy)
- Allow plain `llvm-config` in discovery, fixing build in some platforms (#71, @stepbrobd)

### Kaun

- Added Similarity and Polysemy analysis to the BERT example (#137, @nirnayroy)
- Support attention masks via the new `Kaun.Attention` module
- Support loading sharded Hugging Face safetensors
- Fix BERT and GPT‑2 model loading
- API simplification: removed type parameters from public types; `Ptree` now supports mixed‑dtype trees via packed tensors with typed getters.
- Checkpointing overhaul: versioned `Train_state` with schema tagging, explicit `Checkpoint.{Snapshot,Artifact,Manifest,Repository}` (retention, tags, metadata), and simple save/load helpers for snapshots and params.
- Overhaul dataset combinators: derive tensor specs from Rune dtype, fix sampling/window bugs, validate weighted sampling, and respect `drop_remainder`
- Make dataset `prefetch` truly asynchronous with background domains and allow reusing an external Domainslib pool via `parallel_map ~pool`
- Use `Dataset.iter` for epoch batches to reduce overhead
- Update BERT and GPT-2 tokenizer cache to use `Nx.Cache` for consistent cache directory resolution (#134, @Arsalaan-Alam)
- Honor text dataset encodings via incremental Uutf decoding (#122, @Satarupa22-SD).
- Preserve empty sequential modules when unflattening so indices stay aligned for checkpoint round-tripping
- Prevent `Training.fit`/`evaluate` from consuming entire datasets eagerly and fail fast when a dataset yields no batches, avoiding hangs and division-by-zero crashes
- Allow metric history to tolerate metrics that appear or disappear between epochs so dynamic metric sets no longer raise during training
- Make `Optimizer.clip_by_global_norm` robust to zero gradients and empty parameter trees to avoid NaNs during training
- Split CSV loader into `from_csv` and `from_csv_with_labels` to retain labels when requested (#114, @Satarupa22-SD)
- Implement AUC-ROC and AUC-PR in Kaun metrics and simplify their signatures (#124, #131, @Shocker444)
- Add mean absolute percentage error, explained variance, R² (with optional adjustment), KL-divergence, and top-k accuracy to Kaun metrics
- Add NDCG, MAP, and MRR ranking metrics to Kaun metrics
- Add BLEU, ROUGE, and METEOR metrics to Kaun for pre-tokenized sequences, removing tokenizer dependencies
- Add SSIM, IoU, and Dice metrics for vision workloads in Kaun

### Talon

- Remove automatic sentinel-based null detection for numeric columns; explicit masks (via [_opt] constructors) now define missing data semantics
- Replace join nested loops with hashed join indices, cutting lookup from O(n·m) to near O(n)
- Reuse a shared Nx-based column reindexer so filter/sample paths avoid repeated array copies
- Fix `fillna` to honor column null masks and replacements, restoring expected nullable semantics
- Preserve null masks when reindexing during joins so sentinel values remain valid data
- Handle numeric index columns in `pivot`, preventing distinct keys from collapsing into a single bucket
- Respect null masks when serializing numeric columns to JSON, emitting JSON `null` instead of sentinel values
- Detect big integers as int64 in Talon CSV loader (#121, @Arsalaan-Alam)
- Allow forcing column types in Talon JSON loader (#104, @nirnayroy)
- Add documentation to compare Talon and Pandas (#154, Satarupa22-SD)

### Saga

- Remove legacy `Normalizers.nmt` and `Normalizers.precompiled` constructors (and their JSON serializers) so the public surface only advertises supported normalizers
- Tighten template processor JSON parsing: require integer type ids, drop the legacy special-token list format, and ensure multi-id special tokens round-trip with the new record fields
- Make tokenizer JSON loading tolerant of HuggingFace quirks (missing `model.type`, string-encoded merges), restoring compatibility with upstream `tokenizer.json` files
- Cache byte-level encode/decode lookup tables to avoid rebuilding them during tokenization, trimming avoidable allocations
- Skip BPE dropout sampling when dropout is disabled, removing redundant RNG work on common hot paths
- Fix Unigram tokenization so longest matches are emitted without aborting the sequence when a vocab hit occurs
- Recompute pad token ids when the pad special string changes, preventing padding with stale ids
- Fix Unigram `token_to_id`/`id_to_token` vocabulary lookups (#117, @RidwanAdebosin)
- Optimize `Pre_tokenizers.whitespace` to reduce allocations and improve tokenization performance
- Simplify tokenizers interface

### Sowilo

- Add `resize` (nearest & bilinear) that works for 2D, batched, and NHWC tensors
- Update grayscale conversion and RGB/BGR channel swaps to run entirely on Rune ops, keeping batched inputs compatible with JIT backends
- Make `median_blur` compute the true median so salt-and-pepper noise is removed as expected
- Fix `erode`/`dilate` so custom structuring elements (e.g. cross vs. square) and batched tensors produce the correct morphology result

### Fehu

- Added snapshot-based save/load for DQN and REINFORCE agents (#127, @RidwanAdebosin, @tmattio)
- Added typed `Render` payloads with enforced `render_mode` selection in `Env.create`, auto human-mode rendering, and vectorized `Env.render` accessors so environments consistently expose frames for downstream tooling
- Introduced the `Fehu_visualize` library with ffmpeg/gif/W&B sinks, overlay combinators, rollout/evaluation recorders, and video wrappers for single and vectorized environments, providing a cohesive visualization stack for Fehu
- Added a `Fehu.Policy` helper module (random/deterministic/greedy) and sink `with_*` guards so visualization sinks handle directory creation and cleanup automatically
- Added `Buffer.Replay.sample_tensors` to streamline batched training loops and exploration handling
- Reworked `Fehu_algorithms.Dqn` around `init`/`step`/`train` primitives with functional state, warmup control, and snapshotting helpers
- Rebuilt `Fehu_algorithms.Reinforce` on the same `init`/`step`/`train` interface with optional baselines, tensor-based rollouts, snapshot save/load, and updated tests/examples/docs using the new workflow
- Upgraded the GridWorld environment to return ANSI and RGB-array frames using the new render types, and updated the DQN example to optionally record pre- and post-training rollouts via `FEHU_DQN_RECORD_DIR` using `Fehu_visualize` sinks
- Reworked space sampling to return `(value, next_rng)` and split keys internally, fixing correlated draws in Box/Multi-discrete/Tuple/Dict/Sequence/Text samplers while adding `Space.boundary_values` for deterministic compatibility checks
- Extended vectorized environments to reuse space boundary probes and now store structured `final_observation` payloads in `Info`, improving downstream consumption
- Added `Buffer.Replay.add_many` and `Buffer.Replay.sample_arrays`, preserved backing storage on `clear`, and exposed struct-of-arrays batches for vectorised learners
- Tightened `Env.create` diagnostics with contextual error messages and an optional `~validate_transition` hook for custom invariants
- Enriched `Wrapper` utilities with `map_info`, Box `clip_action`/`clip_observation`, and time-limit info reporting elapsed steps
- Upgraded `Info` values to carry int/float/bool arrays with stable JSON round-tripping (handling NaN/∞) and sorted metadata serialization for deterministic diffs
- Improved training helpers: Welford-based normalization with optional unbiased variance, documented `done = terminated || truncated`, and returned `nan` when explained variance is undefined
- Treat time-limit truncations as terminals when computing rollout advantages and expose the `truncated` flag in buffer steps
- Require callers of `Training.compute_gae` to pass final bootstrapping values and ensure `Training.evaluate` feeds the current observation to policies
- Allow `Space.Sequence.create` to omit `max_length`, keeping sequences unbounded above while preserving validation and sampling semantics
- Validate vectorized environments by round-tripping sample actions/observations across every instance, preventing incompatible spaces from slipping through
- Finish clipped value loss support in Fehu.Training (#119, @nirnayroy)

### Nx-datasets

- Migrate to `Nx.Cache` for cache directory resolution, enabling consistent behavior. (#133, @Arsalaan-Alam)
- Fix cache directory resolution to respect `RAVEN_CACHE_ROOT` (or fall back to `XDG_CACHE_HOME`/`HOME`), allowing custom cache locations. (#128, @Arsalaan-Alam)
- Switch CIFAR-10 loader to the binary archive so parsing succeeds again
- Add a CIFAR-10 example
- Standardize dataset examples on `Logs`
- Use `Logs` for dataset loader logging (#95, @Satarupa22-SD)

## [1.0.0~alpha1] - 2025-10-02

This release expands the Raven ecosystem with three new libraries (Talon, Saga, Fehu) and significant enhancements to existing ones. `alpha1` focuses on breadth—adding foundational capabilities across data processing, NLP, and reinforcement learning—while continuing to iterate on core infrastructure.

### New Libraries

#### Talon - DataFrame Processing
We've added Talon, a new DataFrame library inspired by pandas and polars:
- Columnar data structures that support mixed types (integers, floats, strings, etc.) within a single table (aka heterogeneous datasets)
- Operations: filter rows, group by columns, join tables, compute aggregates
- Load and save data in CSV and JSON formats
- Seamless conversion to/from Nx arrays for numerical operations

#### Saga - NLP & Text Processing
Saga is a new text processing library for building language models. It provides:
- Tokenizers: Byte-pair encoding (BPE), WordPiece subword tokenization, and character-level splitting
- Text generation: Control output with temperature scaling, top-k filtering, nucleus (top-p) sampling, and custom sampling strategies
- Language models: Train and generate text with statistical n-gram models (bigrams, trigrams, etc.)
- I/O: Read large text files line-by-line and batch-process corpora

#### Fehu - Reinforcement Learning
Fehu brings reinforcement learning to Raven, with an API inspired by Gymnasium and Stable-Baselines3:
- Standard RL environment interface (reset, step, render) with example environments like Random Walk and CartPole
- Environment wrappers to modify observations, rewards, or episode termination conditions
- Vectorized environments to collect experience from multiple parallel rollouts
- Training utilities: Generalized advantage estimation (GAE), trajectory collection and management
- RL algorithms: Policy gradient method (REINFORCE), deep Q-learning (DQN) with replay buffer
- Use Kaun neural networks as function approximators for policies and value functions

### Major Enhancements

#### Nx - Array Computing
We've significantly expanded Nx's following early user feedback from alpha0:
- Complete linear algebra suite: LAPACK-backed operations matching NumPy including singular value decomposition (SVD), QR factorization, Cholesky decomposition, eigenvalue/eigenvector computation, matrix inverse, and solving linear systems
- FFT operations: Fast Fourier transforms (FFT/IFFT) for frequency domain analysis and signal processing
- Advanced operations: Einstein summation notation (`einsum`) for complex tensor operations, extract/construct diagonal matrices (`diag`), cumulative sums and products along axes
- Extended dtypes: Machine learning-focused types including bfloat16 (brain floating point), complex16, and float8 for reduced-precision training
- Symbolic shapes: Internal infrastructure for symbolic shape inference to enable dynamic shapes in future releases (not yet exposed in public API)
- Lazy views: Array views only copy and reorder memory when stride patterns require it, avoiding unnecessary allocations

#### Rune - Autodiff & JIT
We've continued iterating on Rune's autodiff capabilities, and made progress on upcoming features:
- Forward-mode AD: Compute Jacobian-vector products (`jvp`) for forward-mode automatic differentiation, complementing existing reverse-mode
- JIT: Ongoing development of LLVM-based just-in-time compilation for Rune computations (currently in prototype stage)
- vmap: Experimental support for vectorized mapping to automatically batch operations (work-in-progress, not yet stable)
- LLVM backend: Added compilation backend with support for LLVM versions 19, 20, and 21
- Metal backend: Continued work on GPU acceleration for macOS using Metal compute shaders

#### Kaun - Deep Learning
We've expanded Kaun with high-level APIs for deep learning. These APIs are inspired by popular Python frameworks like TensorFlow, PyTorch, and Flax, and should feel familiar to users building models in Python:
- High-level training: Keras-style `fit()` function to train models with automatic batching, gradient computation, and parameter updates
- Training state: Encapsulated training state (TrainState) holding parameters, optimizer state, and step count; automatic history tracking of loss and metrics
- Checkpoints: Save and load model weights to disk for model persistence and transfer learning
- Metrics: Automatic metric computation during training including accuracy, precision, recall, F1 score, mean absolute error (MAE), and mean squared error (MSE)
- Data pipeline: Composable dataset operations (map, filter, batch, shuffle, cache) inspired by TensorFlow's `tf.data` for building input pipelines
- Model zoo: Reference implementations of classic and modern architectures (LeNet5 for basic CNNs, BERT for masked language modeling, GPT2 for autoregressive generation) including reusable transformer components
- Ecosystem integration: Load HuggingFace model architectures (`kaun.huggingface`), access common datasets like MNIST and CIFAR-10 (`kaun.datasets`), and use standardized model definitions (`kaun.models`)

### Contributors

Thanks to everyone who contributed to this release:

- @adamchol (Adam Cholewi) - Implemented the initial `associative_scan` native backend operation for cumulative operations
- @akshay-gulab (Akshay Gulabrao)
- @dhruvmakwana (Dhruv Makwana) - Implemented `einsum` for Einstein summation notation
- @gabyfle (Gabriel Santamaria) - Built PocketFFT bindings that replaced our custom FFT kernels
- @lukstafi (Lukasz Stafiniak) - Major contributions to Fehu and FunOCaml workshop on training Sokoban agents
- @nickbetteridge
- @sidkshatriya (Sidharth Kshatriya)

## [1.0.0~alpha0] - 2025-07-05

### Initial Alpha Release

We're excited to release the zeroth alpha of Raven, an OCaml machine learning ecosystem bringing modern scientific computing to OCaml.

### Added

#### Core Libraries

- **Nx** - N-dimensional array library with NumPy-like API
  - Multi-dimensional tensors with support for several data types.
  - Zero-copy operations: slicing, reshaping, broadcasting
  - Element-wise and linear algebra operations
  - Swappable backends: Native OCaml, C, Metal
  - I/O support for images (PNG, JPEG) and NumPy files (.npy, .npz)

- **Hugin** - Publication-quality plotting library
  - 2D plots: line, scatter, bar, histogram, step, error bars, fill-between
  - 3D plots: line3d, scatter3d
  - Image visualization: imshow, matshow
  - Contour plots with customizable levels
  - Text annotations and legends

- **Quill** - Interactive notebook environment
  - Markdown-based notebooks with live formatting
  - OCaml code execution with persistent session state
  - Integrated data visualization via Hugin
  - Web server mode for browser-based editing

#### ML/AI Components

- **Rune** - Automatic differentiation and JIT compilation framework
  - Reverse-mode automatic differentiation
  - Functional API for pure computations
  - Basic JIT infrastructure (in development)

- **Kaun** - Deep learning framework (experimental)
  - Flax-inspired functional API
  - Basic neural network components
  - Example implementations for XOR and MNIST

- **Sowilo** - Computer vision library
  - Image manipulation: flip, crop, color conversions
  - Filtering: gaussian_blur, median_blur
  - Morphological operations and edge detection

#### Supporting Libraries

- **Nx-datasets** - Common ML datasets (MNIST, Iris, California Housing)
- **Nx-text** - Text processing and tokenization utilities

### Known Issues

This is an alpha release with several limitations:
- Quill editor has UI bugs being addressed
- APIs may change significantly before stable release

### Contributors

Initial development by the Raven team. Special thanks to all early testers and contributors.

@axrwl
@gabyfle
@hesterjeng
@ghennequin
@blueavee

And to our early sponsors:

@daemonfire300
@gabyfle
@sabine

[1.0.0~alpha0]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha0
[1.0.0~alpha1]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha1
[1.0.0~alpha2]: https://github.com/raven-ocaml/raven/releases/tag/v1.0.0~alpha2
