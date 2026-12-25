# Installation

## Prerequisites

Raven requires **OCaml 5.5** or later and **opam**.

If you don't have opam installed, follow the [official instructions](https://opam.ocaml.org/doc/Install.html). Then create a switch:

```bash
opam switch create raven 5.5.0
eval $(opam env)
```

## Supported platforms

| Tier | Platforms | What it means |
|---|---|---|
| 1 | Linux on x86_64 and arm64, with glibc; macOS on arm64; Windows on x86_64, with the mingw-w64 OCaml | Every release passes its tests here. A bug blocks the release. |
| 2 | Other 64-bit little-endian systems: Linux with musl, FreeBSD, Linux on ppc64le and riscv64 | Raven builds and passes its tests here. Bugs are fixed, but they don't hold back a release. |
| Unsupported | Big-endian and 32-bit systems | Raven's file formats and kernels assume little-endian bytes, and its arrays and devices address memory beyond what a 32-bit `int` holds. |

On a tier 2 processor other than x86_64 or arm64, except riscv64 under Linux,
rig can't load code compiled for the CPU, so `Rune.jit` evaluates its function
eagerly there: results are the same, at eager speed. Run Raven's tests there
with dune's `--release`: in the `dev` profile a test also fails where a function
it compiles is evaluated.

GPU backends are tier 1 on the hardware they target: Metal on Apple
silicon, CUDA on NVIDIA GPUs of compute capability 8.9, and AMD GPUs of
RDNA4. Other GPUs of a supported vendor compute through `Rune.jit`.

## Installing from opam

Install the entire ecosystem:

```bash
opam install raven
```

Or install individual libraries:

```bash
opam install nx          # just arrays
opam install rune        # arrays + autodiff
opam install kaun        # arrays + neural networks (add rune and vega to train)
opam install brot        # tokenization
opam install talon       # dataframes
```

## Building from source

Building from source needs dune 3.22 or later.

```bash
git clone https://github.com/raven-ml/raven
cd raven
dune pkg lock && dune build
```

To build a specific library:

```bash
dune build packages/nx            # just nx
dune build packages/kaun          # kaun + its dependencies
```

## System dependencies

Raven builds and installs with no system dependencies beyond OCaml.

Compiling kernels at run time, with `Rune.jit`, needs no compiler on an x86-64 CPU: Raven writes their machine code itself. Elsewhere it uses the platform's compiler: `clang` on an arm64 or riscv64 CPU, NVRTC (from the CUDA toolkit) on NVIDIA, and comgr (from ROCm) on AMD; macOS includes Metal's. Kernels already in the on-disk cache need none of them, and eager code on the host needs nothing. With `GPU_RENDERERS=NVIDIA` in the environment, NVIDIA GPUs of compute capability 8.0, 8.6, 8.7 and 8.9 need no compiler: Raven writes their machine code itself.

On an x86-64 CPU below the level x86-64-v3, which has AVX2, FMA and BMI2, `Rune.jit` compiles nothing and runs functions with nx's eager kernels, unless `MACHINE_CODE=0` in the environment has Clang compile them. Raven's tests there take `--release` too.

On an arm64 or riscv64 CPU, and on x86-64 with `MACHINE_CODE=0` in the environment, `Rune.jit` runs the `clang` on `PATH`, or the program the `CC` environment variable names, which must be Clang 16 or later, or Apple's Clang 15 or later: an older one compiles some selections between a value and a zero into the zero of the wrong sign. Without one, the call that compiles raises `Tolk.Renderer.Compiler.Compile_error` naming the failure; an older Clang is named as one. Ubuntu 22.04 and Debian 12 install an older Clang as `clang`: on Debian 12, install its `clang-16` package; on Ubuntu 22.04, which has none, install `clang-16` from [apt.llvm.org](https://apt.llvm.org). Then set `CC=clang-16`. No opam package of Raven depends on Clang. Where no Clang compiles, the tests that need it skip, on arm64 and riscv64 all that compile for the CPU, each with the reason `Tolk_engine.compiles` gives.

## Using Raven in your project

Add libraries to your `dune-project`:

```dune
(lang dune 3.0)
(package
 (name my_project)
 (depends
  ocaml
  dune
  nx
  rune))
```

And your `dune` file:

```dune
(executable
 (name main)
 (libraries nx rune))
```

## Verify your installation

Create a file `main.ml`:

```ocaml
let () =
  let x = Nx.linspace Nx.float32 0. 1. 5 in
  Nx.print x
```

Build and run:

```bash
dune exec ./main.exe
```

You should see five evenly-spaced values printed.

## Using Raven in a toplevel

In the `ocaml` toplevel, findlib loads a library with its dependencies, and
`nx.top` makes the toplevel print arrays:

```ocaml
#use "topfind";;
#require "rune";;
#require "nx.top";;
```

Inside a dune project, `#use_output "dune ocaml top";;` loads the project's
libraries instead, and arrays print only if the project depends on `nx.top`.
Load the libraries one way or the other, never both: the second load fails
with `rig is already loaded in this process`, and the toplevel must then be
restarted.

## Editor setup

For the best development experience, use an editor with OCaml LSP support:

- **VS Code**: Install the [OCaml Platform extension](https://marketplace.visualstudio.com/items?itemName=ocamllabs.ocaml-platform)
- **Emacs**: Use [ocaml-eglot](https://github.com/tarides/ocaml-eglot)
- **Vim/Neovim**: Use [ocaml-lsp](https://github.com/ocaml/ocaml-lsp) with your LSP client

## Troubleshooting

**Opam switch issues**: Run `eval $(opam env)` after creating or switching opam switches.

**Build failures**: Check your OCaml version with `ocaml --version`. Raven requires 5.5.0 or later.

**Getting help**: Report issues at [github.com/raven-ml/raven/issues](https://github.com/raven-ml/raven/issues).
