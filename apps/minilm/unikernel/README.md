# minilm unikernel

A one-shot job for Unikraft on QEMU: the checkpoint, configuration,
tokenizer and corpus are embedded in the image at build time, the query
comes from the kernel command line, and the job reports its status to
QEMU. Today it checks the embedded bytes; the model does not run yet
(below).

| File | |
|---|---|
| `main.ml` | the job |
| `embed.c` | the embedded files, as bigarrays over the image's memory, without a copy |
| `uk_exit.c` | the status, written to QEMU's `isa-debug-exit` port |
| `startup.c` | `main`, which starts OCaml |
| `gen/expected.ml` | the embedded files' lengths and checksums, computed on the host |
| `dune-workspace.unikraft` | raven's workspace with a `unikraft` context |
| `check.sh` | boots an image and checks its status |

## Build

On x86-64 Linux, in an opam switch of OCaml 5.5 holding ocaml-unikraft's
cross compiler for QEMU (Unikraft's build needs flex and bison):

```bash
opam install ocaml-unikraft-x86_64 ocaml-unikraft-default-x86_64 \
  ocaml-unikraft-backend-qemu-x86_64
dune build --pkg=disabled \
  --workspace apps/minilm/unikernel/dune-workspace.unikraft \
  ./_build/unikraft/apps/minilm/unikernel/main.exe
```

from the repository's root. `--pkg=disabled` makes dune take the compiler
and the toolchain from the switch: with `dune.lock` present it would build
both contexts with the locked compiler and ignore the toolchain, without
an error. The build needs its own tree, or no running dune, since the
workspace differs from raven's.

## Run

```bash
apps/minilm/unikernel/check.sh _build/unikraft/apps/minilm/unikernel/main.exe \
  "A man is eating pasta."
```

boots the image with `qemu-system-x86_64` under TCG, on any host, and
passes only when QEMU stops with status 33: the job writes 0x10 to port
`0xf4` once its checks pass, and QEMU stops with `(code << 1) | 1`. A
failed check gives 3, an escaped exception 5. QEMU's own status says
nothing about the job: 0 when the guest stops without writing, as when
nx.cpu refuses a CPU without AVX2, and 1 when QEMU fails, as on a missing
image or a bad flag. TCG needs `-cpu max` for nx.cpu's floor.

The query is the kernel command line's first argument: Unikraft splits
the line at spaces outside double quotes, so a query of several words is
quoted, as `check.sh` does. Arguments before a `--` go to Unikraft's own
parameters.

An image embedding 100 MiB boots with `-m 144M` and fails with `-m 128M`
(OCaml cannot reserve its minor heaps).

The embedded bytes are writable. Unikraft's QEMU backend is built without
paging and maps the whole image read-write, so a write through a bigarray,
an nx array or a rig buffer over them changes them for the rest of the
run, without an error.

## Missing

- A safetensors loader that takes bytes: nx.io's loaders take paths.
- brot's dependencies (jsont, bytesrw, re, uucp, uunf) compiled for the
  `unikraft` context. opam installs them for the host compiler, and the
  `unikraft` context finds those and fails to link. Built from their
  sources in the workspace, brot loads the embedded tokenizer and encodes
  as on the host.
- The released checkpoint at build time: the job embeds the tiny test
  checkpoint in `../test/tiny`.
