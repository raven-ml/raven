# minilm unikernel

The minilm job for Unikraft on QEMU: it prints every line of a corpus,
ranked by the cosine similarity of its embedding with a query's. The
checkpoint, the randomly initialised one of minilm's tests, its
configuration, the tokenizer and the corpus are embedded in the image, and
the query comes from the kernel command line.

Build on x86-64 Linux, from the repository's root, in an opam switch of
OCaml 5.5 holding `ocaml-unikraft-x86_64`, `ocaml-unikraft-default-x86_64`
and `ocaml-unikraft-backend-qemu-x86_64` (Unikraft's build needs flex and
bison):

```bash
apps/minilm/unikernel/fetch.sh
dune build --pkg=disabled \
  --workspace apps/minilm/unikernel/dune-workspace.unikraft \
  ./_build/unikraft/apps/minilm/unikernel/main.exe
```

`fetch.sh` builds brot's dependencies for Unikraft in `_vendor/`, since
opam builds them for the host compiler only, from the sources the
checkout's `dune.lock` names.

Build in a tree of its own: the workspace's `unikernel` profile rebuilds
the `_build/default` a raven build in the same tree shares.

Check the image on any host with QEMU against the job built there for
the host, in the same workspace (in the switch, with `--pkg=disabled`):

```bash
dune build --workspace apps/minilm/unikernel/dune-workspace.unikraft \
  ./_build/default/apps/minilm/unikernel/main.exe
apps/minilm/unikernel/check.sh IMAGE \
  _build/default/apps/minilm/unikernel/main.exe "A man is eating pasta."
```

where `IMAGE` is the build's `_build/unikraft/apps/minilm/unikernel/main.exe`.
