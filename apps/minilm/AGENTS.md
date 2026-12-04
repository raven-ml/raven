# minilm

Sentence embeddings by sentence-transformers' all-MiniLM-L6-v2 and search
over them. `apps/AGENTS.md`'s rules hold; these are the app's own.

## Boundaries

- `lib/`, the library `minilm`, is portable: it depends on nx,
  kaun, brot and jsont only, takes its checkpoint, configuration and
  tokenizer as values, reads no file, uses no `unix` of its own and no
  `rune`, and computes eagerly. A program without a file system or a
  compiler embeds with it.
- Files and downloads live in `lib/hub/`, the library
  `minilm_hub`, which fetches the checkpoint with `kaun.hf` and
  reads it with `nx.io`; the command line in `bin/`. `minilm` is
  the command, on the host, the reference the unikernel is checked against.
- `unikernel/` is a one-shot job for Unikraft on QEMU. It builds only in
  the `unikraft` context of its own workspace,
  `unikernel/dune-workspace.unikraft`, from an opam switch holding
  ocaml-unikraft, with `--pkg=disabled`: with `dune.lock` present dune
  builds with the locked compiler and ignores the toolchain, without an
  error. `embed.c`'s switch, `main.ml`'s `files` and the `expected.ml`
  rule's dependencies list the embedded files in one order.
- sentence-transformers 6.3.0 over transformers 5.26.0, on the CPU, is the
  oracle for what the model computes. `test/gen/tiny.py` writes the tiny
  model and the embeddings the tests compare with. `test/check/released.py`
  compares the command with it on the released weights, outside runtest.

## Decisions

- A text that holds a special token's text, such as `[MASK]`, gets that
  token, as sentence-transformers' tokenizer call gives it.
