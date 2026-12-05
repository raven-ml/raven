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
  reads it with `nx.io`; the command line in `bin/`.
- `unikernel/` is a job for Unikraft on QEMU, checked by its console
  against the same `main.ml` built for the host. Its `unikraft` context
  builds from an opam switch with `--pkg=disabled`: with `dune.lock`, dune
  ignores the toolchain without an error. brot's dependencies for it are
  built by `fetch.sh` in `_vendor/`, a dune root of its own that raven's
  workspace ignores, and the checkpoint it embeds is downloaded by
  `fetch.sh` into `_model/`, outside git.
- sentence-transformers 6.3.0 over transformers 5.26.0, on the CPU, is the
  oracle for what the model computes. `test/gen/tiny.py` writes the tiny
  model and the embeddings the tests compare with. `test/check/released.py`
  compares the command with it on the released weights, outside runtest.

## Decisions

- A text that holds a special token's text, such as `[MASK]`, gets that
  token, as sentence-transformers' tokenizer call gives it.
