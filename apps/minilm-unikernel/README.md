# minilm-unikernel

Text embeddings and semantic search on raven, by sentence-transformers'
all-MiniLM-L6-v2 (Apache-2.0): a BERT encoder of 6 layers, WordPiece
tokens, the mean of the token vectors, normalised to 384 floats of norm 1.
Texts of similar meaning get embeddings of high cosine similarity, and a
search ranks a corpus by it. The library is portable, for a unikernel; the
command here runs it on the host, the reference the unikernel is checked
against.

```bash
dune exec -- minilm-unikernel embed "A man is eating food."
```

prints the text's embedding on one line, 384 floats separated by spaces.

```bash
dune exec -- minilm-unikernel search --corpus corpus.txt -k 3 "A man is eating pasta."
```

prints the three lines of `corpus.txt` closest in meaning, each after its
score:

```
0.7035	A man is eating food.
0.5272	A man is eating a piece of bread.
0.1889	A man is riding a horse.
```

The first run fetches the checkpoint from the Hugging Face Hub, at a fixed
commit, into raven's cache (`kaun.hf`); later runs read it there.

| File | |
|---|---|
| `lib/model.mli` | a model from a checkpoint's entries, its configuration and its tokenizer; embeddings of texts |
| `lib/index.mli` | exhaustive search of vectors by cosine similarity |
| `lib/hub/minilm_unikernel_hub.mli` | all-MiniLM-L6-v2's files from the Hub, read into a model |
| `bin/main.ml` | the command |

The library reads no file and computes eagerly, so it runs where there is
no file system and no compiler. It takes the checkpoint's entries, its
`config.json` and its `tokenizer.json` as values; `lib/hub/` reads them.

## Tests and bench

`dune build @apps/minilm-unikernel/runtest` compares the model with
sentence-transformers 6.3.0 on a tiny random model of the same
architecture that `test/gen/tiny.py` writes, and holds the index to
exhaustive scoring. `test/check/released.py` compares the command with
sentence-transformers on the released weights; it needs them, so it runs
outside runtest. `dune build @apps/minilm-unikernel/bench/bench` times an
embedding of one sentence; its fudge baseline is not recorded yet.
