# qwen4

Qwen4-35B-A3B's text model on raven. Each token carries four copies of its
residual stream, which gated residuals read into each block and add each
block's output back to. A layer pairs a mixer, Gated DeltaNet in three
layers of four and attention over indexer-selected tokens in the fourth,
with a mixture of 256 experts, 8 a token, and a shared expert. The weights
load from the HuggingFace checkpoint as stored, or from a GGUF file that
llama.cpp's converter wrote, its quantized arrays held packed.

Status: the text model is in progress. This version computes every layer and
the logits, eagerly or compiled a layer at a time, from a prompt in one call
or in several, over lanes of different lengths, and decodes greedily from a
prompt of token ids:

```
dune exec apps/qwen4/bin/main.exe -- --model DIR --ids 124,5,50 --count 8
```

`--model` is a checkpoint's directory or a Hub repository of its safetensors.
`--gguf FILE` reads a GGUF file instead, local or, with `--model REPO`, of a
Hub repository, and computes at float32:

```
dune exec apps/qwen4/bin/main.exe -- --model ggml-org/Qwen4-35B-A3B-GGUF \
  --gguf Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --devices cuda --ids 760,6511
```

`--devices cuda` compiles for the GPU. Chat and sampling are to come.

| File | |
|---|---|
| `lib/config.mli` | the hyperparameters, read from `config.json` or a GGUF file |
| `lib/residual.mli` | the gated residual around each block |
| `lib/delta_net.mli` | Gated DeltaNet and its state |
| `lib/sparse_attention.mli` | attention over the tokens an indexer selects, and its state |
| `lib/experts.mli` | the routed and shared experts |
| `lib/ngram.mli` | the rows of the n-gram table each token reads |
| `lib/ple.mli` | the n-gram layer |
| `lib/qwen4.mli` | the model's parameters, its layers and its logits |
| `lib/load.mli` | loading a checkpoint's safetensors or a GGUF file |
| `lib/layer_loop.mli` | the model compiled a layer at a time over an engine's calls |
| `bin/main.ml` | greedy decoding from the command line |

The tests compare the layers with values `test/gen/reference.py` recorded
from transformers on the small random checkpoints under
`test/checkpoints`, within a tolerance each fixture states, and the GGUF
files llama.cpp's converter wrote of two of them with the checkpoints.
