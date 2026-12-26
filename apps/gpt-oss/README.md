# gpt-oss

OpenAI's gpt-oss on raven. Each block pairs grouped-query attention, with
sinks and YaRN positions, with a mixture of experts. The weights load from
the HuggingFace checkpoint as stored, experts packed as MXFP4. The chat goes
through the harmony format. The decode step runs compiled over the devices
`--devices` names, the host by default, expert-parallel over several, or
eagerly on the host with `--eager`.

On an NVIDIA RTX 5000 Ada, raven decodes gpt-oss-20b at 126 tokens a second,
against vLLM's 122, and at 169 packed as llama.cpp packs it (175 through
NV), against llama.cpp's 169; it prefills 512 tokens at 12,160 a second.
[PERFORMANCE.md](PERFORMANCE.md) has every number and how to reproduce it.

```bash
dune exec apps/gpt-oss/bin/main.exe -- --prompt "What is the capital of France?"
echo '{"id": "a", "prompt": "What is the capital of France?"}' |
  dune exec apps/gpt-oss/bin/serve.exe -- --rows 4
dune exec apps/gpt-oss/bin/main.exe -- --repo openai/gpt-oss-20b \
  --revision 6cee5e81ee83917806bbde320786a8fb61efebee --devices CUDA \
  --prompt "What is the capital of France?" --show-analysis
```

The default checkpoint, `tiny-random/gpt-oss-mxfp4`, is 14 MB of random
weights: it runs every path and says nothing. gpt-oss-20b is 13.8 GB.

| File | |
|---|---|
| `lib/gpt_oss.mli` | the model: configuration, parameters, forward passes, loading |
| `lib/moe.mli` | the experts: routing, the clamped SwiGLU, the routed products |
| `lib/layer_loop.mli` | the model compiled one block program at a time |
| `lib/harmony.mli` | the chat format: rendering a conversation, parsing the reply |
| `lib/serving.mli` | many requests decoded together through `Kaun_engine` |
| `bin/main.ml` | the chat |
| `bin/serve.ml` | a server of JSON lines over standard input and output |

## Without Python

The chat is one executable that links only the C library.

| | Install |
|---|---|
| raven | 32 MB, plus NVRTC (134 MB) to compile kernels not yet cached |
| llama.cpp b12541 | 1.15 GB |
| vLLM 0.34.0 | 9.32 GB |
| transformers 5.23.0 | 5.74 GB |

Install is what runs gpt-oss-20b on the GPU, without the NVIDIA driver and
the weights: raven's `main.exe`, stripped, and CUDA's NVRTC, which raven
loads only to compile a kernel that is not in tolk's cache; llama.cpp's CUDA
release archive, with its cuBLAS; a fresh uv environment with `bench/`'s pins
for vLLM and transformers, with torch's CUDA libraries and Python 3.12.
Through NV, raven loads no libcuda, except inside NVRTC when it compiles a
kernel. Measured on 2026-11-19 on an RTX 5000 Ada (driver 615.71.09, CUDA
13.4, Debian 13), with raven at 72377cdbe1.

## Tests

`dune build @apps/gpt-oss/runtest` runs the tests, offline. `test_parity`,
`test_harmony` and `test_stream` compare with transformers and
openai-harmony on the small checkpoints and trimmed tokenizer in
`test/checkpoints`, from fixtures recorded there; the scripts in `test/gen`
write both, with `uv run`.

`test_stream` also compares gpt-oss-20b, block by block, when its weights are
in raven's cache at the revision the fixture records. `runtest` uses a cache
of its own, so it skips that case. To fetch the weights and run it, with
about 17 GB of memory:

```bash
r=6cee5e81ee83917806bbde320786a8fb61efebee
d=~/.cache/raven/huggingface/openai-gpt-oss-20b/$r && mkdir -p $d
for f in config.json model.safetensors.index.json model-0000{0,1,2}-of-00002.safetensors; do
  curl -L -o $d/$f https://huggingface.co/openai/gpt-oss-20b/resolve/$r/$f; done
dune build apps/gpt-oss/test/
cd apps/gpt-oss/test && ../../../_build/default/apps/gpt-oss/test/test_stream.exe
```

## Benchmarks

```bash
dune build --profile release @apps/gpt-oss/bench/bench
```

times gpt-oss-20b over its weights in raven's cache, fetched as above, on the
first CUDA, NV or AMD GPU that opens, after compiling every kernel into tolk's
cache (`--warm`). Rows are seconds per call. Without the weights it prints
`gpt_oss: gpt-oss-20b's weights are not in raven's cache, nothing to measure`,
without such a GPU `gpt_oss: no CUDA, NV, AMD, nothing to measure`, and the
alias passes with no row.

| Row | What it times |
|---|---|
| `decode/512` | one decode step at position 512, its token read back |
| `prefill/512` | a prompt of 512 tokens |
| `…-q8_0` | the same with the attention projections and head packed as Q8_0, as llama.cpp's GGUF file stores them |
| `first-token/12` | a new process from its start to its first token after 12, over a warm kernel cache, and `first-token-cold/12` over an empty one |

`llama_cpp.sh`, `vllm_offline.py` and `hf_transformers.py` in `bench/` run the
same rows with llama.cpp, vLLM and transformers, each pinned, and print them
alike: [PERFORMANCE.md](PERFORMANCE.md) compares them.
`bench/gpt_oss.thumper` and `bench/gpt_oss_first.thumper` hold the baselines.

`bench/serve_bench.ml` serves hundreds of requests at once through the loop
`bin/serve.ml` runs, `Serving.serve`, and reports tokens a second, the time between tokens
and to the first token, and checks a few requests against their decode
alone. It needs the weights and a GPU, so no alias runs it; its header says
how.
