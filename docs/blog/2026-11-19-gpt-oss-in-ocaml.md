# gpt-oss-20b in OCaml, level with vLLM

raven runs OpenAI's open-weight mixture of experts on one workstation GPU at 123 tokens a second, as fast as vLLM, in under 15 GB, and prints its first token two seconds after the process starts.

```console
$ main.exe --repo openai/gpt-oss-20b --devices CUDA --prompt "What is the capital of France?" --show-analysis
The user asks: "What is the capital of France?" The answer: Paris. Provide concise answer.
The capital of France is **Paris**.
prefill of 63 tokens: 0.07 s; 40 tokens, 115.2 a second
```

| | raven | vLLM |
|---|--:|--:|
| Decode, tokens a second | **123** | 122 |
| To the first token, seconds | **2.0** | 19.7 |
| Device memory, GB | **14.4** | 32.4 |
| Lines of OCaml, no kernel written by hand | **463** | |

gpt-oss-20b is OpenAI's open-weight model for a single machine: 21 billion parameters, of which a mixture of experts activates 3.6 billion for each token. The experts ship in MXFP4, four bits a weight, so the model fits on one workstation GPU. Running it fast has meant one of two stacks: llama.cpp, a C++ engine with CUDA kernels written for each operation, or vLLM, a Python serving system on PyTorch.

raven runs it from an OCaml program, at the same speed.

## Decoding as fast as vLLM

On an NVIDIA RTX 5000 Ada, raven decodes **123 tokens a second**, against vLLM's 122. With the attention weights packed as llama.cpp packs them, it reaches 163, within 3% of llama.cpp's 169, and level with it when raven drives the card through NVIDIA's kernel driver directly, without CUDA.

![Bar charts of tokens a second: decoding with the weights as stored, raven 123, vLLM 122, transformers 35.8; with attention packed as Q8_0, raven through CUDA 163, raven through NV 169, llama.cpp 169; prefill of a 512-token prompt, raven 12,140, vLLM 12,820, llama.cpp 9,620, transformers 5,480.](../assets/gpt-oss-decode.svg "gpt-oss-20b on an NVIDIA RTX 5000 Ada, batch 1, greedy; the median of three rounds.")

Packing is one argument at load time. `Gpt_oss.of_hf ~pack:Q8_0` quantizes the attention projections and the head with `Nx_quant.quantize_q8_0` as the checkpoint loads, and the experts stay in MXFP4, as the checkpoint stores them. There is no conversion step and no second file.

## Ready in two seconds

A new raven process loads the 13.8 GB checkpoint and prints its first token in **2.0 seconds**; llama.cpp takes 2.1. vLLM needs 19.7 seconds once its compilation cache is warm, and 110 the first time on a machine. raven compiles its own kernels too, and caches them: an empty cache adds 1.9 seconds, once.

It also stays small. Decoding takes **14.4 GB** of the card's memory, the CUDA context included, where vLLM reserves 32.4 GB, 90% of the card, by default.

## An ordinary program

None of this is a separate engine. The model is **463 lines of OCaml** over arrays, written the way the paper draws it, and Rune.jit compiles each block into kernels for the card it runs on. The kernels come from tolk, raven's compiler, a port of tinygrad to OCaml. Nobody wrote a kernel for gpt-oss.

The implementations that run gpt-oss fast get there with kernels written for its formats: llama.cpp's CUDA, and in vLLM, Marlin's kernels for the MXFP4 experts and Triton's for attention, in a forward pass torch.compile compiles and CUDA graphs replay. raven matches them with the model's code alone.

[apps/gpt-oss/lib/gpt_oss.ml](../../apps/gpt-oss/lib/gpt_oss.ml)

```slot
excerpt apps/gpt-oss/lib/gpt_oss.ml block
```

A whole transformer block. The only line about devices is `close`, which sums partial results when the experts are split across GPUs: the same code runs eagerly on a laptop's CPU, compiled on one GPU, or split by expert across several.

It gives the same answers as the reference. On three prompts at float32, raven picks the same experts as transformers for every token in every block, and the same next token at every position.

## The tokenizer is OCaml too

Text reaches the model through [brot](../../packages/brot/README.md), raven's tokenizer. It reads the tokenizer.json that Hugging Face publishes, gives the same ids as Hugging Face's tokenizers on gpt-oss's o200k vocabulary and eleven others, and decodes one token at a time, so the chat prints each word as the model writes it, in the harmony format's channels.

Instead of running the pre-tokenizer's regular expression, brot recognises the o200k, cl100k and GPT-2 patterns and walks the bytes with a scanner written for each, fused with the merges that follow. On OpenWebText, on one core, it tokenizes faster than gigatoken, a Rust tokenizer built for throughput, on two of four vocabularies, **8.4 times faster** than OpenAI's tiktoken on gpt-oss's o200k, and **23 times faster** than Hugging Face's on BERT's.

![Bar charts of megabytes of text a second on one thread: o200k, brot 228, gigatoken 404, tiktoken 27.2; LLaMA, brot 190, gigatoken 71.4; Mistral, brot 204, gigatoken 145; GPT-2, brot 474, gigatoken 817; BERT-base, brot 62.7, Hugging Face tokenizers 2.7.](../assets/gpt-oss-tokenizers.svg "OpenWebText, 100 MB, the same ids from each. gigatoken refuses WordPiece, so BERT-base runs against Hugging Face’s tokenizers; tiktoken runs o200k_base’s encode_ordinary_batch on one thread.")

## One executable, down to the driver

vLLM is a Python program on PyTorch. To run gpt-oss-20b it installs 9.32 GB, most of it PyTorch and NVIDIA's libraries, at versions that must agree with each other and with the driver. All of it has to be installed wherever the model runs. Hugging Face's transformers installs 5.74 GB, and llama.cpp, a C++ program, 1.15 GB with NVIDIA's cuBLAS.

raven's gpt-oss is one OCaml executable: 32 MB, stripped, linking only the C library. It loads NVRTC, 134 MB, only to compile a kernel that isn't in tolk's cache. Under it is [rig](../../packages/rig/README.md), raven's GPU runtime, which does the work of NVIDIA's closed libcuda and of AMD's runtime itself, in OCaml and C, and talks to the kernel driver directly. Through NVIDIA's kernel driver, without CUDA, gpt-oss loads no libcuda, except inside NVRTC when it compiles a kernel, and decodes at **128 tokens a second**, 4% faster than through CUDA. On Linux, rig opens an AMD GPU with no kernel driver at all.

![Bar charts of what each stack installs. vLLM, 9.32 GB: Python 3.12 0.1 GB, PyTorch 2.14 1.1 GB, CUDA 13’s libraries 4.4 GB, vLLM 0.34 0.5 GB, 165 other Python packages 3.2 GB, and NVIDIA’s libcuda with the driver. raven, 166 MB: main.exe 32 MB, NVRTC 134 MB, only for kernels not yet cached, and NVIDIA’s libcuda, optional.](../assets/gpt-oss-install.svg "What runs gpt-oss-20b on the GPU, the driver and the 13.8 GB of weights aside. raven needs no libcuda: without it, rig drives the card through NVIDIA’s kernel driver itself, and it uses libcuda only where it is installed. raven’s main.exe, stripped, and CUDA’s NVRTC; vLLM 0.34.0 in a fresh uv environment with its bench pins, torch’s CUDA libraries and Python 3.12. RTX 5000 Ada, 19 November 2026.")

## What's next

gpt-oss-20b is a goal post on [our road to 1.0](../roadmap.md): the model, jit-compiled, at least as fast as llama.cpp, vLLM, tinygrad and JAX on NVIDIA, through CUDA and through NVIDIA's kernel driver, and on AMD. Decoding level with vLLM and llama.cpp is the first stretch of it. The rest is still ahead: prefill is 5% behind vLLM, and 31% slower through NVIDIA's kernel driver than through CUDA; llama.cpp decodes 3% faster through CUDA; and the AMD card is not measured yet.

It is also a stepping stone to the goal post after it: serving open-weight models behind an OpenAI-compatible API, from one static binary with nothing to install beyond the GPU's kernel driver, at 90% or better of vLLM's throughput. The executable here is the start of that binary. Ahead-of-time compilation will embed its kernels, which removes NVRTC, its last dependency; an inference engine will add the batching that serving needs, which this post doesn't measure; and the models grow to Llama 3.1 70B and the DeepSeek-V4 family.

## Try it

```sh
dune exec apps/gpt-oss/bin/main.exe -- --repo openai/gpt-oss-20b \
  --devices CUDA --prompt "What is the capital of France?"
```

It downloads the 13.8 GB checkpoint on the first run, and without `--devices` runs on the CPU.

## Thanks

Thank you to [Ahrefs](https://ahrefs.com), whose sponsorship supports the development of Raven. Work like this, a compiler, a GPU runtime and a tokenizer brought level with the fastest stacks there are, takes long stretches of focused time, and their backing is what makes it possible.

## How we measured

On 19 November 2026, on an Intel Core Ultra 5 235 with an NVIDIA RTX 5000 Ada (32 GB), driver 615.71.09, CUDA 13.4. raven at 3c1daa79d5, llama.cpp b12541, vLLM 0.34.0 and transformers 5.23.0, all on openai/gpt-oss-20b at 6cee5e81, every one keeping the experts in MXFP4. Each figure is the median of three rounds, run in a different order each time. [Every number, the scripts, and how to reproduce them](../../apps/gpt-oss/PERFORMANCE.md).
