# Performance

How Raven compares with the fastest stacks we know, on the workloads the road
to 1.0 is judged by. Each section names its machine, the versions compared
and the commit measured, and the benchmark code is in the repository.

## The goal post

Beta 1's goal post, JIT compilation on GPU, is met. The next goal post on the
road to 1.0 is gpt-oss-20b, jit-compiled, at least as fast as
tinygrad, JAX, llama.cpp and vLLM on NVIDIA, through CUDA and through
NVIDIA's kernel driver directly ("NV"), and on AMD. We are not there yet.

Each cell compares decoding one token at position 512 and prefilling 512
tokens, in tokens a second, with Raven storing the attention projections and
the head as the baseline does: Q8_0 against llama.cpp, bfloat16 against vLLM.
On NVIDIA the baselines run through CUDA.

| As fast as | NVIDIA, CUDA | NVIDIA, NV | AMD |
| --- | --- | --- | --- |
| llama.cpp | level on decode, 168.9 against 168.9, within their ranges; ahead on prefill, 11,790 against 9,710 | ahead on decode, 174.8 against 168.9; ahead on prefill, 11,620 against 9,710 | behind on decode, 12.7 against 10.38 ms a token |
| tinygrad | blocked: tinygrad has no gpt-oss implementation to run | blocked: tinygrad has no gpt-oss implementation to run | blocked: tinygrad needs Resizable BAR on this machine |
| JAX | blocked: no MXFP4 path, and bfloat16 does not fit in 32 GB | blocked: no MXFP4 path, and bfloat16 does not fit in 32 GB | not measured |
| vLLM | ahead on decode, 126.1 against 122.2; ahead on prefill, 12,160 against 12,020 | ahead on decode, 131.6 against 122.2; ahead on prefill, 12,230 against 12,020 | not measured |

The NVIDIA columns are from 2026-11-23, below. The AMD column is from
2026-11-08, on a Radeon AI PRO R9700 (machine "nonnormal", gfx1201) at
502431b668, against llama.cpp b12048 through Vulkan, and has not been
measured since.

### gpt-oss-20b on an NVIDIA RTX 5000 Ada

Machine "fudge", Raven at 76fdde9051 with llama.cpp b12541 and vLLM 0.34.0 on
2026-11-23, first tokens on 2026-11-20 at 69f14bbeee, vLLM's on 2026-11-19.
Tokens a second for one sequence, the median of three rounds. Every prefill
is timed back to back, a call after the one before, with the board at its
power limit. First token is a new process's, from its start to its first
token, loading the weights. Every
system keeps the experts as MXFP4.
[gpt-oss's performance](../apps/gpt-oss/PERFORMANCE.md) gives each number's
range, how each system was run, memory and the other systems, and how to
reproduce them.

| | Attention, head | Decode | Prefill, 512 tokens | First token |
| --- | --- | --- | --- | --- |
| Raven, CUDA | bfloat16 | 126.1 | 12,160 | 1.78 s |
| Raven, CUDA | Q8_0 | 168.9 | 11,790 | not measured |
| Raven, NV | bfloat16 | 131.6 | 12,230 | 1.52 s |
| Raven, NV | Q8_0 | 174.8 | 11,620 | not measured |
| llama.cpp, CUDA | Q8_0 | 168.9 | 9,710 | 1.73 s |
| vLLM | bfloat16 | 122.2 | 12,020 | 19.7 s |

Installed, Raven's chat is 32 MB, plus NVRTC (134 MB) to compile kernels it
has not cached; llama.cpp is 1.15 GB and vLLM 9.32 GB, measured on 2026-11-19
at 72377cdbe1 ([gpt-oss without Python](../apps/gpt-oss/README.md#without-python)).

## The GPU runtime: rig

Medians of release builds, 2026-10-11, from
[rig's comparison](../packages/rig/bench/compare/README.md). On NVIDIA, an RTX
5000 Ada, rig and tinygrad each run through their own driver and through
CUDA, in that order. On AMD, a Radeon AI PRO R9700, PyTorch is the only
framework run. Kernels are precompiled: compiling them at run time loads
NVRTC on NVIDIA or comgr on AMD.

| Measurement | rig: own driver / CUDA | PyTorch | JAX | tinygrad: own driver / CUDA |
| --- | --- | --- | --- | --- |
| Install size, NVIDIA | 7.6 / 115 MiB | 5,458 MiB | 5,774 MiB | 461 / 496 MiB |
| Install size, AMD | 7.6 MiB | 15,045 MiB | | |
| Time to first result, NVIDIA | 70 / 134 ms | 720 ms | 538 ms | 336 / 279 ms |
| Time to first result, AMD | 53 ms | 1,106 ms | | |
| Time per launch, NVIDIA | 2.1 / 3.2 µs | 7.7 µs | 28.9 µs | 511 / 447 µs |
| Time per launch, AMD | 4.9 µs | 8.1 µs | | |
| Loading a 256 MiB file, NVIDIA | 46.0 / 49.3 ms | 32.9 ms | 169.4 ms | 62.0 / 99.9 ms |
| Loading a 256 MiB file, AMD | 38.9 ms | 215.9 ms | | |

## Tokenization: brot

OpenWebText, one thread, 2026-11-03 on fudge (shared machine), from
[brot's benchmarks](../packages/brot/bench/README.md). The reference is
gigatoken, except for BERT-base, which gigatoken refuses: there it is HF
tokenizers.

| Pipeline | brot | Reference |
| --- | --- | --- |
| GPT-2 | 474.4 MB/s | 816.6 MB/s (gigatoken) |
| LLaMA | 190.1 MB/s | 71.4 MB/s (gigatoken) |
| Mistral | 203.5 MB/s | 145.4 MB/s (gigatoken) |
| BERT-base | 62.7 MB/s | 2.7 MB/s (HF tokenizers) |

## Streaming training data

A GPT-2 124M training step fed from a token file, against the same step on
a batch that stays on the device. Machine "fudge", one RTX 5000 Ada through
CUDA, the example of the commit "Stream a brot-tokenized corpus in the
GPT-2 example", 2026-12-04, with other jobs on the machine: load average
2.1 to 3.5 over one minute, 2.9 to 3.4 over five, on 14 cores. A run trains
300 steps of 4 windows of 64 tokens from the pretrained weights, at fp32
with plain SGD, on the repository's Markdown files (4.0 MB, 1.31 M tokens
once brot tokenizes them). A streamed step reads its 4 windows of 65 int32
tokens, 1,040 bytes, from the token file, which the page cache held. Five
runs of each loop, alternated; the tables give the median run and the
range.

The streamed loop submits step s, reads and places step s + 1's windows,
then reads step s's loss. The control (`--loss-first`) reads step s's loss
before step s + 1's windows, so the GPU has no work while the host reads
them.

The evidence is the device's idle time. With `--profile`, rig's CUDA driver
times each submission's work with CUDA events, converted to the host's
clock within about 5 µs, and the run prints how long the GPU ran no work
from the start of step 6's work to the end of step 300's, per step.

| Loop | GPU idle a step | Range |
| --- | --- | --- |
| Batch on the device (`--resident`) | 0.680 ms | 0.670–0.751 |
| Streamed | 0.722 ms | 0.690–0.786 |
| Streamed, loss first (`--loss-first`) | 1.073 ms | 1.057–1.162 |

Against the resident run of its triple, the streamed loop's GPU idled
between 0.03 ms less and 0.09 ms more a step, and the loss-first loop's
0.31 to 0.49 ms more: about the time the host takes to read and place the
windows.

Wall time, from the submit of step 6 to the read of step 300's loss,
without `--profile`:

| Loop | Step | Range | Against resident |
| --- | --- | --- | --- |
| Batch on the device (`--resident`) | 20.56 ms | 20.26–20.63 | 1 |
| Streamed | 20.56 ms | 20.23–20.57 | 1.000 |
| Streamed, loss first (`--loss-first`) | 20.83 ms | 20.72–20.98 | 1.013 |

```sh
git ls-files '*.md' | xargs cat > corpus.txt
dune build packages/kaun/examples/04-gpt2/train.exe
_build/default/packages/kaun/examples/04-gpt2/train.exe \
  --device CUDA:0 --corpus corpus.txt --steps 300 \
  [--resident | --loss-first] [--profile]
```

## Dataframes: talon

Against the faster of DuckDB 1.5.6 and Polars 1.44.2, at 9b82c5b57a, under
load. Talon uses 3–10× the CPU. See
[talon's query benchmarks](../packages/talon/bench/queries/README.md).

| Workload | talon |
| --- | --- |
| Decision support, SF1 | 6.6× slower (geomean) |
| H2O group-by, 10⁷ rows | 2.1× slower |
| H2O joins | 2.0× slower |
