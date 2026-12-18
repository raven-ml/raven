# kaun benchmarks

| Path | Role | Gated? |
|---|---|---|
| `bench_kaun.ml` → `bench_kaun.exe` | **Gate.** Train-step and layer microbenchmarks, macro and micro F1 over 512 classes, the Llama example's compiled LoRA training step on a small model, and `Kaun_engine`'s host work for 64 rows of gpt-oss-20b's stores (a decode call, a 2,000-token join, a plan that suspends), with a committed baseline; run with `dune build @bench`. | yes (`kaun.thumper`) |
| `decode/bench_decode.ml` → `bench_decode.exe` | **Gate.** The jitted decode step of a GPT-2 124M shaped decoder built from kaun layers (one token through consumed key-value caches, token read back on the host) at two cache lengths, and at one position across three table widths over one pool, and at one of them with the table's cells set through `Kaun_engine.apply`, so a change to cached attention is measured against a committed step time, and quantised products at gpt-oss-20b's shapes on the host and each GPU, with MXFP4 products of many tokens by one matrix, past a GPU's L2. Zero weights, no download. Run `bench_decode.exe --warm` once to compile the cases into tolk's disk cache; `dune build @bench` does. gpt-oss-20b's own step is its app's suite, `apps/gpt-oss/bench`. | yes (`decode/kaun_decode.thumper`) |
| `load/run.sh` → `bench_load.exe` | **Measurement.** Loading and importing the cached Llama 3.2 1B checkpoint, as stored and at float32, alone and followed by one compiled forward pass on the CPU device and on Metal: wall time to the end of each phase and the process's peak memory, one process per configuration. Needs the 2.5 GB download and, for half of it, Metal, so it is run by hand; see [load/README.md](load/README.md). | no |
| `compare/` | **Comparison.** The same model trained end to end in PyTorch, Raven and tinygrad from one shared fixture: cold start, warm start, steady step time and peak memory, with timings withheld from any run whose losses disagree. Run on demand; see [compare/README.md](compare/README.md). | no |

The comparison lives here because kaun is the top of the training stack: its
Raven models are written against kaun, vega and rune exactly as a user would
write them, so its numbers cover every package underneath.
