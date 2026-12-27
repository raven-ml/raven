# Whisper's performance

On an NVIDIA RTX 5000 Ada at float32, raven transcribes speech faster than
openai-whisper, faster-whisper and transformers with each model: 424 times
real time with tiny, 131 with small and 89 with large-v3-turbo, against
faster-whisper's 339, 107 and 73 and openai-whisper's 202, 63 and 71.

## Transcribing on the GPU

Times real time: seconds of speech transcribed per second, the median of
three rounds and their range. Each system transcribes the first minute of a
LibriSpeech chapter, model loaded, in English, greedy with Whisper's fallback
to higher temperatures, timestamps on.

| | Precision | tiny | small | large-v3-turbo |
|---|---|---|---|---|
| raven | float32 | 424 (409–428) | 131 (131–131) | 89 (89–89) |
| openai-whisper | float32 | 202 (198–203) | 63 (58–68) | 71 (71–71) |
| faster-whisper | float32 | 339 (309–341) | 107 (102–108) | 73 (72–73) |
| transformers | float32 | 147 (140–147) | 57 (55–57) | 47 (26–47) |
| openai-whisper | float16 | 178 (175–178) | 60 (60–61) | 92 (92–92) |
| faster-whisper | float16 | 439 (426–455) | 163 (163–163) | 147 (146–148) |
| transformers | float16 | 158 (154–164) | 86 (85–86) | 112 (109–112) |
| whisper.cpp | float16 | 205 (203–207) | 113 (108–113) | 120 (116–122) |
| raven | float16 | not measured: `main.exe` loads float32 | | |

float16 is each reference's default on a GPU, and whisper.cpp's files hold
float16 weights; the float32 rows compare like with like. The whole 8-minute
chapter transcribes within 16% of the minute's rate at float32 on every
system (raven: 492, 137 and 90 times real time), and within 25% at float16.

## Transcribing on the CPU

Times real time on two cores of the host, the whole 8-minute chapter, the
median of three rounds and their range.

| | Precision | tiny | small |
|---|---|---|---|
| raven, eager | float32 | 45 (45–45) | 7.6 (7.6–7.6) |
| openai-whisper | float32 | 48 (47–48) | 8.1 (8.0–8.1) |
| faster-whisper | float32 | 47 (47–48) | 7.6 (7.6–7.7) |
| transformers | float32 | 27 (26–27) | 5.0 (4.9–5.0) |
| whisper.cpp | float16 | 33 (33–33) | 4.8 (4.8–4.9) |

raven runs the host's eager kernels, one call each; its encoder takes 1.1
times PyTorch's on a window (170 against 151 ms with tiny, 1.46 against
1.35 s with small).

## Where the time goes

One minute with large-v3-turbo on the GPU, in milliseconds: the kernels of
its three encoder calls, those of its decoding, and the host's time with no
kernel running.

| | Encoder | Decoder | Host | Minute |
|---|---|---|---|---|
| raven | 327 | 368 | none | 673 |
| openai-whisper | 328 | 426 | 89 | 843 |

raven's encoder is level with PyTorch's: 110 against 110 ms a window (3
against 2 with tiny, 20 against 18 with small). PyTorch's convolution stem
runs on TF32 tensor cores, cuDNN's default, so that part of its encoder is
not IEEE float32. raven's decoder kernels take 0.86 times PyTorch's, and
its decoding loop is one compiled program (`Rune.iterate`), so the GPU
never waits on the host; upstream's Python loop leaves it idle 89 ms a
minute. raven's kernel sum is 22 ms above the minute's wall time: `DEBUG=2`
submits each kernel on its own.

## Starting and memory

A new process from its start to the first minute's transcript with
large-v3-turbo, the model read from a warm page cache, and the device memory
in use after the minute rows, the CUDA context included.

| | First transcript | Cold kernel cache | Device memory |
|---|---|---|---|
| raven | 2.73 s (2.72–3.04) | 7.61 s (7.33–8.47) | 4.11 GB |
| openai-whisper | 4.98 s (4.82–5.16) | | 5.58 GB |
| faster-whisper | 3.13 s (2.89–3.21) | | 6.06 GB |
| transformers | 5.09 s (4.83–5.32) | | 4.11 GB |
| whisper.cpp, float16 | 1.08 s (1.07–1.08) | | 1.86 GB of buffers stated, without the context |

The minute itself takes 0.67 s of raven's first transcript. With tiny,
raven's first transcript takes 1.05 s warm and 4.84 s cold, with small 2.26
and 11.1 s. The references ship their kernels compiled; raven compiles its
own on first use and caches them on disk, so the cold column is raven's
alone.

## How it was measured

- **Machine.** fudge: Intel Core Ultra 5 235, NVIDIA RTX 5000 Ada (sm_89,
  32 GB), driver 615.71.09, CUDA 13.4, Debian 13. Every process ran on two
  cores (`taskset`), the references with two threads. Other users' jobs
  shared the host, never the GPU: its process list was empty before and
  after every GPU run.
- **Recording.** Chapter 122797 of LibriSpeech's test-clean (speaker 672,
  8 min 16 s, CC BY 4.0), its utterances in order; the minute rows read its
  first minute, three windows, the third of 2 s.
- **Versions.** raven at main 76fdde9051, and at d7fd1f4ba0 for the CPU's
  rows. openai-whisper at 86098128 and
  transformers 5.23.0 on torch 2.15.0+cu132; faster-whisper 1.2.1 on
  CTranslate2 4.8.5; whisper.cpp v1.9.5, built with CUDA 13.4 for sm_89, on
  ggerganov/whisper.cpp's files at 5359861c. raven and openai-whisper read
  OpenAI's released checkpoints, the others their conversions of them.
- **Same work.** Every system decodes in English with one beam and one draw,
  Whisper's temperature fallback, its thresholds and timestamps, and without
  voice activity detection. torch's float32 products run at full precision,
  its default.
- **Statistic.** On the GPU, three rounds on 2026-11-23, each in a hold of
  the timing, heavy and GPU locks of its own, each running every system in
  turn, at a load of 1.2 to 14. Other users' jobs ran on the two cores at
  times: in the first round as raven's rows started, and in the third, at
  a load of 6 to 9, whose raven tiny row ran 8% slower than the second's;
  a fourth round took the third's place. Some of transformers' float32
  calls with large-v3-turbo fall back to sampling and take twice as long,
  four of five in the first round. On the CPU, three rounds on
  2026-11-22, each in a hold of the timing lock of its own, at a load of
  0.2 to 4.3: every system in turn, the references in alternate orders and
  raven last, each run started once both cores had been under 5% busy for
  5 s. A round counted if no raven row ran more than 3% faster or slower
  than in both other rounds; one, at a load of up to 5.3, did not, and a
  fourth took its place. raven's minute rows are
  thumper's medians (5 samples), the others the scripts' (5 calls after
  1); first transcripts are the median of 3 processes after 1. The tables
  give the median of the three rounds and their range. The breakdown sums
  the kernel times of one encoder call and one minute, from raven's
  `DEBUG=2` and from `torch.profiler`, copies left out; the host's share is
  the minute's wall time less its kernels.
- **Not measured.** large-v3: on this chapter every implementation repeats
  itself on different windows and falls back there, so its rows time
  different work, and large-v3-turbo runs the same encoder. Also beam
  search, batched transcription, raven at float16, and AMD and Apple GPUs.

```bash
uv run apps/whisper/bench/fetch.py                # recording, checkpoints
WHISPER_DEVICE=cuda dune build --profile release @apps/whisper/bench/bench  # raven's minute rows
dune build --profile release apps/whisper
apps/whisper/bench/raven.sh cuda                  # chapter, first transcript, kernels
uv run apps/whisper/bench/openai_whisper.py cuda  # --fp16 for float16, cpu for the host
uv run apps/whisper/bench/fasterwhisper.py cuda
uv run apps/whisper/bench/hf_transformers.py cuda
apps/whisper/bench/whisper_cpp.sh cuda
```
