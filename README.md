<p align="center">
  <img src="www/static/raven.svg" width="80" alt="raven">
</p>

<h3 align="center">modern scientific computing for OCaml</h3>

<p align="center">
  <a href="https://raven-ml.dev/docs/">docs</a> &middot;
  <a href="https://raven-ml.dev/docs/manual/installation/">install</a> &middot;
  <a href="https://github.com/raven-ml/raven/issues">issues</a>
</p>

---

Raven is machine learning and scientific computing in OCaml, from neural networks to probabilistic inference to numerical methods, all the way down to the GPU, and it builds with nothing beyond OCaml. It covers what NumPy, JAX, PyTorch, NumPyro, SciPy, pandas and Matplotlib cover in Python, as libraries that compose as ordinary OCaml code.

> Raven is **beta**. APIs will change. [Feedback welcome.](https://github.com/raven-ml/raven/issues)

```ocaml
(* nx — n-dimensional arrays *)
let x = Nx.linspace Nx.float32 0. 10. 100
let y = Nx.sin x

(* rune — automatic differentiation *)
let grad_f = Rune.grad' (fun x -> Nx.sum (Nx.mul x x)) x

(* brot — tokenization *)
let tokenizer = Brot_unix.from_file "tokenizer.json" |> Result.get_ok
let ids = Brot.encode_ids tokenizer "The meaning of life is"

(* jera — numerical methods *)
let cos_integral = Jera.Quad.(fixed (Rule.gauss 10) Nx.cos (Range.v (Nx.zeros_like x) x))

(* kaun — neural networks *)
let layer = Kaun.Linear.init ~key:(Nx.Rng.key 0) ~inputs:100 ~outputs:10
let logits = Kaun.Linear.apply layer x

(* talon — dataframes *)
let df = Talon.v [
  "name", Talon.Column.v Talon.Type.string [| "Alice"; "Bob"; "Charlie" |];
  "score", Talon.Column.v Talon.Type.float64 [| 85.5; 92.0; 78.5 |];
]
let top = Talon.(Query.of_table df |> Kit.top_k 2 [ Order.desc "score" ] |> Query.run)

(* hugin — plotting *)
let () = Hugin.(line ~x:(num x) ~y:(num y) () |> save "sine.png")
```

## Packages

|     | Package                        | Like              | What it does                                             |
| --- | ------------------------------ | ----------------- | -------------------------------------------------------- |
|     | [**nx**](packages/nx/)         | NumPy             | N-dimensional arrays with linear algebra operations      |
|     | [**rig**](packages/rig/)       | CUDA driver API   | Devices such as GPUs, and the order of the work they run |
| ᛏ   | [**tolk**](packages/tolk/)     | tinygrad          | Minimal ML compiler for GPU tensor computation           |
| ᚱ   | [**rune**](packages/rune/)     | JAX               | Automatic differentiation and functional transformations |
| ᚴ   | [**kaun**](packages/kaun/)     | Flax              | Neural networks and training                             |
| ᚹ   | [**vega**](packages/vega/)     | Optax             | Composable gradient-based optimizers                     |
| ᛄ   | [**jera**](packages/jera/)     | SciPy             | Systems, minima, integrals, interpolation, ODEs and SDEs |
| ᚾ   | [**norn**](packages/norn/)     | NumPyro / Stan    | Probabilistic inference: models, samplers, diagnostics   |
| ᚠ   | [**fehu**](packages/fehu/)     | Gymnasium         | Reinforcement learning: environments, returns, replay    |
| ᚨ   | [**brot**](packages/brot/)     | HF Tokenizers     | Fast, HuggingFace-compatible tokenization                |
| ᛃ   | [**talon**](packages/talon/)   | pandas / Polars   | Dataframes with typed queries, CSV and Parquet           |
| ᛞ   | [**hugin**](packages/hugin/)   | Matplotlib        | Publication-quality plotting                             |
| ᛈ   | [**quill**](packages/quill/)   | Jupyter           | Notebooks that are Markdown pages                        |
| ᛗ   | [**munin**](packages/munin/)  | W&B / MLFlow      | Local experiment tracking with live TUI dashboard        |

### Contrib

Packages in [`contrib/`](contrib/) build against every change to the core and release on their own schedule.

|     | Package                               | Like      | What it does                                                         |
| --- | ------------------------------------- | --------- | -------------------------------------------------------------------- |
|     | [**ymir**](contrib/ymir/)             | Astropy   | Astronomy: units, frames, cross-matches, FITS, photometry, cosmology |
|     | [**jord**](contrib/jord/)             | rasterio  | Earth observation: systems, grids, warps, products                   |
|     | [**alda**](contrib/alda/)             | SciPy     | Signals: windows, spectra, filters, resampling                       |
|     | [**mynd**](contrib/mynd/)             | Pillow    | Images: colour, sampling, resizing, median and other filters, masks  |
|     | [**hvel**](contrib/hvel/)             | clifford  | Geometry: rigid motions, lines, planes, spheres and circles          |

## Getting started

```bash
opam install raven
```

This installs the core ecosystem. You can also install only what you need — e.g. `opam install kaun` for neural networks, or `opam install nx` for just arrays.

Add to your `dune` file:

```dune
(executable
 (name main)
 (libraries kaun rune vega nx))
```

A program that only needs arrays lists `nx`. The `raven` package installs the set but provides no library.

See the [installation guide](https://raven-ml.dev/docs/manual/installation/) for system dependencies and editor setup.

## Use of AI

Raven is developed with AI coding agents: the maintainers guide, design and review, and, since around mid-2026, agents write almost all of the code. Contributions made with AI tools are welcome, as long as you understand and have reviewed what you submit. See [AI.md](AI.md) for how the project is built and what we expect from contributions.

## Support

Building a scientific computing ecosystem takes sustained effort. Sponsorships help us ship distributed training, better developer tooling, and production deployment as static binaries.

**[Support Raven →](https://raven-ml.dev/docs/support-raven/)**

Thanks to our sponsors [Ahrefs](https://ahrefs.com) and [Tarides](https://tarides.com).

## License

[ISC](LICENSE)
