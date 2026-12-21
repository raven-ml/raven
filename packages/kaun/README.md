# Kaun

Neural networks for OCaml, trained with [rune](../rune/) autodiff.

Kaun provides the building blocks for training neural networks —
layers, activations, initializers, losses, data batching, metrics —
as plain records and pure functions. There is no layer
object and no trainer: a model is a typed record you write, and a
training step is a few lines you own end to end.

The glue is `Nx.Ptree`, the structures of [nx](../nx/):
[rune](../rune/) (transformations) and [vega](../vega/)
(optimizers) each sit on nx independently, kaun's library depends
only on nx, and the three compose in your code through
the one record type you define.

## The Core Idea

A model is a record of layer records with a payload hole and one
function, `walk`, that visits each field with the field's own `walk`;
`Nx.Ptree.instantiate` makes it a structure at its tensor type. The
same structure serves differentiation (`Rune`), optimization (`Vega`),
and saving (`Nx_io.Archive`):

```ocaml
open Kaun

module Mlp = struct
  type ('a, 'd) t = { l1 : ('a, 'd) Linear.t; l2 : ('a, 'd) Linear.t }

  let walk c { l1; l2 } =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk l1 in
    let l2 = field c "l2" Linear.walk l2 in
    { l1; l2 }

  let apply p x = Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 x))
end

let mlp = Nx.Ptree.instantiate (module Mlp)
```

A training step composes `value_and_grad` with one optimizer update —
no framework in between:

```ocaml
let step (params, ostate) (x, y) =
  let loss p = Loss.softmax_cross_entropy_sparse (Mlp.apply p x) y in
  let l, grads = Rune.value_and_grad mlp loss params in
  let params, ostate =
    Vega.adamw_step mlp ~lr:(Vega.rate 1e-3) ostate ~params ~grads
  in
  ((params, ostate), Nx.item [] l)
```

(`Vega` is composed purely in user code — kaun does not depend on
it; add `vega` to your own project's dependencies.)

And the training loop is ordinary `Seq` iteration over minibatches:

```ocaml
let state = ref (params, Vega.adamw_init mlp params) in
let order = Nx.Rng.permutation (Nx.dim 0 train_x) in
let shuffled t = Nx.take ~axis:0 order t in
Data.batches2 ~batch_size:128 (shuffled train_x, shuffled train_y)
|> Seq.iter (fun batch ->
    let s, l = step !state batch in
    state := s;
    Printf.printf "loss %.4f\n" l)
```

Every piece of training state — parameters, gradients, optimizer
moments — is a value of your record type that you can print, inspect,
save, or swap.

## Features

- **Layers** — `Linear`, `Conv` and `Conv_transpose` (any number of
  spatial axes, channels last), `Embedding`, `Attention`
  (multi-head, causal masking, a KV cache for decoding, plus the pure
  `scaled_dot_product_attention` core), `Layer_norm`, `Batch_norm`
  (running statistics as explicit state); each is a parameter record
  with `init`/`make`, `apply`, and traversals
- **Stateless functions** — `Fn` activations (`relu`, `gelu`, `silu`,
  ...), `Pool` (max and average pooling over any number of spatial
  axes), `Dropout` with an explicit
  `~training` flag
- **Initializers** — `Init`: Glorot/Xavier, He/Kaiming, LeCun, generic
  `variance_scaling`; any function of the right type is an initializer
- **Losses** — `Loss`: MSE, MAE, Huber, `sigmoid_bce`,
  `softmax_cross_entropy` (dense or sparse labels), all evaluated in
  log space for stability
- **Data** — `Data.batches`/`batches2` cut in-memory tensors into a
  standard `Seq.t` of minibatches, in order; a shuffled epoch takes the
  examples in the order of an `Nx.Rng.permutation`
- **Metrics** — `Metric`: accuracy, top-k accuracy, confusion matrix,
  precision/recall/F1 (macro/micro), AUC-ROC
- **Saving** — a model's structure names its tensors, so
  `Nx_io.Archive.of_value` and `to_value`, from nx's `nx.io`, save and
  restore it as [safetensors](https://huggingface.co/docs/safetensors/);
  one file holds the model and its optimizer state side by side
- **Optimizers** — from the independent [vega](../vega/) package:
  `adam`, `adamw`, `sgd` steps over the same record structures
  (`Vega.adam_step model ...`); depend on it from your own
  project
- **Pretrained models** — `kaun.hf` downloads HuggingFace Hub
  weights, and an importer you write reads them by name onto your own
  records, rearranging them with nx (`Nx.matrix_transpose`, `Nx.split`)
- **Datasets** — `kaun.datasets`: MNIST, Fashion-MNIST, CIFAR-10
  loaders returning plain tensors

## Quick Start

Train a two-layer network on XOR (the full program is
[`examples/01-xor`](examples/01-xor)):

```ocaml
let () =
  Nx.Rng.with_key (Nx.Rng.key 42) @@ fun () ->
  let x = Nx.create Nx.float32 [| 4; 2 |] [| 0.; 0.; 0.; 1.; 1.; 0.; 1.; 1. |] in
  let y = Nx.create Nx.float32 [| 4; 1 |] [| 0.; 1.; 1.; 0. |] in
  let params =
    {
      Mlp.l1 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:2 ~outputs:8;
      l2 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:8 ~outputs:1;
    }
  in
  let loss p = Loss.sigmoid_bce (Mlp.apply p x) y in
  let step (params, ostate) =
    let l, grads = Rune.value_and_grad mlp loss params in
    let params, ostate =
      Vega.adam_step mlp ~lr:(Vega.rate 0.05) ostate ~params ~grads
    in
    ((params, ostate), Nx.item [] l)
  in
  let state = ref (params, Vega.adam_init mlp params) in
  for _ = 1 to 500 do
    let s, _ = step !state in
    state := s
  done;
  Nx.print (Nx.sigmoid (Mlp.apply (fst !state) x))
```

```sh
dune exec packages/kaun/examples/01-xor/main.exe
```

## Pretrained Models: the GPT-2 Story

Hub weights name and lay out tensors by the exporting framework's
conventions. `kaun.hf` loads them as an `Nx_io.Archive.t`, and a
model's importer is an ordinary function that builds the parameter
record, reading each entry by the file's name with
`Nx_io.Archive.float`. The file is mapped: at its own dtype the
parameters are its entries and nothing is copied.

```ocaml
let cfg = Gpt2.config_of_json (Kaun_hf.load_config "gpt2") in
let params = Gpt2.of_hf cfg Nx.float32 (Kaun_hf.load_safetensors "gpt2")
```

[`examples/04-gpt2`](examples/04-gpt2) runs this end to end: it defines
GPT-2 as a record of kaun layers (~150 lines), loads the real
weights, and generates text through a key-value cache.

## Libraries

| Library | opam package | Description |
|---------|--------------|-------------|
| `kaun` | `kaun` | Layers, losses, data, metrics |
| `kaun_hf` | `kaun.hf` | HuggingFace Hub download and weight loading; any URL's file checked against its SHA-256 |
| `kaun_datasets` | `kaun.datasets` | MNIST, Fashion-MNIST, CIFAR-10 loaders |

## Examples

- [`01-xor`](examples/01-xor) — binary classification with a two-layer
  MLP: the whole model/step/loop pattern in one page
- [`02-mnist`](examples/02-mnist) — MLP on MNIST with `Data.batches2`
  minibatches, AdamW, and `Metric.accuracy` evaluation
- [`03-mnist-cnn`](examples/03-mnist-cnn) — CNN with `Conv`, `Pool` and
  `Dropout`, plus saving and reloading the parameters and optimizer
  state with `Nx_io.Archive`
- [`04-gpt2`](examples/04-gpt2) — text generation with pretrained GPT-2
  loaded from the HuggingFace Hub
- [`05-llama`](examples/05-llama) — Llama 3.2 1B: grouped-query attention,
  rotary positions, sampled generation through key-value caches, from
  safetensors or GGUF checkpoints, and `validate.exe`, which checks imported
  weights (Llama 3.2 1B, TinyLlama 1.1B, and TinyLlama's Q8_0, Q6_K and
  Q4_K_M GGUF files) against the reference implementation block by block, at
  float32 or half precision, eagerly or compiled
- [`06-neural-ode`](examples/06-neural-ode) — a neural ODE: an MLP as the
  field of a jera solve, trained through the adaptive solver

A mixture-of-experts model, OpenAI's gpt-oss, is an app:
[`apps/gpt-oss`](../../apps/gpt-oss).

## Scope and Limitations

- Eager execution runs on the CPU through [Nx](../nx/). For GPU, place the
  weights on a device set over a GPU that [rig](../rig/) opens (`Nx.devices` of
  `Rig.open_ (Rig_metal.gpu 0)` or `Rig_cuda.gpu 0`) and compile a step with
  [`Rune.jit`](../rune/), which runs where its values are; the `04-gpt2` example
  does this on the devices its `--device` flag names, compiled unless `--eager`.
  `jit` compiles `Rune.scan` as a loop, so a recurrence's compile time is
  independent of its sequence length.
- Layer coverage is deliberately small: no recurrent layers; `Attention`
  covers grouped queries, rotary positions and cached decoding, and no
  sliding windows or cross-attention layer (write those from the
  `scaled_dot_product_attention` core).
- `Batch_norm.init` builds float32 parameters and statistics; cast the
  parameters with `Nx.Ptree.cast (module Batch_norm) dt` for other
  precisions and keep the statistics at float32, where a moving average
  stalls within about 6e-6 of its target, relative (`Batch_norm.Stats`). `apply` is
  generic over float dtypes.
- `Metric.auc_roc` and macro-averaged scores do not decompose over
  batches — compute them on the full evaluation set (see the `Metric`
  docs).
- `kaun.hf` shells out to `curl` for downloads and needs it on
  `PATH`.
- Vectorizing a dropout forward with `Rune.vmap` draws the same
  mask for every lane (see the rune README); batch through the
  layer's own batch axes instead.

## Contributing

See the [Raven monorepo README](../../README.md) for guidelines.

## License

ISC License. See [LICENSE](../../LICENSE) for details.
