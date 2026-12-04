# kaun

Kaun is a neural network library for OCaml, trained with [rune](../../rune/doc/index.md) autodiff. It provides the building blocks for training networks — layers, activations, initializers, losses, data batching, metrics — as plain records and pure functions. There is no layer object and no trainer: a model is a typed record you write, and a training step is a few lines you own end to end.

The glue is `Nx.Ptree`, the traversal interface from [nx](../../nx/doc/index.md): [rune](../../rune/doc/index.md) (transformations) and [vega](../../vega/doc/index.md) (optimizers) each sit on nx independently, kaun's library depends only on nx, and the three compose in your code through the one record type you define.

## Features

- **Layers** — `Linear`, `Conv` and `Conv_transpose` (any number of spatial axes, channels last), `Embedding`, `Attention` (multi-head, causal masking), `Layer_norm`, `Batch_norm` (running statistics as explicit state); each is a parameter record with `init`/`make`, `apply`, and traversals
- **Stateless functions** — `Fn` activations (`relu`, `gelu`, `silu`, ...), `Pool` (max and average pooling over any number of spatial axes), `Dropout` with an explicit `~training` flag
- **Initializers** — `Init`: Glorot/Xavier, He/Kaiming, LeCun, generic `variance_scaling`
- **Losses** — `Loss`: MSE, MAE, Huber, `sigmoid_bce`, `softmax_cross_entropy` (dense or sparse labels), all evaluated in log space
- **Data** — `Data.batches`/`batches2` cut in-memory tensors into a standard `Seq.t` of minibatches, in order
- **Metrics** — `Metric`: accuracy, top-k accuracy, confusion matrix, precision/recall/F1, AUC-ROC
- **Saving** — a model's structure names its tensors, so `Nx_io.Archive.of_value` and `to_value` save and restore it as [safetensors](https://huggingface.co/docs/safetensors/)
- **Pretrained models** — `kaun.hf` downloads HuggingFace Hub weights, and `Nx_io.Archive.float` and `tensor` read their entries by name into your own records
- **Datasets** — `kaun.datasets`: MNIST, Fashion-MNIST, CIFAR-10 loaders returning plain tensors

## Quick start

Train a two-layer network on XOR — the model is a record, the training step is `value_and_grad` plus one optimizer update, and the loop is a plain `for` loop:

```ocaml {.run}
#require "kaun"
#require "vega"
#require "rune"
#require "nx"
```

```ocaml {.run}
open Kaun

module Mlp = struct
  type ('a, 'd) t = { l1 : ('a, 'd) Linear.t; l2 : ('a, 'd) Linear.t }

  let walk c { l1; l2 } =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk l1 in
    let l2 = field c "l2" Linear.walk l2 in
    { l1; l2 }

  let apply p x = Linear.apply p.l2 (Nx.tanh (Linear.apply p.l1 x))
end

let mlp = Nx.Ptree.instantiate (module Mlp)

let () =
  Nx.Rng.with_key (Nx.Rng.key 42) @@ fun () ->
  let x =
    Nx.create Nx.float32 [| 4; 2 |] [| 0.; 0.; 0.; 1.; 1.; 0.; 1.; 1. |]
  in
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
  Printf.printf "%s\n"
    (Nx.to_string (Nx.sigmoid (Mlp.apply (fst !state) x)))
  (* predictions approach [0; 1; 1; 0] *)
```

```output
module Mlp :
  sig
    type ('a, 'd) t = {
      l1 : ('a, 'd) Kaun.Linear.t;
      l2 : ('a, 'd) Kaun.Linear.t;
    }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'c) t -> ('b, 'd) t
    val apply :
      ((float, 'a, 'b) Nx.t, 'b) t ->
      (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t
  end
val mlp :
  ((('_weak1, '_weak2, '_weak3) Nx.t, '_weak3) Mlp.t, '_weak3) Nx.Ptree.t =
  <abstr>
float32 [4; 1]
[[0.00027548915],
 [0.9996466],
 [0.9998708],
 [0.00023633268]]
```

`Vega` is composed purely in user code — kaun does not depend on it; add `vega` to your own project's dependencies.

## Libraries

| Library | opam package | Description |
|---------|--------------|-------------|
| `Kaun` | `kaun` | Layers, losses, data, metrics |
| `Kaun_hf` | `kaun.hf` | HuggingFace Hub download and weight loading |
| `Kaun_datasets` | `kaun.datasets` | MNIST, Fashion-MNIST, CIFAR-10 loaders |

## Next steps

- [Getting Started](01-getting-started.md) — installation and the model/step/loop pattern
- [Layers and Models](02-layers-and-models.md) — the layer catalog and models as records
- [Training](03-training.md) — the composable training step, data, and metrics
- [Saving and Pretrained Weights](04-saving-and-pretrained.md) — safetensors, the HuggingFace Hub, GPT-2
- [PyTorch Comparison](05-pytorch-comparison.md) — mapping `nn.Module` vocabulary to kaun
- [Low-rank Adapters](06-lora.md) — fine-tuning with adapters, PEFT files, and merged checkpoints

<!-- quill 43363629191f94ed57d93aa594baa770 -->
