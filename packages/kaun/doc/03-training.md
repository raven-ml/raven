# Training

Kaun has no trainer. A training step is a function you write: it composes `Rune.value_and_grad` with one optimizer update, and the training loop is ordinary `Seq` iteration over minibatches. This guide covers each ingredient — the step, optimizers, losses, data, and metrics — and how they compose.

## The layering

Kaun's library depends only on nx; you differentiate with rune in your own code. Optimizers come from [vega](../../vega/doc/index.md), an independent package that also sits directly on nx: you add `vega` to your own project's dependencies and compose it in your code. The three libraries meet in the one record type you define — all of them operate on any `Nx.Ptree.S` structure, so there is no adapter layer and nothing to configure.

## Anatomy of a training step

Every training step in kaun has the same three lines: a loss closing over the batch, a `value_and_grad`, an optimizer update.

```ocaml {.run}
#require "kaun"
#require "vega"
#require "rune"
#require "nx"
#require "nx.io"
#require "nx.io.unix"
#require "brot"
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

  let apply p x = Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 x))
end

let mlp = Nx.Ptree.instantiate (module Mlp)

let step (params, ostate) (x, y) =
  let loss p = Loss.softmax_cross_entropy_sparse (Mlp.apply p x) y in
  let l, grads = Rune.value_and_grad mlp loss params in
  let params, ostate =
    Vega.adamw_step mlp ~lr:(Vega.rate 1e-3) ostate ~params ~grads
  in
  ((params, ostate), Nx.item [] l)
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
val step :
  ((float, '_weak2, '_weak3) Nx.t, '_weak3) Mlp.t *
  (((float, '_weak2, '_weak3) Nx.t, '_weak3) Mlp.t, '_weak3) Vega.adam_state ->
  (float, '_weak2, '_weak3) Nx.t * '_weak3 Nx.int64_t ->
  (((float, '_weak2, '_weak3) Nx.t, '_weak3) Mlp.t *
   (((float, '_weak2, '_weak3) Nx.t, '_weak3) Mlp.t, '_weak3) Vega.adam_state) *
  float = <fun>
```

The state is a pair `(params, ostate)` of ordinary values — parameters of type `(Nx.host Nx.float32_t, Nx.host) Mlp.t` on the host, optimizer state a record of like-shaped moments. Nothing is hidden: print a gradient leaf, swap the optimizer, or save everything mid-run.

Because the step is yours, extensions are insertions, not configuration. Gradient clipping goes between the backward pass and the update:

```ocaml
let grads = Vega.clip_by_global_norm mlp ~max_norm:1.0 grads in
```

A learning-rate schedule maps a step counter to that step's rate, in tensor arithmetic, and the step applies it to the state's own counter — so the same line works in an eager loop and inside a jitted step:

```ocaml
let sched =
  Vega.Schedule.cosine_decay ~init_value:1e-3 ~decay_steps:1000 ()
in
let step (params, ostate) (x, y) =
  ...
  Vega.adamw_step mlp ~lr:sched ostate ~params ~grads
```

## Optimizers

Vega's structural optimizers step whole parameter structures. Each keeps its state as a small record of parameter-shaped values that your loop threads explicitly:

| Optimizer | Init | Step | State |
|-----------|------|------|-------|
| SGD (+ momentum) | `Vega.sgd_init` | `Vega.sgd_step ~lr ?momentum` | `{ velocity; step }` |
| Adam | `Vega.adam_init` | `Vega.adam_step ~lr ?b1 ?b2 ?eps` | `{ mu; nu; step }` |
| AdamW | `Vega.adamw_init` | `Vega.adamw_step ~lr ... ?weight_decay` | `{ mu; nu; step }` |

Steps are pure: they consume a state and return `(params', state')`. AdamW's `weight_decay` defaults to `Vega.rate 0.01` and is decoupled — applied to the parameters directly rather than through the adaptive scaling. `~decays` picks the leaves that decay, such as kaun's weights `w` and `table` and not its biases and norm parameters.

```ocaml {.run}
let () =
  Nx.Rng.with_key (Nx.Rng.key 0) @@ fun () ->
  let params =
    {
      Mlp.l1 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:4 ~outputs:16;
      l2 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:16 ~outputs:3;
    }
  in
  let ostate = Vega.adamw_init mlp params in
  (* The moments have the parameters' type, inspectable like them; the
     counter is a scalar tensor. *)
  Format.printf "mu.l1.w: %a  step: %d@." Nx.pp_shape
    (Nx.shape ostate.mu.l1.w)
    (Int32.to_int (Nx.item [] ostate.step))
```

```output
mu.l1.w: [16; 4]  step: 0
```

## Losses

A loss maps predictions and targets to a scalar tensor — the shape `Rune.grad` requires of an objective. Classification losses take raw logits and evaluate in log space, so they are finite and accurate at any logit magnitude:

| Loss | Use |
|------|-----|
| `Loss.mse`, `Loss.mae`, `Loss.huber` | regression |
| `Loss.sigmoid_bce` | binary or multi-label classification (logits + 0/1 or soft targets) |
| `Loss.softmax_cross_entropy` | multiclass, dense targets (one-hot or soft) |
| `Loss.softmax_cross_entropy_sparse` | multiclass, int64 class indices |

All reduce with `` `Mean`` by default (keeping the objective's scale independent of batch size); pass `~reduction:`` `Sum`` to add instead.

```ocaml {.run}
let () =
  let logits =
    Nx.create Nx.float32 [| 2; 3 |] [| 2.0; -1.0; 0.5; 0.1; 3.0; -0.2 |]
  in
  let labels = Nx.create Nx.int64 [| 2 |] [| 0L; 1L |] in
  let l = Loss.softmax_cross_entropy_sparse logits labels in
  Printf.printf "loss = %.4f\n" (Nx.item [] l)
```

```output
loss = 0.1664
```

## Data

A dataset is a tensor — or a pair of tensors — whose axis 0 indexes examples. `Data.batches` and `Data.batches2` cut it into a standard `Seq.t` of minibatches; there is no iterator type of its own, so `Seq.map`, `Seq.take`, `Seq.fold_left` compose any further transformation:

```ocaml {.run}
let () =
  let x = Nx.create Nx.float32 [| 10; 2 |] (Array.init 20 float_of_int) in
  let y = Nx.create Nx.int64 [| 10 |] (Array.init 10 Int64.of_int) in
  Data.batches2 ~batch_size:4 (x, y)
  |> Seq.iter (fun (xb, yb) ->
      Format.printf "batch: x %a  y %a@." Nx.pp_shape (Nx.shape xb)
        Nx.pp_shape (Nx.shape yb))
  (* [4; 2]/[4], [4; 2]/[4], [2; 2]/[2] — the last batch is smaller;
     pass ~drop_last:true to drop it. *)
```

```output
batch: x [4; 2]  y [4]
batch: x [4; 2]  y [4]
batch: x [2; 2]  y [2]
```

Batches are views of the data, in order. A shuffled epoch takes the examples in an order drawn from a key, inputs and targets by the same order, then cuts them. Drawing epoch `e`'s order from `Nx.Rng.fold_in key e` makes the run reproducible, and lets a resumed run draw epoch `e` again on its own:

```ocaml
let key = Nx.Rng.key 42 in
let state = ref (params, Vega.adamw_init mlp params) in
for e = 0 to 9 do
  let order = Nx.Rng.permutation ~key:(Nx.Rng.fold_in key e) (Nx.dim 0 train_x) in
  let shuffled t = Nx.take ~axis:0 order t in
  Data.batches2 ~batch_size:128 (shuffled train_x, shuffled train_y)
  |> Seq.iter (fun batch -> state := fst (step !state batch))
done
```

A dataset too large to hold, or a run that resumes inside an epoch, reads the examples at the positions it is at: `Nx.Rng.permute` gives the example at each position of an epoch's order without the whole order (the Samplers section of [`nx.mli`](../../nx/lib/nx.mli)). The next section streams a tokenized corpus that way.

The `kaun.datasets` library provides MNIST, Fashion-MNIST, and CIFAR-10 loaders returning plain tensors ready for `Data.batches2`.

## Streaming a tokenized corpus

A text corpus is tokenized once, into a file of token ids, and each step reads its windows from that file. `Brot.encode_batch_ids` gives the ids of a batch of texts as one int32 buffer ([`brot.mli`](../../brot/lib/brot.mli)), `Nx.of_bigarray` makes it a host value, and `Nx_io.Npy.encode_concat` writes a sequence of such blocks into one npy file. The file's header states the count of ids before them, so the caller gives the joined shape (the NumPy formats section of [`nx_io.mli`](../../nx/lib/io/nx_io.mli)):

```ocaml {.run}
let tok =
  Brot.word_level ~unk_token:"<unk>"
    ~vocab:
      (List.mapi
         (fun i w -> (w, i))
         [ "<unk>"; "the"; "cat"; "dog"; "sat"; "ran"; "on"; "a"; "mat" ])
    ()

let write path texts =
  let blocks =
    List.map
      (fun text ->
        let ids, _ = Brot.encode_batch_ids tok [ text ] in
        Nx.of_bigarray (Bigarray.genarray_of_array1 ids))
      texts
  in
  let n = List.fold_left (fun n b -> n + Nx.dim 0 b) 0 blocks in
  Nx_io_unix.save path
    (Nx_io.Npy.encode_concat Nx.int32 [| n |] (List.to_seq blocks))
  |> Result.error_to_failure
```

```output
val tok : Brot.t = <abstr>
val write : string -> string list -> unit = <fun>
```

A window is `seq + 1` consecutive ids, starting at a multiple of `seq`: the model reads its first `seq` and predicts its last `seq`. A run's data state is one integer, its position: the number of windows it has read. Position `p` lies in epoch `p / n`, `n` the file's number of windows, and names that epoch's window `Nx.Rng.permute (p mod n)` under a key folded with the epoch. A step's windows are those at its positions, and `Nx_io.Npy.decode_rows` reads them in one call, reading only their bytes:

```ocaml {.run}
let seq = 2
let key = Nx.Rng.key 0

let windows path ~size p =
  let n =
    let ids = Nx_io_unix.load path Nx_io.Npy.decode |> Result.error_to_failure in
    (Nx.dim 0 (Nx.unpack Nx.int32 ids) - 1) / seq
  in
  let pos = Nx.arange Nx.int64 p (p + size) 1 in
  let n' = Int64.of_int n in
  let epoch = Nx.Rng.fold_in_tensor key (Nx.div_s pos n') in
  let w = Nx.Rng.permute ~key:epoch ~n (Nx.mod_s pos n') in
  let row = Array.map (fun w -> Int64.to_int w * seq) (Nx.to_array w) in
  Nx_io_unix.load path
    (Nx_io.Npy.decode_rows ~row ~rows:(Array.make size (seq + 1)))
  |> Result.error_to_failure
  |> Nx.unpack Nx.int32
  |> Nx.reshape [| size; seq + 1 |]
```

```output
val seq : int = 2
val key : Nx.host Nx.Rng.key = int32 [2] [0, 0]
val windows :
  string -> size:int -> int -> (int32, Nx.Dtype.int32_elt, Nx.host) Nx.t =
  <fun>
```

The window at a position depends on the key and the position alone. A run that saves its position beside its parameters, and resumes from it, reads the windows it would have read had it not stopped.

The loop's order decides whether the device waits for the file. An nx operation returns once its work is submitted, a place onto a device once its copy is, and the host waits only at a wait, such as a read with `Nx.item` (the Waiting and checks section of [`nx.mli`](../../nx/lib/nx.mli)). A compiled step returns once its work is submitted too (the Compiled programs section of [`rune.mli`](../../rune/lib/rune.mli)). So the loop submits step `s`, and reads and places step `s + 1`'s windows while the device runs it. It reads step `s`'s loss last: that read waits for step `s`, which computes it. When that read returns, the next windows are ready, and the device idles only while the next step is submitted. Reading the loss first would leave the device idle during every read of the file. A read also waits for the other work submitted to its device before it (the Reads section of [`nx.mli`](../../nx/lib/nx.mli)), so a loop that submitted step `s + 1` before reading step `s`'s loss would wait for step `s + 1` too, and do the host's work while the device idles. Here the model is a table of next-token logits, and the corpus three lines of text:

```ocaml {.run}
let vocab = 9

let loss w table =
  let ids = Nx.cast Nx.int64 w in
  let k = Nx.dim 0 w * seq in
  let inputs = Nx.reshape [| k |] (Nx.slice Nx.[ A; R (0, seq) ] ids) in
  let targets = Nx.reshape [| k |] (Nx.slice Nx.[ A; R (1, seq + 1) ] ids) in
  Loss.softmax_cross_entropy_sparse (Nx.take ~axis:0 inputs table) targets

let step =
  Rune.jit
    Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor tensor))
    (fun w table ->
      let l, g = Rune.value_and_grad Nx.Ptree.tensor (loss w) table in
      (l, Nx.sub table (Nx.mul_s g 1.0)))

let () =
  let corpus = Filename.temp_file "corpus" ".npy" in
  write corpus
    [ "the cat sat on the mat"; "a dog ran on a mat"; "the dog sat on the cat" ];
  let size = 4 in
  let rec go s p w table =
    let l, table = step w table in
    let next = windows corpus ~size (p + size) in
    Printf.printf "step %d, position %d: loss %.4f\n" s p (Nx.item [] l);
    if s < 4 then go (s + 1) (p + size) next table
  in
  go 1 0 (windows corpus ~size 0) (Nx.zeros Nx.float32 [| vocab; vocab |]);
  Sys.remove corpus
```

```output
val vocab : int = 9
val loss : ('a, 'b, 'c) Nx.t -> (float, 'd, 'c) Nx.t -> (float, 'd, 'c) Nx.t =
  <fun>
val step :
  ('_weak4, '_weak5, '_weak6) Nx.t ->
  (float, '_weak7, '_weak6) Nx.t ->
  (float, '_weak7, '_weak6) Nx.t * (float, '_weak7, '_weak6) Nx.t = <fun>
step 1, position 0: loss 2.1972
step 2, position 4: loss 2.2084
step 3, position 8: loss 2.1058
step 4, position 12: loss 2.0574
```

Each step reads its windows the step before, so a run reads one batch past its last step. [`examples/04-gpt2`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/04-gpt2) trains GPT-2 this way on a corpus that brot tokenizes, with the position saved in its checkpoint.

## Metrics

Metrics map a batch of predictions and integer labels to a plain `float` — evaluation summaries, never differentiated (train against `Loss`). Multiclass metrics share the sparse-label convention of `Loss.softmax_cross_entropy_sparse`: logits (or probabilities) in, int64 class indices as labels, argmax over the last axis as the predicted class:

```ocaml {.run}
let () =
  let logits =
    Nx.create Nx.float32 [| 4; 3 |]
      [| 2.0; 0.1; 0.3; 0.2; 1.5; 0.1; 0.1; 0.2; 3.0; 1.0; 0.5; 0.2 |]
  in
  let labels = Nx.create Nx.int64 [| 4 |] [| 0L; 1L; 2L; 1L |] in
  Printf.printf "accuracy: %.2f\n" (Metric.accuracy logits labels);
  Printf.printf "macro F1: %.2f\n" (Metric.f1 logits labels)
```

```output
accuracy: 0.75
macro F1: 0.78
```

Available: `accuracy`, `top_k_accuracy`, `confusion_matrix`, `precision`, `recall`, `f1` (each `` `Macro`` or `` `Micro``), and `auc_roc`.

Metrics are pure and hold no state; aggregation across batches is your fold. Batch means of `accuracy`, `top_k_accuracy`, and micro-averaged scores weighted by batch size equal the dataset value:

```ocaml {.run}
let () =
  Nx.Rng.with_key (Nx.Rng.key 0) @@ fun () ->
  let params =
    {
      Mlp.l1 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:4 ~outputs:16;
      l2 = Linear.init ~key:(Nx.Rng.next_key ()) ~inputs:16 ~outputs:3;
    }
  in
  let test_x = Nx.Rng.normal Nx.float32 [| 100; 4 |] in
  let test_y = Nx.create Nx.int64 [| 100 |] (Array.init 100 (fun i -> Int64.of_int (i mod 3))) in
  let correct, total =
    Data.batches2 ~batch_size:32 (test_x, test_y)
    |> Seq.fold_left
         (fun (correct, total) (x, y) ->
           let n = (Nx.shape x).(0) in
           let acc = Metric.accuracy (Mlp.apply params x) y in
           (correct +. (acc *. float_of_int n), total + n))
         (0., 0)
  in
  Printf.printf "test accuracy: %.2f%%\n"
    (100. *. correct /. float_of_int total)
```

```output
test accuracy: 32.00%
```

**Warning.** `auc_roc` and macro-averaged scores do not decompose over batches: averaging per-batch values is not the dataset-level metric. Compute them once over the full evaluation set.

## Train vs. eval mode

There is no `model.train()`/`model.eval()`; mode is an explicit `~training` argument on the functions that care:

- `Dropout.apply ?key ~rate ~training` — training draws a fresh mask, from `key` or the RNG scope, and rescales; eval is the identity. A jitted step passes its dropout key as an input, as `~key` or as a scope it opens at that key with `Nx.Rng.with_key`, since a scope around the step does not reach inside it.
- `Batch_norm.apply p stats ~training` — training normalizes with batch statistics and returns updated running statistics; eval uses the running statistics. Return the statistics from the objective with `Rune.value_and_grad_aux`, which takes their structure — see [Layers and Models](02-layers-and-models.md) for the full pattern.

A model forward that takes `~training` serves both phases; evaluation is the same function with `~training:false`.

## Going further

Because the step is an ordinary function of ordinary values, rune's other transformations apply directly: per-sample gradients are `Rune.vmap` of `Rune.grad` over the batch (see the [maps page of rune's guide](../../rune/doc/03-maps.md)), and `Rune.value_and_grad_aux` returns any auxiliary output of the objective (predictions for logging, updated statistics), given its structure.

For complete programs, see [`examples/02-mnist`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/02-mnist) (MLP, AdamW, accuracy evaluation) and [`examples/03-mnist-cnn`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/03-mnist-cnn) (CNN, dropout, saving the training state).

## Next steps

- [Saving and Pretrained Weights](04-saving-and-pretrained.md) — persisting parameters and optimizer state
- [PyTorch Comparison](05-pytorch-comparison.md) — the same concepts in PyTorch vocabulary

<!-- quill 7413fc7956466b4fe49daf4840b8a7a1 -->
