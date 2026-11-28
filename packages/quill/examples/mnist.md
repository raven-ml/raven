# MNIST Digit Classification

In this notebook we train a neural network to recognize handwritten digits from
the [MNIST](https://yann.lecun.com/exdb/mnist/) dataset. Each image is a 28x28
grayscale picture of a digit (0--9), and the model learns to predict which digit
it is.

We use these raven libraries:
- **Nx** -- n-dimensional arrays
- **Kaun** -- neural network layers, losses and data batching
- **Rune** -- gradients
- **Vega** -- optimizers
- **Hugin** -- plotting and visualization

The first cell declares them, and quill runs the notebook in a runner that
links them.

```ocaml {.run}
#require "hugin"
#require "kaun"
#require "kaun.datasets"
#require "nx"
#require "rune"
#require "vega"
```

## 1. Loading the dataset

`Kaun_datasets.mnist` downloads MNIST the first time and caches it locally.
It returns `(x_train, y_train, x_test, y_test)` — images as float32
in [0, 1] with shape `[N; 28; 28; 1]`, labels as int64 with shape `[N]`.
The arrays are bound inside a module, so that the notebook shows their types
rather than their values.

```ocaml {.run}
open Kaun

module Mnist = struct
  let x_train, y_train, x_test, y_test = Kaun_datasets.mnist ()
end

open Mnist

let () =
  let s = Nx.shape x_train in
  Printf.printf "train: %d images  shape: [%d; %d; %d]\n" s.(0) s.(1) s.(2) s.(3);
  Printf.printf "test:  %d images\n" (Nx.shape x_test).(0)
```

```output
module Mnist :
  sig
    val x_train : Nx.host Nx.float32_t
    val y_train : Nx.host Nx.int64_t
    val x_test : Nx.host Nx.float32_t
    val y_test : Nx.host Nx.int64_t
  end
train: 60000 images  shape: [28; 28; 1]
test:  10000 images
```

## 2. Visualizing the data

Let's look at the first 10 training images and their labels.

```ocaml {.run}
let () =
  let images = Nx.reshape [|10; 28; 28; 1|] (Nx.slice [Nx.R (0, 10)] x_train) in
  let labels = Array.init 10 (fun i -> Int64.to_string (Nx.item [i] y_train)) in
  Format.printf "%a@." Hugin.pp
    Hugin.(
      image ~fx:(dim ~scale:(Scale.band ~wrap:5 ()) ~labels 0) images
      |> title "The first ten training images")
```

![The first ten training images](mnist.figures/a9812359d5addd7d658072088a60ad20.svg)

## 3. Defining the model

We use a simple multi-layer perceptron (MLP): flatten the 28x28x1 image into a
784-element vector, pass through a hidden layer with 128 units and ReLU
activation, then project to 10 output logits (one per digit class).

In Kaun, a model is a plain record of layers with a traversal over its tensor
leaves — no special layer type:

```ocaml {.run}
module Model = struct
  type ('a, 'd) t = { l1 : ('a, 'd) Linear.t; l2 : ('a, 'd) Linear.t }

  let walk c { l1; l2 } =
    let open Nx.Ptree.Walk in
    let l1 = field c "l1" Linear.walk l1 in
    let l2 = field c "l2" Linear.walk l2 in
    { l1; l2 }

  let apply p x =
    let x = Nx.reshape [| (Nx.shape x).(0); 784 |] x in
    Linear.apply p.l2 (Fn.relu (Linear.apply p.l1 x))
end

let model = Nx.Ptree.instantiate (module Model)
```

```output
module Model :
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
val model :
  ((('_weak1, '_weak2, '_weak3) Nx.t, '_weak3) Model.t, '_weak3) Nx.Ptree.t =
  <abstr>
```

## 4. Initializing parameters and optimizer

The parameters are just a value we construct; the optimizer state (Adam's
moments) is a record shaped like the parameters themselves. Both live in a
module too, so that the notebook shows their types rather than every weight.

```ocaml {.run}
let batch_size = 64

module Start = struct
  let params =
    let keys = Nx.Rng.split (Nx.Rng.key 42) in
    Model.{ l1 = Linear.init ~key:keys.(0) ~inputs:784 ~outputs:128;
            l2 = Linear.init ~key:keys.(1) ~inputs:128 ~outputs:10 }

  let st = ref (params, Vega.adam_init model params)
end

open Start
```

```output
val batch_size : int = 64
module Start :
  sig
    val params : (Nx.host Nx.float32_t, Nx.host) Model.t
    val st :
      ((Nx.host Nx.float32_t, Nx.host) Model.t *
       ((Nx.host Nx.float32_t, Nx.host) Model.t, Nx.host) Vega.adam_state)
      ref
  end
```

## 5. Training

The training step is three lines you own: differentiate the loss with
`Rune.value_and_grad`, then apply the optimizer update. The loop is a plain
fold over shuffled minibatches.

```ocaml {.run}
let epochs = 1

let () =
  Nx.Rng.with_key (Nx.Rng.key 42) @@ fun () ->
  let n_train = (Nx.shape x_train).(0) in
  (* The last batch holds the images left over, fewer than batch_size. *)
  let num_batches = (n_train + batch_size - 1) / batch_size in
  for epoch = 1 to epochs do
    let step = ref 0 in
    let order = Nx.Rng.permutation n_train in
    let shuffled t = Nx.take ~axis:0 order t in
    Data.batches2 ~batch_size (shuffled x_train, shuffled y_train)
    |> Seq.iter (fun (x, y) ->
        let params, ostate = !st in
        let loss, grads =
          Rune.value_and_grad model
            (fun p -> Loss.softmax_cross_entropy_sparse (Model.apply p x) y)
            params
        in
        st := Vega.adam_step model ~lr:(Vega.rate 0.001) ostate ~params ~grads;
        incr step;
        Printf.printf "\r  epoch %d  batch %d/%d  loss: %.4f%!" epoch !step
          num_batches (Nx.item [] loss));
    Printf.printf "\n%!";
    let test_acc = Metric.accuracy (Model.apply (fst !st) x_test) y_test in
    Printf.printf "  test_acc: %.2f%%\n%!" (test_acc *. 100.)
  done
```

```output
val epochs : int = 1
  epoch 1  batch 938/938  loss: 0.0362
  test_acc: 95.43%
```

## 6. Evaluating predictions

Let's look at the model's predictions on some test images. For each image we
show the true label and the predicted label.

```ocaml {.run}
let () =
  let images = Nx.reshape [|10; 28; 28; 1|] (Nx.slice [Nx.R (0, 10)] x_test) in
  let logits = Model.apply (fst !st) (Nx.slice [Nx.R (0, 10)] x_test) in
  let pred = Nx.argmax ~axis:1 logits in
  let captions =
    Array.init 10 (fun i ->
      Printf.sprintf "%Ld->%Ld" (Nx.item [i] y_test) (Nx.item [i] pred))
  in
  Format.printf "%a@." Hugin.pp
    Hugin.(
      image ~fx:(dim ~scale:(Scale.band ~wrap:5 ()) ~labels:captions 0) images
      |> title "True and predicted labels of ten test images")
```

![True and predicted labels of ten test images](mnist.figures/5f39c6abefd0727af8ce8d4b2ad8f465.svg)

<!-- quill afba66c37367658e4ce0289ae0c42de9 -->
