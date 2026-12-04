# Low-rank adapters

Fine-tuning changes a trained model for a new task. A low-rank adapter changes one matrix of the model without touching its elements. For a matrix `w` of shape `[m; n]`, an adapter is two factors, `a` of shape `[r; n]` and `b` of shape `[m; r]`, where the rank `r` is small. It stands for the update `s · b · a` of `w`, where the multiplier `s` comes from the rank, so the model computes with the merged matrix `w + s · b · a`. Training changes `a` and `b`, `r · (m + n)` numbers in place of `m · n`, and the model's own arrays stay as they are. Once trained, the update can be merged into `w`, and the model computes as before at no extra cost.

This page follows a small model from its adapters to a merged checkpoint, the steps that the Llama example's fine-tuning program ([`examples/05-llama/finetune.ml`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/05-llama)) takes on Llama. The rules are stated in [`lora.mli`](../lib/lora.mli) and, for files, in [`peft.mli`](../lib/hf/peft.mli).

## A model

The model reads its token table twice: as rows, for the tokens' embeddings, and as the weight of its head, which ties the head to the table. Between the two, each block adds a feed-forward of the stream to it. `model ()` draws its weights from fixed keys, so each call gives the same values:

```ocaml {.run}
#require "kaun"
#require "kaun.hf"
#require "nx"
#require "nx.io"
#require "nx.io.unix"
#require "rune"
#require "vega"
```

```ocaml {.run}
open Kaun

module Tiny = struct
  type ('a, 'd) block = { up : ('a, 'd) Linear.t; down : ('a, 'd) Linear.t }
  type ('a, 'd) t = { tok : ('a, 'd) Embedding.t; blocks : ('a, 'd) block list }

  let walk_block c b =
    let open Nx.Ptree.Walk in
    let up = field c "up" Linear.walk b.up in
    let down = field c "down" Linear.walk b.down in
    { up; down }

  let walk c p =
    let open Nx.Ptree.Walk in
    let tok = field c "tok" Embedding.walk p.tok in
    let blocks = field c "blocks" (list walk_block) p.blocks in
    { tok; blocks }

  let block b x =
    Nx.add x (Linear.apply b.down (Fn.relu (Linear.apply b.up x)))

  let head p h = Linear.apply { Linear.w = p.tok.table; b = None } h

  let logits p ids =
    let embedded = Embedding.apply p.tok ids in
    head p (List.fold_left (fun x b -> block b x) embedded p.blocks)
end

let model () =
  let key i = Nx.Rng.fold_in (Nx.Rng.key 0) i in
  let linear i ~inputs ~outputs =
    Linear.make ~bias:false ~key:(key i) ~inputs ~outputs Nx.float32
  in
  let block i =
    {
      Tiny.up = linear ((2 * i) + 1) ~inputs:8 ~outputs:32;
      down = linear ((2 * i) + 2) ~inputs:32 ~outputs:8;
    }
  in
  {
    Tiny.tok = Embedding.init ~key:(key 0) ~vocab:16 ~dim:8;
    blocks = List.init 2 block;
  }
```

```output
module Tiny :
  sig
    type ('a, 'd) block = {
      up : ('a, 'd) Kaun.Linear.t;
      down : ('a, 'd) Kaun.Linear.t;
    }
    type ('a, 'd) t = {
      tok : ('a, 'd) Kaun.Embedding.t;
      blocks : ('a, 'd) block list;
    }
    val walk_block :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor ->
      ('a, 'c) block -> ('b, 'd) block
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'c) t -> ('b, 'd) t
    val block :
      ((float, 'a, 'b) Nx.t, 'b) block ->
      (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t
    val head :
      ((float, 'a, 'b) Nx.t, 'c) t ->
      (float, 'a, 'b) Nx.t -> (float, 'a, 'b) Nx.t
    val logits :
      ((float, 'a, 'b) Nx.t, 'b) t -> 'b Nx.int64_t -> (float, 'a, 'b) Nx.t
  end
val model : unit -> (Nx.host Nx.float32_t, Nx.host) Tiny.t = <fun>
```

## Adapters

The adapters of a model are the model's own record at another payload: `Lora.t option` at each parameter, `Some` at each matrix that has an adapter and `None` elsewhere. They are a structure, which the transformations, the optimizers and the files take as they take a model. Their description nests `Lora.walk` at each position of the model's structure (`Nx.Ptree.nest`). Like every description it is made where it is used, so a library generic in the device set makes it inside each function (the preamble of [`lora.mli`](../lib/lora.mli)). On this page the first use fixes its dtype and its set:

```ocaml {.run}
let adapters_s = Nx.Ptree.(nest (module Tiny) (option (instantiate (module Lora))))
```

```output
val adapters_s :
  (((('_weak1, '_weak2, '_weak3) Nx.t, '_weak3) Kaun.Lora.t option, '_weak3)
   Tiny.t, '_weak3)
  Nx.Ptree.t = <abstr>
```

`Lora.make` makes them. Its `ranks` function receives each parameter's path and answers the rank of its adapter, or `None`. A function that matches on the path's segments (`Nx.Ptree.Path.segments`) names each matrix by the fields and indices that lead to it, so a field of the same name elsewhere in a model does not match. Here the token table and both projections of every block get rank 2:

```ocaml {.run}
let ranks path =
  match Nx.Ptree.Path.segments path with
  | [ Field "tok"; Field "table" ] -> Some 2
  | [ Field "blocks"; Index _; Field ("up" | "down"); Field "w" ] -> Some 2
  | _ -> None

let adapters m = Lora.make (module Tiny) ~key:(Nx.Rng.key 1) ~ranks Nx.float32 m

let () =
  let shape x = Array.to_list (Array.map string_of_int (Nx.shape x)) in
  Nx.Ptree.fold adapters_s
    (fun path x () ->
      Printf.printf "%s [%s]\n" (Nx.Ptree.Path.to_string path)
        (String.concat "; " (shape x)))
    (adapters (model ()))
    ()
```

```output
val ranks : Nx.Ptree.Path.t -> int option = <fun>
val adapters :
  ((float, 'a, Nx.host) Nx.t, Nx.host) Tiny.t ->
  (((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
   Nx.host)
  Tiny.t = <fun>
tok.table.a [2; 8]
tok.table.b [16; 2]
blocks.0.up.w.a [2; 8]
blocks.0.up.w.b [32; 2]
blocks.0.down.w.a [2; 32]
blocks.0.down.w.b [8; 2]
blocks.1.up.w.a [2; 8]
blocks.1.up.w.b [32; 2]
blocks.1.down.w.a [2; 32]
blocks.1.down.w.b [8; 2]
```

Each `b` starts at zero, so the update `s · b · a` is zero and the adapted model computes what the model computes. Each `a` is drawn uniformly, so the gradient in `b` is not zero at the first step. The factors are at the dtype `make` is given, float32 here. Each adapted matrix's dtype must be exact into it, so float32 factors serve a model at float32 or narrower (`Lora.make`, in the Constructors section of [`lora.mli`](../lib/lora.mli)).

## Adapting a model

`Lora.adapted` puts, in the place of each matrix that has an adapter, an adapted matrix: a value that keeps the matrix, its adapter and its multiplier. The scale gives the multiplier from the rank, and `Alpha 4.` gives `4 / r`. Two functions read an adapted matrix, and each adds the adapter's part to its read: `Linear.apply`, which adds `s · (x @ aᵀ) @ bᵀ` to `x @ wᵀ`, and `Embedding.apply`, which adds the adapter's rows. The model's forward pass reads every matrix through one of the two, the tied head through `Linear.apply`, so it runs unchanged on the adapted model:

```ocaml {.run}
let scale = Lora.Alpha 4.

let ids =
  Nx.create Nx.int64 [| 2; 6 |] (Array.init 12 (fun i -> Int64.of_int (i mod 4)))

let gap x y = Nx.item [] (Nx.max (Nx.abs (Nx.sub x y)))

let () =
  let m = model () in
  let adapted = Lora.adapted (module Tiny) ~scale m (adapters m) in
  Printf.printf "%g\n" (gap (Tiny.logits adapted ids) (Tiny.logits m ids))
```

```output
val scale : Kaun.Lora.scale = Lora.Alpha 4.
val ids : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t =
  int64 [2; 6]
  [[0, 1, 2, 3, 0, 1],
   [2, 3, 0, 1, 2, 3]]
val gap : ('a, 'b, 'c) Nx.t -> ('a, 'b, 'c) Nx.t -> 'a = <fun>
0
```

Every other operation on an adapted matrix raises, with a message that names the matrix and what to do. A forward pass that reads a matrix in another way, as a transpose, must be written as one of the two reads, or give the matrix no adapter:

```ocaml {.run}
let () =
  let m = model () in
  let adapted = Lora.adapted (module Tiny) ~scale m (adapters m) in
  try ignore (Nx.transpose adapted.tok.table)
  with Invalid_argument message -> print_endline message
```

```output
Nx.transpose: tok.table is a matrix adapted by Kaun.Lora.adapted, which only Kaun.Linear.apply and Kaun.Embedding.apply read; compute it with Kaun.Lora.merged, or give a transformation the adapters and call Kaun.Lora.adapted in its function
```

## Training

A training objective takes the adapters and makes the adapted model from them, inside the function that `Rune.value_and_grad` differentiates. The model is a value the objective captures, so it receives no gradient, and the optimizer steps the adapters alone. An adapted model made outside the differentiated function reads adapters the differentiation does not track, and their gradient is zero, with no error (the Under transformations section of [`lora.mli`](../lib/lora.mli)).

The step below compiles the whole update with `Rune.jit`: the loss and its gradient, then `Vega.adamw_step`. The training state, the adapters and the optimizer's state, is the step's argument and its result. The step takes it donated (`Nx.Ptree.donate`), so the compiled program may write the new state into the old one's memory, and the caller must not read the old state after the call. Each block is staged by `Rune.remat`: the backward pass keeps each block's input and computes the rest of the block again, which trades computation for memory. The adapted block is the staged function's capture, and its factors still reach the differentiation, since the adapted model was made from the differentiated argument:

```ocaml {.run}
let state_s = Nx.Ptree.pair adapters_s (Vega.adam_ptree adapters_s)

let staged p ids =
  let stage x b =
    Rune.remat Nx.Ptree.(tensor @-> returns tensor) (Tiny.block b) x
  in
  Tiny.head p (List.fold_left stage (Embedding.apply p.Tiny.tok ids) p.blocks)

let step m =
  let lr = Vega.rate 1e-2 in
  let loss ids labels a =
    let p = Lora.adapted (module Tiny) ~scale m a in
    Loss.softmax_cross_entropy_sparse (staged p ids) labels
  in
  let train (a, opt) ids labels =
    let l, grads = Rune.value_and_grad adapters_s (loss ids labels) a in
    let a, opt = Vega.adamw_step adapters_s ~lr opt ~params:a ~grads in
    ((a, opt), l)
  in
  let compiled =
    Rune.jit
      Nx.Ptree.(state_s @-> tensor @-> tensor @-> returns (pair state_s tensor))
      train
  in
  fun s ids labels -> compiled (Nx.Ptree.donate state_s s) ids labels
```

```output
val state_s :
  ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
    Nx.host)
   Tiny.t *
   ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t
     option, Nx.host)
    Tiny.t, Nx.host)
   Vega.adam_state, Nx.host)
  Nx.Ptree.t = <abstr>
val staged :
  ((float, 'a, 'b) Nx.t, 'b) Tiny.t -> 'b Nx.int64_t -> (float, 'a, 'b) Nx.t =
  <fun>
val step :
  ((float, 'a, Nx.host) Nx.t, Nx.host) Tiny.t ->
  (((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
   Nx.host)
  Tiny.t *
  ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
    Nx.host)
   Tiny.t, Nx.host)
  Vega.adam_state ->
  Nx.host Nx.int64_t ->
  Nx.host Nx.int64_t ->
  ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
    Nx.host)
   Tiny.t *
   ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t
     option, Nx.host)
    Tiny.t, Nx.host)
   Vega.adam_state) *
  (float, 'a, Nx.host) Nx.t = <fun>
```

The task here is to predict the next token of a sequence that repeats every four tokens. The labels are the tokens one position on. `fit m n` runs `n` steps from fresh adapters and gives the last state and each step's loss:

```ocaml {.run}
let labels =
  Nx.create Nx.int64 [| 2; 6 |]
    (Array.init 12 (fun i -> Int64.of_int ((i + 1) mod 4)))

let fit m n =
  let step = step m in
  let a = adapters m in
  let rec go s k losses =
    if k = n then (s, List.rev losses)
    else
      let s, l = step s ids labels in
      go s (k + 1) (Nx.item [] l :: losses)
  in
  go (a, Vega.adamw_init adapters_s a) 0 []

let () =
  let _, losses = fit (model ()) 30 in
  List.iteri
    (fun k l -> if (k + 1) mod 10 = 0 then Printf.printf "step %d: loss %.2f\n" (k + 1) l)
    losses
```

```output
val labels : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t =
  int64 [2; 6]
  [[1, 2, 3, 0, 1, 2],
   [3, 0, 1, 2, 3, 0]]
val fit :
  ((float, 'a, Nx.host) Nx.t, Nx.host) Tiny.t ->
  int ->
  ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t option,
    Nx.host)
   Tiny.t *
   ((((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Kaun.Lora.t
     option, Nx.host)
    Tiny.t, Nx.host)
   Vega.adam_state) *
  float list = <fun>
step 10: loss 1.95
step 20: loss 0.91
step 30: loss 0.42
```

## Saving and resuming

The state is a structure, so `Nx_io.Archive.of_value` names its arrays by their paths and `Nx_io.Safetensors.encode` writes them. `Nx_io.Archive.to_value` reads them back into a state of the same ranks, which `like` gives. The optimizer's state holds its step counter as an array, so a run resumed from the file takes the step that a run that never stopped would take next, with the same numbers. The Llama program picks its next batch from that counter. The files of this page go to temporary directories, which `with_dir` removes after use:

```ocaml {.run}
let with_dir f =
  let dir = Filename.temp_dir "tiny" "" in
  let remove () =
    Array.iter (fun n -> Sys.remove (Filename.concat dir n)) (Sys.readdir dir);
    Sys.rmdir dir
  in
  Fun.protect ~finally:remove (fun () -> f dir)

let () =
  let m = model () in
  let state, _ = fit m 30 in
  with_dir @@ fun dir ->
  let path = Filename.concat dir "state.safetensors" in
  Nx_io_unix.save path
    (Nx_io.Safetensors.encode (Nx_io.Archive.of_value state_s state))
  |> Result.error_to_failure;
  let fresh = adapters m in
  let like = (fresh, Vega.adamw_init adapters_s fresh) in
  let _, opt =
    Nx_io.Archive.to_value state_s ~like
      (Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure)
  in
  Printf.printf "resumed after step %ld\n" (Nx.item [] opt.step)
```

```output
val with_dir : (string -> 'a) -> 'a = <fun>
resumed after step 30
```

## PEFT files

PEFT's directories hold adapters for a checkpoint's modules, named as the checkpoint names its layers, as `"model.layers.0.mlp.up_proj"`, whose weight is the entry `"model.layers.0.mlp.up_proj.weight"`. A model's map from its paths to those modules (`Kaun_hf.Peft.target`) belongs beside its importer, since the importer reads the same names. A table that the model also reads as its head is `Tied`. PEFT keeps an adapter for each of the two modules, and the model keeps one (`target`, in the Types section of [`peft.mli`](../lib/hf/peft.mli)):

```ocaml {.run}
let module_name i m = Printf.sprintf "model.layers.%d.mlp.%s_proj" i m

let targets path =
  match Nx.Ptree.Path.segments path with
  | [ Field "tok"; Field "table" ] ->
      Some
        (Kaun_hf.Peft.Tied { embedding = "model.embed_tokens"; head = "lm_head" })
  | [ Field "blocks"; Index i; Field (("up" | "down") as m); Field "w" ] ->
      Some (Kaun_hf.Peft.Linear (module_name i m))
  | _ -> None
```

```output
val module_name : int -> string -> string = <fun>
val targets : Nx.Ptree.Path.t -> Kaun_hf.Peft.target option = <fun>
```

`Kaun_hf.Peft.of_adapters` gathers the adapters under their modules, on the host, in a record that `Kaun_hf.Peft.save` writes. Every other field of that record comes from the record it is given: `Kaun_hf.Peft.empty ~scale` for adapters trained from scratch, as here, and the record `load` read for adapters trained from a directory, whose base parameters the written directory then keeps. `Kaun_hf.Peft.load` reads a directory back, and `Kaun_hf.Peft.to_adapters` places its factors at a model's matrices. A directory that PEFT wrote loads the same way, and `Lora.adapted` takes its adapters with the scale it records, `file.scale`. A model built from a directory's adapters reads its base parameters too, by `Kaun_hf.Peft.with_base` (the Models section of [`peft.mli`](../lib/hf/peft.mli)):

```ocaml {.run}
let () =
  let m = model () in
  let (trained, _), _ = fit m 30 in
  with_dir @@ fun dir ->
  Kaun_hf.Peft.save dir
    (Kaun_hf.Peft.of_adapters (module Tiny) ~targets
       (Kaun_hf.Peft.empty ~scale) trained);
  List.iter print_endline (List.sort compare (Array.to_list (Sys.readdir dir)));
  let file = Kaun_hf.Peft.load Nx.float32 dir in
  let loaded = Kaun_hf.Peft.to_adapters (module Tiny) ~targets file m in
  let logits a = Tiny.logits (Lora.adapted (module Tiny) ~scale:file.scale m a) ids in
  Printf.printf "%g\n" (gap (logits loaded) (logits trained))
```

```output
adapter_config.json
adapter_model.safetensors
0
```

## Merging

`Lora.merged` replaces each adapted matrix by its merged matrix, `w + s · b · a`, and gives a model without adapters. In exact arithmetic it computes what the adapted model computes. In floats the two round differently, each read as the functions that compose it round (the Agreement section of [`lora.mli`](../lib/lora.mli)). These logits reach about 20, where float32's numbers lie 2e-6 apart, so `1e-5` allows a difference of five of float32's steps. A merge without an adapter differs from the adapted model by that adapter's whole update:

```ocaml {.run}
let () =
  let m = model () in
  let (trained, _), _ = fit m 30 in
  let adapted = Lora.adapted (module Tiny) ~scale m trained in
  let merged = Lora.merged (module Tiny) adapted in
  let gap = gap (Tiny.logits merged ids) (Tiny.logits adapted ids) in
  Printf.printf "within 1e-5: %b\n" (gap < 1e-5)
```

```output
within 1e-5: true
```

A checkpoint too large to hold twice is merged in its files, one file at a time. `Kaun_hf.Peft.merge_files` takes the model's map and a value of its structure, as `to_adapters` does, so it knows which table a head reads. It checks every module and every file's header first, then writes each file under its name with its metadata, so the checkpoint's index and configuration serve unchanged (the Merging a checkpoint section of [`peft.mli`](../lib/hf/peft.mli)).

The model's importer reads a checkpoint's entries by name, and `entries` names the model's arrays as the importer reads them. The model is written as a checkpoint of two files, merged into another directory, and read back. The merged model computes the adapted model's logits, within the bound above:

```ocaml {.run}
let of_file weights =
  let w name = Nx_io.Archive.float Nx.float32 (name ^ ".weight") weights in
  let block i =
    {
      Tiny.up = { Linear.w = w (module_name i "up"); b = None };
      down = { Linear.w = w (module_name i "down"); b = None };
    }
  in
  {
    Tiny.tok = { Embedding.table = w "model.embed_tokens" };
    blocks = List.init 2 block;
  }

let entries p =
  let weight name x = (name ^ ".weight", Nx.P x) in
  let block i (b : _ Tiny.block) =
    [ weight (module_name i "up") b.up.w; weight (module_name i "down") b.down.w ]
  in
  weight "model.embed_tokens" p.Tiny.tok.table
  :: List.concat (List.mapi block p.blocks)

let () =
  let m = model () in
  let (trained, _), _ = fit m 30 in
  with_dir @@ fun src ->
  with_dir @@ fun out ->
  let first (name, _) = String.starts_with ~prefix:"model.layers.0." name in
  let one, two = List.partition first (entries m) in
  let write (file, entries) =
    let path = Filename.concat src file in
    Nx_io_unix.save path
      (Nx_io.Safetensors.encode ~metadata:[ ("format", "pt") ]
         (Nx_io.Archive.of_list entries))
    |> Result.error_to_failure;
    path
  in
  let files =
    List.map write
      [ ("model-00001-of-00002.safetensors", one);
        ("model-00002-of-00002.safetensors", two) ]
  in
  let t = Kaun_hf.Peft.of_adapters (module Tiny) ~targets (Kaun_hf.Peft.empty ~scale) trained in
  Kaun_hf.Peft.merge_files (module Tiny) ~targets t m files out;
  let read f =
    let path = Filename.concat out (Filename.basename f) in
    Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure
  in
  let merged = of_file (Nx_io.Archive.union (List.map read files)) in
  let adapted = Lora.adapted (module Tiny) ~scale m trained in
  let gap = gap (Tiny.logits merged ids) (Tiny.logits adapted ids) in
  Printf.printf "within 1e-5: %b\n" (gap < 1e-5)
```

```output
val of_file :
  'a Nx_io.Archive.t -> ((float, Nx.Dtype.float32_elt, 'a) Nx.t, 'b) Tiny.t =
  <fun>
val entries : (('a, 'b, 'c) Nx.t, 'd) Tiny.t -> (string * 'c Nx.packed) list =
  <fun>
within 1e-5: true
```

The Llama example's `finetune.exe --merged DIR` makes the same call on Llama's files, with `Llama.targets`, the map beside its importer.

## Next steps

- [Training](03-training.md): the training step without adapters
- [Saving and Pretrained Weights](04-saving-and-pretrained.md): names, files and importers

<!-- quill 8c1d995de5283527a711a43c22a18c3a -->
