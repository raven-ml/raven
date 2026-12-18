# Saving and pretrained weights

A trained model is a set of tensors. Saving writes them to a file, each under a name, and loading reads them back into the program's values. A kaun model is a record with a structure, an `Nx.Ptree.t`, and the structure names every tensor of the record, so it is all that saving and loading need. Files are [SafeTensors](https://huggingface.co/docs/safetensors/), which `nx.io` reads and writes as an `Nx_io.Archive.t`: an immutable collection of tensors keyed by distinct, non-empty names. Weights published by others have their own names and layouts, and an ordinary function reads them by name into the model's record. This guide covers both.

## Names

The structure that the transformations and optimizers take, `Nx.Ptree.instantiate (module Mlp)`, names each tensor by its path, the fields that lead to it joined by `"."`:

```ocaml {.run}
#require "kaun"
#require "vega"
#require "nx"
#require "nx.io"
#require "nx.io.unix"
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
```

Each layer's `walk` names its own fields (`w`, and `b` when the layer has a bias), so `mlp`'s tensors are `l1.w`, `l1.b`, `l2.w` and `l2.b`. A list element adds its index, so a model's third block is under `blocks.2`. An archive puts a whole structure under a prefix: `Nx_io.Archive.of_value ~prefix:"model" mlp` names the same tensors `model.l1.w`, ..., `model.l2.b`. Tensors may have different dtypes: each keeps its own in the file, and loading checks it. A tensor of a fixed type, walked with `Nx.Ptree.Walk.tensor`, is saved like the others.

## Saving and loading

`Nx_io.Archive.of_value` turns a value into the archive of its tensors, and `Nx_io.Safetensors.encode` writes it. Reading back takes a value of the same shape, which a restart already holds: `Nx_io.Archive.to_value ~like` replaces its tensors with the archive's entries of the same names. `like` supplies the record, the list lengths, the options that are present, and each tensor's dtype, shape and placement, where the entry is placed; its tensors' elements are not read:

```ocaml {.run}
let () =
  let init () =
    let keys = Nx.Rng.split (Nx.Rng.key 0) in
    {
      Mlp.l1 = Linear.init ~key:keys.(0) ~inputs:4 ~outputs:8;
      l2 = Linear.init ~key:keys.(1) ~inputs:8 ~outputs:2;
    }
  in
  let params = init () in

  let path = Filename.temp_file "kaun-doc" ".safetensors" in
  Nx_io_unix.save path
    (Nx_io.Safetensors.encode (Nx_io.Archive.of_value ~prefix:"model" mlp params))
  |> Result.error_to_failure;

  let file =
    Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure
  in
  List.iter print_endline (Nx_io.Archive.names file);
  (* model.l1.b, model.l1.w, model.l2.b, model.l2.w *)

  let restored = Nx_io.Archive.to_value ~prefix:"model" mlp ~like:(init ()) file in

  (* The restored parameters equal the saved ones. *)
  let x = Nx.Rng.normal ~key:(Nx.Rng.key 1) Nx.float32 [| 2; 4 |] in
  let d = Nx.max (Nx.abs (Nx.sub (Mlp.apply params x) (Mlp.apply restored x))) in
  Printf.printf "max difference: %g\n" (Nx.item [] d)
```

```output
model.l1.b
model.l1.w
model.l2.b
model.l2.w
max difference: 0
```

A value owns the names under its prefix, `model` here, and every name when it has none. Within them, reading back is strict, and fails with `Failure`, naming the entry, before any tensor is read:

- when a tensor of `like` has no entry;
- when an entry has another dtype or shape, as in `model.l1.w: shape [4; 8] in the archive, [8; 4] asked for`;
- when an entry is named by no tensor of `like`: a model of 12 blocks refuses a file of 24, since `model.blocks.12.w` names nothing.

Nothing is converted: `like` states the dtype it expects, so a restart that names the wrong dtype fails instead of narrowing its state.

## The rule about files

Loading reads the file's header. Where the system can map the file, each aligned entry is a host value over the file's pages, read when it is first used. Loading a 2.5 GB file takes milliseconds and allocates nothing.

**A file must not change while a tensor read from it is alive.** Truncating or rewriting it in place changes the tensors' values or kills the process. Replace a file by writing a new one and renaming it over the old one, which is what `Nx_io_unix.save` does: saving over the path you loaded from is safe. `Nx.copy` gives a tensor that no longer depends on its file. The file stays mapped until the garbage collector has collected the last tensor over it, which can be later than the last use; on Windows it cannot be deleted until then. Keep weight files on a local disk.

## One file, several sections

Entries outside a value's prefix are ignored, so one file holds model parameters and optimizer state side by side, each under its own prefix, and `Nx_io.Archive.union` puts their archives together. An optimizer state is a structure too, `Vega.adam_ptree mlp`, whose tensors are `mu.l1.w`, ..., `nu.l2.b` and `step`. Saving and restoring the full training state:

```ocaml {.run}
let () =
  let init () =
    let keys = Nx.Rng.split (Nx.Rng.key 0) in
    {
      Mlp.l1 = Linear.init ~key:keys.(0) ~inputs:4 ~outputs:8;
      l2 = Linear.init ~key:keys.(1) ~inputs:8 ~outputs:2;
    }
  in
  let params = init () in
  let ostate = Vega.adam_init mlp params in
  let optim = Vega.adam_ptree mlp in

  let path = Filename.temp_file "kaun-doc" ".safetensors" in
  Nx_io_unix.save path
    (Nx_io.Safetensors.encode
       (Nx_io.Archive.union
          [
            Nx_io.Archive.of_value ~prefix:"model" mlp params;
            Nx_io.Archive.of_value ~prefix:"optim" optim ostate;
          ]))
  |> Result.error_to_failure;

  (* Resuming: each section is read with its own structure. *)
  let file =
    Nx_io_unix.load path Nx_io.Safetensors.decode |> Result.error_to_failure
  in
  let like = init () in
  let params = Nx_io.Archive.to_value ~prefix:"model" mlp ~like file in
  let ostate =
    Nx_io.Archive.to_value ~prefix:"optim" optim
      ~like:(Vega.adam_init mlp like) file
  in
  ignore params;
  Printf.printf "resumed at step %d\n" (Int32.to_int (Nx.item [] ostate.step))
```

```output
resumed at step 0
```

The optimizer moments are named after the model's paths because their structure nests the model's. `Batch_norm` running statistics are saved the same way, under their own prefix, with `Nx.Ptree.instantiate (module Batch_norm.Stats)`. A training state saved as one value is described part by part with `Nx.Ptree.record`, so its paths are `params.…` and `opt.mu.…`; see [Writing structures](../../nx/doc/06-structures.md).

A section can be read into part of a model. A classifier saved under `model`, with fields `backbone` and `head`, gives its backbone to a new model through `Nx_io.Archive.to_value ~prefix:"model.backbone" backbone`: that value owns the names under `model.backbone`, and the old head's entries are left alone.

## Pretrained weights

Weights produced elsewhere are named and laid out by their exporter's conventions. Two functions read one entry by name:

- `Nx_io.Archive.tensor ~shape dtype name a` is the entry, which must have that shape and dtype. It is returned as stored, unread in its file.
- `Nx_io.Archive.float ~shape dtype name a` is a `float16`, `bfloat16`, `float32` or `float64` entry at `dtype`, itself one of those four: the entry as stored when it already has `dtype`, and its cast otherwise, which allocates that tensor. Any other entry is refused.

Both raise `Failure` naming the entry when it is missing or has another shape, so a configuration that disagrees with the file fails at import, before any computation. Bytes are never reinterpreted: only `float` converts. Block-quantised and packed weights are read with `tensor Nx.uint8`, and can sit in the same record as float tensors, since each field's type is the dtype passed for it.

An importer has the outline of the function that initializes the model, with a name in the file where that one has an initializer. Here is a two-layer network whose file stores each weight as `[outputs; inputs]`, `Linear`'s layout:

```ocaml {.run}
let mlp_of_file dt weights =
  let linear ~inputs ~outputs name =
    {
      Linear.w =
        Nx_io.Archive.float ~shape:[| outputs; inputs |] dt (name ^ ".weight")
          weights;
      b =
        Some
          (Nx_io.Archive.float ~shape:[| outputs |] dt (name ^ ".bias") weights);
    }
  in
  {
    Mlp.l1 = linear ~inputs:4 ~outputs:8 "encoder.fc1";
    l2 = linear ~inputs:8 ~outputs:2 "encoder.fc2";
  }

let () =
  let weights =
    Nx_io.Archive.of_list
      [
        ("encoder.fc1.weight", Nx.P (Nx.ones Nx.float32 [| 8; 4 |]));
        ("encoder.fc1.bias", Nx.P (Nx.zeros Nx.float32 [| 8 |]));
        ("encoder.fc2.weight", Nx.P (Nx.ones Nx.float32 [| 2; 8 |]));
        ("encoder.fc2.bias", Nx.P (Nx.zeros Nx.float32 [| 2 |]));
      ]
  in
  let params = mlp_of_file Nx.float32 weights in
  let y = Mlp.apply params (Nx.ones Nx.float32 [| 1; 4 |]) in
  Printf.printf "%g\n" (Nx.item [ 0; 0 ] y)
```

```output
val mlp_of_file :
  (float, 'a) Nx.dtype ->
  'b Nx_io.Archive.t -> ((float, 'a, 'b) Nx.t, 'c) Mlp.t = <fun>
32
```

Each name is written at the field it fills. A rename is a different string at the field, a weight stored `[inputs; outputs]` is read through `Nx.matrix_transpose`, and a fused tensor is cut with `Nx.split`; both are views. Structure comes from the configuration and the dtype is an argument: at the file's own dtype every tensor is the file's entry and nothing is copied, and at another one each is cast as it is read. An importer allocates no model to start from. An importer that ties two weights binds the tensor once and uses it twice.

## Placing weights on a device

A loaded archive holds host values. `Nx.place p x` is `x` at the placement `p` of a device set, a value with the same elements; the source is unchanged. A set is minted from rig devices with `Nx.devices`, as `module Gpu = (val Nx.devices [ gpu ])` for the GPU `Rig.open_ (Rig_metal.gpu 0)` opens, and its brand types every value placed there, so a model on the GPU cannot be mixed with host values by mistake. A GPU set computes under `Rune.jit`: prefill, decode and any other compiled function over the placed model read its arrays in place and share one copy. A set minted with `~kernels` naming a kernel library that computes on its GPUs, such as `(module Nx_metal)` from nx.metal, also computes outside a compiled function (the `devices` doc in [`nx.mli`](../../nx/lib/nx.mli)). An importer places each leaf as it builds it:

```ocaml {.run}
let mlp_of_file at dt weights =
  let place x = Nx.place at x in
  let linear ~inputs ~outputs name =
    let float ~shape leaf =
      Nx_io.Archive.float ~shape dt (name ^ leaf) weights
    in
    {
      Linear.w = place (float ~shape:[| outputs; inputs |] ".weight");
      b = Some (place (float ~shape:[| outputs |] ".bias"));
    }
  in
  {
    Mlp.l1 = linear ~inputs:4 ~outputs:8 "encoder.fc1";
    l2 = linear ~inputs:8 ~outputs:2 "encoder.fc2";
  }
```

```output
val mlp_of_file :
  'a Nx.Placement.t ->
  (float, 'b) Nx.dtype ->
  'c Nx_io.Archive.t -> ((float, 'b, 'a) Nx.t, 'd) Mlp.t = <fun>
```

Each leaf is read, cast if asked and placed before the next is touched, so the host holds at most one leaf's cast at a time and the model ends up as one copy, on the device. Placing on the GPU set is `mlp_of_file Gpu.on dt weights`, and keeping it on the host `mlp_of_file Nx.Host.on dt weights`. The examples' importers take the placement as a function of each leaf's role (a column or row projection, or experts) and of the axis that role's cut runs along in the leaf, so a placement that splits a model over several devices can cut each weight where it belongs. One device is `fun _ ~axis:_ -> p`. Their cache builders take the same function, with a `Kv_heads` role for the pools. Outside a compiled function, a GPU set without kernels computes nothing, so cast each leaf on the host and place its final form, or mint the set with kernels where its GPUs have them.

## Fetching from the Hub: kaun.hf

The `kaun.hf` library fetches files from [HuggingFace Hub](https://huggingface.co) repositories into a local cache and loads a model's SafeTensors weights, single-file or sharded, as an `Nx_io.Archive.t`. Downloading shells out to `curl` (it must be on `PATH`). A download is written beside its cache path and renamed once complete, and cached files are served without touching the network. A file is cached once per commit: a branch or tag name is resolved to its commit the first time it is used, and stands for that commit afterwards, offline included. The commit is kept in the cache's `repo/refs/name` file; delete it to follow the branch forward. A directory `repo/name/` that an earlier cache kept under a name is read only offline, before the name is resolved: online its files are fetched again at the name's commit, after which the directory can be deleted. To keep its files instead, move them to `repo/commit/` and write `commit` to `repo/refs/name`, `commit` being the one they were fetched at.

```ocaml
let weights = Kaun_hf.load_safetensors "gpt2" in
List.iter print_endline (Nx_io.Archive.names weights)
(* h.0.attn.c_attn.bias, h.0.attn.c_attn.weight, ..., wte.weight *)
```

For a checkpoint on disk, `Kaun_hf.local_safetensors dir` gives the same archive. If `dir` holds a `model.safetensors.index.json`, each tensor comes from the shard the index names for it. Otherwise the weights come from `model.safetensors`. See “Loading models” in [`kaun_hf.mli`](../lib/hf/kaun_hf.mli).

`Kaun_hf.load_config` fetches and parses the repository's `config.json`, from which an example builds its configuration record.

## The GPT-2 story

[`examples/04-gpt2`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/04-gpt2) runs the whole pipeline: it defines GPT-2 as a record of kaun layers, loads the real weights, and generates text. Its importer is about fifty lines and differs from the two-layer one above in two ways: the file stores its weights `[inputs; outputs]`, as GPT-2's `Conv1D` layers hold them, so its `linear` reads each through `Nx.matrix_transpose`; and it stores each block's query, key and value projections as one `c_attn` tensor of shape `[n_embd; 3 * n_embd]`, where the model has three `Linear` layers. `Nx.split` cuts the fused weight and bias into three views:

```ocaml
let fused = linear ~inputs:d ~outputs:(3 * d) (at "attn.c_attn") in
let q, k, v =
  match
    List.map2
      (fun w b -> { Linear.w; b = Some b })
      (Nx.split ~axis:0 3 fused.w)
      (Nx.split ~axis:0 3 (Option.get fused.b))
  with
  | [ q; k; v ] -> (q, k, v)
  | _ -> assert false
in
```

Entries the model does not use, such as attention mask buffers, are never read. The whole load is:

```ocaml
let cfg = Gpt2.config_of_json (Kaun_hf.load_config "gpt2") in
let params = Gpt2.of_hf cfg Nx.float32 (Kaun_hf.load_safetensors "gpt2")
```

There is no per-architecture loader in the library. [`examples/05-llama`](https://github.com/raven-ml/raven/tree/main/packages/kaun/examples/05-llama) imports Llama 3.2 the same way, each projection as the file stores it, and its `--dtype` defaults to the file's `bfloat16`, so the default run casts nothing.

## Next steps

- [PyTorch Comparison](05-pytorch-comparison.md): `state_dict`, `torch.save`, and `from_pretrained` in kaun terms
- [Layers and Models](02-layers-and-models.md): where the names come from

<!-- quill cdd1ec1ed229515894bf3cc88252f2ae -->
