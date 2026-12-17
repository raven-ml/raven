# Structures

A model, an optimizer state or a decoding cache is an ordinary OCaml record of arrays. `Nx.Ptree` lets code that knows nothing about your record walk its arrays: gradients, optimizer updates, saved files, dtype casts, placement and compiled functions all work on it once the record has a `walk`. This page shows how to write that function, how to use the structure it defines, and how to test it.

## A record is one function

A structure is a module with a type `('a, 'd) t` and one function, `walk`, whose parameter `'a` marks where the arrays go. The second parameter, `'d`, is the device set of the record's arrays of a fixed type; a record whose every array is at `'a` ignores it. A dense layer holds a weight and an optional bias:

```ocaml {.run}
#require "nx"
```

```ocaml {.run}
module Linear = struct
  type ('a, _) t = { w : 'a; b : 'a option }

  let walk c { w; b } =
    let open Nx.Ptree.Walk in
    let w = field c "w" leaf w in
    let b = field c "b" (option leaf) b in
    { w; b }
end
```

```output
module Linear :
  sig
    type ('a, _) t = { w : 'a; b : 'a option; }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'e) t -> ('b, 'f) t
  end
```

`walk` visits each part of the value once with a cursor `c` and rebuilds the value from what each walk returns:

- `field c "w" walk x` walks `x` under the name `"w"`;
- `leaf` walks a position of the type's parameter;
- `option leaf` walks an optional part, and records whether it is present.

Every other operation of `Nx.Ptree` runs this function, so they all visit the parts in the order it gives. A record literal evaluates its fields in an order OCaml leaves unspecified, which is why the fields are walked in a sequence of `let`s.

`leaf` turns the parameter's type from the cursor's input to its output, so the compiler rejects a `walk` that forgets a field of type `'a`: the record it rebuilds would not have type `('b, _) t`.

## Using a structure

`Nx.Ptree.instantiate` fixes the parameter to arrays and gives a description, a value that transformations, optimizers and saving take. A description is at one dtype and one device set, which its first use fixes:

```ocaml {.run}
let linear = Nx.Ptree.instantiate (module Linear)

let layer =
  { Linear.w = Nx.ones Nx.float32 [| 2; 3 |]; b = Some (Nx.zeros Nx.float32 [| 2 |]) }
```

```output
val linear :
  ((('_weak1, '_weak2, '_weak3) Nx.t, '_weak3) Linear.t, '_weak3) Nx.Ptree.t =
  <abstr>
val layer : ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, 'a) Linear.t =
  {Linear.w = float32 [2; 3]
              [[1, 1, 1],
               [1, 1, 1]];
   b = Some float32 [2] [0, 0]}
```

`Nx.Ptree.map`, `map2` and `fold` pass every array its path. The function is polymorphic in the dtype, since the arrays of one value may have different dtypes:

```ocaml {.run}
Nx.Ptree.fold linear
  (fun path t acc -> (Nx.Ptree.Path.to_string path, Nx.numel t) :: acc)
  layer []
```

```output
- : (string * int) list = [("b", 2); ("w", 6)]
```

A path is a list of segments, `Field name` for a named part and `Index i` for a numbered one. `Path.to_string` joins them with `"."`, which is the name of the array in a saved file (see [Input/Output](04-io.md)).

## Nesting, lists and options

A record of layers walks each layer with the layer's own `walk`, so each path starts with the field name. `list` walks a list's elements at `Index 0`, `Index 1`, ... and records its length:

```ocaml {.run}
module Mlp = struct
  type ('a, 'd) t = { layers : ('a, 'd) Linear.t list; out : ('a, 'd) Linear.t }

  let walk c { layers; out } =
    let open Nx.Ptree.Walk in
    let layers = field c "layers" (list Linear.walk) layers in
    let out = field c "out" Linear.walk out in
    { layers; out }
end

let mlp = Nx.Ptree.instantiate (module Mlp)

let dense ?(bias = true) inputs outputs =
  {
    Linear.w = Nx.ones Nx.float32 [| outputs; inputs |];
    b = (if bias then Some (Nx.zeros Nx.float32 [| outputs |]) else None);
  }

let params =
  { Mlp.layers = [ dense 4 8; dense 8 8 ]; out = dense ~bias:false 8 2 }
```

```output
module Mlp :
  sig
    type ('a, 'd) t = {
      layers : ('a, 'd) Linear.t list;
      out : ('a, 'd) Linear.t;
    }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'e) t -> ('b, 'f) t
  end
val mlp :
  ((('_weak4, '_weak5, '_weak6) Nx.t, '_weak6) Mlp.t, '_weak6) Nx.Ptree.t =
  <abstr>
val dense :
  ?bias:bool ->
  int -> int -> ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, 'a) Linear.t =
  <fun>
val params : ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, 'a) Mlp.t =
  {Mlp.layers =
    [{Linear.w =
       float32 [8; 4]
       [[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]];
      b = Some float32 [8] [0, 0, 0, 0, 0, 0, 0, 0]};
     {Linear.w =
       float32 [8; 8]
       [[1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1]];
      b = Some float32 [8] [0, 0, 0, 0, 0, 0, 0, 0]}];
   out =
    {Linear.w =
      float32 [2; 8]
      [[1, 1, 1, 1, 1, 1, 1, 1],
       [1, 1, 1, 1, 1, 1, 1, 1]];
     b = None}}
```

Its arrays are at `layers.0.w`, `layers.0.b`, `layers.1.w`, `layers.1.b` and `out.w`.

## Masks and plans by path

A path's segments are a variant, so a per-array decision is a pattern match. Freezing the first layer zeroes its gradients:

```ocaml {.run}
let frozen path =
  match Nx.Ptree.Path.segments path with
  | Nx.Ptree.Path.Field "layers" :: Index 0 :: _ -> true
  | _ -> false

let masked grads =
  Nx.Ptree.map mlp (fun path g -> if frozen path then Nx.zeros_like g else g) grads
```

```output
val frozen : Nx.Ptree.Path.t -> bool = <fun>
val masked :
  (('_weak4, '_weak5, '_weak6) Nx.t, '_weak6) Mlp.t ->
  (('_weak4, '_weak5, '_weak6) Nx.t, '_weak6) Mlp.t = <fun>
```

`Nx.Ptree.map2` zips two values of one structure. It raises when they differ, naming the first path where they do and what each value holds there:

```ocaml {.run .fails}
let no_bias = { params with Mlp.out = dense 8 2 } in
Nx.Ptree.map2 mlp (fun _ a _ -> a) params no_bias
```

```error
Exception:
Invalid_argument
 "Nx.Ptree.map2: out.b: None in the first value, Some in the second".
```

## Changing the payload

`walk` also changes what the parameter's positions hold, which is how a model is cast and how metadata shaped like the model is built. These operations take the structure's module, since only a module names the type constructor:

```ocaml {.run}
let half = Nx.Ptree.cast (module Mlp) Nx.float16 params

let sizes = Nx.Ptree.Payload.map (module Mlp) (fun _ t -> Nx.numel t) params
(* sizes : (int, Nx.host) Mlp.t *)
```

```output
val half : ((float, Nx.Dtype.float16_elt, Nx.host) Nx.t, Nx.host) Mlp.t =
  {Mlp.layers =
    [{Linear.w =
       float16 [8; 4]
       [[1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]];
      b = Some float16 [8] [0, 0, 0, 0, 0, 0, 0, 0]};
     {Linear.w =
       float16 [8; 8]
       [[1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1]];
      b = Some float16 [8] [0, 0, 0, 0, 0, 0, 0, 0]}];
   out =
    {Linear.w =
      float16 [2; 8]
      [[1, 1, 1, 1, 1, 1, 1, 1],
       [1, 1, 1, 1, 1, 1, 1, 1]];
     b = None}}
val sizes : (int, 'a) Mlp.t =
  {Mlp.layers = [{Linear.w = 32; b = Some 8}; {Linear.w = 64; b = Some 8}];
   out = {Linear.w = 16; b = None}}
```

`sizes` is a record of the model's type holding integers, so a per-array learning rate, a sharding plan or a dimension count is a value of the model's own type. A total over the arrays is a fold over them:

```ocaml {.run}
let total = Nx.Ptree.fold mlp (fun _ t acc -> Nx.numel t + acc) params 0
```

```output
val total : int = 128
```

`Nx.Ptree.fold` reads every array of a value, fixed ones included, each at its own dtype. `Nx.Ptree.Payload.fold` reads the payloads of one type at the parameter's positions, here the integers of `sizes`:

```ocaml {.run}
let count = Nx.Ptree.Payload.fold (module Mlp) (fun _ n acc -> n + acc) sizes 0
```

```output
val count : int = 128
```

`Nx.Ptree.place` moves every array of a value to a placement on another device set, and changes the set in the value's type: `Nx.Ptree.place (module Mlp) Gpu.on params` for a set `Gpu` minted by `Nx.devices`.

## Fixed arrays, integers and cases

A part that is an array of one fixed type, such as a step counter, is walked with `tensor`; its set is the type's second parameter. An integer that changes what a compiled program computes, such as an attention window, is reported with `int`, and a bool is reported as `0` or `1`:

```ocaml {.run}
module Block = struct
  type ('a, 'd) t = {
    proj : ('a, 'd) Linear.t;
    steps : 'd Nx.int32_t;
    window : int option;
  }

  let walk c { proj; steps; window } =
    let open Nx.Ptree.Walk in
    let proj = field c "proj" Linear.walk proj in
    let steps = field c "steps" tensor steps in
    let window = field c "window" (option int) window in
    { proj; steps; window }
end
```

```output
module Block :
  sig
    type ('a, 'd) t = {
      proj : ('a, 'd) Linear.t;
      steps : 'd Nx.int32_t;
      window : int option;
    }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'c) t -> ('b, 'd) t
  end
```

`Nx.Ptree.map` and the transformations treat `steps` like any other array; `cast` and `Payload` keep it unchanged, and `place` places it. A compiled function keys its programs on every reported integer, so a block with another window compiles a program of its own.

A variant names its case with `case` before walking the case's parts, with a tag that no other case of the type uses:

```ocaml {.run}
module Weight = struct
  type ('a, _) t = Dense of 'a | Low_rank of { u : 'a; v : 'a }

  let walk c =
    let open Nx.Ptree.Walk in
    function
    | Dense w ->
        case c "dense";
        Dense (leaf c w)
    | Low_rank { u; v } ->
        case c "low_rank";
        let u = field c "u" leaf u in
        let v = field c "v" leaf v in
        Low_rank { u; v }
end
```

```output
module Weight :
  sig
    type ('a, _) t = Dense of 'a | Low_rank of { u : 'a; v : 'a; }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'e) t -> ('b, 'f) t
  end
```

A dictionary reports its size with `int` and each key with `case` before walking that key's value with `field`.

## Tuples, lists and records without names

The combinators are descriptions at one type: `Nx.Ptree.tensor` and `unit`, and `pair`, `triple`, `quad`, `option` and `list`, which build one from others. A pair walks its sides at `0` and `1`:

```ocaml {.run}
let pairs = Nx.Ptree.(pair tensor (list tensor)) in
Nx.Ptree.fold pairs
  (fun path _ acc -> Nx.Ptree.Path.to_string path :: acc)
  (Nx.ones Nx.float32 [| 2 |], [ Nx.ones Nx.int32 [| 3 |] ])
  []
```

```output
- : string list = ["1.0"; "0"]
```

A triple walks its components at `0`, `1` and `2`, and a quadruple at `0` to `3`, as a loop's carry of a solution, a factor and a permutation:

```ocaml {.run}
let carry = Nx.Ptree.(triple tensor tensor tensor) in
Nx.Ptree.visits carry
  (Nx.ones Nx.float32 [| 3 |], Nx.eye Nx.float32 3, Nx.zeros Nx.int32 [| 3 |])
|> List.map (Format.asprintf "%a" Nx.Ptree.pp_visit)
```

```output
- : string list = ["0: a leaf"; "1: a leaf"; "2: a leaf"]
```

A value of more parts is a record or a labelled tuple, described with `Nx.Ptree.record` as in [Records of Structures](#records-of-structures), and its paths are its parts' names.

A key, or a batch of keys, is `Nx.Rng.ptree`: one array at the root, rebuilt through `Nx.Rng.of_tensor`, which checks that its last axis holds a key's two words. As `tensor` and `unit` are, it is at every set, so one binding describes keys on the host and on any other set. A key is one visit, at the root:

```ocaml {.run}
Nx.Ptree.visits Nx.Rng.ptree (Nx.Rng.key 7)
|> List.map (Format.asprintf "%a" Nx.Ptree.pp_visit)
```

```output
- : string list = ["the root: a leaf"]
```

## Records of structures

A record of a fixed type, such as a training state saved as one file or the result of a compiled function, has no parameter. Its parts often have a description at one type and no module of their own: an optimizer state over a model, a cache index, or a list of models. `Nx.Ptree.record` describes it by its named parts. Each `part` gives a name, the part's description and how to read it from the record:

```ocaml {.run}
type train = {
  params : (Nx.host Nx.float32_t, Nx.host) Mlp.t;
  snapshots : (Nx.host Nx.float32_t, Nx.host) Mlp.t list;
  epoch : int;
}

let train =
  Nx.Ptree.(
    record (fun r ->
        let params = part r "params" mlp (fun t -> t.params) in
        let snapshots = part r "snapshots" (list mlp) (fun t -> t.snapshots) in
        let epoch = part r "epoch" int (fun t -> t.epoch) in
        { params; snapshots; epoch }))
```

```output
type train = {
  params : (Nx.host Nx.float32_t, Nx.host) Mlp.t;
  snapshots : (Nx.host Nx.float32_t, Nx.host) Mlp.t list;
  epoch : int;
}
val train : (train, Nx.host) Nx.Ptree.t = <abstr>
```

Its arrays are at `params.layers.0.w`, ..., `snapshots.0.layers.0.w`, ... The function is given `r` and not the record, so it can only return the parts it has walked, and values made outside it. Leaving one out, or adding a field to the type later, is a type error. Two parts of one type with their names or their fields exchanged still compile, and the test of [the next section](#testing-a-structure-with-visits) finds them. Parts are walked in the order `part` is called, so each is bound with `let`.

`Nx.Ptree.v walk` is the description of a walk that exists, such as `Nx.Rng.walk`, or of a variant, whose walk reads the value to name its case. Its function is given the value, so the compiler accepts a record described this way that returns an array it did not walk.

A description is at one device set, so `Nx.Ptree.place` cannot move a value that has a description and no module. A record that moves between sets is a module whose walk walks each part with the part's own walk, as `Nx.Rng.walk` walks a key.

## Testing a structure with visits

The compiler rejects a module's `walk` that returns a position of the parameter or a fixed array on `'d` unwalked, since a walk changes their types. It accepts one that returns `None` or an empty list for a part that has arrays. It also accepts one that forgets to report an integer or a case, or reuses a case tag, and a compiled function then replays a program traced for other data. A walk at one set, given to `Nx.Ptree.v`, can also return a fixed array without walking it, and a compiled function freezes that array into its first program. `Nx.Ptree.visits` lists what `walk` visits, each array and each report with its path, and a test compares it with what the structure should walk:

```ocaml {.run}
let visits s x = List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) (Nx.Ptree.visits s x)

let block =
  { Block.proj = dense 2 2; steps = Nx.zeros Nx.int32 [||]; window = Some 4 }
```

```output
val visits : ('a, 'b) Nx.Ptree.t -> 'a -> string list = <fun>
val block : ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host) Block.t =
  {Block.proj =
    {Linear.w = float32 [2; 2]
                [[1, 1],
                 [1, 1]]; b = Some float32 [2] [0, 0]};
   steps = int32 [] 0; window = Some 4}
```

```ocaml {.run}
List.iter print_endline (visits (Nx.Ptree.instantiate (module Block)) block)
```

```output
proj.w: a leaf
proj.b: Some
proj.b: a leaf
steps: a leaf
window: Some
window: int 4
- : unit = ()
```

A structure's test checks these lines for each shape its values take: a present and an absent option, each case of a variant, an empty and a non-empty list. It also checks the round trip: `Nx.Ptree.rebuild s ~like:x (fst (Nx.Ptree.flatten s x))` is `x`, for an `x` whose arrays differ.

## Deriving a walk

The `ppx_ptree` package writes `walk` from the type. `[@@deriving ptree]` reads the type's parameters by position, the payload then the set, and walks each field under its name and each part by its type: the payload with `leaf`, a tensor type on the set with `tensor`, a key with `Nx.Rng.walk`, a module's `('a, 'd) M.t` with `M.walk`, options, lists and tuples as above, and a variant's case under the constructor's name. An `int` or a `bool` must say whether a compiled program depends on it: `[@ptree.int]` reports it, and `[@ptree.skip]` leaves data such as a name out of the walk.

<!-- Not run: these pages are nx's tests, and the ppx_ptree package depends on nx, so running this block would make nx depend on ppx_ptree. -->
```ocaml
module Block = struct
  type ('a, 'd) t = {
    proj : ('a, 'd) Linear.t;
    steps : 'd Nx.int32_t;
    window : int option; [@ptree.int]
  }
  [@@deriving ptree]
end

let block = Nx.Ptree.instantiate (module Block)
```

This `Block` visits what the hand-written one visits, and its test is the same; ppx_ptree's own tests compare the two. The deriver generates the walk and no description: `Nx.Ptree.instantiate (module Block)` makes one where it is used, as for a hand-written module, and a type of fixed arrays alone, `'d t`, is described by `Nx.Ptree.v walk`. A structure nested at the positions of another, such as an optimizer state over a model, `(('a, 'd) Mlp.t, 'd) Vega.Adam_state.t`, is walked with `under Vega.Adam_state.walk Mlp.walk`, so `Nx.Ptree.place` moves the whole state. The declarations, the rules for each part, the attributes and the errors are in the Declarations, How a part is walked, Attributes and Errors sections of [`ppx_ptree.mli`](../../ppx_ptree/lib/ppx_ptree.mli).

## Next steps

- [Rune's transformations](../../rune/doc/02-derivatives.md) take structures, and `Rune.jit` takes a signature built from them, such as `Nx.Ptree.(tensor @-> caches @-> returns (pair tensor caches))`. A caller gives up an argument's arrays by donating them at the call, `Nx.Ptree.donate caches c`.
- [Kaun's layers](../../kaun/doc/02-layers-and-models.md) each have a `walk`, and a model's is one line per field.

<!-- quill 0bfccb96a868c29025fe0150b5afeedb -->
