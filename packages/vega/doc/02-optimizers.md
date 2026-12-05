# Optimizers

Vega has no optimizer object. A training step is a function of the parameters
and the optimizer state: compute the gradients, transform them, step. Each
stage is an ordinary function call, so composing optimizers is writing that
function.

## A training step

```ocaml
let sched =
  Vega.Schedule.warmup_cosine_decay ~init_value:0.0 ~peak_value:1e-3
    ~warmup_steps:1000 ~decay_steps:9000 ()

let step (params, st) =
  let loss, grads = Rune.value_and_grad model objective params in
  let grads = Vega.clip_by_global_norm model ~max_norm:1.0 grads in
  let params, st =
    Vega.adamw_step model ~lr:sched ~weight_decay:(Vega.rate 0.01) st
      ~params ~grads
  in
  (loss, (params, st))
```

The gradients flow through each stage in order:

1. `Rune.value_and_grad` differentiates the loss, giving gradients with the
   parameters' structure
2. `clip_by_global_norm` rescales all gradients together so that their joint
   L2 norm is at most 1
3. `adamw_step` updates Adam's moments, derives the rate from the schedule at
   the state's step counter, and applies the update with decoupled weight
   decay

Everything in `step` is tensor arithmetic, so the same function runs eagerly
and compiles under `Rune.jit` ([States Are Structures](#states-are-structures)).

## Gradient transformations

A gradient transformation maps a gradient structure to another, and goes
between the backward pass and the step:

| Function | Description |
|----------|-------------|
| `clip_by_global_norm p ~max_norm g` | Rescale all leaves together so their joint L2 norm is at most `max_norm` |
| `clip_by_value p ~max g` | Clamp every element to `[-max, max]` |
| `Nx.Ptree.norm p Nx.float32 g` | The joint L2 norm, a scalar tensor; `Nx.item [] (Nx.Ptree.norm p Nx.float64 g)` reads it for logging |

Your own transformation is a function over the structure, usually one
`Nx.Ptree.map`. To centralize the gradients of every matrix, for instance:

```ocaml
let centralize p grads =
  Nx.Ptree.map p
    (fun _ g ->
      if Nx.ndim g < 2 then g
      else
        let axes = List.init (Nx.ndim g - 1) (fun i -> i + 1) in
        Nx.sub g (Nx.mean ~axes ~keepdims:true g))
    grads
```

## Choosing an optimizer

| Situation | Optimizer |
|-----------|-----------|
| A default for deep networks | `adamw_step` |
| Unstable early training, no warmup | `radam_step` |
| Very large batches | `lamb_step` (adaptive), `lars_step` (momentum) |
| The matrices of hidden layers, the other leaves under `adamw_step` | `muon_step` |
| Optimizer memory is the limit | `adafactor_step` (no first moment, factored second), `lion_step` (one average) |
| Sparse or rarely-seen features | `adagrad_step` |
| Recurrent networks, non-stationary objectives | `rmsprop_step` |
| Full-batch, deterministic objectives | `Jera.Minimize` to a tolerance; `lbfgs_step` at a fixed rate |

Weight decay in `adamw_step`, `lamb_step`, `lars_step`, `muon_step` and
`adan_step` is decoupled: it is added to the update, where the adaptive
scaling does not touch it. It applies to every float leaf that `~decays`
accepts, a function of the leaf's path and shape, by default every leaf.
Biases and normalisation parameters are commonly left out by their field
names:

```ocaml
let decays path _ =
  match List.rev (Nx.Ptree.Path.segments path) with
  | Nx.Ptree.Path.Field ("w" | "table") :: _ -> true
  | _ -> false

let params, st =
  Vega.adamw_step model ~lr:sched ~weight_decay:(Vega.rate 0.05) ~decays st
    ~params ~grads
```

A leaf the rule rejects steps as the step without decay steps it. The Weight
Decay section of [`vega.mli`](../lib/vega.mli) says why a rule on the leaf's
rank fails for a model that stacks its blocks.

## Parts of a model

A part of the model with its own rate, its own optimizer or no step is a
part of the value, stepped by a call of its own with its own description and
state. Here a pretrained trunk takes a tenth of the head's rate. Each part's
description keeps the model's paths, so its half-precision draws are those of
one step over the whole model, as the parts section of
[`vega.mli`](../lib/vega.mli) states:

```ocaml
let part name p =
  Nx.Ptree.v (fun c x -> Nx.Ptree.Walk.(field c name (structure p)) x)

let trunk = part "trunk" trunk_p and head = part "head" head_p
let state = Nx.Ptree.pair (Vega.adam_ptree trunk) (Vega.adam_ptree head)

let update (params, (st_t, st_h)) grads =
  let grads = Vega.clip_by_global_norm model ~max_norm:1.0 grads in
  let slow step = Nx.mul_s (sched step) 0.1 in
  let trunk', st_t =
    Vega.adamw_step trunk ~lr:slow st_t ~params:params.trunk
      ~grads:grads.trunk
  in
  let head', st_h =
    Vega.adamw_step head ~lr:sched st_h ~params:params.head ~grads:grads.head
  in
  ({ trunk = trunk'; head = head' }, (st_t, st_h))
```

The gradient is clipped before it is split, so the bound holds for the whole
model. The trunk, stepped at a tenth of the rate, also decays at a tenth.

A part can also follow the kind of leaf across every layer. Here each block's
matrix takes Muon and every other leaf AdamW, each at its own rate. The head
is a matrix by its shape and is kept out of Muon's part by its path, as the
Muon section of [`vega.mli`](../lib/vega.mli) says of an output layer. Such a
part is the model itself over optional arrays, `None` at the leaves outside
it, and one function from a leaf's path to its part cuts the model. The parts
section of [`vega.mli`](../lib/vega.mli) states the rules and their three
limits.

```ocaml {.run}
#require "vega"
#require "nx"
```

```ocaml {.run}
module Block = struct
  type ('a, _) t = { w : 'a; b : 'a }

  let walk c { w; b } =
    let open Nx.Ptree.Walk in
    let w = field c "w" leaf w in
    let b = field c "b" leaf b in
    { w; b }
end

module Model = struct
  type ('a, 'd) t = { blocks : ('a, 'd) Block.t list; head : 'a }

  let walk c { blocks; head } =
    let open Nx.Ptree.Walk in
    let blocks = field c "blocks" (list Block.walk) blocks in
    let head = field c "head" leaf head in
    { blocks; head }
end

type leaf = Nx.host Nx.float32_t

let model : ((leaf, Nx.host) Model.t, Nx.host) Nx.Ptree.t =
  Nx.Ptree.instantiate (module Model)

(* The model over optional arrays describes every part. *)
let part : ((leaf option, Nx.host) Model.t, Nx.host) Nx.Ptree.t =
  Nx.Ptree.nest (module Model) Nx.Ptree.(option tensor)

(* Each block's [w] takes Muon, every other leaf AdamW. *)
let kind path =
  let open Nx.Ptree.Path in
  match segments path with
  | [ Field "blocks"; Index _; Field "w" ] -> `Muon
  | _ -> `Adamw

let only k x =
  Nx.Ptree.Payload.map (module Model)
    (fun path a -> if kind path = k then Some a else None)
    x

let over part x =
  Nx.Ptree.Payload.map2 (module Model)
    (fun _ a x -> Option.value a ~default:x)
    part x

let muon_lr = Vega.rate 2e-3
let adamw_lr = Vega.rate 1e-3

let update (params, (muon, adamw)) grads =
  let grads = Vega.clip_by_global_norm model ~max_norm:1.0 grads in
  let w, muon =
    Vega.muon_step part ~lr:muon_lr muon ~params:(only `Muon params)
      ~grads:(only `Muon grads)
  in
  let rest, adamw =
    Vega.adamw_step part ~lr:adamw_lr adamw ~params:(only `Adamw params)
      ~grads:(only `Adamw grads)
  in
  (over w (over rest params), (muon, adamw))

let () =
  let block () =
    {
      Block.w = Nx.ones Nx.float32 [| 4; 4 |];
      b = Nx.zeros Nx.float32 [| 4 |];
    }
  in
  let params =
    {
      Model.blocks = [ block (); block () ];
      head = Nx.ones Nx.float32 [| 2; 4 |];
    }
  in
  let state =
    ( Vega.muon_init part (only `Muon params),
      Vega.adamw_init part (only `Adamw params) )
  in
  (* One step, the parameters standing in for their gradient. *)
  ignore (update (params, state) params)
```

```output
module Block :
  sig
    type ('a, _) t = { w : 'a; b : 'a; }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'e) t -> ('b, 'f) t
  end
module Model :
  sig
    type ('a, 'd) t = { blocks : ('a, 'd) Block.t list; head : 'a; }
    val walk :
      ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> ('a, 'e) t -> ('b, 'f) t
  end
type leaf = Nx.host Nx.float32_t
val model : ((leaf, Nx.host) Model.t, Nx.host) Nx.Ptree.t = <abstr>
val part : ((leaf option, Nx.host) Model.t, Nx.host) Nx.Ptree.t = <abstr>
val kind : Nx.Ptree.Path.t -> [> `Adamw | `Muon ] = <fun>
val only : [> `Adamw | `Muon ] -> ('a, 'b) Model.t -> ('a option, 'b) Model.t =
  <fun>
val over : ('a option, 'b) Model.t -> ('a, 'b) Model.t -> ('a, 'b) Model.t =
  <fun>
val muon_lr : '_weak1 Vega.Schedule.t = <fun>
val adamw_lr : '_weak2 Vega.Schedule.t = <fun>
val update :
  (leaf, Nx.host) Model.t *
  (((leaf option, Nx.host) Model.t, Nx.host) Vega.sgd_state *
   ((leaf option, Nx.host) Model.t, Nx.host) Vega.adam_state) ->
  (leaf, Nx.host) Model.t ->
  (leaf, Nx.host) Model.t *
  (((leaf option, Nx.host) Model.t, Nx.host) Vega.sgd_state *
   ((leaf option, Nx.host) Model.t, Nx.host) Vega.adam_state) =
  <fun>
```

`update` is one step of the whole model. `kind` puts each leaf in one part,
each part's description keeps the model's paths, each state holds an array for
its own part's leaves alone, and `over` lays the two stepped parts back over
the parameters.

## States are structures

An optimizer state is a record whose parameter-shaped fields have the
parameters' structure, plus a `step` counter as a scalar `int32` tensor and,
for L-BFGS, `newest`, the slot of its newest pair, as a scalar `int64` one. Each
state type has its structure over the parameters' one: `sgd_ptree`,
`adam_ptree`, `rmsprop_ptree`, `adagrad_ptree`, `adan_ptree`, `lion_ptree`,
`adafactor_ptree` and `lbfgs_ptree`. A state's leaves are named by the field
and the parameter's path:

```ocaml
Nx.Ptree.visits (Vega.adam_ptree model) st
(* mu.w, mu.b, nu.w, nu.b, step *)
```

Those names are the ones a saved file stores, and the structure is what a
compiled step takes. With the state an argument of the step, donated at each
call, a whole training step is one program that replays on every call:

```ocaml
let state = Nx.Ptree.pair model (Vega.adam_ptree model)

let step =
  Rune.jit
    Nx.Ptree.(tensor @-> tensor @-> state @-> returns (pair tensor state))
    (fun inputs targets (params, opt) ->
      let loss, grads =
        Rune.value_and_grad model (objective inputs targets) params
      in
      let grads = Vega.clip_by_global_norm model ~max_norm:1.0 grads in
      let params, opt = Vega.adamw_step model ~lr:sched opt ~params ~grads in
      (loss, (params, opt)))

let loss, s = step inputs targets (Nx.Ptree.donate state s)
```

A structure may carry tensors that are not parameters, such as an RNG key or a
batch of indices. A step passes every leaf whose dtype is neither a float nor a
complex one through unchanged, in the parameters and in the state.

A complex parameter steps as its two real coordinates, the real and imaginary
parts, each with its own state, against the conjugate of `Rune.grad`'s
gradient: `sgd_step` moves `z` to `z - lr * conj g`, which descends the real
objective.

## Float32 parameters, bfloat16 compute

A model can keep its parameters and state at `float32` and compute at
`bfloat16` by casting the parameters where its objective reads them:
`Rune.grad` then returns `float32` gradients, and the state is `float32` (the
Half-Precision Leaves section of [`vega.mli`](../lib/vega.mli)). The step is
the donated step above. Where `Rune.remat` stages each block, the remat takes
the `float32` block and casts it inside:

```ocaml
let apply (b : _ Block.t) x = Nx.tanh (Nx.add (Nx.matmul x b.w) b.b)

let block_s =
  Nx.Ptree.(pair (instantiate (module Block)) tensor @-> returns tensor)

let run (b, x) = apply (Nx.Ptree.cast (module Block) Nx.bfloat16 b) x

let blocks (p : _ Model.t) x =
  List.fold_left (fun x b -> Rune.remat block_s run (b, x)) x p.blocks
```

Compiled, the step holds each block's gradient in two bytes an element (the
Compiled programs section of [`rune.mli`](../../rune/lib/rune.mli)). The
Rematerialization section of rune's [Loops](../../rune/doc/04-loops.md) page
says why the cast goes inside the remat, why each weight is cast once, and
what a remat in a scan's step saves and holds.

## Skipping overflowed steps

In float16 training, the loss is multiplied by a scale before the backward
pass and the gradients are divided by it in the step. `Vega.Loss_scale.step`
wraps a step: it divides the gradients, applies the step if they are all
finite, keeps the parameters and the whole optimizer state if not, and returns
the scale for the next step:

```ocaml
let model_state = Nx.Ptree.pair model (Vega.adam_ptree model)

let (params, st), ls =
  Vega.Loss_scale.step model model_state ls ~grads
    (fun grads -> Vega.adam_step model ~lr st ~params ~grads)
    (params, st)
```

The step is tensor arithmetic, so it compiles. A scale is made where the
parameters lie, `Vega.Loss_scale.dynamic Nx.Host.on` on the host. With
`Loss_scale.static at 1.0` it only skips the steps whose gradients are not finite.

## Next steps

- [Learning Rate Schedules](03-schedules.md) — decay, warmup, restarts, and composition
- [Getting Started](01-getting-started.md) — parameters as a structure, your first optimizer
- [Optax Comparison](04-optax-comparison.md) — mapping from Python's Optax to Vega

<!-- quill d1604ee253bc746459f9e5e864ebc0d1 -->
