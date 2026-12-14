# Rollouts

A lane is an nx structure, so `Rune.vmap`, `Rune.scan` and `Rune.jit` take
it as they take any other. This page runs many lanes as one compiled
rollout and measures a policy with them. The preamble of
[`lane.mli`](../lib/lane.mli) defines lanes, rollouts and limits.

## Many lanes

`Rune.vmap` maps `Fehu.Lane.start` over a batch of keys and `Fehu.Lane.step`
over a batch of lanes. Each lane takes its key ℓ from one row of
`Nx.Rng.split_batch` (the Keys section of [`lane.mli`](../lib/lane.mli)).
`Fehu.Lane.ptree` and `Fehu.Transition.ptree` describe lanes and rows to
rune ([Maps](../../rune/doc/03-maps.md)). This cell starts 8 CartPole lanes
and steps each once under a uniform random policy; each array of the row
gains a first axis of 8:

```ocaml {.run}
#require "fehu"
#require "fehu.envs"
#require "nx"
#require "rune"
```

```ocaml {.run}
let env = Fehu_envs.Cart_pole.env
let lane = Fehu.Lane.ptree env
let rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Cart_pole.actions)

let random l =
  Fehu.Lane.step env l (Nx.Rng.randint ~key:(Fehu.Lane.policy_key l) actions)

let start ?(limit = 200) n root =
  Rune.vmap
    Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    (Fehu.Lane.start ~limit env)
    (Nx.Rng.split_batch ~n root)

let () =
  let _, t =
    Rune.vmap
      Nx.Ptree.(lane @-> returns (pair lane rows))
      random
      (start 8 (Nx.Rng.key 0))
  in
  Format.printf "observation %a, reward %a, last %a@." Nx.pp_shape
    (Nx.shape t.observation) Nx.pp_shape (Nx.shape t.reward) Nx.pp_shape
    (Nx.shape t.last)
```

```output
val env :
  ('a Fehu_envs.Cart_pole.state, 'a Nx.float32_t, 'a Nx.int64_t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
val lane :
  (('_weak1 Fehu_envs.Cart_pole.state, '_weak1 Nx.float32_t, '_weak1)
   Fehu.Lane.t, '_weak1)
  Nx.Ptree.t = <abstr>
val rows :
  ((('_weak2, '_weak3, '_weak4) Nx.t, ('_weak5, '_weak6, '_weak4) Nx.t,
    '_weak4)
   Fehu.Transition.t, '_weak4)
  Nx.Ptree.t = <abstr>
val actions : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t = int64 [] 2
val random :
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  (Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t =
  <fun>
val start :
  ?limit:int ->
  int ->
  '_weak1 Nx.Rng.key ->
  ('_weak1 Fehu_envs.Cart_pole.state, '_weak1 Nx.float32_t, '_weak1)
  Fehu.Lane.t = <fun>
observation [8; 4], reward [8], last [8]
```

## A rollout

`Rune.scan` folds the mapped step over time. The lanes are its carry, and
the rows its outputs, stacked along a new first axis, so a rollout of 16
steps of 8 lanes makes rows `[16; 8]`, time first (the preamble of
[`transition.mli`](../lib/transition.mli)). The scan's input sets the number
of steps. It is an array of 16 rows that hold nothing, `[16; 0]`
([Loops](../../rune/doc/04-loops.md)).

```ocaml {.run}
let rollout policy steps ls =
  Rune.scan lane Nx.Ptree.tensor rows
    (fun ls _ ->
      Rune.vmap Nx.Ptree.(lane @-> returns (pair lane rows)) policy ls)
    ~init:ls
    (Nx.zeros Nx.float32 [| steps; 0 |])

let () =
  let _, t = rollout random 16 (start 8 (Nx.Rng.key 0)) in
  Format.printf "reward %a@." Nx.pp_shape (Nx.shape t.reward)
```

```output
val rollout :
  ((Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
   Fehu.Lane.t ->
   (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
   Fehu.Lane.t *
   ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t,
    (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t, Nx.host)
   Fehu.Transition.t) ->
  int ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t,
   (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Transition.t = <fun>
reward [16; 8]
```

The lanes `rollout` returns are the scan's final carry. Given to the next
rollout, they continue their episodes (the preamble of
[`lane.mli`](../lib/lane.mli)).

## Compiled

`Rune.jit` compiles a function of structures, whose signature describes each
argument and the result. Its first call traces the rollout and compiles it
into one program, and later calls whose arrays have the same dtypes and
shapes run that program ([Compilation](../../rune/doc/06-compilation.md)).
The walk of `Fehu.Lane.ptree` reports the lane's limit, so `Rune.jit` keeps
a program per limit ([`Fehu.Lane.ptree`](../lib/lane.mli)). This cell
compiles a rollout of 128 steps once and calls it twice on 64 lanes, the
second call continuing the episodes of the first:

```ocaml {.run}
let compiled =
  Rune.jit Nx.Ptree.(lane @-> returns (pair lane rows)) (rollout random 128)

let () =
  let ls, t = compiled (start 64 (Nx.Rng.key 0)) in
  let _, t' = compiled ls in
  Printf.printf "%Ld episodes ended, then %Ld\n"
    (Nx.item [] (Nx.count t.last))
    (Nx.item [] (Nx.count t'.last))
```

```output
val compiled :
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  (Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t =
  <fun>
350 episodes ended, then 381
```

[`examples/03-reinforce`](../examples/03-reinforce/main.ml) is the smallest
compiled learning loop, and [`examples/05-ppo`](../examples/05-ppo/main.ml)
compiles a whole iteration, rollout and fit, into one call.

## The same keys at any scale

A lane's draws are addressed by its key ℓ, its episode, and the length of
the row a step makes, or 0 for the episode's reset. Lane 0 takes row 0 of
`split_batch`, which is the same key whatever the number of rows, and a
rollout that continues from carried lanes draws what one longer rollout
would. The Keys section of [`lane.mli`](../lib/lane.mli) states this, and
when the rows are then equal bit for bit. This cell prints `true` twice.
Lane 0's rows are the same alone and among 8 lanes, and two rollouts of 32
steps make the rows of one of 64:

```ocaml {.run}
let same (a : _ Fehu.Transition.t) (b : _ Fehu.Transition.t) =
  let eq x y = Nx.item [] (Nx.array_equal x y) in
  eq a.observation b.observation && eq a.action b.action
  && eq a.reward b.reward && eq a.discount b.discount && eq a.last b.last
  && eq a.next_observation b.next_observation && eq a.score b.score
  && eq a.length b.length

let () =
  let root = Nx.Rng.key 1 in
  let _, alone = rollout random 64 (start 1 root) in
  let _, eight = rollout random 64 (start 8 root) in
  let lane0 = Nx.Ptree.map rows (fun _ x -> Nx.slice [ A; R (0, 1) ] x) eight in
  Printf.printf "%b\n" (same alone lane0);
  let ls, first = rollout random 32 (start 8 root) in
  let _, second = rollout random 32 ls in
  let join _ a b = Nx.concatenate ~axis:0 [ a; b ] in
  let both = Nx.Ptree.map2 rows join first second in
  Printf.printf "%b\n" (same both eight)
```

```output
val same :
  (('a, 'b, 'c) Nx.t, ('d, 'e, 'f) Nx.t, 'g) Fehu.Transition.t ->
  (('a, 'b, 'c) Nx.t, ('d, 'e, 'f) Nx.t, 'g) Fehu.Transition.t -> bool =
  <fun>
true
true
```

## Measuring a policy

A mean over every episode that ends within a rollout favours short episodes.
The Evaluation section of [`lane.mli`](../lib/lane.mli) says why, and why
the first episodes of lanes just started, stepped for at least `limit`
steps, are a sample of the policy's episodes. `Fehu.Lane.first_episodes`
reads them. This cell measures two policies, the uniform one and one that
always pushes right, on 16 lanes started from the same root:

```ocaml {.run}
let limit = 200

let evaluate policy root =
  let _, t = rollout policy limit (start ~limit 16 root) in
  let score, _ =
    Fehu.Lane.first_episodes ~limit ~last:t.last ~score:t.score
      ~length:t.length
  in
  score

let right l = Fehu.Lane.step env l (Nx.scalar Nx.int64 1L)

let () =
  let uniform = evaluate random (Nx.Rng.key 2) in
  let pushing = evaluate right (Nx.Rng.key 2) in
  Printf.printf "uniform: mean %.1f\nright: mean %.1f\n"
    (Nx.item [] (Nx.mean uniform))
    (Nx.item [] (Nx.mean pushing));
  Printf.printf "uniform scores higher on %Ld of 16 lanes\n"
    (Nx.item [] (Nx.count (Nx.greater uniform pushing)))
```

```output
val limit : int = 200
val evaluate :
  ((Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
   Fehu.Lane.t ->
   (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
   Fehu.Lane.t *
   ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t,
    (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t, Nx.host)
   Fehu.Transition.t) ->
  Nx.host Nx.Rng.key -> Nx.host Nx.float32_t = <fun>
val right :
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t *
  (Nx.host Nx.float32_t, Nx.host Nx.int64_t, Nx.host) Fehu.Transition.t =
  <fun>
uniform: mean 23.9
right: mean 9.3
uniform scores higher on 16 of 16 lanes
```

Both policies' lanes start from the same keys, so lane `i` meets the same
initial state under each (the Keys section), and the two scores of a lane
compare one policy with the other on the same episode start.

## What a step costs

The cost of a CartPole step under a uniform random policy, as the benchmarks
in [`bench/bench_fehu.ml`](../bench/bench_fehu.ml) measure it on one x86-64
desktop CPU, an Intel Core Ultra 5 235:

| Row | How | Per call | Per lane-step |
|---|---|---|---|
| `cartpole/eager-1` | one lane, eagerly | 55 µs | 55 µs |
| `cartpole/vmap-64` | 64 lanes under `Rune.vmap` | 148 µs | 2.3 µs |
| `cartpole/jit-scan-128x64` | a compiled scan of 128 steps of 64 lanes | 0.55 ms | 0.07 µs |

An eager step runs each operation of the environment's step and of the next
episode's reset on rank-0 arrays, one call each, and a map runs each once
for all lanes. Compiled, the rollout is one program. What a step runs is
[`Fehu.Lane.step`](../lib/lane.mli)'s.

## On a device

A lane computes on the device set of the key it was started from, and the
walks that describe it keep it on that set, so a program starts its lanes on
the set where it steps them (the preamble of [`lane.mli`](../lib/lane.mli),
which also states the status of stepping lanes on a set other than the
host's). A program that steps lanes on a device set places the root key
there with `Nx.Rng.place`, and its environment makes its array constants at
the key's placement or keeps them in its state
([`env.mli`](../lib/env.mli)). A set without kernels
(`Nx.Devices.has_kernels` is false) computes only under `Rune.jit`, so its
rollout is compiled, and a check that fails there raises at a later wait on
that set, such as the read of a score (the Waiting and checks section of
[`nx.mli`](../../nx/lib/nx.mli)). The Device sets and placement section of
[`nx.mli`](../../nx/lib/nx.mli) says what a set is and how arrays and
structures move between sets.
[`examples/07-pool`](../examples/07-pool/main.ml) runs its policy and its
learner on a device set.

<!-- quill 10f1641da22481d301363937a5637d40 -->
