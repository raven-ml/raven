# Writing an environment

An environment is a record of a reset, a step and the walks of its state and
observation ([`env.mli`](../lib/env.mli)). This page writes one, Catch, and
shows the rules of `env.mli` on it, with the errors that enforce them.

## An environment

Catch is a 5 × 5 grid. A ball starts in row 0, in a column the reset draws,
and falls one row per step. A paddle in row 4 moves left (action 0), stays
(1) or moves right (2). The episode terminates when the ball reaches row 4,
with a reward of 1 if the paddle is under it and −1 otherwise:

```ocaml {.run}
#require "fehu"
#require "nx"
#require "rune"
```

```ocaml {.run}
type 'd catch = {
  row : 'd Nx.int64_t; (* the ball's row, which counts the steps *)
  ball : 'd Nx.int64_t; (* the ball's column *)
  paddle : 'd Nx.int64_t; (* the paddle's column *)
}

let walk_catch c s =
  let open Nx.Ptree.Walk in
  let row = field c "row" tensor s.row in
  let ball = field c "ball" tensor s.ball in
  let paddle = field c "paddle" tensor s.paddle in
  { row; ball; paddle }

let observe s = Nx.cast Nx.float32 (Nx.stack [ s.row; s.ball; s.paddle ])

let reset k =
  let at = Nx.Rng.placement k in
  let s =
    {
      row = Nx.scalar_at at Nx.int64 0L;
      ball = Nx.Rng.randint ~key:k (Nx.scalar_at at Nx.int64 5L);
      paddle = Nx.scalar_at at Nx.int64 2L;
    }
  in
  (~state:s, ~observation:(observe s))

let step _k s a =
  Nx.check Nx.Ptree.tensor
    Nx.(logical_and (greater_equal_s a 0L) (less_s a 3L))
    a
    (fun _ a ->
      Invalid_argument (Printf.sprintf "Catch: action %Ld" (Nx.item [] a)));
  let moved = Nx.add s.paddle (Nx.sub_s a 1L) in
  let paddle = Nx.minimum_s (Nx.maximum_s moved 0L) 4L in
  let s = { s with row = Nx.add_s s.row 1L; paddle } in
  let terminated = Nx.equal_s s.row 4L in
  let caught = Nx.cast Nx.float32 (Nx.equal s.ball s.paddle) in
  let hit = Nx.sub_s (Nx.mul_s caught 2.) 1. in
  let reward = Nx.where terminated hit (Nx.zeros_like hit) in
  (~state:s, ~observation:(observe s), ~reward, ~terminated)

let catch =
  {
    Fehu.Env.reset;
    step;
    walk_state = walk_catch;
    walk_observation = Nx.Ptree.Walk.tensor;
  }
```

```output
type 'd catch = {
  row : 'd Nx.int64_t;
  ball : 'd Nx.int64_t;
  paddle : 'd Nx.int64_t;
}
val walk_catch :
  ('a, 'b, 'c, 'd) Nx.Ptree.Walk.cursor -> 'c catch -> 'd catch = <fun>
val observe : 'a catch -> (float, Nx.Dtype.float32_elt, 'a) Nx.t = <fun>
val reset :
  'a Nx.Rng.key ->
  state:'a catch * observation:(float, Nx.Dtype.float32_elt, 'a) Nx.t = <fun>
val step :
  'a ->
  'b catch ->
  (int64, Nx.Dtype.int64_elt, 'b) Nx.t ->
  state:'b catch * observation:(float, Nx.Dtype.float32_elt, 'b) Nx.t *
  reward:(float, Nx.Dtype.float32_elt, 'b) Nx.t * terminated:'b Nx.bool_t =
  <fun>
val catch :
  ('a catch, (float, Nx.Dtype.float32_elt, 'a) Nx.t,
   (int64, Nx.Dtype.int64_elt, 'a) Nx.t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
```

The rules it follows are stated in the preamble of
[`env.mli`](../lib/env.mli). The reset draws the ball's column from its key
alone, and makes its arrays at the key's placement. The step checks its
action with `Nx.check` against its action domain, `[0, 3)`, and draws
nothing. Every state has the same three rank-0 parts, after a reset as after
a step. The fall's fixed time is in the state, as `row`, and in the
observation, and the step terminates when none remains. Its constants are
scalars given to the `_s` operations, and its arrays are made from the key
or the state, so the record, a literal, generalises in `'d` and serves every
set. The answer above shows `'a` in its place.

## Stepping it

One lane, stepped eagerly through one episode under a uniform random policy:

```ocaml {.run}
let three = Nx.scalar Nx.int64 3L

let () =
  let rec go l =
    let a = Nx.Rng.randint ~key:(Fehu.Lane.policy_key l) three in
    let l, t = Fehu.Lane.step catch l a in
    Printf.printf "action %Ld: %s, reward %g\n" (Nx.item [] a)
      (Nx.to_string t.next_observation) (Nx.item [] t.reward);
    if not (Nx.item [] t.last) then go l
  in
  go (Fehu.Lane.start catch (Nx.Rng.key 0))
```

```output
val three : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t = int64 [] 3
action 0: float32 [3] [1, 1, 1], reward 0
action 0: float32 [3] [2, 1, 0], reward 0
action 2: float32 [3] [3, 1, 1], reward 0
action 0: float32 [3] [4, 1, 0], reward -1
```

Eight lanes of Catch, keyed by the rows of `Nx.Rng.split_batch`, compiled
as a rollout of 16 steps, make 4 episodes each:

```ocaml {.run}
let lane = Fehu.Lane.ptree catch
let rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor

let random l =
  Fehu.Lane.step catch l (Nx.Rng.randint ~key:(Fehu.Lane.policy_key l) three)

let rollout =
  Rune.jit
    Nx.Ptree.(lane @-> returns (pair lane rows))
    (fun ls ->
      Rune.scan lane Nx.Ptree.tensor rows
        (fun ls _ ->
          Rune.vmap Nx.Ptree.(lane @-> returns (pair lane rows)) random ls)
        ~init:ls
        (Nx.zeros Nx.float32 [| 16; 0 |]))

let () =
  let ls =
    Rune.vmap
      Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
      (Fehu.Lane.start catch)
      (Nx.Rng.split_batch ~n:8 (Nx.Rng.key 0))
  in
  let _, t = rollout ls in
  let count m = Nx.item [] (Nx.count m) in
  Printf.printf "%Ld episodes, %Ld caught\n" (count t.last)
    (count (Nx.greater_s t.reward 0.))
```

```output
val lane :
  (('_weak1 catch, (float, Nx.Dtype.float32_elt, '_weak1) Nx.t, '_weak1)
   Fehu.Lane.t, '_weak1)
  Nx.Ptree.t = <abstr>
val rows :
  ((('_weak2, '_weak3, '_weak4) Nx.t, ('_weak5, '_weak6, '_weak4) Nx.t,
    '_weak4)
   Fehu.Transition.t, '_weak4)
  Nx.Ptree.t = <abstr>
val random :
  (Nx.host catch, (float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host catch, (float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Lane.t *
  ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t,
   (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Transition.t = <fun>
val rollout :
  (Nx.host catch, (float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Lane.t ->
  (Nx.host catch, (float, Nx.Dtype.float32_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Lane.t *
  ((float, Nx.Dtype.float32_elt, Nx.host) Nx.t,
   (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t, Nx.host)
  Fehu.Transition.t = <fun>
32 episodes, 3 caught
```

Catch, its random policy and a lane's bookkeeping reduce or contract no
floats, and run only functions that rune's Numerics section
([`rune.mli`](../../rune/lib/rune.mli)) states exact on the host: integer
arithmetic, extremes, comparisons, casts, a stack, `Nx.where`, float
addition, subtraction and multiplication, and draws. So these compiled rows
are the rows the same 8 lanes make eagerly, bit for bit (the Keys section
of [`lane.mli`](../lib/lane.mli)).

## When it is wrong

A state or observation whose shape after a step differs from its shape after
a reset is refused by [`Fehu.Lane.step`](../lib/lane.mli), which names the
path. This variant's step returns the observation as `[1; 3]`:

```ocaml {.run}
let reshaped =
  {
    catch with
    step =
      (fun k s a ->
        let ~state, ~observation, ~reward, ~terminated = catch.step k s a in
        let observation = Nx.reshape [| 1; 3 |] observation in
        (~state, ~observation, ~reward, ~terminated));
  }

let () =
  let l = Fehu.Lane.start reshaped (Nx.Rng.key 0) in
  try ignore (Fehu.Lane.step reshaped l (Nx.scalar Nx.int64 1L))
  with Invalid_argument m -> print_endline m
```

```output
val reshaped :
  ('a catch, (float, Nx.Dtype.float32_elt, 'a) Nx.t,
   (int64, Nx.Dtype.int64_elt, 'a) Nx.t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
Fehu.Lane.step: observation: shape [3] after a reset, [1; 3] after a step
```

`Fehu.Lane.start` and `Fehu.Lane.step` run the environment in a scope that
gives no keys, so a draw that names no key raises (the Lanes section of
[`lane.mli`](../lib/lane.mli)). This variant's reset draws the ball's column
without its key:

```ocaml {.run}
let keyless =
  {
    catch with
    reset =
      (fun k ->
        let ~state, ~observation:_ = catch.reset k in
        let five = Nx.scalar_at (Nx.Rng.placement k) Nx.int64 5L in
        let state = { state with ball = Nx.Rng.randint five } in
        (~state, ~observation:(observe state)));
  }

let () =
  try ignore (Fehu.Lane.start keyless (Nx.Rng.key 0))
  with Invalid_argument m -> print_endline m
```

```output
val keyless :
  ('a catch, (float, Nx.Dtype.float32_elt, 'a) Nx.t,
   (int64, Nx.Dtype.int64_elt, 'a) Nx.t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
Nx.Rng.randint: no key inside Fehu.Lane.start, which refuses keyless draws
```

An action outside the action domain fails Catch's check. On the host it
raises at the step, eagerly, and at the compiled call under `Rune.jit`. On
another set the failure is pending until a wait on that set, such as a read
of the rows (the defaults of [`fehu.mli`](../lib/fehu.mli), and the Waiting
and checks section of [`nx.mli`](../../nx/lib/nx.mli)).

## Wrapping one

A wrapper is a function from one environment to another. A record
`{ catch with … }` defined directly generalises in `'d`, and the result of
applying a wrapper is weak in `'d` and serves one set
([`env.mli`](../lib/env.mli)). Both halve Catch's rewards here, and the
answers show their types:

```ocaml {.run}
let halved =
  {
    catch with
    step =
      (fun k s a ->
        let ~state, ~observation, ~reward, ~terminated = catch.step k s a in
        (~state, ~observation, ~reward:(Nx.mul_s reward 0.5), ~terminated));
  }

let scale c (env : _ Fehu.Env.t) =
  {
    env with
    step =
      (fun k s a ->
        let ~state, ~observation, ~reward, ~terminated = env.step k s a in
        (~state, ~observation, ~reward:(Nx.mul_s reward c), ~terminated));
  }

let applied = scale 0.5 catch
```

```output
val halved :
  ('a catch, (float, Nx.Dtype.float32_elt, 'a) Nx.t,
   (int64, Nx.Dtype.int64_elt, 'a) Nx.t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
val scale :
  float -> ('a, 'b, 'c, 'd) Fehu.Env.t -> ('a, 'b, 'c, 'd) Fehu.Env.t = <fun>
val applied :
  ('_weak7 catch, (float, Nx.Dtype.float32_elt, '_weak7) Nx.t,
   (int64, Nx.Dtype.int64_elt, '_weak7) Nx.t, '_weak7)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
```

`halved` is polymorphic in `'d`. `applied` is weak, and its first use fixes
the set it serves.

## Actions

A discrete action is a rank-0 int64 index below the count the module
exports, as Catch's `[0, 3)` and `Fehu_envs.Cart_pole.actions`. A continuous
action is a float array of fixed shape. Pendulum's is a float32 torque of
shape `[1]`, and its module exports `max_torque`, the bound past which a
torque acts as the bound ([`pendulum.mli`](../lib/envs/pendulum.mli); the
preamble of [`env.mli`](../lib/env.mli)). A policy over a continuous action
draws from a Gaussian in
[`examples/08-continuous`](../examples/08-continuous/main.ml) and from a
squashed Gaussian in [`examples/09-sac`](../examples/09-sac/main.ml); their
headers explain each.

## Learning on it

[`examples/05-ppo`](../examples/05-ppo/main.ml) learns on Catch with these
changes: `env` is Catch; the two first layers in `Agent.init` take
`~inputs:3`, the observation's width; the policy's last layer has
`~outputs:3`, the action count; and the success threshold of 475 becomes one
Catch can reach, since an episode scores at most 1.

## Environments to read

[`cart_pole.ml`](../lib/envs/cart_pole.ml) integrates float dynamics,
[`grid_world.ml`](../lib/envs/grid_world.ml) keeps an integer state, and
[`pendulum.ml`](../lib/envs/pendulum.ml) takes a continuous action.

## Tasks with effects

A task with effects, such as a C library, a process or a generator with
mutable state, cannot be traced or mapped.
[Simulators in a pool](05-pools.md) binds one.

<!-- quill e14a19aeef9cad81ec18668182425d10 -->
