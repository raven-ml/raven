# fehu

fehu steps reinforcement-learning environments through their episodes,
computes returns from the rows the steps make, and draws windows of those
rows for a learner to fit. The preamble of [`fehu.mli`](../lib/fehu.mli)
gives the model and names the module that owns each part of it.

## Install

fehu needs OCaml 5.5 or later, as nx does. Install the `fehu` package and
add its libraries to your executable's `libraries`:

```sh
$ opam install fehu
```

```dune
(executable
 (name main)
 (libraries fehu fehu.envs nx))
```

`fehu.envs` holds the environments of `Fehu_envs`, such as CartPole. Add
`rune` to step many lanes and to compile rollouts, and `kaun`, `vega` and
`norn` for the models, optimisers and distributions the examples learn with.

## A first program

This program steps one CartPole lane under a uniform random policy and
prints each of its first 5 episodes as it ends. It is
[`examples/01-random-agent`](../examples/01-random-agent/main.ml).

```ocaml {.run}
#require "fehu"
#require "fehu.envs"
#require "nx"
```

```ocaml {.run}
let env = Fehu_envs.Cart_pole.env
let limit = 20
let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Cart_pole.actions)

let rec run lane episodes =
  if episodes > 0 then begin
    let key = Fehu.Lane.policy_key lane in
    let a = Nx.Rng.randint ~key actions in
    let lane, t = Fehu.Lane.step env lane a in
    if Nx.item [] t.last then begin
      let ending = if Nx.item [] t.discount = 0. then "terminated" else "cut" in
      Printf.printf "score %g, length %Ld, %s\n" (Nx.item [] t.score)
        (Nx.item [] t.length) ending;
      run lane (episodes - 1)
    end
    else run lane episodes
  end

let () = run (Fehu.Lane.start ~limit env (Nx.Rng.key 0)) 5
```

```output
val env :
  ('a Fehu_envs.Cart_pole.state, 'a Nx.float32_t, 'a Nx.int64_t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
val limit : int = 20
val actions : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t = int64 [] 2
val run :
  (Nx.host Fehu_envs.Cart_pole.state, Nx.host Nx.float32_t, Nx.host)
  Fehu.Lane.t -> int -> unit = <fun>
score 12, length 12, terminated
score 20, length 20, cut
score 17, length 17, terminated
score 14, length 14, terminated
score 18, length 18, terminated
```

The second episode reached the limit of 20 steps. The limit cut it, so its
last row's `discount` is 1, and a learner would bootstrap from the state it
was cut in. The other four terminated when the pole fell or the cart left
the track, and their last rows' `discount` is 0. CartPole pays 1 per step,
so each score equals its length. When `step` returns a row whose `last`
holds, the lane it returns has already restarted, so the loop steps on with
no reset of its own (the preamble of [`lane.mli`](../lib/lane.mli)).

## Each call

- `Fehu_envs.Cart_pole.env` is an environment, a record of a reset, a step
  and the walks of its state and observation ([`env.mli`](../lib/env.mli)),
  whose task [`cart_pole.mli`](../lib/envs/cart_pole.mli) specifies.
- `Fehu_envs.Cart_pole.actions` is the size of its action domain, 2.
- `Nx.Rng.key 0` is the lane's key ℓ, from which every draw of the lane is
  derived (the Keys section of [`lane.mli`](../lib/lane.mli)).
- `Fehu.Lane.start ~limit env key` is a lane at the start of its first
  episode. `~limit` cuts each episode after that many steps
  ([`Fehu.Lane.start`](../lib/lane.mli)); `cart_pole.mli` gives the limit
  Gymnasium uses.
- `Fehu.Lane.policy_key lane` is the key the policy draws from, a new one at
  each step.
- `Nx.Rng.randint ~key actions` is a rank-0 int64 action below the count, as
  a discrete action domain takes it ([`env.mli`](../lib/env.mli)).
- `Fehu.Lane.step env lane a` is the next lane and the step's row. `env`
  must be the environment the lane was started with
  ([`Fehu.Lane.step`](../lib/lane.mli)).
- `t.last`, `t.discount`, `t.score` and `t.length` are fields of the row
  ([`transition.mli`](../lib/transition.mli)): whether the episode ended,
  0 where it terminated, the undiscounted sum of its rewards so far, and its
  rows so far.
- `Nx.item []` reads a rank-0 array. The lane lies on the host, where a
  failing check, such as CartPole's on an action outside its action domain,
  raises at the step that makes it (the defaults of
  [`fehu.mli`](../lib/fehu.mli)).

## Reading order

The interfaces:

- [`fehu.mli`](../lib/fehu.mli): how the modules compose, and the defaults.
- [`env.mli`](../lib/env.mli): environments, episodes and termination.
- [`transition.mli`](../lib/transition.mli): rows, cuts and ends.
- [`lane.mli`](../lib/lane.mli): lanes, rollouts, keys and evaluation.
- [`return.mli`](../lib/return.mli): λ-returns and V-trace.
- [`replay.mli`](../lib/replay.mli): rings of rows and windows of them.
- [`pool.mli`](../lib/pool.mli): simulators with effects.
- [`fehu_envs.mli`](../lib/envs/fehu_envs.mli) and one environment, such as
  [`cart_pole.mli`](../lib/envs/cart_pole.mli).

The pages:

1. [Rollouts](01-rollouts.md): many lanes, compiled, and measuring a
   policy.
2. [Learning from rows](02-learning.md): returns, rings and prioritised
   draws.
3. [Writing an environment](03-environments.md): one environment, checked
   and wrapped.
4. [Coming from Gymnasium](04-gymnasium-comparison.md): other libraries'
   names and fehu's.
5. [Simulators in a pool](05-pools.md): a binding, seeds and failure.

[The examples](../examples/README.md) are one program each, from this random
agent to PPO, IMPALA and SAC.

## Questions

| Question | Interface | Page | Example |
|---|---|---|---|
| How does a row say how its episode ended? | [`transition.mli`](../lib/transition.mli) | [How an episode ends](02-learning.md#how-an-episode-ends) | [01](../examples/01-random-agent/main.ml) |
| Where is the observation an episode ended in? | [`Transition.t`](../lib/transition.mli) `next_observation` | [How an episode ends](02-learning.md#how-an-episode-ends) | [02](../examples/02-q-learning/main.ml) |
| How do I bound an episode's length? | [`Lane.start`](../lib/lane.mli) | [A first program](#a-first-program) | [01](../examples/01-random-agent/main.ml) |
| How do I write an environment? | [`env.mli`](../lib/env.mli) | [Writing an environment](03-environments.md) | — |
| How do I run many lanes, compiled? | [`lane.mli`](../lib/lane.mli) | [Rollouts](01-rollouts.md) | [03](../examples/03-reinforce/main.ml), [05](../examples/05-ppo/main.ml) |
| Why do 8 lanes and 64 give lane 0 the same rows? | Keys, [`lane.mli`](../lib/lane.mli) | [The same keys at any scale](01-rollouts.md#the-same-keys-at-any-scale) | — |
| How do I measure a policy without bias? | Evaluation, [`lane.mli`](../lib/lane.mli) | [Measuring a policy](01-rollouts.md#measuring-a-policy) | every learner |
| Which next value does each row read, and what do I hold fixed? | [`return.mli`](../lib/return.mli) | [Learning from rows](02-learning.md) | [05](../examples/05-ppo/main.ml), [06](../examples/06-impala/main.ml) |
| How do I compute n-step targets? | [`Return.lambda`](../lib/return.mli) | [A ring of rows](02-learning.md#a-ring-of-rows) | [04](../examples/04-dqn/main.ml) |
| How do I draw by priority? | Starts and windows, [`replay.mli`](../lib/replay.mli) | [Prioritised draws](02-learning.md#prioritised-draws) | [04](../examples/04-dqn/main.ml) |
| How do I learn from a dataset? | [`Transition.v`](../lib/transition.mli) | [Rows from a dataset](02-learning.md#rows-from-a-dataset) | — |
| How do I act in a continuous space? | [`env.mli`](../lib/env.mli), [`pendulum.mli`](../lib/envs/pendulum.mli) | [Actions](03-environments.md#actions) | [08](../examples/08-continuous/main.ml), [09](../examples/09-sac/main.ml) |
| How do I normalise observations? | — | — | [08](../examples/08-continuous/main.ml) |
| How do I bind a C library or a process? | [`pool.mli`](../lib/pool.mli) | [Simulators in a pool](05-pools.md) | [07](../examples/07-pool/main.ml) |
| How do I learn on a GPU? | [`lane.mli`](../lib/lane.mli); nx's [Device sets and placement](../../nx/lib/nx.mli) | [On a device](01-rollouts.md#on-a-device) | [07](../examples/07-pool/main.ml) (simulators on the host, policy and learner on a device) |
| Why did a check raise at a later call? | nx's [Waiting and checks](../../nx/lib/nx.mli) | [On a device](01-rollouts.md#on-a-device) | — |
| I know Gymnasium. | — | [Coming from Gymnasium](04-gymnasium-comparison.md) | — |

<!-- quill c42ab3366c82487c242d18b8e1ab4b22 -->
