# fehu

fehu is reinforcement learning on [nx](../nx/README.md). An environment is
two pure functions, a reset and a step, over a state the program holds
([`env.mli`](lib/env.mli)). A lane steps one environment through its
episodes ([`lane.mli`](lib/lane.mli)). Each step makes a row that says
whether its episode terminated or was cut short at a limit on its length,
and keeps the observation the step reached before the next episode
began ([`transition.mli`](lib/transition.mli)). Lanes are nx structures
(`Nx.Ptree`), so [rune](../rune/README.md) maps them over a batch
(`Rune.vmap`), scans a step over time (`Rune.scan`) and compiles the result
(`Rune.jit`). `Fehu.Return` computes returns from rows
([`return.mli`](lib/return.mli)). `Fehu.Replay` keeps the last rows of each
lane in a ring and draws windows from it, each a number of consecutive rows
of one lane ([`replay.mli`](lib/replay.mli)). A pool steps simulators with
effects, such as a C library, as lanes, with a lane's bookkeeping and keys
([`pool.mli`](lib/pool.mli)). The program writes the loop, and [the
examples](examples/README.md) hold the algorithms.

## A first program

This program steps 8 CartPole lanes for 100 steps under a uniform random
policy and counts how the episodes ended. One step is mapped over the lanes
and scanned over time, which makes a *rollout*:

```ocaml {.run}
#require "fehu"
#require "fehu.envs"
#require "nx"
#require "rune"
```

```ocaml {.run}
let () =
  let env = Fehu_envs.Cart_pole.env in
  let lane = Fehu.Lane.ptree env in
  let rows = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor in
  let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Cart_pole.actions) in
  let act l =
    Fehu.Lane.step env l (Nx.Rng.randint ~key:(Fehu.Lane.policy_key l) actions)
  in
  let lanes =
    Rune.vmap
      Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
      (Fehu.Lane.start ~limit:30 env)
      (Nx.Rng.split_batch ~n:8 (Nx.Rng.key 0))
  in
  let _, t =
    Rune.scan lane Nx.Ptree.tensor rows
      (fun ls _ ->
        Rune.vmap Nx.Ptree.(lane @-> returns (pair lane rows)) act ls)
      ~init:lanes
      (Nx.zeros Nx.float32 [| 100; 0 |])
  in
  let count m = Nx.item [] (Nx.count m) in
  let terminated = count (Nx.equal_s t.discount 0.) in
  Format.printf "rows %a: %Ld episodes terminated, %Ld cut@." Nx.pp_shape
    (Nx.shape t.reward) terminated
    (Int64.sub (count t.last) terminated)
```

```output
rows [100; 8]: 35 episodes terminated, 4 cut
```

`Fehu.Lane.ptree` and `Fehu.Transition.ptree` describe lanes and rows to
rune, which maps the step over the 8 lanes and stacks the 100 steps' rows
along a new first axis, time first. `Fehu.Lane.policy_key` gives the policy
a new key at each step, from which it draws the action. A row ends its
episode where its `last` holds. Its `discount` is 0 where CartPole
terminated, and 1 where the limit of 30 steps cut the episode, so a learner
reading the row knows whether to bootstrap, that is to estimate the rewards
that would have followed from the value of the state the episode ended
in. The same function under
`Rune.jit` compiles the whole rollout into one program. [The
guide](doc/index.md) starts from one lane and explains every call.

## Why does fehu exist?

Three mistakes in reinforcement-learning programs raise no error. A learner
that reads an episode cut at a limit on its length as one that terminated
learns that no reward follows the state it stopped in. A loop that restarts an environment
as soon as its episode ends gives the learner the next episode's first
observation in place of the one the episode ended in. Random draws that
depend on the number of environments, or on how the steps are split into
rollouts, make results change with the batch. A loop that steps its
environments one call at a time from the host also pays for every operation
of every step, and cannot be compiled.

In fehu, a row's `discount` is 0 only where the task terminated, so a
learner bootstraps a cut row from the value of the state it was cut in, and
the row's `last` holds at every end
([`transition.mli`](lib/transition.mli)). A row keeps its
`next_observation`, the step's own result, while the lane holds the next
episode's reset. Every draw is addressed by the lane, the episode and the
step's place in it (the Keys section of [`lane.mli`](lib/lane.mli)), so lane
`i` meets the same initial states and noise among 8 lanes or 64, and in one
rollout or two. Lanes are data under `Rune.vmap`, `Rune.scan` and
`Rune.jit`, and [`examples/05-ppo`](examples/05-ppo/main.ml) runs one PPO
iteration, the rollout, the returns and the fit, as one compiled call.

## When should you not use fehu?

- You want to call an algorithm. fehu has none; the examples are programs
  to copy.
- You need action spaces, wrappers, a registry or rendering. The
  environment's module exports its action domain, a limit on an episode's
  length is `Fehu.Lane.start`'s `limit`, a wrapper is a function over the
  environment's record ([Writing an environment](doc/03-environments.md)),
  and [hugin](../hugin/README.md) draws.
- Your simulators step asynchronously or at different speeds. A pool's step
  returns once every simulator has stepped ([`pool.mli`](lib/pool.mli)).
- Your environment's reset is expensive. A lane runs the next episode's
  reset at every step ([`Fehu.Lane.step`](lib/lane.mli)).
- Your agents are rewarded separately. A step returns one reward.
- You step one environment at a time without compiling. An eager step is a
  series of array operations on rank-0 arrays
  ([What a step costs](doc/01-rollouts.md#what-a-step-costs)).
- You want observation normalisation as a wrapper. It is model state, which
  the program keeps
  ([`examples/08-continuous`](examples/08-continuous/main.ml)).

## Where next

- [The guide](doc/index.md) installs fehu, explains each call of one lane's
  loop, and ends with the reading order and a table of questions.
- The interfaces, in reading order: [`fehu.mli`](lib/fehu.mli),
  [`env.mli`](lib/env.mli), [`transition.mli`](lib/transition.mli),
  [`lane.mli`](lib/lane.mli), [`return.mli`](lib/return.mli),
  [`replay.mli`](lib/replay.mli), [`pool.mli`](lib/pool.mli), then the
  environments, [`fehu_envs.mli`](lib/envs/fehu_envs.mli).
- [The examples](examples/README.md) teach one algorithm or idea each, from
  a random agent to PPO, IMPALA and SAC.
- Readers who know Gymnasium, Stable-Baselines3, CleanRL or PureJaxRL find
  their names in [Coming from Gymnasium](doc/04-gymnasium-comparison.md).
- [The tests](test/) and [the benchmarks](bench/bench_fehu.ml) are for those
  who change fehu.

## Licence

fehu is distributed under the ISC licence, as raven is.

<!-- quill 9c573df1948e6a5ce9a0f86e07271864 -->
