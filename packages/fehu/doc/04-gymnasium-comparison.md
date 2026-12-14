# Coming from Gymnasium

This page maps the names of Gymnasium, Stable-Baselines3, CleanRL, gymnax
and PureJaxRL to fehu's, and each row links the interface that states the
behaviour of fehu's side. [The guide](index.md) explains a lane call by
call.

## Names

| Gymnasium or Stable-Baselines3 | fehu | Stated in |
|---|---|---|
| `gymnasium.Env` | `Fehu.Env.t`, a record of `reset`, `step` and two walks | [`env.mli`](../lib/env.mli) |
| `env.reset(seed=0)` | `Fehu.Lane.start env (Nx.Rng.key 0)` | Keys, [`lane.mli`](../lib/lane.mli) |
| `env.step(action)` and its five results | `Fehu.Lane.step env lane action`: the next lane and a row | [`lane.mli`](../lib/lane.mli) |
| `terminated` | the row's `discount` is 0 | [`transition.mli`](../lib/transition.mli) |
| `terminated or truncated` | the row's `last` | [`transition.mli`](../lib/transition.mli) |
| `TimeLimit(env, max_episode_steps=n)` | `Fehu.Lane.start ~limit:n` | [`lane.mli`](../lib/lane.mli) |
| a vector env's autoreset, and `info["final_obs"]` under `AutoresetMode.SAME_STEP` | the restart in the step that ends the episode, and the row's `next_observation` | [`lane.mli`](../lib/lane.mli), [`transition.mli`](../lib/transition.mli) |
| `info` | parts of the observation | [`env.mli`](../lib/env.mli) |
| `action_space` | the action domain the module exports, such as `Fehu_envs.Cart_pole.actions` | [`env.mli`](../lib/env.mli) |
| `observation_space` | `walk_observation` and `walk_state` | [`env.mli`](../lib/env.mli) |
| `env.action_space.sample()` | `Nx.Rng.randint ~key:(Fehu.Lane.policy_key lane) n` | [`lane.mli`](../lib/lane.mli) |
| `gym.make("CartPole-v1")` | `Fehu_envs.Cart_pole.env`, with `~limit:500` | [`cart_pole.mli`](../lib/envs/cart_pole.mli) |
| `gym.make("MountainCar-v0")` | `Fehu_envs.Mountain_car.env`, with `~limit:200` | [`mountain_car.mli`](../lib/envs/mountain_car.mli) |
| `gym.make("Pendulum-v1")` | `Fehu_envs.Pendulum.env`, with `~limit:200` | [`pendulum.mli`](../lib/envs/pendulum.mli) |
| `SyncVectorEnv` | `Rune.vmap` of `Fehu.Lane.step`, over lanes started from the rows of `Nx.Rng.split_batch` | [`lane.mli`](../lib/lane.mli) |
| `AsyncVectorEnv`, EnvPool | `Fehu.Pool`, whose step returns once every simulator has stepped | [`pool.mli`](../lib/pool.mli) |
| a wrapper | a function over the record, `{ env with step = … }` | [`env.mli`](../lib/env.mli) |
| `RecordEpisodeStatistics` | the row's `score` and `length` | [`transition.mli`](../lib/transition.mli) |
| `NormalizeObservation`, `VecNormalize` | model state the program keeps | [`examples/08-continuous`](../examples/08-continuous/main.ml) |
| `evaluate_policy` | `Fehu.Lane.first_episodes` of lanes just started | Evaluation, [`lane.mli`](../lib/lane.mli) |
| `RolloutBuffer.compute_returns_and_advantage` | `Fehu.Return.lambda` | [`return.mli`](../lib/return.mli) |
| `ReplayBuffer(handle_timeout_termination=True)` | `Fehu.Replay` of rows, whose `discount` is 1 at a cut | [`transition.mli`](../lib/transition.mli), [`replay.mli`](../lib/replay.mli) |
| `model.learn` | an example's loop | [the examples](../examples/README.md) |
| `env.render()` | a plot drawn with [hugin](../../hugin/README.md) | — |

## One loop

A uniform random policy on MountainCar for 3 episodes, in Python:

```python
import gymnasium as gym

env = gym.make("MountainCar-v0")
obs, info = env.reset(seed=0)
for _ in range(3):
    score, length, done = 0.0, 0, False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        score, length = score + reward, length + 1
        done = terminated or truncated
    print(score, length, "terminated" if terminated else "cut")
    obs, info = env.reset()
```

and with fehu:

```ocaml {.run}
#require "fehu"
#require "fehu.envs"
#require "nx"
```

```ocaml {.run}
let env = Fehu_envs.Mountain_car.env
let actions = Nx.scalar Nx.int64 (Int64.of_int Fehu_envs.Mountain_car.actions)

let () =
  let lane = ref (Fehu.Lane.start ~limit:200 env (Nx.Rng.key 0)) in
  for _ = 1 to 3 do
    let ended = ref false in
    while not !ended do
      let a = Nx.Rng.randint ~key:(Fehu.Lane.policy_key !lane) actions in
      let l, t = Fehu.Lane.step env !lane a in
      lane := l;
      if Nx.item [] t.last then begin
        ended := true;
        Printf.printf "score %g, length %Ld, %s\n" (Nx.item [] t.score)
          (Nx.item [] t.length)
          (if Nx.item [] t.discount = 0. then "terminated" else "cut")
      end
    done
  done
```

```output
val env :
  ('a Fehu_envs.Mountain_car.state, 'a Nx.float32_t, 'a Nx.int64_t, 'a)
  Fehu.Env.t =
  {Fehu.Env.reset = <fun>; step = <fun>; walk_state = <fun>;
   walk_observation = <fun>}
val actions : (int64, Nx.Dtype.int64_elt, Nx.host) Nx.t = int64 [] 3
score -200, length 200, cut
score -200, length 200, cut
score -200, length 200, cut
```

The row carries the score and the length that the Python loop sums, and the
lane has restarted by the time the row says the episode ended, so the loop
calls no reset. The policy draws from the lane's policy key, where
`sample()` draws from the action space's own generator.

## Stable-Baselines3 and CleanRL

fehu has no algorithm classes. CleanRL's single files map to examples:
`ppo.py` to [`05-ppo`](../examples/05-ppo/main.ml), `dqn.py` to
[`04-dqn`](../examples/04-dqn/main.ml), `ppo_continuous_action.py` to
[`08-continuous`](../examples/08-continuous/main.ml) and
`sac_continuous_action.py` to [`09-sac`](../examples/09-sac/main.ml).
CleanRL's `next_done` is `terminations or truncations`, the row's `last`.
Its advantages mask the next value with `1 - next_done`; fehu's return reads
the row's `discount`, which is 1 at a cut
([`return.mli`](../lib/return.mli)).

## gymnax and PureJaxRL

| gymnax or PureJaxRL | fehu |
|---|---|
| `env.reset_env(key, params)`, `env.step_env(key, state, action, params)` | `Fehu.Env.t`'s `reset` and `step`; parameters are constants their functions close over, scalars given to `_s` operations and arrays made at the key's placement ([`env.mli`](../lib/env.mli)) |
| `env.step`, which resets with `jax.lax.select` where an episode ended | `Fehu.Lane.step`, which selects with `Nx.where` |
| `info["final_observation"]` | the row's `next_observation` |
| `jax.vmap`, `jax.lax.scan`, `jax.jit` | `Rune.vmap`, `Rune.scan`, `Rune.jit` |
| `LogWrapper`'s `returned_episode_returns` and `returned_episode_lengths` | `score` and `length` where `last` holds |
| a chain of `jax.random.split` | keys addressed by lane, episode and length (the Keys section of [`lane.mli`](../lib/lane.mli)) |
| `NormalizeVecObservation` | model state the program keeps |

## No counterpart

A program names an environment by its module, where Gymnasium looks one up
in a registry. The module exports its action domain, and an observation's
structure is its walk, where Gymnasium has spaces. fehu renders nothing, and
`info` is a part of the observation.

<!-- quill 74cdc3cac46de2edbea8d84b7d4282a5 -->
