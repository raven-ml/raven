# Examples

Each example is one `main.ml`, read top to bottom, and teaches what no
other example does. Its header says what one call or one step does, why its
rows and targets are right, and what it must reach. Start with `01`. The
test suite runs `01` and checks its output against `main.expected`. `02` to
`09` learn from key 0 and exit 1 if they stay below the threshold their
header states.

| Example | Teaches | Values it introduces |
|---|---|---|
| [`01-random-agent`](01-random-agent/main.ml) | the lane loop, eagerly, and how each episode ended | `Fehu.Lane.start`, `Fehu.Lane.policy_key`, `Fehu.Lane.step`, `Fehu_envs.Cart_pole.env`, `Nx.Rng.randint` |
| [`02-q-learning`](02-q-learning/main.ml) | a learning rule written on one row's fields, and a policy that folds its key to draw twice | `Fehu.Lane.observation`, `Fehu.Transition.t`, `Fehu_envs.Grid_world`, `Nx.Rng.fold_in` |
| [`03-reinforce`](03-reinforce/main.ml) | the smallest compiled learning loop, with Monte Carlo returns over the rows whose episode ends inside the rollout | `Fehu.Lane.ptree`, `Fehu.Transition.ptree`, `Fehu.Return.lambda`, `Fehu.Lane.first_episodes`, `Nx.Rng.split_batch`, `Rune.vmap`, `Rune.scan`, `Rune.jit`, `Rune.grad` |
| [`04-dqn`](04-dqn/main.ml) | a ring carried through a compiled call, 3-step targets from its windows, prioritised draws and a target network | `Fehu.Replay.empty`, `Fehu.Replay.add`, `Fehu.Replay.valid`, `Fehu.Replay.take`, `Nx.inverse_cdf`, `Nx.Rng.fold_in_tensor` |
| [`05-ppo`](05-ppo/main.ml) | a whole iteration as one compiled call, with λ-returns from each row's own next value and lanes carried across iterations | `Nx.Rng.permutation_at` |
| [`06-impala`](06-impala/main.ml) | V-trace under a lagged behaviour policy, with its inputs held fixed | `Fehu.Return.vtrace`, `Rune.detach` |
| [`07-pool`](07-pool/main.ml) | a level generator in OCaml bound as simulators, seeds made into levels, and a policy and learner on a device set | `Fehu.Pool`, `Fehu.Transition.walk`, `Nx.Ptree.stack`, `Nx.Ptree.place_fixed`, `Nx.Rng.place` |
| [`08-continuous`](08-continuous/main.ml) | a Gaussian policy over a float action, observation statistics kept as model state, and reward scaling | `Fehu_envs.Pendulum.env` |
| [`09-sac`](09-sac/main.ml) | a bounded action by tanh squashing, windows of one row, and a task that ends only by cuts | `Fehu.Replay.uniform`, `Fehu_envs.Pendulum.max_torque` |

## Start from

- Tabular methods, or methods with no network: `02`.
- Monte Carlo policy gradients: `03`. A method that learns a value and
  bootstraps from it starts from `05`.
- DQN and its variants: `04`.
- On-policy actor-critics such as A2C and PPO, compiled: `05`.
- Lagged or distributed actors: `06`.
- A C library, a process or a generator with mutable state: `07`.
- Continuous on-policy methods: `08`.
- Continuous off-policy methods such as SAC and TD3: `09`.

## Running

From an example's directory, `dune exec ./main.exe` runs it. From fehu's
directory, `dune build @learn` runs `02` to `09`, each to its threshold.
The examples compute on the host. `07` runs its policy and learner on a
device set, the CPU by default, and on a GPU with
`dune exec ./main.exe -- --device CUDA` or `-- --device METAL`.

[The guide](../doc/index.md) explains the calls these programs make.
