# Reviewing fehu

## Design

- A value without a referent a learner can point at: a trainer, an agent,
  an algorithm, a space, a wrapper type. Algorithms are programs over lanes,
  returns and rings, and live in the examples.
- A second way to step an environment: everything a lane does a pool does
  through the same bookkeeping, and nothing else steps.

## Semantics

References: dm_env's documentation for an episode's boundary as two facts;
Pardo et al., "Time Limits in Reinforcement Learning" (2018) for cutting;
Espeholt et al., "IMPALA" (2018) for V-trace; Schaul et al., "Prioritized
Experience Replay" (2016) for proportional priorities; Gymnasium's
`reset`/`step` contract and its environments' equations as datapoints.

Failure here is a learning signal silently wrong: a cut treated as a
termination or the reverse, a value bootstrapped across an episode's end,
a draw that depends on the number of lanes, a window that crosses an
episode or reads a slot already overwritten.

- Termination and cutting through Lane, Pool, Return and Replay; an episode
  of one step; every lane ending at once.
- The key schedule: a lane's rows equal alone, among many lanes, split in
  segments, and compiled.
- A pool's rows against the rows its lanes' bookkeeping makes, through a
  binding that raises.
