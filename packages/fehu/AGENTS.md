# fehu

Reinforcement learning as values over nx. An environment is a record of two
pure functions; a lane steps one across its episodes and restarts it in the
step that ends one, so `Rune.vmap`, `Rune.scan` and `Rune.jit` compose over
it. Rows record termination and cutting apart, Return computes λ-returns and
V-trace as segmented scans, Replay is a ring addressed by window starts, and
Pool steps effectful simulators as lanes.

- fehu depends on nx only. Users apply rune, kaun, norn and vega in their own
  code, as the examples do; fehu ships no algorithm.
- Every draw is addressed by a lane's key, its episode and its length, never
  by the number of lanes or by a counter: a change that makes rows depend on
  batching or segmentation breaks the key schedule's law.
- `dune build @packages/fehu/learn` runs the learning examples, each to its
  threshold; run it after any change to the core.
