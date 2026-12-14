(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Reinforcement-learning environments stepped through their episodes on
    nx, and the rows, returns and windows a learner takes from their steps.

    An environment ({!Env}) is a task's dynamics as two pure functions over
    an explicit state. A lane ({!Lane}) steps one environment through its
    episodes. Each step returns the next lane and a row ({!Transition}) that
    says whether the step ended its episode, by a termination or a cut.
    Under [Rune.vmap] one step steps many lanes. A rollout is [Rune.scan] of
    that step over time, and [Rune.jit] compiles a rollout into one program.
    {!Return} computes λ-returns and V-trace from rows. {!Replay} keeps rows
    in a ring and draws windows of them. {!Pool} steps simulators with
    effects as lanes, with a lane's bookkeeping and keys.

    The program writes the loop, with its own policy, loss and optimiser,
    which [Kaun]'s layers, [Vega]'s optimisers and [Norn]'s distributions
    help it build. The environments of [Fehu_envs] are written with this
    interface. The modules read in the order {!Env}, {!Transition},
    {!Lane}, {!Return}, {!Replay}, {!Pool}.

    The life cycle of a program is:
    + take an environment ({!Env}), such as one of [Fehu_envs];
    + start lanes from a key and roll them out ({!Lane}), which makes rows
      ({!Transition});
    + compute targets from the rows ({!Return}), or add them to a ring and
      draw windows of them ({!Replay});
    + update the policy with the program's own loss and optimiser;
    + measure the policy on lanes just started ({!Lane.first_episodes}).

    For simulators with effects, a pool ({!Pool}) takes the place of lanes.

    Unless a function's doc says otherwise:
    - it changes none of its arguments and returns new arrays, so it runs
      under [Rune.vmap], [Rune.scan] and [Rune.jit];
    - it computes on the device set where its arrays and keys lie, and
      returns its arrays there ({!Nx.section-devices});
    - it raises [Invalid_argument] naming itself for a mistake in shapes,
      integers or structure, at the call or where [Rune] traces it.

    A function whose doc says it "fails an {!Nx.check}" checks a condition
    on array elements. Called eagerly, a failed check raises at the call on
    the host, and at a later wait on another set ({!Nx.section-waiting}). In
    a call that [Rune.jit] compiles, it raises as the call returns on the
    host, and the call's results are lost, and at a later wait on another
    set, as rune's Checks section states. {!Pool} is the exception to the
    first two defaults, as its preamble says. *)

module Env = Env
module Transition = Transition
module Lane = Lane
module Return = Return
module Replay = Replay
module Pool = Pool
