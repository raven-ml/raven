(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Environments, which write a task's dynamics as two pure functions over
    an explicit state.

    An {e environment} is a record of two pure functions and two walks. [reset]
    draws an initial state and its observation from a key. [step] maps a key, a
    state and an action to the next state, its observation, the reward and
    whether the task reached a terminal state. [walk_state] and
    [walk_observation] describe the state and the observation as nx structures
    ({!Nx.Ptree}), which {!Lane} reads. Every draw comes from the key, so the
    same key, state and action give the same result.

    An {e episode} is the steps from a reset to the step that ends it. A step
    {e terminates} the episode when the task reaches a terminal state, after
    which no reward follows. A limit on the episode's length, or a
    simulator's or a log's truncation, may also end it short of its
    termination ({!Transition}), and a step never reports that.

    An environment's type names the device set ['d] its arrays lie on
    ({!Nx.section-devices}). A record literal of polymorphic functions
    generalises in ['d], so one definition serves the host and every set,
    and so does [{ env with step = … }] written over a defined environment
    [env]. The result of applying a function, such as a wrapper [scale] in
    [scale 0.5 env], is weak in ['d] by OCaml's value restriction, and its
    first use fixes the set it serves. An environment that serves every set
    must give each scalar constant as an OCaml number to an [_s] operation,
    as in [Nx.mul_s u 0.1] or [Nx.less_s a 2L], and must make each array
    constant in [reset] at [Nx.Rng.placement k], or keep it in the state. An
    array bound at top level fixes ['d] to the host.

    A state, and an observation, must have the same visits
    ({!Nx.Ptree.val-visits}), dtypes and shapes after a reset as after a
    step, as {!Lane.step} checks. A part whose presence varies must keep a
    fixed shape, with a mask. A fact the program reads, such as whether the
    task succeeded, must be a part of the observation. A task that ends
    after a fixed time must keep the remaining time in its state and
    observation, and terminate when none remains. A bound on an episode's
    length that is not part of the task is {!Lane.start}'s [limit].

    An environment's {e action domain} is the actions its step accepts. A
    discrete action is a rank-0 int64 index, as [Nx.argmax] and
    [Nx.Rng.categorical] make. A continuous action is a float array of fixed
    shape. An environment's module exports its action domain, such as a
    count of actions or a bound on them. A task with effects, such as a C
    library or a process, cannot be traced or mapped, and a pool steps it
    instead ({!Pool}).

    This environment is a point that drifts on a line, pushed left or right.
    Its record is a literal of polymorphic functions and nx's walks, so it
    generalises in ['d]. It makes its arrays at its key's placement and
    gives its scalar constants to [_s] operations, so one definition serves
    every set.
    {[
    let uniform k =
      Nx.Rng.uniform_at (Nx.Rng.placement k) ~key:k Nx.float32 [||]

    let drift =
      { Fehu.Env.reset = (fun k ->
          let x = Nx.sub_s (uniform k) 0.5 in (~state:x, ~observation:x));
        step = (fun k x a ->
          let ok = Nx.(logical_and (greater_equal_s a 0L) (less_s a 2L)) in
          Nx.check Nx.Ptree.unit ok () (fun _ () -> Invalid_argument "drift");
          let push = Nx.sub_s (Nx.mul_s (Nx.cast Nx.float32 a) 0.2) 0.1 in
          let x = Nx.add x (Nx.add push (Nx.mul_s (uniform k) 0.01)) in
          (~state:x, ~observation:x, ~reward:(Nx.neg (Nx.abs x)),
           ~terminated:(Nx.greater_s (Nx.abs x) 1.)));
        walk_state = Nx.Ptree.Walk.tensor;
        walk_observation = Nx.Ptree.Walk.tensor }
    ]} *)

type ('s, 'o, 'a, 'd) t = {
  reset : 'd Nx.Rng.key -> state:'s * observation:'o;
      (** [reset k] is an initial state and its observation. It must draw
          only from [k]. A draw from another key, such as one bound at top
          level, repeats across lanes and episodes unnoticed. *)
  step :
    'd Nx.Rng.key ->
    's ->
    'a ->
    state:'s
    * observation:'o
    * reward:'d Nx.float32_t
    * terminated:'d Nx.bool_t;
      (** [step k s a] is the state after action [a] in [s], its
          observation, the reward, and whether the step terminated the
          episode. The reward and the termination are rank 0. It must draw
          only from [k], and must check [a] against the action domain with
          {!Nx.check}. *)
  walk_state : 'p 'q. ('p, 'q, 'd, 'd) Nx.Ptree.Walk.cursor -> 's -> 's;
      (** [walk_state] walks a state. *)
  walk_observation : 'p 'q. ('p, 'q, 'd, 'd) Nx.Ptree.Walk.cursor -> 'o -> 'o;
      (** [walk_observation] walks an observation. *)
}
(** The type for environments with states ['s], observations ['o] and
    actions ['a] on the device set ['d]. *)
