(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Lanes, each an environment stepped through its episodes.

    A {e lane} holds one environment's state and observation, the key it
    was started from, ℓ ({!section-keys}), its episode's index, the
    episode's length and score so far, and, if it has one, its {e limit},
    the number of steps after which it cuts each episode. Stepping a lane
    returns the next lane and the step's row ({!Transition}), and leaves the
    lane unchanged. When the row ends its episode, the next lane has
    {e restarted}, in the sense that it holds the state and observation of
    the next episode's reset, while the row keeps the step's own result as
    [next_observation]. The program steps a restarted lane as it steps any
    other.

    The {e policy} is the program's choice of each action, from the lane's
    observation and a key the lane gives for each step ({!policy_key}). A
    lane never calls it.

    [Rune.vmap] of {!step} steps [N] lanes in one call. A {e rollout} is
    [Rune.scan] of a step of [N] lanes over [T] steps, and its rows are
    [[T; N; …]]. Lanes carried into the next rollout continue their
    episodes. A lane computes on the device set of the key it was started
    from. The walks of {!ptree} and of the environment keep a lane's arrays
    on that set, so a program must start a lane on the set where it will
    step it. Stepping lanes on a set other than the host's is untested.

    The life cycle of lanes is:
    + {!start} one lane from a key, or [N] lanes under [Rune.vmap] from the
      rows of [Nx.Rng.split_batch];
    + read {!observation} and {!policy_key}, from which the policy chooses
      an action;
    + {!step} with that action, which returns the next lane and the row.

    A program repeats the last two as a rollout and carries the lanes on. A
    lane holds only arrays and its limit, so a program never closes one,
    and OCaml's garbage collector frees it.

    This starts 64 lanes from the rows of [split_batch] and rolls them out
    for 128 steps of a uniform random policy under [Rune.jit]. {!ptree} and
    {!Transition.ptree} describe the lanes and the rows to rune.
    [Rune.vmap] maps the step over the 64 lanes and [Rune.scan] stacks its
    rows over the 128 steps, so the rows are [[128; 64]].
    {[
    let env = Fehu_envs.Cart_pole.env
    let lane = Fehu.Lane.ptree env
    let row = Fehu.Transition.ptree Nx.Ptree.tensor Nx.Ptree.tensor
    let steps = Nx.Ptree.(lane @-> returns (pair lane row))

    let act l =
      let key = Fehu.Lane.policy_key l in
      Fehu.Lane.step env l (Nx.Rng.randint ~key (Nx.scalar Nx.int64 2L))
    let rollout ls =
      Rune.scan lane Nx.Ptree.tensor row (fun ls _ -> Rune.vmap steps act ls)
        ~init:ls (Nx.zeros Nx.float32 [| 128; 0 |])
    let from_key = Nx.Ptree.(Nx.Rng.ptree @-> returns lane)
    let roots = Nx.Rng.split_batch ~n:64 (Nx.Rng.key 0)
    let lanes = Rune.vmap from_key (Fehu.Lane.start env) roots
    let lanes, rows = Rune.jit steps rollout lanes
    ]} *)

(** {1:keys Keys}

    Every draw of a lane, and of a pool's lane ({!Pool}), comes from a key
    addressed by the lane's key ℓ, which is the key given to {!start}, by
    its episode [e], counted from [0], and by [n], which is [0] for the
    episode's reset and, for a step and the policy that chooses its action,
    the length of the row the step makes. With
    K{_e} = [Nx.Rng.fold_in_tensor ℓ e] and
    k{_n} = [Nx.Rng.fold_in_tensor] K{_e} [n]:
    - the environment's reset draws from [Nx.Rng.fold_in] k{_0} [1], and
      its step that makes the row of length [n] from [Nx.Rng.fold_in] k{_n}
      [1];
    - the policy draws from the step's {e policy key},
      [Nx.Rng.fold_in] k{_n} [0] for [n ≥ 1], which {!policy_key} returns
      before the step that makes the row of length [n].

    ℓ, K{_e} and k{_n} are only folded, and each drawn key is only drawn, so
    no key is used two ways. The program must not draw from or split ℓ.

    Batched lanes take ℓ from the rows of
    [Nx.Rng.split_batch ~n:lanes root], which spends [root] ({!Nx.Rng}).
    Row [i] is [root]'s block [i] whatever [lanes] is
    ({!Nx.Rng.val-split}). A lane's keys, initial states and environment
    noise at each episode and length are therefore functions of ℓ alone,
    whatever the number of lanes, the split of its steps into rollouts and
    the policy's actions in earlier episodes. Two policies whose lanes start
    from the same keys meet, episode by episode, the same initial states
    and the same noise.

    Rows are then equal bit for bit at any number of lanes and any split
    into rollouts, eager or compiled, unless the environment or the policy
    reduces or contracts floats, as a sum or a matrix product does, or,
    compiled, runs a function that rune's Numerics section does not state
    exact on its device. rune lets the order in which a float reduction or
    contraction combines its terms depend on the batch ([Rune.vmap]) and on
    the compiled program. *)

(** {1:lanes Lanes}

    {!start} and {!step} run [env]'s functions in a scope that gives no
    keys, so a draw that names no key raises [Invalid_argument]. *)

type ('s, 'o, 'd) t
(** The type for lanes of an environment with states ['s] and observations
    ['o] on the device set ['d]. *)

val ptree : ('s, 'o, 'a, 'd) Env.t -> (('s, 'o, 'd) t, 'd) Nx.Ptree.t
(** [ptree env] describes [env]'s lanes, for [Rune.vmap], [Rune.scan] and
    [Rune.jit]. Its walk reports the limit, so [Rune.jit] keeps a program
    per limit. *)

val start :
  ?limit:int -> ('s, 'o, 'a, 'd) Env.t -> 'd Nx.Rng.key -> ('s, 'o, 'd) t
(** [start ~limit env key] is a lane whose key ℓ is [key] ({!section-keys}),
    holding the reset of its first episode. The step that makes an
    episode's row of length [limit] cuts it, and without [limit] the lane
    cuts none.

    Raises [Invalid_argument] if [limit < 1]. Passes on what [env.reset]
    raises. *)

val observation : ('s, 'o, 'd) t -> 'o
(** [observation t] is the observation the next action is taken in. *)

val state : ('s, 'o, 'd) t -> 's
(** [state t] is the state the next action is taken in. *)

val policy_key : ('s, 'o, 'd) t -> 'd Nx.Rng.key
(** [policy_key t] is the policy key of [t]'s next step ({!section-keys}),
    a new one at every step. A policy that draws more than once must fold it
    ([Nx.Rng.fold_in]). Eagerly it costs three key derivations. *)

val step :
  ('s, 'o, 'a, 'd) Env.t ->
  ('s, 'o, 'd) t ->
  'a ->
  ('s, 'o, 'd) t * ('o, 'a, 'd) Transition.t
(** [step env t a] is the next lane and the row of the step that takes
    action [a] in [t]. The row is {!Transition.v}'s, with the limit's cut
    as [truncated], so its [last] holds where the episode terminated or the
    limit cut it, and there the next lane has restarted. A step runs
    [env.step], then [env.reset] of the next episode whether or not the
    episode ends, from that episode's reset key, the same at every step of
    the current one. It also runs one [Nx.where] per array of the state and
    observation, four more and a compensated sum for the episode's
    bookkeeping, and six key derivations.

    [env] must be the environment [t] was started with. Another environment
    of the same type steps [t] with its own dynamics, unnoticed.

    Raises [Invalid_argument] if [env.step]'s reward or termination is not
    rank 0, or if a reset's and a step's state or observation differ in
    visits ({!Nx.Ptree.val-visits}), dtype or shape, naming the first path
    where they differ. Passes on what [env.step] and [env.reset] raise. *)

(** {1:evaluation Evaluation}

    A mean of the scores of the episodes that end within a rollout favours
    short episodes, since a lane whose episodes are short ends more of them.
    The first episode of a lane just started, stepped for at least [limit]
    steps, always ends within the rollout. The first episodes of [N] lanes
    are thus [N] independent episodes of the policy, whatever their lengths,
    and an evaluation starts lanes for them and reads {!first_episodes}. *)

val first_episodes :
  limit:int ->
  last:'d Nx.bool_t ->
  score:'d Nx.float32_t ->
  length:'d Nx.int64_t ->
  'd Nx.float32_t * 'd Nx.int64_t
(** [first_episodes ~limit ~last ~score ~length] is the score and length of
    each lane's first episode, arrays of [last]'s shape without its axis 0,
    from the rows [[T; …]] of lanes just started with [limit] and stepped
    [T] times.

    Raises [Invalid_argument] if [last] has no axis or [T < limit]. Fails an
    {!Nx.check} if a lane's row 0 has a length other than [1], as for a lane
    stepped before the rollout, or if a lane has no [last] row. *)
