(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Transitions, the rows that steps make, and their structure.

    A {e row} is one step of one episode of one lane ({!Lane}), as a
    transition records it. A transition holds one row, as {!Lane.step}
    makes it, with [reward], [discount], [last], [score] and [length] of
    rank 0. It may also hold rows stacked along leading axes: [[lanes]] from
    {!Pool.val-step}, [[T; N]] as [Rune.scan] stacks [T] steps of [N]
    lanes, and [[window; n]] for [n] windows from {!Replay.take}. Rows
    stacked over time are {e time first}, in the sense that their axis 0 is
    time.

    An episode is {e cut} when it ends short of its termination ({!Env}),
    by a limit ({!Lane.start}, {!Pool.start}) or by a simulator's or a
    log's truncation. An episode {e ends} where it terminates or is cut. *)

(** {1:rows Rows}

    Rows made by {!v}, which {!Lane.step} and {!Pool.val-step} use for
    every row, have [discount] [0.] or [1.], and [last] wherever [discount]
    is [0.]. Rows rebuilt by a structure operation, such as a ring's
    unwritten zeros, may hold any elements, and {!Return} accepts any. *)

type ('o, 'a, 'd) t = private {
  observation : 'o;  (** The observation the action was taken in. *)
  action : 'a;  (** The action. *)
  reward : 'd Nx.float32_t;  (** The reward. *)
  discount : 'd Nx.float32_t;
      (** [0.] where the episode terminated, [1.] elsewhere. *)
  last : 'd Nx.bool_t;
      (** [true] where the episode ended, by a termination or a cut. *)
  next_observation : 'o;
      (** The observation the step reached, kept even where the step ended
          the episode. *)
  score : 'd Nx.float32_t;
      (** The undiscounted sum of the episode's rewards through this row,
          as {!Lane.step} and {!Pool.val-step} make it, with Kahan's
          compensated summation, which carries each addition's rounding
          error into the next. *)
  length : 'd Nx.int64_t;
      (** The number of the episode's rows through this one, from [1]. *)
}
(** The type for transitions with observations ['o] and actions ['a] on the
    device set ['d]. *)

val v :
  observation:'o ->
  action:'a ->
  reward:'d Nx.float32_t ->
  terminated:'d Nx.bool_t ->
  truncated:'d Nx.bool_t ->
  next_observation:'o ->
  score:'d Nx.float32_t ->
  length:'d Nx.int64_t ->
  ('o, 'a, 'd) t
(** [v ~observation ~action ~reward ~terminated ~truncated ~next_observation
    ~score ~length] is the transition whose [discount] is [1 - terminated]
    and whose [last] is [terminated || truncated], its other fields as
    given. A row where both flags hold records a termination.

    A program makes the rows of recorded steps, such as a dataset's, with
    [v] from the record's terminated and truncated flags, and must then give
    [score] and [length] as {!Lane.step} makes them, the running sum of the
    episode's rewards and the count of its rows from [1], both restarting
    after each end.

    Raises [Invalid_argument] as [Nx.logical_or] does if [terminated] and
    [truncated] do not broadcast. *)

(** {1:structures Structures}

    A transition's fields walk in declaration order, at paths named after
    them, so rows are an nx structure that [Rune.vmap], [Rune.scan] and
    [Rune.jit] take and that {!walk} moves between sets. *)

val ptree :
  ('o, 'd) Nx.Ptree.t -> ('a, 'd) Nx.Ptree.t -> (('o, 'a, 'd) t, 'd) Nx.Ptree.t
(** [ptree o a] describes transitions whose observations [o] describes and
    whose actions [a] describes. A lane's rows are described by
    [ptree (Nx.Ptree.v (fun c o -> env.walk_observation c o)) a]. *)

val walk :
  (('p, 'q, 'd, 'e) Nx.Ptree.Walk.cursor -> 'o -> 'o2) ->
  (('p, 'q, 'd, 'e) Nx.Ptree.Walk.cursor -> 'a -> 'a2) ->
  ('p, 'q, 'd, 'e) Nx.Ptree.Walk.cursor ->
  ('o, 'a, 'd) t ->
  ('o2, 'a2, 'e) t
(** [walk wo wa c t] walks [t] at [c], its observations with [wo], its
    action with [wa] and its other arrays with {!Nx.Ptree.Walk.tensor}. Rows
    move between sets with {!Nx.Ptree.place_fixed}, as
    [Nx.Ptree.place_fixed (fun c t -> walk wo wa c t) p rows]. *)
