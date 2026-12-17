(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Lanes started and stepped together, eagerly and compiled.

    Actions are single arrays: a rank-0 int64 for a discrete environment, a
    float32 [[1]] for a continuous one. *)

type ('o, 'a) policy = Nx.host Nx.Rng.key -> 'o -> 'a
(** A policy draws its action from a lane's policy key and observation. *)

val discrete : int -> ('o, Nx.host Nx.int64_t) policy
(** [discrete n] draws uniformly from [[0, n)] with [Nx.Rng.randint]. *)

val torque : low:float -> high:float -> ('o, Nx.host Nx.float32_t) policy
(** [torque ~low ~high] draws a float32 [[1]] uniformly from [[low, high)]:
    [u (high - low) + low] for [u] uniform in [[0, 1)], rounded to
    float32. *)

val start_keys :
  ?limit:int ->
  ('s, 'o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Env.t ->
  Nx.host Nx.Rng.key ->
  ('s, 'o, Nx.host) Fehu.Lane.t
(** [start_keys ~limit env keys] is one lane per row of the batch [keys],
    [Rune.vmap] of [Fehu.Lane.start]. [Nx.Rng.reshape [|1|] k] makes a batch
    of one key. *)

val start :
  ?limit:int ->
  ('s, 'o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Env.t ->
  lanes:int ->
  Nx.host Nx.Rng.key ->
  ('s, 'o, Nx.host) Fehu.Lane.t
(** [start ~limit env ~lanes key] is
    [start_keys ~limit env (Nx.Rng.split_batch ~n:lanes key)]. *)

val transitions :
  ('s, 'o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Env.t ->
  (('o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Transition.t, Nx.host) Nx.Ptree.t
(** [transitions env] is
    [Fehu.Transition.ptree (Nx.Ptree.v env.walk_observation) Nx.Ptree.tensor],
    a lane's rows as [transition.mli] says. *)

val rows :
  ('s, 'o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Env.t ->
  ('o, ('v, 'k, Nx.host) Nx.t) policy ->
  steps:int ->
  ('s, 'o, Nx.host) Fehu.Lane.t ->
  ('s, 'o, Nx.host) Fehu.Lane.t
  * ('o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Transition.t
(** [rows env policy ~steps lanes] is [Rune.scan] over [steps] rows of the
    [Rune.vmap]ped step. The step applies [policy] to each lane's policy key
    and observation, then calls [Fehu.Lane.step]. The result is the lanes
    after the last step and the rows, [[steps; lanes; …]]. Eager. *)

val compiled :
  ('s, 'o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Env.t ->
  ('o, ('v, 'k, Nx.host) Nx.t) policy ->
  steps:int ->
  ('s, 'o, Nx.host) Fehu.Lane.t ->
  ('s, 'o, Nx.host) Fehu.Lane.t
  * ('o, ('v, 'k, Nx.host) Nx.t, Nx.host) Fehu.Transition.t
(** [compiled env policy ~steps] is [Rune.jit] of [rows env policy ~steps]. Each
    call skips the running test first where the host's programs cannot compile
    ({!Compiled.here}). Bind it once at top level: each call of [compiled] is a
    new jit. *)

val lane : ('r, Nx.host) Nx.Ptree.t -> int -> 'r -> 'r
(** [lane desc i rows] is lane [i]'s rows of [[T; N; …]] rows, as a batch of
    one, [[T; 1; …]]: [Nx.take ~axis:1] of index [i] at each path. *)
