(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Episode bookkeeping shared by {!Lane} and {!Pool}, a module private to
    fehu.

    Each array is elementwise over the lanes' shape: rank 0 for one lane, and
    [[lanes]] for a pool. The keys are those of {!Lane.section-keys}, with [j]
    the episode's length so far, so the next step makes the row of length
    [n = j + 1] and draws from k{_ j+1}. *)

type 'd t
(** The type for episode bookkeeping on the device set ['d]. *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd t -> 'e t

val start : 'd Nx.Rng.key -> 'd t
(** [start key] is episode [0] of the lanes [key] holds, before any step. *)

val reset_key : 'd t -> 'd Nx.Rng.key
(** [reset_key t] is the key of the current episode's reset,
    [Nx.Rng.fold_in] k{_0} [1]. *)

val next_reset_key : 'd t -> 'd Nx.Rng.key
(** [next_reset_key t] is the key of the next episode's reset,
    [Nx.Rng.fold_in] k{_0} [1] of episode [e + 1]. *)

val policy_key : 'd t -> 'd Nx.Rng.key
(** [policy_key t] is the policy key of the next step,
    [Nx.Rng.fold_in] k{_j+1} [0]. *)

val env_key : 'd t -> 'd Nx.Rng.key
(** [env_key t] is the environment's key at the next step,
    [Nx.Rng.fold_in] k{_j+1} [1]. *)

val advance :
  limit:int option ->
  'd t ->
  observation:'o ->
  action:'a ->
  reward:'d Nx.float32_t ->
  terminated:'d Nx.bool_t ->
  truncated:'d Nx.bool_t ->
  next_observation:'o ->
  'd t * ('o, 'a, 'd) Transition.t
(** [advance ~limit t ~observation ~action ~reward ~terminated ~truncated
     ~next_observation] is the next bookkeeping and the step's row. The row
    counts the step and adds its reward to the score with Kahan's compensation.
    Reaching [limit] counts as a truncation.

    Where the row's [last] holds, the next episode starts with zero length,
    score and compensation. The row keeps the ending episode's values. *)
