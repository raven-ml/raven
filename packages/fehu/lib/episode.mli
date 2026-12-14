(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Episode bookkeeping shared by {!Lane} and {!Pool}, a module private to
    fehu.

    Each array is elementwise over the lanes' shape: rank 0 for one lane,
    and [[lanes]] for a pool. The keys are those of {!Lane.section-keys},
    with [j] the episode's length so far, so the next step makes the row of
    length [n = j + 1] and draws from k{_j+1}. After {!restart}, [length],
    [score] and [compensation] are [0] where the episode ended, and
    [episode] is one more. *)

type 'd t = {
  key : 'd Nx.Rng.key;  (** The lanes' keys ℓ. *)
  episode : 'd Nx.int64_t;  (** The episode e, from [0]. *)
  length : 'd Nx.int64_t;  (** The episode's steps so far, j. *)
  score : 'd Nx.float32_t;  (** The episode's score so far. *)
  compensation : 'd Nx.float32_t;  (** The score's Kahan compensation. *)
}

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

type 'd advanced = {
  continued : 'd t;  (** The bookkeeping after the step, before a restart. *)
  last : 'd Nx.bool_t;  (** Where the episode ended. *)
  cut : 'd Nx.bool_t;  (** Where the limit or a truncation cut it. *)
}

val advance :
  limit:int option ->
  'd t ->
  reward:'d Nx.float32_t ->
  terminated:'d Nx.bool_t ->
  truncated:'d Nx.bool_t ->
  'd advanced
(** [advance ~limit t ~reward ~terminated ~truncated] counts the step and
    adds its reward to the score with Kahan's compensation. Its [cut] is
    [truncated], or the length after the step at least [limit], and its
    [last] is [terminated] or [cut]. *)

val restart : 'd Nx.bool_t -> 'd t -> 'd t
(** [restart last t] is the next episode's bookkeeping where [last] holds,
    and [t] elsewhere. *)
