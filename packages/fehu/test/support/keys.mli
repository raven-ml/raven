(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** A lane's key schedule, from integer folds.

    The oracle for the schedule [lane.mli] documents: K{_e} is
    [fold_in_tensor ℓ e] and k{_n} is [fold_in_tensor] K{_e} [n], where [n]
    is [0] for the episode's reset and, for a step and the policy that
    chooses its action, the length of the row the step makes. These use
    the integer {!Nx.Rng.fold_in}, which nx states equals [fold_in_tensor] of
    an array holding the same integer, so a model built on them is
    independent of the code's tensor folds. *)

val lane : Nx.host Nx.Rng.key -> lanes:int -> int -> Nx.host Nx.Rng.key
(** [lane root ~lanes i] is lane [i]'s key ℓ among [lanes] lanes started from
    [root]: [(Nx.Rng.split ~n:lanes root).(i)], which nx states is row [i] of
    [Nx.Rng.split_batch ~n:lanes root]. *)

val draw : 'd Nx.Rng.key -> episode:int -> int -> 'd Nx.Rng.key
(** [draw l ~episode n] is k{_n}:
    [Nx.Rng.fold_in (Nx.Rng.fold_in l episode) n]. *)

val reset : 'd Nx.Rng.key -> episode:int -> 'd Nx.Rng.key
(** [reset l ~episode] is the key [episode]'s reset draws from:
    [Nx.Rng.fold_in (draw l ~episode 0) 1]. *)

val env : 'd Nx.Rng.key -> episode:int -> n:int -> 'd Nx.Rng.key
(** [env l ~episode ~n] is the key the step making the row of length [n]
    ([n >= 1]) draws from: [Nx.Rng.fold_in (draw l ~episode n) 1]. *)

val policy : 'd Nx.Rng.key -> episode:int -> n:int -> 'd Nx.Rng.key
(** [policy l ~episode ~n] is the key the policy draws from before that step:
    [Nx.Rng.fold_in (draw l ~episode n) 0]. *)

val seed : Nx.host Nx.Rng.key -> episode:int -> int64
(** [seed l ~episode] is a pool's seed for [episode]: with [w0] and [w1] the
    words of [reset l ~episode], each read as unsigned 32 bits,
    [Int64.(logor (shift_left w0 32) w1)]. *)

val words : Nx.host Nx.Rng.key -> int32 array
(** [words k] is the words of [k], or of a batch, in C order. *)
