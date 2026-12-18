(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Hamiltonian dynamics with unit metric, over chains.

    Chains move in whitened coordinates [z], on a density [lp_z] of them. The
    transitions keep [z] as one flat row per chain ({!Rows.ravel}). *)

type ('f, 'd) point = {
  z : (float, 'f, 'd) Nx.t;
  p : (float, 'f, 'd) Nx.t;
  g : (float, 'f, 'd) Nx.t;
  lp : (float, 'f, 'd) Nx.t;
}
(** A phase point for each chain. Position [z], momentum [p] and gradient [g]
    have shape [[chains; width]], log density [lp] has shape [[chains]]. Stacked
    points have an extra leading axis on every field. *)

val point_ptree : unit -> (('f, 'd) point, 'd) Nx.Ptree.t
(** [point_ptree ()] is the structure of a point. *)

val choose_point :
  'd Nx.bool_t ->
  rows:'d Nx.bool_t ->
  ('f, 'd) point ->
  ('f, 'd) point ->
  ('f, 'd) point
(** [choose_point mask ~rows a b] takes [a] where [mask] holds and [b]
    elsewhere. [rows] is [mask] extended over the width of a row. *)

val momentum : 'd Nx.Rng.key -> (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t
(** [momentum keys z] is standard normal momentum of [z]'s shape. Chain [i]
    draws from [fold_in (fold_in keys.(i) 0) 0]. *)

val kinetic :
  (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t
(** [kinetic like p] is each chain's [p · p / 2], at [like]'s dtype. *)

val max_energy_error : float
(** A transition diverges when its energy error exceeds this. *)

val leapfrog :
  string ->
  ((float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t) ->
  'd Nx.bool_t ->
  (float, 'f, 'd) Nx.t ->
  ('f, 'd) point ->
  ('f, 'd) point * 'd Nx.bool_t
(** [leapfrog context eval running h s] is one leapfrog step of [h], one per
    chain, from [s] with its cached gradient, by one evaluation of [eval], the
    log density and its gradient at each chain's position, and whether each
    chain's step stayed finite. A chain held by [running], or whose step left
    the reals, evaluates the density again at [s]. *)

val search :
  string ->
  ((float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t) ->
  reduce:((float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t) ->
  'd Nx.Rng.key ->
  ('f, 'd) point ->
  (float, 'f, 'd) Nx.t ->
  (float, 'f, 'd) Nx.t
(** [search context eval ~reduce keys start eps] doubles or halves the step
    sizes [eps] until [reduce] of the chains' log acceptance of one leapfrog
    step from [start] crosses [log 0.8] (Stan's heuristic). [reduce] maps the
    chains' [[c]] log acceptances to [eps]'s shape. For trial [i], the key
    passed to {!momentum} for chain [j] is [fold_in (fold_in keys.(j) 2) i]. *)

(** {1:rows Whitened rows} *)

val whitened :
  string ->
  ('u, 'd) Nx.Ptree.t ->
  ('u -> (float, 'f, 'd) Nx.t) ->
  ('f, 'd) Gaussian.flat ->
  'u ->
  (float, 'f, 'd) Nx.t ->
  (float, 'f, 'd) Nx.t * (float, 'f, 'd) Nx.t
(** [whitened context u lp f x z] is the density of one point [lp] at the
    position of [x]'s structure that the whitened rows [z] stand for under
    [f], by {!Rows.evaluate}, and its gradient in [z], pulled back through the
    colouring. *)

val enter :
  ('u, 'd) Nx.Ptree.t ->
  ('f, 'd) Gaussian.flat ->
  'u ->
  (float, 'f, 'd) Nx.t ->
  'u ->
  ('f, 'd) point
(** [enter u f x l grad] is the point of whitened rows at the position [x], of
    density [l] and gradient [grad]; its momentum is its position. *)

val leave :
  ('u, 'd) Nx.Ptree.t ->
  ('f, 'd) Gaussian.flat ->
  'u ->
  ('f, 'd) point ->
  'u * 'u
(** [leave u f x s] is the position and the gradient at the point [s], in [x]'s
    structure. *)

(** {1:transitions Fixed-length transitions}

    Every chain shares one step size, one length and one Gaussian, and moves
    with unit metric in the Gaussian's whitened coordinates. *)

val max_steps : int
(** The longest trajectory, in leapfrog steps. *)

val chain_keys : 'd Nx.Rng.key -> int -> 'd Nx.Rng.key
(** [chain_keys k c] is row [i] of [split_batch ~n:c (fold_in k 0)] for chain
    [i]. *)

type ('u, 'f, 'd) transition = {
  position : 'u;  (** Each chain's position after the transition. *)
  lp : (float, 'f, 'd) Nx.t;  (** The density there. *)
  grad : 'u;  (** Its gradient there. *)
  alpha : (float, 'f, 'd) Nx.t;
      (** The Metropolis probability of the trajectory's end, [0] at a
          divergence. *)
  steps : 'd Nx.int32_t;  (** Each chain's leapfrog steps. *)
  diverging : 'd Nx.bool_t;
  energy : (float, 'f, 'd) Nx.t;  (** The Hamiltonian after the momentum draw. *)
  z0 : (float, 'f, 'd) Nx.t;  (** The whitened start, a row per chain. *)
  z1 : (float, 'f, 'd) Nx.t;  (** The whitened end of the trajectory. *)
  p1 : (float, 'f, 'd) Nx.t;  (** Its momentum. *)
  time : (float, 'f, 'd) Nx.t;  (** The trajectory's duration. *)
}
(** The type for a transition of every chain. *)

val transition :
  string ->
  ('u, 'd) Nx.Ptree.t ->
  ('u -> (float, 'f, 'd) Nx.t) ->
  'd Nx.Rng.key ->
  ('u, 'f, 'd) Gaussian.t ->
  step_size:(float, 'f, 'd) Nx.t ->
  length:(float, 'f, 'd) Nx.t ->
  'u ->
  (float, 'f, 'd) Nx.t ->
  'u ->
  ('u, 'f, 'd) transition
(** [transition context u lp k g ~step_size ~length x l grad] is one transition
    of every chain from [x], at density [l] with gradient [grad]: [n] leapfrog
    steps of [step_size], [n] the [length] jittered uniformly in [(0, 2)] times
    its value by one draw the chains share, over the step size, rounded up and
    at most {!max_steps}; then a Metropolis choice between the trajectory's end
    and its start. A chain whose step leaves the reals or whose energy error
    exceeds {!max_energy_error} stops there and is rejected. Chain [i] uses row
    [i] of {!chain_keys}[ k c] as its [key] for {!momentum} and [fold_in key 1]
    for its acceptance. The shared jitter draws from [fold_in k 1].

    Raises [Invalid_argument] naming [context] if [lp] is NaN or [+inf] at a
    finite position. *)

(** {1:chees ChEES}

    The length that maximises the change in expected squared jumped distance
    (Hoffman, Radul and Sountsov 2021), found by Adam on its log. *)

type ('f, 'd) chees = {
  log_length : (float, 'f, 'd) Nx.t;  (** The current iterate. *)
  second : (float, 'f, 'd) Nx.t;  (** Adam's second moment. *)
  bar : (float, 'f, 'd) Nx.t;  (** The iterates' polynomial average. *)
  count : (float, 'f, 'd) Nx.t;  (** The steps taken. *)
}
(** The type for the search's state, every field a scalar. *)

val walk_chees :
  ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('f, 'd) chees -> ('f, 'e) chees

val chees_gradient : ('u, 'f, 'd) transition -> (float, 'f, 'd) Nx.t
(** [chees_gradient t] is the acceptance-weighted mean over chains of the
    criterion's derivative in log length at the transition [t], zero when no
    chain accepts. *)

val chees_step : ('f, 'd) chees -> (float, 'f, 'd) Nx.t -> (float, 'f, 'd) Nx.t -> ('f, 'd) chees
(** [chees_step a eps g] is one Adam step of rate [0.025] up the gradient [g],
    the log length kept where a trajectory fits {!max_steps} steps of [eps]. *)
