(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Slice sampling along a direction, for many walkers in lock step.

    Each walker draws a level [Exp (1)] below its log density and samples
    uniformly from the slice of the line through it along its direction above
    that level (Neal 2003): a bracket of width [4 sqrt (2 / π)] placed at random
    around it doubles toward a random side while an end lies in the slice, at
    most as many times as the dtype's significand has bits, then shrinks toward
    the walker until a point lies in the slice and passes Neal's acceptance
    check. A bracket narrower than the dtype's resolution of that width leaves
    the walker in place. *)

val hit_and_run :
  string ->
  ('u, 'd) Nx.Ptree.t ->
  ('a, 'd) Nx.Ptree.t ->
  ('d Nx.Rng.key -> 'u -> (float, 'f, 'd) Nx.t * 'a) ->
  'd Nx.Rng.key ->
  ('u, 'f, 'd) Gaussian.t ->
  'u * (float, 'f, 'd) Nx.t * 'a ->
  'u * (float, 'f, 'd) Nx.t * 'a
(** [hit_and_run context u a eval keys g (x, lp, aux)] moves the walkers from
    positions [x] with log densities [lp] and values [aux]. It returns the same
    triple at their new positions. Each walker draws a direction of unit length
    in [g]'s whitened coordinates from its own key in [keys].

    [eval ks y] gives the log densities and values at [y] with one key per
    walker. Each call evaluates all walkers. A finished walker repeats its last
    evaluation position.

    Raises through {!Nx.check} if [eval] gives NaN or [+inf] at a walker. *)
