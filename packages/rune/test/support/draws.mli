(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Draws of {!Nx.Rng} compiled at a placement, against nx's eager draws on
    the host.

    rune.mli's Numerics section states a compiled draw eager's, bit for bit,
    on a faithful device. The samplers, their cases and covers are
    {!Nx_rng_support}'s. Each draw skips the running test before it compiles
    where the devices' programs cannot compile ({!Compiled.set}). *)

val at :
  'd Nx.Placement.t -> (int -> 'd Nx.Placement.t) -> Nx_rng_support.runner
(** [at whole cut] compiles a draw with its key at [whole] and each argument of
    rank [r] at [cut r], with no call evaluated. A draw is one compiled function
    for every case of {!Nx_rng_support.law}. *)

val law :
  (module Nx.Devices) ->
  dtypes:Nx_rng_support.dtype list ->
  shapes:Nx_rng_support.shape list ->
  Nx_rng_support.sampler ->
  Nx_rng_support.case ->
  unit
(** [law set ~dtypes ~shapes s c] is {!Nx_rng_support.law} for draws compiled
    on [set] with no call evaluated, the key and arguments whole on each
    device: each gives the bits of the draw computed eagerly on the host. *)

val mask_agrees : (module Nx.Devices) -> bool
(** [mask_agrees set] compiles on [set] a Bernoulli draw cast to float32 that
    two operations read, as a dropout mask is read by a product and a sum, and
    is whether the result is eager's on the host bit for bit. *)

(** How {!mask_returned} returns its draw. *)
type returned = Directly | Reshaped | Copied

val mask_returned : (module Nx.Devices) -> Rig.t -> returned -> unit
(** [mask_returned set d how] compiles on [set] the draw of {!mask_agrees},
    returned beside the result [how], and asserts that its footprint on [d] is
    at most that of the program returning the result alone, less the draw's
    bytes as booleans, plus a result of its bytes. rune.mli's Compiled programs:
    a value the program stores for several readers, as it stores the draw, a
    byte an element at least, is computed into the storage of a result that
    returns it, directly or through a copy or a reshape, so returning it trades
    that storage for the result's. *)

val mask_passed : (module Nx.Devices) -> Rig.t -> unit
(** [mask_passed set d] compiles on [set] the draw of {!mask_agrees} passed to a
    construct: a remat outside a differentiation, each custom rule, a scan's
    rows 256 and 8 bytes apart, a switch's captures, a differentiated remat's
    arguments and, off the host, a scan's captures. Each call gives eager's
    values on the host, and the footprint on [d] is at most that of the same
    program passing an argument in the draw's place, plus the draw's storage for
    its other readers, which the construct keeps live: a byte an element, four
    on the host. narrow.mli: a construct does not keep the draw's type, so the
    program stores it as it would for its other readers alone, and a loop that
    reads it where it lies widens it there. rune.mli's Loops and rules: a step
    reads its rows, however far apart they lie, where the program holds them. *)
