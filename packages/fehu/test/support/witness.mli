(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Structures compared array by array, bit for bit. *)

type arrays = (string * Nx.host Nx.packed) list
(** Arrays at their paths, spelled by [Nx.Ptree.Path.to_string], in walk
    order. *)

val arrays : arrays Windtrap.testable
(** Two lists are equal iff they have the same paths in the same order and,
    at each path, the same dtype, the same shape and equal elements:
    - floats as [Windtrap.float_exact] compares them: bits, every NaN equal;
    - integers and booleans exactly.

    The printer gives one line per path with dtype and shape, then the
    elements, one line per index of the leading axis. Floats print as the
    shortest decimal that round-trips, so two unequal floats print
    differently. *)

val flatten : ('s, Nx.host) Nx.Ptree.t -> 's -> arrays
(** [flatten desc x] is [x]'s arrays at their paths, by [Nx.Ptree.fold]. *)

val tree : ('s, Nx.host) Nx.Ptree.t -> 's Windtrap.testable
(** [tree desc] is [Testable.contramap (flatten desc) arrays]. *)

val v : ('v, 'k) Nx.dtype -> int array -> 'v array -> Nx.host Nx.packed
(** [v dtype shape elts] is [Nx.P (Nx.create dtype shape elts)]. Models build
    their expected [arrays] with it, so no model constructs a
    [Transition.t]. *)
