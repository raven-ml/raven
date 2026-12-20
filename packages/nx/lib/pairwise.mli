(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Scans by an associative combination, which no kernel offers, as maps,
    movements and assemblies evaluated eagerly or by the interpretation
    around them ({!Eval.eval}). [Nx] builds its recurrences and its scans of
    structures on them. This module lies above {!Eval}. *)

val circuit :
  by:string ->
  int array ->
  (int -> 'd Value.any array -> 'd Value.any array -> 'd Value.any array) ->
  'd Value.any array ->
  'd Value.any array
(** [circuit ~by axes combine states] scans [states], the components of
    each term's state, along [axes.(k)] for component [k], by the odd/even
    recursion. Every component has the same extent [n] along its axis;
    shapes may differ otherwise. [combine d e l] is the state of an earlier
    run of terms [e] followed by a later one [l], computed index by index,
    each of its components of [e]'s shape, at the recursion's depth [d]:
    each state of [l] is a run of [2^d] terms.

    Of [m] states [s] at depth [d], from [0], pairs
    [p_j = combine d s_2j s_2j+1] for [j < ⌊m/2⌋] scan at depth [d + 1] into
    [q]; then [y_2j+1 = q_j], [y_0 = s_0] and [y_2j = combine d q_j-1 s_2j].
    One state is itself. So output [i] is a tree of
    at most [D_i = max(0, 2⌈log₂(i+1)⌉ - 1)] combinations over the states up to
    [i], whose shape depends on [i] alone: the scan of a prefix of the axis is
    the prefix of the scan, bit for bit. No combination lacks a state, so none
    needs an identity. A level calls [combine] twice, on the pairs and on the
    even indices past [0], and assembles the three parts: at most [2⌈log₂ n⌉]
    calls, combining fewer than [2n] pairs of terms. *)
