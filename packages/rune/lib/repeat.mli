(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Axes along which a node's elements repeat.

    A broadcast holds each element of its source many times. A loop that stores
    work no trip changes ({!Loop.cut}), a gather ({!Lower_index.gather}) and an
    attention kernel's captures ({!Lower_attention}) read such a node at one
    element along each axis it repeats on, and expand it back. *)

open Tolk

val axes : Ops.t -> bool list
(** [axes u] is, for each axis of [u], [true] only where [u]'s elements are
    equal at every index along the axis: an axis of one element, one an
    expansion adds, carried through permutations, reshapes that add or drop axes
    of one element, and elementwise nodes whose operands repeat or are scalars.
    Elsewhere [false]. *)

val once : bool list -> Ops.t -> Ops.t
(** [once along u] is [u] at index [0] along each axis that [along] marks,
    except one of a constant extent of at most one element. Where [along] marks
    only axes that {!axes} marks, expanding it to [u]'s shape gives [u]. *)
