(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Multiply-adds ({!Op.Mulacc}), each rounded once.

    A sum adds each product of its source into its running sum as one
    multiply-add where the renderer writes one for its type. While the sum is
    lowered, the product is still a vector of lanes: the addition is marked
    ({!mark}), and takes its operands once they are lanes ({!pm_fuse}). Every
    other product and sum round apart.

    A kernel may also hold multiply-adds of a float narrower than a float32,
    which {!pm_round_once} computes where the renderer's round twice. *)

val fuses : Renderer.t -> Ops.t -> Ops.t -> bool
(** [fuses ren r x] is [true] iff the reduce [r] of [x] adds products that [ren]
    writes as multiply-adds of [r]'s type: it is an [Add] of a float32 or a
    float64 that [ren] computes natively, and [x] a product or a view of one. *)

val mark : Ops.t -> Ops.t
(** [mark u] is the addition [u] of a product, its second source, marked for
    {!pm_fuse}. *)

val pm_fuse : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_fuse] makes each marked addition of a product, of a lane of one, or of a
    vector of lanes of one, a multiply-add of the product's operands. One whose
    second source is none of these adds it, unmarked. *)

val pm_round_once : (Renderer.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_round_once] computes a multiply-add of a float narrower than a float32
    in a float32 and rounds it once from there, subnormals aside on a target
    that flushes them, where the renderer's does not round once
    ({!Renderer.t.fma}). *)
