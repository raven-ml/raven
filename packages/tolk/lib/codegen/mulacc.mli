(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Multiply-adds ({!Op.Mulacc}), each rounded once.

    A sum adds each product of its source into its running sum as one
    multiply-add where the renderer writes one for its type: {!Unrolled} lowers
    a sum that has {!factors} to multiply-adds of them. Every other product and
    sum round apart.

    A kernel may also hold multiply-adds of a float narrower than a float32,
    which {!pm_round_once} computes where the renderer's round twice. *)

val factors : Renderer.t -> Ops.t -> (Ops.t * Ops.t) option
(** [factors ren r] is [Some (a, b)] iff the reduce [r] adds products that [ren]
    writes as multiply-adds of [r]'s type: it is an [Add] of a float32 or a
    float64 that [ren] computes natively, and its source is a product. [a] and
    [b] broadcast to the source's shape, and [a * b] is the source.

    A source is a product through any views and any selections against [+0.], as
    the gate of a padded range is: [where g (x * y) 0.] is the product of
    [where g x 0.] and [where g y 0.], which adds [+0.] where [g] fails. A stack
    of products is one too, of the stacks of their factors: lanes computed in
    several vectors are such a stack. A stack of which one element is no product
    is none. *)

val pm_round_once : (Renderer.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_round_once] computes a multiply-add of a float narrower than a float32
    in a float32 and rounds it once from there, subnormals aside on a target
    that flushes them, where the renderer's does not round once
    ({!Renderer.t.fma}). *)
