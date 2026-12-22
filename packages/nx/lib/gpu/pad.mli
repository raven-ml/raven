(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Padded loads as the loops of [nx.cuda] and [nx.amd] read them.

    A padded operand is read one axis of its array at a time: the axis's padded
    coordinate is a sum of at most two loop coordinates, each times a
    coefficient. A read without interior padding steps a plain operand's
    strides. A read with an interior, or whose coordinate can leave the axis's
    elements, is also an {e edge}, which the kernels check at each index:
    [q = c1 i1 + c2 i2 - lo], read unsigned, must lie below the axis's span,
    [(extent - 1) (interior + 1) + 1] or [0] for none, and, with an interior, be
    a multiple of [interior + 1], whose quotient steps the edge's stride.
    Elsewhere the load reads its fill. *)

type read
(** The type for the read of one axis of a padded operand. *)

val reads : Nx_array.Layout.t -> Nx_kernel.pad -> read array
(** [reads l pad] is the read of each axis of an array of layout [l] padded as
    [pad] says. Axis [a] is loop axis [a], by its window's step; the window [k]
    along it adds loop axis [r + k], by its dilation, where [r] is [l]'s rank.
*)

val edges : (int -> int) -> read array -> int
(** [edges ext reads] is the number of edges among [reads] in a loop whose axis
    [a] has [ext a] indices. *)

type descriptor = {
  head : int;
      (** [0] for a load without edges, which reads as a plain one; else [1],
          plus [2] where its edges compute in 64 bits. *)
  offset : int;  (** The plain operand's first element. *)
  strides : int array;  (** The plain operand's strides. *)
  tail : int64 list;
      (** The words past the plain operand's: none without edges; else the
          fill's two, the edges' count, then each edge's lo, interior, span,
          stride, kernel axes (the second shifted by 16, [0xffff] for none) and
          their coefficients. *)
}
(** The type for a padded operand's descriptor, as each backend's kernels.h lays
    it out. *)

val descriptor :
  ext:int array ->
  axis:(int -> int) ->
  small:bool ->
  offset:int ->
  fill:string ->
  read array ->
  descriptor
(** [descriptor ~ext ~axis ~small ~offset ~fill reads] is the descriptor of the
    operand of first element [offset] read by [reads] padded with the bytes
    [fill], over kernel axes of extents [ext], loop axis [a] being kernel axis
    [axis a]. Its plain operand's first element is [offset] less each read
    without interior's [lo] times its stride, and its stride along each kernel
    axis the sum of those reads' coefficients there times their strides. Its
    edges compute in 32 bits where every edge's span is at most 2{^ 31} and its
    [|lo|] and its terms' reaches, [(ext a - 1) c], sum below 2{^ 31}, in a
    [small] loop. [small] must be [true] iff the loop has fewer than 2{^ 32}
    indices: a loop of more read in 32 bits reads wrong elements. *)
