(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Lanes computed as vectors.

    On a renderer that computes on vectors ({!Renderer.t.vector_lanes}), an
    elementwise operation of several lanes stays one operation on a vector of
    them, where {!Codegen} computes each lane apart on any other. Loads, stores
    and addresses are computed lane by lane on every renderer: an access reads
    or writes each lane at its own address, and merging them
    ({!Coalesce.memory_coalescing}) needs each address as a sum.

    Lanes gathered across vectors, as a matrix read by columns, are then
    computed by transposes ({!transposes}). *)

type t
(** The type for what a renderer computes on vectors. *)

val v : Renderer.t -> t
(** [v ren] is the types [ren] computes natively, if it computes on vectors at
    all, in vectors of at most {!Renderer.t.vector_lanes} lanes. A compiler
    makes vectors of some lanes computed apart, which {!operation} leaves it; a
    renderer whose vector registers tolk fills ({!Renderer.fills_vectors}) has
    them here. *)

val operation : t -> Ops.t -> Ops.t option
(** [operation vs b] is the elementwise operation [b], whose sources have its
    shape, computed on vectors of its lanes, or [None] where each lane is to be
    computed apart. It is [b] itself where [b] is computed so already.

    An operation is computed on vectors where [vs] holds its type, it has
    several lanes, each of its sources is a scalar that every lane reads or
    holds its lanes in order, and no two lanes read the same sources. A source
    holds its lanes in order if it is, through reshapes, an operation on a
    vector of them, or a view (reshapes, expansions, permutations, stacks, rows)
    of constants, loads, lanes of vectors and operations on vectors. A stack of
    one scalar that is none of these, as a computed flag, is read as the scalar.
    An operation of more lanes than a vector's is computed in several vectors.

    Where tolk fills vector registers, a vector of booleans computed apart from
    places alone holds its lanes in order too, and a conversion of places that a
    constant each is added to one term, as random bits are of a counter, is
    computed as the term in every lane plus a vector of the constants. *)

val split_lanes : int -> Ops.t -> Ops.t list -> int -> Ops.t
(** [split_lanes lanes b operands n] is the operation [b], of [n] lanes, on
    [operands], each a scalar or [n] lanes, computed in vectors of [lanes] and a
    last of the rest: the stack of their lanes. A rest of one lane is split with
    the [lanes] before it into two vectors. *)

val index : t -> Ops.t -> Ops.t -> Ops.t option
(** [index vs b i] is the index of the storage [b] at [i] with its address
    computed lane by lane: at the stack of its lanes' addresses if [i] is an
    operation on a vector, and at [i] without the lanes it reads of such
    operations if [i] is a scalar and [vs] computes on vectors. An address that
    reads several lanes of one operation, as their maximum does, reads its
    vector whole, unless the lanes are integers that differ by constants alone.
    [None] where nothing changes. *)

val pm_constants : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_constants] reads constants out of the vectors that hold them: a scalar
    expanded to a vector, which {!Shape.const_like} makes of a vector, is read
    as the scalar by an elementwise operation and at any lane, and stored as a
    stack of its lanes; and a selection by a vector of constant conditions picks
    each lane. *)

val bits_of_lanes : Ops.t -> Ops.t option
(** [bits_of_lanes x] is the stack [x] of scalars' bits as the bits of the stack
    of the scalars, which what reads the scalars themselves shares: the integers
    of loaded floats and the floats are then one vector. It is [None] if a lane
    of [x] is no bitcast or a constant's, or if the scalars differ in type. *)

val transposes : Ops.t -> Ops.t
(** [transposes sink] is the kernel [sink] with the columns of the matrices its
    vectors hold as rows computed by in-register transposes. A stack of lane [k]
    of each of [c] distinct vectors of [u] lanes, the rows, is column [k] of
    their [c] by [u] matrix, and a stack may hold several columns, one after
    another. Two or more columns of the same rows are computed together, as
    stacks of lanes of two vectors at a time, where [c] and [u] are powers of
    two, [c] above 2 and [u] at least 2. *)

val masks : Ops.t -> Ops.t
(** [masks sink] is the kernel [sink] with the comparisons of integers that only
    vectors of booleans read computed as vectors. The lanes of a stack that make
    one comparison, whose sides are each a scalar that every lane reads or the
    same terms plus a constant a lane, are the comparison of the scalar, or of
    the terms in every lane plus a vector of the constants. Where the whole
    stack is not one, its halves are looked at in turn, down to 4 lanes. A stack
    holding a comparison that a gate reads too is left as it is. *)
