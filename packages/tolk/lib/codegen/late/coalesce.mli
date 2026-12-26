(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Late index simplification and memory coalescing.

    After devectorization, an access's index is simplified under the condition
    that gates it, and accesses to consecutive elements of one buffer are merged
    into vector accesses the target can make. *)

val indexing_simplify : (unit, Ops.t) Ops.Pattern_matcher.t
(** [indexing_simplify] rewrites an index [where cond x invalid] into a buffer
    to [where cond x' invalid], with [x'] the simplification of [x] given that
    [cond] holds ({!Symbolic.uop_given_valid}), when the condition simplifies
    [x] further than {!Shape.simplify} does alone. A load in [x] runs whatever
    [cond], so [cond] simplifies the arithmetic around it, which sees only its
    bounds, and the load keeps its own index and gate. *)

val pm_drop_outside : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_drop_outside] rewrites an index [where cond x invalid] into a buffer to
    [invalid] where the bounds of [x] lie outside the buffer: [cond] never
    holds. {!Symbolic.sym} then drops the access, which {!memory_coalescing}
    could not view beside its neighbours. *)

val split : Ops.t -> Ops.t option * Bigint.t
(** [split idx] is the base and the constant offset that the index [idx] is the
    sum of: [(Some b, c)] for [b + c] or [c + b], [c] a constant, [(None, c)]
    for a constant [c], and [(Some idx, 0)] for any other. *)

val merges_four : Renderer.t -> Dtype.t -> bool
(** [merges_four r dt] is whether {!memory_coalescing} merges accesses of 4
    consecutive elements of [dt] into one where [r]'s vector registers are not
    known, as on a GPU: [r] supports vectors ([supports_float4]) and [dt] is
    {!Dtype.Float32}, {!Dtype.Float16}, {!Dtype.Int32}, {!Dtype.Uint32}, an
    8-bit float, {!Dtype.Bfloat16} on a renderer other than the [CPU] device's,
    or {!Dtype.Uint8} where [r] writes bytes as words
    ({!Renderer.t.byte_words}). *)

val memory_coalescing : Ops.t -> Renderer.t -> Ops.t
(** [memory_coalescing sink r] merges the loads, and the stores, of [sink] that
    access consecutive elements of one buffer, under one gate, with one argument
    and at one depth, into vector loads and stores, if [r] supports them
    ([supports_float4]):
    - where [r] knows its vector registers ({!Renderer.t.registers}), of a power
      of two elements that fills at most one register, if the buffer's elements
      are {!Dtype.Float64}, {!Dtype.Float32}, {!Dtype.Float16}, {!Dtype.Int32},
      {!Dtype.Uint32}, {!Dtype.Int8}, {!Dtype.Uint8} or 8-bit floats, but for a
      store of doubles or bytes whose values are neither all loads, nor all
      constants, nor all lanes of elementwise operations on vectors, of one
      vector or several, or a group of byte loads any of which a computation
      reads alone, which merge as below; stores of constants and of such lanes
      merge so for every type but {!Dtype.Bool};
    - otherwise of [4] or [2] elements, if {!merges_four} holds of their type.
      Where every access of a group (one operation, buffer, base index, gate,
      argument and depth) copies into shared memory, as a load of global memory
      whose only use is as the value of a store into shared memory, or as that
      store, 16-bit floats merge into [8] too where [r] writes vectors of eight
      ({!Renderer.t.half8}), and bytes into [16] where it writes them as words
      ({!Renderer.t.byte_words}).

    Where tolk fills [r]'s vector registers ({!Renderer.fills_vectors}),
    accesses of every type merge up to a register, in any number if one
    instruction moves it ({!Isa.t.any_length}). A load of a float alone fills
    every lane of a register, so an ungated one that is only read so, by an
    operation on vectors or in a stack that repeats it, merges with nothing,
    unless such an operation can read one lane of a register for all of its own
    ({!Isa.t.reads_lanes}).

    An index ordered after effects ({!Op.After}), as a staged tile's read is
    ordered after the next trip's copies, merges as its value would, with the
    accesses ordered after the same effects: rewriting lifts each element's
    offset into the order, and the offset is read back out of it.

    Register memory, which holds accumulators, merges by its own rule, of any
    type: by the lanes of one vector register ([16] bytes where [r] does not
    know its registers), then the rest at once, whatever their count, but for
    [3] elements that do not end the memory or whose index is not constant,
    which merge as [2] and one: C moves a vector of [3] as [4]. Booleans, and
    register memory of which an elementwise operation reads a lane alone, do
    not merge.

    In any other memory the longest length that fits is taken first. Where tolk
    fills [r]'s vector registers ({!Renderer.fills_vectors}), an access starts
    at any element: the rows of a matrix merge though their length be odd, and a
    run merges alike wherever it starts. Elsewhere a group starts at an element
    whose count from the boundary behind the buffer's first element, a multiple
    of its alignment (its phase and alignment, {!Ops.type-param_arg}), the
    group's length divides, so that every vector access is aligned to its width.
    On the ["CPU"] device, whose vectors are aligned to their element, every
    buffer is taken to start on a boundary of one vector register, or of 16
    bytes where [r] does not know its registers. No group is wider than that
    alignment. An unsigned index that reaches its type's last value inside the
    buffer wraps to the first element: an access then is of a power of two
    elements and starts at a multiple of its length, and accesses of register
    memory do not merge.

    A merged load is a {!Op.Shrink} of the buffer from its first access's index,
    gate included, whose elements each former load reads by index; a merged
    store stores the stack of the former values. An access merged with no other
    is left as it is, and so are register memory where [r] computes no vectors
    ({!Renderer.t.vector_lanes} is [1]), volatile parameters and the bodies of
    calls.

    The depth of an access is the greatest pair, in lexicographic order, of the
    counts of stores to global and to shared memory on a chain of sources it
    waits on; for an access of global memory, the count of stores to global
    memory alone. Two accesses at different depths would make a merged store
    wait on itself.

    Raises [Invalid_argument] if a load or store is gated, is not through an
    {!Op.Index} of one index, or two stores write one element. *)
