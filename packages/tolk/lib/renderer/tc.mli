(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Tensor cores.

    A tensor core computes [D = A * B + C] on small tiles, with [A] of [M] rows
    and [K] columns, [B] of [K] rows and [N] columns, and [C] and [D] of [M]
    rows and [N] columns. Every dimension is a power of two. A group of threads,
    a warp, computes one product together: each thread holds some elements of
    each operand, in registers.

    A {e fragment} says which thread holds which element. A thread is numbered
    by its lane in the group, and its registers by their element index; each bit
    of the lane number and of the element index is one bit of the tile
    coordinates. The tensor cores of each target are values of this module. *)

(** {1:fragments Fragments} *)

(** The type for the bits of tile coordinates: [M i] is bit [i] of the row,
    [N i] bit [i] of the column, [K i] bit [i] of the reduction index. *)
type bit = N of int | M of int | K of int

val equal_bit : bit -> bit -> bool
(** [equal_bit b0 b1] is [true] iff [b0] and [b1] are the same bit. *)

type fragment = {
  lanes : bit list;
      (** The bit of the coordinates each bit of the lane number gives, least
          significant first. *)
  elements : bit list;
      (** The bit each bit of the element index gives, least significant first.
      *)
}
(** The type for fragments: where an operand's elements are held. A lane bit of
    a dimension the operand does not have (an [N] bit for [A], an [M] bit for
    [B]) broadcasts: lanes that differ only by it hold the same elements. *)

(** {1:cores Tensor cores} *)

type t = private {
  dtype_in : Dtype.t;  (** The type of [A] and [B]. *)
  dtype_out : Dtype.t;  (** The type of [C] and [D]. *)
  frag_a : fragment;  (** [A]'s fragment, of [M] and [K] bits. *)
  frag_b : fragment;  (** [B]'s fragment, of [K] and [N] bits. *)
  frag_c : fragment;
      (** [C]'s and [D]'s fragment, of [M] and [N] bits. Its lanes are the
          threads of the warp, and its elements are unrolled in each thread. *)
}
(** The type for tensor cores. *)

val v :
  dtype_in:Dtype.t ->
  dtype_out:Dtype.t ->
  frag_a:fragment ->
  frag_b:fragment ->
  frag_c:fragment ->
  t
(** [v ~dtype_in ~dtype_out ~frag_a ~frag_b ~frag_c] is the tensor core with
    these types and fragments. The bits of the tile are those {!axis_coords}
    derives.

    Raises [Invalid_argument] unless:
    - [A] and [B] have as many lanes as [C], whose lanes are the warp's;
    - each fragment's bits are distinct, its elements are bits of its own
      dimensions, it has every bit of its own dimensions, and its other bits are
      the tile's [M] or [N] bits;
    - [B] holds the [K] bits in [A]'s order, elements first.

    The message starts with the field at fault (["frag_a: ..."]): the first of
    [frag_c], [frag_a] and [frag_b] whose own condition fails, or [frag_b] if
    only the order of [K] does. *)

val dims : t -> int * int * int
(** [dims tc] is [(n, m, k)], the tile's dimensions [N], [M] and [K]. *)

val threads : t -> int
(** [threads tc] is the number of threads of the warp: 2 to the number of lanes.
*)

val axis_coords : t -> bit list
(** [axis_coords tc] is every bit of the tile, the [N] bits, then the [M] bits,
    then the [K] bits, each from bit [0]. A dimension has the bits up to the
    highest that [A]'s or [C]'s fragment names. *)

val base_upcast_axes : t -> bit list
(** [base_upcast_axes tc] is the bits of [C]'s elements, then the [K] bits, most
    significant first. *)

val relabel : t -> (bit * bit) list * (bit * bit) list
(** [relabel tc] is, for [A] and for [B], each bit of its fragment paired with
    the bit it takes the place of when its elements are loaded as [C]'s: its
    lane bits pair with [C]'s lane bits in order, its element bits with the
    first of {!base_upcast_axes}, from the last. *)

val frag_coords :
  t ->
  (int * int) array array * (int * int) array array * (int * int) array array
(** [frag_coords tc] is, for [A], [B] and [C] in turn, the coordinates of the
    element that each lane holds at each element index: [(row, column)] for [A]
    and [C], [(k, column)] for [B]. *)

val equal : t -> t -> bool
(** [equal tc0 tc1] is [true] iff [tc0] and [tc1] have the same types and
    fragments. *)

val pp : Format.formatter -> t -> unit
(** [pp] formats a tensor core as its types and fragments:
    [TensorCore(dtype_in=dtypes.f16, dtype_out=dtypes.f32, frag_a=(('k1', 'm0',
     ...), ('k0',)), frag_b=..., frag_c=...)]. *)

(** {1:products Products} *)

val factor : t -> Ops.t -> Ops.t option
(** [factor tc u] is what [tc] multiplies for a factor [u] of a product: [u] at
    [tc]'s input type, or the narrow float that [u] widens to float32 where [tc]
    adds float32 products, since it multiplies two narrow floats exactly, as
    float32 does. Where [tc] adds float32 products of a narrow float, an integer
    widened to float32 that the input type holds exactly, as a Q8_0 code in
    bfloat16, enters cast to that type: the cast through the narrow float keeps
    every value. It is [None] otherwise. *)

val takes : t -> acc:Dtype.t -> Ops.t -> Ops.t -> bool
(** [takes tc ~acc a b] is [true] iff [tc] computes a sum of the products of [a]
    and [b] accumulated in [acc]: [acc] is [tc]'s output type and [tc]
    multiplies both factors ({!factor}). *)

(** {1:chaining Chaining}

    A product's accumulator can be the next product's operand in registers when
    each element the operand needs is one its own lane holds, as an attention
    kernel takes the scores' accumulator as the weights of the values' product.
    As operand [A], the accumulator's rows stay the next product's rows and its
    columns become [K]; as [B], its columns stay and its rows become [K]. The
    dimension that stays is the kept dimension. *)

(** The type for operands of a product. *)
type operand =
  | A  (** The left operand, of [M] rows and [K] columns. *)
  | B  (** The right operand, of [K] rows and [N] columns. *)

type chain = {
  k_bits : int list;
      (** Bit [i] of the accumulator's dimension that becomes [K] is bit
          [List.nth k_bits i] of the next product's [K]. *)
  same_lines : bool;
      (** Whether each lane of the two products' accumulators holds the same
          lines of the kept dimension. A value per line computed in the first
          accumulator's lanes, such as a row's maximum, then scales the second
          accumulator in place. *)
}
(** The type for how an accumulator becomes an operand. *)

val chain : t -> t -> operand -> chain option
(** [chain x y op] is how [x]'s accumulator is [y]'s operand [op] with every
    element in the lane that holds it, if it can be. [y]'s other operand must
    read [K] permuted as [k_bits] says. The bits of [y]'s [K] that [k_bits] does
    not name are element bits of [op] numbering accumulators of [x]; the
    elements whose bits there read [e] come from accumulator [e]. A bit keeps
    its own index where [op]'s elements leave it free; each other bit, in the
    order of [x]'s accumulator elements, takes the least index left free. The
    elements stay of [x]'s [dtype_out], and a program converts them to [y]'s
    [dtype_in].

    It is [None] if [x] and [y] differ in threads, their kept dimensions differ
    in size, [x]'s other dimension is larger than [y]'s [K], or some lane of
    [op] needs an element another lane of [x]'s accumulator holds. *)

val transpose : t -> t
(** [transpose tc] is the core of [Dᵀ = Bᵀ Aᵀ + Cᵀ], which a program computes by
    giving [tc] its operands in the other order: its [A] is [tc]'s [B] and its
    [B] is [tc]'s [A], each with its [M] and [N] bits exchanged, and its [C] is
    [tc]'s transposed. [transpose (transpose tc)] is [tc], and
    [chain (transpose x) (transpose y) A] is [chain x y B]: an accumulator that
    chains only as [B] chains as [A] in the transposes. *)

(** {1:targets Targets}

    The tensor cores of each target, one per tile shape and pair of types. *)

val cuda_sm75 : t list
(** [cuda_sm75] is NVIDIA's tensor cores from compute capability 7.5:
    [8 x 16 x 8] tiles of {!Dtype.Float16}, into {!Dtype.Float32} or
    {!Dtype.Float16}. *)

val cuda_sm80 : t list
(** [cuda_sm80] is those from compute capability 8.0: [cuda_sm75], [8 x 16 x 16]
    tiles of {!Dtype.Float16} and {!Dtype.Bfloat16}, and [8 x 16 x 8] tiles of
    {!Dtype.Float32}. *)

val cuda_sm89 : t list
(** [cuda_sm89] is those from compute capability 8.9: [cuda_sm80] and
    [8 x 16 x 32] tiles of the two 8-bit floats. *)

val cuda : string -> t list
(** [cuda arch] is the tensor cores of the NVIDIA architecture [arch], named
    [sm_] followed by its compute capability: {!cuda_sm89} from [89],
    {!cuda_sm80} from [80], {!cuda_sm75} from [75], and none below. The
    capability is the integer after [arch]'s first three characters, read by
    {!Setting.parse_int}.

    Raises [Invalid_argument] if [arch] has no such integer after its first
    three characters. *)

val amd_rdna3 : t list
(** [amd_rdna3] is RDNA 3's [16 x 16 x 16] tensor cores. *)

val amd_rdna4 : t list
(** [amd_rdna4] is RDNA 4's [16 x 16 x 16] tensor cores, of the 16-bit floats,
    of {!Dtype.fp8_ocp} into {!Dtype.Float32} and of {!Dtype.Int8} into
    {!Dtype.Int32}. *)

val amd_cdna3 : t list
(** [amd_cdna3] is CDNA 3's tensor cores, of [K] 32 for the 8-bit floats without
    infinities and 16 for the 16-bit floats. *)

val amd_cdna4 : t list
(** [amd_cdna4] is CDNA 4's tensor cores, of [K] 128 and 32 for the 8-bit
    floats, 32 and 16 for the 16-bit floats. *)

val amd : string -> t list
(** [amd arch] is the tensor cores of the AMD architecture [arch]: {!amd_cdna3}
    for [gfx942], {!amd_cdna4} for [gfx950], {!amd_rdna4} for [gfx1200] and
    [gfx1201], and {!amd_rdna3} for any other. *)

val pm_wmma_fp8 : Dtype.t -> ('ctx, Ops.t) Ops.Pattern_matcher.t
(** [pm_wmma_fp8 dt] makes a tensor core product of 8 lanes of 8-bit floats into
    {!Dtype.Float32} a product of its operands' bits as [dt]: the words in which
    AMD's builtins take them. *)

val metal : t list
(** [metal] is Apple's [8 x 8 x 8] tensor cores. Metal leaves which thread holds
    which element of a simdgroup matrix unspecified: these fragments are those
    observed on Apple7 and later. A product on fragments that compute it
    correctly stays correct when its accumulator is chained, so a chain assumes
    nothing more than a product does. *)
