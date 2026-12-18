(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Weights stored in a file's formats.

    A weight is a float array of shape [[| …; n; k |]], [n] outputs by [k]
    inputs, stored in a format: blocks of values along [k], in the bytes or the
    floats a file holds. A quantised format's block is codes and a shared scale.
    A float weight's block is one value and no scale, an element of an array
    whose dtype float32 holds exactly, as a file stores a matrix of bfloat16
    that a model reads at float32. Each constructor takes those bytes or floats
    and reads their shape alone, so a mapped file is used without a copy.
    {!dequant} is a weight's meaning, {!apply} its product and {!take} a gather
    of its rows. A weight's parts lie on one device set, and each function
    computes there.

    A GGUF file's block formats are read from the [uint8] tensors a GGUF reader
    gives, after matching on the tensor's stored type: [q8_0 t] for a [Q8_0]
    tensor [t], [mxfp4_blocks t] for an [MXFP4] one, whose shape is the weight's
    with its last axis in bytes. Its float arrays are read at their stored
    dtype, [float t] for a [BF16] tensor [t].

    {b Placement.} A weight's parts may lie at any placement of their set, and
    each function computes where they lie and moves none of them
    ({!Nx.section-routing}). Its values do not depend on where they lie, and
    {!apply}'s and {!apply_experts}' results are within {!Nx.contract}'s bound,
    the same on every run for a given placement. Cut along [n] or a leading
    axis, each device decodes its own rows. Cut along a stack's experts,
    {!apply_experts} sums each device's experts' rows, and the devices' sums
    close where the result would lie with the experts whole. A row then has the
    bits it has with the experts whole, on kernels whose segmented order does
    not depend on the count of experts, as nx.cpu's. Cut along [k] over [t]
    devices, a weight of [b] blocks along [k] is cut at its blocks' boundaries
    where [t] divides [b]: each device decodes its own blocks, {!dequant}'s
    result is cut along [k] as the parts are, and {!apply} and {!apply_experts}
    sum the devices' partial products, which close. With [~sum:true], both keep
    the sum where its terms lie, as {!Nx.matmul} does
    ({!Nx.section-contraction}). Their product of an [Mxfp4], [Q8_0] or float
    weight read where it lies reads its parts where they lie, at either cut,
    each device decoding its own blocks as it sums them. A float weight's blocks
    are its values, so every cut along [k] falls between them. Any other cut
    along [k] splits a block, which each device would read whole, and a cut that
    leaves [Mxfp4] codes on a device without their blocks' scales is read whole
    too. Either way {!dequant}, {!apply} and {!apply_experts} raise as the
    operation reading the part whole does, naming [w], where that part lies, and
    the {!place} of [w] that puts it whole along [k] ({!Nx.section-routing}).
    {!apply} and {!apply_experts} of an [Mxfp4] weight read where it lies read
    its scales so: with them whole on each device, and the weight rebuilt by
    {!mxfp4}, they read the codes where they lie where [t] divides [k / 2],
    their bytes, each device holding every scale, and raise on the codes
    otherwise. Of one block, such a weight decodes so too, at any dtype:
    {!dequant}'s result is cut along [k] as its codes are. Padding [k] and the
    input with zero blocks to a multiple of [t] blocks keeps each block on one
    device instead.

    {!apply} of a [Q4_K] weight to bfloat16 or float16 rows that share a matrix
    is two sums: it holds {!Nx.contract}'s bound with its sum of magnitudes
    taken three times. Asked for its sum, each of its [t] terms rounds once into
    [x]'s dtype, and closed it is within that bound plus [γ(t, u) Σ|term|], [u]
    that dtype's unit roundoff, as {!Nx.contract}'s sums close, to bits that may
    differ from the product closed by default.

    {!take} gathers before decoding, so a caller reads a large table's rows
    without decoding the table. Routing positions to a stack of weights, as a
    mixture of experts does, is {!apply_experts}:

    {[
    let gate_up =
      Nx_quant.mxfp4 ~scales
        (Nx.reshape [| experts; outputs; inputs / 2 |] codes)
    in
    (* ids : [| tokens; k |], x : [| tokens; inputs |] *)
    Nx_quant.apply_experts ~ids gate_up (Nx.unsqueeze ~axes:[ -2 ] x)
    ]} *)

(** {1:weights Weights} *)

(** The type for weights on the set ['d]. Match on a weight to read its parts;
    only the constructors, {!quantize_q8_0} and {!walk} build one.

    MXFP4 (OCP Microscaling Formats, 2023) decodes a value as its e2m1 code, a
    sign bit over a magnitude among 0, 0.5, 1, 1.5, 2, 3, 4 and 6, times
    [2 ^ (s - 127)] for its group's e8m0 scale byte [s] of 32 values; the scale
    byte [255] makes its whole group NaN. A GGUF format stores each block of
    [k]'s values as one run of bytes, in the layout of ggml's [block_mxfp4],
    [block_q8_0], [block_q4_K], [block_q6_K] and [block_iq4_nl] (ggml-common.h),
    its float16 fields little-endian. In every block format a block of zero
    bytes decodes to zeros, [-0.] in Q6_K and IQ4_NL. *)
type +'d t = private
  | Mxfp4 of {
      codes : 'd Nx.uint8_t;
          (** [[| …; n; k / 2 |]]: two codes per byte, value [2 i] in byte [i]'s
              low nibble and value [2 i + 1] in its high one, as safetensors
              checkpoints store them. *)
      scales : 'd Nx.uint8_t;  (** [[| …; n; k / 32 |]]: one per 32 values. *)
    }  (** MXFP4 with its scales apart. *)
  | Mxfp4_blocks of {
      blocks : 'd Nx.uint8_t;
          (** [[| …; n; k / 32 * 17 |]]: per 32 values, the scale byte, then 16
              bytes, byte [j] holding value [j] in its low nibble and value
              [j + 16] in its high one. *)
    }  (** MXFP4 in GGUF's blocks. *)
  | Q8_0 of {
      blocks : 'd Nx.uint8_t;
          (** [[| …; n; k / 32 * 34 |]]: per 32 values, a float16 scale [d] then
              32 int8 quants. *)
    }  (** Q8_0 (GGUF). A value is [d * q] for its quant [q]. *)
  | Q4_K of {
      blocks : 'd Nx.uint8_t;
          (** [[| …; n; k / 256 * 144 |]]: per 256 values, float16 [d] and
              [dmin], 12 bytes packing a 6-bit scale and a 6-bit min for each of
              8 sub-blocks of 32 values, and 128 bytes of 4-bit quants. *)
    }
      (** Q4_K (GGUF). A value is [d * sc * q - dmin * m] for its quant [q] and
          its sub-block's scale [sc] and min [m]. *)
  | Q6_K of {
      blocks : 'd Nx.uint8_t;
          (** [[| …; n; k / 256 * 210 |]]: per 256 values, 128 bytes of the
              quants' low 4 bits, 64 of their high 2 bits, an int8 scale for
              each of 16 sub-blocks of 16 values, and a float16 [d]. *)
    }
      (** Q6_K (GGUF). A value is [d * sc * (q - 32)] for its 6-bit quant [q]
          and its sub-block's scale [sc]. *)
  | Iq4_nl of {
      blocks : 'd Nx.uint8_t;
          (** [[| …; n; k / 32 * 18 |]]: per 32 values, a float16 scale [d] then
              16 bytes, byte [j] holding the code of value [j] in its low nibble
              and of value [j + 16] in its high one. *)
    }
      (** IQ4_NL (GGUF). A value is [d * v.(c)] for its 4-bit code [c] and [v]
          the format's 16 values, -127, -104, -83, -65, -49, -35, -22, -10, 1,
          13, 25, 38, 53, 69, 89 and 113. *)
  | Float : {
      values : (float, 'b, 'd) Nx.t;
          (** [[| …; n; k |]], of a dtype float32 holds exactly. *)
    }
      -> 'd t
      (** Floats of [values]' dtype, as GGUF's [F32], [F16] and [BF16] arrays
          store them: a block format whose block is one value and no scale. A
          value is its element. *)

val mxfp4 : scales:'d Nx.uint8_t -> 'd Nx.uint8_t -> 'd t
(** [mxfp4 ~scales codes] is the MXFP4 weight of [codes], two per byte, and
    [scales]: [Mxfp4 { codes; scales }].

    Raises [Invalid_argument] naming the part if [codes] does not have shape
    [[| …; n; k / 2 |]] with [k] a multiple of 32, or [scales] does not have
    shape [[| …; n; k / 32 |]]. *)

val mxfp4_blocks : 'd Nx.uint8_t -> 'd t
(** [mxfp4_blocks blocks] is the MXFP4 weight stored as GGUF's [blocks].

    Its values are the format's, {!type-t}'s: the scale byte [255] makes its
    group NaN where ggml reads it as [2 ^ 128], and the code of sign 1 and
    magnitude 0 is [-0.] where ggml gives [0.].

    Raises [Invalid_argument] if [blocks] does not have shape
    [[| …; n; k / 32 * 17 |]]. *)

val q8_0 : 'd Nx.uint8_t -> 'd t
(** [q8_0 blocks] is the Q8_0 weight stored as [blocks].

    Raises [Invalid_argument] if [blocks] does not have shape
    [[| …; n; k / 32 * 34 |]]. *)

val q4_k : 'd Nx.uint8_t -> 'd t
(** [q4_k blocks] is the Q4_K weight stored as [blocks].

    Raises [Invalid_argument] if [blocks] does not have shape
    [[| …; n; k / 256 * 144 |]]. *)

val q6_k : 'd Nx.uint8_t -> 'd t
(** [q6_k blocks] is the Q6_K weight stored as [blocks].

    Raises [Invalid_argument] if [blocks] does not have shape
    [[| …; n; k / 256 * 210 |]]. *)

val iq4_nl : 'd Nx.uint8_t -> 'd t
(** [iq4_nl blocks] is the IQ4_NL weight stored as [blocks].

    Raises [Invalid_argument] if [blocks] does not have shape
    [[| …; n; k / 32 * 18 |]]. *)

val float : (float, 'b, 'd) Nx.t -> 'd t
(** [float x] is the weight whose values are [x]'s elements, stored at [x]'s
    dtype: [Float { values = x }]. [matrix dt (float x)] reads [x] where it
    lies, so a float32 product over a bfloat16 [x] reads two bytes a weight. A
    structure's cast ({!Nx.Ptree.cast}) keeps [x]'s dtype, as it keeps every
    format's parts.

    Raises [Invalid_argument] if [x] has fewer than 2 axes, or if float32 does
    not hold every value of [x]'s dtype ({!Nx.Dtype.exact}), as for float64. *)

val quantize_q8_0 : (float, 'b, 'd) Nx.t -> 'd t
(** [quantize_q8_0 x] is the float weight [x], [[| …; n; k |]], stored as Q8_0,
    [x] read at float32. A block of 32 values [v] has [d = amax / 127] at
    float32 for its greatest magnitude [amax], stored at float16, rounded to
    nearest, and the quants [round (v * (1 / d))] of that float32 [d], halves
    away from zero, the quotient and products at float32, [0] where [d] is [0].

    Outside a block holding a NaN, its bytes are those of ggml's
    [quantize_row_q8_0_ref] (ggml-quants.c) wherever ggml's conversion of a
    product to int8 is defined. A product that is not finite has the quant
    [0], as ggml's conversion gives on x86-64:
    - a block whose [1 / d] is infinite, [amax] below about [127 * 2^-128],
      is zero bytes, which decode to [+0.];
    - a block holding an infinity has the scale [+inf] and the quants [0];
    - a block holding a NaN has a NaN scale and the quants [0]: the NaN
      reaches its block's every value, where ggml leaves it out of [amax]
      unless it is the block's last value.

    A block holding an infinity or a NaN, or whose [d] rounds past
    float16's largest, decodes to no value of its own: NaN, or an infinity
    times its quant.

    Raises [Invalid_argument] if [x] does not have shape [[| …; n; k |]] with
    [k] a multiple of 32. *)

val shape : 'd t -> int array
(** [shape w] is [w]'s logical shape, [[| …; n; k |]]. *)

(** {1:products Products} *)

val dequant : (float, 'b) Nx.dtype -> 'd t -> (float, 'b, 'd) Nx.t
(** [dequant dt w] is the values of [w] at [dt], of shape [shape w], each
    rounded once to [dt].

    A value of [w] is a float32 value. An MXFP4 value is exact barring overflow:
    codes of magnitude 4 or more at scale byte 253, and of 2 or more at 254, are
    infinite at every dtype. Float32, bfloat16 and float64 hold every other
    value exactly. A GGUF value is computed as ggml's float32 dequantisation
    computes it, its products left to right, and equals it bit for bit: a Q8_0
    value, a Q6_K value, an IQ4_NL value and a Q4_K product are exact, and a
    Q4_K value rounds once at its subtraction. A block whose float16 scale is
    infinite or NaN gives infinite or NaN values. A float weight's value is its
    element. *)

val apply :
  ?sum:bool ->
  ?init:(float, 'b, 'd) Nx.t ->
  'd t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply w x] is [w] applied to [x] as a linear map from [k] inputs to [n]
    outputs, summed at [acc], [float64] for a float64 [x] and [float32]
    otherwise, which holds each value of [w] exactly, [init] (default none)
    then added to the sum there, as {!Nx.contract} adds its [init], and
    rounded once to [x]'s dtype:

    {[
    Nx.cast (Nx.dtype x)
      (Nx.add (Nx.cast acc init)
         (Nx.matmul (Nx.cast acc x) (Nx.matrix_transpose (dequant acc w))))
    ]}

    [w] is [[| …; n; k |]], [x] is [[| …; m; k |]] or [[| k |]], batch axes
    broadcast as {!Nx.matmul}'s, and the result is [[| …; m; n |]], or
    [[| …; n |]] for a vector, which [init]'s shape broadcasts to. A bias
    [b] of [[| n |]] given as [init] rounds once with the products, where
    [Nx.add (apply w x) b] rounds the product, then the sum.

    A [Q8_0] weight, and an [Mxfp4] one summed at float32, are read where they
    lie: the product decodes each block as it sums it and stores no decoded
    weight. A [Q6_K] weight's product first unpacks its quants as int8 and its
    sub-blocks' scales [d * sc] at float32, and sums them scaled, storing none
    of its values. A float weight is read where it lies, its values the
    contraction's operand at their stored dtype, which {!Nx.contract} widens to
    [acc] as it reads them: the product holds {!Nx.contract}'s bound, its bits
    those of a kernel's association for that operand, which may differ from the
    product over [dequant acc w]. Any other product first decodes [w] at float32
    as {!dequant} does: an [Mxfp4] value past float32's range is infinite there,
    and its code times its scale would be finite at float64. Read where it lies
    or unpacked, the product needs kernels that compute a block-scaled
    contraction, as nx.cpu's do. Each element times its block's scale is then
    the value {!dequant} gives, exact in [acc], so in kernels that scale each
    element, as nx.cpu's do, the scales add no rounding: the product holds
    {!Nx.contract}'s bound over [w]'s values. A compiled [Q8_0] product that a
    device's tensor cores take scales each block's partial sum instead, and
    holds the same bound, barring the partial sum's overflow or underflow.

    A [Q4_K] weight summed at float32 is decoded over a view of its blocks, each
    element [q * (d * sc) - dmin * m] rounded once: the value {!dequant} gives,
    bit for bit, since both products and [(d * sc) * q] are exact at float32. A
    compiled product reads the quants where they lie. Where few rows read each
    element, it forms each as it sums it; where many do, it may store the
    decoded weight once, at float32, 4 bytes an element, for the rows to read.

    Where rows of bfloat16 or float16 share a matrix, more than one row of [x]
    for a matrix of [w], and an interpretation stages the call, as a compiler
    does, the product is instead two sums added at float32 and rounded once:
    each sub-block's quants less [c], the quant nearest the sub-block's zero,
    times [d * sc], and the input's sum over the sub-block times the remainder
    [d * sc * c - dmin * m]. Their magnitudes are at most three times [|x| |w|],
    so the product holds that bound with its sum of magnitudes taken three
    times, barring a partial sum's overflow or underflow. Where the product by
    {!dequant}'s values is infinite or NaN, as from an infinite input or [d],
    the result is infinite or NaN, either of them: an infinite input times a
    code of zero is NaN, and so is a sum of infinities of both signs. In one
    product of eight bfloat16 rows, each with one infinite element, by a matrix
    of 24 outputs, the call computed now gives 192 infinities, and staged, 72
    NaN and 120 infinities. The quants less [c] are unpacked as int8, under
    their sub-blocks' scales: the first sum needs kernels that compute a
    block-scaled contraction, and compiled it may run on a device's tensor
    cores, which multiply each code by a row exactly, each sub-block's [c]
    computed first. A float32 row has no such exact product, so its sum keeps
    the decoded values. So does a call that computes now, where an operation
    over no traced value reaches no interpretation and computes at the call
    ({!Nx.Prim}), as under an interpretation that reaches only the values it
    traces. A staged product of such rows and the same product computed now
    differ in bits, within that bound.

    Raises [Invalid_argument] if [w] is read where it lies or unpacked on a set
    whose kernels decline that contraction, if [x] is 0-d, if [x]'s last axis is
    not [k], if the batch axes do not broadcast, or if [init]'s shape does not
    broadcast to the result's. *)

val apply_experts :
  ?sum:bool ->
  ?init:(float, 'b, 'd) Nx.t ->
  ids:'d Nx.int64_t ->
  'd t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply_experts ~ids w x] is each row of [x] through the expert its id
    names: at each position [p] of [ids], the product {!apply} defines of
    [w]'s matrix [ids.{p}] with [p]'s row of [x], from [p]'s row of [init],
    or that row of [init] where [ids.{p}] is not in [\[0, e)], whatever
    [x]'s row holds, zeros without [init]. [w] is [[| e; n; k |]], [ids]
    [[| s… |]] and [x] [[| s'…; k |]], [s'…] broadcasting to [s…]; the
    result is [[| s…; n |]], which [init]'s shape broadcasts to. Each
    expert's bias is [~init:(Nx.take ~axis:0 ids b)] for biases [b] of
    [[| e; n |]].

    The positions in range are summed in one contraction, each row with
    the matrix its id names, at the dtype {!apply} sums in, within
    {!Nx.contract}'s bound; a position out of range has no products. The
    weight is read as {!apply} reads it: where it lies, each block decoded
    as it is summed, but for a weight {!apply} decodes at float32 first, of
    which it decodes, for [p] positions with [0 < p < e], ids whole on each
    device and experts not cut, [p] matrices, each position's id's, a
    position out of range decoding the first. Compiled for the host, where
    rows are routed into blocks, a lowering may store decoded matrices for
    the blocks to read: rune's stores each expert's once, at the dtype of
    the sum, past a few rows an expert. A
    row's bits are a function of the shapes, the placements, its row and its
    expert: they do not depend on the other positions' experts, and may
    differ from {!apply}'s. Cut along [k], each device sums its window of
    [k] for every row and the devices' sums close by partials, as
    {!Nx.contract}'s do, where the result would lie with [k] whole. [ids]
    and [x]'s rows may be cut along the positions together, into windows of
    one extent, beside a weight whole on each device: each device computes
    its own positions. [x]'s leading axes are broadcast to [ids]'
    and flattened where that keeps where they lie: at most one has more
    than one index, or only the first such is cut, into windows of one
    extent. Cut otherwise, along a later such axis or into windows of
    unequal extents, [x] is gathered along each such axis in turn, from the
    longest, which holds each position's row times the extents of the
    others. The sum needs kernels that compute a segmented contraction,
    block-scaled where {!apply}'s is, as nx.cpu's do.

    A [Q4_K] stack summed at float32 is read as a decoded one where the call
    computes now, for [0 < p < e] positions whose ids lie whole on each device:
    where an operation over no traced value, as the call's creation of
    positions, reaches no interpretation and computes at the call ({!Nx.Prim}).
    The [p] matrices the ids name are gathered and only their elements are
    formed. Where an interpretation receives that creation, as a compiler stages
    it, the stack stays whole and no matrix is gathered. Where few rows read
    each expert's elements, each position forms them as it sums them, in one
    kernel once compiled; where many do, a compiled call may store the decoded
    stack once, at float32, 4 bytes an element, for the rows to read. An
    interpretation that stages a function even where it computes at the call
    receives the creation too, as rune's [switch], [remat] and a root's [solve]
    do eagerly: there the stack stays whole. Either form gives a row the same
    bits on nx.cpu, nx.cuda and nx.metal.

    Positions that share an expert's matrix are summed by its elements all the
    same, as {!apply} sums one row, not as {!apply}'s two sums: on no tensor
    core.

    Raises [Invalid_argument] if the sum lies on a set whose kernels decline it,
    if [w] is not 3-d, if [x] does not have one axis more than [ids], if [x]'s
    last axis is not [k], if [x]'s leading axes do not broadcast to [ids]', or
    if [init]'s shape does not broadcast to the result's. *)

val take : axis:int -> 'd Nx.int64_t -> 'd t -> 'd t
(** [take ~axis p w] is the rows or matrices of [w] at the positions [p] along
    [axis], gathered from its packed parts with no value decoded, [p] read as
    {!Nx.take} reads it: at each position in range,
    [dequant dt (take ~axis p w)] is [Nx.take ~axis p (dequant dt w)]. A
    position out of range gathers zero bytes, which decode to zeros. Where
    [w] is cut along [axis], each device gathers from its window, as
    {!Nx.take} does.

    Raises [Invalid_argument] if [axis] is [w]'s last axis, negative or not, and
    [w] is not a float weight, since a gather along it would cut blocks of
    several values, and if [axis] is not an axis of [w]. *)

(** {1:structure Structure} *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> 'd t -> 'e t
(** [walk c w] walks [w] at [c]'s path: its case, ["mxfp4"], ["mxfp4_blocks"],
    ["q8_0"], ["q4_k"], ["q6_k"], ["iq4_nl"] or ["float"], then each part as a
    fixed array ({!Nx.Ptree.Walk.tensor}) at its field's name, [codes] then
    [scales], [blocks], or [values]. It rebuilds the weight as the case's
    constructor does. A structure holding a weight walks it with
    [field c "w" Nx_quant.walk w].

    Raises [Invalid_argument] as the constructors do, naming [Nx_quant.walk],
    where the walk returns parts of other shapes. *)

val place : 'e Nx.Placement.t -> 'd t -> 'e t
(** [place p w] is [w] with each part at [p], as {!Nx.place}. *)

(** {1:matrices Matrices}

    A model holds a packed weight where it holds a float matrix: {!matrix} gives
    the weight as a value of nx that a layer reads as it reads an array. *)

val matrix : (float, 'b) Nx.dtype -> 'd t -> (float, 'b, 'd) Nx.t
(** [matrix dt w] is [w] as a value [m] of shape [shape w] and dtype [dt]: a
    value of a representation ({!Nx.Prim.represent}) that keeps [w]'s parts and
    no element. Its values are [w]'s, float32 values ({!dequant}), and [dt] is
    the dtype a read rounds them to, once. {!Nx.shape}, {!Nx.dtype} and
    {!Nx.placement} answer, the last with the placement of [w]'s first part,
    whose axes are [m]'s. Four operations read [m]:
    - A contraction whose one summed pair holds [m]'s last axis, its inputs,
      with [m] its first operand or its second, as {!Nx.contract}, {!Nx.matmul}
      and {!Nx.matmul_segments} make it. It is the contraction {!apply} and
      {!apply_experts} build, with the call's [init], [sum] and segments, summed
      in the call's accumulator and rounded once to its dtype: a float32
      contraction of bfloat16 rows by a float32 matrix is {!apply}'s computation
      for those rows, rounded to float32. A pair that holds [m]'s outputs reads
      each output with its own rows, as {!apply} reads a stack of matrices of
      one output. For a matrix [w] and rows [x],
      [Nx.contract dt ?sum ?init (Nx.Pattern.v "r i, o i -> r o | i") x m] is
      [apply ?sum ?init w x] bit for bit, and so is the same contraction with
      [m] first.
    - {!Nx.take} along another axis than the last, whose positions are constant
      along the inputs' axis. [Nx.take ~axis p m] is
      [dequant dt (take ~axis p w)]. A float weight's blocks are single values,
      so {!Nx.take} and {!Nx.take_along_axis} of its matrix gather along any
      axis at any positions: for [w] [float x], [Nx.take ~axis p m] is
      [Nx.cast dt (Nx.take ~axis p x)].
    - {!Nx.matrix_transpose}, and {!Nx.swapaxes} or {!Nx.transpose} of its last
      two axes alone. The exchange of its last two axes is a matrix read the
      same way that no structure walks: a walk of a structure that reaches it as
      an array, as {!Nx.Ptree.map}'s, {!Nx.Ptree.fold}'s or an optimizer's do,
      raises with the refusal under the walking function's name and the
      exchange's path, as {!Nx.place}, {!Nx.copy} and {!Nx.cast} of it do, and
      {!find} of it is [None]. A model holds [m] and exchanges it where it reads
      it. Exchanged again it is [m]. [Nx.matmul ?sum x (Nx.matrix_transpose m)]
      is [apply ?sum w x], and for a stack [w] of [[| e; n; k |]],
      [Nx.matmul_segments ?sum ?init ids x (Nx.swapaxes 1 2 m)] is
      [apply_experts ?sum ?init ~ids w x], both bit for bit. Where [ids] has
      several axes, the segmented read of a stack with outputs lies where
      {!Nx.matmul_segments} puts the product of [dequant dt w], but for a stack
      of no values cut along [k] inside its blocks; over positions cut across
      devices, that can differ from where {!apply_experts} puts its result.
    - {!Nx.concatenate} of matrices of one format along any axis, float weights
      of one dtype. Each part of a weight holds whole blocks along the inputs,
      so the join is [matrix dt w'], [w'] the weight whose parts are the
      matrices' parts joined along that axis, and [dequant dt w'] is the join of
      the matrices' [dequant dt], bit for bit. A matrix of another format beside
      the first, an exchanged matrix and an array raise. A model joins matrices
      before exchanging them.

    A read's operations are computed at the call from [w]'s parts, where they
    lie, and an interpretation around the call, as [Rune.jit]'s or
    [Rune.grad]'s, receives them and never [m].

    Every other operation raises [Invalid_argument] under its function's name,
    as
    ["Nx.exp: a packed matrix (Q8_0) is read by products over its inputs,
     Nx.take along another axis and Nx.concatenate with matrices of its format;
     decode it with Nx_quant.dequant"], a float weight's naming its dtype and
    [Nx.take] alone, and so do a read of its elements and a wait on it. An
    elementwise operation, as [Nx.mul], would decode every value at the call,
    which {!dequant} does when asked. A product reads [m] as the call gives it:
    one that first moves [m] another way, as {!Nx.matmul} drops a leading axis
    of one element of a stack that its other operand extends, raises, where
    {!apply} broadcasts. Positions are known constant along an axis by their
    layout, a view that repeats one element along it, as {!Nx.take} makes them.
    The same positions copied raise, and so do positions cut across devices
    under an interpretation.

    A structure ({!Nx.Ptree}) walks [m] as {!walk} walks [w], after the case
    ["Nx_quant.matrix " ^ Nx.Dtype.name dt] at [m]'s path. So a saved or
    compiled structure holds [w]'s parts, [Nx.place p m] places each part at
    [p], whose axes are [m]'s, [Nx.copy m] copies each part, and [Nx.cast dt' m]
    is [matrix dt' w] for a float [dt']. [Nx.cast] to a dtype that is not float
    raises.

    A function that reads only its shape, dtype and placement answers as for an
    array: [Nx.zeros_like m] is [n * k] floats, and [Nx.nbytes m] is the bytes
    of [n * k] elements of [dt], [4 n k] at float32, where [w] holds fewer.
    {!Nx.Ptree.norm}, {!Nx.Ptree.dot}, {!Nx.Ptree.scale} and {!Nx.Ptree.axpy}
    take it by its parts, which are no part of the vector. A derivative with
    respect to it is zero bytes, and an optimizer keeps it. *)

val find : (float, 'b, 'd) Nx.t -> 'd t option
(** [find x] is [Some w] iff [x] is [matrix dt w] for some [dt], as it was made,
    cast, placed or walked. It is [None] for an array and for the exchange of a
    matrix's last two axes. *)
