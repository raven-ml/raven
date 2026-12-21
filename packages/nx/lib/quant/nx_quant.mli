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

    Parts may lie at any placement of their set: {!section-placement} says where
    each function then computes.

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

(** {1:decoding Decoding} *)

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

val take : axis:int -> 'd Nx.int64_t -> 'd t -> 'd t
(** [take ~axis p w] is the rows or matrices of [w] at the positions [p] along
    [axis], gathered from its packed parts with no value decoded, [p] read as
    {!Nx.take} reads it: at each position in range,
    [dequant dt (take ~axis p w)] is [Nx.take ~axis p (dequant dt w)]. A
    position out of range gathers zero bytes, which decode to zeros. Where [w]
    is cut along [axis], each device gathers from its window, as {!Nx.take}
    does.

    Raises [Invalid_argument] if [axis] is [w]'s last axis, negative or not, and
    [w] is not a float weight, since a gather along it would cut blocks of
    several values, and if [axis] is not an axis of [w]. *)

(** {1:products Products}

    A product sums in its {e accumulator}, float64 for a float64 input and
    float32 otherwise, which holds each value of a weight exactly. It rounds the
    sum once to the input's dtype. It is within {!Nx.contract}'s bound over the
    values {!dequant} gives, and for the [Q4_K] products of {!section-centred}
    within the bound stated there. *)

val apply :
  ?sum:bool ->
  ?init:(float, 'b, 'd) Nx.t ->
  'd t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply w x] is [w] applied to [x] as a linear map from [k] inputs to [n]
    outputs, with [init] (default none) added to the sum in the accumulator
    [acc], as {!Nx.contract} adds its [init]:

    {[
    Nx.cast (Nx.dtype x)
      (Nx.add (Nx.cast acc init)
         (Nx.matmul (Nx.cast acc x) (Nx.matrix_transpose (dequant acc w))))
    ]}

    [w] is [[| …; n; k |]], [x] is [[| …; m; k |]] or [[| k |]], batch axes
    broadcast as {!Nx.matmul}'s, and the result is [[| …; m; n |]], or
    [[| …; n |]] for a vector, which [init]'s shape broadcasts to. A bias
    [b] of [[| n |]] given as [init] rounds once with the products, where
    [Nx.add (apply w x) b] rounds the product, then the sum. [sum] is
    {!Nx.contract}'s.

    Raises [Invalid_argument] if the set's kernels decline the contraction
    ({!section-reads}), if [x] is 0-d, if [x]'s last axis is not [k], if the
    batch axes do not broadcast, or if [init]'s shape does not broadcast to the
    result's. *)

val apply_experts :
  ?sum:bool ->
  ?init:(float, 'b, 'd) Nx.t ->
  ids:'d Nx.int64_t ->
  'd t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply_experts ~ids w x] is each row of [x] through the expert its id names:
    at each position [p] of [ids], the product {!apply} defines of [w]'s matrix
    [ids.{p}] with [p]'s row of [x], from [p]'s row of [init], or that row of
    [init] where [ids.{p}] is not in [\[0, e)], whatever [x]'s row holds, zeros
    without [init].

    [w] is [[| e; n; k |]], [ids] [[| s… |]] and [x] [[| s'…; k |]], [s'…]
    broadcasting to [s…]; the result is [[| s…; n |]], which [init]'s shape
    broadcasts to. Each expert's bias is [~init:(Nx.take ~axis:0 ids b)] for
    biases [b] of [[| e; n |]].

    Raises [Invalid_argument] if the set's kernels decline the contraction
    ({!section-routed}), if [w] is not 3-d, if [x] does not have one axis more
    than [ids], if [x]'s last axis is not [k], if [x]'s leading axes do not
    broadcast to [ids]', or if [init]'s shape does not broadcast to the
    result's. *)

(** {2:reads What a product reads and stores}

    A product reads a weight in one of three ways.
    - {e Where it lies}: a float weight, a [Q8_0] one, and an [Mxfp4] one summed
      at float32. Each block is decoded as it is summed, and no decoded value is
      stored.
    - {e Unpacked}: a [Q6_K] weight, its quants stored as int8 and its
      sub-blocks' scales [d * sc] at float32.
    - {e Decoded}: any other product first stores the values {!dequant} gives at
      float32, 4 bytes each. An [Mxfp4] value past float32's range is infinite
      there, where its code times its scale is finite at float64. A compiled
      product of a [Q4_K] weight summed at float32, but for those of
      {!section-centred}, reads the quants where they lie and forms each value
      as it sums it. Where many rows read each value it may store the decoded
      weight once.

    A [Q8_0], [Q6_K] or [Mxfp4] weight that is not decoded needs kernels that
    compute a block-scaled contraction, as nx.cpu's do. Kernels that scale each
    element, as nx.cpu's do, add no rounding, since the scaled element is exact
    in the accumulator. A compiled [Q8_0] product that a device's tensor cores
    take scales each block's partial sum, within the same bound barring that
    sum's overflow or underflow. A float weight's product has the bits of a
    kernel's association for its stored dtype, which may differ from those of
    the product over [dequant acc w]. *)

(** {2:centred [Q4_K] products of 16-bit rows}

    A product of a [Q4_K] weight by bfloat16 or float16 rows, more than one for
    a matrix of the weight, is two sums where an interpretation stages the call,
    as a compiler does. The sums are added at float32 and rounded once. One is
    of the input by each sub-block's quants less [c], the quant nearest the
    sub-block's zero, unpacked as int8, times [d * sc]. It needs kernels that
    compute a block-scaled contraction, and compiled it may run on a device's
    tensor cores. The other is of the input's sum over each sub-block by the
    remainder [d * sc * c - dmin * m].

    The product holds {!Nx.contract}'s bound with its sum of magnitudes taken
    three times, barring a partial sum's overflow or underflow. With [~sum:true]
    each of its [t] terms rounds once into the input's dtype, and closed it is
    within that bound plus [γ(t, u) Σ|term|], [u] that dtype's unit roundoff, to
    bits that may differ from the product closed by default. Where the product
    by {!dequant}'s values is infinite or NaN, the result is infinite or NaN,
    and may be the other of the two.

    A float32 row, and a call that computes now, sums the values {!dequant}
    gives. A call computes now where an operation over no traced value reaches
    no interpretation ({!Nx.Prim}). So a staged product and the same product
    computed now differ in bits, within that bound. *)

(** {2:routed Products routed to experts}

    {!apply_experts} sums the positions in range in one contraction, each row
    with the matrix its id names. The sum needs kernels that compute a segmented
    contraction, block-scaled where {!apply}'s is, as nx.cpu's do. A row's bits
    are a function of the shapes, the placements, its row and its expert. They
    do not depend on the other positions' experts, and may differ from
    {!apply}'s. A [Q4_K] row sums the values {!dequant} gives, whatever other
    rows share its matrix.

    The weight is read as {!section-reads} states, with these differences for
    [p] positions, [0 < p < e], whose ids lie whole on each device, over experts
    that are not cut:
    - A decoded weight has [p] matrices decoded, each position's id's, the first
      for a position out of range.
    - A [Q4_K] stack summed at float32 is so read where the call computes now,
      and only the values of those matrices are formed. Where an interpretation
      stages the call the stack stays whole, and no matrix is gathered. Rune's
      [switch], [remat] and a root's [solve] stage their functions even where
      they compute at the call. Either form gives a row the same bits on nx.cpu,
      nx.cuda and nx.metal.

    A compiled call may store decoded matrices for many rows to read: on the
    host each expert's once, at the accumulator's dtype, past a few rows an
    expert, and of a [Q4_K] stack the whole stack's values once, at float32. *)

(** {2:routed-placement Where routed products compute}

    With the weight cut along [k], each device sums its window of [k] for every
    row, and the devices' sums close by partials, as {!Nx.contract}'s do, where
    the result would lie with [k] whole. [ids] and [x]'s rows may be cut along
    the positions together, into windows of one extent, beside a weight whole on
    each device: each device then computes its own positions.

    [x]'s leading axes are broadcast to [ids]' and flattened where that keeps
    where they lie, that is where at most one has more than one index, or only
    the first such is cut, into windows of one extent. Cut otherwise, along a
    later such axis or into windows of unequal extents, [x] is gathered along
    each such axis in turn, from the longest, which holds each position's row
    times the extents of the others. *)

(** {1:placement Placement}

    Each function computes where a weight's parts lie and moves none of them
    ({!Nx.section-routing}). A weight's values do not depend on where its parts
    lie. The results of {!apply} and {!apply_experts} are the same on every run
    for a given placement. With [~sum:true], both keep the sum where its terms
    lie, as {!Nx.matmul} does ({!Nx.section-contraction}).

    {b Cut along [n] or a leading axis.} Each device decodes its own rows. Cut
    along a stack's experts, {!apply_experts} sums each device's experts' rows,
    and the devices' sums close where the result would lie with the experts
    whole. A row then has the bits it has with the experts whole, on kernels
    whose segmented order does not depend on the count of experts, as nx.cpu's.

    {b Cut along [k].} Over [t] devices, a weight of [b] blocks along [k] is cut
    at its blocks' boundaries where [t] divides [b]. Each device decodes its own
    blocks, {!dequant}'s result is cut along [k] as the parts are, and {!apply}
    and {!apply_experts} sum the devices' partial products, which close. A float
    weight's blocks are its values, so every cut along [k] falls between them.

    {b Cuts that raise.} Any other cut along [k] splits a block, which each
    device would read whole, and a cut that leaves [Mxfp4] codes on a device
    without their blocks' scales is read whole too. {!dequant}, {!apply} and
    {!apply_experts} then raise as the operation reading the part whole does,
    naming [w], where that part lies, and the {!place} of [w] that puts it whole
    along [k]. Padding [k] and the input with zero blocks to a multiple of [t]
    blocks keeps each block on one device instead.

    {b [Mxfp4] scales whole on each device.} {!apply} and {!apply_experts} of an
    [Mxfp4] weight summed at float32 read the scales where they lie. With the
    scales whole on each device, and the weight rebuilt by {!mxfp4}, they read
    the codes where they lie where [t] divides [k / 2], their bytes, and raise
    on the codes otherwise. {!dequant} decodes such a weight of one block so
    too, at any dtype: its result is cut along [k] as its codes are. *)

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
(** [matrix dt w] is [w] as a value of shape [shape w] and dtype [dt]: a value
    of a representation ({!Nx.Prim.represent}) that keeps [w]'s parts and no
    element. Its values are [w]'s ({!dequant}), and [dt] is the dtype a read
    rounds them to, once. {!Nx.shape}, {!Nx.dtype} and {!Nx.placement} answer,
    the last with the placement of [w]'s first part, whose axes are the
    matrix's. The operations of {!section-matrix-reads} read it, and every other
    raises ({!section-refusals}). *)

val find : (float, 'b, 'd) Nx.t -> 'd t option
(** [find x] is [Some w] iff [x] is [matrix dt w] for some [dt], as it was made,
    cast, placed or walked. It is [None] for an array and for the exchange of a
    matrix's last two axes. *)

(** {2:matrix-reads Reads}

    Below, [m] is [matrix dt w]. A read's operations are computed at the call
    from [w]'s parts, where they lie, and an interpretation around the call, as
    [Rune.jit]'s or [Rune.grad]'s, receives them and never [m].

    {b Products.} A contraction whose one summed pair holds [m]'s last axis, its
    inputs, reads [m] as its first operand or its second, as {!Nx.contract},
    {!Nx.matmul} and {!Nx.matmul_segments} make it. It is the contraction
    {!apply} and {!apply_experts} build, with the call's [init], [sum] and
    segments, summed in the call's accumulator and rounded once to its dtype. A
    float32 contraction of bfloat16 rows by a float32 matrix is {!apply}'s
    computation for those rows, rounded to float32. A pair that holds [m]'s
    outputs reads each output with its own rows, as {!apply} reads a stack of
    matrices of one output. These are equal bit for bit:
    - [Nx.matmul ?sum x (Nx.matrix_transpose m)] and [apply ?sum w x];
    - for a matrix [w] and rows [x],
      [Nx.contract dt ?sum ?init (Nx.Pattern.v "r i, o i -> r o | i") x m], the
      same contraction with [m] first, and [apply ?sum ?init w x];
    - for a stack [w] of [[| e; n; k |]],
      [Nx.matmul_segments ?sum ?init ids x (Nx.swapaxes 1 2 m)] and
      [apply_experts ?sum ?init ~ids w x]. Where [ids] has several axes, the
      first lies where {!Nx.matmul_segments} puts the product of [dequant dt w],
      but for a stack of no values cut along [k] inside its blocks. Over
      positions cut across devices, that can differ from where {!apply_experts}
      puts its result.

    {b Lookups.} [Nx.take ~axis p m] is [dequant dt (take ~axis p w)], along
    another axis than the last, at positions constant along the inputs' axis.
    Positions are known constant by their layout, a view that repeats one
    element along the axis, as {!Nx.take} makes them. The same positions copied
    raise, and so do positions cut across devices under an interpretation. A
    float weight's blocks are single values, so {!Nx.take} and
    {!Nx.take_along_axis} of its matrix gather along any axis at any positions:
    for [w] [float x], [Nx.take ~axis p m] is [Nx.cast dt (Nx.take ~axis p x)].

    {b Joins.} {!Nx.concatenate} of matrices of one format, float weights of one
    dtype, along any axis is [matrix dt w'], [w'] the weight whose parts are the
    matrices' parts joined along that axis. [dequant dt w'] is the join of the
    matrices' [dequant dt], bit for bit. A matrix of another format beside the
    first, an exchanged matrix and an array raise.

    {b The exchange.} {!Nx.matrix_transpose}, and {!Nx.swapaxes} or
    {!Nx.transpose} of the last two axes alone, give a matrix read the same way.
    Exchanged again it is [m]. No structure walks an exchanged matrix, so a
    model holds [m], joins it with others first and exchanges it where it reads
    it. *)

(** {2:refusals Refusals}

    Every other operation raises [Invalid_argument] under its function's name,
    as
    ["Nx.exp: a packed matrix (Q8_0) is read by products over its inputs,
     Nx.take along another axis and Nx.concatenate with matrices of its format;
     decode it with Nx_quant.dequant"], a float weight's naming its dtype and
    [Nx.take] alone, and so do a read of its elements and a wait on it.
    {!dequant} decodes every value when asked. A product reads a matrix as the
    call gives it: one that first moves it another way, as {!Nx.matmul} drops a
    leading axis of one element of a stack that its other operand extends,
    raises, where {!apply} broadcasts.

    A walk of a structure that reaches an exchanged matrix, as
    {!Nx.Ptree.map}'s, {!Nx.Ptree.fold}'s or an optimizer's, raises with the
    refusal under the walking function's name and the matrix's path, as
    {!Nx.place}, {!Nx.copy} and {!Nx.cast} of it do. *)

(** {2:matrix-structures Structures}

    A structure ({!Nx.Ptree}) walks a matrix as {!walk} walks its weight, after
    the case ["Nx_quant.matrix " ^ Nx.Dtype.name dt] at the matrix's path. So a
    saved or compiled structure holds the weight's parts, [Nx.place p m] places
    each part at [p], whose axes are the matrix's, [Nx.copy m] copies each part,
    and [Nx.cast dt' m] is [matrix dt' w] for a float [dt']. [Nx.cast] to a
    dtype that is not float raises.

    A function that reads only its shape, dtype and placement answers as for an
    array: [Nx.zeros_like m] is [n * k] floats, and [Nx.nbytes m] is the bytes
    of [n * k] elements of [dt], [4 n k] at float32, where [w] holds fewer.
    {!Nx.Ptree.norm}, {!Nx.Ptree.dot}, {!Nx.Ptree.scale} and {!Nx.Ptree.axpy}
    take it by its parts, which are no part of the vector. A derivative with
    respect to it is zero bytes, and an optimizer keeps it. *)
