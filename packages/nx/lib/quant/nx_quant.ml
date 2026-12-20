(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type +'d t =
  | Mxfp4 of { codes : 'd Nx.uint8_t; scales : 'd Nx.uint8_t }
  | Mxfp4_blocks of { blocks : 'd Nx.uint8_t }
  | Q8_0 of { blocks : 'd Nx.uint8_t }
  | Q4_K of { blocks : 'd Nx.uint8_t }
  | Q6_K of { blocks : 'd Nx.uint8_t }
  | Iq4_nl of { blocks : 'd Nx.uint8_t }
  | Float : { values : (float, 'b, 'd) Nx.t } -> 'd t

let strf = Printf.sprintf

let pp_shape s =
  "[" ^ String.concat "; " (Array.to_list (Array.map string_of_int s)) ^ "]"

(* Block layouts. MXFP4 stores a group of 32 values as 16 bytes of codes and a
   scale byte: apart in a safetensors checkpoint, the scale first in a GGUF
   block. The GGUF formats store a block's scales with its quants, as
   ggml-common.h's block structs lay them out. *)

let mxfp4_group = 32
let mxfp4_bytes = mxfp4_group / 2

(* block_mxfp4: e, qs[QK_MXFP4 / 2]. *)
let mxfp4_block_bytes = 1 + mxfp4_bytes

(* QK8_0, QK_K, QK4_NL and K_SCALE_SIZE, and sizeof (ggml_half). *)
let qk8_0 = 32
let qk_k = 256
let qk4_nl = 32
let k_scale_size = 12
let half_bytes = 2

(* block_q8_0: d, qs[QK8_0]. *)
let q8_0_bytes = half_bytes + qk8_0

(* block_q4_K: d, dmin, scales[K_SCALE_SIZE], qs[QK_K / 2]. *)
let q4_k_bytes = (2 * half_bytes) + k_scale_size + (qk_k / 2)

(* block_q6_K: ql[QK_K / 2], qh[QK_K / 4], scales[QK_K / 16], d. *)
let q6_k_bytes = (qk_k / 2) + (qk_k / 4) + (qk_k / 16) + half_bytes

(* block_iq4_nl: d, qs[QK4_NL / 2]. *)
let iq4_nl_bytes = half_bytes + (qk4_nl / 2)

(* kvalues_iq4nl: the value of each 4-bit code of an IQ4_NL block. *)
let kvalues_iq4nl =
  [| -127; -104; -83; -65; -49; -35; -22; -10; 1; 13; 25; 38; 53; 69; 89; 113 |]

(* Construction. Checks read shapes, never bytes. *)

(* [check_blocks fn format bytes blocks] checks that [blocks] is rows of whole
   blocks of [bytes] bytes. *)
let check_blocks fn format bytes blocks =
  let s = Nx.shape blocks in
  let r = Array.length s in
  if r < 2 || s.(r - 1) mod bytes <> 0 then
    invalid_arg
      (strf
         "%s: blocks must have shape [...; n; b * %d], rows of whole %s blocks \
          of %d bytes, got %s"
         fn bytes format bytes (pp_shape s))

let check_mxfp4 fn codes scales =
  let s = Nx.shape codes in
  let r = Array.length s in
  if r < 2 || s.(r - 1) mod mxfp4_bytes <> 0 then
    invalid_arg
      (strf
         "%s: codes must have shape [...; n; k / 2] with k a multiple of 32, \
          got %s"
         fn (pp_shape s));
  let groups =
    Array.append (Array.sub s 0 (r - 1)) [| s.(r - 1) / mxfp4_bytes |]
  in
  if Nx.shape scales <> groups then
    invalid_arg
      (strf "%s: scales must have shape %s, one per 32 values, got %s" fn
         (pp_shape groups)
         (pp_shape (Nx.shape scales)))

let mxfp4 ~scales codes =
  check_mxfp4 "Nx_quant.mxfp4" codes scales;
  Mxfp4 { codes; scales }

let mxfp4_blocks blocks =
  check_blocks "Nx_quant.mxfp4_blocks" "MXFP4" mxfp4_block_bytes blocks;
  Mxfp4_blocks { blocks }

let q8_0 blocks =
  check_blocks "Nx_quant.q8_0" "Q8_0" q8_0_bytes blocks;
  Q8_0 { blocks }

let q4_k blocks =
  check_blocks "Nx_quant.q4_k" "Q4_K" q4_k_bytes blocks;
  Q4_K { blocks }

let q6_k blocks =
  check_blocks "Nx_quant.q6_k" "Q6_K" q6_k_bytes blocks;
  Q6_K { blocks }

let iq4_nl blocks =
  check_blocks "Nx_quant.iq4_nl" "IQ4_NL" iq4_nl_bytes blocks;
  Iq4_nl { blocks }

(* A float weight's values are float32 values, as every format's are, so that a
   product sums them exactly at float32 and a decoding is a cast. *)
let check_float fn values =
  let dt = Nx.dtype values in
  if not (Nx.Dtype.exact dt Nx.float32) then
    invalid_arg
      (strf
         "%s: values of %s, which float32 does not hold exactly; read them at \
          float32 with Nx.cast"
         fn (Nx.Dtype.name dt));
  let s = Nx.shape values in
  if Array.length s < 2 then
    invalid_arg
      (strf "%s: values must have shape [...; n; k], got %s" fn (pp_shape s))

let float values =
  check_float "Nx_quant.float" values;
  Float { values }

(* A weight's last axis counts the blocks of one of its parts: MXFP4's scales,
   one per group, a GGUF format's bytes, or a float weight's values, a block of
   one value each. *)
let shape w =
  let counted part ~per ~values =
    let s = Array.copy (Nx.shape part) in
    let r = Array.length s in
    s.(r - 1) <- s.(r - 1) / per * values;
    s
  in
  match w with
  | Mxfp4 { scales; _ } -> counted scales ~per:1 ~values:mxfp4_group
  | Mxfp4_blocks { blocks } ->
      counted blocks ~per:mxfp4_block_bytes ~values:mxfp4_group
  | Q8_0 { blocks } -> counted blocks ~per:q8_0_bytes ~values:qk8_0
  | Q4_K { blocks } -> counted blocks ~per:q4_k_bytes ~values:qk_k
  | Q6_K { blocks } -> counted blocks ~per:q6_k_bytes ~values:qk_k
  | Iq4_nl { blocks } -> counted blocks ~per:iq4_nl_bytes ~values:qk4_nl
  | Float { values } -> counted values ~per:1 ~values:1

(* Regrouping. Regroupings state the axes they keep ({!Nx.flatten},
   {!Nx.rearrange}), so that a cut of [k] is kept by a weight of no values as by
   one with values. *)

(* [splitting form] is the patterns [form names], parsed once, that split one
   axis into the axes [names]: at [i], the [i + 2] names [a0] to [a<i+1>]. *)
let splitting form =
  Array.init (Nx_array.Layout.max_rank - 1) (fun i ->
      let names =
        String.concat " " (List.init (i + 2) (fun i -> "a" ^ string_of_int i))
      in
      Nx.Pattern.v (form names))

let split_last = splitting (fun ns -> strf "... (%s) -> ... %s" ns ns)
let split_first = splitting (fun ns -> strf "(%s) n -> %s n" ns ns)

(* [split_by patterns rest t] is [t] with the axis that [patterns] split, its
   first or its last, split into an axis of the remaining extent, then axes of
   the extents [rest]. *)
let split_by patterns rest t =
  match rest with
  | [] -> t
  | _ ->
      let sizes =
        List.mapi (fun i d -> ("a" ^ string_of_int (i + 1), d)) rest
      in
      Nx.rearrange ~sizes patterns.(List.length rest - 1) t

(* [unmerged rest t] is [t] with its last axis split into an axis of the
   remaining extent, then axes of the extents [rest]. *)
let unmerged rest t = split_by split_last rest t

(* [regrouped a inner t] is [t] with its axes from [a] on regrouped into the
   extents [inner]. *)
let regrouped a inner t =
  let s = Nx.shape t in
  if Array.to_list (Array.sub s a (Array.length s - a)) = inner then t
  else unmerged (List.tl inner) (Nx.flatten ~start_dim:a t)

(* Decoding. Every format decodes at float32, from bytes split into their blocks
   first. A split keeps a cut of [k] whose tiles divide the blocks, and any
   other raises before a value is decoded: the merge of the decoded blocks into
   rows then finds each block where it was decoded. *)

(* [split ~bytes t] is the rows [t], [[| …; n; b * bytes |]], as their blocks,
   [[| …; n; b; bytes |]]. *)
let split ~bytes t = unmerged [ bytes ] t

(* [groups b] is the shape of the blocks [b], [[| …; n; b; bytes |]], without
   their bytes. *)
let groups b =
  let s = Nx.shape b in
  Array.sub s 0 (Array.length s - 1)

(* [rows g v] is the values [v] of the blocks [g], [[| …; n; b |]], over the
   axes after [g]'s, as rows [[| …; n; b * … |]]. *)
let rows g v = Nx.flatten ~start_dim:(Array.length g - 1) v

(* [bytes b lo hi] is the bytes \[[lo];[hi]) of each block of [b]. *)
let bytes b lo hi =
  Nx.slice (List.init (Nx.ndim b - 1) (fun _ -> Nx.A) @ [ Nx.R (lo, hi) ]) b

(* [per g n t] is [t] as [n] values per block of [g], each to be broadcast along
   a last axis. *)
let per g n t = Nx.reshape (Array.append g [| n; 1 |]) t

(* [pick n f] is [f i], [[| …; m |]], for each [i] below [n], along a new axis
   before the last: [[| …; n; m |]]. Each element takes its field by its index
   along that axis, so each device computes its own blocks' fields, where
   [Nx.stack] would assemble the fields whole on each device. *)
let pick n f =
  let field i = Nx.unsqueeze ~axes:[ -2 ] (f i) in
  let first = field 0 in
  let at = Nx.beside first in
  let index = Nx.reshape [| n; 1 |] (Nx.arange_at at Nx.int32 0 n 1) in
  let rec go i acc =
    if i = n then acc
    else go (i + 1) (Nx.where (Nx.equal_s index (Int32.of_int i)) (field i) acc)
  in
  go 1 first

(* MXFP4. A code is an e2m1 float, a nibble that float4_e2m1fn reads as it is: a
   sign bit, two exponent bits and a mantissa bit. A scale byte is an e8m0
   exponent, 2^(s - 127), with 255 a NaN, its float32 bits built with integer
   operations. Byte 0's 2^-127 is a subnormal, which a device that flushes
   subnormals reads as zero. The host keeps them, and there a value is
   multiplied by its scale; elsewhere, by two normal factors, 1/2 at 0 and 1
   above, then 2^(s - 127), or 2^-126 at 0. Every value, scaled, is exact at
   float32 barring overflow, and subnormal only where it is below 2^-126. *)

(* [e2m1 codes] is the codes of the bytes [codes], two to a byte, along a new
   last axis, low nibble first, at float32. *)
let e2m1 codes = Nx.cast Nx.float32 (Nx.bitcast Nx.float4_e2m1fn codes)

(* [scaled v s] is the float32 values [v] times the scales of the bytes [s],
   which broadcast to them. *)
let scaled v s =
  let s = Nx.cast Nx.uint32 s in
  let k = Nx.scalar_like s in
  let least = Nx.equal_s s 0l in
  let power least_bits =
    Nx.bitcast Nx.float32
      (Nx.where least (k least_bits)
         (Nx.where (Nx.equal_s s 255l) (k 0x7FC00000l) (Nx.lshift s 23)))
  in
  let devices = Nx.Devices.to_list (Nx.Placement.devices (Nx.placement s)) in
  if List.for_all Rig.runs_on_host devices then Nx.mul v (power 0x00400000l)
  else
    let p = power 0x00800000l in
    let f = Nx.scalar_like p in
    Nx.mul (Nx.mul v (Nx.where least (f 0.5) (f 1.))) p

(* [follow scales] is [scales], [[| …; n; b |]], read where a split of the codes
   into groups leaves them. The split keeps a cut of [k] whose tiles divide the
   groups, and a single group's cut along its bytes, but scales, one byte per
   group, have no bytes to split. Read as two nibbles each, a merge of their
   groups into rows and back keeps their cut where the tiles divide the groups
   and refuses any other, naming the scales' place; it is a view where they
   are contiguous. Read where they lie, scales cut where the tiles do not
   divide the groups would cut the decoded product, and the merge into rows
   would raise naming it in place of the scales.

   It exists because a checkpoint keeps the scales apart from the codes. Kept
   with their codes, as GGUF's blocks keep them, the split would carry them;
   packing them so costs a copy of the checkpoint's bytes at construction, where
   the constructor reads none. *)
let follow scales =
  let nibbles = rows (Nx.shape scales) (Nx.bitcast Nx.uint4 scales) in
  Nx.bitcast Nx.uint8 (unmerged [ 2 ] nibbles)

(* A checkpoint's byte [i] of a group holds values [2 i] and [2 i + 1], in
   order, so its nibbles are the group's codes. *)
let mxfp4_values codes scales =
  let g = Nx.shape scales in
  let codes = split ~bytes:mxfp4_bytes codes in
  let v = scaled (e2m1 codes) (per g 1 (follow scales)) in
  rows g v

(* A GGUF block's byte [j] holds values [j] and [j + 16], so its nibbles are the
   group's codes with their last two axes swapped. *)
let mxfp4_blocks_values blocks =
  let b = split ~bytes:mxfp4_block_bytes blocks in
  let g = groups b in
  let codes = Nx.swapaxes (-1) (-2) (e2m1 (bytes b 1 mxfp4_block_bytes)) in
  let v = scaled codes (per g 1 (bytes b 0 1)) in
  rows g v

(* The GGUF formats, decoded as ggml's dequantize_row_q8_0, _q4_K, _q6_K and
   _iq4_nl decode them: the scales at float32, each product left to right. *)

(* [half b at] is the little-endian float16 at byte [at] of each block of [b] at
   float32, [[| …; b; 1 |]]. *)
let half b at =
  let byte i = Nx.cast Nx.uint16 (bytes b i (i + 1)) in
  Nx.cast Nx.float32
    (Nx.bitcast Nx.float16
       (Nx.bitwise_or (byte at) (Nx.lshift (byte (at + 1)) 8)))

(* [int8 t] is the bytes [t] read as int8, at float32. *)
let int8 t = Nx.cast Nx.float32 (Nx.bitcast Nx.int8 t)

(* Q8_0: a float16 scale [d] and 32 int8 quants [q], each value [d * q]. *)
let q8_0_values blocks =
  let b = split ~bytes:q8_0_bytes blocks in
  rows (groups b) (Nx.mul (int8 (bytes b half_bytes q8_0_bytes)) (half b 0))

(* Q4_K: float16 [d] and [dmin], then 8 sub-blocks of 32 values, each with a
   6-bit scale [sc] and min [m] packed in 12 bytes, of 4-bit quants [q]: a value
   is [d * sc * q - dmin * m]. Sub-blocks 0 to 3 take the low 6 bits of bytes 0
   to 3 and 4 to 7; sub-blocks 4 to 7 the nibbles of bytes 8 to 11 under the top
   2 bits of bytes 0 to 3 and 4 to 7. Each 32 bytes of quants hold two
   sub-blocks, the low nibbles first. *)

(* [q4_k_parts b] is the quants of the blocks [b], a view of their bytes of
   shape [[| …; n; b; 4; 2; 32 |]], sub-block [2 i + j] at [i] then [j], then
   the scale [d * sc] and the min [dmin * m] of each sub-block at float32, of
   shape [[| …; n; b; 4; 2; 1 |]]. A value is its quant times the scale, less
   the min. [d] and [dmin] have at most 11 significant bits, [sc] and [m] 6 and
   a quant 4, so both products and a quant times its scale are exact at float32,
   and a value rounds once, at its difference.

   [d] and [dmin] are read as float16 where they lie, and the low bits of the
   last four [sc] and [m] as the nibbles of bytes 8 to 11: so formed, a
   sub-block's remainder ({!q4_k_centred}) is less work than tolk's exponential,
   and a compiled product forms it in the kernel that sums, where it would
   otherwise store it in a pass over every block. *)
let q4_k_parts b =
  let g = groups b in
  let half at =
    let h = Nx.bitcast Nx.float16 (bytes b at (at + half_bytes)) in
    Nx.cast Nx.float32 (Nx.reshape (Array.append g [| 1 |]) h)
  in
  let k = Nx.scalar_like b in
  let low6 t = Nx.bitwise_and t (k 63) in
  let top2 t = Nx.lshift (Nx.rshift t 6) 4 in
  let scales i =
    bytes b ((2 * half_bytes) + (4 * i)) ((2 * half_bytes) + (4 * i) + 4)
  in
  let s0 = scales 0 and s1 = scales 1 and s2 = scales 2 in
  let join first last =
    Nx.cast Nx.float32
      (Nx.reshape (Array.append g [| 8 |])
         (pick 2 (function 0 -> first | _ -> last)))
  in
  (* Bytes 8 to 11 as their nibbles, the low one first. *)
  let nibble i =
    let n = Nx.bitcast Nx.uint4 s2 in
    Nx.cast Nx.uint8
      (Nx.slice (List.init (Nx.ndim n - 1) (fun _ -> Nx.A) @ [ Nx.I i ]) n)
  in
  let sc = join (low6 s0) (Nx.bitwise_or (nibble 0) (top2 s0)) in
  let m = join (low6 s1) (Nx.bitwise_or (nibble 1) (top2 s1)) in
  let sub t = Nx.reshape (Array.append g [| 4; 2; 1 |]) t in
  let quants = (2 * half_bytes) + k_scale_size in
  let qs =
    Nx.reshape (Array.append g [| 4; 32 |]) (bytes b quants q4_k_bytes)
  in
  ( Nx.swapaxes (-1) (-2) (Nx.bitcast Nx.uint4 qs),
    sub (Nx.mul (half 0) sc),
    sub (Nx.mul (half half_bytes) m) )

(* [q4_k_elements b] is the values of the blocks [b] at float32, over the axes
   of their quants. *)
let q4_k_elements b =
  let q, scale, low = q4_k_parts b in
  Nx.sub (Nx.mul (Nx.cast Nx.float32 q) scale) low

let q4_k_values blocks =
  let b = split ~bytes:q4_k_bytes blocks in
  rows (groups b) (q4_k_elements b)

(* The values of a Q4_K sub-block, which share a scale and an offset. *)
let q4_k_sub = 32

(* [q4_k_centred scale low] is each sub-block's centre [c] as int8, the quant
   its values [scale * q - low] are nearest zero at, and its remainder [scale *
   c - low], the value there, which rounds once. A value is then [scale * (q -
   c) + remainder] with [scale * (q - c)] exact, and the two terms are at most
   twice and once its magnitude, where [scale * q] and [low] may each be far
   above it.

   The value at [q] changes sign between [k - 1] and [k], and is nearer zero at
   [k], where [scale * (2 k - 1)] is nearer zero than [2 * low] and of its sign:
   against [|scale|], below [2 * low] of [scale]'s sign. Both sides are exact,
   [scale * (2 k - 1)] of at most 22 significant bits. The test holds up to some
   [k] and no further, and [c] is the last [k] from 1 to 15 that it holds at,
   found by halving, else 0, as for a zero or NaN [scale], which passes no
   test. *)
let q4_k_centred scale low =
  let size = Nx.abs scale in
  let twice = Nx.mul (Nx.mul_s low 2.) (Nx.sign scale) in
  let step c half =
    let k = Nx.add_s c half in
    let slope = Nx.mul size (Nx.sub_s (Nx.mul_s k 2.) 1.) in
    Nx.where (Nx.less slope twice) k c
  in
  let c = List.fold_left step (Nx.zeros_like scale) [ 8.; 4.; 2.; 1. ] in
  let c = Nx.cast Nx.int8 c in
  (c, Nx.sub (Nx.mul scale (Nx.cast Nx.float32 c)) low)

(* Q6_K: 16 sub-blocks of 16 values, each with an int8 scale [sc], of 6-bit
   quants [q] offset by 32, and a float16 [d]: a value is [d * sc * (q - 32)].
   Each half of a block, 128 values, takes 64 bytes of low nibbles and 32 bytes
   of high bit pairs. Its quarters 0 and 1 take the low nibbles of the first and
   last 32 of the 64 bytes, quarters 2 and 3 their high nibbles, and quarter [j]
   the bit pair [j] of each of the 32 bytes. [d * sc] has at most 11 + 7
   significant bits and [q - 32] 5, so a value is exact at float32. *)

(* The values of a sub-block, which share a scale. *)
let q6_k_sub = 16

(* [q6_k_parts b] is the blocks [b]'s quants less 32 as int8,
   [[| …; n; b; 16; 16 |]], a row per sub-block, and their sub-blocks'
   [d * sc] at float32, [[| …; n; b; 16 |]]. *)
let q6_k_parts b =
  let g = groups b in
  let ql_end = qk_k / 2 in
  let qh_end = ql_end + (qk_k / 4) in
  let sc_end = qh_end + (qk_k / 16) in
  let ql = Nx.reshape (Array.append g [| 2; 2; 32 |]) (bytes b 0 ql_end) in
  let qh =
    Nx.reshape (Array.append g [| 2; 1; 1; 32 |]) (bytes b ql_end qh_end)
  in
  (* Quarter [j] = 2 [i] + [h] of a half, [[| …; 2; 2; 2; 32 |]]: nibble [i]
     of the [h]th 32 low bytes, read through their moved axes, and [qh]
     divided by [4^j], a power of two along each row. Less 32 as uint8, its
     bits the int8 quants'. *)
  let low = Nx.moveaxis (-1) (-3) (Nx.cast Nx.uint8 (Nx.bitcast Nx.uint4 ql)) in
  let at = Nx.beside qh in
  let powers =
    Nx.pow (Nx.full_at at Nx.uint8 [| 4 |] 4) (Nx.arange_at at Nx.uint8 0 4 1)
  in
  let k = Nx.scalar_like qh in
  let high =
    Nx.bitwise_and (Nx.div qh (Nx.reshape [| 2; 2; 1 |] powers)) (k 3)
  in
  let q =
    Nx.bitcast Nx.int8 (Nx.sub_s (Nx.bitwise_or low (Nx.lshift high 4)) 32)
  in
  let d = Nx.mul (half b sc_end) (int8 (bytes b qh_end sc_end)) in
  (Nx.reshape (Array.append g [| qk_k / q6_k_sub; q6_k_sub |]) q, d)

let q6_k_values blocks =
  let b = split ~bytes:q6_k_bytes blocks in
  let g = groups b in
  let q, d = q6_k_parts b in
  rows g (Nx.mul (per g (qk_k / q6_k_sub) d) (Nx.cast Nx.float32 q))

(* IQ4_NL: a float16 scale [d] and 32 4-bit codes [c], each value [d * v.(c)]
   for [v] the 16 values of kvalues_iq4nl. Byte [j] of the 16 holds value [j]'s
   code in its low nibble and value [j + 16]'s in its high one, so the bytes'
   nibbles are the block's codes with their last two axes swapped. Each element
   selects its code's value, so each device decodes the codes it holds. [d] has
   at most 11 significant bits and a value 7, so a product is exact at
   float32. *)
let iq4_nl_values blocks =
  let b = split ~bytes:iq4_nl_bytes blocks in
  let g = groups b in
  let nibbles = Nx.bitcast Nx.uint4 (bytes b half_bytes iq4_nl_bytes) in
  let codes = Nx.cast Nx.int8 (Nx.swapaxes (-1) (-2) nibbles) in
  let k = Nx.scalar_like codes in
  let rec value c acc =
    if c = Array.length kvalues_iq4nl then acc
    else value (c + 1) (Nx.where (Nx.equal_s codes c) (k kvalues_iq4nl.(c)) acc)
  in
  let v = Nx.cast Nx.float32 (value 1 (Nx.full_like codes kvalues_iq4nl.(0))) in
  rows g (Nx.mul (per g 1 (half b 0)) v)

(* [values w] is the weight [w] at float32. *)
let values = function
  | Mxfp4 { codes; scales } -> mxfp4_values codes scales
  | Mxfp4_blocks { blocks } -> mxfp4_blocks_values blocks
  | Q8_0 { blocks } -> q8_0_values blocks
  | Q4_K { blocks } -> q4_k_values blocks
  | Q6_K { blocks } -> q6_k_values blocks
  | Iq4_nl { blocks } -> iq4_nl_values blocks
  | Float { values } -> Nx.cast Nx.float32 values

(* Composites *)

(* The parts of [w], its arguments. *)
let parts = function
  | Mxfp4 { codes; scales } -> [ Nx.P codes; P scales ]
  | Mxfp4_blocks { blocks }
  | Q8_0 { blocks }
  | Q4_K { blocks }
  | Q6_K { blocks }
  | Iq4_nl { blocks } ->
      [ P blocks ]
  | Float { values } -> [ P values ]

(* [f ()], the body of [by] over the weight [w], whose parts are named [w]
   and placed by {!place}, and [args]: a refusal inside names the argument
   its operand derives from, as a cut along [k] that splits a block where
   the decoding or the product reads it whole. *)
let composite ~by w args f =
  Nx.composite ~by (Parts ("w", "Nx_quant.place", parts w) :: args) f

(* Products *)

let dequant dt w =
  let by = "Nx_quant.dequant" in
  composite ~by w [] (fun () -> Nx.cast dt (values w))

(* Batch axes, aligned on the right and broadcast as Nx.matmul's. *)
let broadcast fn a b =
  let la = Array.length a and lb = Array.length b in
  let l = max la lb in
  for i = 0 to l - 1 do
    let da = if i < l - la then 1 else a.(i - l + la) in
    let db = if i < l - lb then 1 else b.(i - l + lb) in
    if not (da = db || da = 1 || db = 1) then
      invalid_arg
        (strf "%s: batch axes %s and %s do not broadcast" fn (pp_shape a)
           (pp_shape b))
  done

(* [check_input ws xs] checks the shapes of a product of the weight [ws] and the
   input [xs]. *)
let check_input ws xs =
  let fn = "Nx_quant.apply" in
  let wr = Array.length ws and xr = Array.length xs in
  let k = ws.(wr - 1) in
  if xr = 0 then invalid_arg (strf "%s: x must have at least one axis" fn);
  if xs.(xr - 1) <> k then
    invalid_arg
      (strf "%s: x's last axis is %d, the weight's inputs are %d" fn
         xs.(xr - 1)
         k);
  broadcast fn
    (if xr = 1 then [||] else Array.sub xs 0 (xr - 2))
    (Array.sub ws 0 (wr - 2))

(* [init_to ~by shape i] is a product's init [i] broadcast to the result's
   [shape], as Nx.contract broadcasts its own. *)
let init_to ~by shape i =
  let s = Nx.shape i in
  match Nx.broadcast_shapes [ s; shape ] with
  | r when r = shape -> Nx.broadcast_to shape i
  | _ | (exception Invalid_argument _) ->
      invalid_arg
        (strf "%s: ~init is %s, which does not broadcast to the result's %s" by
           (pp_shape s) (pp_shape shape))

(* Whether a product with [x] sums at float64, as a float64 [x]'s does. Any
   other sums at float32, which holds every value of a format exactly. *)
let wide (type b d) (x : (float, b, d) Nx.t) =
  match Nx.dtype x with Nx.Dtype.Float64 -> true | _ -> false

(* The accumulator of a product with [x], and whether an accumulator is
   float64. *)
let acc_of x : Nx.Dtype.any = if wide x then Any Nx.float64 else Any Nx.float32

let wide_acc (Nx.Dtype.Any acc) =
  match acc with Nx.Dtype.Float64 -> true | _ -> false

(* A weight as a contraction's operand: its elements, of [[| …; n |]] then
   [inner] once reshaped, [k] as one axis or as its blocks and their values
   where a block's scale lies between its values, and, where they enter
   scaled, their blocks' scales, of [[| …; n |]] then [blocks]. *)
type 'd stored =
  | Stored : {
      elements : ('v, 's, 'd) Nx.t;
      inner : int list;
      scales : 'd Nx.Prim.scale option;
      blocks : int list;
    }
      -> 'd stored

(* [stored ~wide ws w] is [w], of shape [ws], as the operand of a product summed
   at float64 where [wide], else at float32. MXFP4 summed at float32 is its
   codes as float4 values and its scales as their groups' exponents, and Q8_0
   its quants as int8 and its float16 scales as values, both read where they
   lie; Q6_K is its quants, unpacked and less 32, as int8 and its sub-blocks'
   scales as values. Each element times its scale is the value [dequant] gives,
   exact in the sum. A float weight is its values as stored, read where they
   lie, exact in the sum. Any other weight is its values at float32: Q4_K's each
   formed once as [dequant] forms it ({!centred} sums bfloat16 and float16 rows
   that share a matrix), and an MXFP4 value past float32's range, which
   [dequant] makes infinite, would be finite at float64. *)
let stored ~wide ws w =
  let k = ws.(Array.length ws - 1) in
  match w with
  | Mxfp4 { codes; scales } when not wide ->
      let elements = Nx.bitcast Nx.float4_e2m1fn codes in
      Stored
        {
          elements;
          inner = [ k ];
          scales = Some (Exponent scales);
          blocks = [ k / mxfp4_group ];
        }
  | Q8_0 { blocks } ->
      let b = split ~bytes:q8_0_bytes blocks and nb = k / qk8_0 in
      let elements = Nx.bitcast Nx.int8 (bytes b half_bytes q8_0_bytes) in
      let d = Nx.bitcast Nx.float16 (bytes b 0 half_bytes) in
      Stored
        {
          elements;
          inner = [ nb; qk8_0 ];
          scales = Some (Value d);
          blocks = [ nb; 1 ];
        }
  | Q6_K { blocks } ->
      let b = split ~bytes:q6_k_bytes blocks in
      let g = groups b in
      let q, d = q6_k_parts b in
      Stored
        {
          elements = rows g q;
          inner = [ k ];
          scales = Some (Value (rows g d));
          blocks = [ k / q6_k_sub ];
        }
  | Q4_K { blocks } when not wide ->
      (* Its values over the axes of its quants: [k] as blocks, pairs of
         sub-blocks, the two of a pair and their values. A compiler that fuses a
         value's arithmetic into the sum then reads the quants where they lie.
         With [k] merged into one axis it stores each sub-block's scale and
         offset first. *)
      let elements = q4_k_elements (split ~bytes:q4_k_bytes blocks) in
      let inner = [ k / qk_k; 4; 2; 32 ] in
      Stored { elements; inner; scales = None; blocks = [] }
  | Float { values } ->
      Stored { elements = values; inner = [ k ]; scales = None; blocks = [] }
  | Mxfp4 _ | Mxfp4_blocks _ | Q4_K _ | Iq4_nl _ ->
      Stored { elements = values w; inner = [ k ]; scales = None; blocks = [] }

(* The position of axis [i] among the axes [ax]. *)
let index ax i = Option.get (List.find_index (Int.equal i) ax)

(* [y]'s axes, named in the order [from], in the order [into]. *)
let reorder ~from ~into y =
  if from = into then y else Nx.transpose ~axes:(List.map (index from) into) y

(* [summed … a ~drop ~lead s] is the contraction of [a] with a weight stored as
   [s], less its leading axes [drop], each of one index, its [lead] leading axes
   left then [n], then [s]'s [inner] for its elements and its [blocks] for its
   scales: the axes [contracting] pairs are summed, [batch] pairs axes of [a]
   with the weight's leading axes, and each element enters the sum as its
   value. *)
let summed ~by ~sum ~acc ~out ?init ?segments ~batch ~contracting a ~drop ~lead
    (Stored { elements; inner; scales; blocks }) =
  let operand last t =
    let t = if drop = [] then t else Nx.squeeze ~axes:drop t in
    regrouped (lead + 1) last t
  in
  let b = operand inner elements in
  let b_scale : _ Nx.Prim.scale option =
    match scales with
    | Some (Exponent e) -> Some (Exponent (operand blocks e))
    | Some (Value v) -> Some (Value (operand blocks v))
    | None -> None
  in
  Nx.Prim.eval ~by
    (Contract
       {
         batch;
         contracting;
         acc;
         out;
         a;
         b;
         init;
         a_scale = None;
         b_scale;
         segments;
         sum;
       })

(* [scaled ~by ~acc ~out x ws s] is the product of the input [x], whose shape is
   [[| …; m; k |]] or [[| k |]], with a weight stored as [s], whose shape [ws]
   is [[| …; n; k |]], in one contraction of [x]'s [k] with the elements'
   [inner] axes, each element of the weight entering the sum as its value,
   summed in [acc] and rounded once to [out]. Its axes are planned as
   [Nx.matmul] plans them: a leading axis is a batch axis where both operands
   hold the result's extent, else a free axis of the operand that holds it, from
   which a unit axis of the other drops. It sums in the order, and gives the
   bits, of [x] by the decoded weight transposed: nx.cpu numbers the products of
   several contracted axes as of one. *)
let scaled ?(sum = false) ?init ~by ~acc ~out x ws (Stored { inner; _ } as s) =
  let xs = Nx.shape x in
  let wr = Array.length ws and xr = Array.length xs in
  let p = List.length inner in
  let n = ws.(wr - 2) in
  let lead_w = Array.sub ws 0 (wr - 2) in
  let lead_x = if xr <= 2 then [||] else Array.sub xs 0 (xr - 2) in
  let lead = Nx.broadcast_shapes [ lead_x; lead_w ] in
  let l = Array.length lead in
  let holds s i =
    let j = i - (l - Array.length s) in
    j >= 0 && s.(j) = lead.(i)
  in
  let leads p = List.filter p (List.init l Fun.id) in
  let x_lead = leads (holds lead_x) in
  let w_lead = leads (fun i -> holds lead_w i || not (holds lead_x i)) in
  let both = List.filter (fun i -> List.mem i w_lead) x_lead in
  let only ax = List.filter (fun i -> not (List.mem i both)) ax in
  (* The leading axes of shape [s] that [ax] does not hold, of one index. *)
  let dropped s ax =
    let off = l - Array.length s in
    List.filter
      (fun j -> not (List.mem (j + off) ax))
      (List.init (Array.length s) Fun.id)
  in
  let m = if xr = 1 then [] else [ xs.(xr - 2) ] in
  let a =
    match dropped lead_x x_lead with
    | [] -> unmerged (List.tl inner) x
    | axes -> unmerged (List.tl inner) (Nx.squeeze ~axes x)
  in
  let batch =
    Iarray.of_list (List.map (fun i -> (index x_lead i, index w_lead i)) both)
  in
  (* The kernel's axes are the batch axes, x's free axes and row, then w's free
     axes and column, the result's the leading axes in order, the row and the
     column: the leading axes are named by their number, the row [l] and the
     column [l + 1]. *)
  let row = if xr = 1 then [] else [ l ] in
  let kernel = both @ only x_lead @ row @ only w_lead @ [ l + 1 ] in
  let result = List.init l Fun.id @ row @ [ l + 1 ] in
  let init =
    match init with
    | None -> None
    | Some i ->
        let shape = Array.concat [ lead; Array.of_list m; [| n |] ] in
        Some (reorder ~from:result ~into:kernel (init_to ~by shape i))
  in
  let ra = Nx.ndim a and rb = List.length w_lead + 1 + p in
  let contracting =
    Iarray.of_list (List.init p (fun i -> (ra - p + i, rb - p + i)))
  in
  let y =
    summed ~by ~sum ~acc ~out ?init ~batch ~contracting a
      ~drop:(dropped lead_w w_lead) ~lead:(List.length w_lead) s
  in
  reorder ~from:kernel ~into:result y

(* Whether a matrix of a weight of shape [ws] meets more than one row of an
   input of shape [xs], planned as {!scaled} plans their axes: [x]'s rows, times
   its leading extents that the weight does not hold. *)
let shared ws xs =
  let wr = Array.length ws and xr = Array.length xs in
  if xr = 1 then false
  else
    let lead_w = Array.sub ws 0 (wr - 2) and lead_x = Array.sub xs 0 (xr - 2) in
    let l = max (Array.length lead_w) (Array.length lead_x) in
    let at s i =
      let j = i - (l - Array.length s) in
      if j < 0 then 1 else s.(j)
    in
    let own i = if at lead_w i = at lead_x i then 1 else at lead_x i in
    List.fold_left ( * ) xs.(xr - 2) (List.init l own) > 1

(* Whether a product with [x] may sum a Q4_K weight's codes on a tensor core:
   [x] is bfloat16 or float16, whose products with int8 codes are exact at
   float32. A float32 [x] has no exact product with them on a core, so its rows
   keep the decoded values and [dequant]'s bits. *)
let narrow (type a b d) (x : (a, b, d) Nx.t) =
  match Nx.dtype x with
  | Nx.Dtype.Bfloat16 | Nx.Dtype.Float16 -> true
  | _ -> false

(* Whether a product sums at float32, where codes' products with 16-bit rows are
   exact, into a float, whose init casts to float32 as a value. *)
let at_float32 (type v s) (Nx.Dtype.Any acc) (out : (v, s) Nx.dtype) =
  Nx.Dtype.is Float out
  && match acc with Nx.Dtype.Float32 -> true | _ -> false

(* [centred ~by ~out x ws blocks] is the product of [x], [[| …; m; k |]] of
   bfloat16 or float16, by the Q4_K weight [blocks] of shape [ws] summed at
   float32, as two sums at float32, added and rounded once to [out]: [x] by each
   sub-block's quants less its centre, int8 codes under the sub-block's scale,
   which a device's tensor cores multiply, and [x]'s sums over each sub-block by
   its remainder, a contraction over the sub-blocks. [init] enters the first. *)
let centred ?sum ?init ~by ~out x ws blocks =
  let k = ws.(Array.length ws - 1) in
  let subs = k / q4_k_sub in
  let q, scale, low = q4_k_parts (split ~bytes:q4_k_bytes blocks) in
  (* Compiled, the centres are stored first, in a pass that reads every block:
     their test is more work than tolk computes again in a sum's tiles. *)
  let c, rest = q4_k_centred scale low in
  let codes =
    Stored
      {
        elements = Nx.sub (Nx.cast Nx.int8 q) c;
        inner = [ subs; q4_k_sub ];
        scales = Some (Value scale);
        blocks = [ subs; 1 ];
      }
  in
  let f32 t = Nx.cast Nx.float32 t in
  let acc = Nx.Dtype.Any Nx.float32 in
  let main =
    scaled ?sum ?init:(Option.map f32 init) ~by ~acc ~out:Nx.float32 x ws codes
  in
  let xs = Nx.shape x in
  let r = Array.length xs in
  let sums = Nx.sum ~axes:[ r ] (f32 (unmerged [ q4_k_sub ] x)) in
  let ws = Array.copy ws in
  ws.(Array.length ws - 1) <- subs;
  let rest =
    Stored { elements = rest; inner = [ subs ]; scales = None; blocks = [] }
  in
  let remainder = scaled ?sum ~by ~acc ~out:Nx.float32 sums ws rest in
  Nx.cast out (Nx.add main remainder)

(* [args] and, where there is one, the init: a product's arguments. *)
let with_init init args =
  match init with None -> args | Some i -> args @ [ Nx.Arg ("init", i) ]

(* Whether the call that made [created], by a creation over no traced value,
   computes now: only an interpretation that stages the call, as a compiler's,
   receives a creation, and its result is then traced. *)
let computes_now created = Option.is_none (Nx.Prim.owner created)

(* The product {!apply} computes, of [x], [[| …; m; k |]] or [[| k |]], by the
   weight [w] of shape [ws], summed in [acc] and rounded once to [out]: a matrix
   read computes it too, at its own accumulator and result dtype. Rows of
   bfloat16 or float16 that share a Q4_K matrix, summed at float32, sum centred
   where the call is staged, on a device's tensor cores once compiled; computed
   now, the decoded form ties with it on nx.cpu and allocates less. *)
let product ?sum ?init ~by ~acc ~out w ws x =
  match w with
  | Q4_K { blocks }
    when narrow x && at_float32 acc out
         && shared ws (Nx.shape x)
         && not (computes_now (Nx.zeros_at (Nx.beside x) Nx.int8 [| 0 |])) ->
      centred ?sum ?init ~by ~out x ws blocks
  | Mxfp4 _ | Mxfp4_blocks _ | Q8_0 _ | Q4_K _ | Q6_K _ | Iq4_nl _ | Float _ ->
      let wide = wide_acc acc in
      scaled ?sum ?init ~by ~acc ~out x ws (stored ~wide ws w)

let apply ?sum ?init w x =
  let ws = shape w in
  check_input ws (Nx.shape x);
  let by = "Nx_quant.apply" in
  composite ~by w
    (with_init init [ Arg ("x", x) ])
    (fun () -> product ?sum ?init ~by ~acc:(acc_of x) ~out:(Nx.dtype x) w ws x)

(* Quantising. Q8_0 as ggml's quantize_row_q8_0_ref stores a block of 32
   float32 values [v]: [d = amax / 127] for the block's greatest magnitude
   [amax], stored at float16, and quants [round (v * id)], halves away from
   zero, for [id = 1 / d] at float32, [0] where [d] is. A product that is
   not finite, where [id] is infinite or [v] or [d] is not finite, has the
   quant [0], the low byte x86's conversion gives it in ggml. Nx.max keeps
   a NaN, so a NaN makes its block's scale NaN. *)
let quantized x =
  let s = Nx.shape x in
  let r = Array.length s in
  if r < 2 || s.(r - 1) mod qk8_0 <> 0 then
    invalid_arg
      (strf
         "Nx_quant.quantize_q8_0: x must have shape [...; n; k] with k a \
          multiple of 32, got %s"
         (pp_shape s));
  let g = Array.copy s in
  g.(r - 1) <- s.(r - 1) / qk8_0;
  let v = Nx.reshape (Array.append g [| qk8_0 |]) (Nx.cast Nx.float32 x) in
  let d = Nx.div_s (Nx.max ~axes:[ -1 ] ~keepdims:true (Nx.abs v)) 127. in
  let id = Nx.where (Nx.equal_s d 0.) d (Nx.recip d) in
  let q = Nx.round (Nx.mul v id) in
  let q = Nx.where (Nx.isfinite q) q (Nx.scalar_like q 0.) in
  let q = Nx.bitcast Nx.uint8 (Nx.cast Nx.int8 q) in
  let d =
    Nx.reshape
      (Array.append g [| half_bytes |])
      (Nx.bitcast Nx.uint8 (Nx.cast Nx.float16 d))
  in
  let blocks = Nx.concatenate ~axis:(-1) [ d; q ] in
  Q8_0 { blocks = rows g blocks }

let quantize_q8_0 x =
  let by = "Nx_quant.quantize_q8_0" in
  Nx.composite ~by [ Arg ("x", x) ] (fun () -> quantized x)

(* A function of a weight's parts, whatever their dtype. *)
type 'd part_map = { f : 'v 's. ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t }

(* [map m w] is [w] with [m.f] of each part. *)
let map { f } = function
  | Mxfp4 { codes; scales } -> Mxfp4 { codes = f codes; scales = f scales }
  | Mxfp4_blocks { blocks } -> Mxfp4_blocks { blocks = f blocks }
  | Q8_0 { blocks } -> Q8_0 { blocks = f blocks }
  | Q4_K { blocks } -> Q4_K { blocks = f blocks }
  | Q6_K { blocks } -> Q6_K { blocks = f blocks }
  | Iq4_nl { blocks } -> Iq4_nl { blocks = f blocks }
  | Float { values } -> Float { values = f values }

let take ~axis p w =
  let r = Array.length (shape w) in
  let a = if axis < 0 then axis + r else axis in
  if a < 0 || a >= r then
    invalid_arg
      (strf "Nx_quant.take: axis %d out of bounds for a weight of %d axes" axis
         r);
  (* A float weight's block is one value, which a gather cuts nowhere. *)
  let one_value = match w with Float _ -> true | _ -> false in
  if a = r - 1 && not one_value then
    invalid_arg
      (strf
         "Nx_quant.take: axis %d is the weight's last axis, which a gather \
          would cut across blocks"
         axis);
  composite ~by:"Nx_quant.take" w
    [ Arg ("p", p) ]
    (fun () -> map { f = (fun t -> Nx.take ~axis:a p t) } w)

(* Experts *)

(* [check_experts ws ids xs] checks the shapes of the experts [ws], the ids
   [ids] and the input [xs] of an expert product. *)
let check_experts ws ids xs =
  let fn = "Nx_quant.apply_experts" in
  let wr = Array.length ws and l = Array.length ids in
  if wr <> 3 then
    invalid_arg
      (strf "%s: the weight must have shape [e; n; k], got %s" fn (pp_shape ws));
  if Array.length xs <> l + 1 then
    invalid_arg
      (strf "%s: x must have shape [...; k] with one axis per id's, got %s" fn
         (pp_shape xs));
  if xs.(l) <> ws.(2) then
    invalid_arg
      (strf "%s: x's last axis is %d, the weight's inputs are %d" fn xs.(l)
         ws.(2));
  Array.iteri
    (fun i d ->
      if d <> 1 && d <> ids.(i) then
        invalid_arg
          (strf "%s: x's leading axes %s do not broadcast to the ids' %s" fn
             (pp_shape (Array.sub xs 0 l))
             (pp_shape ids)))
    (Array.sub xs 0 l)

(* An expert product is one contraction whose rows are segmented by expert:
   each position's row of [x] multiplies the matrix of the weight its id
   names, an id out of range naming none, so that its row has no products,
   [+0]. The kernels group the rows. A weight split along [n], the result's
   free columns, is computed by each device for its columns over every row,
   in the whole's order. A weight cut along its experts is computed by each
   device for the rows of its own experts, [+0] in the others, and one cut
   along [k] by each device for every row over its window of [k]: the
   devices' sums close by partials, or stay the devices' terms with [sum].
   Positions cut across devices, with [x]'s rows, are computed by each device
   for its own. *)

(* Whether a part of [w] is cut along its first axis, a stack's experts: its
   placement is not that axis made whole. *)
let experts_cut w =
  let cut t =
    let p = Nx.placement t in
    let whole = Nx.Placement.(with_leading_axis (without_leading_axis p)) in
    not (Nx.Placement.equal p whole)
  in
  match w with
  | Mxfp4 { codes; scales } -> cut codes || cut scales
  | Mxfp4_blocks { blocks }
  | Q8_0 { blocks }
  | Q4_K { blocks }
  | Q6_K { blocks }
  | Iq4_nl { blocks } ->
      cut blocks
  | Float { values } -> cut values

(* Whether [t] lies whole on each of its devices. *)
let whole t =
  let s = Nx.shape t in
  Array.for_all
    (fun (_, (w : Nx_array.Move.range array)) ->
      Array.for_all2 (fun (r : Nx_array.Move.range) d -> r.count = d) w s)
    (Nx.Prim.pieces (Nx.placement t) s)

(* Whether {!experts} gathers the matrices its ids name before the product,
   where {!stored} computes each element of [w] from its bytes: [w]'s values
   decoded at float32, or a Q4_K stack's elements where [now ()] says the call
   computes now: no interpretation receives its operations over no traced value,
   and the whole stack's elements would be formed at each call. Traced, a
   product of fewer rows than experts forms each element of the whole stack as
   it sums it, in one kernel on sm_89, where the gathered form takes eight and
   three times as long. *)
let gathers ~wide ~now w =
  match w with
  | Mxfp4 _ -> wide
  | Q8_0 _ | Q6_K _ | Float _ -> false
  | Q4_K _ -> wide || now ()
  | Mxfp4_blocks _ | Iq4_nl _ -> true

(* [positions lead t] is [t], [[| lead…; n |]], as [[| p; n |]], [p] the
   positions of [lead]; [unpositioned lead t] is its inverse. *)
let positions lead t =
  match Array.length lead with
  | 0 -> Nx.unsqueeze ~axes:[ 0 ] t
  | l -> Nx.flatten ~end_dim:(l - 1) t

let unpositioned lead t =
  match Array.to_list lead with
  | [] -> Nx.squeeze ~axes:[ 0 ] t
  | _ :: rest -> split_by split_first rest t

(* The weight enters as {!apply} reads it ({!stored}), the experts the groups
   of the rows segmented by [ids]. One {!stored} decodes at float32 first
   holds, for fewer positions [p] than experts, the matrix each position's id
   names, [p] of them, position [i] its own group, so that a decode step
   decodes the experts it reads alone, where the ids lie whole on each
   device; cut along its experts, every device decodes its own. A segmented
   contraction's association does not depend on its ids
   (Nx_kernel.S.contract), so a row's bits depend on the shapes, its row and
   its expert. *)
let experts ~by ~sum ~acc ~out ?init ~ids w x =
  let wide = wide_acc acc in
  let lead = Nx.shape ids in
  let p = Array.fold_left ( * ) 1 lead in
  let ids = Nx.flatten ids in
  let e = (shape w).(0) in
  let w, ids =
    if not (0 < p && p < e && whole ids && not (experts_cut w)) then (w, ids)
    else
      (* The positions of the rows' own groups: a creation over no traced value,
         untraced unless an interpretation stages the call. *)
      let own = lazy (Nx.arange_at (Nx.beside ids) Nx.int64 0 p 1) in
      let now () = computes_now (Lazy.force own) in
      if not (gathers ~wide ~now w) then (w, ids)
      else
        let inside =
          Nx.logical_and
            (Nx.greater_equal_s ids 0L)
            (Nx.less_s ids (Int64.of_int e))
        in
        let at = Nx.where inside ids (Nx.zeros_like ids) in
        let own = Lazy.force own in
        (take ~axis:0 at w, Nx.where inside own (Nx.full_like ids (-1L)))
  in
  let ws = shape w in
  let (Stored { inner; _ } as s) = stored ~wide ws w in
  let n = ws.(1) in
  let a = unmerged (List.tl inner) (Nx.position_rows lead x) in
  let init =
    match init with
    | None -> None
    | Some i ->
        Some (positions lead (init_to ~by (Array.append lead [| n |]) i))
  in
  let q = List.length inner in
  let contracting = Iarray.of_list (List.init q (fun i -> (1 + i, 2 + i))) in
  let y =
    summed ~by ~sum ~acc ~out ?init
      ~segments:(Rows { ids; a_axis = 0; b_axis = 0 })
      ~batch:(Iarray.of_list []) ~contracting a ~drop:[] ~lead:1 s
  in
  unpositioned lead y

let experts_by = "Nx_quant.apply_experts"

let apply_experts ?(sum = false) ?init ~ids w x =
  check_experts (shape w) (Nx.shape ids) (Nx.shape x);
  composite ~by:experts_by w
    (with_init init [ Arg ("ids", ids); Arg ("x", x) ])
    (fun () ->
      let acc = acc_of x and out = Nx.dtype x in
      experts ~by:experts_by ~sum ~acc ~out ?init ~ids w x)

(* Structure *)

let walk c w =
  let open Nx.Ptree.Walk in
  let fn = "Nx_quant.walk" in
  let blocks format bytes v =
    let blocks = field c "blocks" tensor v in
    check_blocks fn format bytes blocks;
    blocks
  in
  match w with
  | Mxfp4 { codes; scales } ->
      case c "mxfp4";
      let codes = field c "codes" tensor codes in
      let scales = field c "scales" tensor scales in
      check_mxfp4 fn codes scales;
      Mxfp4 { codes; scales }
  | Mxfp4_blocks { blocks = b } ->
      case c "mxfp4_blocks";
      Mxfp4_blocks { blocks = blocks "MXFP4" mxfp4_block_bytes b }
  | Q8_0 { blocks = b } ->
      case c "q8_0";
      Q8_0 { blocks = blocks "Q8_0" q8_0_bytes b }
  | Q4_K { blocks = b } ->
      case c "q4_k";
      Q4_K { blocks = blocks "Q4_K" q4_k_bytes b }
  | Q6_K { blocks = b } ->
      case c "q6_k";
      Q6_K { blocks = blocks "Q6_K" q6_k_bytes b }
  | Iq4_nl { blocks = b } ->
      case c "iq4_nl";
      Iq4_nl { blocks = blocks "IQ4_NL" iq4_nl_bytes b }
  | Float { values } ->
      case c "float";
      let values = field c "values" tensor values in
      check_float fn values;
      Float { values }

let place p w = Nx.Ptree.place_fixed walk p w

(* Matrices

   A weight as a float value of nx: a value of a representation
   ({!Nx.Prim.represent}) that keeps the weight and no element. The
   representation answers the operations nx's functions send for a product over
   the inputs' axis, a lookup of rows, the exchange of the last two axes and a
   join of matrices, each from the weights' parts, and refuses every other. *)

type ('v, 's, 'd) Nx.Prim.payload +=
  | Matrix : 'd t -> (float, 'b, 'd) Nx.Prim.payload
  | Exchanged : 'd t -> (float, 'b, 'd) Nx.Prim.payload
    (* The weight's matrices with their last two axes exchanged. *)
  | Moved : ('v, 's, 'd) Nx.Prim.payload
(* A value that only carries a movement's form. *)

(* What a value stands for: a weight, read as it is or with its last two axes
   exchanged, or its own elements. *)
type ('v, 's, 'd) read =
  | Elements : ('v, 's, 'd) read
  | Packed : { w : 'd t; exchanged : bool } -> (float, 's, 'd) read

let read (type v s d) (x : (v, s, d) Nx.t) : (v, s, d) read =
  match Nx.Prim.owner x with
  | None -> Elements
  | Some o -> (
      match Nx.Prim.payload o x with
      | Some (Matrix w) -> Packed { w; exchanged = false }
      | Some (Exchanged w) -> Packed { w; exchanged = true }
      | Some _ | None -> Elements)

(* A format's name in a refusal: a block format's, then a float weight's by its
   dtype, in [format]'s order. *)
let format_names =
  [|
    "MXFP4";
    "Q8_0";
    "Q4_K";
    "Q6_K";
    "IQ4_NL";
    Nx.Dtype.name Nx.float32;
    Nx.Dtype.name Nx.float16;
    Nx.Dtype.name Nx.bfloat16;
    Nx.Dtype.name Nx.float8_e4m3fn;
    Nx.Dtype.name Nx.float8_e5m2;
    Nx.Dtype.name Nx.float4_e2m1fn;
  |]

(* The block formats, whose names come first. *)
let block_formats = 5

let format = function
  | Mxfp4 _ | Mxfp4_blocks _ -> 0
  | Q8_0 _ -> 1
  | Q4_K _ -> 2
  | Q6_K _ -> 3
  | Iq4_nl _ -> 4
  | Float { values } -> (
      match Nx.dtype values with
      | Float32 -> 5
      | Float16 -> 6
      | Bfloat16 -> 7
      | Float8_e4m3fn -> 8
      | Float8_e5m2 -> 9
      | Float4_e2m1fn -> 10
      | Float64 -> assert false (* [check_float] refuses it. *))

(* The placement of [w]'s first part, the matrix's. *)
let part_placement = function
  | Mxfp4 { codes; _ } -> Nx.placement codes
  | Mxfp4_blocks { blocks }
  | Q8_0 { blocks }
  | Q4_K { blocks }
  | Q6_K { blocks }
  | Iq4_nl { blocks } ->
      Nx.placement blocks
  | Float { values } -> Nx.placement values

(* The weight's axis that axis [i] of its matrix of [r] axes reads. *)
let weight_axis ~exchanged r i =
  if not exchanged then i
  else if i = r - 1 then r - 2
  else if i = r - 2 then r - 1
  else i

(* A pair of nx's contraction, the matrix's axis first where [first], as [x]'s
   axis then the weight's. *)
let paired ~first ~exchanged r (i, j) =
  if first then (j, weight_axis ~exchanged r i)
  else (i, weight_axis ~exchanged r j)

(* An axis of a read's product: [x]'s axis [i], the weight's leading axis [j],
   its outputs, or a unit row. *)
type axis = X of int | W of int | N | Unit

(* [y]'s axes, named in the order [from], in the order [into]. *)
let arranged ~from ~into y =
  let at a = Option.get (List.find_index (( = ) a) from) in
  if from = into then y else Nx.transpose ~axes:(List.map at into) y

(* [t] with [count] unit axes after its own. *)
let with_units count t =
  if count = 0 then t
  else Nx.reshape (Array.append (Nx.shape t) (Array.make count 1)) t

(* nx's contraction of [x] with a matrix of [w], the matrix first where [first],
   as {!product} computes it: [None] unless its one summed pair holds the
   matrix's inputs. [x] is laid out as {!apply} reads it: its free axes but the
   last, a paired axis or a unit one for each of the weight's leading axes, the
   rows, its last free axis or a unit one, then its summed axis. A pair that
   holds the matrix's outputs reads each output with its own rows: the outputs
   become a leading axis of matrices of one output. The product's axes are then
   arranged as nx's contraction gives them, the pairs', then [x]'s free axes and
   the weight's, or the weight's then [x]'s where the matrix is first, and its
   unit axes dropped; [init] is arranged the other way. *)
let read_product (type v s a b d) ~by ~sum ~acc ~(out : (v, s) Nx.dtype)
    ~(init : (v, s, d) Nx.t option) ~batch ~contracting ~first
    (x : (a, b, d) Nx.t) ~exchanged (w : d t) : (v, s, d) Nx.t option =
  let r = Array.length (shape w) in
  let pair = paired ~first ~exchanged r in
  match List.map pair (Iarray.to_list contracting) with
  | [ (ix, iw) ] when iw = r - 1 ->
      let pairs = List.map pair (Iarray.to_list batch) in
      let one = List.exists (fun (_, j) -> j = r - 2) pairs in
      let w =
        if one then map { f = (fun t -> Nx.unsqueeze ~axes:[ r - 1 ] t) } w
        else w
      in
      let ws = shape w in
      let lw = Array.length ws - 2 in
      let xs = Nx.shape x in
      let xr = Array.length xs in
      let free =
        List.filter
          (fun i -> i <> ix && not (List.mem_assoc i pairs))
          (List.init xr Fun.id)
      in
      let paired_with j =
        List.find_map (fun (a, b) -> if b = j then Some a else None) pairs
      in
      let lead =
        List.init lw (fun j ->
            match paired_with j with Some a -> X a | None -> W j)
      in
      let extra, row =
        match List.rev free with
        | [] -> ([], if lw = 0 then [] else [ Unit ])
        | last :: rest -> (List.rev_map (fun i -> X i) rest, [ X last ])
      in
      let input = extra @ lead @ row @ [ X ix ] in
      let order =
        List.filter_map (function X i -> Some i | _ -> None) input
      in
      let x =
        if order = List.init xr Fun.id then x else Nx.transpose ~axes:order x
      in
      let extent = function X i -> xs.(i) | W _ | N | Unit -> 1 in
      let shape = Array.of_list (List.map extent input) in
      let x = if shape = Nx.shape x then x else Nx.reshape shape x in
      let result = extra @ lead @ row @ [ N ] in
      let w_free =
        List.filter_map
          (fun j -> if Option.is_none (paired_with j) then Some (W j) else None)
          (List.init lw Fun.id)
      in
      let w_free = if one then w_free else w_free @ [ N ] in
      let x_free = List.map (fun i -> X i) free in
      let units =
        (if row = [ Unit ] then [ Unit ] else []) @ if one then [ N ] else []
      in
      let target =
        List.map (fun (a, _) -> X a) pairs
        @ (if first then w_free @ x_free else x_free @ w_free)
        @ units
      in
      let units = List.length units in
      let init =
        Option.map
          (fun i -> arranged ~from:target ~into:result (with_units units i))
          init
      in
      let y =
        arranged ~from:result ~into:target
          (product ~sum ?init ~by ~acc ~out w ws x)
      in
      let s = Nx.shape y in
      if units = 0 then Some y
      else Some (Nx.reshape (Array.sub s 0 (Array.length s - units)) y)
  | _ -> None

(* Whether the positions [idx] are constant along [axis]: a view that repeats
   one element along it, as {!Nx.take} broadcasts its positions across the axes
   it does not gather along. Copied, the same positions are not. *)
let constant (idx : 'd Nx.int64_t) axis =
  let still (l : Nx_array.Layout.t) =
    Iarray.get (Nx_array.Layout.shape l) axis <= 1
    || Iarray.get (Nx_array.Layout.strides l) axis = 0
  in
  match Nx.Prim.owner idx with
  | Some _ -> still (Nx.Prim.form idx).layout
  | None -> Iarray.for_all still (Nx.Repr.layouts idx)

(* The positions [idx], constant along their last axis, for a gather from
   [part], whose last axis counts bytes. *)
let byte_positions idx part =
  let s = Array.copy (Nx.shape idx) in
  let last = Array.length s - 1 in
  let bytes = Nx.dim (-1) part in
  if s.(last) = bytes then idx
  else begin
    let one = Nx.slice (List.init last (fun _ -> Nx.A) @ [ Nx.R (0, 1) ]) idx in
    s.(last) <- bytes;
    Nx.broadcast_to s one
  end

(* nx's gather from a matrix of [w] along [axis] at the positions [idx], at
   [dt]: [None] unless it gathers whole rows of inputs, along another axis at
   positions constant along the inputs'. Each part is gathered at the positions,
   as {!take} gathers it, and the rows are then decoded. An exchanged matrix is
   gathered with its inputs' axis last and exchanged back. A float weight's
   block is one value, so any positions gather its values along any axis. *)
let gathered (type b d) ~by ~exchanged axis (idx : d Nx.int64_t)
    (dt : (float, b) Nx.dtype) (w : d t) : (float, b, d) Nx.t option =
  match w with
  | Float { values } ->
      let x = if exchanged then Nx.matrix_transpose values else values in
      Some (Nx.cast dt (Nx.Prim.eval ~by (Gather { axis; idx; x })))
  | Mxfp4 _ | Mxfp4_blocks _ | Q8_0 _ | Q4_K _ | Q6_K _ | Iq4_nl _ ->
      let r = Array.length (shape w) and ri = Nx.ndim idx in
      let inputs =
        if not exchanged then ri - 1 else if axis = r - 1 then r - 2 else ri - 2
      in
      let axis = weight_axis ~exchanged r axis in
      if axis = r - 1 || not (constant idx inputs) then None
      else
        let idx = if exchanged then Nx.moveaxis inputs (-1) idx else idx in
        let part t =
          Nx.Prim.eval ~by (Gather { axis; idx = byte_positions idx t; x = t })
        in
        let y = Nx.cast dt (values (map { f = part } w)) in
        Some (if exchanged then Nx.moveaxis (-1) inputs y else y)

(* Whether [p] exchanges the last two of [r] axes and keeps the others. *)
let exchanges r p =
  let at i = if i = r - 2 then r - 1 else if i = r - 1 then r - 2 else i in
  r >= 2
  && Iarray.length p = r
  && List.for_all (fun i -> Iarray.get p i = at i) (List.init r Fun.id)

(* Whether [w] and [w'] are of one format, float weights of one dtype. *)
let same_format (type d) (w : d t) (w' : d t) =
  match (w, w') with
  | Mxfp4 _, Mxfp4 _
  | Mxfp4_blocks _, Mxfp4_blocks _
  | Q8_0 _, Q8_0 _
  | Q4_K _, Q4_K _
  | Q6_K _, Q6_K _
  | Iq4_nl _, Iq4_nl _ ->
      true
  | Float { values }, Float { values = v } ->
      Nx.Dtype.equal (Nx.dtype values) (Nx.dtype v)
  | _ -> false

(* [join ~axis w ws] is [w] then [ws], all of [w]'s format, joined along [axis]:
   each part joined along it. Each part holds whole blocks along the inputs, its
   last axis counting them, so parts joined along the last axis hold each row's
   blocks in order. *)
let join ~axis w ws =
  let cat part = Nx.concatenate ~axis (List.map part (w :: ws)) in
  let blocks = function
    | Mxfp4_blocks { blocks }
    | Q8_0 { blocks }
    | Q4_K { blocks }
    | Q6_K { blocks }
    | Iq4_nl { blocks } ->
        blocks
    | Mxfp4 _ | Float _ -> assert false
  in
  match w with
  | Mxfp4 _ ->
      let codes = function Mxfp4 { codes; _ } -> codes | _ -> assert false in
      let scales = function
        | Mxfp4 { scales; _ } -> scales
        | _ -> assert false
      in
      Mxfp4 { codes = cat codes; scales = cat scales }
  | Mxfp4_blocks _ -> Mxfp4_blocks { blocks = cat blocks }
  | Q8_0 _ -> Q8_0 { blocks = cat blocks }
  | Q4_K _ -> Q4_K { blocks = cat blocks }
  | Q6_K _ -> Q6_K { blocks = cat blocks }
  | Iq4_nl _ -> Iq4_nl { blocks = cat blocks }
  | Float { values } ->
      let like (type b) (values : (float, b, _) Nx.t) w : (float, b, _) Nx.t =
        match w with
        | Float { values = v } -> (
            match Nx.Dtype.equal_witness (Nx.dtype values) (Nx.dtype v) with
            | Some Equal -> v
            | None -> assert false)
        | _ -> assert false
      in
      Float { values = cat (like values) }

(* The axis along which the regions of [pieces] tile [shape] in order, each
   whole along every other axis, if there is one. *)
let tiled shape pieces =
  let r = Iarray.length shape in
  let tiles a =
    let rec go at = function
      | [] -> at = Iarray.get shape a
      | ((region : Nx_array.Move.range iarray), _) :: rest ->
          let fits i =
            let { Nx_array.Move.start; count; step } = Iarray.get region i in
            step = 1
            &&
            if i = a then start = at
            else start = 0 && count = Iarray.get shape i
          in
          List.for_all fits (List.init r Fun.id)
          && go (at + (Iarray.get region a).count) rest
    in
    go 0 pieces
  in
  List.find_opt tiles (List.init r Fun.id)

(* Whether [w'] holds [w]'s parts themselves. *)
let unchanged (type d) (w : d t) (w' : d t) =
  match (w, w') with
  | Mxfp4 { codes; scales }, Mxfp4 { codes = c; scales = s } ->
      codes == c && scales == s
  | Mxfp4_blocks { blocks }, Mxfp4_blocks { blocks = b }
  | Q8_0 { blocks }, Q8_0 { blocks = b }
  | Q4_K { blocks }, Q4_K { blocks = b }
  | Q6_K { blocks }, Q6_K { blocks = b }
  | Iq4_nl { blocks }, Iq4_nl { blocks = b } ->
      blocks == b
  | Float { values }, Float { values = v } -> (
      match Nx.Dtype.equal_witness (Nx.dtype values) (Nx.dtype v) with
      | Some Equal -> values == v
      | None -> false)
  | _ -> false

type representations = {
  stored : Nx.Prim.interpretation;
  exchanged : Nx.Prim.interpretation;
      (* Its walk refuses: no structure walks an exchanged matrix. *)
}

let rec representations =
  lazy
    (Array.mapi
       (fun i format ->
         (* A float weight's block is one value, which any gather reads. *)
         let take =
           if i < block_formats then "Nx.take along another axis" else "Nx.take"
         in
         let refusal =
           strf
             "a packed matrix (%s) is read by products over its inputs, %s and \
              Nx.concatenate with matrices of its format; decode it with \
              Nx_quant.dequant"
             format take
         in
         let name = "Nx_quant.matrix"
         and walk : Nx.Prim.walker = { walk = rewalk }
         and refusing : Nx.Prim.walker = { walk = refused } in
         {
           stored = Nx.Prim.represent ~name ~refusal ~walk { answer };
           exchanged =
             Nx.Prim.represent ~name ~refusal ~walk:refusing { answer };
         })
       format_names)

and stamp : type b d.
    (float, b, d) Nx.Prim.form -> exchanged:bool -> d t -> (float, b, d) Nx.t =
 fun form ~exchanged w ->
  let r = (Lazy.force representations).(format w) in
  if exchanged then Nx.Prim.traced r.exchanged form (Exchanged w)
  else Nx.Prim.traced r.stored form (Matrix w)

and matrix : type b d. (float, b) Nx.dtype -> d t -> (float, b, d) Nx.t =
 fun dt w ->
  let layout = Nx_array.Layout.contiguous (Iarray.of_array (shape w)) in
  let placement = part_placement w in
  stamp { dtype = dt; layout; placement } ~exchanged:false w

and rewalk : type v s w r a b d e.
    by:string ->
    (a, b, d, e) Nx.Ptree.Walk.cursor ->
    (w, r) Nx.dtype ->
    (v, s, d) Nx.t ->
    (w, r, e) Nx.t =
 fun ~by c dt x ->
  (* [x]'s payload as [x] holds it, so that a walk at each call reads it without
     allocating. *)
  let held =
    match Nx.Prim.owner x with Some o -> Nx.Prim.payload o x | None -> None
  in
  match (held, Nx.Dtype.kind dt) with
  | Some (Matrix w), Float -> (
      let w' = walk c w in
      (* [x] itself where the walk returned each part and keeps the dtype: a
         fold or a flatten rebuilds nothing. *)
      match
        ( Nx.Dtype.equal_witness (Nx.dtype x) dt,
          Nx.Placement.same (Nx.placement x) (part_placement w') )
      with
      | Some Equal, Some Equal when unchanged w w' -> x
      | _ -> matrix dt w')
  | Some (Matrix _), (Complex | Signed | Unsigned | Boolean) ->
      invalid_arg
        (strf "%s: a packed matrix is read at a float dtype, got %s" by
           (Nx.Dtype.name dt))
  | (Some _ | None), _ ->
      invalid_arg "Nx_quant.matrix: the value is not a packed matrix"

(* The exchange's walk: every structure refuses it under [by] and its path. *)
and refused : type v s w r a b d e.
    by:string ->
    (a, b, d, e) Nx.Ptree.Walk.cursor ->
    (w, r) Nx.dtype ->
    (v, s, d) Nx.t ->
    (w, r, e) Nx.t =
 fun ~by c _ x ->
  let p = Nx.Ptree.Walk.path c in
  let by =
    if Nx.Ptree.Path.equal p Nx.Ptree.Path.root then by
    else by ^ ": " ^ Nx.Ptree.Path.to_string p
  in
  match Nx.Prim.refusal ~by x with
  | Some m -> invalid_arg m
  | None -> invalid_arg "Nx_quant.matrix: the value is not a packed matrix"

(* Refuses [x] under [by] where every operation refuses it, as the operation
   [by] would: the calls that answer it would refuse it under their own
   names. *)
and admit : type v s d. by:string -> (v, s, d) Nx.t -> unit =
 fun ~by x ->
  match Nx.Prim.refusal ~by x with Some m -> invalid_arg m | None -> ()

(* Refuses [w]'s parts under [by] where one has ended, as by its donation: the
   calls that decode it would refuse it under their own names. *)
and alive : type d. by:string -> d t -> unit =
 fun ~by w ->
  match w with
  | Mxfp4 { codes; scales } ->
      admit ~by codes;
      admit ~by scales
  | Mxfp4_blocks { blocks }
  | Q8_0 { blocks }
  | Q4_K { blocks }
  | Q6_K { blocks }
  | Iq4_nl { blocks } ->
      admit ~by blocks
  | Float { values } -> admit ~by values

(* nx's assembly of [pieces] into [shape], at [dt]: [None] unless the pieces
   tile one axis and each is a matrix, which then join. A matrix whose last two
   axes are exchanged, or of another format than the first, raises. *)
and joined : type v s d.
    by:string ->
    (v, s) Nx.dtype ->
    int iarray ->
    (Nx_array.Move.range iarray * (v, s, d) Nx.t) list ->
    (v, s, d) Nx.t option =
 fun ~by dt shape pieces ->
  let name = function
    | Mxfp4 _ -> "MXFP4 with its scales apart"
    | w -> format_names.(format w)
  in
  let exchanged w =
    invalid_arg
      (strf
         "%s: a packed matrix (%s) joins before its last two axes are \
          exchanged; join the matrices, then exchange the result"
         by (name w))
  in
  match (tiled shape pieces, pieces) with
  | None, _ | _, [] -> None
  | Some axis, (_, x) :: rest -> (
      match read x with
      | Elements -> None
      | Packed { w; exchanged = true } -> exchanged w
      | Packed { w; exchanged = false } -> (
          let weight (_, x) =
            match read x with
            | Packed { w = w'; exchanged = false } when same_format w w' -> w'
            | Packed { w = w'; exchanged = false } ->
                invalid_arg
                  (strf
                     "%s: packed matrices join within one format, got %s and \
                      %s; decode them with Nx_quant.dequant"
                     by (name w) (name w'))
            | Packed { w = w'; exchanged = true } -> exchanged w'
            | Elements -> raise_notrace Exit
          in
          match List.map weight rest with
          | exception Exit -> None
          | ws ->
              List.iter (alive ~by) (w :: ws);
              Some (matrix dt (join ~axis w ws))))

and answer : type r. by:string -> r Nx.Prim.t -> r option =
 fun ~by op ->
  match op with
  | Contract
      {
        batch;
        contracting;
        acc;
        out;
        a;
        b;
        init;
        a_scale = None;
        b_scale = None;
        segments;
        sum;
      } -> (
      match (read a, read b, segments) with
      | Elements, Packed { w; exchanged }, None ->
          alive ~by w;
          admit ~by a;
          Option.iter (admit ~by) init;
          read_product ~by ~sum ~acc ~out ~init ~batch ~contracting ~first:false
            a ~exchanged w
      | Packed { w; exchanged }, Elements, None ->
          alive ~by w;
          admit ~by b;
          Option.iter (admit ~by) init;
          read_product ~by ~sum ~acc ~out ~init ~batch ~contracting ~first:true
            b ~exchanged w
      | ( Elements,
          Packed { w; exchanged = true },
          Some (Rows { ids; a_axis = 0; b_axis = 0 }) )
        when Array.length (shape w) = 3
             && Nx.ndim a = 2
             && Iarray.length batch = 0
             && Iarray.to_list contracting = [ (1, 1) ] ->
          alive ~by w;
          admit ~by a;
          Option.iter (admit ~by) init;
          admit ~by ids;
          Some (experts ~by ~sum ~acc ~out ?init ~ids w a)
      | _ -> None)
  | Gather { axis; idx; x } -> (
      match read x with
      | Packed { w; exchanged } ->
          alive ~by w;
          admit ~by idx;
          gathered ~by ~exchanged axis idx (Nx.dtype x) w
      | Elements -> None)
  | Move (Permute p, x) -> (
      match read x with
      | Packed { w; exchanged } when exchanges (Nx.ndim x) p ->
          if exchanged then Some (matrix (Nx.dtype x) w)
          else
            (* The exchanged matrix has the form the movement gives. *)
            let r = (Lazy.force representations).(format w) in
            let moved =
              Nx.Prim.results ~by
                (fun _ f -> Nx.Prim.traced r.exchanged f Moved)
                op
            in
            Some (stamp (Nx.Prim.form moved) ~exchanged:true w)
      | Packed _ | Elements -> None)
  | Assemble { dtype; shape; pieces; fill = _ } -> joined ~by dtype shape pieces
  | _ -> None

(* Forced here, on the domain that initialises the module: an answer runs on any
   domain, and a lazy value is forced by one. *)
let () = ignore (Lazy.force representations)

let find (type b d) (x : (float, b, d) Nx.t) : d t option =
  match read x with
  | Packed { w; exchanged = false } -> Some w
  | Packed { exchanged = true; _ } | Elements -> None
