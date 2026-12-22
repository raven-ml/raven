(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Quantised weights against their formats' definitions: dequant gives each
   value at its dtype, as the format's reference decodes it from its bytes,
   apply is the product with the dequantised weight within the error of a
   float32 sum, take is the gather of the dequantised weight, and a weight
   placed anywhere over software devices gives the host's values, products
   within their bound and the same on every run, lying where the interface
   says, or raises where a cut along k does not hold whole blocks. *)

open Windtrap
open Nx_support
module D = Nx_array.Dtype

let to_f32 x = Int32.float_of_bits (Int32.bits_of_float x)

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

(* The formats *)

type format = Mxfp4 | Mxfp4_blocks | Q8_0 | Q4_K | Q6_K | Iq4_nl

let formats = [ Mxfp4; Mxfp4_blocks; Q8_0; Q4_K; Q6_K; Iq4_nl ]

let format_name = function
  | Mxfp4 -> "mxfp4"
  | Mxfp4_blocks -> "mxfp4_blocks"
  | Q8_0 -> "q8_0"
  | Q4_K -> "q4_k"
  | Q6_K -> "q6_k"
  | Iq4_nl -> "iq4_nl"

let pp_format ppf f = Format.pp_print_string ppf (format_name f)

(* The values and the bytes of a block, MXFP4's codes alone where its scales lie
   apart, and the offsets of its float16 scales. *)
let block_values = function
  | Mxfp4 | Mxfp4_blocks | Q8_0 | Iq4_nl -> 32
  | Q4_K | Q6_K -> 256

let block_bytes = function
  | Mxfp4 -> 16
  | Mxfp4_blocks -> 17
  | Q8_0 -> 34
  | Q4_K -> 144
  | Q6_K -> 210
  | Iq4_nl -> 18

let halves = function
  | Mxfp4 | Mxfp4_blocks -> []
  | Q8_0 | Iq4_nl -> [ 0 ]
  | Q4_K -> [ 0; 2 ]
  | Q6_K -> [ 208 ]

let format_of (w : _ Nx_quant.t) =
  match w with
  | Mxfp4 _ -> Mxfp4
  | Blocks { format = Mxfp4_blocks; _ } -> Mxfp4_blocks
  | Blocks { format = Q8_0; _ } -> Q8_0
  | Blocks { format = Q4_K; _ } -> Q4_K
  | Blocks { format = Q6_K; _ } -> Q6_K
  | Blocks { format = Iq4_nl; _ } -> Iq4_nl
  | Float _ -> fail "format_of: a float weight, of no block format"

let u8 shape b = Nx.create Nx.uint8 shape b

(* [weight_of format shape b] is the weight of [format] whose blocks, or MXFP4
   codes, of [shape], are [b], with an MXFP4 weight's [scales]. *)
let weight_of ?scales format shape b =
  let blocks = u8 shape b in
  match format with
  | Mxfp4 -> Nx_quant.mxfp4 ~scales:(Option.get scales) blocks
  | Mxfp4_blocks -> Nx_quant.blocks Mxfp4_blocks blocks
  | Q8_0 -> Nx_quant.blocks Q8_0 blocks
  | Q4_K -> Nx_quant.blocks Q4_K blocks
  | Q6_K -> Nx_quant.blocks Q6_K blocks
  | Iq4_nl -> Nx_quant.blocks Iq4_nl blocks

(* The references *)

(* MXFP4, as OCP Microscaling Formats (MX) Specification v1.0 (2023) defines it:
   a code is E2M1, a sign bit over magnitudes 0 to 6 (§5.3.3, Table 5); its
   group's scale byte [s] is E8M0, [2 ^ (s - 127)], NaN at [255] (§5.4.1, Table
   7); a value is their product, every value NaN where the scale is (§5.1), here
   rounded once to float32. A product past float32's largest is left to the
   implementation (§5.1): nx_quant.mli makes it infinite. *)

let e2m1 = [| 0.; 0.5; 1.; 1.5; 2.; 3.; 4.; 6. |]

let mxfp4_value code s =
  if s = 255 then Float.nan
  else
    let m = to_f32 (e2m1.(code land 7) *. Float.ldexp 1. (s - 127)) in
    if code < 8 then m else -.m

(* The two files' MXFP4 layouts of [codes], one per value, and [scales], one per
   32 values. A checkpoint's byte [i] holds values [2 i] and [2 i + 1], the low
   nibble first, and its scales lie apart. A GGUF block is a group's scale byte,
   then 16 bytes, byte [j] holding value [j] in its low nibble and value [j +
   16] in its high one. *)

let checkpoint_bytes codes =
  Array.init
    (Array.length codes / 2)
    (fun i -> codes.(2 * i) lor (codes.((2 * i) + 1) lsl 4))

let gguf_blocks codes scales =
  Array.init
    (17 * Array.length scales)
    (fun i ->
      let g = i / 17 and j = (i mod 17) - 1 in
      if j < 0 then scales.(g)
      else codes.((32 * g) + j) lor (codes.((32 * g) + j + 16) lsl 4))

(* The GGUF formats, as ggml's dequantize_row_mxfp4, _q8_0, _q4_K, _q6_K and
   _iq4_nl (ggml-quants.c) compute them at float32, over a block's bytes [b]
   laid out as ggml-common.h's block_mxfp4, block_q8_0, block_q4_K, block_q6_K
   and block_iq4_nl. Each product of a float16 scale and integers is exact, so
   one rounding to float32 is ggml's. *)

(* The binary16 of bits [h]. *)
let binary16 h =
  let sign = if h land 0x8000 <> 0 then -1. else 1. in
  let e = (h lsr 10) land 31 and m = h land 1023 in
  if e = 31 then if m = 0 then sign *. Float.infinity else Float.nan
  else if e = 0 then sign *. Float.ldexp (Float.of_int m) (-24)
  else sign *. Float.ldexp (Float.of_int (m + 1024)) (e - 25)

let f16 b at = binary16 (b at lor (b (at + 1) lsl 8))
let int8 v = if v >= 128 then v - 256 else v

(* block_mxfp4: e, qs[16]. *)
let mxfp4_block b =
  Array.init 32 (fun j ->
      mxfp4_value ((b (1 + (j mod 16)) lsr (4 * (j / 16))) land 15) (b 0))

(* block_q8_0: d, qs[32]. *)
let q8_0_block b =
  let d = f16 b 0 in
  Array.init 32 (fun j -> to_f32 (d *. Float.of_int (int8 (b (2 + j)))))

(* block_q4_K: d, dmin, scales[12], qs[128]; get_scale_min_k4 unpacks a
   sub-block's 6-bit scale and min. *)
let q4_k_block b =
  let d = f16 b 0 and dmin = f16 b 2 in
  let q j = b (4 + j) in
  let scale_min j =
    if j < 4 then (q j land 63, q (j + 4) land 63)
    else
      ( q (j + 4) land 0xF lor ((q (j - 4) lsr 6) lsl 4),
        (q (j + 4) lsr 4) lor ((q j lsr 6) lsl 4) )
  in
  let y = Array.make 256 0. in
  for c = 0 to 3 do
    let sc1, m1 = scale_min (2 * c) and sc2, m2 = scale_min ((2 * c) + 1) in
    for l = 0 to 31 do
      let qs = b (16 + (32 * c) + l) in
      y.((64 * c) + l) <-
        to_f32
          ((d *. Float.of_int sc1 *. Float.of_int (qs land 15))
          -. (dmin *. Float.of_int m1));
      y.((64 * c) + 32 + l) <-
        to_f32
          ((d *. Float.of_int sc2 *. Float.of_int (qs lsr 4))
          -. (dmin *. Float.of_int m2))
    done
  done;
  y

(* block_q6_K: ql[128], qh[64], scales[16] (int8), d. *)
let q6_k_block b =
  let d = f16 b 208 in
  let y = Array.make 256 0. in
  for h = 0 to 1 do
    let ql i = b ((64 * h) + i) and qh i = b (128 + (32 * h) + i) in
    let v s q =
      to_f32 (d *. Float.of_int (int8 (b (192 + (8 * h) + s))) *. Float.of_int q)
    in
    for l = 0 to 31 do
      let is = l / 16 in
      let high k = ((qh l lsr (2 * k)) land 3) lsl 4 in
      y.((128 * h) + l) <- v is ((ql l land 0xF lor high 0) - 32);
      y.((128 * h) + l + 32) <-
        v (is + 2) ((ql (l + 32) land 0xF lor high 1) - 32);
      y.((128 * h) + l + 64) <- v (is + 4) (((ql l lsr 4) lor high 2) - 32);
      y.((128 * h) + l + 96) <-
        v (is + 6) (((ql (l + 32) lsr 4) lor high 3) - 32)
    done
  done;
  y

(* kvalues_iq4nl (ggml-common.h): the value of each 4-bit code. *)
let kvalues_iq4nl =
  [| -127; -104; -83; -65; -49; -35; -22; -10; 1; 13; 25; 38; 53; 69; 89; 113 |]

(* block_iq4_nl: d, qs[16]; qs[j] holds value [j]'s code in its low nibble and
   value [j + 16]'s in its high one. *)
let iq4_nl_block b =
  let d = f16 b 0 in
  Array.init 32 (fun j ->
      let code = (b (2 + (j mod 16)) lsr (4 * (j / 16))) land 15 in
      to_f32 (d *. Float.of_int kvalues_iq4nl.(code)))

let gguf_values block bytes blocks =
  let a = Nx.to_array blocks in
  Array.concat
    (List.init
       (Array.length a / bytes)
       (fun i -> block (fun j -> a.((i * bytes) + j))))

(* The values of [w] in C order, at float32. *)
let values (w : _ Nx_quant.t) =
  match w with
  | Mxfp4 { codes; scales } ->
      let c = Nx.to_array codes and s = Nx.to_array scales in
      Array.init
        (2 * Array.length c)
        (fun i ->
          mxfp4_value ((c.(i / 2) lsr (4 * (i mod 2))) land 15) s.(i / 32))
  | Blocks { format = Mxfp4_blocks; blocks } ->
      gguf_values mxfp4_block 17 blocks
  | Blocks { format = Q8_0; blocks } -> gguf_values q8_0_block 34 blocks
  | Blocks { format = Q4_K; blocks } -> gguf_values q4_k_block 144 blocks
  | Blocks { format = Q6_K; blocks } -> gguf_values q6_k_block 210 blocks
  | Blocks { format = Iq4_nl; blocks } -> gguf_values iq4_nl_block 18 blocks
  | Float { values } -> Nx.to_array (Nx.cast Nx.float64 values)

(* A float dtype and the rounding of a float32 value to it. *)
type fdt = F : { dtype : (float, 'b) Nx.dtype; round : float -> float } -> fdt

let fdts =
  let at dtype = F { dtype; round = D.of_float dtype } in
  [
    at Nx.float32;
    at Nx.bfloat16;
    at Nx.float16;
    at Nx.float64;
    at Nx.float8_e4m3fn;
    at Nx.float8_e5m2;
    at Nx.float4_e2m1fn;
  ]

let f32 = List.hd fdts
let pp_fdt ppf (F d) = D.pp ppf d.dtype
let fdt = Gen.of_list ~pp:pp_fdt fdts

(* bfloat16 and float16. *)
let sixteens = Gen.of_list ~pp:pp_fdt [ List.nth fdts 1; List.nth fdts 2 ]

(* [bits t] is each element's bits, so -0 and +0 differ and a NaN is its
   payload. *)
let bits (type b d) (t : (float, b, d) Nx.t) =
  match Nx.dtype t with
  | D.Float64 -> Nx.to_array (Nx.bitcast Nx.int64 t)
  | D.Float32 -> Array.map Int64.of_int32 (Nx.to_array (Nx.bitcast Nx.int32 t))
  | D.Float16 | D.Bfloat16 ->
      Array.map Int64.of_int (Nx.to_array (Nx.bitcast Nx.uint16 t))
  | D.Float8_e4m3fn | D.Float8_e5m2 ->
      Array.map Int64.of_int (Nx.to_array (Nx.bitcast Nx.uint8 t))
  | D.Float4_e2m1fn ->
      Array.map Int64.of_int (Nx.to_array (Nx.bitcast Nx.uint4 t))

(* [bits t], every NaN alike: a product leaves a NaN's sign and payload
   unspecified ({!Nx_kernel.S.contract}). *)
let product_bits t =
  let nan = Array.map Float.is_nan (Nx.to_array (Nx.cast Nx.float64 t)) in
  Array.map2 (fun n b -> if n then Int64.min_int else b) nan (bits t)

(* Weights *)

(* A view of every part that keeps them a weight, where its logical shape and
   the values of its blocks allow it. Each part counts its blocks along its last
   axis and its rows along the axis before. *)
type view = {
  view : string;
  fits : int array -> int -> bool;
  apply : 'v 's. ('v, 's, Nx.host) Nx.t -> ('v, 's, Nx.host) Nx.t;
}

let views =
  let r = Array.length in
  let all t a = List.init a (fun _ -> Nx.A) @ [ t ] in
  [
    { view = "contiguous"; fits = (fun _ _ -> true); apply = Fun.id };
    {
      view = "every other row";
      fits = (fun s _ -> s.(r s - 2) > 0);
      apply =
        (fun t -> Nx.slice (all (Nx.Rs (0, max_int, 2)) (Nx.ndim t - 2)) t);
    };
    {
      view = "its leading axes swapped";
      fits = (fun s _ -> r s >= 4);
      apply = (fun t -> Nx.swapaxes 0 1 t);
    };
    {
      view = "the first half of its inputs";
      fits = (fun s values -> s.(r s - 1) / values mod 2 = 0);
      apply =
        (fun t ->
          let a = Nx.ndim t - 1 in
          Nx.slice (all (Nx.R (0, Nx.dim a t / 2)) a) t);
    };
  ]

(* A weight's parts, at a set. *)
let parts (w : 'd Nx_quant.t) : 'd Nx.uint8_t list =
  match w with
  | Mxfp4 { codes; scales } -> [ codes; scales ]
  | Blocks { blocks; _ } -> [ blocks ]
  | Float _ -> fail "parts: a float weight, of no bytes"

let description = Nx.Ptree.v Nx_quant.walk

let pp_weight ppf (view, (w : _ Nx_quant.t)) =
  match w with
  | Float { values } ->
      Format.fprintf ppf "@[<v>%a %a, %s@,%a@]" D.pp (Nx.dtype values) pp_shape
        (Nx_quant.shape w) view Nx.pp values
  | Mxfp4 _ | Blocks _ ->
      Format.fprintf ppf "@[<v>%a %a, %s" pp_format (format_of w) pp_shape
        (Nx_quant.shape w) view;
      List.iter (fun t -> Format.fprintf ppf "@,%a" Nx.pp t) (parts w);
      Format.fprintf ppf "@]"

(* MXFP4 scale bytes at the overflow, subnormal and NaN corners too. *)
let e8m0 =
  Gen.frequency
    [
      (4, Gen.int_range 118 136);
      (1, Gen.of_list ~pp:Format.pp_print_int [ 0; 1; 127; 253; 254; 255 ]);
    ]

(* Float16 scales: moderate ones of either sign, and zero, the largest finite,
   subnormal, infinite and NaN ones. *)
let half =
  Gen.frequency
    [
      ( 8,
        Gen.map
          (fun (s, e, m) -> (s lsl 15) lor (e lsl 10) lor m)
          (Gen.triple (Gen.int_range 0 1) (Gen.int_range 11 17)
             (Gen.int_range 0 1023)) );
      ( 1,
        Gen.of_list
          ~pp:(fun ppf -> Format.fprintf ppf "0x%04x")
          [ 0x0000; 0x8000; 0x7BFF; 0xFBFF; 0x0001; 0x83FF; 0x7C00; 0x7E00 ] );
    ]

(* A block's bytes: random most often, else all [0xFF], the largest codes, both
   under float16 scales drawn from [half], or all zero, scales included. *)
type filled = Random | Ones | Zeros

let filled =
  Gen.frequency
    [
      (6, Gen.constant Random); (1, Gen.constant Ones); (1, Gen.constant Zeros);
    ]

(* [gguf_bytes format count] is [count] blocks of [format]'s bytes, each
   {!filled}. *)
let gguf_bytes format count =
  let open Gen in
  let bytes = block_bytes format and fields = halves format in
  let+ b = array ~size:(constant (count * bytes)) (int_range 0 255)
  and+ h = array ~size:(constant (count * List.length fields)) half
  and+ fill = array ~size:(constant count) filled in
  for i = 0 to count - 1 do
    (match fill.(i) with
    | Random -> ()
    | Ones -> Array.fill b (i * bytes) bytes 255
    | Zeros -> Array.fill b (i * bytes) bytes 0);
    if fill.(i) <> Zeros then
      List.iteri
        (fun f at ->
          let v = h.((i * List.length fields) + f) in
          b.((i * bytes) + at) <- v land 255;
          b.((i * bytes) + at + 1) <- v lsr 8)
        fields
  done;
  b

let format = Gen.of_list ~pp:pp_format formats
let mxfp4 = Gen.constant ~pp:pp_format Mxfp4

(* An extent from [0] to [hi], [0] seldom. *)
let extent hi = Gen.frequency [ (1, Gen.constant 0); (5, Gen.int_range 1 hi) ]

(* A weight of [f] of shape [[| lead…; n; k |]], [k] of [count] blocks, its
   parts contiguous. *)
let contiguous f lead n count =
  let open Gen in
  let m = List.fold_left ( * ) 1 lead * n in
  let shape last = Array.of_list (lead @ [ n; last ]) in
  match f with
  | Mxfp4 | Mxfp4_blocks ->
      let+ codes = array ~size:(constant (m * count * 32)) (int_range 0 15)
      and+ scales = array ~size:(constant (m * count)) e8m0 in
      if f = Mxfp4 then
        Nx_quant.mxfp4
          ~scales:(u8 (shape count) scales)
          (u8 (shape (count * 16)) (checkpoint_bytes codes))
      else
        Nx_quant.blocks Mxfp4_blocks
          (u8 (shape (count * 17)) (gguf_blocks codes scales))
  | f ->
      let+ b = gguf_bytes f (m * count) in
      weight_of f (shape (count * block_bytes f)) b

(* A weight of shape [[| lead…; n; k |]] under a view. *)
let weight ?(lead = Gen.list ~size:(Gen.int_range 0 2) (extent 3))
    ?(n = extent 4) ?(count = None) ?(format = format) () =
  let open Gen in
  with_pp pp_weight
    (let* f = format in
     let blocks =
       match count with
       | Some c -> c
       | None -> extent (if block_values f = 32 then 4 else 2)
     in
     let* lead, n, count = triple lead n blocks in
     let+ w = contiguous f lead n count and+ v = of_list views in
     if v.fits (Nx_quant.shape w) (block_values f) then
       (v.view, Nx.Ptree.map description (fun _ t -> v.apply t) w)
     else ("contiguous", w))

let dims w =
  let s = Nx_quant.shape w in
  let r = Array.length s in
  (Array.sub s 0 (r - 2), s.(r - 2), s.(r - 1))

(* A weight of fixed shape with finite values, for large weights. *)
let random_weight ?(format = Mxfp4) shape =
  let rng = Random.State.make [| 4 |] and r = Array.length shape in
  let lead = Array.sub shape 0 (r - 1) and k = shape.(r - 1) in
  let byte _ = Random.State.int rng 256 in
  let part last f = Nx.init Nx.uint8 (Array.append lead [| last |]) f in
  match format with
  | Mxfp4 ->
      Nx_quant.mxfp4
        ~scales:(part (k / 32) (fun _ -> 118 + Random.State.int rng 19))
        (part (k / 2) byte)
  | f ->
      let bytes = block_bytes f in
      let count = Array.fold_left ( * ) 1 lead * k / block_values f in
      let b = Array.init (count * bytes) byte in
      for i = 0 to count - 1 do
        if f = Mxfp4_blocks then b.(i * bytes) <- 118 + Random.State.int rng 19;
        List.iter
          (fun at ->
            (* A float16 in [-1, 1). *)
            let h =
              (Random.State.int rng 2 lsl 15)
              lor ((10 + Random.State.int rng 5) lsl 10)
              lor Random.State.int rng 1024
            in
            b.((i * bytes) + at) <- h land 255;
            b.((i * bytes) + at + 1) <- h lsr 8)
          (halves f)
      done;
      weight_of f (Array.append lead [| k / block_values f * bytes |]) b

let random_floats shape =
  let rng = Random.State.make [| 5 |] in
  Nx.init Nx.float32 shape (fun _ -> Random.State.float rng 2. -. 1.)

(* Products *)

(* [γ(n, v) = n v / (1 - n v)]. *)
let gamma n v =
  let n = float_of_int n in
  n *. v /. (1. -. (n *. v))

(* [agrees ~at ~k expected bound actual] holds when [actual] is a sum rounded to
   [at], the sum within {!Nx.contract}'s bound of [expected] on [k] products
   whose magnitudes sum to [bound]: [γ(k + 1, 2u) bound], [u] the unit roundoff
   of the accumulator, float64 for float64 [at] and float32 otherwise, and one
   subnormal step of it per rounding where terms underflow; plus the same errors
   of [expected]'s float64 sum. A store into [at] is monotonic, so [actual] lies
   between the stores of the interval's ends, which holds a store that saturates
   or flushes too. Non-finite values, and their stores in a format without them,
   must be exact.

   Where [centred] (default [false]), [actual] is a Q4_K product of bfloat16 or
   float16 rows that share a matrix: two sums whose magnitudes are at most three
   times [bound], and, where [expected] is infinite or NaN, the store of an
   infinity or of a NaN, either. A closed sum adds [closing] (default [0.]) to
   every output's bound. *)
let agrees ?(centred = false) ?(closing = 0.) ~at ~k expected bound actual =
  let (F d) = at in
  equal ~msg:"shape" (array int) (Nx.shape expected) (Nx.shape actual);
  let b = Nx.to_array bound and a = Nx.to_array (Nx.cast Nx.float64 actual) in
  let u, step =
    match d.dtype with
    | D.Float64 -> (Float.ldexp 1. (-53), Float.ldexp 1. (-1074))
    | _ -> (Float.ldexp 1. (-24), Float.ldexp 1. (-149))
  in
  let g = gamma (k + 1) (2. *. u) +. gamma (k + 1) (Float.ldexp 1. (-52)) in
  let under = float_of_int (k + 1) *. (step +. Float.ldexp 1. (-1074)) in
  let fold = if centred then 3. else 1. in
  let misses = ref [] in
  Array.iteri
    (fun i e ->
      let either =
        List.map d.round [ Float.nan; Float.infinity; Float.neg_infinity ]
      in
      let stored v = Float.compare v a.(i) = 0 in
      if centred && (not (Float.is_finite e)) && List.exists stored either then
        ()
      else if not (Float.is_finite e && Float.is_finite (d.round e)) then
        equal float_exact (d.round e) a.(i)
      else
        let tol = (g *. fold *. b.(i)) +. closing +. under in
        let lo = d.round (e -. tol) and hi = d.round (e +. tol) in
        if not (lo <= a.(i) && a.(i) <= hi) then
          misses :=
            Printf.sprintf "%d: %h not in [%h, %h] about %h" i a.(i) lo hi e
            :: !misses)
    (Nx.to_array expected);
  equal ~msg:"outputs outside their bound" (list string) [] (List.rev !misses)

(* [agrees] over the outputs, flattened, that [skip] leaves. *)
let agrees_but ?centred ~at ~k skip expected bound actual =
  let kept a = Array.mapi (fun j v -> if skip j then 0. else v) a in
  let v a = Nx.create Nx.float64 [| Array.length a |] (kept a) in
  agrees ?centred ~at ~k (v expected) (v bound) (v actual)

(* The magnitude from which a float32 sum of [k] terms may overflow in one
   order and not another: float32's threshold of overflow, [2^128 - 2^103],
   over the growth [1 + 2k 2^-24] of the sum's rounding. *)
let overflows k =
  (Float.ldexp 1. 128 -. Float.ldexp 1. 103)
  /. (1. +. (2. *. float_of_int k *. Float.ldexp 1. (-24)))

(* The product of [x] with each matrix of [w], transposed, summed at float64,
   the same product of magnitudes, and that of the finite magnitudes. *)
let product w x =
  let t = Nx.matrix_transpose and f64 x = Nx.cast Nx.float64 x in
  let w' = Nx_quant.dequant Nx.float64 w and x = f64 x in
  let finite t = Nx.where (Nx.isfinite t) t (Nx.zeros_like t) in
  let x' = Nx.abs x and w'' = Nx.abs w' in
  ( Nx.matmul x (t w'),
    Nx.matmul x' (t w''),
    Nx.matmul (finite x') (t (finite w'')) )

(* An input at one of the float dtypes. *)
type input = X : { at : fdt; x : (float, 'b, Nx.host) Nx.t } -> input

let usually =
  Gen.frequency
    [ (3, Gen.constant ~pp:Format.pp_print_bool true); (1, Gen.bool) ]

(* An input's entry: in [[-1, 1]] most often, else NaN, an infinity or [-0.]. *)
let entry =
  Gen.frequency
    [
      (30, Gen.float_range (-1.) 1.);
      ( 1,
        Gen.of_list ~pp:Format.pp_print_float
          [ Float.nan; Float.infinity; Float.neg_infinity; -0. ] );
    ]

(* An input whose last axis is [inputs] and whose batch axes broadcast against
   [batch]: a vector, or [m] rows, up to 3 by default, behind [batch]'s last
   axes, each whole or of one, or behind all of them and an axis of its own in
   front; of a dtype drawn from [at], any float dtype by default. *)
let input ?(at = fdt) ?(m = Gen.int_range 0 3) ?(front = Gen.int_range 1 2)
    ~batch ~inputs () =
  let open Gen in
  let* shape =
    let+ vector = frequency [ (1, constant true); (4, constant false) ]
    and+ front = list ~size:(int_range 0 1) front
    and+ whole = list ~size:(constant (Array.length batch)) usually
    and+ drop = int_range 0 (Array.length batch)
    and+ m = m in
    let own = List.mapi (fun i w -> if w then batch.(i) else 1) whole in
    if vector then [| inputs |]
    else
      Array.of_list
        ((if drop = 0 then front else [])
        @ List.filteri (fun i _ -> i >= drop) own
        @ [ m; inputs ])
  in
  let+ at = at
  and+ xs = array ~size:(constant (Array.fold_left ( * ) 1 shape)) entry
  and+ view =
    of_list ~pp:Format.pp_print_string [ "contiguous"; "broadcast"; "flipped" ]
  in
  let (F d) = at in
  let r = Array.length shape in
  let x = Nx.cast d.dtype (Nx.create Nx.float64 shape xs) in
  (* Views whose batch axes do not merge. *)
  let x =
    match view with
    | "broadcast" when r >= 3 && shape.(r - 3) > 0 ->
        Nx.broadcast_to shape
          (Nx.slice (List.init (r - 3) (fun _ -> Nx.A) @ [ Nx.R (0, 1) ]) x)
    | "flipped" -> Nx.flip x
    | _ -> x
  in
  X { at; x }

let products =
  let open Gen in
  let* view, w = weight () in
  let lead, _, k = dims w in
  let+ x = input ~batch:lead ~inputs:k () in
  (view, w, x)

let pp_product ppf (view, w, X { x; _ }) =
  Format.fprintf ppf "@[<v>%a@,x %a@]" pp_weight (view, w) Nx.pp x

(* Whether a matrix of [w] meets more than one row of an [x] of shape [xs]:
   [x]'s rows times its leading extents that [w] does not hold. *)
let shares w xs =
  let lead, _, _ = dims w in
  let r = Array.length xs in
  r >= 2
  &&
  let lead_x = Array.sub xs 0 (r - 2) in
  let l = max (Array.length lead) (Array.length lead_x) in
  let at s i =
    let j = i - (l - Array.length s) in
    if j < 0 then 1 else s.(j)
  in
  let own i = if at lead i = at lead_x i then 1 else at lead_x i in
  List.fold_left ( * ) xs.(r - 2) (List.init l own) > 1

(* Whether [dt] is bfloat16 or float16, whose products with int8 codes are exact
   at float32. *)
let sixteen (type b) (dt : (float, b) Nx.dtype) =
  match dt with D.Bfloat16 | D.Float16 -> true | _ -> false

(* Whether [apply w x] sums centred where the call is staged: a Q4_K weight by
   rows of bfloat16 or float16 that share its matrices. *)
let centred_rows (type b) w (x : (float, b, Nx.host) Nx.t) =
  format_of w = Q4_K && sixteen (Nx.dtype x) && shares w (Nx.shape x)

(* Pass-through interpretations. A value one holds is traced over the value
   computed now, which its rule reads: it changes no element, and stages what it
   reaches as a compiler does, a creation too where it reaches every
   operation. *)

type ('v, 's, 'd) Nx.Prim.payload +=
  | Held : ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.Prim.payload

type any_value = Any_value : ('v, 's, 'd) Nx.t -> any_value

(* [x]'s value computed now, where [i] holds it, else [x]. *)
let unheld i x = match Nx.Prim.payload i x with Some (Held v) -> v | _ -> x

(* [x] held by [i]. *)
let hold i x = Nx.Prim.traced i (Nx.Prim.form x) (Held x)

(* [op] computed now over the values [i] holds, each result held by [i]. *)
let pass_through i ~by op =
  let op = Nx.Prim.map (fun x -> unheld i x) op in
  let r = Nx.Prim.eval ~by op and ys = ref [] in
  Nx.Prim.iter_results (fun y -> ys := Any_value y :: !ys) op r;
  let ys = Array.of_list (List.rev !ys) in
  Nx.Prim.results ~by
    (fun k (f : _ Nx.Prim.form) ->
      let (Any_value y) = ys.(k) in
      match Nx.Prim.coerce f.dtype (Nx.Placement.devices f.placement) y with
      | Some y -> Nx.Prim.traced i f (Held y)
      | None -> failwith "a result of another dtype or set")
    op

(* [passing reach f] is [f i] for a pass-through interpretation [i] of
   [reach]. *)
let passing reach f = Nx.Prim.interpret ~name:"test.pass" reach pass_through f

(* [f ()] staged by a pass-through interpretation that reaches every operation,
   as a compiler stages a call, then read. *)
let staged f = passing Extent (fun i -> unheld i (f ()))

(* [y], [apply ?init w x] wherever it lies, has each output within the bound of
   its product summed at float64 from [init], three times it where [centred]
   (default [false]), but where [apply] sums at float32 and the output's finite
   terms reach {!overflows}. *)
let applied (type b d) ?init ?(centred = false) ~at w
    (x : (float, b, Nx.host) Nx.t) (y : (float, b, d) Nx.t) =
  let _, _, k = dims w in
  let expected, bound, finite = product w x in
  let expected, bound, finite =
    match init with
    | None -> (expected, bound, finite)
    | Some i ->
        let i = Nx.cast Nx.float64 i in
        let size = Nx.abs i in
        (Nx.add expected i, Nx.add bound size, Nx.add finite size)
  in
  equal ~msg:"dtype" string (D.name (Nx.dtype x)) (D.name (Nx.dtype y));
  equal ~msg:"shape" (array int) (Nx.shape expected) (Nx.shape y);
  let flat t = Nx.to_array (Nx.cast Nx.float64 t) in
  let wide = match Nx.dtype x with D.Float64 -> true | _ -> false in
  let fold = if centred then 3. else 1. in
  let finite = flat finite in
  let skip j = (not wide) && fold *. finite.(j) >= overflows k in
  agrees_but ~centred ~at ~k skip (flat expected) (flat bound) (flat y)

let product_law (_, w, X { at; x }) =
  let _, _, k = dims w in
  List.iter
    (fun f -> cover ("a " ^ format_name f ^ " weight") (format_of w = f))
    formats;
  let y = Nx_quant.apply w x in
  cover "one block per row" (k = block_values (format_of w));
  cover "an empty result" (Nx.numel y = 0);
  cover "no input" (k = 0);
  applied ~at w x y

(* [apply]'s stated equation: summed at float64 for a float64 [x], else at
   float32, and rounded once to [x]'s dtype. *)
let equation (type b) w (x : (float, b, Nx.host) Nx.t) :
    (float, b, Nx.host) Nx.t =
  let t = Nx.matrix_transpose in
  match Nx.dtype x with
  | D.Float64 -> Nx.matmul x (t (Nx_quant.dequant Nx.float64 w))
  | dt ->
      Nx.cast dt
        (Nx.matmul (Nx.cast Nx.float32 x) (t (Nx_quant.dequant Nx.float32 w)))

(* [apply w x] computed now has the bits of its equation on nx.cpu. *)
let equation_law w x =
  equal (array int64)
    (product_bits (equation w x))
    (product_bits (Nx_quant.apply w x))

(* Q4_K. A weight's blocks hold the format's corners: a block of zero bytes, one
   of the largest scale and min codes and quants, and float16 scales of either
   sign, infinite and NaN. *)

let cover_q4_k w =
  let b =
    match (w : _ Nx_quant.t) with
    | Blocks { format = Q4_K; blocks } -> Nx.to_array blocks
    | _ -> [||]
  in
  let blocks =
    List.init (Array.length b / 144) (fun i -> Array.sub b (i * 144) 144)
  in
  let half b at = b.(at) lor (b.(at + 1) lsl 8) in
  let special h = h land 0x7C00 = 0x7C00 in
  let has p = List.exists p blocks in
  let _, _, k = dims w in
  cover "no value" (blocks = []);
  cover "one block per row" (k = 256 && blocks <> []);
  cover "a zero block" (has (Array.for_all (Int.equal 0)));
  cover "the largest scale and min codes"
    (has (fun b -> Array.for_all (Int.equal 255) (Array.sub b 4 12)));
  cover "a negative d"
    (has (fun b ->
         let d = half b 0 in
         d land 0x8000 <> 0 && d land 0x7FFF <> 0 && not (special d)));
  cover "an infinite or NaN d or dmin"
    (has (fun b -> special (half b 0) || special (half b 2)))

(* A Q4_K weight and one row for each of its matrices, or a vector. *)
let one_row =
  let open Gen in
  let* view, w = weight ~format:(constant ~pp:pp_format Q4_K) () in
  let lead, _, k = dims w in
  let+ x = input ~m:(constant 1) ~front:(constant 1) ~batch:lead ~inputs:k () in
  (view, w, x)

(* An init's draw: of the result's shape where [whole], else one value an output
   column, and the seed of its values. *)
type init_draw = { whole : bool; seed : int }

let pp_init ppf { whole; seed } =
  Format.fprintf ppf "%s init of seed %d"
    (if whole then "a whole" else "a bias")
    seed

(* A Q4_K weight and rows of bfloat16 or float16 that share its matrices, two or
   three of them, or a vector, and an init or none. *)
let shared_rows =
  let open Gen in
  let* view, w = weight ~format:(constant ~pp:pp_format Q4_K) () in
  let lead, _, k = dims w in
  let* x = input ~at:sixteens ~m:(int_range 2 3) ~batch:lead ~inputs:k () in
  let+ init =
    option
      (map
         (fun (whole, seed) -> { whole; seed })
         (pair bool (int_range 0 9999)))
  in
  ((view, w, x), init)

let pp_shared ppf (p, init) =
  Format.fprintf ppf "@[<v>%a@,%a@]" pp_product p
    (Format.pp_print_option
       ~none:(fun ppf () -> Format.pp_print_string ppf "no init")
       pp_init)
    init

(* [init]'s values at [x]'s dtype, in [[-8, 8]], over the shape of the product
   of [w] and [x] where [whole], else over its last axis. *)
let init_of (type b) { whole; seed } w (x : (float, b, Nx.host) Nx.t) =
  let expected, _, _ = product w x in
  let s = Nx.shape expected in
  let s = if whole then s else [| s.(Array.length s - 1) |] in
  let rng = Random.State.make [| seed |] in
  Nx.cast (Nx.dtype x)
    (Nx.init Nx.float32 s (fun _ -> Random.State.float rng 16. -. 8.))

(* Where rows of bfloat16 or float16 share a matrix, a Q4_K product staged is
   within three times the bound of the product by [dequant]'s values from its
   init. Computed now, as under an interpretation that reaches only the values
   it traces, it sums [dequant]'s values: it has its equation's bits, or holds
   the bound from an init. A vector [x] has its equation's bits staged too. *)
let shared_rows_law ((_, w, X { at; x }), init) =
  cover_q4_k w;
  let centred = centred_rows w x in
  cover "rows that share a matrix" centred;
  cover "rows that share a matrix from an init" (centred && init <> None);
  cover "bfloat16 rows that share a matrix"
    (centred && D.name (Nx.dtype x) = "bfloat16");
  cover "float16 rows that share a matrix"
    (centred && D.name (Nx.dtype x) = "float16");
  let stride a =
    Iarray.get (Nx_array.Layout.strides (Nx.Prim.form x).layout) (Nx.ndim x - a)
  in
  cover "rows broadcast along a leading axis"
    (Nx.ndim x >= 3 && Nx.numel x > 0 && stride 3 = 0);
  cover "rows of negative strides" (Nx.numel x > 0 && stride 1 < 0);
  let init = Option.map (fun i -> init_of i w x) init in
  let call () = Nx_quant.apply ?init w x in
  let held () =
    passing Values (fun i -> unheld i (Nx_quant.apply ?init w (hold i x)))
  in
  (match init with
  | None ->
      equation_law w x;
      equal ~msg:"held" (array int64)
        (product_bits (call ()))
        (product_bits (held ()))
  | Some _ ->
      applied ?init ~at w x (call ());
      applied ?init ~at w x (held ()));
  if centred then applied ?init ~centred ~at w x (staged call)
  else
    equal ~msg:"staged" (array int64)
      (product_bits (call ()))
      (product_bits (staged call))

(* A Q4_K weight and float32 rows that share its matrices, two or three of them,
   or a vector. *)
let float32_rows =
  let open Gen in
  let* view, w = weight ~format:(constant ~pp:pp_format Q4_K) () in
  let lead, _, k = dims w in
  let+ x =
    input ~at:(constant ~pp:pp_fdt f32) ~m:(int_range 2 3) ~batch:lead ~inputs:k
      ()
  in
  (view, w, x)

(* Float32 rows that share a matrix of a Q4_K weight sum [dequant]'s values: on
   nx.cpu they have the bits of the rows by the decoded weight. *)
let float32_rows_law (_, w, X { x; _ }) =
  cover_q4_k w;
  cover "rows that share a matrix" (shares w (Nx.shape x));
  let stride a =
    Iarray.get (Nx_array.Layout.strides (Nx.Prim.form x).layout) (Nx.ndim x - a)
  in
  cover "rows broadcast along a leading axis"
    (Nx.ndim x >= 3 && Nx.numel x > 0 && stride 3 = 0);
  cover "rows of negative strides" (Nx.numel x > 0 && stride 1 < 0);
  equal (array int64)
    (product_bits (equation w x))
    (product_bits (Nx_quant.apply w x))

(* Where each matrix meets one row, a Q4_K product sums [dequant]'s values: on
   nx.cpu it has the bits of the row by the decoded weight. *)
let one_row_law (_, w, X { x; _ }) =
  cover_q4_k w;
  cover "a vector" (Nx.ndim x = 1);
  cover "a row" (Nx.ndim x > 1);
  List.iter
    (fun (F d) -> cover (D.name d.dtype) (D.name d.dtype = D.name (Nx.dtype x)))
    fdts;
  let stride a =
    Iarray.get (Nx_array.Layout.strides (Nx.Prim.form x).layout) (Nx.ndim x - a)
  in
  cover "a row broadcast along a leading axis"
    (Nx.ndim x >= 3 && Nx.numel x > 0 && stride 3 = 0);
  cover "a row of negative strides" (Nx.numel x > 0 && stride 1 < 0);
  equal (array int64)
    (product_bits (equation w x))
    (product_bits (Nx_quant.apply w x))

(* Known blocks. A block's bytes are written from the format's layout and its
   values from the format's formula. *)

let le16 h = [ h land 255; h lsr 8 ]
let repeat n l = List.concat (List.init n (fun _ -> l))

(* [block format b] is the weight of one row of one block of bytes [b]. *)
let block format b =
  let b = Array.of_list b in
  equal ~msg:"the block's size" int (block_bytes format) (Array.length b);
  weight_of format [| 1; Array.length b |] b

let q8_0_of d qs = block Q8_0 (le16 d @ List.map (fun q -> q land 255) qs)

(* A Q4_K block of float16 [d] and [dmin] whose sub-blocks 0 to 3 have scale 1
   and min 2, and 4 to 7 scale 58 and min 37, under quants of low nibble 15 and
   high nibble 9. *)
let q4_k_of d dmin =
  block Q4_K
    (le16 d @ le16 dmin @ repeat 4 [ 0xC1 ] @ repeat 4 [ 0x82 ]
   @ repeat 4 [ 0x5A ] @ repeat 128 [ 0x9F ])

let q4_k_values d dmin =
  let sub sc m q = List.init 32 (fun _ -> (d *. sc *. q) -. (dmin *. m)) in
  repeat 2 (sub 1. 2. 15. @ sub 1. 2. 9.)
  @ repeat 2 (sub 58. 37. 15. @ sub 58. 37. 9.)

(* Q4_K blocks at the corners of a sub-block's centre [c], the quant its values
   [d * sc * q - dmin * m] are nearest zero at: every sub-block of a block has
   the scale and min codes [sc] and [m], and the block's quants repeat [qs]. *)
let q4_k_centre ~d ~dmin ~sc ~m qs =
  let pair lo hi = lo lor (hi lsl 4) in
  let quants = List.init 128 (fun i -> List.nth qs (i mod List.length qs)) in
  block Q4_K
    (le16 d @ le16 dmin
    @ repeat 4 [ sc land 63 lor ((sc lsr 4) lsl 6) ]
    @ repeat 4 [ m land 63 lor ((m lsr 4) lsl 6) ]
    @ repeat 4 [ pair (sc land 15) (m land 15) ]
    @ List.map (fun q -> pair q q) quants)

let q4_k_centres =
  [
    (* 2 q - 5: -1 at 2 and 1 at 3, a tie, which the lower quant takes. *)
    ( "a tie, the remainder half the scale below zero",
      fun () -> q4_k_centre ~d:0x3C00 ~dmin:0x3C00 ~sc:2 ~m:5 [ 1; 2; 3 ] );
    (* -2 q + 5: 1 at 2 and -1 at 3. *)
    ( "a negative scale, the remainder half its size above zero",
      fun () -> q4_k_centre ~d:0xBC00 ~dmin:0xBC00 ~sc:2 ~m:5 [ 1; 2; 3 ] );
    (* 3 q: nearest zero at 0. *)
    ( "the centre at quant 0, no min",
      fun () -> q4_k_centre ~d:0x3C00 ~dmin:0x3C00 ~sc:3 ~m:0 [ 0; 1; 7 ] );
    (* 3 q + 40: every value above zero. *)
    ( "the centre at quant 0, every value above zero",
      fun () -> q4_k_centre ~d:0x3C00 ~dmin:0xBC00 ~sc:3 ~m:40 [ 0; 1; 7 ] );
    (* q - 126: every value below zero. *)
    ( "the centre at quant 15, every value below zero",
      fun () -> q4_k_centre ~d:0x3C00 ~dmin:0x4000 ~sc:1 ~m:63 [ 0; 8; 14 ] );
    (* -5: every quant the min alone. *)
    ( "a zero scale code",
      fun () -> q4_k_centre ~d:0x3C00 ~dmin:0x3C00 ~sc:0 ~m:5 [ 0; 3; 9 ] );
    ( "a zero d",
      fun () -> q4_k_centre ~d:0x0000 ~dmin:0x3C00 ~sc:9 ~m:5 [ 0; 3; 9 ] );
    (* 63 (1 + 2^-10) q - 63 (15 + 2^-6): -63 / 1024 at 15, under products of
       945 each way, which summed apart lose it. *)
    ( "products that cancel to a 30000th of their size",
      fun () -> q4_k_centre ~d:0x3C01 ~dmin:0x4B82 ~sc:63 ~m:63 [ 15 ] );
  ]

(* Two rows by a block of {!q4_k_centres}, a row of ones, whose products all
   round one way, under a random one. *)
let test_q4_k_centre (_, w, (F d as at)) =
  let w = w () in
  let ones = Nx.ones Nx.float32 [| 1; 256 |] in
  let x = Nx.concatenate ~axis:0 [ ones; random_floats [| 1; 256 |] ] in
  let x = Nx.cast d.dtype x in
  applied ~centred:true ~at w x (staged (fun () -> Nx_quant.apply w x))

(* Random rows by the block of {!q4_k_centres} whose products cancel: each value
   is a 15000th of [d * sc * q] and of [dmin * m], which a sum of the two
   products loses, and random rows of bfloat16 make the product inexact. It
   holds three times the bound. *)
let test_q4_k_cancel () =
  let w = q4_k_centre ~d:0x3C01 ~dmin:0x4B82 ~sc:63 ~m:63 [ 15 ] in
  let x = Nx.cast Nx.bfloat16 (random_floats [| 2; 256 |]) in
  applied ~centred:true ~at:(List.nth fdts 1) w x
    (staged (fun () -> Nx_quant.apply w x))

(* A Q6_K block of float16 [d] and scales [-8] to [7], whose quarters of each
   half hold the quants 1, 19, 34 and 52: low nibbles 1 and 3 from the first and
   second 32 bytes, high nibbles 2 and 4, and high pairs 0 to 3. *)
let q6_k_quarters () =
  block Q6_K
    (repeat 2 (repeat 32 [ 0x21 ] @ repeat 32 [ 0x43 ])
    @ repeat 64 [ 0xE4 ]
    @ List.init 16 (fun i -> (i - 8) land 255)
    @ le16 0xBC00)

(* An MXFP4 GGUF block of scale byte 128, 2: the codes 0 to 15 in bytes 0 to 7's
   low nibbles and 15 down to 0 in their high ones. *)
let mxfp4_block_of () =
  block Mxfp4_blocks
    (128 :: List.init 16 (fun j -> j land 15 lor ((15 - j) lsl 4)))

(* An IQ4_NL block of float16 [d] whose bytes hold the codes 0 to 15 in their
   low nibbles and 15 down to 0 in their high ones, and its values. *)
let iq4_nl_of d =
  block Iq4_nl (le16 d @ List.init 16 (fun j -> j lor ((15 - j) lsl 4)))

let iq4_nl_values d =
  let v c = d *. Float.of_int kvalues_iq4nl.(c) in
  List.init 16 v @ List.init 16 (fun j -> v (15 - j))

let known =
  let zeros n = List.init n (fun _ -> 0.) in
  let code c = (if c < 8 then 1. else -1.) *. e2m1.(c land 7) in
  cases "a known block has the values its format defines"
    ~id:(fun (n, _, _) -> n)
    [
      ("a zero Q8_0 block", (fun () -> q8_0_of 0 (repeat 32 [ 0 ])), zeros 32);
      ("a zero Q4_K block", (fun () -> block Q4_K (repeat 144 [ 0 ])), zeros 256);
      (* A zero quant is -32, and 0 * 0 * -32 is -0. *)
      ( "a zero Q6_K block",
        (fun () -> block Q6_K (repeat 210 [ 0 ])),
        List.init 256 (fun _ -> -0.) );
      ( "an MXFP4 GGUF block of every code, both ways",
        mxfp4_block_of,
        List.init 16 (fun j -> 2. *. code j)
        @ List.init 16 (fun j -> 2. *. code (15 - j)) );
      ( "Q8_0 at the largest scale, the int8 extremes",
        (fun () -> q8_0_of 0x7BFF (repeat 8 [ 127; -128; 0; 1 ])),
        repeat 8 [ 65504. *. 127.; 65504. *. -128.; 0.; 65504. ] );
      ( "Q8_0 at a negative scale",
        (fun () -> q8_0_of 0xB800 (repeat 16 [ -2; 3 ])),
        repeat 16 [ 1.; -1.5 ] );
      ( "Q4_K's packed scales and mins",
        (fun () -> q4_k_of 0x3C00 0x3800),
        q4_k_values 1. 0.5 );
      ( "Q4_K at a negative scale and min",
        (fun () -> q4_k_of 0xC000 0xBC00),
        q4_k_values (-2.) (-1.) );
      ( "Q4_K at the largest scales",
        (fun () -> q4_k_of 0x7BFF 0x7BFF),
        List.map to_f32 (q4_k_values 65504. 65504.) );
      ( "Q6_K at the largest scale, the extreme scale and quant",
        (fun () ->
          block Q6_K (repeat 192 [ 0 ] @ repeat 16 [ 0x80 ] @ le16 0x7BFF)),
        repeat 256 [ 65504. *. -128. *. -32. ] );
      ( "Q6_K's quarters, at negative and positive scales",
        q6_k_quarters,
        List.concat
          (List.init 16 (fun s ->
               let q = [| -31.; -13.; 2.; 20. |].(s mod 8 / 2) in
               List.init 16 (fun _ -> -1. *. Float.of_int (s - 8) *. q))) );
      (* A zero code is -127, and 0 * -127 is -0. *)
      ( "a zero IQ4_NL block",
        (fun () -> block Iq4_nl (repeat 18 [ 0 ])),
        List.init 32 (fun _ -> -0.) );
      ( "IQ4_NL of every code, both ways",
        (fun () -> iq4_nl_of 0x3C00),
        iq4_nl_values 1. );
      ( "IQ4_NL at the largest scale",
        (fun () -> iq4_nl_of 0x7BFF),
        iq4_nl_values 65504. );
      ( "IQ4_NL at the smallest scale",
        (fun () -> iq4_nl_of 0x0001),
        iq4_nl_values (Float.ldexp 1. (-24)) );
      ( "IQ4_NL at a negative scale",
        (fun () -> iq4_nl_of 0xC000),
        iq4_nl_values (-2.) );
      ( "IQ4_NL at an infinite scale",
        (fun () -> iq4_nl_of 0x7C00),
        iq4_nl_values Float.infinity );
      ( "IQ4_NL at a NaN scale",
        (fun () -> iq4_nl_of 0x7E00),
        iq4_nl_values Float.nan );
    ]
    (fun (_, w, expected) ->
      equal (array float_exact) (Array.of_list expected)
        (Nx.to_array (Nx_quant.dequant Nx.float32 (w ()))))

(* ggml's values. golden/<format>.blocks holds a tensor of each format of 4 rows
   of 512 values, and golden/<format>.values the float32 values gguf-py 0.19.0,
   llama.cpp's Python package, dequantises from it; gen/generate.py writes them.
   gguf-py ports ggml's C dequantisation: a datapoint beside the references
   above. *)
let ggml =
  let read name = In_channel.with_open_bin name In_channel.input_all in
  cases "values are ggml's" ~id:format_name
    [ Mxfp4_blocks; Q8_0; Q4_K; Q6_K; Iq4_nl ] (fun f ->
      let name = match f with Mxfp4_blocks -> "mxfp4" | f -> format_name f in
      let b = read ("golden/" ^ name ^ ".blocks") in
      let v = read ("golden/" ^ name ^ ".values") in
      let w =
        weight_of f
          [| 4; 512 / block_values f * block_bytes f |]
          (Array.init (String.length b) (fun i -> Char.code b.[i]))
      in
      let expected =
        Array.init
          (String.length v / 4)
          (fun i -> Int32.float_of_bits (String.get_int32_le v (4 * i)))
      in
      (* ggml reads the MXFP4 code of sign 1 and magnitude 0 as 0., which the
         format's e2m1 reads as -0.: adding 0. makes -0. into 0. and keeps every
         other value. *)
      let got = Nx_quant.dequant Nx.float32 w in
      let got = if f = Mxfp4_blocks then Nx.add_s got 0. else got in
      equal (array float_exact) expected (Nx.to_array got))

(* Quantising. golden/q8_0.floats holds a float32 tensor of 4 rows of 512
   values, and golden/q8_0.quantized the Q8_0 bytes gguf-py quantises it to;
   gen/generate.py writes them. *)

let blocks_of (w : _ Nx_quant.t) =
  match w with
  | Blocks { format = Q8_0; blocks } ->
      Array.map Int.of_float (Nx.to_array (Nx.cast Nx.float64 blocks))
  | _ -> fail "a weight of another format"

(* A weight's float32 values, a NaN of any sign or payload as "nan". *)
let decoded w =
  Array.to_list
    (Array.map
       (fun v ->
         if Float.is_nan v then "nan"
         else if v = Float.infinity then "inf"
         else if v = Float.neg_infinity then "-inf"
         else Printf.sprintf "%h" v)
       (Nx.to_array (Nx.cast Nx.float64 (Nx_quant.dequant Nx.float32 w))))

(* The stated quantisation, nx_quant.mli's [quantize_q8_0], of one block of 32
   float32 values: its 34 bytes. Each float32 operation is its float64 result
   rounded once to float32, which is the float32 operation for a sum, product or
   quotient of float32s (53 >= 2 * 24 + 2 bits). Only the float16 rounding of
   [d] goes through nx, as a cast of the scalar. *)
let q8_0_reference v =
  let amax =
    if Array.exists Float.is_nan v then Float.nan
    else Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. v
  in
  let d = to_f32 (amax /. 127.) in
  let id = if d = 0. then 0. else to_f32 (1. /. d) in
  let quant x =
    let p = to_f32 (x *. id) in
    if Float.is_finite p then Float.to_int (Float.round p) land 255 else 0
  in
  let h =
    Nx.item []
      (Nx.bitcast Nx.uint16 (Nx.cast Nx.float16 (Nx.scalar Nx.float32 d)))
  in
  le16 h @ Array.to_list (Array.map quant v)

(* A block's 32 values, drawn at float32 six ways: mixed magnitudes; ties, [127
   s] beside [(j + 1/2) s] for a power of two [s], whose products by [1 / d = 1
   / s] are halves; a greatest magnitude about [127 * 2^-128], where [1 / d]
   leaves float32's range; one about [127 * 65504], where [d] leaves float16's;
   a NaN, or an infinity half as often, last half the time; and signed zeros. *)
let q8_0_block =
  let open Gen in
  let of_f32 = map (fun x -> to_f32 x) in
  let within amax =
    let+ fr = array ~size:(constant 31) (float_range (-1.) 1.) in
    Array.init 32 (fun j -> if j = 0 then amax else to_f32 (fr.(j - 1) *. amax))
  in
  let mixed =
    array ~size:(constant 32)
      (of_f32
         (map
            (fun (m, e) -> Float.ldexp m e)
            (pair (float_range (-1.) 1.) (int_range (-12) 12))))
  in
  let ties =
    let* e = int_range (-20) 20 in
    let* neg = bool in
    let s = Float.ldexp 1. e in
    let+ js = array ~size:(constant 31) (int_range (-127) 126) in
    Array.init 32 (fun j ->
        if j = 0 then if neg then -127. *. s else 127. *. s
        else (Float.of_int js.(j - 1) +. 0.5) *. s)
  in
  let edge base spread =
    let* u = float_range (-.spread) spread in
    within (to_f32 (base *. Float.pow 2. u))
  in
  let special =
    let* b = mixed in
    let+ at = frequency [ (1, constant 31); (1, int_range 0 31) ]
    and+ x =
      of_list ~pp:Format.pp_print_float
        [ Float.nan; Float.nan; Float.infinity; Float.neg_infinity ]
    in
    Array.mapi (fun j v -> if j = at then x else v) b
  in
  frequency
    [
      (1, mixed);
      (1, ties);
      (1, edge (127. *. Float.ldexp 1. (-128)) 1.);
      (1, edge (127. *. 65504.) (1. /. 64.));
      (1, special);
      ( 1,
        array ~size:(constant 32)
          (of_list ~pp:Format.pp_print_float [ 0.; -0. ]) );
    ]

(* A weight to quantise: leading axes, [n] rows and its blocks, at a float
   dtype, laid out as drawn. *)
let to_quantise =
  let open Gen in
  let pp ppf (F d, l, shape, xs) =
    Format.fprintf ppf "%s %a, %a: [%s]" (D.name d.dtype) pp_shape shape
      pp_layout l
      (String.concat "; " (Array.to_list (Array.map (Printf.sprintf "%h") xs)))
  in
  with_pp pp
    (let* lead = list ~size:(int_range 0 2) (int_range 1 2) in
     let* n = frequency [ (1, constant 0); (4, int_range 1 3) ] in
     let* b = frequency [ (1, constant 0); (4, int_range 1 3) ] in
     let count = List.fold_left ( * ) 1 lead * n * b in
     let+ blocks = list ~size:(constant count) q8_0_block
     and+ at = fdt
     and+ l = layouts in
     (at, l, Array.of_list (lead @ [ n; 32 * b ]), Array.concat blocks))

let quantize_law (F d, l, shape, xs) =
  let x, _ = laid l d.dtype shape (Array.map d.round xs) in
  let v = Nx.to_array (Nx.cast Nx.float32 x) in
  let blocks =
    List.init (Array.length v / 32) (fun i -> Array.sub v (32 * i) 32)
  in
  let amax b = Array.fold_left (fun m x -> Float.max m (Float.abs x)) 0. b in
  let tiny = 127. *. Float.ldexp 1. (-128) and huge = 127. *. 65520. in
  let some p = List.exists p blocks in
  let finite b = Array.for_all Float.is_finite b in
  List.iter
    (fun (F e) ->
      cover ("a " ^ D.name e.dtype ^ " weight") (D.name e.dtype = D.name d.dtype))
    fdts;
  cover "a quant at a tie"
    (some (fun b ->
         let d = to_f32 (amax b /. 127.) in
         d > 0.
         && Array.exists
              (fun x ->
                let p = to_f32 (x *. to_f32 (1. /. d)) in
                Float.is_finite p && Float.abs (p -. Float.trunc p) = 0.5)
              b));
  cover "a greatest magnitude below 127 * 2^-128, not zero"
    (some (fun b -> finite b && amax b > 0. && amax b < tiny));
  cover "a greatest magnitude from 127 * 2^-128 to twice it"
    (some (fun b -> finite b && amax b >= tiny && amax b < 2. *. tiny));
  cover "a scale past float16's largest"
    (some (fun b -> finite b && amax b >= huge && amax b < 2. *. huge));
  cover "a scale below float16's largest, past half of it"
    (some (fun b -> amax b < huge && amax b >= huge /. 2.));
  cover "a NaN last in its block" (some (fun b -> Float.is_nan b.(31)));
  cover "an infinity"
    (some (Array.exists (fun x -> Float.abs x = Float.infinity)));
  cover "a layout other than C order" (l <> C_order && Array.length v > 32);
  equal (array int)
    (Array.of_list (List.concat_map q8_0_reference blocks))
    (blocks_of (Nx_quant.quantize_q8_0 x))

let quantising =
  let read name = In_channel.with_open_bin name In_channel.input_all in
  let golden_floats () =
    let v = read "golden/q8_0.floats" in
    Nx.create Nx.float32 [| 4; 512 |]
      (Array.init
         (String.length v / 4)
         (fun i -> Int32.float_of_bits (String.get_int32_le v (4 * i))))
  in
  let golden_blocks () =
    let b = read "golden/q8_0.quantized" in
    Array.init (String.length b) (fun i -> Char.code b.[i])
  in
  group "quantize_q8_0"
    [
      test "Q8_0's bytes are ggml's" (fun () ->
          equal (array int) (golden_blocks ())
            (blocks_of (Nx_quant.quantize_q8_0 (golden_floats ()))));
      (* A greatest magnitude of 127 makes [d] 1, float16 0x3C00, and each
         quant its value rounded, halves away from zero. *)
      test "a block of halves rounds them away from zero" (fun () ->
          let v = repeat 4 [ 127.; 2.5; -2.5; 0.5; -0.5; -127.; 1.5; -1.5 ] in
          let q = [ 127; 3; -3; 1; -1; -127; 2; -2 ] in
          let x = Nx.create Nx.float32 [| 1; 32 |] (Array.of_list v) in
          let quants = List.map (fun q -> q land 255) (repeat 4 q) in
          let bytes = le16 0x3C00 @ quants in
          equal (array int) (Array.of_list bytes)
            (blocks_of (Nx_quant.quantize_q8_0 x)));
      test "a block of zeros is zero bytes" (fun () ->
          let zeros = Array.of_list (repeat 16 [ -0.; 0. ]) in
          let x = Nx.create Nx.float32 [| 1; 32 |] zeros in
          equal (array int) (Array.make 34 0)
            (blocks_of (Nx_quant.quantize_q8_0 x)));
      prop ~count:500 "its bytes are the stated quantisation's" to_quantise
        quantize_law;
      cases "reads every float dtype at float32"
        ~id:(fun (F d) -> D.name d.dtype)
        (List.tl fdts)
        (fun (F d) ->
          let x = Nx.cast d.dtype (golden_floats ()) in
          equal (array int)
            (blocks_of (Nx_quant.quantize_q8_0 (Nx.cast Nx.float32 x)))
            (blocks_of (Nx_quant.quantize_q8_0 x)));
      (* [1 / d] is infinite: x86's conversion gives each quant 0. *)
      test "a block below 127 * 2^-128 is zero bytes" (fun () ->
          let tiny = Float.ldexp 1. (-131) in
          let v = repeat 16 [ tiny; -.tiny ] in
          let x = Nx.create Nx.float32 [| 1; 32 |] (Array.of_list v) in
          let w = Nx_quant.quantize_q8_0 x in
          equal (array int) (Array.make 34 0) (blocks_of w);
          equal (array int64) (Array.make 32 0L)
            (bits (Nx_quant.dequant Nx.float32 w)));
      test "a block holding an infinity has the scale +inf and quants 0"
        (fun () ->
          let v = Float.infinity :: repeat 31 [ 1. ] in
          let x = Nx.create Nx.float32 [| 1; 32 |] (Array.of_list v) in
          let w = Nx_quant.quantize_q8_0 x in
          equal (array int)
            (Array.of_list (le16 0x7C00 @ repeat 32 [ 0 ]))
            (blocks_of w);
          equal (list string) (repeat 32 [ "nan" ]) (decoded w));
      test "a NaN not last makes its block's scale NaN and quants 0"
        (fun () ->
          let v = Float.nan :: repeat 31 [ 1. ] in
          let x = Nx.create Nx.float32 [| 1; 32 |] (Array.of_list v) in
          let w = Nx_quant.quantize_q8_0 x in
          let b = blocks_of w in
          let d = b.(0) lor (b.(1) lsl 8) in
          let scale =
            if d land 0x7C00 <> 0x7C00 then Printf.sprintf "finite 0x%04x" d
            else if d land 0x3FF = 0 then "inf"
            else "nan"
          in
          equal ~msg:"the scale" string "nan" scale;
          equal ~msg:"the quants" (array int) (Array.make 32 0)
            (Array.sub b 2 32);
          equal (list string) (repeat 32 [ "nan" ]) (decoded w));
      (* [amax] is 127 * 2^17: [d] is 2^17, past float16's largest, and its
         quants are rounded from [v * 2^-17]. *)
      test "a block past float16's range has the scale +inf" (fun () ->
          let a = 127. *. Float.ldexp 1. 17 in
          let v = repeat 8 [ a; -.a /. 2.; 0.; Float.ldexp 1. 17 ] in
          let x = Nx.create Nx.float32 [| 1; 32 |] (Array.of_list v) in
          let w = Nx_quant.quantize_q8_0 x in
          equal (array int)
            (Array.of_list (le16 0x7C00 @ repeat 8 [ 127; 256 - 64; 0; 1 ]))
            (blocks_of w);
          equal (list string)
            (repeat 8 [ "inf"; "-inf"; "nan"; "inf" ])
            (decoded w));
      test "an empty weight has no blocks" (fun () ->
          let w = Nx_quant.quantize_q8_0 (Nx.zeros Nx.float32 [| 2; 0; 64 |]) in
          equal (array int) [| 2; 0; 64 |] (Nx_quant.shape w));
    ]

(* Takes *)

(* A view of positions that leaves them strided. *)
type strides = Contiguous | Every_other | Flipped

(* A weight, an axis other than its last, counted from either end, and positions
   along it, in range most often, else beside its bounds or at an int's, of no
   axis (the first alone), one or two, under a view. *)
let takes =
  let open Gen in
  let pp ppf ((view, w), axis, p, axes, strides) =
    Format.fprintf ppf "@[<v>%a@,axis %d, positions [%s] of %d axes, %s@]"
      pp_weight (view, w) axis
      (String.concat "; " (List.map string_of_int p))
      axes
      (match strides with
      | Contiguous -> "contiguous"
      | Every_other -> "every other of a longer value"
      | Flipped -> "flipped")
  in
  with_pp pp
    (let* ((_, w) as vw) =
       weight
         ~lead:(list ~size:(int_range 0 2) (int_range 1 3))
         ~n:(int_range 1 4) ()
     in
     let s = Nx_quant.shape w in
     let r = Array.length s in
     let* a, negative = pair (int_range 0 (r - 2)) bool in
     let position =
       frequency
         [
           (5, int_range 0 (s.(a) - 1));
           (1, of_list ~pp:Format.pp_print_int [ -1; s.(a); min_int; max_int ]);
         ]
     in
     let+ p = list ~size:(int_range 0 4) position
     and+ axes = int_range 0 2
     and+ strides = of_list [ Contiguous; Every_other; Flipped ] in
     (vw, (if negative then a - r else a), p, axes, strides))

let positions p =
  Nx.create Nx.int64
    [| List.length p |]
    (Array.of_list (List.map Int64.of_int p))

(* The value a block of zero bytes decodes to. *)
let zero_of = function
  | Q6_K | Iq4_nl -> -0.
  | Mxfp4 | Mxfp4_blocks | Q8_0 | Q4_K -> 0.

let take_law ((_, w), axis, p, axes, strides) =
  let s = Nx_quant.shape w in
  let r = Array.length s in
  let a = if axis < 0 then axis + r else axis in
  let inside q = 0 <= q && q < s.(a) in
  let p = match (axes, p) with 0, q :: _ -> [ q ] | _ -> p in
  let np = List.length p in
  cover "an axis counted from the end" (axis < 0);
  cover "no position" (p = []);
  cover "a repeated position" (List.length (List.sort_uniq compare p) < np);
  cover "a position out of range" (List.exists (fun q -> not (inside q)) p);
  cover "positions of no axis" (axes = 0 && p <> []);
  cover "positions of two axes" (axes = 2);
  cover "every other position of a longer value"
    (strides = Every_other && np > 1);
  cover "flipped positions" (strides = Flipped && np > 1);
  let ids =
    let flat =
      match strides with
      | Contiguous -> positions p
      | Every_other ->
          Nx.slice
            [ Nx.Rs (0, 2 * np, 2) ]
            (positions (List.concat_map (fun q -> [ q; 0 ]) p))
      | Flipped -> Nx.flip (positions (List.rev p))
    in
    match axes with
    | 0 when np = 1 -> Nx.get [ 0 ] flat
    | 2 -> Nx.unsqueeze ~axes:[ 0 ] flat
    | _ -> flat
  in
  let taken = Nx_quant.take ~axis ids w in
  (* The result's axes after the positions', which index [p] in C order. *)
  let inner = Array.fold_left ( * ) 1 (Array.sub s (a + 1) (r - a - 1)) in
  let p = Array.of_list p in
  List.iter
    (fun (F d) ->
      let zero = Nx.scalar Nx.float32 (zero_of (format_of w)) in
      let zero = (bits (Nx.cast d.dtype zero)).(0) in
      (* Out of range, [Nx.take] reads [+0.], and the zero bytes [take] gathers
         decode to the format's zero. *)
      let expected =
        Array.mapi
          (fun i v -> if inside p.(i / inner mod np) then v else zero)
          (bits (Nx.take ~axis ids (Nx_quant.dequant d.dtype w)))
      in
      equal ~msg:(D.name d.dtype) (array int64) expected
        (bits (Nx_quant.dequant d.dtype taken)))
    fdts


(* File layouts *)

(* Codes and scales of [rows] rows of [groups] groups. *)
let codes_and_scales =
  let open Gen in
  with_pp
    (fun ppf (rows, groups, _, _) ->
      Format.fprintf ppf "%d rows of %d groups" rows groups)
    (let* rows, groups = pair (int_range 0 3) (int_range 0 3) in
     let+ codes = array ~size:(constant (rows * groups * 32)) (int_range 0 15)
     and+ scales = array ~size:(constant (rows * groups)) (int_range 0 255) in
     (rows, groups, codes, scales))

(* Construction *)

(* Placement *)

(* Four software devices, computed by nx.cpu. *)
module Mem = (val Nx_support.devices (List.init 4 Nx_support.memory))

let mesh = Nx.Mesh.v Mem.v [ ("a", 2); ("b", 2) ]

(* A placement of a weight's parts: a cut of one axis over four devices or over
   two, with its number of tiles, or whole on each. *)
type cut = Whole | Cut of { axis : int; tiles : int }

let at = function
  | Whole -> Mem.on
  | Cut { axis; tiles = 4 } -> Mem.split ~axis
  | Cut { axis; _ } -> Nx.Placement.mesh mesh [ (axis, [ "b" ]) ]

let pp_cut ppf = function
  | Whole -> Format.pp_print_string ppf "whole"
  | Cut { axis; tiles } -> Format.fprintf ppf "axis %d in %d" axis tiles

(* A weight and its cut, MXFP4 three times in five: the law's reads in
   place and its cuts along [k] at and across blocks' boundaries are
   MXFP4's, and each needs cases in every run. *)
let placed =
  let open Gen in
  with_pp
    (fun ppf ((view, w), c) ->
      Format.fprintf ppf "@[<v>%a@,at %a@]" pp_weight (view, w) pp_cut c)
    (let* ((_, w) as vw) =
       weight
         ~lead:(list ~size:(int_range 0 1) (extent 4))
         ~count:(Some (extent 6))
         ~format:(frequency [ (1, mxfp4); (1, format) ])
         ()
     in
     let r = Array.length (Nx_quant.shape w) in
     let+ axis = frequency [ (2, constant (r - 1)); (1, int_range 0 (r - 1)) ]
     and+ tiles = of_list [ 2; 4 ]
     and+ whole = frequency [ (1, constant true); (8, constant false) ] in
     (vw, if whole then Whole else Cut { axis; tiles }))

(* What the interface says of dequant's result: it lies where a cut along [n] or
   a leading axis puts it, and where one along [k] does where its tiles divide
   the blocks, values or none; where they do not, the weight is read whole,
   which raises where it has values. It says nothing of where a weight of no
   values cut so decodes. *)
type decoded = Lies of cut | Raises | Unstated

let decoded w = function
  | Whole -> Lies Whole
  | Cut { axis; tiles } as c ->
      let s = Nx_quant.shape w in
      let r = Array.length s in
      let blocks = s.(r - 1) / block_values (format_of w) in
      let values = Array.fold_left ( * ) 1 s > 0 in
      if axis < r - 1 || blocks mod tiles = 0 then Lies c
      else if not values then Unstated
      else Raises

(* A call that reads its argument [name], a weight's parts by default,
   whole where it lies cut: its raise names the argument, where it lies,
   and the placement to write, [(Placement.on s)], by {!Nx_quant.place} for
   a weight and {!Nx.place} for a value. *)
let read_whole ?(name = "w") f =
  let place = if name = "w" then "Nx_quant.place" else "Nx.place" in
  let named = function
    | Invalid_argument m ->
        String.ends_with
          ~suffix:("; " ^ place ^ " (Placement.on s) " ^ name)
          m
        && Exn.invalid_arg
             ~sub:(": " ^ name ^ " lies at ")
             (Invalid_argument m)
    | _ -> false
  in
  raises_match named f

(* Where [apply] puts its product of a weight lying at [c] with an input of
   [[| m; k |]] whole on each device: cut as the weight is along a leading
   axis, along its last axis where the weight is cut along [n], and whole
   where it is cut along [k], whose partial products sum. *)
let product_at w = function
  | Whole -> Whole
  | Cut { axis; tiles } as c ->
      let r = Array.length (Nx_quant.shape w) in
      if axis = r - 1 then Whole
      else if axis = r - 2 then Cut { axis = r - 1; tiles }
      else c

let placement_law ((_, w), c) =
  let r = Array.length (Nx_quant.shape w) in
  let blocks = (Nx_quant.shape w).(r - 1) / block_values (format_of w) in
  List.iter
    (fun f -> cover ("a " ^ format_name f ^ " weight") (format_of w = f))
    formats;
  let along_k t =
    match c with
    | Cut { axis; tiles } -> axis = r - 1 && t tiles
    | Whole -> false
  in
  cover "a cut of k whose tiles divide the blocks"
    (along_k (fun t -> blocks > 0 && blocks mod t = 0));
  cover "a cut of k whose tiles do not divide two blocks or more"
    (along_k (fun t -> blocks >= 2 && blocks mod t <> 0));
  cover "a cut of one block along k" (along_k (fun _ -> blocks = 1));
  cover "an MXFP4 checkpoint weight cut across its groups"
    (format_of w = Mxfp4 && along_k (fun t -> blocks >= 2 && blocks mod t <> 0));
  let no_values = Array.fold_left ( * ) 1 (Nx_quant.shape w) = 0 in
  cover "a weight with no values" no_values;
  cover "a weight with no values cut along k at its blocks"
    (no_values && along_k (fun t -> blocks > 0 && blocks mod t = 0));
  cover "a cut of n or a leading axis"
    (match c with Cut { axis; _ } -> axis < r - 1 | Whole -> false);
  (* A float32 input reads an MXFP4 weight where it lies: the product's own
     contraction routes it, and refuses the scales a block-splitting cut
     leaves, read whole, naming the weight. *)
  let in_place = format_of w = Mxfp4 in
  cover "an MXFP4 weight cut along n or a leading axis, read in place"
    (in_place && match c with Cut { axis; _ } -> axis < r - 1 | Whole -> false);
  cover "an MXFP4 weight cut along k at its blocks' boundaries, read in place"
    (in_place && along_k (fun t -> blocks > 0 && blocks mod t = 0));
  let wp = Nx_quant.place (at c) w in
  List.iter
    (fun t ->
      equal ~msg:"where place puts a part" (placement ()) (at c)
        (Nx.placement t))
    (parts wp);
  let _, _, k = dims w in
  let x = random_floats [| 3; k |] in
  let run () = Nx_quant.apply wp (Nx.place Mem.on x) in
  match decoded w c with
  | Raises ->
      read_whole (fun () -> Nx_quant.dequant Nx.float32 wp);
      read_whole run;
      if in_place then
        raises_match
          (Exn.invalid_arg ~sub:"Nx_quant.apply: w lies at ")
          run
  | (Lies _ | Unstated) as d ->
      let got = Nx_quant.dequant Nx.float32 wp in
      equal ~msg:"its values" (array int64)
        (bits (Nx_quant.dequant Nx.float32 w))
        (bits got);
      (* A take along the axis a cut of a leading axis or [n] names gathers
         where the weight lies. *)
      (match c with
      | Cut { axis; _ } when axis < r - 1 ->
          let e = (Nx_quant.shape w).(axis) in
          let p = positions [ e - 1; 0; -1; e ] in
          let taken p w =
            Nx_quant.dequant Nx.float32 (Nx_quant.take ~axis p w)
          in
          equal ~msg:"its take" (array int64)
            (bits (taken p w))
            (bits (taken (Nx.place Mem.on p) wp))
      | Cut _ | Whole -> ());
      (match d with
      | Lies d ->
          equal ~msg:"where dequant's result lies" (placement ()) (at d)
            (Nx.placement got)
      | Raises | Unstated -> ());
      let y = run () in
      applied ~at:f32 w x y;
      (match d with
      | Lies d ->
          equal ~msg:"where apply's result lies" (placement ())
            (at (product_at w d))
            (Nx.placement y)
      | Raises | Unstated -> ());
      equal ~msg:"apply's second run" (array int64) (product_bits y)
        (product_bits (run ()))

(* Work. Kernels that count the positions their maps compute, over four software
   devices and over one, show where a weight decodes: each device all of [k], or
   its own blocks alone; cut along [n], its own rows alone. *)

module C = Nx_support.Counting

module Counted =
  (val Nx_support.devices ~kernels:(module C) (List.init 4 Nx_support.memory))

module Counted_one =
  (val Nx.devices ~kernels:(module C) [ Nx_support.memory 0 ])

module Counted_two =
  (val Nx_support.devices
         ~kernels:(module C)
         [ Nx_support.memory 0; Nx_support.memory 1 ])

(* The positions [dequant] computes over the weight [w] at [p]. *)
let decoding p w =
  let w = Nx_quant.place p w in
  C.reset ();
  ignore (Nx.to_array (Nx_quant.dequant Nx.float32 w));
  C.positions ()

let work =
  let open Gen in
  with_pp
    (fun ppf ((f, n, b, t), along) ->
      Format.fprintf ppf "%a, %d rows of %d blocks, over %d devices along %s"
        pp_format f n b t along)
    (pair
       (quad format (int_range 1 3) (int_range 2 6) (of_list [ 2; 4 ]))
       (of_list ~pp:Format.pp_print_string [ "k"; "n" ]))

(* The positions per row of a weight of [n] rows: the difference between [2 n]
   rows and [n] leaves out the constants each device computes. *)
let per_row f n b p =
  let row n = random_weight ~format:f [| n; b * block_values f |] in
  decoding p (row (2 * n)) - decoding p (row n)

let work_law ((f, n, b, t), along) =
  List.iter
    (fun f' -> cover ("a " ^ format_name f' ^ " weight") (f = f'))
    formats;
  let k = along = "k" in
  cover "a cut along n" (not k);
  cover "tiles that divide the blocks" (k && b mod t = 0);
  cover "tiles that do not divide the blocks" (k && b mod t <> 0);
  cover "an MXFP4 weight's tiles that do not divide its groups"
    (k && f = Mxfp4 && b mod t <> 0);
  let axis = if k then 1 else 0 in
  let cut () =
    if t = 4 then per_row f n b (Counted.split ~axis)
    else per_row f n b (Counted_two.split ~axis)
  in
  if k && b mod t <> 0 then read_whole cut
  else
    let one = per_row f n b Counted_one.on and cut = cut () in
    equal ~msg:"the positions per row over one device's" (pair int int) (1, 0)
      (cut / one, cut mod one)

(* A product's format, rows and blocks. *)
let applies =
  let open Gen in
  with_pp
    (fun ppf ((f, n, b), cut) ->
      Format.fprintf ppf "%a, %d rows of %d blocks, %s" pp_format f n b cut)
    (let* ((_, _, b) as w) = triple format (int_range 1 3) (int_range 1 4) in
     let+ cut =
       of_list ~pp:Format.pp_print_string
         ([ "whole"; "cut along n" ]
         @ if b mod 2 = 0 then [ "cut along k" ] else [])
     in
     (w, cut))

(* A float32 product reads an MXFP4 or Q8_0 weight where it lies, whole or cut
   along [n] or at [k]'s blocks, and decodes none of its values; it unpacks a
   Q6_K weight's quants and computes none of its values, fewer positions than
   [dequant]'s; any other weight it decodes as [dequant] does. The positions of
   [2 n] rows less those of [n] are the decoding's alone. *)
let applies_law ((f, n, b), cut) =
  List.iter
    (fun f' -> cover ("a " ^ format_name f' ^ " weight") (f = f'))
    formats;
  cover "a cut along n" (cut = "cut along n");
  cover "a cut along k" (cut = "cut along k");
  let p =
    match cut with
    | "cut along n" -> Counted_two.split ~axis:0
    | "cut along k" -> Counted_two.split ~axis:1
    | _ -> Counted_two.on
  in
  let k = b * block_values f in
  let x = Nx.place Counted_two.on (random_floats [| 2; k |]) in
  let rows n = random_weight ~format:f [| n; k |] in
  let applying n =
    let w = Nx_quant.place p (rows n) in
    C.reset ();
    ignore (Nx.to_array (Nx_quant.apply w x));
    C.positions ()
  in
  let decoded = decoding p (rows (2 * n)) - decoding p (rows n) in
  let got = applying (2 * n) - applying n in
  (* Cut along [k], the two devices' partial products close: one sum for each of
     the [n] rows' outputs at each of [x]'s two rows. *)
  let closing = if cut = "cut along k" then 2 * n else 0 in
  match f with
  | Mxfp4 | Q8_0 -> equal ~msg:"the positions of n rows" int closing got
  | Q6_K ->
      less ~msg:"the positions of n rows" int ~than:(decoded + closing) got
  | Mxfp4_blocks | Q4_K | Iq4_nl ->
      equal ~msg:"the positions of n rows" int (decoded + closing) got

(* An expert product's format, input dtype, experts, rows and ids, in range,
   repeated or not, and out of range; and whether the input is held by an
   interpretation that reaches the values it traces, as a derivative's does. *)
let decodes =
  let open Gen in
  with_pp
    (fun ppf (f, f64, e, n, ids, held) ->
      Format.fprintf ppf "%a, %s, %d experts of %d rows, ids [%s]%s" pp_format f
        (if f64 then "float64" else "float32")
        e n
        (String.concat "; " (Array.to_list (Array.map Int64.to_string ids)))
        (if held then ", held" else ""))
    (let* f = format in
     let* f64 = bool in
     let* e = int_range 1 6 in
     let+ n = int_range 1 2
     and+ ids =
       array ~size:(int_range 0 8) (map Int64.of_int (int_range (-1) e))
     and+ held = bool in
     (f, f64, e, n, ids, held))

(* A product reads the stack of [e] experts as {!Nx_quant.apply} reads a weight,
   whatever the ids: an MXFP4 weight summed at float32 and a Q8_0 one where they
   lie, decoding none; a Q6_K one by its unpacked quants, fewer positions than
   decoding the stack; a Q4_K one summed at float32 by its elements, and any
   other decoded: for fewer positions [p] than experts, the elements or values
   of the [p] matrices the ids name, else all [e], the ids whole on the one
   device, the input held by an interpretation or not: it reaches no creation,
   and the call computes now. The positions of [2 n] rows less those of [n] are
   the decoding's alone. *)
let decodes_law (f, f64, e, n, ids, held) =
  let p = Array.length ids in
  cover "a Q4_K weight's elements, fewer positions than experts, the input held"
    (f = Q4_K && (not f64) && 0 < p && p < e && held);
  let k = block_values f in
  let in_place = (f = Mxfp4 && not f64) || f = Q8_0 in
  let elements = f = Q4_K && not f64 in
  cover "a Q4_K weight's elements, fewer positions than experts"
    (elements && 0 < p && p < e);
  cover "an MXFP4 weight read where it lies" (f = Mxfp4 && not f64);
  cover "a Q8_0 weight read where it lies" (f = Q8_0);
  cover "a Q6_K weight unpacked" (f = Q6_K);
  cover "a decoded weight, fewer positions than experts"
    ((not in_place) && (not elements) && f <> Q6_K && p < e);
  cover "a decoded weight, more positions than experts"
    ((not in_place) && (not elements) && f <> Q6_K && p > e);
  let named = List.sort_uniq compare (Array.to_list ids) in
  cover "a repeated id" (List.length named < p);
  let on t = Nx.place Counted_one.on t in
  let x = Nx.cast Nx.float64 (random_floats [| p; k |]) in
  let counted n' =
    let w = random_weight ~format:f [| e; n'; k |] in
    let w = Nx_quant.place Counted_one.on w in
    let ids = on (Nx.create Nx.int64 [| p |] ids) in
    let call (type b) (x : (float, b, _) Nx.t) =
      let product x = Nx_quant.apply_experts ~ids w x in
      if held then passing Values (fun i -> unheld i (product (hold i x)))
      else product x
    in
    C.reset ();
    if f64 then ignore (Nx.to_array (call (on x)))
    else ignore (Nx.to_array (call (on (Nx.cast Nx.float32 x))));
    C.positions ()
  in
  let one n' =
    let w = random_weight ~format:f [| 1; n'; k |] in
    let w = Nx_quant.place Counted_one.on w in
    C.reset ();
    ignore (Nx.to_array (Nx_quant.dequant Nx.float32 w));
    C.positions ()
  in
  let per = one (2 * n) - one n and got = counted (2 * n) - counted n in
  if in_place then equal ~msg:"the positions of n rows" int 0 got
  else if f = Q6_K then
    less ~msg:"the positions of n rows" int ~than:(e * per) got
  else
    equal ~msg:"matrices decoded" (pair int int)
      ((if 0 < p && p < e then p else e), 0)
      (got / per, got mod per)

(* Experts *)

(* A stack of experts [[| e; n; k |]] of [format], MXFP4 most often by
   default; ids of shape [[| p |]] or [[| p; t |]], in range, at and past both
   bounds, or all one expert; and an input of a row per position, or one row
   for all of them. *)
let draw_experts ?(format = Gen.frequency [ (3, mxfp4); (1, format) ])
    ?(draw = fun lead -> weight ~lead ~format ()) () =
  let open Gen in
  let* view, w = draw (map (fun e -> [ e ]) (extent 4)) in
  let lead, _, k = dims w in
  let e = lead.(0) in
  let in_range = map Int64.of_int (int_range 0 (max 0 (e - 1))) in
  let past =
    of_list
      ~pp:(fun ppf -> Format.fprintf ppf "%Ld")
      [ -1L; Int64.of_int e; Int64.min_int; Int64.max_int ]
  in
  let* shape =
    let+ p = int_range 0 5
    and+ t = frequency [ (1, constant 0); (2, int_range 1 3) ] in
    if t = 0 then [| p |] else [| p; t |]
  in
  let count = Array.fold_left ( * ) 1 shape in
  let rows one = Array.mapi (fun i d -> if i > 0 || one then 1 else d) shape in
  (* Ids drawn apart are rarely all distinct: a run of consecutive experts
     from a drawn one names each once where the experts outnumber the
     positions. *)
  let distinct start =
    Array.init count (fun i ->
        Int64.of_int ((Int64.to_int start + i) mod max e 1))
  in
  let+ ids =
    frequency
      [
        ( 3,
          array ~size:(constant count) (frequency [ (8, in_range); (1, past) ])
        );
        (1, map (Array.make count) in_range);
        (2, map distinct in_range);
      ]
  and+ one = frequency [ (4, constant false); (1, constant true) ]
  and+ at = fdt
  and+ xs = array ~size:(constant (max count 1 * k)) entry in
  let (F d) = at in
  let xs' = Array.append (rows one) [| k |] in
  let x =
    Nx.cast d.dtype
      (Nx.create Nx.float64 xs' (Array.sub xs 0 (Array.fold_left ( * ) 1 xs')))
  in
  (view, w, Nx.create Nx.int64 shape ids, X { at; x })

let experts = draw_experts ()

let pp_experts ppf (view, w, ids, X { x; _ }) =
  Format.fprintf ppf "@[<v>%a@,ids %a@,x %a@]" pp_weight (view, w) Nx.pp ids
    Nx.pp x

(* [x]'s rows by the experts of [w] that [ids] names, summed at float64, the
   same product of magnitudes, and that of the finite magnitudes. *)
let expert_product w ids x =
  let s = Nx.shape ids and k = Nx.dim (-1) x in
  let p = Array.fold_left ( * ) 1 s in
  let rows =
    Nx.reshape [| p; 1; k |]
      (Nx.broadcast_to (Array.append s [| k |]) (Nx.cast Nx.float64 x))
  in
  let picked =
    Nx.take ~axis:0 (Nx.reshape [| p |] ids) (Nx_quant.dequant Nx.float64 w)
  in
  let finite t = Nx.where (Nx.isfinite t) t (Nx.zeros_like t) in
  let by a b =
    Nx.to_array (Nx.reshape [| -1 |] (Nx.matmul a (Nx.matrix_transpose b)))
  in
  let rows' = Nx.abs rows and picked' = Nx.abs picked in
  (by rows picked, by rows' picked', by (finite rows') (finite picked'))

(* [got], [apply_experts ?init ~ids w x] wherever it lies, flattened at float64,
   is [init]'s row, zeros without [init], at each row whose id is out of range,
   and else within the bound of its product summed from [init]'s row; a row
   whose finite terms reach {!overflows} may overflow at float32 in one order
   and not another, and is not compared. *)
let routed_rows ?init ~at w ids x got =
  let lead, n, k = dims w in
  let e = lead.(0) and id = Nx.to_array ids in
  let outside i = i < 0L || i >= Int64.of_int e in
  let outside =
    Array.init (Array.length id * n) (fun j -> outside id.(j / n))
  in
  let init = Option.value init ~default:(Array.make (Array.length got) 0.) in
  let kept a = Array.mapi (fun j v -> if outside.(j) then v else 0.) a in
  equal ~msg:"the rows of ids out of range" (array float_exact) (kept init)
    (kept got);
  let expected, bound, finite = expert_product w ids x in
  let skip j = outside.(j) || finite.(j) >= overflows k in
  agrees_but ~at ~k:(k + 1) skip
    (Array.map2 ( +. ) expected init)
    (Array.map2 (fun b i -> b +. Float.abs i) bound init)
    got

(* [t]'s elements at float64, in C order. *)
let flat64 t = Nx.to_array (Nx.cast Nx.float64 t)

let experts_law (_, w, ids, X { at; x }) =
  let lead, n, _ = dims w in
  let e = lead.(0) and id = Nx.to_array ids in
  let inside i = i >= 0L && i < Int64.of_int e in
  let names g = Array.mem (Int64.of_int g) id in
  cover "an MXFP4 weight" (format_of w = Mxfp4);
  cover "a GGUF weight" (format_of w <> Mxfp4);
  cover "float64" (D.name (Nx.dtype x) = D.name Nx.float64);
  cover "an expert no id names"
    (List.exists (fun g -> not (names g)) (List.init e Fun.id));
  cover "every id one expert"
    (Array.length id >= 2
    && inside id.(0)
    && Array.for_all (Int64.equal id.(0)) id);
  cover "an id below the range" (Array.exists (fun i -> i < 0L) id);
  cover "an id past the range" (Array.exists (fun i -> i >= Int64.of_int e) id);
  cover "ids at both bounds" (e >= 2 && names 0 && names (e - 1));
  cover "one position" (Array.length id = 1);
  cover "no position" (Array.length id = 0);
  cover "every id a distinct expert"
    (Array.length id >= 2
    && Array.for_all inside id
    && List.length (List.sort_uniq compare (Array.to_list id))
       = Array.length id);
  cover "one row for every position" (Array.length id >= 2 && Nx.dim 0 x = 1);
  let y = Nx_quant.apply_experts ~ids w x in
  equal ~msg:"dtype" string (D.name (Nx.dtype x)) (D.name (Nx.dtype y));
  equal ~msg:"shape" (array int)
    (Array.append (Nx.shape ids) [| n |])
    (Nx.shape y);
  routed_rows ~at w ids x (flat64 y)

(* An expert product, MXFP4 three times in five, and, for each position, whether
   its id is kept, and the id that replaces it otherwise. Half the products, of
   three experts or more, take two positions or more but fewer than the experts,
   one input row for all, at float64 half the time, so that a product gathers
   matrices beside a kept row's, of each kind. *)
let rerouted =
  let open Gen in
  let* ((view, w, _, X { at; x }) as c) =
    draw_experts ~format:(frequency [ (1, mxfp4); (1, format) ]) ()
  in
  let lead, _, k = dims w in
  let e = lead.(0) in
  let in_range = map Int64.of_int (int_range 0 (e - 1)) in
  let* few = bool in
  let* c =
    if few && e >= 3 then
      let+ ids = array ~size:(int_range 2 (e - 1)) in_range and+ wide = bool in
      let ids = Nx.create Nx.int64 [| Array.length ids |] ids in
      let row = random_floats [| 1; k |] in
      if wide then
        (view, w, ids, X { at = List.nth fdts 3; x = Nx.cast Nx.float64 row })
      else (view, w, ids, X { at; x = Nx.cast (Nx.dtype x) row })
    else constant c
  in
  let _, _, ids, _ = c in
  let count = Array.length (Nx.to_array ids) in
  let id = map Int64.of_int (int_range (-1) e) in
  let+ fresh = array ~size:(constant count) (pair bool id) in
  (c, fresh)

let pp_rerouted ppf (c, fresh) =
  Format.fprintf ppf "@[<v>%a@,rerouted [%s]@]" pp_experts c
    (String.concat "; "
       (Array.to_list
          (Array.map
             (fun (keep, f) -> if keep then "kept" else Int64.to_string f)
             fresh)))

(* A row's bits are a function of the shapes, its row and its expert: a
   position whose id is kept keeps its bits whichever experts the others
   name, and so whichever experts the product gathers beside its own. *)
let rerouted_law ((_, w, ids, X { x; _ }), fresh) =
  let lead, n, _ = dims w in
  let id = Nx.to_array ids in
  let pick i v = match fresh.(i) with true, _ -> v | false, f -> f in
  let id' = Array.mapi pick id in
  let changed = Array.mapi (fun i v -> v <> id'.(i)) id in
  cover "a kept id beside a changed one"
    (Array.mem true changed && Array.mem false changed);
  cover "fewer positions than experts" (Array.length id < lead.(0));
  cover "no fewer positions than experts" (Array.length id >= lead.(0));
  let gathers =
    Array.mem true changed && Array.mem false changed && lead.(0) >= 3
    && Array.length id >= 2
    && Array.length id < lead.(0)
  in
  cover "a kept id beside a changed one, 2 <= p < e" gathers;
  cover "the same, a GGUF weight" (gathers && format_of w <> Mxfp4);
  cover "the same, an MXFP4 weight at float64"
    (gathers && format_of w = Mxfp4 && D.name (Nx.dtype x) = "float64");
  let ids' = Nx.create Nx.int64 (Nx.shape ids) id' in
  let y = product_bits (Nx_quant.apply_experts ~ids w x)
  and y' = product_bits (Nx_quant.apply_experts ~ids:ids' w x) in
  let kept a = Array.mapi (fun j b -> if changed.(j / n) then 0L else b) a in
  equal ~msg:"the kept rows" (array int64) (kept y) (kept y')

(* Sixteen positions by sixteen columns, which nx.cpu sums in chain order
   (nx_cpu.mli), with expert 3 named by four positions or by five: alone,
   four rows sum in another order than five, so an order chosen per expert
   would change the bits of the four. *)
let test_more_named () =
  let w = random_weight [| 4; 16; 64 |] and x = random_floats [| 16; 64 |] in
  let ids named =
    Nx.create Nx.int64 [| 16 |]
      (Array.init 16 (fun i ->
           if i < named then 3L else Int64.of_int (i mod 3)))
  in
  let m = Nx.slice [ Nx.I 3 ] (Nx_quant.dequant Nx.float32 w) in
  let alone rows =
    let y = Nx.matmul (Nx.slice [ Nx.R (0, rows) ] x) (Nx.matrix_transpose m) in
    Nx.slice [ Nx.R (0, 4) ] y
  in
  not_equal
    ~msg:
      "the premise: four rows alone sum in another order than five, or this \
       case proves nothing"
    (array int64)
    (product_bits (alone 4))
    (product_bits (alone 5));
  let kept named =
    let y = product_bits (Nx_quant.apply_experts ~ids:(ids named) w x) in
    Array.mapi (fun j b -> if j / 16 = 4 then 0L else b) y
  in
  equal ~msg:"every row but the fifth" (array int64) (kept 4) (kept 5)

(* 150 positions over three experts, expert 0 named by more than 64 and
   expert 2 by none, positions out of range among them, rows holding NaN,
   infinities and [-0.]: within the bound, zeros out of range, at every
   format and the float dtypes of a model's activations. *)
let test_crowded (f, F d) =
  let w = random_weight ~format:f [| 3; 4; 2 * block_values f |] in
  let p = 150 and _, _, k = dims w in
  let ids =
    Nx.create Nx.int64 [| p |]
      (Array.init p (fun i ->
           if i mod 13 = 0 then -1L
           else if i mod 17 = 0 then 7L
           else if i mod 3 = 0 then 1L
           else 0L))
  in
  let xs = Nx.to_array (random_floats [| p; k |]) in
  let special = [| Float.nan; Float.infinity; Float.neg_infinity; -0. |] in
  let x =
    Nx.init Nx.float32 [| p; k |] (fun i ->
        if i.(1) = 0 && i.(0) mod 29 = 5 then special.(i.(0) / 29 mod 4)
        else xs.((i.(0) * k) + i.(1)))
  in
  let x = Nx.cast d.dtype x in
  let y = Nx_quant.apply_experts ~ids w x in
  routed_rows ~at:(F d) w ids x (flat64 y)

let crowded =
  List.concat_map
    (fun f ->
      List.filter_map
        (fun (F d as fd) ->
          match D.name d.dtype with
          | "float32" | "bfloat16" | "float16" | "float64" -> Some (f, fd)
          | _ -> None)
        fdts)
    formats


(* [e] experts of [format], four by default, twelve positions' ids in range
   and past both bounds, and their rows. *)
let experts_of ?(e = 4) ?(k = 256) format =
  let w = random_weight ~format [| e; 3; k |] in
  let ids =
    Nx.create Nx.int64 [| 12 |]
      (Array.init 12 (fun i -> Int64.of_int ((i * 5 mod 6) - 1)))
  in
  (w, ids, random_floats [| 12; k |])

module Mem_two = (val Nx_support.devices (List.init 2 Nx_support.memory))
module Mem_three = (val Nx_support.devices (List.init 3 Nx_support.memory))

(* A Q4_K stack and its routed rows; an init, or none; the devices the experts
   are split over, 1 for a stack whole on the host; and whether the product is
   asked for its sum. *)
let q4_k_routed =
  let open Gen in
  let* ((_, w, ids, _) as c) =
    draw_experts ~format:(constant ~pp:pp_format Q4_K) ()
  in
  let _, n, _ = dims w in
  let rows = Array.fold_left ( * ) 1 (Nx.shape ids) * n in
  let+ init = option (array ~size:(constant rows) (float_range (-8.) 8.))
  and+ over = of_list ~pp:Format.pp_print_int [ 1; 1; 2; 4 ]
  and+ sum = bool in
  (c, init, over, sum)

let pp_q4_k_routed ppf (c, init, over, sum) =
  Format.fprintf ppf "@[<v>%a@,%s, experts over %d%s@]" pp_experts c
    (if Option.is_some init then "an init" else "no init")
    over
    (if sum then ", ~sum:true" else "")

(* A Q4_K stack routes as every format's does ({!experts_law}), from an init
   too, with its experts whole or split over devices, the product closed or
   asked for its sum and closed after: each row within the bound of its product,
   summed from its row of the init, and a row out of range its row of the
   init. *)
let q4_k_routed_law ((_, w, ids, X { at; x }), init, over, sum) =
  let lead, n, _ = dims w in
  let e = lead.(0) and p = Nx.numel ids in
  let id = Nx.to_array ids in
  cover_q4_k w;
  cover "no position" (p = 0);
  cover "fewer positions than experts" (0 < p && p < e);
  cover "as many positions as experts or more" (e > 0 && p >= e);
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int e) id);
  cover "an init" (Option.is_some init);
  cover "experts split over devices" (over > 1);
  cover "experts split over devices, asked for the sum" (over > 1 && sum);
  cover "experts whole, asked for the sum" (over = 1 && sum);
  let shape = Array.append (Nx.shape ids) [| n |] in
  let run (type d) (module S : Nx.Devices with type d = d) =
    let on t = Nx.place S.on t in
    let w = Nx_quant.place (if over = 1 then S.on else S.split ~axis:0) w in
    let init =
      Option.map
        (fun i -> on (Nx.cast (Nx.dtype x) (Nx.create Nx.float64 shape i)))
        init
    in
    let y = Nx_quant.apply_experts ?init ~sum ~ids:(on ids) w (on x) in
    let y = Nx.place (Nx.Placement.closed (Nx.placement y)) y in
    equal ~msg:"shape" (array int) shape (Nx.shape y);
    (Option.map flat64 init, flat64 y)
  in
  let init, got =
    match over with
    | 4 -> run (module Mem)
    | 2 -> run (module Mem_two)
    | _ -> run (module Nx.Host : Nx.Devices with type d = Nx.host)
  in
  routed_rows ?init ~at w ids x got

(* A Q4_K stack's product staged by a pass-through interpretation that reaches
   every operation, as a compiler stages it, reads the whole stack, where the
   call computed now gathers the matrices its ids name; staged by one whose rule
   computes each operation now, it gathers. Either has the bits of the call
   computed now, up to a NaN's sign and payload. *)
let q4_k_staged_law ((_, w, ids, X { x; _ }), init, _, sum) =
  let lead, n, _ = dims w in
  let e = lead.(0) and p = Nx.numel ids in
  let id = Nx.to_array ids in
  cover "no position" (p = 0);
  cover "fewer positions than experts" (0 < p && p < e);
  cover "as many positions as experts" (e > 0 && p = e);
  cover "more positions than experts" (p > e);
  cover "a repeated id"
    (List.length (List.sort_uniq compare (Array.to_list id)) < p);
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int e) id);
  cover "an init" (Option.is_some init);
  List.iter
    (fun name -> cover (name ^ " rows") (D.name (Nx.dtype x) = name))
    [ "float32"; "bfloat16"; "float16" ];
  let shape = Array.append (Nx.shape ids) [| n |] in
  let init =
    Option.map
      (fun i -> Nx.cast (Nx.dtype x) (Nx.create Nx.float64 shape i))
      init
  in
  let now = Nx_quant.apply_experts ?init ~sum ~ids w x in
  let staged =
    passing Extent (fun i ->
        unheld i (Nx_quant.apply_experts ?init ~sum ~ids w x))
  in
  let computed =
    Nx.Prim.interpret ~name:"test.now" Extent
      (fun _ ~by op -> Nx.Prim.eval ~by op)
      (fun _ -> Nx_quant.apply_experts ?init ~sum ~ids w x)
  in
  equal ~msg:"staged" (array int64) (product_bits now) (product_bits staged);
  equal ~msg:"computed now in an interpretation" (array int64)
    (product_bits now) (product_bits computed)

(* Where an expert product's weight lies: split along an axis over four, three
   or two devices, or cut along [n] over a mesh axis of two with copies along
   the other. *)
type expert_cut = Split of { axis : int; over : int } | Mesh_n

let pp_expert_cut ppf = function
  | Split { axis; over } -> Format.fprintf ppf "axis %d over %d" axis over
  | Mesh_n -> Format.pp_print_string ppf "n over a mesh axis"

(* Where the ids and the input lie: whole on every device, split along their
   first axis, or, beside a weight cut along [k], the ids whole and the input
   cut along [k] as the weight is. *)
type routed = On_each | Split_rows | Cut_along_k

let pp_routed ppf = function
  | On_each -> ()
  | Split_rows -> Format.pp_print_string ppf ", ids and x split"
  | Cut_along_k -> Format.pp_print_string ppf ", x cut along k"

(* A weight's cut, where its ids and input lie, whether an MXFP4 weight cut
   along [k] keeps its scales whole on every device, and the product, MXFP4
   three times in five where {!experts} draws it four times in five, so a
   GGUF weight cut along [k] has cases in every run. The interface says
   nothing of where a weight of no values cut along [k] is read, so an input
   cut alike goes with a weight of values alone. *)
let cut_experts =
  let open Gen in
  let cut =
    let+ axis = frequency [ (1, constant 0); (1, constant 1); (3, constant 2) ]
    and+ over = of_list [ 2; 3; 4 ] in
    Split { axis; over }
  in
  let* c = frequency [ (6, cut); (1, constant Mesh_n) ] in
  let* ((_, w, _, _) as e) =
    draw_experts ~format:(frequency [ (1, mxfp4); (1, format) ]) ()
  in
  let along_k = match c with Split { axis = 2; _ } -> true | _ -> false in
  let values = Array.fold_left ( * ) 1 (Nx_quant.shape w) > 0 in
  let+ routed =
    frequency
      ([ (2, constant On_each); (1, constant Split_rows) ]
      @ if along_k && values then [ (2, constant Cut_along_k) ] else [])
  and+ scales_whole =
    if along_k then frequency [ (2, constant true); (1, constant false) ]
    else constant false
  in
  (c, routed, scales_whole, e)

(* [apply_experts] with [w] at [c], its scales whole on every device where
   [scales_whole], and [ids] and [x] where [routed] puts them: its values at
   float64, its bits, where it lies and the placement [c] gives with every
   axis whole. *)
let experts_at ?(routed = On_each) ?(scales_whole = false) ?(w_whole = false)
    c w ids x =
  let at (module S : Nx.Devices) p =
    let p = if w_whole then S.on else p in
    let rows t =
      Nx.place (if Nx.ndim t > 0 then S.split ~axis:0 else S.on) t
    in
    let ids, x =
      match routed with
      | On_each -> (Nx.place S.on ids, Nx.place S.on x)
      | Split_rows -> (rows ids, rows x)
      | Cut_along_k ->
          (Nx.place S.on ids, Nx.place (S.split ~axis:(Nx.ndim x - 1)) x)
    in
    let w =
      match Nx_quant.place p w with
      | Mxfp4 { codes; scales } when scales_whole ->
          Nx_quant.mxfp4 ~scales:(Nx.place S.on scales) codes
      | w -> w
    in
    let y = Nx_quant.apply_experts ~ids w x in
    let pp = Format.asprintf "%a" Nx.Placement.pp in
    ( flat64 y,
      product_bits y,
      pp (Nx.placement y),
      pp Nx.Placement.(closed (uncut p)) )
  in
  match c with
  | Split { axis; over = 4 } -> at (module Mem) (Mem.split ~axis)
  | Split { axis; over = 3 } -> at (module Mem_three) (Mem_three.split ~axis)
  | Split { axis; _ } -> at (module Mem_two) (Mem_two.split ~axis)
  | Mesh_n -> at (module Mem) (Nx.Placement.mesh mesh [ (1, [ "b" ]) ])

(* A weight at any placement, with ids and input whole, split along their
   first axis, or the input cut along [k] as the weight is, gives rows within
   their bound, the same on every run, where each operation reads its
   operands where they lie. Ids and input split along their positions give
   each device its own rows, with the bits they have whole where the weight
   is not cut along [k], unless the weight is cut along its experts: the
   ids are then read whole, which raises. Cut along its experts, a weight
   gives the bits it gives whole. Cut along its experts or along [k], its
   product lies whole on every
   device. Cut along [k] over [t] devices, a weight of [b] blocks computes by
   partials where [t] divides [b], and an MXFP4 weight read where it lies, its
   scales whole on every device, where [t] divides its [k / 2] bytes; any
   other cut splits a block, which is read whole, and raises. *)
let cut_experts_law (c, routed, scales_whole, (_, w, ids, X { at; x })) =
  let lead, n, k = dims w in
  let split = routed = Split_rows in
  cover "ids and input split" (split && Nx.dim 0 ids > 1);
  cover "ids split, one input row for every position"
    (split && Nx.dim 0 ids > 1 && Nx.dim 0 x = 1);
  let mxfp4 = format_of w = Mxfp4 in
  let along_n = match c with Split { axis = 1; _ } -> true | _ -> false in
  cover "an MXFP4 weight split along n" (mxfp4 && along_n);
  cover "a GGUF weight split along n" ((not mxfp4) && along_n);
  cover "a weight split along n with an empty window"
    (along_n && match c with Split { over; _ } -> n < over | Mesh_n -> false);
  cover "a weight split along experts" (c = Split { axis = 0; over = 4 });
  let along_experts =
    match c with Split { axis = 0; _ } -> true | Split _ | Mesh_n -> false
  in
  cover "a weight split along experts over two"
    (c = Split { axis = 0; over = 2 });
  cover "experts split in tiles of unequal extents"
    (match c with
    | Split { axis = 0; over } -> lead.(0) mod over <> 0
    | Split _ | Mesh_n -> false);
  cover "a weight cut along n over a mesh" (c = Mesh_n);
  cover "a weight cut along n beside ids and input whole"
    (along_n && not split);
  let values = Array.fold_left ( * ) 1 (Nx_quant.shape w) > 0 in
  let wide = match Nx.dtype x with D.Float64 -> true | _ -> false in
  let in_place = mxfp4 && not wide in
  let blocks = k / block_values (format_of w) in
  (* Cut along [k] over [t] devices, a weight of [b] blocks is read where it
     lies where [t] divides [b], and an MXFP4 one whose scales lie whole,
     read in place or of one block, where [t] divides its [k / 2] bytes of
     codes. Any other weight with values splits a block where the product
     reads it, as {!Nx_quant.apply} does, and raises. *)
  let along_k, t =
    match c with
    | Split { axis = 2; over } -> (true, over)
    | Split _ | Mesh_n -> (false, 1)
  in
  let kept =
    blocks mod t = 0
    || (mxfp4 && scales_whole && k / 2 mod t = 0 && (in_place || blocks = 1))
  in
  let raises = along_k && values && not kept in
  cover "a weight cut along k whose tiles divide the blocks"
    (along_k && values && blocks mod t = 0);
  cover "an MXFP4 weight cut along k at its blocks"
    (along_k && values && mxfp4 && blocks mod t = 0);
  cover "an MXFP4 weight cut inside its blocks, its scales whole"
    (along_k && values && in_place && scales_whole && blocks mod t <> 0
   && k / 2 mod t = 0);
  cover "an MXFP4 weight cut inside its bytes"
    (along_k && values && k / 2 mod t <> 0);
  cover "a weight cut along k beside an input cut alike"
    (along_k && values && kept && routed = Cut_along_k);
  cover "a weight cut along k that raises" raises;
  let run () = experts_at ~routed ~scales_whole c w ids x in
  let computes run (got, b, lies, uncut) =
    routed_rows ~at w ids x got;
    let _, b', _, _ = run () in
    equal ~msg:"a second run" (array int64) b b';
    if (along_experts || along_k) && not split then
      equal ~msg:"where the result lies" string uncut lies;
    if along_experts || (split && not along_k) then
      equal ~msg:"the whole weight's bits" (array int64)
        (product_bits (Nx_quant.apply_experts ~ids w x))
        b
  in
  (* The ids and the input split along their positions beside a weight
     whole on each device: each device computes its own rows, the whole's
     bits. Ids of several axes, or an input row shared by every position,
     cut into windows of unequal extents do not flatten where they lie and
     may be read whole, which raises naming the operand, as may a weight cut
     over the devices that split the positions, which meet in no tile. *)
  let over = match c with Split { over; _ } -> over | Mesh_n -> 4 in
  let flat =
    (Nx.ndim ids = 1 || Nx.dim 0 ids mod over = 0)
    && (Nx.dim 0 x = Nx.dim 0 ids || Nx.dim 0 x mod over = 0)
  in
  let some = Array.fold_left ( * ) 1 (Nx.shape ids) > 0 in
  cover "ids of several axes split" (split && Nx.ndim ids > 1 && flat);
  cover "ids and input split, flattened where they lie" (split && some && flat);
  let refused = function
    | Invalid_argument m as e ->
        Exn.invalid_arg ~sub:" lies at " e
        && List.exists
             (fun n -> String.ends_with ~suffix:("(Placement.on s) " ^ n) m)
             [ "ids"; "x"; "w" ]
    | _ -> false
  in
  let tolerant run =
    match run () with
    | got -> computes run got
    | exception e when refused e -> ()
  in
  if split then begin
    let whole () = experts_at ~routed ~w_whole:true c w ids x in
    if flat then begin
      let got, b, _, _ = whole () in
      routed_rows ~at w ids x got;
      equal ~msg:"the whole's bits, the weight whole" (array int64)
        (product_bits (Nx_quant.apply_experts ~ids w x))
        b
    end
    else tolerant whole;
    if not raises then tolerant run
  end
  else if raises then read_whole run
  else computes run (run ())

(* [apply_experts] of {!experts_of}'s case of 3072 inputs, 96 blocks of 32
   values and 12 of 256, with its weight at [p], the ids whole on each device
   of [S] and the input at [xp]: rows within their bound, the same bits on
   every run, whole on each device. *)
let cut_along_k (module S : Nx.Devices) p xp format =
  let w, ids, x = experts_of ~k:3072 format in
  let run () =
    let ids = Nx.place S.on ids and x = Nx.place xp x in
    let y = Nx_quant.apply_experts ~ids (Nx_quant.place p w) x in
    (flat64 y, product_bits y, Nx.placement y)
  in
  let got, b, lies = run () in
  routed_rows ~at:f32 w ids x got;
  let _, b', _ = run () in
  equal ~msg:"a second run" (array int64) b b';
  equal ~msg:"where the result lies" (placement ()) S.on lies

(* [apply_experts] of {!experts_of}'s case with its weight at [p] and the
   ids and input whole on each device: rows within their bound, the same on
   every run. *)
let placed_experts p format =
  let w, ids, x = experts_of format in
  let run () =
    let on t = Nx.place Mem.on t in
    let y = Nx_quant.apply_experts ~ids:(on ids) (Nx_quant.place p w) (on x) in
    (flat64 y, product_bits y)
  in
  let got, b = run () in
  routed_rows ~at:f32 w ids x got;
  equal ~msg:"a second run" (array int64) b (snd (run ()))

(* An MXFP4 weight of [b] blocks, behind a leading axis or not, its codes
   cut along [k] over [t] devices and its scales whole on each, applied to
   a float32 [x] whole on each device or cut along [k]. Three tiles against
   four and five blocks are the cases whose [k / 2] bytes the tiles do not
   divide. *)

let whole_scales =
  let open Gen in
  with_pp
    (fun ppf (t, b, lead, cut_x) ->
      Format.fprintf ppf "%d blocks%s over %d devices, x %s" b
        (if lead then " behind a leading axis" else "")
        t
        (if cut_x then "cut along k" else "whole"))
    (let+ t = of_list [ 2; 3; 4 ]
     and+ b = of_list [ 1; 2; 3; 4; 5; 90 ]
     and+ lead = bool
     and+ cut_x = bool in
     (t, b, lead, cut_x))

(* Read where it lies, the product reads the codes where they lie where [t]
   divides [k / 2], their bytes: the result within its bound, the same on
   every run, whole on each device. Otherwise a block's codes are read
   whole, which raises. *)
let whole_scales_law (t, b, lead, cut_x) =
  let k = b * 32 in
  let reads = k / 2 mod t = 0 in
  cover "tiles that divide k / 2 but not the blocks" (reads && b mod t <> 0);
  cover "tiles that divide the blocks" (b mod t = 0);
  cover "tiles that do not divide k / 2" (not reads);
  cover "one block" (b = 1);
  cover "x cut along k" cut_x;
  let w =
    random_weight (Array.append (if lead then [| 2 |] else [||]) [| 3; k |])
  in
  let codes, scales =
    match w with
    | Nx_quant.Mxfp4 { codes; scales } -> (codes, scales)
    | _ -> failf "not an MXFP4 weight"
  in
  let r = Nx.ndim codes in
  let x = random_floats [| 3; k |] in
  let run (module S : Nx.Devices) =
    let wp =
      Nx_quant.mxfp4 ~scales:(Nx.place S.on scales)
        (Nx.place (S.split ~axis:(r - 1)) codes)
    in
    let xp = Nx.place (if cut_x then S.split ~axis:1 else S.on) x in
    let apply () = Nx_quant.apply wp xp in
    if not reads then read_whole apply
    else
      let y = apply () in
      applied ~at:f32 w x y;
      equal ~msg:"where it lies" (placement ()) S.on (Nx.placement y);
      equal ~msg:"a second run" (array int64) (product_bits y)
        (product_bits (apply ()))
  in
  match t with
  | 2 -> run (module Mem_two)
  | 3 -> run (module Mem_three)
  | _ -> run (module Mem)

(* The message of the call [fn] over a weight cut along [k] so that a device
   lacks part of a block or its scale, the part read whole lying at [p]. *)
let split_blocks fn p =
  Invalid_argument
    (Format.asprintf
       "%s: w lies at %a and is read at on [m0; m1; m2; m3]; \
        Nx_quant.place (Placement.on s) w"
       fn Nx.Placement.pp p)

(* Composites. Each function computes by other operations over values it
   derives from its arguments; a refusal names the argument, where it
   lies, and the placement that resolves it. *)

(* The placements of a value of rank [r] over {!Mem}: whole, split along an
   axis, cut along an axis over either axis of the mesh, and along two
   axes over both. *)
let candidates r =
  let axes = List.init r Fun.id in
  let cut l = Nx.Placement.mesh mesh l in
  (Mem.on :: List.map (fun axis -> Mem.split ~axis) axes)
  @ List.concat_map
      (fun a -> [ cut [ (a, [ "a" ]) ]; cut [ (a, [ "b" ]) ] ])
      axes
  @ List.concat_map
      (fun a ->
        List.filter_map
          (fun b ->
            if a = b then None else Some (cut [ (a, [ "a" ]); (b, [ "b" ]) ]))
          axes)
      axes

type composite = Dequant | Apply | Take | Quantize | Experts

let composite_name = function
  | Dequant -> "Nx_quant.dequant"
  | Apply -> "Nx_quant.apply"
  | Take -> "Nx_quant.take"
  | Quantize -> "Nx_quant.quantize_q8_0"
  | Experts -> "Nx_quant.apply_experts"

(* Each composite's arguments with their ranks, and a run that checks its
   result against the host's, the arguments placed by name. *)
let composite_case f c =
  let k = 256 in
  let w2 = random_weight ~format:f [| 3; k |] in
  let x = random_floats [| 2; k |] in
  let p = Nx.create Nx.int64 [| 4 |] [| 2L; 0L; 1L; 2L |] in
  let w3, ids, xe = experts_of ~k f in
  let weight (get : string -> Mem.d Nx.Placement.t) w =
    Nx_quant.place (get "w") w
  in
  let bits32 t = bits (Nx.cast Nx.float32 t) in
  match c with
  | Dequant ->
      ( [ ("w", 2) ],
        fun get ->
          equal (array int64)
            (bits (Nx_quant.dequant Nx.float32 w2))
            (bits (Nx_quant.dequant Nx.float32 (weight get w2))) )
  | Apply ->
      ( [ ("w", 2); ("x", 2) ],
        fun get ->
          applied ~at:f32 w2 x
            (Nx_quant.apply (weight get w2) (Nx.place (get "x") x)) )
  | Take ->
      ( [ ("w", 2); ("p", 1) ],
        fun get ->
          let p' = Nx.place (get "p") p in
          let t = Nx_quant.take ~axis:0 p' (weight get w2) in
          equal (array int64)
            (bits (Nx_quant.dequant Nx.float32 (Nx_quant.take ~axis:0 p w2)))
            (bits (Nx_quant.dequant Nx.float32 (Nx_quant.place Mem.on t))) )
  | Quantize ->
      ( [ ("x", 2) ],
        fun get ->
          let q = Nx_quant.quantize_q8_0 x in
          let q' = Nx_quant.quantize_q8_0 (Nx.place (get "x") x) in
          equal (array int64)
            (bits32 (Nx_quant.dequant Nx.float32 q))
            (bits32 (Nx_quant.dequant Nx.float32 q')) )
  | Experts ->
      ( [ ("w", 3); ("ids", 1); ("x", 2) ],
        fun get ->
          let y =
            Nx_quant.apply_experts
              ~ids:(Nx.place (get "ids") ids)
              (weight get w3)
              (Nx.place (get "x") xe)
          in
          routed_rows ~at:f32 w3 ids xe (flat64 y) )

let composites =
  let open Gen in
  with_pp
    (fun ppf (f, c, at) ->
      Format.fprintf ppf "%s of %a, %a" (composite_name c) pp_format f
        (Format.pp_print_list
           ~pp_sep:(fun ppf () -> Format.pp_print_string ppf ", ")
           (fun ppf (name, p) ->
             Format.fprintf ppf "%s at %a" name Nx.Placement.pp p))
        at)
    (let* f = format in
     let* c = of_list [ Dequant; Apply; Take; Quantize; Experts ] in
     let args, _ = composite_case f c in
     let place (name, r) = map (fun p -> (name, p)) (of_list (candidates r)) in
     let+ at =
       List.fold_right
         (fun arg rest ->
           let+ a = place arg and+ rest = rest in
           a :: rest)
         args (constant [])
     in
     (f, c, at))

(* Following each refusal's remedy, each composite over arguments placed
   anywhere computes its host result, within its bound for a product. *)
let composites_law (f, c, at) =
  let args, run = composite_case f c in
  let calls = ref 0 in
  let run get =
    incr calls;
    run get
  in
  let candidates name = candidates (List.assoc name args) in
  remedied ~by:(composite_name c) ~candidates at run;
  cover "a refusal followed" (!calls > 1);
  cover "computed where placed" (!calls = 1);
  cover "the ids refused" (c = Experts && !calls > 1);
  cover "a product refused" (c = Apply && !calls > 1)

(* Structure *)

(* Biased products *)

(* [x] at [dt] by [w] from [init], as Nx.contract sums from an init over the
   decoded weight: at float32, rounded once to [dt]. [x] has [w]'s leading axes,
   its batch axes, or none, when they are [w]'s own free axes. *)
let biased_product dt w x init =
  let f32 = Nx.float32 in
  let lead = Nx.ndim (Nx_quant.dequant f32 w) - 2 in
  let names = String.concat " " (List.init lead (Printf.sprintf "w%d")) in
  let xs = if Nx.ndim x = 2 then "" else names in
  Nx.cast dt
    (Nx.contract f32 ~init:(Nx.cast f32 init)
       (Nx.Pattern.v
          (Printf.sprintf "%s m k, %s n k -> %s m n | k" xs names names))
       (Nx.cast f32 x) (Nx_quant.dequant f32 w))

(* The dtypes below the accumulator's, where a second rounding shows. *)
let narrow =
  let at dtype = F { dtype; round = D.of_float dtype } in
  [ at Nx.bfloat16; at Nx.float16 ]

(* Asked for their sum, [apply] and [apply_experts] over a weight cut along [k],
   or the experts, keep it; closed, it has the bits of the product closed by
   default at float32, whose terms round nothing. *)

(* nx.mli: a closed sum of [t] terms is within the product's bound plus [γ(t, u)
   Σ|term|], [u] the result dtype's unit roundoff. Over a [k] cut four ways,
   rows of bfloat16 that share a Q4_K weight's matrices, each 256 ones, 255 [-1]
   and a [-0.5], then zeros, by a weight whose values are all 1: the terms 256
   and [-255.5] round to 256 and [-256], whose sum 0 is 0.5 from the product,
   past three times its bound, [3 γ(1025, 2^-23) 511.5], about 0.19, and within
   [γ(4, 2^-8) 512], about 8.1, of it. *)
let test_q4_k_closing () =
  let block =
    le16 0x3C00 @ le16 0 @ repeat 4 [ 1 ] @ repeat 4 [ 0 ] @ repeat 4 [ 1 ]
    @ repeat 128 [ 0x11 ]
  in
  let w = weight_of Q4_K [| 2; 4 * 144 |] (Array.of_list (repeat 8 block)) in
  let value i =
    if i < 256 then 1.
    else if i = 511 then -0.5
    else if i < 512 then -1.
    else 0.
  in
  let x =
    Nx.cast Nx.bfloat16
      (Nx.init Nx.float32 [| 3; 1024 |] (fun i -> value i.(1)))
  in
  let sum = Nx.Placement.partial (Nx.Mesh.v Mem.v [ ("x", 4) ]) [ "x" ] [] in
  let y =
    staged (fun () ->
        Nx_quant.apply ~sum:true
          (Nx_quant.place (Mem.split ~axis:1) w)
          (Nx.place Mem.on x))
  in
  equal ~msg:"where" (placement ()) sum (Nx.placement y);
  let y = Nx.place (Nx.Placement.closed sum) y in
  let expected, bound, _ = product w x in
  let flat t = Nx.reshape [| -1 |] (Nx.cast Nx.float64 t) in
  let bf16 = List.hd narrow in
  let closing = gamma 4 (Float.ldexp 1. (-8)) *. 512. in
  agrees ~centred:true ~closing ~at:bf16 ~k:1024 (flat expected) (flat bound)
    (flat y)

(* Refusals *)

(* [refused ~by f] checks that [f ()] raises [Invalid_argument] naming [by]. *)
let refused ~by f = raises_match (Exn.invalid_arg ~sub:(by ^ ": ")) f
let ignored f () = ignore (f ())
let zeros = Nx.zeros Nx.uint8

(* Kernels that decline what the products need: nx.cpu, declining a contraction
   with a block scale, or a segmented one. *)
module No_scales = struct
  include Nx_cpu

  let name = "nx.test"

  let contract ~batch ~contracting ~segments ~acc ~dst ~init
      (a : Nx_kernel.operand) (b : Nx_kernel.operand) =
    match (a.scale, b.scale) with
    | None, None ->
        Nx_cpu.contract ~batch ~contracting ~segments ~acc ~dst ~init a b
    | _ -> Nx_array.Declined
end

module No_segments = struct
  include Nx_cpu

  let name = "nx.test"

  let contract ~batch ~contracting ~segments ~acc ~dst ~init a b =
    match segments with
    | None -> Nx_cpu.contract ~batch ~contracting ~segments ~acc ~dst ~init a b
    | Some _ -> Nx_array.Declined
end

module Unscaled =
  (val Nx.devices ~kernels:(module No_scales) [ Nx_support.memory 0 ])

module Unsegmented =
  (val Nx.devices ~kernels:(module No_segments) [ Nx_support.memory 0 ])

(* Groups *)

(* Over a cut [k] several devices hold an expert, each over its window of [k],
   and the first of them alone adds [init]; so do the terms of an [x] that is a
   sum. An id that names no expert takes [init] in the first term. Q8_0 blocks
   whose greatest magnitude is 127 hold their integers, so every sum of the case
   is exact. [init_once ~matrix] reads the product by [Nx_quant.apply_experts],
   or where [matrix] by [Nx.matmul_segments] of a matrix's exchange. *)
let init_once ~matrix =
  let product ~init ~ids w x =
    if matrix then
      Nx.matmul_segments ~sum:true ~init ids x
        (Nx.swapaxes 1 2 (Nx_quant.matrix Nx.float32 w))
    else Nx_quant.apply_experts ~sum:true ~init ~ids w x
  in
  let closed y =
    bits (Nx.place Nx.Placement.(closed (uncut (Nx.placement y))) y)
  in
  let cut (type d) (module S : Nx.Devices with type d = d)
      (at : d Nx.Placement.t) w ids x init =
    let on v = Nx.place S.on v in
    closed (product ~init:(on init) ~ids:(on ids) (Nx_quant.place at w) (on x))
  in
  (* [x] as the sum of its halves, a term on each device along [terms], beside
     the experts cut along [experts]. *)
  let summed ~terms ~experts w ids x init =
    let on v = Nx.place Mem.on v in
    let half = Nx.mul_s x 0.5 and eye = Nx.eye Nx.float32 64 in
    let x =
      Nx.matmul ~sum:true
        (Nx.place
           (Nx.Placement.mesh mesh [ (1, [ terms ]) ])
           (Nx.concatenate ~axis:1 [ half; half ]))
        (Nx.place
           (Nx.Placement.mesh mesh [ (0, [ terms ]) ])
           (Nx.concatenate ~axis:0 [ eye; eye ]))
    in
    closed
      (product ~init:(on init) ~ids:(on ids)
         (Nx_quant.place (Nx.Placement.mesh mesh [ (0, [ experts ]) ]) w)
         x)
  in
  [
    ("k cut", cut (module Mem_two) (Mem_two.split ~axis:2));
    ( "the experts and k cut over a mesh",
      cut (module Mem) (Nx.Placement.mesh mesh [ (0, [ "a" ]); (2, [ "b" ]) ])
    );
    ( "k and the experts cut over a mesh",
      cut (module Mem) (Nx.Placement.mesh mesh [ (0, [ "b" ]); (2, [ "a" ]) ])
    );
    ("x a sum beside cut experts", summed ~terms:"a" ~experts:"b");
    ( "x a sum over the minor mesh axis beside cut experts",
      summed ~terms:"b" ~experts:"a" );
  ]

let init_once_law (_, asked) =
  let w =
    Nx_quant.quantize_q8_0
      (Nx.init Nx.float32 [| 2; 2; 64 |] (fun i ->
           if i.(2) mod 32 = 0 then 127.
           else Float.of_int (((i.(0) + (3 * i.(1)) + i.(2)) mod 5) - 2)))
  in
  let ids = Nx.create Nx.int64 [| 4 |] [| 1L; 0L; 2L; -1L |] in
  let x =
    Nx.init Nx.float32 [| 4; 64 |] (fun i ->
        Float.of_int (((i.(0) + i.(1)) mod 3) - 1))
  in
  let init =
    Nx.init Nx.float32 [| 4; 2 |] (fun i ->
        Float.of_int ((1000 * (i.(0) + 1)) + i.(1)))
  in
  equal (array int64)
    (bits (Nx_quant.apply_experts ~init ~ids w x))
    (asked w ids x init)

let placement_group =
  group "placement"
    [
      prop ~count:300
        "a weight placed anywhere gives the host's values and a product \
         within its bound, the same on every run, lying where the interface \
         says, or raises where a cut along k splits blocks"
        placed placement_law;
      (* MXFP4 codes whole on each device beside scales cut along k: a
         device past the first tile holds codes without their scales, so the
         call raises naming the placement that puts the weight whole. *)
      cases "MXFP4 scales cut apart from their codes raise at the call"
        ~id:(fun (blocks, call) ->
          Printf.sprintf "%d blocks, %s" blocks
            (match call with `Dequant -> "dequant" | `Apply -> "apply"))
        [ (1, `Dequant); (2, `Dequant); (1, `Apply) ]
        (fun (blocks, call) ->
          let k = blocks * 32 in
          let codes, scales =
            match parts (random_weight [| 2; k |]) with
            | [ c; s ] -> (c, s)
            | _ -> fail "an MXFP4 weight has codes and scales"
          in
          let w =
            Nx_quant.mxfp4
              ~scales:(Nx.place (Mem.split ~axis:1) scales)
              (Nx.place Mem.on codes)
          in
          match call with
          | `Dequant ->
              raises
                (split_blocks "Nx_quant.dequant" (Mem.split ~axis:1))
                (fun () -> Nx_quant.dequant Nx.float32 w)
          | `Apply ->
              let x =
                Nx.cast Nx.float64 (Nx.place Mem.on (random_floats [| 3; k |]))
              in
              raises
                (split_blocks "Nx_quant.apply" (Mem.split ~axis:1))
                (fun () -> Nx_quant.apply w x));
      (* A cut along k inside the blocks raises at the call, before any
         block is decoded, naming the placement that puts the weight whole:
         one block of each format over two devices, three over two, and two
         over four. *)
      cases "a cut along k inside the blocks raises at the call"
        ~id:(fun (f, blocks, c, call) ->
          Format.asprintf "%s of %d blocks at %a, %s" (format_name f) blocks
            pp_cut c
            (match call with
            | `Dequant -> "dequant"
            | `Apply -> "apply at float64"
            | `Apply_in_place -> "apply at float32"
            | `Experts -> "apply_experts"))
        (List.concat_map
           (fun f ->
             List.map
               (fun (blocks, tiles, call) ->
                 (f, blocks, Cut { axis = 1; tiles }, call))
               [ (1, 2, `Dequant); (3, 2, `Apply); (2, 4, `Experts) ])
           formats
        (* MXFP4 read where it lies, at float32: each of four devices holds half
           a block's codes, and the scales are read whole. *)
        @ [ (Mxfp4, 2, Cut { axis = 1; tiles = 4 }, `Apply_in_place) ])
        (fun (f, blocks, c, call) ->
          let k = blocks * block_values f in
          let w = random_weight ~format:f [| 2; k |] in
          let wp = Nx_quant.place (at c) w in
          let named fn = split_blocks fn (at c) in
          match call with
          | `Dequant ->
              raises (named "Nx_quant.dequant") (fun () ->
                  Nx_quant.dequant Nx.float32 wp)
          | `Apply ->
              let x = Nx.place Mem.on (random_floats [| 3; k |]) in
              let x = Nx.cast Nx.float64 x in
              raises (named "Nx_quant.apply") (fun () -> Nx_quant.apply wp x)
          | `Apply_in_place ->
              let x = Nx.place Mem.on (random_floats [| 3; k |]) in
              raises (named "Nx_quant.apply") (fun () -> Nx_quant.apply wp x)
          | `Experts ->
              let e = random_weight ~format:f [| 2; 2; k |] in
              let ep = Nx_quant.place (at (Cut { axis = 2; tiles = 4 })) e in
              let ids =
                Nx.place Mem.on (Nx.create Nx.int64 [| 3 |] [| 0L; 1L; 0L |])
              in
              let x =
                Nx.cast Nx.float64 (Nx.place Mem.on (random_floats [| 3; k |]))
              in
              raises
                (split_blocks "Nx_quant.apply_experts"
                   (at (Cut { axis = 2; tiles = 4 })))
                (fun () -> Nx_quant.apply_experts ~ids ep x));
      (* An input of several leading axes cut along one of them, in
         windows of equal or unequal extents, the longest or not, one row
         for every position or one for several: its rows are gathered where
         they lie, and the product has the bits it has whole. *)
      cases "an input cut along a leading axis gives the bits it gives whole"
        ~id:(fun (f, ids, xs, axis) ->
          Format.asprintf "%s, ids %a, x %a cut along axis %d" (format_name f)
            pp_shape ids pp_shape xs axis)
        (List.concat_map
           (fun f ->
             List.map
               (fun (ids, xs, axis) -> (f, ids, xs, axis))
               [
                 ([| 2; 4 |], [| 2; 4 |], 1);
                 ([| 2; 3 |], [| 2; 3 |], 1);
                 ([| 3; 2 |], [| 3; 2 |], 0);
                 ([| 3; 2 |], [| 3; 1 |], 0);
                 ([| 2; 2; 3 |], [| 2; 1; 3 |], 2);
                 ([| 2; 4 |], [| 2; 4 |], 0);
                 ([| 4; 3 |], [| 4; 3 |], 0);
                 ([| 3; 4 |], [| 3; 4 |], 0);
                 ([| 2; 3; 4 |], [| 2; 3; 4 |], 1);
               ])
           [ Mxfp4; Q8_0 ])
        (fun (f, s, xs, axis) ->
          let k = 64 in
          let w = random_weight ~format:f [| 3; 4; k |] in
          let p = Array.fold_left ( * ) 1 s in
          let ids =
            Nx.create Nx.int64 s
              (Array.init p (fun i -> Int64.of_int ((i * 2 mod 5) - 1)))
          in
          let x = random_floats (Array.append xs [| k |]) in
          let module S = Mem_two in
          let y =
            Nx_quant.apply_experts ~ids:(Nx.place S.on ids)
              (Nx_quant.place S.on w)
              (Nx.place (S.split ~axis) x)
          in
          equal (array int64)
            (product_bits (Nx_quant.apply_experts ~ids w x))
            (product_bits y));
      (* Two blocks of 32 values over four devices: each holds half a
         block's codes, and the scales, one per block, are read whole. *)
      test "an MXFP4 weight cut inside its blocks raises from its product"
        (fun () ->
          let w = Nx_quant.place (Mem.split ~axis:1) (random_weight [| 2; 64 |])
          and x = Nx.place Mem.on (random_floats [| 3; 64 |]) in
          raises
            (split_blocks "Nx_quant.apply" (Mem.split ~axis:1))
            (fun () -> Nx_quant.apply w x));
      prop ~count:200
        "a composite's refusal names the caller's argument and the place \
         that resolves it"
        composites composites_law;
      prop
        "an MXFP4 weight's codes cut along k, its scales whole, apply where \
         they lie where the tiles divide k / 2, and raise otherwise"
        whole_scales whole_scales_law;
      cases "a weight quantised where it lies has the host's bytes"
        ~id:(fun (n, _) -> n)
        [
          ("cut along n", Mem.split ~axis:0);
          ("cut along k at its blocks", Mem.split ~axis:1);
          ("whole on each device", Mem.on);
        ]
        (fun (_, p) ->
          let x = random_floats [| 8; 128 |] in
          let w = Nx_quant.quantize_q8_0 (Nx.place p x) in
          equal (array int)
            (blocks_of (Nx_quant.quantize_q8_0 x))
            (blocks_of w));
      prop ~count:300
        "a cut along n, or along k where its tiles divide the blocks, decodes \
         each block once, and a cut along k raises otherwise"
        work work_law;
      prop ~count:600
        "experts at any placement give rows within their bound, the same on \
         every run, or raise where an operation reads a cut axis whole"
        (Gen.with_pp
           (fun ppf (c, routed, scales_whole, e) ->
             Format.fprintf ppf "@[<v>%a@,at %a%a%s@]" pp_experts e
               pp_expert_cut c pp_routed routed
               (if scales_whole then ", scales whole" else ""))
           cut_experts)
        cut_experts_law;
      cases
        "experts split along their experts give the whole weight's bits, whole \
         on each device"
        ~id:(fun (f, e, t) ->
          Printf.sprintf "%s, %d experts over %d" (format_name f) e t)
        (List.concat_map
           (fun f -> [ (f, 4, 4); (f, 5, 4); (f, 3, 4); (f, 3, 2) ])
           formats)
        (fun (format, e, t) ->
          let w, ids, x = experts_of ~e format in
          let at (module S : Nx.Devices) =
            let on v = Nx.place S.on v in
            let run p =
              Nx_quant.apply_experts ~ids:(on ids) (Nx_quant.place p w) (on x)
            in
            let y = run (S.split ~axis:0) in
            equal ~msg:"the bits" (array int64) (product_bits (run S.on))
              (product_bits y);
            equal ~msg:"where the result lies" (placement ()) S.on
              (Nx.placement y)
          in
          if t = 4 then at (module Mem) else at (module Mem_two));
      (* The experts over the mesh's axis [a] and [n] over its axis [b]: each
         device sums its own experts' rows at its own columns. *)
      cases
        "experts cut along their experts and n over a mesh give the bits and \
         placement they give cut along n alone"
        ~id:(fun (f, e) -> Printf.sprintf "%s, %d experts" (format_name f) e)
        (List.concat_map (fun f -> [ (f, 4); (f, 3) ]) formats)
        (fun (format, e) ->
          let w, ids, x = experts_of ~e format in
          let on v = Nx.place Mem.on v in
          let run p =
            Nx_quant.apply_experts ~ids:(on ids) (Nx_quant.place p w) (on x)
          in
          let along_n = Nx.Placement.mesh mesh [ (1, [ "b" ]) ] in
          let whole = run along_n in
          let y = run (Nx.Placement.mesh mesh [ (0, [ "a" ]); (1, [ "b" ]) ]) in
          equal ~msg:"the bits" (array int64) (product_bits whole)
            (product_bits y);
          equal ~msg:"where the result lies" (placement ()) (Nx.placement whole)
            (Nx.placement y));
      cases
        "experts cut along k at their blocks give rows within their bound, the \
         same on every run, whole on each device"
        ~id:(fun (f, t, x_cut) ->
          Printf.sprintf "%s over %d%s" (format_name f) t
            (if x_cut then ", x cut alike" else ""))
        (List.concat_map
           (fun f ->
             List.concat_map
               (fun t -> [ (f, t, false); (f, t, true) ])
               [ 2; 3; 4 ])
           formats)
        (fun (format, t, x_cut) ->
          let at (module S : Nx.Devices) =
            let xp = if x_cut then S.split ~axis:1 else S.on in
            cut_along_k (module S) (S.split ~axis:2) xp format
          in
          match t with
          | 2 -> at (module Mem_two)
          | 3 -> at (module Mem_three)
          | _ -> at (module Mem));
      cases
        "an input cut along k beside experts whole on each device gives rows \
         within their bound, the same on every run, whole on each device"
        ~id:format_name formats
        (fun format ->
          cut_along_k (module Mem) Mem.on (Mem.split ~axis:1) format);
      (* One block of codes over two and four devices, its scales whole on each:
         at any dtype, each device decodes its own codes. *)
      cases
        "an MXFP4 weight of one block, its codes cut along k and its scales \
         whole, decodes where it lies at any dtype"
        ~id:(fun (t, F d) -> Printf.sprintf "over %d, %s" t (D.name d.dtype))
        (List.concat_map
           (fun t -> List.map (fun i -> (t, List.nth fdts i)) [ 0; 1; 3 ])
           [ 2; 4 ])
        (fun (t, (F d as at)) ->
          let w = random_weight [| 3; 2; 32 |] in
          let ids = Nx.create Nx.int64 [| 4 |] [| 2L; 0L; 3L; 2L |] in
          let x = Nx.cast d.dtype (random_floats [| 4; 32 |]) in
          let at (module S : Nx.Devices) =
            let wp =
              match w with
              | Mxfp4 { codes; scales } ->
                  Nx_quant.mxfp4 ~scales:(Nx.place S.on scales)
                    (Nx.place (S.split ~axis:2) codes)
              | _ -> fail "an MXFP4 weight"
            in
            let v = Nx_quant.dequant d.dtype wp in
            equal ~msg:"its values" (array int64)
              (bits (Nx_quant.dequant d.dtype w))
              (bits v);
            equal ~msg:"where its values lie" (placement ()) (S.split ~axis:2)
              (Nx.placement v);
            let run () =
              Nx_quant.apply_experts ~ids:(Nx.place S.on ids) wp
                (Nx.place S.on x)
            in
            let y = run () in
            routed_rows ~at w ids x (flat64 y);
            equal ~msg:"a second run" (array int64) (product_bits y)
              (product_bits (run ()))
          in
          if t = 2 then at (module Mem_two) else at (module Mem));
      (* The experts over the mesh's axis [a] and [k] over its axis [b]: each
         device sums its own experts' rows over its window of [k]. *)
      cases
        "experts cut along their experts and k over a mesh give rows within \
         their bound, the same on every run, whole on each device"
        ~id:(fun (f, x_cut) ->
          format_name f ^ if x_cut then ", x cut alike" else "")
        (List.concat_map (fun f -> [ (f, false); (f, true) ]) formats)
        (fun (format, x_cut) ->
          let xp =
            if x_cut then Nx.Placement.mesh mesh [ (1, [ "b" ]) ] else Mem.on
          in
          cut_along_k
            (module Mem)
            (Nx.Placement.mesh mesh [ (0, [ "a" ]); (2, [ "b" ]) ])
            xp format);
      cases
        "experts whole on each device give rows within their bound, the same \
         on every run"
        ~id:format_name formats (placed_experts Mem.on);
      (* Three blocks over two devices split one; a fourth of zeros, beside zero
         inputs, adds nothing to the product. *)
      cases
        "padding k and the input with zero blocks keeps each block on one \
         device"
        ~id:format_name formats (fun format ->
          let bv = block_values format in
          let w = random_weight ~format [| 2; 3 * bv |] in
          let x = random_floats [| 3; 3 * bv |] in
          let at = Mem_two.split ~axis:1 in
          read_whole (fun () ->
              Nx_quant.apply (Nx_quant.place at w) (Nx.place Mem_two.on x));
          let pad n t = Nx.pad [| (0, 0); (0, n) |] 0 t in
          let padded =
            match w with
            | Mxfp4 { codes; scales } ->
                Nx_quant.mxfp4 ~scales:(pad 1 scales) (pad 16 codes)
            | Blocks { format; blocks } ->
                let bytes = block_bytes (format_of w) in
                Nx_quant.blocks format (pad bytes blocks)
            | Float _ -> fail "a weight of a block format expected"
          in
          let x' = Nx.pad [| (0, 0); (0, bv) |] 0. x in
          let y =
            Nx_quant.apply (Nx_quant.place at padded) (Nx.place Mem_two.on x')
          in
          applied ~at:f32 w x y);
      test
        "a Q4_K product of bfloat16 rows asked for its sum closes within the \
         bound and the closing's"
        test_q4_k_closing;
      cases "a product asked for its sum keeps it where its terms lie"
        ~id:(fun (f, format) -> f ^ ", " ^ format_name format)
        (List.concat_map
           (fun format -> [ ("apply", format); ("apply_experts", format) ])
           formats)
        (fun (f, format) ->
          let sum =
            Nx.Placement.partial (Nx.Mesh.v Mem.v [ ("x", 4) ]) [ "x" ] []
          in
          let closed, asked =
            if f = "apply" then
              (* Four blocks of every format's along [k], one per device. *)
              let w = random_weight ~format [| 12; 1024 |] in
              let wp = Nx_quant.place (Mem.split ~axis:1) w in
              let x = Nx.place Mem.on (random_floats [| 3; 1024 |]) in
              (Nx_quant.apply wp x, Nx_quant.apply ~sum:true wp x)
            else
              let w, ids, x = experts_of format in
              let wp = Nx_quant.place (Mem.split ~axis:0) w in
              let on v = Nx.place Mem.on v in
              ( Nx_quant.apply_experts ~ids:(on ids) wp (on x),
                Nx_quant.apply_experts ~sum:true ~ids:(on ids) wp (on x) )
          in
          equal ~msg:"where" (placement ()) sum (Nx.placement asked);
          (* Closed, it has the bits of the product closed by default at
             float32, whose terms round nothing. *)
          equal ~msg:"closed" (array int64) (bits closed)
            (bits (Nx.place (Nx.Placement.closed sum) asked)));
      cases "apply_experts asked for its sum adds its init once" ~id:fst
        (init_once ~matrix:false) init_once_law;
      (* The experts cut over the line, one per device, and an [init] whose
         terms a product over a cut [k] gives, each device's its own: every
         device adds its term of [init] to every row, and its own experts'
         products to their rows, as adding [init] to the product's sum does. *)
      cases
        "apply_experts keeps an init that is a sum, each device adding its own \
         term to every row"
        ~id:(fun (format, asked) ->
          format_name format ^ if asked then ", ~sum:true" else "")
        (List.concat_map (fun f -> [ (f, false); (f, true) ]) formats)
        (fun (format, asked) ->
          let w, ids, x = experts_of format in
          let wp = Nx_quant.place (Mem.split ~axis:0) w in
          let on v = Nx.place Mem.on v in
          let init =
            Nx.matmul ~sum:true
              (Nx.place (Mem.split ~axis:1) (random_floats [| 12; 4 |]))
              (Nx.place (Mem.split ~axis:0) (random_floats [| 4; 3 |]))
          in
          let got =
            Nx_quant.apply_experts ~init ~sum:asked ~ids:(on ids) wp (on x)
          and want =
            Nx.add
              (Nx_quant.apply_experts ~sum:true ~ids:(on ids) wp (on x))
              init
          in
          let terms y =
            Iarray.to_list
              (Iarray.map
                 (fun a -> Array.map Int32.bits_of_float (Nx_array.to_array a))
                 (Nx.Repr.shards ~by:"test" y))
          in
          let sum =
            Nx.Placement.partial (Nx.Mesh.v Mem.v [ ("x", 4) ]) [ "x" ] []
          in
          equal ~msg:"where" (placement ()) sum (Nx.placement got);
          equal ~msg:"each device's term"
            (list (array int32))
            (terms want) (terms got));
    ]

let formats_group =
  group "type t"
    [
      known;
      ggml;
      prop "both MXFP4 layouts of one weight decode alike, bit for bit"
        codes_and_scales (fun (rows, groups, codes, scales) ->
          let w =
            Nx_quant.mxfp4
              ~scales:(u8 [| rows; groups |] scales)
              (u8 [| rows; groups * 16 |] (checkpoint_bytes codes))
          in
          let g =
            Nx_quant.blocks Mxfp4_blocks
              (u8 [| rows; groups * 17 |] (gguf_blocks codes scales))
          in
          equal (array int64)
            (bits (Nx_quant.dequant Nx.float32 w))
            (bits (Nx_quant.dequant Nx.float32 g)));
    ]

let constructors =
  group "constructors"
    [
      cases "hold their bytes and allocate nothing" ~id:format_name formats
        (fun format ->
          let rows = 64 and k = 4096 in
          let part last = Nx.copy (Nx.zeros Nx.uint8 [| rows; last |]) in
          let given, make =
            match format with
            | Mxfp4 ->
                let codes = part (k / 2) and scales = part (k / 32) in
                ([ codes; scales ], fun () -> Nx_quant.mxfp4 ~scales codes)
            | f ->
                let blocks = part (k / block_values f * block_bytes f) in
                ( [ blocks ],
                  fun () ->
                    Nx_quant.blocks
                      (match f with
                      | Mxfp4_blocks -> Mxfp4_blocks
                      | Q8_0 -> Q8_0
                      | Q4_K -> Q4_K
                      | Iq4_nl -> Iq4_nl
                      | Q6_K | Mxfp4 -> Q6_K)
                      blocks )
          in
          let before = Rig.allocated Rig.host in
          let w = make () in
          equal ~msg:"allocated" int 0 (Rig.allocated Rig.host - before);
          equal ~msg:"its parts are the bytes"
            (list (Testable.make ~pp:Nx.pp ~equal:( == )))
            given (parts w));
      cases "refuse a part of the wrong shape, naming it"
        ~id:(fun (n, _, _) -> n)
        (let mxfp4 scales codes () =
           ignore (Nx_quant.mxfp4 ~scales:(zeros scales) (zeros codes))
         in
         let blocks format shape () =
           ignore (Nx_quant.blocks format (zeros shape))
         in
         [
           ( "mxfp4 codes of one axis",
             "Nx_quant.mxfp4: codes",
             mxfp4 [| 2 |] [| 32 |] );
           ( "mxfp4 k not a multiple of 32",
             "Nx_quant.mxfp4: codes",
             mxfp4 [| 4; 1 |] [| 4; 8 |] );
           ( "mxfp4 a scale per 16 values",
             "Nx_quant.mxfp4: scales",
             mxfp4 [| 4; 4 |] [| 4; 32 |] );
           ( "mxfp4 scales without a leading axis",
             "Nx_quant.mxfp4: scales",
             mxfp4 [| 4; 1 |] [| 2; 4; 16 |] );
           ( "q8_0 blocks of one axis",
             "Nx_quant.blocks: blocks",
             blocks Q8_0 [| 34 |] );
           ( "mxfp4_blocks blocks of one axis",
             "Nx_quant.blocks: blocks",
             blocks Mxfp4_blocks [| 17 |] );
           ( "mxfp4_blocks a row of a part of a block",
             "Nx_quant.blocks: blocks",
             blocks Mxfp4_blocks [| 2; 18 |] );
           ( "q8_0 a row of a part of a block",
             "Nx_quant.blocks: blocks",
             blocks Q8_0 [| 2; 68 + 32 |] );
           ( "q4_k a row of a part of a block",
             "Nx_quant.blocks: blocks",
             blocks Q4_K [| 2; 145 |] );
           ( "q6_k a row of Q4_K's blocks",
             "Nx_quant.blocks: blocks",
             blocks Q6_K [| 2; 144 |] );
           ( "iq4_nl blocks of one axis",
             "Nx_quant.blocks: blocks",
             blocks Iq4_nl [| 18 |] );
           ( "iq4_nl a row of a part of a block",
             "Nx_quant.blocks: blocks",
             blocks Iq4_nl [| 2; 36 + 16 |] );
         ])
        (fun (_, sub, f) -> raises_match (Exn.invalid_arg ~sub) f);
    ]

let dequant_group =
  group "dequant"
    [
      prop ~count:300
        "dequant gives each value of the format, computed at float32, at its \
         dtype"
        (Gen.pair (weight ()) fdt)
        (fun ((_, w), F d) ->
          let exact = values w in
          List.iter
            (fun f ->
              cover ("a " ^ format_name f ^ " weight") (format_of w = f))
            formats;
          cover "no value" (Array.length exact = 0);
          cover "an infinite value"
            (Array.exists (fun v -> Float.abs v = Float.infinity) exact);
          cover "a NaN value" (Array.exists Float.is_nan exact);
          cover "a -0. value"
            (Array.exists (fun v -> 1. /. v = Float.neg_infinity) exact);
          let got = Nx_quant.dequant d.dtype w in
          equal (array int) (Nx_quant.shape w) (Nx.shape got);
          equal (array float_exact) (Array.map d.round exact)
            (Nx.to_array (Nx.cast Nx.float64 got)));
    ]

let apply_group =
  group "apply"
    [
      prop ~count:300 "apply is the product with the dequantised weight"
        (Gen.with_pp pp_product products)
        product_law;
      prop "apply is its equation, bit for bit up to a NaN's sign and payload"
        (Gen.with_pp pp_product products) (fun (_, w, X { x; _ }) ->
          equation_law w x);
      prop ~count:300
        "a Q4_K weight applied to one row has the bits of the row by its values"
        (Gen.with_pp pp_product one_row)
        one_row_law;
      prop ~count:300
        "a Q4_K weight applied to bfloat16 or float16 rows that share a matrix \
         has its equation's bits, and staged is within three times the bound, \
         over strided and broadcast rows"
        (Gen.with_pp pp_shared shared_rows)
        shared_rows_law;
      prop ~count:300
        "a Q4_K weight applied to float32 rows that share a matrix has the \
         bits of the rows by its values"
        (Gen.with_pp pp_product float32_rows)
        float32_rows_law;
      cases
        "a Q4_K weight's bfloat16 or float16 rows that share a matrix are \
         within three times the bound staged, at the corners of a sub-block's \
         centre"
        ~id:(fun (name, _, F d) -> name ^ ", " ^ D.name d.dtype)
        (List.concat_map
           (fun (name, w) ->
             List.filter_map
               (fun (F d as fd) ->
                 if sixteen d.dtype then Some (name, w, fd) else None)
               fdts)
           q4_k_centres)
        test_q4_k_centre;
      test
        "a Q4_K block whose products cancel holds the bound by bfloat16 rows \
         that share its matrix, staged"
        test_q4_k_cancel;
      (* The drawn products have at most 3 rows and 4 columns, which nx.cpu sums
         in lane order; these take chain order, more than 4 of each and 64
         outputs or more, over two blocks of each format. *)
      cases "apply is its equation, bit for bit, over many rows and columns"
        ~id:(fun (f, F d, lead) ->
          Printf.sprintf "%s, %s, %d leading axes" (format_name f)
            (D.name d.dtype) (List.length lead))
        (List.concat_map
           (fun f ->
             List.concat_map (fun d -> [ (f, d, []); (f, d, [ 2 ]) ]) fdts)
           formats)
        (fun (format, F d, lead) ->
          let lead = Array.of_list lead in
          let w = random_weight ~format (Array.append lead [| 12; 512 |]) in
          let x =
            Nx.cast d.dtype (random_floats (Array.append lead [| 8; 512 |]))
          in
          equation_law w x);
      test "a float64 input accumulates at float64" (fun () ->
          (* Every value of this weight is 1: each output sums the input. *)
          let w =
            Nx_quant.blocks Q8_0
              (u8 [| 1; 34 |]
                 (Array.init 34 (fun i ->
                      match i with 0 -> 0x00 | 1 -> 0x3C | _ -> 1)))
          in
          let tiny = Float.ldexp 1. (-40) in
          let x =
            Nx.create Nx.float64 [| 32 |]
              (Array.init 32 (fun i -> if i = 0 then 1. else tiny))
          in
          equal (array float_exact)
            [| 1. +. (31. *. tiny) |]
            (Nx.to_array (Nx_quant.apply w x)));
      test "an MXFP4 value past float32's range is infinite at float64"
        (fun () ->
          (* Code 7, of magnitude 6, at scale byte 254 is 6 * 2^127, past
             float32's range: dequant makes it infinite at every dtype. *)
          let w =
            Nx_quant.mxfp4
              ~scales:(u8 [| 1; 1 |] [| 254 |])
              (u8 [| 1; 16 |] (Array.init 16 (fun i -> if i = 0 then 7 else 0)))
          in
          let x =
            Nx.create Nx.float64 [| 32 |]
              (Array.init 32 (fun i -> if i = 0 then 1. else 0.))
          in
          equal (array float_exact) [| Float.infinity |]
            (Nx.to_array (Nx_quant.apply w x)));
      (* With [w]'s leading axes its own, [3; 3], against an [x] of [3]
         rows, the kernel's axes are the row, then [w]'s: a cycle of three
         axes of one extent, which an init read in the result's order would
         sum at the wrong outputs without a shape to refuse. *)
      cases "apply from an init is Nx.contract's from it, rounded once"
        ~id:(fun (f, F d, (lead, own), full) ->
          Printf.sprintf "%s, %s, %d leading axes%s, %s init" (format_name f)
            (D.name d.dtype) (List.length lead)
            (if own then " of w alone" else "")
            (if full then "a whole" else "a bias"))
        (List.concat_map
           (fun f ->
             List.concat_map
               (fun d ->
                 List.concat_map
                   (fun lead -> [ (f, d, lead, false); (f, d, lead, true) ])
                   [ ([], false); ([ 2 ], false); ([ 3; 3 ], true) ])
               narrow)
           [ Q8_0; Mxfp4 ])
        (fun (format, F d, (lead, own), full) ->
          let lead = Array.of_list lead in
          let dt = d.dtype in
          let m = if own then 3 else 8 in
          let w = random_weight ~format (Array.append lead [| 12; 512 |]) in
          let xs = Array.append (if own then [||] else lead) [| m; 512 |] in
          let x = Nx.cast dt (random_floats xs) in
          let s = if full then Array.append lead [| m; 12 |] else [| 12 |] in
          let init = Nx.cast dt (Nx.mul_s (random_floats s) 8.) in
          let got = Nx_quant.apply ~init w x in
          equal (array int64)
            (product_bits (biased_product dt w x init))
            (product_bits got);
          not_equal ~msg:"the product, then the bias, rounds twice"
            (array int64) (product_bits got)
            (product_bits (Nx.add (Nx_quant.apply w x) init)));
      prop ~count:150
        "a float32 product decodes no value of an MXFP4, Q8_0 or Q6_K weight, \
         whole or cut, and any other weight as dequant does"
        applies applies_law;
      (* nx.mli: after a kernel declines, nx raises. A weight decoded at float32
         first is a plain contraction, which the kernels take. The two rows of
         bfloat16 share a Q4_K weight's matrices, whose quants enter unpacked
         where the call is staged. *)
      cases
        "on kernels that decline a block-scaled contraction, refuses a weight \
         read where it lies or unpacked, and computes any other"
        ~id:(fun (f, F d) -> format_name f ^ " at " ^ D.name d.dtype)
        (List.concat_map
           (fun f -> List.map (fun i -> (f, List.nth fdts i)) [ 0; 1; 3 ])
           formats)
        (fun (format, F d) ->
          let w = random_weight ~format [| 3; 256 |] in
          let x = Nx.cast d.dtype (random_floats [| 2; 256 |]) in
          let run x =
            Nx_quant.apply
              (Nx_quant.place Unscaled.on w)
              (Nx.place Unscaled.on x)
          in
          let wide = D.name d.dtype = "float64" in
          let scaled =
            match format with
            | Q8_0 | Q6_K -> true
            | Mxfp4 -> not wide
            | _ -> false
          in
          if scaled then
            raises_match (Exn.invalid_arg ?sub:None) (fun () -> run x)
          else
            equal (array int64)
              (product_bits (Nx_quant.apply w x))
              (product_bits (run x));
          if format = Q4_K && sixteen d.dtype then
            raises_match ~msg:"staged" (Exn.invalid_arg ?sub:None) (fun () ->
                staged (fun () -> run x)));
      cases "refuses an input or init that does not fit" ~id:fst
        (let w () = random_weight [| 2; 5; 64 |] and x = random_floats in
         let apply x () = ignore (Nx_quant.apply (w ()) (x ())) in
         [
           ("a 0-d value", apply (fun () -> Nx.scalar Nx.float32 1.));
           ("a last axis of another size", apply (fun () -> x [| 3; 32 |]));
           ( "an init that does not broadcast to the result",
             ignored (fun () ->
                 Nx_quant.apply ~init:(x [| 2; 4 |]) (w ()) (x [| 3; 64 |])) );
         ])
        (fun (_, f) -> refused ~by:"Nx_quant.apply" f);
      cases "refuses batch axes that do not broadcast, naming both"
        ~id:format_name formats (fun format ->
          let w = random_weight ~format [| 2; 5; 256 |] in
          raises
            (Invalid_argument
               "Nx_quant.apply: batch axes [3] and [2] do not broadcast")
            (fun () -> Nx_quant.apply w (random_floats [| 3; 1; 256 |])));
    ]

let experts_group =
  group "apply_experts"
    [
      prop ~count:700
        "a row's bits do not depend on the other positions' experts"
        (Gen.with_pp pp_rerouted rerouted)
        rerouted_law;
      test "a row keeps its bits when more positions name its expert"
        test_more_named;
      cases
        "an expert of more than 64 positions beside an expert of none is \
         within the bound, at every format and float dtype"
        ~id:(fun (f, F d) ->
          Format.asprintf "%a, %s" pp_format f (D.name d.dtype))
        crowded test_crowded;
      prop ~count:400
        "apply_experts is the routed product within the error of a float32 sum \
         at every format and dtype, and zeros for ids out of range"
        (Gen.with_pp pp_experts experts)
        experts_law;
      prop ~count:300
        "a Q4_K stack routes its rows within the bound, from an init, its \
         experts whole or split over devices, its sum closed or asked for"
        (Gen.with_pp pp_q4_k_routed q4_k_routed)
        q4_k_routed_law;
      prop ~count:300
        "a Q4_K stack's product staged by an interpretation has the bits of \
         the call computed now"
        (Gen.with_pp pp_q4_k_routed q4_k_routed)
        q4_k_staged_law;
      cases "apply_experts from an init sums each row from its own"
        ~id:format_name [ Q8_0; Mxfp4 ] (fun format ->
          let w, ids, x = experts_of format in
          let bf16 = Nx.bfloat16 and f32 = Nx.float32 in
          (* Position 0's id, [-1], is out of range: its row of [x], NaN,
             reaches nothing. *)
          let x =
            Nx.concatenate ~axis:0
              [
                Nx.full bf16 [| 1; Nx.dim 1 x |] Float.nan;
                Nx.cast bf16 (Nx.slice [ Nx.R (1, 12) ] x);
              ]
          in
          let init = Nx.cast bf16 (Nx.mul_s (random_floats [| 12; 3 |]) 8.) in
          (* At float32 the product's sum is the accumulator's, so adding the
             init there rounds as the kernel does; a position out of range
             sums nothing and is its init. *)
          let want =
            Nx.cast bf16
              (Nx.add
                 (Nx_quant.apply_experts ~ids w (Nx.cast f32 x))
                 (Nx.cast f32 init))
          in
          let got = Nx_quant.apply_experts ~init ~ids w x in
          equal (array int64) (product_bits want) (product_bits got);
          not_equal ~msg:"the product, then the bias, rounds twice"
            (array int64) (product_bits got)
            (product_bits (Nx.add (Nx_quant.apply_experts ~ids w x) init)));
      (* A Q4_K weight's elements over fewer positions than experts, the input
         held: about one draw in ninety. *)
      prop ~count:600
        ~examples:[ (Q4_K, false, 3, 1, [| 0L; 2L |], true) ]
        "an expert product decodes a matrix per slot, min (positions, \
         experts), or none read where it lies"
        decodes decodes_law;
      (* A weight cut inside its blocks is read whole whatever the ids: no
         position, or none in range, names a block. *)
      cases "raises over a cut inside a block whatever its ids" ~id:fst
        [
          ("no position", [||]);
          ("ids all out of range", [| -1L; 2L; Int64.max_int |]);
        ]
        (fun (_, id) ->
          let c = Cut { axis = 2; tiles = 4 } in
          let w = Nx_quant.place (at c) (random_weight [| 2; 2; 64 |]) in
          let p = Array.length id in
          let ids = Nx.place Mem.on (Nx.create Nx.int64 [| p |] id) in
          let x = Nx.place Mem.on (random_floats [| p; 64 |]) in
          raises
            (split_blocks "Nx_quant.apply_experts" (at c))
            (fun () -> Nx_quant.apply_experts ~ids w x));
      cases "refuses a set whose kernels decline its segmented sum"
        ~id:format_name formats (fun format ->
          let w, ids, x = experts_of format in
          let on t = Nx.place Unsegmented.on t in
          raises_match (Exn.invalid_arg ?sub:None) (fun () ->
              Nx_quant.apply_experts ~ids:(on ids)
                (Nx_quant.place Unsegmented.on w)
                (on x)));
      cases "refuses ids, an input or an init that do not fit" ~id:fst
        (let w () = random_weight [| 2; 5; 64 |] and x = random_floats in
         let experts w ids xs () =
           ignore
             (Nx_quant.apply_experts ~ids:(Nx.zeros Nx.int64 ids) (w ()) (x xs))
         in
         [
           ( "an init that does not broadcast to the result",
             ignored (fun () ->
                 Nx_quant.apply_experts
                   ~init:(x [| 3; 4 |])
                   ~ids:(Nx.zeros Nx.int64 [| 3 |])
                   (w ())
                   (x [| 3; 64 |])) );
           ( "experts of two axes",
             experts (fun () -> random_weight [| 5; 64 |]) [| 3 |] [| 3; 64 |]
           );
           ("an input without its row axis", experts w [| 3 |] [| 64 |]);
           ("an input of other inputs", experts w [| 3 |] [| 3; 32 |]);
           ( "an input whose positions do not broadcast to the ids'",
             experts w [| 3 |] [| 2; 64 |] );
         ])
        (fun (_, f) -> refused ~by:"Nx_quant.apply_experts" f);
    ]

let take_group =
  group "take"
    [
      prop
        "take is the gather of the dequantised weight at positions in range, \
         and zero bytes, which decode to zeros, out of range"
        takes take_law;
      cases "a position out of range gathers zero bytes, which decode to zeros"
        ~id:format_name formats (fun format ->
          let w = random_weight ~format [| 3; 4; 256 |] in
          let taken = Nx_quant.take ~axis:0 (positions [ -1; 1; 3 ]) w in
          let zero = zero_of format in
          let row i t = Nx.to_array (Nx.slice [ Nx.I i ] t) in
          List.iter
            (fun t ->
              let none = Array.map (fun _ -> 0) (row 0 t) in
              equal ~msg:"part"
                (pair (array int) (array int))
                (none, none)
                (row 0 t, row 2 t))
            (parts taken);
          let got = Nx_quant.dequant Nx.float32 taken in
          equal (array float_exact) (Array.make (4 * 256) zero) (row 0 got);
          equal (array float_exact) (Array.make (4 * 256) zero) (row 2 got));
      cases "decodes no value" ~id:format_name formats (fun format ->
          let taking n =
            let w =
              Nx_quant.place Counted_one.on
                (random_weight ~format [| n; 2; 256 |])
            in
            let p = Nx.place Counted_one.on (positions [ 0; n - 1 ]) in
            C.reset ();
            List.iter
              (fun t -> ignore (Nx.to_array t))
              (parts (Nx_quant.take ~axis:0 p w));
            C.positions ()
          in
          (* The positions of [2 n] rows less those of [n]: a decode's. *)
          equal int 0 (taking 8 - taking 4));
      cases "refuses its weight's last axis, or an axis it lacks" ~id:fst
        [
          ("the last axis", 2);
          ("the last axis, counted from the end", -1);
          ("an axis past the weight's", 3);
          ("an axis before the weight's first", -4);
        ]
        (fun (_, axis) ->
          refused ~by:"Nx_quant.take" (fun () ->
              Nx_quant.take ~axis (positions [ 0 ])
                (random_weight [| 2; 5; 64 |])));
    ]

let walk_group =
  group "walk"
    [
      test "visits the case, then codes before scales" (fun () ->
          equal (list string)
            [ "the root: case \"mxfp4\""; "codes: a leaf"; "scales: a leaf" ]
            (List.map
               (Format.asprintf "%a" Nx.Ptree.pp_visit)
               (Nx.Ptree.visits description (random_weight [| 3; 4; 64 |]))));
      cases "visits a block format's case, then its blocks" ~id:format_name
        [ Mxfp4_blocks; Q8_0; Q4_K; Q6_K; Iq4_nl ] (fun format ->
          equal (list string)
            [
              Printf.sprintf "the root: case %S" (format_name format);
              "blocks: a leaf";
            ]
            (List.map
               (Format.asprintf "%a" Nx.Ptree.pp_visit)
               (Nx.Ptree.visits description
                  (random_weight ~format [| 3; 256 |]))));
      test "a walk that keeps each part rebuilds the same parts" (fun () ->
          let w = random_weight [| 3; 4; 64 |] in
          let w' = Nx.Ptree.map description (fun _ t -> t) w in
          equal
            (list (Testable.make ~pp:Nx.pp ~equal:( == )))
            (parts w) (parts w'));
      test "a structure walks a weight at its field's path" (fun () ->
          let s =
            Nx.Ptree.v (fun c w -> Nx.Ptree.Walk.field c "w" Nx_quant.walk w)
          in
          equal (list string)
            [ "w: case \"mxfp4\""; "w.codes: a leaf"; "w.scales: a leaf" ]
            (List.map
               (Format.asprintf "%a" Nx.Ptree.pp_visit)
               (Nx.Ptree.visits s (random_weight [| 3; 4; 64 |]))));
      test "refuses parts of other shapes, naming Nx_quant.walk" (fun () ->
          let halve t =
            if Nx.dim (-1) t = 2 then Nx.slice [ Nx.A; Nx.A; Nx.R (0, 1) ] t
            else t
          in
          refused ~by:"Nx_quant.walk" (fun () ->
              Nx.Ptree.map description
                (fun _ t -> halve t)
                (random_weight [| 2; 5; 64 |])));
    ]

(* Matrices *)

(* A structure that holds a matrix at its parameter's position. *)
module Held = struct
  type ('a, _) t = { m : 'a }

  let walk c { m } = { m = Nx.Ptree.Walk.(field c "m" leaf m) }
end

let held () = Nx.Ptree.instantiate (module Held)

let visited s x =
  List.map (Format.asprintf "%a" Nx.Ptree.pp_visit) (Nx.Ptree.visits s x)

(* A value's shape, its elements' bits, every NaN alike, and where it lies. *)
let read_t = triple (array int) (array int64) string

(* [reads ~msg direct through]: the read [through] of a matrix is the call
   [direct] on its weight, its bits where it lies, or a raise where the call
   raises. Without [lies], where it lies is not compared. With [close], a sum is
   closed where it lies before its bits are read. *)
let reads ?(lies = true) ?(close = false) ~msg direct through =
  let read y =
    let at = Format.asprintf "%a" Nx.Placement.pp (Nx.placement y) in
    let y =
      if close then Nx.place (Nx.Placement.closed (Nx.placement y)) y else y
    in
    (Nx.shape y, product_bits y, if lies then at else "")
  in
  match direct () with
  | exception Invalid_argument _ ->
      raises_match ~msg
        (function Invalid_argument _ -> true | _ -> false)
        (fun () -> ignore (through ()))
  | y -> equal ~msg read_t (read y) (read (through ()))

(* The patterns of a linear map of the inputs [i] to the outputs [o] over an
   input of [r] axes, the matrix second, as [Kaun.Linear.apply] writes it, and
   first. *)
let linear_patterns r =
  let lead = String.concat " " (List.init (r - 1) (Printf.sprintf "x%d")) in
  ( Nx.Pattern.v (Printf.sprintf "%s i, o i -> %s o | i" lead lead),
    Nx.Pattern.v (Printf.sprintf "o i, %s i -> %s o | i" lead lead) )

(* A weight of one matrix, an input of any batch, whether the product starts
   from an init of the outputs and whether it keeps its sum. *)
let matrix_products =
  let open Gen in
  with_pp
    (fun ppf (p, init, sum) ->
      Format.fprintf ppf "%a@,init %b, sum %b" pp_product p init sum)
    (let* view, w = weight ~lead:(constant []) () in
     let _, _, k = dims w in
     let+ x = input ~batch:[||] ~inputs:k () and+ init = bool and+ sum = bool in
     ((view, w, x), init, sum))

let matrix_product_law ((_, w, X { x; _ }), init, sum) =
  let _, n, k = dims w in
  List.iter
    (fun f -> cover ("a " ^ format_name f ^ " weight") (format_of w = f))
    formats;
  cover "no row" (n = 0);
  cover "no input" (k = 0);
  cover "a vector" (Nx.ndim x = 1);
  cover "rows" (Nx.ndim x = 2);
  cover "an input that is a view"
    (Nx.numel x > 1
    && not (Nx_array.Layout.is_contiguous (Iarray.get (Nx.Repr.layouts x) 0)));
  cover "from an init" init;
  cover "keeping its sum" sum;
  let dt = Nx.dtype x in
  let m = Nx_quant.matrix dt w in
  let init =
    if init then
      Some (Nx.cast dt (Nx.arange_f Nx.float32 0. (float_of_int n) 1.))
    else None
  in
  let direct () = Nx_quant.apply ~sum ?init w x in
  let second, first = linear_patterns (Nx.ndim x) in
  reads ~msg:"the matrix second" direct (fun () ->
      Nx.contract dt ~sum ?init second x m);
  reads ~msg:"the matrix first" direct (fun () ->
      Nx.contract dt ~sum ?init first m x);
  if Option.is_none init then begin
    reads ~msg:"Nx.matmul by its exchange" direct (fun () ->
        Nx.matmul ~sum x (Nx.matrix_transpose m));
    (* The matrix first: of a vector, and of columns, whose products are the
       rows' exchanged. *)
    if Nx.ndim x = 1 then
      reads ~msg:"Nx.matmul of a vector" direct (fun () -> Nx.matmul ~sum m x);
    if Nx.ndim x = 2 then
      reads ~lies:false ~msg:"Nx.matmul of columns"
        (fun () -> Nx.matrix_transpose (direct ()))
        (fun () -> Nx.matmul ~sum m (Nx.matrix_transpose x))
  end

(* A complex dtype. *)
type cdt = C : (Complex.t, 'b) Nx.dtype -> cdt

let complexes = [ C Nx.complex64; C Nx.complex128 ]
let cdt = Gen.of_list ~pp:(fun ppf (C dt) -> D.pp ppf dt) complexes

(* [reads] of a complex result: its two parts. *)
let reads_complex ~msg direct through =
  let part name of_ =
    reads
      ~msg:(msg ^ ", " ^ name)
      (fun () -> of_ (direct ()))
      (fun () -> of_ (through ()))
  in
  part "real part" (fun y -> Nx.real Nx.float64 y);
  part "imaginary part" (fun y -> Nx.imag Nx.float64 y)

(* [x]'s values as a [dt], the imaginary parts its own, exchanged end to end. *)
let complex_of dt x =
  let x = Nx.cast Nx.float32 x in
  Nx.complex dt ~re:x ~im:(Nx.flip x)

(* A contraction in a complex dtype, which takes no scale, reads the values a
   matrix's weight decodes to. A real input enters it at float32. *)
let complex_products =
  let open Gen in
  with_pp
    (fun ppf ((p, _, _), (C dt, init)) ->
      Format.fprintf ppf "%a@,in %a, init %b" pp_product p D.pp dt init)
    (pair matrix_products (pair cdt bool))

let complex_product_law (((_, w, X { x; _ }), _, _), (C dt, init)) =
  let _, n, _ = dims w in
  List.iter
    (fun f -> cover ("a " ^ format_name f ^ " weight") (format_of w = f))
    formats;
  cover "complex64" (D.name dt = D.name Nx.complex64);
  cover "complex128" (D.name dt = D.name Nx.complex128);
  cover "from an init" init;
  let m = Nx_quant.matrix Nx.float32 w and v = Nx_quant.dequant Nx.float32 w in
  let init =
    if init then
      Some (complex_of dt (Nx.arange_f Nx.float32 0. (float_of_int n) 1.))
    else None
  in
  let second, first = linear_patterns (Nx.ndim x) in
  let by input x =
    reads_complex
      ~msg:(input ^ ", the matrix second")
      (fun () -> Nx.contract dt ?init second x v)
      (fun () -> Nx.contract dt ?init second x m);
    reads_complex
      ~msg:(input ^ ", the matrix first")
      (fun () -> Nx.contract dt ?init first v x)
      (fun () -> Nx.contract dt ?init first m x)
  in
  by "a complex input" (complex_of dt x);
  by "a real input" (Nx.cast Nx.float32 x)

(* [products] draws no input that extends a leading axis of one element of the
   stack, which [Nx.matmul] would first drop from it. *)
let stack_product_law (_, w, X { x; _ }) =
  let lead, _, _ = dims w in
  cover "a stack" (Array.length lead > 0);
  cover "a stack of two leading axes" (Array.length lead = 2);
  cover "an input of fewer leading axes than the stack"
    (Nx.ndim x - 2 < Array.length lead);
  let m = Nx_quant.matrix (Nx.dtype x) w in
  reads ~msg:"Nx.matmul by its exchange"
    (fun () -> Nx_quant.apply w x)
    (fun () -> Nx.matmul x (Nx.matrix_transpose m))

(* A Q4_K weight's matrix read by bfloat16 or float16 rows, which share it or
   not, is {!Nx_quant.apply}'s computation, called now or staged: Nx.matmul by
   its exchange, and a matrix's contraction with it second or first from an
   init, have apply's bits. *)
let pattern fmt = Printf.ksprintf Nx.Pattern.v fmt

(* [count] axis names of the prefix [p]: "p0 p1 …". *)
let names p count =
  String.concat " " (List.init count (Printf.sprintf "%s%d" p))

(* [x]'s rows as one axis: [[| p; k |]] for [x] of [[| …; k |]]. *)
let as_rows x =
  let s = Nx.shape x in
  let r = Array.length s in
  Nx.reshape [| Array.fold_left ( * ) 1 (Array.sub s 0 (r - 1)); s.(r - 1) |] x

(* [Nx.dot x] of the exchange of [w]'s matrix, by {!Nx_quant.apply}: [x]'s rows
   by each matrix, [x]'s axes first. *)
let dotted w x =
  let lead, n, _ = dims w in
  if Nx.ndim x = 1 then Nx_quant.apply w x
  else
    let front = Array.sub (Nx.shape x) 0 (Nx.ndim x - 1) in
    let l = Array.length lead and f = Array.length front in
    let y = Nx_quant.apply w (as_rows x) in
    let y = Nx.reshape (Array.concat [ lead; front; [| n |] ]) y in
    Nx.transpose
      ~axes:(List.init f (fun i -> l + i) @ List.init l Fun.id @ [ l + f ])
      y

(* A matrix [w] of [n] outputs as a stack of [n] matrices of one output. *)
let one_output (w : _ Nx_quant.t) : _ Nx_quant.t =
  match w with
  | Blocks { format = Q4_K; blocks } ->
      Nx_quant.blocks Q4_K (Nx.unsqueeze ~axes:[ 1 ] blocks)
  | _ -> invalid_arg "one_output: a Q4_K matrix"

let q4_k_reads_law ((_, w, X { x; _ }), init) =
  let lead, n, k = dims w in
  let l = Array.length lead in
  let r = Nx.ndim x in
  let centred = centred_rows w x in
  cover "rows that share a matrix" centred;
  cover "rows that share a matrix of a stack" (centred && l > 0);
  cover "rows that share a matrix, from an init"
    (centred && l = 0 && Option.is_some init);
  let dt = Nx.dtype x in
  let m = Nx_quant.matrix dt w in
  let both ~msg direct through =
    reads ~msg direct through;
    reads ~msg:(msg ^ ", staged")
      (fun () -> staged direct)
      (fun () -> staged through)
  in
  both ~msg:"Nx.matmul by its exchange"
    (fun () -> Nx_quant.apply w x)
    (fun () -> Nx.matmul x (Nx.matrix_transpose m));
  both ~msg:"Nx.dot by its exchange"
    (fun () -> dotted w x)
    (fun () -> Nx.dot x (Nx.matrix_transpose m));
  let xn = names "x" (r - 1) and bn = names "b" l in
  if l = 0 then begin
    let init = Option.map (fun i -> init_of i w x) init in
    let second, first = linear_patterns r in
    let direct () = Nx_quant.apply ?init w x in
    both ~msg:"the matrix second" direct (fun () ->
        Nx.contract dt ?init second x m);
    both ~msg:"the matrix first" direct (fun () ->
        Nx.contract dt ?init first m x);
    both ~msg:"the outputs first"
      (fun () -> Nx.moveaxis (r - 1) 0 (Nx_quant.apply w x))
      (fun () -> Nx.contract dt (pattern "%s i, o i -> o %s | i" xn xn) x m);
    let stored = Nx.copy (Nx.moveaxis (r - 1) 0 x) in
    both ~msg:"rows stored inputs first" direct (fun () ->
        Nx.contract dt ?init (pattern "i %s, o i -> %s o | i" xn xn) stored m);
    (* [Nx.contract Nx.float32] of 16-bit rows by a float32 matrix: the product
       rounded to float32, which rounds to apply's bits at the rows' dtype. *)
    let m32 = Nx_quant.matrix Nx.float32 w in
    let init32 = Option.map (Nx.cast Nx.float32) init in
    let at_x f () = Nx.cast dt (f ()) in
    let second32 () = Nx.contract Nx.float32 ?init:init32 second x m32 in
    let first32 () = Nx.contract Nx.float32 ?init:init32 first m32 x in
    both ~msg:"a float32 matrix second" direct (at_x second32);
    both ~msg:"a float32 matrix first" direct (at_x first32);
    reads ~msg:"a float32 matrix second, decoded"
      (fun () ->
        Nx.contract Nx.float32 ?init:init32 second x
          (Nx_quant.dequant Nx.float32 w))
      second32;
    (* Each output read by its own row: a stack of matrices of one output. *)
    let p = Nx.numel x / max k 1 in
    if p > 0 then begin
      let ids =
        Nx.init Nx.int64 [| n |] (fun i -> Int64.of_int (i.(0) mod p))
      in
      let xo = Nx.take ~axis:0 ids (as_rows x) in
      both ~msg:"the outputs paired"
        (fun () ->
          Nx.reshape [| n |]
            (Nx_quant.apply (one_output w) (Nx.reshape [| n; 1; k |] xo)))
        (fun () -> Nx.contract dt (pattern "o i, o i -> o | i") xo m)
    end
  end
  else if r >= 2 then begin
    cover "a stack broadcast over rows" true;
    let rows = as_rows x in
    both ~msg:"a stack broadcast over rows"
      (fun () -> Nx_quant.apply w rows)
      (fun () ->
        Nx.contract dt (pattern "r i, %s o i -> %s r o | i" bn bn) rows m);
    let s = Array.concat [ lead; [| Nx.dim (-2) x; k |] ] in
    match Nx.broadcast_to s x with
    | exception Invalid_argument _ -> ()
    | xp ->
        cover "a stack's leading axes paired" true;
        let direct () = Nx_quant.apply w xp in
        both ~msg:"a stack paired, the matrix second" direct (fun () ->
            Nx.contract dt
              (pattern "%s r i, %s o i -> %s r o | i" bn bn bn)
              xp m);
        both ~msg:"a stack paired, the matrix first" direct (fun () ->
            Nx.contract dt
              (pattern "%s o i, %s r i -> %s r o | i" bn bn bn)
              m xp);
        both ~msg:"a stack paired, the rows first"
          (fun () -> Nx.moveaxis l 0 (direct ()))
          (fun () ->
            Nx.contract dt
              (pattern "%s r i, %s o i -> r %s o | i" bn bn bn)
              xp m)
  end

(* An init of the result [[| s…; n |]] of ids of shape [s]: of each rank up to
   the result's, each axis that extent or [1], flipped along its last axis where
   [flip], so a view; its entries multiples of 1/16, [-0], NaN and
   infinities. *)
type init = { shape : int array; values : float array; flip : bool }

let pp_init ppf = function
  | None -> Format.pp_print_string ppf "no init"
  | Some i ->
      Format.fprintf ppf "init [%s]%s [%s]"
        (String.concat "; " (Array.to_list (Array.map string_of_int i.shape)))
        (if i.flip then " flipped" else "")
        (String.concat "; "
           (Array.to_list (Array.map (Printf.sprintf "%h") i.values)))

let draw_init full =
  let open Gen in
  let r = Array.length full in
  let* rank = int_range 0 r in
  let* keep = list ~size:(constant rank) bool in
  let shape =
    Array.of_list
      (List.mapi (fun i k -> if k then full.(r - rank + i) else 1) keep)
  in
  let value =
    frequency
      [
        (8, map (fun m -> Float.of_int m /. 16.) (int_range (-128) 128));
        (2, constant (-0.));
        (1, constant Float.nan);
        (1, of_list [ Float.infinity; Float.neg_infinity ]);
      ]
  in
  let+ values = array ~size:(constant (Array.fold_left ( * ) 1 shape)) value
  and+ flip = bool in
  { shape; values; flip }

(* An init, two times in three, for the result of a product of experts. *)
let experts_init w ids =
  let full = Array.append (Nx.shape ids) [| (Nx_quant.shape w).(1) |] in
  Gen.frequency
    [ (1, Gen.constant None); (2, Gen.map Option.some (draw_init full)) ]

let init_at (type b) (dt : (float, b) Nx.dtype) i =
  let v = Nx.cast dt (Nx.create Nx.float64 i.shape i.values) in
  if i.flip && Array.length i.shape > 0 then Nx.flip ~axes:[ -1 ] v else v

(* The cases an init's law covers, of a result of ids [ids] and [n] outputs. *)
let cover_init ids n init =
  let full = Array.append (Nx.shape ids) [| n |] in
  let some f = match init with Some i -> f i | None -> false in
  let has f = some (fun i -> Array.exists f i.values) in
  cover "from an init" (Option.is_some init);
  cover "an init of no axis" (some (fun i -> Array.length i.shape = 0));
  cover "an init that broadcasts"
    (some (fun i ->
         let r = Array.length full and ri = Array.length i.shape in
         ri < r || Array.exists2 (fun a b -> a <> b) i.shape full));
  cover "an init that is a view"
    (some (fun i ->
         i.flip
         && Array.length i.shape > 0
         && i.shape.(Array.length i.shape - 1) > 1));
  cover "an init holding NaN" (has Float.is_nan);
  cover "an init holding an infinity"
    (has (fun v -> Float.abs v = Float.infinity));
  cover "an init holding -0" (has (fun v -> v = 0. && Float.sign_bit v))

let matrix_experts =
  let open Gen in
  with_pp
    (fun ppf (e, sum, init) ->
      Format.fprintf ppf "%a@,sum %b, %a" pp_experts e sum pp_init init)
    (let* ((_, w, ids, _) as e) = experts in
     let+ sum = bool and+ init = experts_init w ids in
     (e, sum, init))

let matrix_experts_law ((_, w, ids, X { x; _ }), sum, init) =
  let e = (Nx_quant.shape w).(0) in
  cover "an MXFP4 weight" (format_of w = Mxfp4);
  cover "a GGUF weight" (format_of w <> Mxfp4);
  cover "no position" (Nx.numel ids = 0);
  cover "no expert" (e = 0);
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int e) (Nx.to_array ids));
  cover "keeping its sum" sum;
  cover_init ids (Nx_quant.shape w).(1) init;
  let m = Nx_quant.matrix (Nx.dtype x) w in
  let init = Option.map (init_at (Nx.dtype x)) init in
  reads ~msg:"Nx.matmul_segments by its exchange"
    (fun () -> Nx_quant.apply_experts ~sum ?init ~ids w x)
    (fun () -> Nx.matmul_segments ~sum ?init ids x (Nx.swapaxes 1 2 m))

(* The contraction in [dt] of [x]'s rows with the stack [m], its last two axes
   exchanged, segmented by [ids], as {!Nx.matmul_segments} builds one. *)
let contract_experts dt ids x m =
  Nx.Prim.eval ~by:"test.experts"
    (Contract
       {
         batch = [||];
         contracting = [| (1, 1) |];
         acc = D.Any dt;
         out = dt;
         a = x;
         b = m;
         init = None;
         a_scale = None;
         b_scale = None;
         segments = Some (Rows { ids; a_axis = 0; b_axis = 0 });
         sum = false;
       })

let complex_experts =
  Gen.with_pp
    (fun ppf (e, C dt) -> Format.fprintf ppf "%a@,in %a" pp_experts e D.pp dt)
    (Gen.pair experts cdt)

let complex_experts_law ((_, w, ids, X { x; _ }), C dt) =
  let e = (Nx_quant.shape w).(0) and k = Nx.dim (-1) x in
  let p = Nx.numel ids in
  let x = Nx.broadcast_to (Array.append (Nx.shape ids) [| k |]) x in
  let x = complex_of dt (Nx.reshape [| p; k |] x) and ids = Nx.flatten ids in
  cover "an MXFP4 weight" (format_of w = Mxfp4);
  cover "a GGUF weight" (format_of w <> Mxfp4);
  cover "fewer positions than experts" (0 < p && p < e);
  cover "as many positions as experts, or more" (0 < e && e <= p);
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int e) (Nx.to_array ids));
  let read v () = contract_experts dt ids x (Nx.swapaxes 1 2 v) in
  reads_complex ~msg:"rows segmented by expert"
    (read (Nx_quant.dequant Nx.float32 w))
    (read (Nx_quant.matrix Nx.float32 w))

(* [take_law]'s positions. *)
let ids_of p axes strides =
  let np = List.length p in
  let flat =
    match strides with
    | Contiguous -> positions p
    | Every_other ->
        Nx.slice
          [ Nx.Rs (0, 2 * np, 2) ]
          (positions (List.concat_map (fun q -> [ q; 0 ]) p))
    | Flipped -> Nx.flip (positions (List.rev p))
  in
  match axes with
  | 0 when np = 1 -> Nx.get [ 0 ] flat
  | 2 -> Nx.unsqueeze ~axes:[ 0 ] flat
  | _ -> flat

let matrix_take_law (((_, w), axis, p, axes, strides), F d) =
  let s = Nx_quant.shape w in
  let r = Array.length s in
  let a = if axis < 0 then axis + r else axis in
  let p = match (axes, p) with 0, q :: _ -> [ q ] | _ -> p in
  cover "no position" (p = []);
  cover "a position out of range" (List.exists (fun q -> q < 0 || q >= s.(a)) p);
  cover "positions of no axis" (axes = 0 && p <> []);
  cover "positions of two axes" (axes = 2);
  cover "rows of a table" (r = 2);
  cover "matrices of a stack" (a < r - 2);
  let ids = ids_of p axes strides in
  let m = Nx_quant.matrix d.dtype w in
  let direct () = Nx_quant.dequant d.dtype (Nx_quant.take ~axis ids w) in
  let bits_of y = (Nx.shape y, bits y) in
  let value = pair (array int) (array int64) in
  equal ~msg:"Nx.take" value
    (bits_of (direct ()))
    (bits_of (Nx.take ~axis ids m));
  (* The exchanged matrix has its rows along its last axis and its inputs along
     the axis before: its take has the inputs before the positions' axes where
     it gathers rows, and exchanged with the rows otherwise. *)
  let a' = if a = r - 2 then r - 1 else a in
  let exchanged =
    if a = r - 2 then Nx.moveaxis (-1) (r - 2) (direct ())
    else Nx.swapaxes (-1) (-2) (direct ())
  in
  equal ~msg:"Nx.take of its exchange" value (bits_of exchanged)
    (bits_of (Nx.take ~axis:a' ids (Nx.matrix_transpose m)))

(* A matrix placed by [Nx.place] has each part where [Nx_quant.place] puts it,
   and is read there as its weight is. *)
let matrix_placement_law ((_, w), c) =
  let r = Array.length (Nx_quant.shape w) in
  let _, _, k = dims w in
  List.iter
    (fun f -> cover ("a " ^ format_name f ^ " weight") (format_of w = f))
    formats;
  cover "a cut of k"
    (match c with Cut { axis; _ } -> axis = r - 1 | Whole -> false);
  cover "a cut of n or a leading axis"
    (match c with Cut { axis; _ } -> axis < r - 1 | Whole -> false);
  cover "a read that raises" (decoded w c = Raises);
  let wp = Nx_quant.place (at c) w in
  let mp = Nx.place (at c) (Nx_quant.matrix Nx.float32 w) in
  (match Nx_quant.find mp with
  | None -> fail "Nx.place of a matrix is no matrix"
  | Some w' ->
      List.iter
        (fun t ->
          equal ~msg:"where Nx.place puts a part" (placement ()) (at c)
            (Nx.placement t))
        (parts w'));
  let x = Nx.place Mem.on (random_floats [| 3; k |]) in
  reads ~msg:"a product"
    (fun () -> Nx_quant.apply wp x)
    (fun () -> Nx.matmul x (Nx.matrix_transpose mp));
  match c with
  | Cut { axis; _ } when axis < r - 1 ->
      let e = (Nx_quant.shape w).(axis) in
      let p = Nx.place Mem.on (positions [ e - 1; 0; -1; e ]) in
      reads ~msg:"a take along the cut axis"
        (fun () -> Nx_quant.dequant Nx.float32 (Nx_quant.take ~axis p wp))
        (fun () -> Nx.take ~axis p mp)
  | Cut _ | Whole -> ()

(* A stack of experts cut as [experts_at] cuts it, read through
   [Nx.matmul_segments] as [apply_experts] reads it, from an init on every
   device, its sum kept or closed. *)
let matrix_cut_experts =
  let open Gen in
  with_pp
    (fun ppf ((c, routed, scales_whole, e), sum, init) ->
      Format.fprintf ppf "%a%a%s@,%a@,sum %b, %a" pp_expert_cut c pp_routed
        routed
        (if scales_whole then ", scales whole" else "")
        pp_experts e sum pp_init init)
    (let* ((_, routed, _, (_, w, ids, _)) as c) = cut_experts in
     let+ sum, init =
       (* An input cut along [k] keeps a sum from its init on a path of its own,
          which two in three of its few cases take. *)
       let any = pair bool (experts_init w ids) in
       if routed <> Cut_along_k then any
       else
         let full = Array.append (Nx.shape ids) [| (Nx_quant.shape w).(1) |] in
         let kept = map (fun i -> (true, Some i)) (draw_init full) in
         one_of [ any; kept ]
     in
     (c, sum, init))

let matrix_cut_experts_law
    ((c, routed, scales_whole, (_, w, ids, X { x; _ })), sum, init) =
  cover "experts cut along the experts"
    (match c with Split { axis = 0; _ } -> true | Split _ | Mesh_n -> false);
  cover "experts cut along n"
    (match c with Split { axis = 1; _ } | Mesh_n -> true | Split _ -> false);
  cover "experts cut along k"
    (match c with Split { axis = 2; _ } -> true | Split _ | Mesh_n -> false);
  cover "positions cut" (routed = Split_rows && Nx.dim 0 ids > 1);
  cover "an input cut along k" (routed = Cut_along_k);
  cover "an input cut along k, its sum kept from an init"
    (routed = Cut_along_k && sum && Option.is_some init);
  cover "experts cut along k, its sum kept from an init"
    (sum && Option.is_some init
    && match c with Split { axis = 2; _ } -> true | Split _ | Mesh_n -> false);
  cover "experts over a mesh from an init" (c = Mesh_n && Option.is_some init);
  cover "keeping its sum" sum;
  cover_init ids (Nx_quant.shape w).(1) init;
  let at (module S : Nx.Devices) p =
    let rows t = Nx.place (if Nx.ndim t > 0 then S.split ~axis:0 else S.on) t in
    let ids, x =
      match routed with
      | On_each -> (Nx.place S.on ids, Nx.place S.on x)
      | Split_rows -> (rows ids, rows x)
      | Cut_along_k ->
          (Nx.place S.on ids, Nx.place (S.split ~axis:(Nx.ndim x - 1)) x)
    in
    let w =
      match Nx_quant.place p w with
      | Mxfp4 { codes; scales } when scales_whole ->
          Nx_quant.mxfp4 ~scales:(Nx.place S.on scales) codes
      | w -> w
    in
    let init =
      Option.map (fun i -> Nx.place S.on (init_at (Nx.dtype x) i)) init
    in
    let m = Nx_quant.matrix (Nx.dtype x) w in
    let through () = Nx.matmul_segments ~sum ?init ids x (Nx.swapaxes 1 2 m) in
    (* Each function gives its result the ids' axes its own way: over positions
       of several axes the result has [apply_experts]'s bits and lies where
       [Nx.matmul_segments] puts the decoded stack's. *)
    let several = Nx.ndim ids > 1 in
    cover "cut positions of several axes" (several && routed = Split_rows);
    reads ~lies:(not several) ~close:true
      ~msg:"Nx.matmul_segments by its exchange"
      (fun () -> Nx_quant.apply_experts ~sum ?init ~ids w x)
      through;
    (* The interface leaves out a stack of no values cut along [k] inside its
       blocks: one with values would be read whole and raise. *)
    let unstated =
      match c with
      | Split { axis = 2; over } ->
          decoded w (Cut { axis = 2; tiles = over }) = Unstated
      | Split _ | Mesh_n -> false
    in
    let stack () =
      Nx.matmul_segments ~sum ?init ids x
        (Nx.swapaxes 1 2 (Nx_quant.dequant (Nx.dtype x) w))
    in
    match stack () with
    | exception Invalid_argument _ -> ()
    | _ when unstated -> ()
    | y ->
        equal ~msg:"where the decoded stack's product lies" string
          (Format.asprintf "%a" Nx.Placement.pp (Nx.placement y))
          (Format.asprintf "%a" Nx.Placement.pp (Nx.placement (through ())))
  in
  match c with
  | Split { axis; over = 4 } -> at (module Mem) (Mem.split ~axis)
  | Split { axis; over = 3 } -> at (module Mem_three) (Mem_three.split ~axis)
  | Split { axis; _ } -> at (module Mem_two) (Mem_two.split ~axis)
  | Mesh_n -> at (module Mem) (Nx.Placement.mesh mesh [ (1, [ "b" ]) ])

(* Weights of one format, one to three, whose shapes differ along one axis
   alone, the axis of their join, under one view where it fits them all, and a
   dtype to read them at. *)
let joins =
  let open Gen in
  let pp ppf (axis, ws, F d) =
    Format.fprintf ppf "@[<v>joined along axis %d at %a" axis D.pp d.dtype;
    List.iter (fun w -> Format.fprintf ppf "@,%a" pp_weight w) ws;
    Format.fprintf ppf "@]"
  in
  with_pp pp
    (let* f = format in
     let* lead = list ~size:(int_range 0 2) (extent 3) in
     let r = List.length lead + 2 in
     let blocks = if block_values f = 32 then 4 else 2 in
     let* axis, n, count =
       triple (int_range 0 (r - 1)) (extent 4) (extent blocks)
     in
     let piece =
       let* e =
         extent (if axis = r - 1 then blocks else if axis = r - 2 then 4 else 3)
       in
       let lead = List.mapi (fun i l -> if i = axis then e else l) lead in
       let n = if axis = r - 2 then e else n in
       contiguous f lead n (if axis = r - 1 then e else count)
     in
     let+ ws = list ~size:(int_range 1 3) piece
     and+ v = of_list views
     and+ d = fdt in
     let fits w = v.fits (Nx_quant.shape w) (block_values f) in
     let v = if List.for_all fits ws then v else List.hd views in
     let view w = (v.view, Nx.Ptree.map description (fun _ t -> v.apply t) w) in
     (* Swapped, the leading axes differ along the other. *)
     let swapped = v.view = "its leading axes swapped" && axis < 2 in
     ((if swapped then 1 - axis else axis), List.map view ws, d))

(* The join of matrices is the matrix of their joined parts: its values are the
   join of theirs, bit for bit. *)
let join_law (axis, ws, F d) =
  let ws = List.map snd ws in
  let s = Nx_quant.shape (List.hd ws) in
  let r = Array.length s in
  List.iter
    (fun f ->
      cover ("a " ^ format_name f ^ " weight") (format_of (List.hd ws) = f))
    formats;
  cover "along a leading axis" (axis < r - 2);
  cover "along the rows" (axis = r - 2);
  cover "along the inputs" (axis = r - 1);
  cover "one weight" (List.length ws = 1);
  cover "a weight of no extent along the axis"
    (List.exists (fun w -> (Nx_quant.shape w).(axis) = 0) ws);
  let dt = d.dtype in
  let joined = Nx.concatenate ~axis (List.map (Nx_quant.matrix dt) ws) in
  let w = require_some ~msg:"a matrix" (Nx_quant.find joined) in
  let value y = (Nx.shape y, bits y) in
  let expected = Nx.concatenate ~axis (List.map (Nx_quant.dequant dt) ws) in
  equal ~msg:"its shape" (array int) (Nx.shape expected) (Nx.shape joined);
  equal ~msg:"its values"
    (pair (array int) (array int64))
    (value expected)
    (value (Nx_quant.dequant dt w))

(* The refusal of a matrix of [format], under the function [by]. *)
let packed_refusal by format =
  let name =
    match format with
    | Mxfp4 | Mxfp4_blocks -> "MXFP4"
    | Q8_0 -> "Q8_0"
    | Q4_K -> "Q4_K"
    | Q6_K -> "Q6_K"
    | Iq4_nl -> "IQ4_NL"
  in
  Invalid_argument
    (Printf.sprintf
       "%s: a packed matrix (%s) is read by products over its inputs, Nx.take \
        along another axis and Nx.concatenate with matrices of its format; \
        decode it with Nx_quant.dequant"
       by name)

type ('v, 's, 'd) Nx.Prim.payload += Stand : ('v, 's, 'd) Nx.Prim.payload

(* Functions of nx that read a matrix's elements another way. *)
type other = Other : string * (Nx.host Nx.float32_t -> 'a) -> other

let others =
  let x = Nx.ones Nx.float32 [| 3; 256 |] in
  [
    Other ("Nx.exp", Nx.exp);
    Other ("Nx.add", Nx.add x);
    Other ("Nx.mul_s", fun m -> Nx.mul_s m 2.);
    Other ("Nx.sum", fun m -> Nx.sum m);
    Other ("Nx.to_array", Nx.to_array);
    Other ("Nx.item", Nx.item [ 0; 0 ]);
    Other ("Nx.slice", Nx.slice [ Nx.R (0, 1) ]);
    Other ("Nx.roll", Nx.roll ~axis:0 0);
    Other ("Nx.reshape", Nx.reshape [| 256; 3 |]);
    Other ("Nx.concatenate", fun m -> Nx.concatenate ~axis:0 [ m; x ]);
    Other ("Nx.stack", fun m -> Nx.stack ~axis:0 [ m; x ]);
    Other ("Nx.array_equal", Nx.array_equal x);
    Other ("Nx.transpose", fun m -> Nx.transpose ~axes:[ 0; 1 ] m);
    Other ("Nx.take", Nx.take ~axis:1 (positions [ 0 ]));
    Other
      ( "Nx.take_along_axis",
        Nx.take_along_axis ~axis:0
          (Nx.create Nx.int64 [| 1; 256 |]
             (Array.init 256 (fun i -> Int64.of_int (i mod 3)))) );
    Other ("Nx.sync", Nx.sync);
  ]

let matrix_group =
  let m3 format =
    Nx_quant.matrix Nx.float32 (random_weight ~format [| 3; 256 |])
  in
  group "matrix"
    [
      prop ~count:300
        "a contraction over its inputs, the matrix second or first, and \
         Nx.matmul by its exchange are apply, bit for bit"
        matrix_products matrix_product_law;
      prop ~count:200 "Nx.matmul by a stack's exchange is apply, bit for bit"
        products stack_product_law;
      prop ~count:300
        "a Q4_K matrix read by 16-bit rows is apply's computation, bit for \
         bit, called now and staged"
        (Gen.with_pp pp_shared shared_rows)
        q4_k_reads_law;
      test
        "Nx.matmul raises where it would first drop a leading axis of the stack"
        (fun () ->
          let w = random_weight ~format:Q8_0 [| 1; 2; 32 |] in
          let m = Nx_quant.matrix Nx.float32 w in
          let x = random_floats [| 3; 4; 32 |] in
          equal ~msg:"apply broadcasts" (array int) [| 3; 4; 2 |]
            (Nx.shape (Nx_quant.apply w x));
          raises (packed_refusal "Nx.matmul" Q8_0) (fun () ->
              Nx.matmul x (Nx.matrix_transpose m)));
      prop ~count:200
        "Nx.matmul_segments by a stack's exchange is apply_experts, from its \
         init, bit for bit"
        matrix_experts matrix_experts_law;
      prop ~count:300
        "a complex contraction over its inputs is that of its decoded values, \
         bit for bit"
        complex_products complex_product_law;
      prop ~count:200
        "a complex contraction of rows segmented by expert is that of its \
         decoded values, bit for bit"
        complex_experts complex_experts_law;
      prop ~count:200
        "Nx.take of it, and of its exchange, is dequant of take, bit for bit"
        (Gen.pair takes fdt) matrix_take_law;
      prop ~count:200
        "Nx.place places each part, and each read is its weight's there" placed
        matrix_placement_law;
      prop ~count:300
        "Nx.concatenate of matrices of one format along any axis joins their \
         parts, bit for bit"
        joins join_law;
      test
        "Nx.concatenate refuses a matrix beside an array, of another format or \
         exchanged" (fun () ->
          let m format =
            Nx_quant.matrix Nx.float32 (random_weight ~format [| 256; 256 |])
          in
          let q8 = m Q8_0 in
          let by = "Nx.concatenate" in
          let join ms () = Nx.concatenate ~axis:0 ms in
          raises ~msg:"an array, then a matrix" (packed_refusal by Q8_0)
            (join [ Nx.ones Nx.float32 [| 2; 256 |]; q8 ]);
          let mixed a b =
            Invalid_argument
              (Printf.sprintf
                 "%s: packed matrices join within one format, got %s and %s; \
                  decode them with Nx_quant.dequant"
                 by a b)
          in
          raises ~msg:"another format" (mixed "Q8_0" "Q4_K")
            (join [ q8; q8; m Q4_K ]);
          raises ~msg:"MXFP4 in another layout"
            (mixed "MXFP4 with its scales apart" "MXFP4")
            (join [ m Mxfp4; m Mxfp4_blocks ]);
          let exchanged =
            Invalid_argument
              (by
             ^ ": a packed matrix (Q8_0) joins before its last two axes are \
                exchanged; join the matrices, then exchange the result")
          in
          let t = Nx.matrix_transpose q8 in
          raises ~msg:"exchanged" exchanged (join [ t; t ]);
          raises ~msg:"beside an exchanged one" exchanged (join [ q8; t ]));
      prop ~count:200
        "over cut experts, positions and inputs, Nx.matmul_segments by its \
         exchange is apply_experts there, from its init"
        matrix_cut_experts matrix_cut_experts_law;
      cases
        "Nx.matmul_segments of its exchange asked for its sum adds its init \
         once"
        ~id:fst (init_once ~matrix:true) init_once_law;
      cases
        "has its weight's shape, the dtype it is given and its first part's \
         placement"
        ~id:format_name formats (fun format ->
          let w = random_weight ~format [| 2; 3; 256 |] in
          let m = Nx_quant.matrix Nx.bfloat16 w in
          equal (array int) [| 2; 3; 256 |] (Nx.shape m);
          equal string "bfloat16" (D.name (Nx.dtype m));
          equal (placement ())
            (Nx.placement (List.hd (parts w)))
            (Nx.placement m));
      cases "find gives its weight, and none for an array or its exchange"
        ~id:format_name formats (fun format ->
          let w = random_weight ~format [| 3; 256 |] in
          let m = Nx_quant.matrix Nx.float32 w in
          let same = Testable.make ~pp:Nx.pp ~equal:( == ) in
          let parts_of = function Some w -> parts w | None -> [] in
          equal ~msg:"find" (list same) (parts w) (parts_of (Nx_quant.find m));
          equal ~msg:"an array" (list same) []
            (parts_of (Nx_quant.find (Nx.ones Nx.float32 [| 3; 256 |])));
          let t = Nx.matrix_transpose m in
          equal ~msg:"its exchange" (list same) [] (parts_of (Nx_quant.find t));
          equal ~msg:"its exchange's shape" (array int) [| 256; 3 |]
            (Nx.shape t);
          equal ~msg:"exchanged twice" (list same) (parts w)
            (parts_of (Nx_quant.find (Nx.matrix_transpose t))));
      cases "every other function raises under its own name" ~id:format_name
        formats (fun format ->
          List.iter
            (fun (Other (by, f)) ->
              raises ~msg:by (packed_refusal by format) (fun () ->
                  f (m3 format)))
            others);
      test "its exchange is placed, copied and cast by no function" (fun () ->
          let t = Nx.matrix_transpose (m3 Q8_0) in
          raises (packed_refusal "Nx.place" Q8_0) (fun () -> Nx.place Mem.on t);
          raises (packed_refusal "Nx.copy" Q8_0) (fun () -> Nx.copy t);
          raises (packed_refusal "Nx.cast" Q8_0) (fun () ->
              Nx.cast Nx.float64 t));
      (* A function of a structure that gave the exchange to its function as an
         array would answer by its form: [Nx.zeros_like] of a decoded size. *)
      cases "its exchange in a structure is refused by every function of it"
        ~id:format_name formats (fun format ->
          let v = { Held.m = Nx.matrix_transpose (m3 format) } in
          let s = held () in
          let at by = packed_refusal (by ^ ": m") format in
          let given = ref 0 in
          let zeros _ a =
            incr given;
            Nx.zeros_like a
          in
          raises ~msg:"visits" (at "Nx.Ptree.visits") (fun () ->
              Nx.Ptree.visits s v);
          raises ~msg:"map" (at "Nx.Ptree.map") (fun () ->
              Nx.Ptree.map s zeros v);
          raises ~msg:"map2" (at "Nx.Ptree.map2") (fun () ->
              Nx.Ptree.map2 s (fun _ a _ -> a) v v);
          raises ~msg:"fold" (at "Nx.Ptree.fold") (fun () ->
              Nx.Ptree.fold s (fun _ _ n -> n + 1) v 0);
          raises ~msg:"flatten" (at "Nx.Ptree.flatten") (fun () ->
              Nx.Ptree.flatten s v);
          raises ~msg:"cast" (at "Nx.Ptree.cast") (fun () ->
              Nx.Ptree.cast (module Held) Nx.float64 v);
          raises ~msg:"cast to its own dtype" (at "Nx.Ptree.cast") (fun () ->
              Nx.Ptree.cast (module Held) Nx.float32 v);
          raises ~msg:"place" (at "Nx.Ptree.place") (fun () ->
              Nx.Ptree.place (module Held) Mem.on v);
          raises ~msg:"norm" (at "Nx.Ptree.norm") (fun () ->
              Nx.Ptree.norm s Nx.float32 v);
          raises ~msg:"Nx.check" (at "Nx.check") (fun () ->
              Nx.check s (Nx.ones Nx.bool [||]) v (fun _ _ -> Exit));
          raises ~msg:"Nx.associative_scan" (at "Nx.associative_scan")
            (fun () -> Nx.associative_scan s (fun a _ -> a) v);
          equal ~msg:"no function is given it" int 0 !given);
      (* A walk that returns each part returns the matrix itself, so that a fold
         or a flatten of a model rebuilds none. *)
      cases "a walk that keeps its parts keeps the matrix" ~id:format_name
        formats (fun format ->
          let m = m3 format in
          let s = held () in
          satisfies ~msg:"map" ~claim:"the matrix itself" pass
            (fun v -> v.Held.m == m)
            (Nx.Ptree.map s (fun _ a -> a) { Held.m });
          satisfies ~msg:"cast to its dtype" ~claim:"the matrix itself" pass
            (fun v -> v.Held.m == m)
            (Nx.Ptree.cast (module Held) Nx.float32 { Held.m }));
      (* The answer decodes the parts: a part a donation ended raises under the
         function called, where the decoding's calls would name themselves. *)
      cases
        "a product over a matrix whose parts were donated names its function"
        ~id:format_name formats (fun format ->
          let m = m3 format in
          ignore (Nx.Ptree.donate (held ()) { Held.m });
          let donated by = function
            | Invalid_argument e ->
                String.starts_with ~prefix:(by ^ ": ") e
                && String.ends_with ~suffix:" was donated" e
            | _ -> false
          in
          raises_match ~msg:"Nx.dot" (donated "Nx.dot") (fun () ->
              Nx.dot m (Nx.ones Nx.float32 [| 256 |]));
          raises_match ~msg:"Nx.take" (donated "Nx.take") (fun () ->
              Nx.take ~axis:0 (Nx.create Nx.int64 [| 1 |] [| 0L |]) m);
          raises_match ~msg:"Nx.matmul" (donated "Nx.matmul") (fun () ->
              Nx.matmul
                (Nx.ones Nx.float32 [| 2; 256 |])
                (Nx.matrix_transpose m)));
      (* The answer's own calls over the other operand would refuse it under
         their names, as [Nx.reshape]. *)
      cases
        "a product with an operand every operation refuses raises under the \
         function called"
        ~id:format_name formats (fun format ->
          let m = m3 format in
          let x = Nx.ones Nx.float32 [| 2; 256 |] in
          let inert like =
            Nx.Prim.traced
              (Nx.Prim.inert ~name:"test.inert" "a stand-in")
              (Nx.Prim.form like) Stand
          in
          let gone like =
            Nx.Prim.interpret ~name:"test.gone" Values
              (fun _ ~by op -> Nx.Prim.eval ~by op)
              (fun i -> Nx.Prim.traced i (Nx.Prim.form like) Stand)
          in
          let first = Nx.Pattern.v "o i, r i -> r o | i" in
          let returned =
            "a value of test.gone, used after test.gone returned"
          in
          raises ~msg:"inert, the matrix first"
            (Invalid_argument "Nx.contract: a stand-in") (fun () ->
              Nx.contract Nx.float32 first m (inert x));
          raises ~msg:"returned, the matrix first"
            (Invalid_argument ("Nx.contract: " ^ returned))
            (fun () -> Nx.contract Nx.float32 first m (gone x));
          raises ~msg:"an init that has returned"
            (Invalid_argument ("Nx.contract: " ^ returned))
            (fun () ->
              Nx.contract Nx.float32
                ~init:(gone (Nx.zeros Nx.float32 [| 2; 3 |]))
                (Nx.Pattern.v "r i, o i -> r o | i")
                x m);
          raises ~msg:"Nx.matmul of an inert vector"
            (Invalid_argument "Nx.matmul: a stand-in") (fun () ->
              Nx.matmul m (inert (Nx.ones Nx.float32 [| 256 |]))));
      cases "Nx.Ptree.cast to a dtype that is not float names itself"
        ~id:format_name formats (fun format ->
          raises
            (Invalid_argument
               "Nx.Ptree.cast: a packed matrix is read at a float dtype, got \
                int32") (fun () ->
              Nx.Ptree.cast (module Held) Nx.int32 { Held.m = m3 format }));
      cases "Nx.cast and Nx.Ptree.cast keep its bytes at another float dtype"
        ~id:format_name formats (fun format ->
          let w = random_weight ~format [| 3; 256 |] in
          let m = Nx_quant.matrix Nx.float32 w in
          let same = Testable.make ~pp:Nx.pp ~equal:( == ) in
          let parts_of m =
            match Nx_quant.find m with Some w -> parts w | None -> []
          in
          let c = Nx.cast Nx.bfloat16 m in
          equal ~msg:"Nx.cast's dtype" string "bfloat16" (D.name (Nx.dtype c));
          equal ~msg:"Nx.cast's parts" (list same) (parts w) (parts_of c);
          let { Held.m = c } =
            Nx.Ptree.cast (module Held) Nx.float64 { Held.m }
          in
          equal ~msg:"Ptree.cast's dtype" string "float64" (D.name (Nx.dtype c));
          equal ~msg:"Ptree.cast's parts" (list same) (parts w) (parts_of c);
          raises ~msg:"an integer dtype"
            (Invalid_argument
               "Nx.cast: a packed matrix is read at a float dtype, got int32")
            (fun () -> Nx.cast Nx.int32 m));
      (* The source's parts donated and written over in place: a copy that
         shared their memory would read the new bytes or raise. *)
      cases "Nx.copy is the matrix of a copy of each part" ~id:format_name
        formats (fun format ->
          let w = random_weight ~format [| 3; 256 |] in
          let m = Nx_quant.matrix Nx.bfloat16 w in
          let decoded = bits (Nx_quant.dequant Nx.float32 w) in
          let c = Nx.copy m in
          equal ~msg:"its shape" (array int) [| 3; 256 |] (Nx.shape c);
          equal ~msg:"its dtype" string "bfloat16" (D.name (Nx.dtype c));
          let w' =
            match Nx_quant.find c with
            | Some w' -> w'
            | None -> fail "the copy is no matrix"
          in
          equal ~msg:"its format" string (format_name format)
            (format_name (format_of w'));
          (* Inside an interpretation that reaches every operation, as a
             compiler's, the copy of each part goes to it. *)
          let staged =
            passing Extent (fun i ->
                match Nx_quant.find (Nx.copy m) with
                | Some w' ->
                    List.map
                      (fun p ->
                        ( Option.is_some (Nx.Prim.owner p),
                          Nx.to_array (unheld i p) ))
                      (parts w')
                | None -> fail "the staged copy is no matrix")
          in
          equal ~msg:"staged, its parts"
            (list (pair bool (array int)))
            (List.map (fun p -> (true, Nx.to_array p)) (parts w))
            staged;
          let s = held () in
          let { Held.m = given } = Nx.Ptree.donate s { Held.m } in
          ignore
            (Nx.Ptree.map s (fun _ a -> Nx.bitwise_not a) { Held.m = given });
          equal ~msg:"its values, after the source's parts are written over"
            (array int64) decoded
            (bits (Nx_quant.dequant Nx.float32 w')));
      test "a structure walks it as its case, then its weight's" (fun () ->
          let m = Nx_quant.matrix Nx.float32 (random_weight [| 3; 64 |]) in
          equal (list string)
            [
              "m: case \"Nx_quant.matrix float32\"";
              "m: case \"mxfp4\"";
              "m.codes: a leaf";
              "m.scales: a leaf";
            ]
            (visited (held ()) { Held.m }));
      test "Nx.Ptree.place places it by its parts' roles" (fun () ->
          let w = random_weight [| 4; 64 |] in
          let m = Nx_quant.matrix Nx.float32 w in
          let role path =
            match Nx.Ptree.Path.segments path with
            | [ _; Nx.Ptree.Path.Field "scales" ] -> Mem.on
            | _ -> Mem.split ~axis:0
          in
          let { Held.m = placed } =
            Nx.Ptree.map (held ())
              (fun path t -> Nx.place (role path) t)
              (Nx.Ptree.place (module Held) Mem.on { Held.m })
          in
          match Nx_quant.find placed with
          | Some (Mxfp4 { codes; scales }) ->
              equal ~msg:"codes" (placement ()) (Mem.split ~axis:0)
                (Nx.placement codes);
              equal ~msg:"scales" (placement ()) Mem.on (Nx.placement scales)
          | Some _ | None -> fail "the placed leaf is no MXFP4 matrix");
      test "flattened and rebuilt, it is the matrix of its parts" (fun () ->
          let w = random_weight ~format:Q8_0 [| 3; 64 |] in
          let m = Nx_quant.matrix Nx.float32 w in
          let s = held () in
          let flat, _ = Nx.Ptree.flatten s { Held.m } in
          equal ~msg:"its leaves" int 1 (List.length flat);
          let { Held.m = m' } = Nx.Ptree.rebuild s ~like:{ Held.m } flat in
          let same = Testable.make ~pp:Nx.pp ~equal:( == ) in
          equal (list same) (parts w)
            (match Nx_quant.find m' with Some w -> parts w | None -> []));
      test "Nx.Ptree.map2 of a matrix and an array names both" (fun () ->
          let m =
            Nx_quant.matrix Nx.float32 (random_weight ~format:Q8_0 [| 3; 64 |])
          in
          let x = Nx.ones Nx.float32 [| 3; 64 |] in
          raises
            (Invalid_argument
               "Nx.Ptree.map2: m: case \"Nx_quant.matrix float32\" in the \
                first value, a leaf in the second") (fun () ->
              Nx.Ptree.map2 (held ()) (fun _ a _ -> a) { Held.m } { Held.m = x }));
      test "a function of its form alone answers as for an array" (fun () ->
          let m =
            Nx_quant.matrix Nx.float32 (random_weight ~format:Q8_0 [| 3; 64 |])
          in
          equal ~msg:"Nx.zeros_like" (array float_exact) (Array.make 192 0.)
            (Nx.to_array (Nx.zeros_like m)));
      test "Nx.Ptree's vector takes it by its bytes, which are no part of it"
        (fun () ->
          let m =
            Nx_quant.matrix Nx.float32 (random_weight ~format:Q8_0 [| 3; 64 |])
          in
          let s = held () in
          equal ~msg:"norm" float_exact 0.
            (Nx.item [] (Nx.Ptree.norm s Nx.float32 { Held.m }));
          let k = Nx.scalar Nx.float32 2. in
          let { Held.m = scaled } = Nx.Ptree.scale s k { Held.m } in
          let same = Testable.make ~pp:Nx.pp ~equal:( == ) in
          let parts_of m =
            match Nx_quant.find m with Some w -> parts w | None -> []
          in
          equal ~msg:"scale keeps its parts" (list same) (parts_of m)
            (parts_of scaled));
    ]

(* Float weights *)

(* The float dtypes float32 holds exactly, a float weight's. *)
let stored = List.filter (fun (F d) -> D.name d.dtype <> "float64") fdts

(* A float weight's values, at its view. *)
type float_values =
  | Fv : { view : string; values : (float, 'b, Nx.host) Nx.t } -> float_values

let pp_float_values ppf (Fv { view; values }) =
  pp_weight ppf (view, Nx_quant.float values)

(* Values of [shape] at [at], NaN, infinities and [-0.] among them: contiguous,
   the exchange of a contiguous array, flipped, or broadcast along their first
   axis. *)
let values_at (F d) shape =
  let open Gen in
  let r = Array.length shape in
  let+ xs = array ~size:(constant (Array.fold_left ( * ) 1 shape)) entry
  and+ view =
    of_list ~pp:Format.pp_print_string
      [ "contiguous"; "exchanged"; "flipped"; "broadcast" ]
  in
  let made s = Nx.cast d.dtype (Nx.create Nx.float64 s xs) in
  match view with
  | "exchanged" ->
      let s = Array.copy shape in
      s.(r - 2) <- shape.(r - 1);
      s.(r - 1) <- shape.(r - 2);
      Fv { view; values = Nx.matrix_transpose (made s) }
  | "flipped" -> Fv { view; values = Nx.flip (made shape) }
  | "broadcast" when r >= 3 && shape.(0) > 0 ->
      let first = Nx.R (0, 1) :: List.init (r - 1) (fun _ -> Nx.A) in
      Fv { view; values = Nx.broadcast_to shape (Nx.slice first (made shape)) }
  | _ -> Fv { view = "contiguous"; values = made shape }

(* Values of [[| lead…; n; k |]], [lead] drawn by [lead], at a dtype of
   [stored], as {!values_at} draws them. *)
let float_values ?(lead = Gen.list ~size:(Gen.int_range 0 2) (extent 3)) () =
  let open Gen in
  with_pp pp_float_values
    (let* lead, n, k = triple lead (extent 4) (extent 9) in
     let* at = of_list ~pp:pp_fdt stored in
     values_at at (Array.of_list (lead @ [ n; k ])))

let float_products =
  let open Gen in
  with_pp
    (fun ppf (v, X { x; _ }, init, sum) ->
      Format.fprintf ppf "@[<v>%a@,x %a@,init %b, sum %b@]" pp_float_values v
        Nx.pp x init sum)
    (let* (Fv { values; _ } as v) = float_values () in
     let lead, _, k = dims (Nx_quant.float values) in
     let+ x = input ~batch:lead ~inputs:k () and+ init = bool and+ sum = bool in
     (v, x, init, sum))

(* A float weight's product holds {!Nx.contract}'s bound over its values, and
   its matrix's reads are that product, bit for bit. *)
let float_product_law (Fv { view; values }, X { at; x }, init, sum) =
  let w = Nx_quant.float values in
  let lead, n, k = dims w in
  List.iter
    (fun (F d) ->
      let name = D.name d.dtype in
      cover ("values of " ^ name) (D.name (Nx.dtype values) = name))
    stored;
  cover "float64 rows" (D.name (Nx.dtype x) = "float64");
  cover "a view of the values" (view <> "contiguous");
  cover "a stack" (Array.length lead > 0);
  cover "no input" (k = 0);
  cover "a value that is not finite"
    (Array.exists
       (fun v -> not (Float.is_finite v))
       (Nx.to_array (Nx.cast Nx.float64 values)));
  let dt = Nx.dtype x in
  let m = Nx_quant.matrix dt w in
  let y = Nx_quant.apply w x in
  applied ~at w x y;
  reads ~msg:"Nx.matmul by its exchange"
    (fun () -> y)
    (fun () -> Nx.matmul x (Nx.matrix_transpose m));
  if Array.length lead = 0 then begin
    let init =
      if init then
        Some (Nx.cast dt (Nx.arange_f Nx.float32 0. (float_of_int n) 1.))
      else None
    in
    let direct () = Nx_quant.apply ~sum ?init w x in
    let second, first = linear_patterns (Nx.ndim x) in
    reads ~msg:"the matrix second" direct (fun () ->
        Nx.contract dt ~sum ?init second x m);
    reads ~msg:"the matrix first" direct (fun () ->
        Nx.contract dt ~sum ?init first m x)
  end

let float_experts =
  let open Gen in
  let draw lead =
    let+ (Fv { view; values }) = float_values ~lead () in
    (view, Nx_quant.float values)
  in
  with_pp pp_experts (draw_experts ~draw ())

(* A float stack's routed product holds the bound of each row's product, and its
   exchange's segmented product is that product, bit for bit. *)
let float_experts_law (_, w, ids, X { at; x }) =
  let e = (Nx_quant.shape w).(0) in
  cover "an id out of range"
    (Array.exists (fun i -> i < 0L || i >= Int64.of_int e) (Nx.to_array ids));
  cover "no position" (Nx.numel ids = 0);
  let y = Nx_quant.apply_experts ~ids w x in
  routed_rows ~at w ids x (flat64 y);
  let m = Nx_quant.matrix (Nx.dtype x) w in
  reads ~msg:"Nx.matmul_segments by its exchange"
    (fun () -> y)
    (fun () -> Nx.matmul_segments ids x (Nx.swapaxes 1 2 m))

(* Positions along an axis of [d]: in range and its neighbours outside, of one
   axis or two. *)
let float_takes =
  let open Gen in
  with_pp
    (fun ppf (v, axis, p, F d) ->
      Format.fprintf ppf "@[<v>%a@,axis %d at %a, read at %a@]" pp_float_values
        v axis Nx.pp p D.pp d.dtype)
    (let* (Fv { values; _ } as v) = float_values () in
     let r = Nx.ndim values in
     let* axis = int_range 0 (r - 1) in
     let d = Nx.dim axis values in
     let* shape =
       one_of
         [
           map (fun p -> [| p |]) (int_range 0 4);
           map (fun (a, b) -> [| a; b |]) (pair (int_range 1 2) (int_range 1 3));
         ]
     in
     let+ ps =
       array ~size:(constant (Array.fold_left ( * ) 1 shape)) (int_range (-1) d)
     and+ at = fdt in
     (v, axis, Nx.create Nx.int64 shape (Array.map Int64.of_int ps), at))

(* A gather from a float weight, by take or by its matrix, along any axis, its
   inputs' too, is the gather of its values. *)
let float_take_law (Fv { values; _ }, axis, p, F d) =
  let r = Nx.ndim values in
  let k = Nx.dim (-1) values in
  cover "along the inputs" (axis = r - 1);
  cover "along the rows" (axis = r - 2);
  cover "along a leading axis" (axis < r - 2);
  cover "a position out of range"
    (Array.exists
       (fun i -> i < 0L || i >= Int64.of_int (Nx.dim axis values))
       (Nx.to_array p));
  cover "positions of two axes" (Nx.ndim p = 2);
  let w = Nx_quant.float values in
  let value y = (Nx.shape y, bits y) in
  let value_t = pair (array int) (array int64) in
  let expected = Nx.cast d.dtype (Nx.take ~axis p values) in
  equal ~msg:"Nx_quant.take" value_t (value expected)
    (value (Nx_quant.dequant d.dtype (Nx_quant.take ~axis p w)));
  let m = Nx_quant.matrix d.dtype w in
  equal ~msg:"Nx.take of its matrix" value_t (value expected)
    (value (Nx.take ~axis p m));
  (* The exchange's axes swap the last two. *)
  let axis' =
    if axis = r - 1 then r - 2 else if axis = r - 2 then r - 1 else axis
  in
  cover "of the exchange along its inputs" (axis' = r - 1 && k > 0);
  equal ~msg:"Nx.take of its exchange" value_t
    (value
       (Nx.cast d.dtype (Nx.take ~axis:axis' p (Nx.matrix_transpose values))))
    (value (Nx.take ~axis:axis' p (Nx.matrix_transpose m)))

(* Float weights of one dtype, drawn as {!values_at} draws them, whose shapes
   differ along one axis alone, the axis of their join, and a dtype to read them
   at. *)
let float_joins =
  let open Gen in
  with_pp
    (fun ppf (axis, vs, F d) ->
      Format.fprintf ppf "@[<v>joined along axis %d at %a" axis D.pp d.dtype;
      List.iter (fun v -> Format.fprintf ppf "@,%a" pp_float_values v) vs;
      Format.fprintf ppf "@]")
    (let* lead = list ~size:(int_range 0 2) (extent 3) in
     let r = List.length lead + 2 in
     let* axis, n, k, at =
       quad
         (int_range 0 (r - 1))
         (extent 4) (extent 5)
         (of_list ~pp:pp_fdt stored)
     in
     let piece =
       let* e = extent 4 in
       let s = Array.of_list (lead @ [ n; k ]) in
       s.(axis) <- e;
       values_at at s
     in
     let+ vs = list ~size:(int_range 1 3) piece and+ read = fdt in
     (axis, vs, read))

(* The join of float matrices of one dtype is the matrix of their joined
   values. *)
let float_join_law (axis, vs, F d) =
  let r = match vs with Fv { values; _ } :: _ -> Nx.ndim values | [] -> 0 in
  cover "along a leading axis" (axis < r - 2);
  cover "along the rows" (axis = r - 2);
  cover "along the inputs" (axis = r - 1);
  cover "a view" (List.exists (fun (Fv { view; _ }) -> view <> "contiguous") vs);
  cover "a value that is not finite"
    (List.exists
       (fun (Fv { values; _ }) ->
         Array.exists
           (fun v -> not (Float.is_finite v))
           (Nx.to_array (Nx.cast Nx.float64 values)))
       vs);
  cover "read at float64" (D.name d.dtype = "float64");
  let ws = List.map (fun (Fv { values; _ }) -> Nx_quant.float values) vs in
  let joined = Nx.concatenate ~axis (List.map (Nx_quant.matrix d.dtype) ws) in
  let w = require_some ~msg:"a matrix" (Nx_quant.find joined) in
  let expected =
    Nx.concatenate ~axis (List.map (Nx_quant.dequant d.dtype) ws)
  in
  equal ~msg:"its values"
    (pair (array int) (array int64))
    (Nx.shape expected, bits expected)
    (Nx.shape joined, bits (Nx_quant.dequant d.dtype w))

let float_group =
  let bf16 shape =
    Nx.cast Nx.bfloat16
      (Nx.init Nx.float32 shape (fun i ->
           sin (float_of_int (Array.fold_left ( + ) 1 i))))
  in
  group "float"
    [
      prop ~count:300
        "a product holds the contraction's bound over the values, and its \
         matrix's reads are it, bit for bit"
        float_products float_product_law;
      prop ~count:200
        "a routed product holds each row's bound, and Nx.matmul_segments by \
         its exchange is it, bit for bit"
        float_experts float_experts_law;
      prop ~count:300
        "a gather along any axis at any positions is the gather of its values"
        float_takes float_take_law;
      prop ~count:200
        "Nx.concatenate of matrices of one dtype joins their values" float_joins
        float_join_law;
      cases "dequant is the values at each dtype, bit for bit"
        ~id:(fun (F d) -> D.name d.dtype)
        fdts
        (fun (F d) ->
          let x = bf16 [| 2; 3; 5 |] in
          equal (array int64)
            (bits (Nx.cast d.dtype x))
            (bits (Nx_quant.dequant d.dtype (Nx_quant.float x))));
      test "a cut along the inputs falls between its blocks" (fun () ->
          let x = bf16 [| 3; 8 |] and rows = random_floats [| 2; 8 |] in
          let w = Nx_quant.float x in
          let placed = Nx_quant.place (Mem.split ~axis:1) w in
          equal ~msg:"its values" (array int64)
            (bits (Nx_quant.dequant Nx.float32 w))
            (bits (Nx_quant.dequant Nx.float32 placed));
          applied ~at:f32 w rows (Nx_quant.apply placed (Nx.place Mem.on rows)));
      test "a cast, a placement and a walk keep its values' dtype" (fun () ->
          let x = bf16 [| 3; 4 |] in
          let m = Nx_quant.matrix Nx.float32 (Nx_quant.float x) in
          let c = Nx.cast Nx.float64 m in
          equal ~msg:"cast's dtype" string "float64" (D.name (Nx.dtype c));
          (match Nx_quant.find c with
          | Some (Float { values }) ->
              equal ~msg:"cast's values" string "bfloat16"
                (D.name (Nx.dtype values))
          | Some _ | None -> fail "the cast is no float matrix");
          equal ~msg:"its visits" (list string)
            [
              "m: case \"Nx_quant.matrix float32\"";
              "m: case \"float\"";
              "m.values: a leaf";
            ]
            (visited (held ()) { Held.m });
          let { Held.m = placed } =
            Nx.Ptree.place (module Held) Mem.on { Held.m }
          in
          match Nx_quant.find placed with
          | Some (Float { values }) ->
              equal ~msg:"placed" (placement ()) Mem.on (Nx.placement values);
              equal ~msg:"placed values' dtype" string "bfloat16"
                (D.name (Nx.dtype values))
          | Some _ | None -> fail "the placed leaf is no float matrix");
      test "find gives the weight of its values" (fun () ->
          let x = bf16 [| 3; 4 |] in
          let m = Nx_quant.matrix Nx.float32 (Nx_quant.float x) in
          match Nx_quant.find m with
          | Some (Float { values }) ->
              equal ~msg:"its values" (array int64) (bits x) (bits values)
          | Some _ | None -> fail "no float weight");
      test "Nx.take_along_axis of its matrix gathers its values" (fun () ->
          let x = bf16 [| 3; 5 |] in
          let m = Nx_quant.matrix Nx.float32 (Nx_quant.float x) in
          let p =
            Nx.create Nx.int64 [| 2; 5 |]
              (Array.init 10 (fun i -> Int64.of_int ((i * 7 mod 5) - 1)))
          in
          equal (array int64)
            (bits (Nx.cast Nx.float32 (Nx.take_along_axis ~axis:0 p x)))
            (bits (Nx.take_along_axis ~axis:0 p m)));
      test "refuses float64 values and values of one axis" (fun () ->
          raises
            (Invalid_argument
               "Nx_quant.float: values of float64, which float32 does not hold \
                exactly; read them at float32 with Nx.cast") (fun () ->
              Nx_quant.float (Nx.zeros Nx.float64 [| 2; 2 |]));
          raises
            (Invalid_argument
               "Nx_quant.float: values must have shape [...; n; k], got [4]")
            (fun () -> Nx_quant.float (Nx.zeros Nx.bfloat16 [| 4 |])));
      test "Nx.concatenate refuses matrices of two dtypes, naming both"
        (fun () ->
          let a = Nx_quant.matrix Nx.float32 (Nx_quant.float (bf16 [| 2; 4 |]))
          and b =
            Nx_quant.matrix Nx.float32
              (Nx_quant.float (Nx.cast Nx.float16 (bf16 [| 2; 4 |])))
          in
          raises
            (Invalid_argument
               "Nx.concatenate: packed matrices join within one format, got \
                bfloat16 and float16; decode them with Nx_quant.dequant")
            (fun () -> Nx.concatenate ~axis:0 [ a; b ]));
      test "Nx.concatenate refuses a float matrix beside a Q8_0 one" (fun () ->
          let a = Nx_quant.matrix Nx.float32 (Nx_quant.float (bf16 [| 2; 32 |]))
          and b =
            Nx_quant.matrix Nx.float32 (random_weight ~format:Q8_0 [| 2; 32 |])
          in
          raises
            (Invalid_argument
               "Nx.concatenate: packed matrices join within one format, got \
                bfloat16 and Q8_0; decode them with Nx_quant.dequant")
            (fun () -> Nx.concatenate ~axis:0 [ a; b ]));
      (* The source's values donated and written over in place: a copy that
         shared their memory would read the new values. *)
      test "Nx.copy is the matrix of a copy of its values" (fun () ->
          let x = bf16 [| 3; 4 |] in
          let expected = bits x in
          let m = Nx_quant.matrix Nx.float32 (Nx_quant.float x) in
          let c = Nx.copy m in
          equal ~msg:"its dtype" string "float32" (D.name (Nx.dtype c));
          let values =
            match Nx_quant.find c with
            | Some (Float { values }) -> Nx.cast Nx.bfloat16 values
            | Some _ | None -> fail "the copy is no float matrix"
          in
          equal ~msg:"its values" (array int64) expected (bits values);
          let s = held () in
          let { Held.m = given } = Nx.Ptree.donate s { Held.m } in
          ignore (Nx.Ptree.map s (fun _ a -> Nx.neg a) { Held.m = given });
          equal ~msg:"its values, after the source's are written over"
            (array int64) expected (bits values));
      cases "every other function raises under its own name, naming its dtype"
        ~id:(fun (Other (by, _)) -> by)
        (List.filter
           (fun (Other (by, _)) ->
             by <> "Nx.take" && by <> "Nx.take_along_axis")
           others)
        (fun (Other (by, f)) ->
          let m =
            Nx_quant.matrix Nx.float32 (Nx_quant.float (bf16 [| 3; 256 |]))
          in
          raises
            (Invalid_argument
               (Printf.sprintf
                  "%s: a packed matrix (bfloat16) is read by products over its \
                   inputs, Nx.take and Nx.concatenate with matrices of its \
                   format; decode it with Nx_quant.dequant"
                  by))
            (fun () -> f m));
    ]

(* Donated arguments *)

(* A weight of each format and one of float values, of a shape, by its name. *)
let weights_of =
  ("float", fun s -> Nx_quant.float (random_floats s))
  :: List.map (fun f -> (format_name f, random_weight ~format:f)) formats

(* Nx.donate: a function of several operations reads a donated argument as a
   value over its memory. Each function is called on live arguments and on
   donated copies, and gives the same bits. A copy's memory is its own: memory a
   live value reads is never freed under a handle. *)
let donation_group =
  let same ~msg call =
    let want = bits (call ~donated:false) in
    equal ~msg (array int64) want (bits (call ~donated:true))
  in
  let given ~donated x = if donated then Nx.donate (Nx.copy x) else x in
  let given_weight ~donated w =
    if donated then
      let copied = Nx.Ptree.map description (fun _ t -> Nx.copy t) w in
      Nx.Ptree.donate description copied
    else w
  in
  let of_weights name law =
    cases (name ^ " of donated arguments has the bits of live ones")
      ~id:fst weights_of (fun (_, weight) -> law weight)
  in
  let at_each law =
    List.iter (fun (F d as at) -> law (D.name d.dtype) at) fdts
  in
  group "donated arguments"
    [
      of_weights "dequant" (fun weight ->
          at_each (fun msg (F d) ->
              let w = weight [| 3; 256 |] in
              same ~msg (fun ~donated ->
                  Nx_quant.dequant d.dtype (given_weight ~donated w))));
      of_weights "apply" (fun weight ->
          at_each (fun msg (F d) ->
              let w = weight [| 2; 3; 256 |] in
              let x = Nx.cast d.dtype (random_floats [| 2; 4; 256 |]) in
              let init = Nx.cast d.dtype (random_floats [| 2; 4; 3 |]) in
              same ~msg (fun ~donated ->
                  Nx_quant.apply ~init:(given ~donated init)
                    (given_weight ~donated w) (given ~donated x))));
      (* Fewer positions than experts, whose matrices are gathered first where
         the format decodes, and more. *)
      of_weights "apply_experts" (fun weight ->
          at_each (fun msg (F d) ->
              List.iter
                (fun p ->
                  let w = weight [| 4; 3; 256 |] in
                  let ids =
                    positions (List.init p (fun i -> (i * 5 mod 6) - 1))
                  in
                  let x = Nx.cast d.dtype (random_floats [| p; 256 |]) in
                  same ~msg:(Printf.sprintf "%d positions, %s" p msg)
                    (fun ~donated ->
                      Nx_quant.apply_experts ~ids:(given ~donated ids)
                        (given_weight ~donated w) (given ~donated x)))
                [ 3; 12 ]));
      of_weights "take" (fun weight ->
          let w = weight [| 4; 3; 256 |] and p = positions [ 2; -1; 0 ] in
          same ~msg:"its values" (fun ~donated ->
              Nx_quant.dequant Nx.float32
                (Nx_quant.take ~axis:0 (given ~donated p)
                   (given_weight ~donated w))));
      cases "quantize_q8_0 of a donated value has the bits of a live one"
        ~id:(fun (F d) -> D.name d.dtype)
        fdts
        (fun (F d) ->
          let x = Nx.cast d.dtype (random_floats [| 3; 64 |]) in
          same ~msg:"its values" (fun ~donated ->
              Nx_quant.dequant Nx.float32
                (Nx_quant.quantize_q8_0 (given ~donated x))));
      cases "a refused product leaves a donated weight readable" ~id:fst
        weights_of (fun (_, weight) ->
          let w = weight [| 2; 5; 256 |] in
          let handle = given_weight ~donated:true w in
          refused ~by:"Nx_quant.apply" (fun () ->
              Nx_quant.apply handle (random_floats [| 3; 1; 256 |]));
          equal (array int64)
            (bits (Nx_quant.dequant Nx.float32 w))
            (bits (Nx_quant.dequant Nx.float32 handle)));
      (* The matrix is no handle, so every read of it gives its values. *)
      of_weights "each of two reads of a matrix" (fun weight ->
          let w = weight [| 4; 256 |] in
          let x = random_floats [| 2; 256 |] and p = positions [ 2; 0 ] in
          let reads m =
            [ Nx.matmul x (Nx.matrix_transpose m); Nx.take ~axis:0 p m ]
          in
          let want = List.map bits (reads (Nx_quant.matrix Nx.float32 w)) in
          let m = Nx_quant.matrix Nx.float32 (given_weight ~donated:true w) in
          equal (list (array int64)) want (List.map bits (reads m));
          equal ~msg:"read again"
            (list (array int64))
            want
            (List.map bits (reads m)));
    ]

let () =
  exit
    (run "nx quant"
       [
         placement_group;
         formats_group;
         constructors;
         quantising;
         dequant_group;
         apply_group;
         experts_group;
         take_group;
         walk_group;
         matrix_group;
         float_group;
         donation_group;
       ])
