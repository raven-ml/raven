(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(* Bits and fragments *)

type bit = N of int | M of int | K of int

let equal_bit (b0 : bit) b1 = b0 = b1
let dim = function N _ -> 'n' | M _ -> 'm' | K _ -> 'k'
let index = function N i | M i | K i -> i
let pp_bit ppf b = Format.fprintf ppf "%c%d" (dim b) (index b)

type fragment = { lanes : bit list; elements : bit list }

let frag lanes elements = { lanes; elements }

let pp_tuple pp_elt ppf = function
  | [ x ] -> Format.fprintf ppf "(%a,)" pp_elt x
  | xs ->
      let sep ppf () = Format.pp_print_string ppf ", " in
      Format.fprintf ppf "(%a)" (Format.pp_print_list ~pp_sep:sep pp_elt) xs

let pp_fragment ppf f =
  let pp_quoted ppf b = Format.fprintf ppf "'%a'" pp_bit b in
  pp_tuple (pp_tuple pp_quoted) ppf [ f.lanes; f.elements ]

let bits f = f.lanes @ f.elements
let of_dims ds = List.filter (fun b -> String.contains ds (dim b))

(* Tensor cores *)

type t = {
  dtype_in : Dtype.t;
  dtype_out : Dtype.t;
  frag_a : fragment;
  frag_b : fragment;
  frag_c : fragment;
}

let axis_coords tc =
  let used = bits tc.frag_a @ bits tc.frag_c in
  (* [bit 0] to the highest bit of its dimension that [used] names. *)
  let upto bit =
    let top m b = if dim b = dim (bit 0) then max m (index b) else m in
    List.init (List.fold_left top (-1) used + 1) bit
  in
  upto (fun i -> N i) @ upto (fun i -> M i) @ upto (fun i -> K i)

let base_upcast_axes tc =
  List.rev (of_dims "k" (axis_coords tc) @ tc.frag_c.elements)

let relabel tc =
  let pairs f =
    let slots = List.take (List.length f.elements) (base_upcast_axes tc) in
    let rec zip ys cs =
      match (ys, cs) with y :: ys, c :: cs -> (c, y) :: zip ys cs | _ -> []
    in
    zip (tc.frag_c.lanes @ List.rev slots) (bits f)
  in
  (pairs tc.frag_a, pairs tc.frag_b)

let frag_coords tc =
  let coord f ax lane elem =
    let part d =
      let sum bs v =
        let bit j b = if dim b = d then ((v lsr j) land 1) lsl index b else 0 in
        List.fold_left ( + ) 0 (List.mapi bit bs)
      in
      sum f.lanes lane + sum f.elements elem
    in
    (part ax.[0], part ax.[1])
  in
  let coords f ax =
    Array.init
      (1 lsl List.length f.lanes)
      (fun lane -> Array.init (1 lsl List.length f.elements) (coord f ax lane))
  in
  (coords tc.frag_a "mk", coords tc.frag_b "kn", coords tc.frag_c "mn")

let dims tc =
  let size d = 1 lsl List.length (of_dims d (axis_coords tc)) in
  (size "n", size "m", size "k")

let threads tc = 1 lsl List.length tc.frag_c.lanes

let check tc =
  let coords = axis_coords tc in
  let subset bs0 bs1 = List.for_all (fun b -> List.mem b bs1) bs0 in
  (* Each refusal starts with the field at fault: "frag_a: ...". C's lanes are
     the warp's, so C is checked first, and a lane count other than C's is A's
     or B's fault. *)
  let check_fragment name f ds =
    let own = of_dims ds coords and all = bits f in
    let distinct = List.length (List.sort_uniq compare all) = List.length all in
    if List.length f.lanes <> List.length tc.frag_c.lanes then
      invalid_arg
        (Format.asprintf "%s: %a has the wrong lane count" name pp_fragment f);
    if
      not
        (distinct && subset f.elements own && subset own all
        && subset all (own @ of_dims "mn" coords))
    then
      invalid_arg
        (Format.asprintf "%s: %a isn't distinct bits covering %s" name
           pp_fragment f ds)
  in
  check_fragment "frag_c" tc.frag_c "mn";
  check_fragment "frag_a" tc.frag_a "mk";
  check_fragment "frag_b" tc.frag_b "kn";
  let ks f = of_dims "k" (f.elements @ f.lanes) in
  if ks tc.frag_a <> ks tc.frag_b then
    invalid_arg
      (Format.asprintf "frag_b: holds its k bits as %a, where frag_a holds %a"
         (pp_tuple pp_bit) (ks tc.frag_b) (pp_tuple pp_bit) (ks tc.frag_a))

let v ~dtype_in ~dtype_out ~frag_a ~frag_b ~frag_c =
  let tc = { dtype_in; dtype_out; frag_a; frag_b; frag_c } in
  check tc;
  tc

let equal (tc0 : t) tc1 = tc0 = tc1

let pp ppf tc =
  Format.fprintf ppf
    "TensorCore(dtype_in=%a, dtype_out=%a, frag_a=%a, frag_b=%a, frag_c=%a)"
    Dtype.pp tc.dtype_in Dtype.pp tc.dtype_out pp_fragment tc.frag_a pp_fragment
    tc.frag_b pp_fragment tc.frag_c

(* Products *)

let factor tc u =
  let widened =
    Ops.op u = Op.Cast
    && Dtype.is_float tc.dtype_in
    && Dtype.itemsize tc.dtype_in < 4
    && Dtype.equal (Ops.dtype u) Dtype.Float32
    && Dtype.equal tc.dtype_out Dtype.Float32
  in
  if Dtype.equal (Ops.dtype u) tc.dtype_in then Some u
  else if not widened then None
  else
    let x = Ops.nth u 0 in
    if Dtype.equal (Ops.dtype x) tc.dtype_in then Some x
    else if
      Dtype.is_int (Ops.dtype x)
      && Dtype.can_lossless_cast (Ops.dtype x) tc.dtype_in
    then Some (Ops.cast x tc.dtype_in)
    else None

let takes tc ~acc a b =
  Dtype.equal tc.dtype_out acc
  && Option.is_some (factor tc a)
  && Option.is_some (factor tc b)

(* Chaining *)

type operand = A | B
type chain = { k_bits : int list; same_lines : bool }

let chain x y operand =
  let f = match operand with A -> y.frag_a | B -> y.frag_b in
  (* The dimension of x's accumulator the operand keeps, and the one that
     becomes y's K. *)
  let kept, moved = match operand with A -> ('m', 'n') | B -> ('n', 'm') in
  let size d tc =
    List.length (List.filter (fun b -> dim b = d) (axis_coords tc))
  in
  let ks = Array.make (size moved x) (-1) in
  (* A lane bit of the accumulator is the operand's at the same place: a kept
     bit itself, a moved bit a K bit. *)
  let lane c o =
    match o with
    | K j when dim c = moved ->
        ks.(index c) <- j;
        true
    | _ -> dim c = kept && equal_bit c o
  in
  (* An element bit stays an element bit: a kept bit itself, a moved bit a K bit
     not yet taken, first those whose own index is free, then the rest, in the
     order of x's accumulator elements, each the least index left free. *)
  let free j = List.mem (K j) f.elements && not (Array.mem j ks) in
  let element c =
    if dim c = kept then List.mem c f.elements
    else
      match List.find_opt free (index c :: List.init (size 'k' y) Fun.id) with
      | Some j ->
          ks.(index c) <- j;
          true
      | None -> false
  in
  let fits =
    threads x = threads y
    && size kept x = size kept y
    && size moved x <= size 'k' y
  in
  if not (fits && List.for_all2 lane x.frag_c.lanes f.lanes) then None
  else
    let own c = dim c = moved && free (index c) in
    let first, rest = List.partition own x.frag_c.elements in
    if not (List.for_all element (first @ rest)) then None
    else
      let line c0 c1 =
        if dim c0 = kept || dim c1 = kept then equal_bit c0 c1 else true
      in
      let kept_elements tc =
        List.sort compare
          (List.filter (fun b -> dim b = kept) tc.frag_c.elements)
      in
      let same_lines =
        List.for_all2 line x.frag_c.lanes y.frag_c.lanes
        && kept_elements x = kept_elements y
      in
      Some { k_bits = Array.to_list ks; same_lines }

(* Dᵀ = Bᵀ Aᵀ + Cᵀ: B's fragment is the new A's and A's the new B's, each with
   its M and N bits exchanged, and C's is transposed. *)
let transpose tc =
  let swap_mn = function M i -> N i | N i -> M i | K i -> K i in
  let flip f =
    { lanes = List.map swap_mn f.lanes; elements = List.map swap_mn f.elements }
  in
  v ~dtype_in:tc.dtype_in ~dtype_out:tc.dtype_out ~frag_a:(flip tc.frag_b)
    ~frag_b:(flip tc.frag_a) ~frag_c:(flip tc.frag_c)

(* Targets *)

let rec log2 n = if n <= 1 then 0 else 1 + log2 (n / 2)
let ks n = List.init (log2 n) (fun i -> K i)

(* The two k bits from i are the lane's; the others the elements'. *)
let split_k k i =
  (List.take 2 (List.drop i k), List.take i k @ List.drop (i + 2) k)

(* The cores of these fragments, one per pair of types. *)
let cores ~frag_a ~frag_b ~frag_c =
  List.map (fun (dtype_in, dtype_out) ->
      v ~dtype_in ~dtype_out ~frag_a ~frag_b ~frag_c)

(* NVIDIA *)

(* mma.m16n8kK: a lane is a thread in its group (two k bits), then its group (m0
   to m2); the elements, least significant first, are the 2^g k bits packed in a
   32-bit register, m3 (A's row + 8), then the other k bits. *)
let mma k_size dtype_in dtype_out =
  let g = log2 (4 / Dtype.itemsize dtype_in) in
  let lane, elem = split_k (ks k_size) g in
  v ~dtype_in ~dtype_out
    ~frag_a:
      (frag
         (lane @ [ M 0; M 1; M 2 ])
         (List.take g elem @ (M 3 :: List.drop g elem)))
    ~frag_b:(frag (lane @ [ N 0; N 1; N 2 ]) elem)
    ~frag_c:(frag [ N 1; N 2; M 0; M 1; M 2 ] [ N 0; M 3 ])

let cuda_81616 =
  List.map
    (fun (di, dout) -> mma 16 di dout)
    Dtype.[ (Float16, Float32); (Bfloat16, Float32); (Float16, Float16) ]

let cuda_81632_f8 =
  List.map (fun di -> mma 32 di Float32) Dtype.[ Fp8e4m3; Fp8e5m2 ]

let cuda_8168_f16 =
  List.map (fun dout -> mma 8 Float16 dout) Dtype.[ Float32; Float16 ]

let cuda_8168_tf32 = [ mma 8 Float32 Float32 ]
let cuda_sm75 = cuda_8168_f16
let cuda_sm80 = cuda_81616 @ cuda_8168_f16 @ cuda_8168_tf32
let cuda_sm89 = cuda_sm80 @ cuda_81632_f8

let cuda arch =
  let n = String.length arch - 3 in
  let ver = if n < 0 then None else Setting.parse_int (String.sub arch 3 n) in
  match ver with
  | None -> invalid_arg (Printf.sprintf "%S has no compute capability" arch)
  | Some v when v >= 89 -> cuda_sm89
  | Some v when v >= 80 -> cuda_sm80
  | Some v when v >= 75 -> cuda_sm75
  | Some _ -> []

(* AMD *)

let amd_rdna3 =
  cores
    ~frag_a:(frag [ M 0; M 1; M 2; M 3; N 0 ] [ K 0; K 1; K 2; K 3 ])
    ~frag_b:(frag [ N 0; N 1; N 2; N 3; M 0 ] [ K 0; K 1; K 2; K 3 ])
    ~frag_c:(frag [ N 0; N 1; N 2; N 3; M 0 ] [ M 1; M 2; M 3 ])
    Dtype.
      [
        (Float16, Float32);
        (Float16, Float16);
        (Bfloat16, Float32);
        (Int8, Int32);
      ]

let amd_rdna4 =
  cores
    ~frag_a:(frag [ M 0; M 1; M 2; M 3; K 2 ] [ K 0; K 1; K 3 ])
    ~frag_b:(frag [ N 0; N 1; N 2; N 3; K 2 ] [ K 0; K 1; K 3 ])
    ~frag_c:(frag [ N 0; N 1; N 2; N 3; M 3 ] [ M 0; M 1; M 2 ])
    Dtype.
      [
        (Float16, Float32);
        (Float16, Float16);
        (Bfloat16, Float32);
        (Bfloat16, Bfloat16);
        (Fp8e4m3, Float32);
        (Fp8e5m2, Float32);
        (Int8, Int32);
      ]

(* 16x16xK: A[i,k] is element k mod K_L of lane i + 16 * (k / K_L), with K_L =
   K/4; the 8-bit floats' K = 128 is two halves of K = 64, k / 64 the high
   element. *)
let mfma k_size dtype_in dtype_out =
  let kl = log2 (min k_size 64 / 4) in
  let lane, elem = split_k (ks k_size) kl in
  v ~dtype_in ~dtype_out
    ~frag_a:(frag ([ M 0; M 1; M 2; M 3 ] @ lane) elem)
    ~frag_b:(frag ([ N 0; N 1; N 2; N 3 ] @ lane) elem)
    ~frag_c:(frag [ N 0; N 1; N 2; N 3; M 2; M 3 ] [ M 0; M 1 ])

let amd_cdna_161616 =
  List.map (fun di -> mfma 16 di Float32) Dtype.[ Float16; Bfloat16 ]

let amd_cdna_161632 =
  List.map
    (fun di -> mfma 32 di Float32)
    Dtype.[ Fp8e5m2; Fp8e4m3; Float16; Bfloat16 ]

let amd_cdna_1616128 =
  List.map (fun di -> mfma 128 di Float32) Dtype.[ Fp8e5m2; Fp8e4m3 ]

let amd_cdna3_161632 =
  List.map (fun di -> mfma 32 di Float32) Dtype.[ Fp8e5m2fnuz; Fp8e4m3fnuz ]

let amd_cdna3 = amd_cdna3_161632 @ amd_cdna_161616
let amd_cdna4 = amd_cdna_1616128 @ amd_cdna_161632 @ amd_cdna_161616

let amd = function
  | "gfx942" -> amd_cdna3
  | "gfx950" -> amd_cdna4
  | "gfx1200" | "gfx1201" -> amd_rdna4
  | _ -> amd_rdna3

(* A product of 8-bit floats into floats takes each operand's 8 lanes as the
   words of [word]. *)
let pm_wmma_fp8 word =
  let open Ops in
  Pattern_matcher.v (fun () ->
      [
        Pattern_matcher.rule
          (Upat.op ~dtype:[ Dtype.Float32 ] ~name:"x" Op.Wmma) (fun m ->
            match src (m "x") with
            | [ a; b; acc ]
              when Dtype.mem (Ops.dtype a) Dtype.fp8s && Shape.max_numel a = 8
              ->
                let words u = bitcast u word in
                Some (replace (m "x") ~src:[ words a; words b; acc ])
            | _ -> None);
      ])

(* Apple Metal *)

let metal =
  cores
    ~frag_a:(frag [ K 1; M 0; M 1; K 2; M 2 ] [ K 0 ])
    ~frag_b:(frag [ N 1; K 0; K 1; N 2; K 2 ] [ N 0 ])
    ~frag_c:(frag [ N 1; M 0; M 1; N 2; M 2 ] [ N 0 ])
    Dtype.
      [
        (Float32, Float32);
        (Float16, Float32);
        (Float16, Float16);
        (Bfloat16, Float32);
        (Bfloat16, Bfloat16);
      ]
