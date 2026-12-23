(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf

(* Instructions *)

type kind =
  | Vd of int
  | Vsum of int (* The sum that a product of matrices is added to, and is. *)
  | V of int
  | Sd of int
  | S of int
  | Maskd
  | Mask
  | Src of int
  | Negated of int
  | Ssrc of int
  | Base
  | Literal of int
  | High_half
  | Displacement
  | Offset of { signed : bool; after : string }
  | Factor of int
  | Signed_factors
  | Count
  | Waited
  | Target

type time =
  | Scalar
  | Vector
  | Product
  | Scalar_load
  | Load
  | Store
  | Shared
  | Barrier
  | Jump
  | Wait
  | Control

type row = (kind, time) Word.row
type arg = Register of int | Immediate of int | Real of float | Label of int
type line = (kind Word.operand, time Word.code, arg) Listing.line
type settled = Settled of line list

(* The registers by the number that a source names them by. *)
let vcc = 106
let ttmp n = 108 + n
let null = 124
let m0 = 125
let exec = 126
let vector n = 256 + n
let is_vector n = n >= vector 0

(* Registers *)

let units n count = if n = null then [] else List.init count (fun i -> n + i)

(* What [args] read and write by [row], each register with the kind of its
   operand. *)
let registers (row : row) args =
  let add (reads, writes) { Word.kind; _ } arg =
    let named count n = List.map (fun n -> (n, kind)) (units n count) in
    match (kind, arg) with
    (* The sum is an operand of its own too. *)
    | Vsum count, Register n -> (reads, named count n @ writes)
    | (Vd count | Sd count), Register n -> (reads, named count n @ writes)
    | Maskd, Register n -> (reads, named 1 n @ writes)
    | ( ( V count
        | S count
        | Src count
        | Negated count
        | Ssrc count
        | Factor count ),
        Register n ) ->
        (named count n @ reads, writes)
    | Base, Register n -> (named 2 n @ reads, writes)
    | Mask, Register n -> (named 1 n @ reads, writes)
    | _ -> (reads, writes)
  in
  fold_args add ([], []) row args

(* A scalar that a vector line has read, or whose neighbour it has, is not safe
   to read once it is written again: the processor does not watch it. It watches
   the mask and [scc]. *)
let is_unwatched n = n < null
let is_computed = function Vector | Product -> true | _ -> false

let read_by_vectors lines =
  let read = Hashtbl.create 64 in
  let add = function
    | Ins ((row : row), args) when is_computed row.code.time ->
        let add (n, _) = Hashtbl.replace read (n / 2) () in
        List.iter add (fst (registers row args))
    | _ -> ()
  in
  List.iter add lines;
  fun n -> is_unwatched n && Hashtbl.mem read (n / 2)

let vectors lines =
  let highest most = function
    | Ins ((row : row), args) ->
        let reads, writes = registers row args in
        let add most (n, _) = max most (n - vector 0 + 1) in
        List.fold_left add most (reads @ writes)
    | Mark _ | Align _ | Data _ -> most
  in
  List.fold_left highest 0 lines

(* Encoding *)

(* What a source names in place of a register: the integers from -16 to 64, and
   some floats, of the operand's type. *)
let first_integer = 128
let least_integer = -16
let most_integer = 64

let floats =
  [
    (0.5, 240);
    (-0.5, 241);
    (1., 242);
    (-1., 243);
    (2., 244);
    (-2., 245);
    (4., 246);
    (-4., 247);
  ]

let integer n =
  if n >= 0 then first_integer + n else first_integer + most_integer - n

(* That a literal follows. *)
let literal = 255

(* Scalars past those that values take, as the first and the last: what the
   system sets before a kernel starts, zero, and zero with [m0] and the mask. *)
let set_before = (ttmp 0, null - 1)
let zero = (null, null)
let zero_to_exec = (null, exec + 1)

(* The bits of an argument. [distance l] is that of the label [l] from the next
   instruction, in bytes. *)
let to_bits row ~distance ({ Word.kind; _ } as operand) arg =
  let refuse fmt = Printf.ksprintf (refuse row) fmt in
  (* Vectors start anywhere, and scalars at a multiple of as many, up to 4. *)
  let vectors count n =
    if n < vector 0 || n + count > vector 256 then
      refuse "%d does not start its vector registers" n;
    if Word.width operand = 8 then n - vector 0 else n
  in
  let scalars ?(others = []) count n =
    let values = (0, if count > 2 then vcc - 1 else vcc + 1) in
    let holds (first, last) = first <= n && n + count - 1 <= last in
    if n mod min count 4 <> 0 || not (List.exists holds (values :: others)) then
      refuse "%d does not start its scalar registers" n;
    n
  in
  let source count = function
    | Register n when is_vector n -> vectors count n
    | Register n -> scalars count n ~others:[ set_before; zero_to_exec ]
    | Immediate n ->
        if n < least_integer || n > most_integer then
          refuse "%d is no constant of a source" n;
        integer n
    | Real v -> (
        match List.assoc_opt v floats with
        | Some bits -> bits
        | None -> refuse "%h is no constant of a source" v)
    | Label _ -> refuse_kind row
  in
  match (kind, arg) with
  | (Vd count | Vsum count | V count | Factor count), Register n ->
      vectors count n
  | Sd count, Register n ->
      let is_scalar = row.Listing.code.Word.time = Scalar in
      scalars count n ~others:(if is_scalar then [ zero_to_exec ] else [])
  | S count, Register n -> scalars count n
  | (Maskd | Mask), Register n when n <> vcc + 1 -> scalars 1 n ~others:[ zero ]
  | Base, Register n -> scalars 2 n ~others:[ set_before ] / 2
  | Ssrc _, Register n when is_vector n -> refuse_kind row
  | (Src count | Negated count | Ssrc count), _ -> source count arg
  | Literal 32, Immediate n when n < 0 -> Word.signed row operand n
  (* An assembler reads these as integers of 64 bits. *)
  | High_half, Immediate n when 0 < n && n <= most_integer ->
      refuse "%d is no half of an ordinary float64" n
  | Offset { signed = true; _ }, Immediate n -> Word.signed row operand n
  | ( ( Literal _ | High_half | Displacement | Offset _ | Signed_factors | Count
      | Waited ),
      Immediate n ) ->
      n
  | Target, Label l -> Word.signed row operand (distance l asr 2)
  | _ -> refuse_kind row

(* A vector line reads at most two of the scalars and the literal, and a product
   of matrices writes where it reads nothing but the sum it adds to. *)
let check (row : row) args =
  let time = row.code.time in
  let add taken { Word.kind; _ } arg =
    match (kind, arg) with
    | (Src n | Negated n | Ssrc n), Register r when not (is_vector r || r = null)
      ->
        (r, n) :: taken
    | Mask, Register r when r <> null -> (r, 1) :: taken
    | (Literal _ | High_half), _ -> (literal, 1) :: taken
    | _ -> taken
  in
  let taken = List.sort_uniq compare (fold_args add [] row args) in
  if is_computed time && List.length taken > 2 then
    refuse row "it reads more than two scalars and literals";
  match args with
  | d :: _ :: _ :: sum :: _ when time = Product ->
      let reads, writes = registers row args in
      let may_share = function Factor _ -> false | _ -> d = sum in
      let is_over (n, _) (n', kind) = n = n' && not (may_share kind) in
      if List.exists (fun w -> List.exists (is_over w) reads) writes then
        refuse row "it writes over what it reads"
  | _ -> ()

let assemble (Settled lines) =
  let add code ~distance (row : row) args =
    check row args;
    let distance l = distance l - row.code.bytes in
    Buffer.add_bytes code (Word.write row (to_bits row ~distance) args)
  in
  Listing.assemble ~size:(fun (row : row) -> row.code.bytes) add lines

(* Reading *)

(* The argument that [bits] are, for an instruction that ends at [next]. *)
let of_bits ~next ({ Word.kind; _ } as operand) bits =
  let source v =
    if v <= exec + 1 || is_vector v then Some (Register v)
    else if v <= integer most_integer then Some (Immediate (v - first_integer))
    else if v <= integer least_integer then
      Some (Immediate (integer most_integer - v))
    else
      let is_bits (_, bits) = bits = v in
      Option.map (fun (v, _) -> Real v) (List.find_opt is_bits floats)
  in
  match kind with
  | (Vd _ | Vsum _ | V _ | Factor _) when Word.width operand = 8 ->
      Some (Register (vector bits))
  | Vd _ | Vsum _ | V _ | Factor _ ->
      if is_vector bits then Some (Register bits) else None
  | Sd _ | S _ | Maskd | Mask -> Some (Register bits)
  | Base -> Some (Register (2 * bits))
  | Src _ | Negated _ | Ssrc _ -> source bits
  | Offset { signed = true; _ } ->
      Some (Immediate (Word.of_signed operand bits))
  | Literal _ | High_half | Displacement | Offset _ | Signed_factors | Count
  | Waited ->
      Some (Immediate bits)
  | Target -> Some (Label (next + (4 * Word.of_signed operand bits)))

let reader rows =
  (* A literal's row is longer than the one that takes no literal. *)
  let longer (a : row) (b : row) = Int.compare b.code.bytes a.code.bytes in
  let read = Word.reader (List.stable_sort longer rows) in
  fun code at ->
    match read code at with
    | None -> None
    | Some (row, bits) ->
        let next = at + row.code.bytes in
        let args = List.map2 (of_bits ~next) row.operands bits in
        if List.mem None args then None
        else Some (row, List.filter_map Fun.id args)

(* Printing *)

let scalar_name count n =
  let run name n =
    if count = 1 then strf "%s%d" name n
    else strf "%s[%d:%d]" name n (n + count - 1)
  in
  let half name n = if count = 2 then name else name ^ [| "_lo"; "_hi" |].(n) in
  if n = null then "null"
  else if n = m0 then "m0"
  else if n < vcc then run "s" n
  else if n < ttmp 0 then half "vcc" (n - vcc)
  else if n < null then run "ttmp" (n - ttmp 0)
  else half "exec" (n - exec)

let register_name count n =
  if not (is_vector n) then scalar_name count n
  else if count = 1 then strf "v%d" (n - vector 0)
  else strf "v[%d:%d]" (n - vector 0) (n - vector 0 + count - 1)

let add_arg b row { Word.kind; _ } arg =
  let add fmt = Printf.bprintf b fmt in
  let add_source count = function
    | Register n -> add "%s" (register_name count n)
    | Immediate n -> add "%d" n
    | Real v -> add "%.1f" v
    | Label _ -> refuse_kind row
  in
  match (kind, arg) with
  | ( (Vd count | Vsum count | V count | Factor count | Sd count | S count),
      Register n ) ->
      add_source count (Register n)
  | (Maskd | Mask), Register _ -> add_source 1 arg
  | Base, Register _ -> add_source 2 arg
  | (Src count | Ssrc count), _ -> add_source count arg
  | Negated count, Register _ ->
      add "-";
      add_source count arg
  | Negated count, _ ->
      (* The negation of a constant, where "-1" is a constant of its own. *)
      add "neg(";
      add_source count arg;
      add ")"
  | (Literal _ | High_half | Waited), Immediate n ->
      add "%#x" (n land 0xffff_ffff)
  | (Displacement | Count), Immediate n -> add "%d" n
  | Offset { after; _ }, Immediate n -> add "%soffset:%d" after n
  | Signed_factors, Immediate n -> add "neg_lo:[%d,%d,0]" (n land 1) (n lsr 1)
  | Target, Label l -> add "%s" (label_name l)
  | _ -> refuse_kind row

let print lines = Listing.print add_arg lines

(* Rows *)

let kind_name { Word.kind; _ } =
  let sized name count =
    if count = 1 then name else strf "%s%d" name (32 * count)
  in
  match kind with
  | Vd n | Vsum n | V n | Factor n -> sized "v" n
  | Sd n | S n -> sized "s" n
  | Maskd | Mask -> "mask"
  | Src n -> sized "src" n
  | Negated n -> sized "-src" n
  | Ssrc n -> sized "ssrc" n
  | Base -> "s64"
  | Literal _ | High_half -> "literal"
  | Displacement | Offset _ -> "offset"
  | Signed_factors -> "signs"
  | Count -> "count"
  | Waited -> "results"
  | Target -> "label"

module type S = sig
  val rows : row list
  val settle : line list -> settled
  val renderer : Helpers.Target.t -> Renderer.t
end

(* The rows are made when a kernel first asks for them, as arm64's are. *)
module Make () : S = struct
  let bit n = (n, 1, 1)
  let field at n v = (at, n, v)
  let operand kind place = { Word.kind; places = [ place ] }

  let row ?writes ?results mnemonic time bytes fixed operands =
    Listing.row ?writes ?results ~kind:kind_name mnemonic operands
      { Word.bytes; fixed; time }

  (* Instructions that compute

     A format has a word of [bytes], and the place of its [i]th source at
     [source i]. A source that is a literal says so there and follows the
     word. *)

  type format = {
    time : time;
    bytes : int;
    source : int -> int * int;
    fixed : int -> (int * int * int) list; (* By the opcode. *)
  }

  let is_literal = function Literal _ | High_half -> true | _ -> false

  let compute ?writes format mnemonic opcode results sources =
    let operand_at i kind =
      let after = 8 * format.bytes in
      match kind with
      | Literal bits -> operand kind (after, bits)
      | High_half -> operand kind (after, 32)
      | _ -> operand kind (format.source i)
    in
    let named i kind =
      let at, n = format.source i in
      if is_literal kind then [ field at n literal ]
      else match kind with Negated _ -> [ bit (61 + i) ] | _ -> []
    in
    let bytes =
      if List.exists is_literal sources then format.bytes + 4 else format.bytes
    in
    row ?writes ~results:(List.length results) mnemonic format.time bytes
      (format.fixed opcode @ List.concat (List.mapi named sources))
      (results @ List.mapi operand_at sources)

  (* An instruction by the source that is a [literal], one of [at], or [None] if
     none is. *)
  let or_literal ?(literal = Literal 32) at sources row =
    family (None :: List.map Option.some at) (fun place ->
        let source i kind = if place = Some i then literal else kind in
        row (List.mapi source sources))

  (* Scalars *)

  let scalar_format fixed =
    { time = Scalar; bytes = 4; source = (fun i -> (8 * i, 8)); fixed }

  let sop1 = scalar_format (fun n -> [ field 23 9 0x17d; field 8 8 n ])
  let sop2 = scalar_format (fun n -> [ field 30 2 2; field 23 7 n ])
  let sopc = scalar_format (fun n -> [ field 23 9 0x17e; field 16 7 n ])
  let sd count = [ operand (Sd count) (16, 7) ]

  let s_mov_b32 =
    or_literal [ 0 ] [ Ssrc 1 ] (compute sop1 "s_mov_b32" 0x00 (sd 1))

  let narrow mnemonic opcode =
    or_literal [ 1 ] [ Ssrc 1; Ssrc 1 ] (compute sop2 mnemonic opcode (sd 1))

  let wide ?(second = 2) mnemonic opcode =
    compute sop2 mnemonic opcode (sd 2) [ Ssrc 2; Ssrc second ]

  (* [d, a, b] is [a] where [scc] holds and [b] elsewhere. *)
  let s_cselect_b32 = narrow "s_cselect_b32" 0x30
  let s_cselect_b64 = wide "s_cselect_b64" 0x31

  (* They write over [scc], as the sums, shifts and bitwise lines below do. *)
  let s_min_i32 = narrow "s_min_i32" 0x12
  let s_min_u32 = narrow "s_min_u32" 0x13
  let s_max_i32 = narrow "s_max_i32" 0x14
  let s_max_u32 = narrow "s_max_u32" 0x15

  (* [scc] is the carry of a sum, and whether the others but the products are
     not zero. [s_bfe] takes the first bit in the low half of its second source
     and the count from bit 16. *)
  let s_add_co_u32 = narrow "s_add_co_u32" 0x00
  let s_sub_co_u32 = narrow "s_sub_co_u32" 0x01
  let s_lshl_b32 = narrow "s_lshl_b32" 0x08
  let s_lshr_b32 = narrow "s_lshr_b32" 0x0a
  let s_ashr_i32 = narrow "s_ashr_i32" 0x0c
  let s_and_b32 = narrow "s_and_b32" 0x16
  let s_or_b32 = narrow "s_or_b32" 0x18
  let s_xor_b32 = narrow "s_xor_b32" 0x1a
  let s_and_not1_b32 = narrow "s_and_not1_b32" 0x22
  let s_bfe_u32 = narrow "s_bfe_u32" 0x26
  let s_bfe_i32 = narrow "s_bfe_i32" 0x27
  let s_mul_i32 = narrow "s_mul_i32" 0x2c
  let s_lshl_b64 = wide ~second:1 "s_lshl_b64" 0x09
  let s_lshr_b64 = wide ~second:1 "s_lshr_b64" 0x0b
  let s_ashr_i64 = wide ~second:1 "s_ashr_i64" 0x0d
  let s_and_b64 = wide "s_and_b64" 0x17
  let s_or_b64 = wide "s_or_b64" 0x19
  let s_xor_b64 = wide "s_xor_b64" 0x1b
  let s_add_nc_u64 = wide "s_add_nc_u64" 0x53
  let s_sub_nc_u64 = wide "s_sub_nc_u64" 0x54
  let s_mul_u64 = wide "s_mul_u64" 0x55

  let s_compare mnemonic opcode =
    or_literal [ 1 ] [ Ssrc 1; Ssrc 1 ] (compute sopc mnemonic opcode [])

  let s_compare_wide mnemonic opcode =
    compute sopc mnemonic opcode [] [ Ssrc 2; Ssrc 2 ]

  let s_cmp_lt_i32 = s_compare "s_cmp_lt_i32" 0x04
  let s_cmp_eq_u32 = s_compare "s_cmp_eq_u32" 0x06
  let s_cmp_lg_u32 = s_compare "s_cmp_lg_u32" 0x07
  let s_cmp_lt_u32 = s_compare "s_cmp_lt_u32" 0x0a
  let s_cmp_eq_u64 = s_compare_wide "s_cmp_eq_u64" 0x10
  let s_cmp_lg_u64 = s_compare_wide "s_cmp_lg_u64" 0x11

  (* [d, a] keeps the mask in [d] and leaves in it the threads of [a]. *)
  let s_and_saveexec_b32 =
    compute sop1 "s_and_saveexec_b32" 0x20 (sd 1) [ Ssrc 1 ]

  (* Vectors

     The short words name a scalar, a constant or a literal as their first
     source alone. The long ones do as any, and negate a float. They are also
     the ones whose 16-bit operands are the low halves of any register. *)

  let vector_format bytes source fixed = { time = Vector; bytes; source; fixed }

  let vop1 =
    vector_format 4
      (fun _ -> (0, 9))
      (fun n -> [ field 25 7 0x3f; field 9 8 n ])

  let vop2 =
    vector_format 4
      (fun i -> if i = 0 then (0, 9) else (9, 8))
      (fun n -> [ field 25 6 n ])

  let vop3 =
    vector_format 8
      (fun i -> (32 + (9 * i), 9))
      (fun n -> [ field 26 6 0x35; field 16 10 n ])

  (* Every source of 16-bit floats has the first of a pair in its low half and
     the second in its high one. *)
  let vop3p =
    let halves = [ bit 14; bit 59; bit 60 ] in
    { vop3 with fixed = (fun n -> field 24 8 0xcc :: field 16 7 n :: halves) }

  let vd count = [ operand (Vd count) (17, 8) ]
  let vd3 count = [ operand (Vd count) (0, 8) ]

  (* The scalar that a long word writes beside its vector, or instead of it. *)
  let carry = operand Maskd (8, 7)
  let mask = operand Maskd (0, 7)
  let nop = row "v_nop" Vector 4 [ field 25 7 0x3f ] []

  let v_mov_b32 =
    or_literal [ 0 ] [ Src 1 ] (compute vop1 "v_mov_b32_e32" 0x01 (vd 1))

  (* [d, a, b, m] is [b] in the threads of the mask [m], and [a] in others. *)
  let v_cndmask_b32 =
    or_literal [ 0; 1 ] [ Src 1; Src 1; Mask ]
      (compute vop3 "v_cndmask_b32_e64" 0x101 (vd3 1))

  let v_readfirstlane_b32 =
    compute vop1 "v_readfirstlane_b32" 0x02 [ operand (Sd 1) (17, 7) ] [ V 1 ]

  (* Of one source, by the registers written, then those read. *)
  let unary ?(into = 1) ?(from = 1) mnemonic opcode =
    compute vop1 (mnemonic ^ "_e32") opcode (vd into) [ Src from ]

  (* Of 16 bits. *)
  let unary_half mnemonic opcode =
    compute vop3 (mnemonic ^ "_e64") (0x180 + opcode) (vd3 1) [ Src 1 ]

  let v_cvt_f32_i32 = unary "v_cvt_f32_i32" 0x05
  let v_cvt_f32_u32 = unary "v_cvt_f32_u32" 0x06
  let v_cvt_u32_f32 = unary "v_cvt_u32_f32" 0x07
  let v_cvt_i32_f32 = unary "v_cvt_i32_f32" 0x08
  let v_cvt_i32_f64 = unary "v_cvt_i32_f64" 0x03 ~from:2
  let v_cvt_f64_i32 = unary "v_cvt_f64_i32" 0x04 ~into:2
  let v_cvt_u32_f64 = unary "v_cvt_u32_f64" 0x15 ~from:2
  let v_cvt_f64_u32 = unary "v_cvt_f64_u32" 0x16 ~into:2
  let v_cvt_f32_f64 = unary "v_cvt_f32_f64" 0x0f ~from:2
  let v_cvt_f64_f32 = unary "v_cvt_f64_f32" 0x10 ~into:2
  let v_cvt_f32_fp8 = unary "v_cvt_f32_fp8" 0x6c
  let v_cvt_f32_bf8 = unary "v_cvt_f32_bf8" 0x6d
  let v_trunc_f32 = unary "v_trunc_f32" 0x21
  let v_trunc_f64 = unary "v_trunc_f64" 0x17 ~into:2 ~from:2
  let v_floor_f64 = unary "v_floor_f64" 0x1a ~into:2 ~from:2
  let v_cvt_f16_f32 = unary_half "v_cvt_f16_f32" 0x0a
  let v_cvt_f32_f16 = unary_half "v_cvt_f32_f16" 0x0b
  let v_trunc_f16 = unary_half "v_trunc_f16" 0x5d

  (* Estimates of a reciprocal and of a square root's. Those of a float32 take a
     subnormal for zero, whatever the kernel's float mode. *)
  let v_rcp_f32 = unary "v_rcp_f32" 0x2a
  let v_rsq_f32 = unary "v_rsq_f32" 0x2e
  let v_rcp_f64 = unary "v_rcp_f64" 0x2f ~into:2 ~from:2
  let v_rsq_f64 = unary "v_rsq_f64" 0x31 ~into:2 ~from:2

  (* Of two sources. The long form takes a scalar for the second too, and the
     short one a literal for the first. *)
  type binary = { long : row; short : (int option * row) list }

  let binary ?(count = 1) ?literal mnemonic opcode =
    {
      long =
        compute vop3 (mnemonic ^ "_e64") (0x100 + opcode) (vd3 count)
          [ Src count; Src count ];
      short =
        or_literal ?literal [ 0 ] [ Src count; V count ]
          (compute vop2 (mnemonic ^ "_e32") opcode (vd count));
    }

  let v_min_i32 = binary "v_min_i32" 0x11
  let v_max_i32 = binary "v_max_i32" 0x12
  let v_min_u32 = binary "v_min_u32" 0x13
  let v_max_u32 = binary "v_max_u32" 0x14
  let v_lshlrev_b32 = binary "v_lshlrev_b32" 0x18
  let v_lshrrev_b32 = binary "v_lshrrev_b32" 0x19
  let v_ashrrev_i32 = binary "v_ashrrev_i32" 0x1a
  let v_and_b32 = binary "v_and_b32" 0x1b
  let v_or_b32 = binary "v_or_b32" 0x1c
  let v_xor_b32 = binary "v_xor_b32" 0x1d
  let v_add_nc_u32 = binary "v_add_nc_u32" 0x25
  let v_sub_nc_u32 = binary "v_sub_nc_u32" 0x26

  let two mnemonic opcode =
    or_literal [ 1 ] [ Src 1; Src 1 ] (compute vop3 mnemonic opcode (vd3 1))

  let three mnemonic opcode =
    or_literal [ 1; 2 ] [ Src 1; Src 1; Src 1 ]
      (compute vop3 mnemonic opcode (vd3 1))

  let v_mul_lo_u32 = two "v_mul_lo_u32" 0x32c
  let v_mad_u32_u24 = three "v_mad_u32_u24" 0x20b
  let v_bfe_u32 = three "v_bfe_u32" 0x210
  let v_bfe_i32 = three "v_bfe_i32" 0x211
  let v_add3_u32 = three "v_add3_u32" 0x255

  (* [d, a, n, b]: [d = (a << n) + b]. *)
  let v_lshl_add_u32 = three "v_lshl_add_u32" 0x246

  (* [d, a, b, bytes]: each byte of [bytes] names one of [d]'s, 0 to 3 being
     [b]'s, 4 to 7 [a]'s, and 12 a zero. *)
  let v_perm_b32 =
    or_literal [ 2 ] [ Src 1; Src 1; Src 1 ]
      (compute vop3 "v_perm_b32" 0x244 (vd3 1))

  (* [d, m, a, b]: [m] is the mask of the threads whose result carries. With a
     mask as third source, the carry of its threads is added; the last two take
     64 bits as third, and add the product of [a] and [b] to them. *)
  let carrying ?(count = 1) ?(third = []) mnemonic opcode =
    or_literal [ 1 ]
      ([ Src 1; Src 1 ] @ third)
      (compute vop3 mnemonic opcode (vd3 count @ [ carry ]))

  let v_add_co_u32 = carrying "v_add_co_u32" 0x300
  let v_sub_co_u32 = carrying "v_sub_co_u32" 0x301
  let v_add_co_ci_u32 = carrying "v_add_co_ci_u32_e64" 0x120 ~third:[ Mask ]
  let v_sub_co_ci_u32 = carrying "v_sub_co_ci_u32_e64" 0x121 ~third:[ Mask ]

  let v_mad_co_u64_u32 =
    carrying "v_mad_co_u64_u32" 0x2fe ~count:2 ~third:[ Src 2 ]

  let v_mad_co_i64_i32 =
    carrying "v_mad_co_i64_i32" 0x2ff ~count:2 ~third:[ Src 2 ]

  (* [d, n, a] is [a] shifted by [n]. Of a scalar and a vector, [a] is the
     vector: these read one scalar at most. *)
  let wide_shift mnemonic opcode =
    compute vop3 mnemonic opcode (vd3 2) [ Src 1; V 2 ]

  let v_lshlrev_b64 = wide_shift "v_lshlrev_b64_e64" 0x11f
  let v_lshrrev_b64 = wide_shift "v_lshrrev_b64" 0x33d
  let v_ashrrev_i64 = wide_shift "v_ashrrev_i64" 0x33e

  (* Floats *)

  let v_add_f32 = binary "v_add_f32" 0x03
  let v_sub_f32 = binary "v_sub_f32" 0x04
  let v_mul_f32 = binary "v_mul_f32" 0x08
  let binary_f64 = binary ~count:2 ~literal:High_half
  let v_add_f64 = binary_f64 "v_add_f64" 0x02
  let v_mul_f64 = binary_f64 "v_mul_f64" 0x06

  let half mnemonic opcode =
    or_literal ~literal:(Literal 16) [ 1 ] [ Src 1; Src 1 ]
      (compute vop3 mnemonic opcode (vd3 1))

  let v_add_f16 = half "v_add_f16_e64" 0x132
  let v_sub_f16 = half "v_sub_f16_e64" 0x133
  let v_mul_f16 = half "v_mul_f16_e64" 0x135

  (* [d, a, b, c]: [d = a * b + c], by whether it takes the opposite of the
     product and of [c]. A literal is never negated. *)
  let fma ?literal ?(count = 1) mnemonic opcode =
    let source negated = if negated then Negated count else Src count in
    family
      [ (false, false); (true, false); (false, true); (true, true) ]
      (fun (product, addend) ->
        let at = if addend then [ 1 ] else [ 1; 2 ] in
        or_literal ?literal at
          [ source product; Src count; source addend ]
          (compute vop3 mnemonic opcode (vd3 count)))

  let v_fma_f16 = fma ~literal:(Literal 16) "v_fma_f16" 0x248
  let v_fma_f32 = fma "v_fma_f32" 0x213
  let v_fma_f64 = fma ~literal:High_half ~count:2 "v_fma_f64" 0x214
  let fused_f64 = List.assoc (false, false) v_fma_f64

  (* [m, a, b]: [m] is the mask of the threads where it holds, with zeros for
     those that do not run, by the outcomes it holds for
     ({!Selection.comparison}): a comparison that a kernel writes, or its
     opposite. *)
  let compares name opcode comparisons row =
    family (List.map fst comparisons) (fun holds ->
        let how = List.assoc holds comparisons in
        let mnemonic = strf "v_cmp_%s_%s_e64" how name in
        row (compute vop3 mnemonic (opcode + holds) [ mask ]))

  let float_compares ~literal count name opcode =
    compares name opcode
      Selection.
        [
          (less, "lt");
          (equal, "eq");
          (less + equal, "le");
          (greater + unordered, "nle");
          (less + greater + unordered, "neq");
          (equal + greater + unordered, "nlt");
        ]
      (or_literal ~literal [ 1 ] [ Src count; Src count ])

  let int_compares name opcode row =
    let differ = Selection.(less + greater)
    and at_least = Selection.(equal + greater) in
    compares name opcode
      Selection.
        [ (less, "lt"); (equal, "eq"); (differ, "ne"); (at_least, "ge") ]
      row

  let v_cmp_f16 = float_compares ~literal:(Literal 16) 1 "f16" 0x00
  let v_cmp_f32 = float_compares ~literal:(Literal 32) 1 "f32" 0x10
  let v_cmp_f64 = float_compares ~literal:High_half 2 "f64" 0x20
  let v_cmp_i32 = int_compares "i32" 0x40 (or_literal [ 1 ] [ Src 1; Src 1 ])
  let v_cmp_u32 = int_compares "u32" 0x48 (or_literal [ 1 ] [ Src 1; Src 1 ])
  let v_cmp_i64 = int_compares "i64" 0x50 (or_literal [] [ Src 2; Src 2 ])
  let v_cmp_u64 = int_compares "u64" 0x58 (or_literal [] [ Src 2; Src 2 ])

  (* The bits of the factors of 8 bits say which are signed. *)
  let signed_factors =
    { Word.kind = Signed_factors; places = [ (61, 1); (62, 1) ] }

  let with_signs (row : row) =
    { row with operands = row.operands @ [ signed_factors ] }

  (* [sum, a, b, sum] adds to [sum] the product of the matrices [a] and [b], 16
     by 16. *)
  let product sum factor opcode ~sums ~factors =
    compute ~writes:Over_first_alone
      { vop3p with time = Product }
      (strf "v_wmma_%s_16x16x16_%s" sum factor)
      opcode
      [ operand (Vsum sums) (0, 8) ]
      [ Factor factors; Factor factors; V sums ]

  (* As instructions they take the sum first, which they are written over: the
     processor allows it, and the register of a factor for nothing else. *)
  let v_wmma_f32_f16 = product "f32" "f16" 0x40 ~sums:8 ~factors:4
  let v_wmma_f32_bf16 = product "f32" "bf16" 0x41 ~sums:8 ~factors:4
  let v_wmma_f16_f16 = product "f16" "f16" 0x42 ~sums:4 ~factors:4
  let v_wmma_bf16_bf16 = product "bf16" "bf16" 0x43 ~sums:4 ~factors:4
  let v_wmma_i32_iu8 = with_signs (product "i32" "iu8" 0x44 ~sums:8 ~factors:2)
  let v_wmma_f32_fp8 = product "f32" "fp8_fp8" 0x46 ~sums:8 ~factors:2
  let v_wmma_f32_bf8 = product "f32" "bf8_bf8" 0x49 ~sums:8 ~factors:2

  (* Memory *)

  type width = U8 | I8 | U16 | I16 | B32 | B64 | B128

  let widths = [ U8; I8; U16; I16; B32; B64; B128 ]

  (* Its name, its registers, and the opcodes of its loads: from global memory
     or the frame, from shared memory, and to scalars. *)
  let loaded = function
    | U8 -> ("u8", 1, 0x10, 0x3a, 0x09)
    | I8 -> ("i8", 1, 0x11, 0x39, 0x08)
    | U16 -> ("u16", 1, 0x12, 0x3c, 0x0b)
    | I16 -> ("i16", 1, 0x13, 0x3b, 0x0a)
    | B32 -> ("b32", 1, 0x14, 0x36, 0x00)
    | B64 -> ("b64", 2, 0x15, 0x76, 0x01)
    | B128 -> ("b128", 4, 0x17, 0xff, 0x02)

  (* The same of its stores, which take 8 and 16 bits from the low ones of a
     register. *)
  let stored = function
    | U8 | I8 -> ("b8", 1, 0x18, 0x1e)
    | U16 | I16 -> ("b16", 1, 0x19, 0x1f)
    | B32 -> ("b32", 1, 0x1a, 0x0d)
    | B64 -> ("b64", 2, 0x1b, 0x4d)
    | B128 -> ("b128", 4, 0x1d, 0xdf)

  let stored_widths = [ U8; U16; B32; B64; B128 ]

  (* [d, base, offset]. The sign of an offset, at 55, would give an address that
     is not defined. *)
  let scalar_load name count opcode =
    row ("s_load_" ^ name) Scalar_load 8
      [ field 26 6 0x3d; field 13 6 opcode; field 57 7 null ]
      [
        operand (Sd count) (6, 7);
        operand Base (0, 6);
        operand Displacement (32, 23);
      ]

  let s_load =
    family widths (fun w ->
        let name, count, _, _, opcode = loaded w in
        scalar_load name count opcode)

  (* The address of global memory is a vector of 64 bits, or one of 32 added to
     a scalar one of 64. That of the frame is a vector of 32, or the offset
     alone, which is then not negative. *)
  type address = Wide | Based | Frame_at | Frame

  (* [load data] is [d, vector, scalar, offset] and [store data] is [vector,
     data, scalar, offset], less what the address does not have. The text says
     [off] for those: after the mnemonic, or before the offset. *)
  let access time mnemonic opcode address data =
    let space =
      match address with Wide | Based -> 2 | Frame_at | Frame -> 1
    in
    let vector =
      match address with
      | Wide -> Some (operand (V 2) (64, 8))
      | Based | Frame_at -> Some (operand (V 1) (64, 8))
      | Frame -> None
    in
    let scalar =
      if address = Based then Some (operand (S 2) (0, 7)) else None
    in
    let first, second =
      if time = Load then (Some data, vector) else (vector, Some data)
    in
    let off operand text = if operand = None then text else "" in
    let after = off second "off, " ^ off scalar "off, " in
    let signed = address <> Frame in
    row
      (mnemonic ^ off first " off,")
      time 12
      ([ field 26 6 0x3b; field 24 2 space; field 14 7 opcode ]
      @ (if address = Frame_at then [ bit 49 ] else [])
      @ if scalar = None then [ field 0 7 null ] else [])
      (List.filter_map Fun.id [ first; second; scalar ]
      @ [ operand (Offset { signed; after }) (72, if signed then 24 else 23) ])

  let load space addresses =
    family (pairs addresses widths) (fun (address, w) ->
        let name, count, opcode, _, _ = loaded w in
        access Load
          (strf "%s_load_%s" space name)
          opcode address
          (operand (Vd count) (32, 8)))

  let store space addresses =
    family (pairs addresses stored_widths) (fun (address, w) ->
        let name, count, opcode, _ = stored w in
        access Store
          (strf "%s_store_%s" space name)
          opcode address
          (operand (V count) (55, 8)))

  let global_load = load "global" [ Wide; Based ]
  let global_store = store "global" [ Wide; Based ]
  let scratch_load = load "scratch" [ Frame_at; Frame ]
  let scratch_store = store "scratch" [ Frame_at; Frame ]

  (* Shared memory, by an address of 32 bits: [d, address, offset] and [address,
     data, offset]. *)
  let shared mnemonic opcode operands =
    row mnemonic Shared 8
      [ field 26 6 0x36; field 18 8 opcode ]
      (operands @ [ operand (Offset { signed = false; after = "" }) (0, 16) ])

  let ds_load =
    family widths (fun w ->
        let name, count, _, opcode, _ = loaded w in
        shared ("ds_load_" ^ name) opcode
          [ operand (Vd count) (56, 8); operand (V 1) (32, 8) ])

  let ds_store =
    family stored_widths (fun w ->
        let name, count, _, opcode = stored w in
        shared ("ds_store_" ^ name) opcode
          [ operand (V 1) (32, 8); operand (V count) (40, 8) ])

  (* Control *)

  let sopp opcode = [ field 23 9 0x17f; field 16 7 opcode ]

  let jump mnemonic opcode =
    row mnemonic Jump 4 (sopp opcode) [ operand Target (0, 16) ]

  let s_branch = jump "s_branch" 0x20
  let s_cbranch_scc0 = jump "s_cbranch_scc0" 0x21
  let s_cbranch_scc1 = jump "s_cbranch_scc1" 0x22
  let s_cbranch_execz = jump "s_cbranch_execz" 0x25
  let s_cbranch_execnz = jump "s_cbranch_execnz" 0x26

  (* Of the workgroup's barrier, which -1 names. *)
  let s_barrier_signal =
    row "s_barrier_signal -1" Barrier 4
      [ field 23 9 0x17d; field 8 8 0x4e; field 0 8 (integer (-1)) ]
      []

  let s_barrier_wait =
    row "s_barrier_wait -1" Control 4 (sopp 0x14 @ [ field 0 16 0xffff ]) []

  let s_endpgm = row "s_endpgm" Control 4 (sopp 0x30) []

  let wait ?(kind = Count) ~bits mnemonic opcode =
    row mnemonic Wait 4 (sopp opcode) [ operand kind (0, bits) ]

  let wait_loads = wait ~bits:6 "s_wait_loadcnt" 0x40
  let wait_stores = wait ~bits:6 "s_wait_storecnt" 0x41
  let wait_shared = wait ~bits:6 "s_wait_dscnt" 0x46
  let wait_scalar_loads = wait ~bits:5 "s_wait_kmcnt" 0x47
  let wait_computed = wait ~kind:Waited ~bits:16 "s_wait_alu" 0x08

  let rows =
    let all families = List.concat_map (List.map snd) families in
    let both = List.concat_map (fun { long; short } -> long :: all [ short ]) in
    let every families =
      List.concat_map (fun f -> all (List.map snd f)) families
    in
    List.concat
      [
        all [ s_mov_b32; s_cselect_b32; s_add_co_u32; s_sub_co_u32 ];
        all [ s_min_i32; s_min_u32; s_max_i32; s_max_u32 ];
        all [ s_lshl_b32; s_lshr_b32; s_ashr_i32; s_and_b32; s_or_b32 ];
        all [ s_xor_b32; s_and_not1_b32; s_bfe_u32; s_bfe_i32; s_mul_i32 ];
        all [ s_cmp_lt_i32; s_cmp_eq_u32; s_cmp_lg_u32; s_cmp_lt_u32 ];
        [ s_cselect_b64; s_lshl_b64; s_lshr_b64; s_ashr_i64 ];
        [ s_and_b64; s_or_b64; s_xor_b64; s_add_nc_u64; s_sub_nc_u64 ];
        [ s_mul_u64; s_cmp_eq_u64; s_cmp_lg_u64; s_and_saveexec_b32; nop ];
        all [ v_mov_b32; v_cndmask_b32 ];
        [ v_readfirstlane_b32 ];
        [ v_cvt_f32_i32; v_cvt_f32_u32; v_cvt_u32_f32; v_cvt_i32_f32 ];
        [ v_cvt_i32_f64; v_cvt_f64_i32; v_cvt_u32_f64; v_cvt_f64_u32 ];
        [ v_cvt_f32_f64; v_cvt_f64_f32; v_cvt_f32_fp8; v_cvt_f32_bf8 ];
        [ v_trunc_f32; v_trunc_f64; v_rcp_f32; v_rsq_f32; v_rcp_f64 ];
        [ v_rsq_f64; v_cvt_f16_f32; v_cvt_f32_f16; v_trunc_f16; v_floor_f64 ];
        both [ v_lshlrev_b32; v_lshrrev_b32; v_ashrrev_i32; v_and_b32 ];
        both [ v_or_b32; v_xor_b32; v_add_nc_u32; v_sub_nc_u32 ];
        both [ v_min_i32; v_max_i32; v_min_u32; v_max_u32 ];
        both [ v_add_f32; v_sub_f32; v_mul_f32; v_add_f64; v_mul_f64 ];
        all [ v_mul_lo_u32; v_mad_u32_u24 ];
        all [ v_bfe_u32; v_bfe_i32; v_add3_u32; v_lshl_add_u32; v_perm_b32 ];
        all [ v_add_co_u32; v_sub_co_u32; v_add_co_ci_u32; v_sub_co_ci_u32 ];
        all [ v_mad_co_u64_u32; v_mad_co_i64_i32; v_add_f16 ];
        all [ v_sub_f16; v_mul_f16 ];
        every [ v_fma_f16; v_fma_f32; v_fma_f64 ];
        [ v_lshlrev_b64; v_lshrrev_b64; v_ashrrev_i64 ];
        every [ v_cmp_f16; v_cmp_f32; v_cmp_f64; v_cmp_i32; v_cmp_u32 ];
        every [ v_cmp_i64; v_cmp_u64 ];
        [ v_wmma_f32_f16; v_wmma_f32_bf16; v_wmma_f16_f16; v_wmma_bf16_bf16 ];
        [ v_wmma_i32_iu8; v_wmma_f32_fp8; v_wmma_f32_bf8 ];
        all [ s_load ];
        all [ global_load; global_store; scratch_load; scratch_store ];
        all [ ds_load; ds_store ];
        [ s_branch; s_cbranch_scc0; s_cbranch_scc1; s_cbranch_execz ];
        [ s_cbranch_execnz; s_barrier_signal; s_barrier_wait; s_endpgm ];
        [ wait_loads; wait_stores; wait_shared ];
        [ wait_scalar_loads; wait_computed ];
      ]

  (* Far labels *)

  (* The bytes that a jump reaches either way, and those to its relay, which
     leave room for the relays that others put between. *)
  let reach = 4 * 0x7fff
  let to_relay = reach / 4 * 3

  (* A jump whose label [.L0] is out of reach goes to a relay on its way, [.L7:
     s_branch .L0], that the lines around it jump over. *)
  let rec reach_labels lines =
    let bytes = function
      | Mark _ -> 0
      | Align n -> n - 1
      | Data bytes -> String.length bytes
      | Ins ((row : row), _) -> row.code.bytes
    in
    let places = Hashtbl.create 16 in
    let place at line =
      (match line with Mark l -> Hashtbl.replace places l at | _ -> ());
      (at + bytes line, (at, line))
    in
    let placed = snd (List.fold_left_map place 0 lines) in
    let far (at, line) =
      match line with
      | Ins ((row : row), [ Label l ]) when row.code.time = Jump ->
          let distance =
            Option.fold (Hashtbl.find_opt places l) ~none:0 ~some:(fun place ->
                place - at)
          in
          if abs distance <= reach then None
          else
            Some
              (line, row, l, at + if distance > 0 then to_relay else -to_relay)
      | _ -> None
    in
    match List.find_map far placed with
    | None -> lines
    | Some (jump, row, l, on_way) ->
        let last n = function
          | Mark l | Ins (_, [ Label l ]) -> max n l
          | _ -> n
        in
        let relay = List.fold_left last 0 lines + 1 in
        let past = relay + 1 in
        let is_before (at, line) =
          at < on_way || match line with Ins _ -> false | _ -> true
        in
        let line (_, line) =
          if line == jump then Ins (row, [ Label relay ]) else line
        in
        List.map line (List.take_while is_before placed)
        @ [ Ins (s_branch, [ Label past ]); Mark relay ]
        @ [ Ins (s_branch, [ Label l ]); Mark past ]
        @ List.map line (List.drop_while is_before placed)
        |> reach_labels

  (* Settling *)

  (* What says that lines are over: a counter of those that are not, a field of
     [s_wait_alu], whose ones wait for nothing, or that another vector line has
     started. *)
  type over = Counter of row | Field of int | Next_vector

  (* A line's time, and the registers that it reads and that it writes. *)
  type use = time * (int * kind) list * (int * kind) list

  (* The lines of [time] that may be unfinished. *)
  type queue = {
    time : time;
    over : over;
    is_ordered : bool; (* Whether they are over in their order. *)
    keeps : int -> bool;
        (* Which registers that they write may be waited for. *)
    is_due : use -> int -> bool; (* Whether a line waits for one of these. *)
    ends : time -> bool; (* Whether all are over once a line starts. *)
  }

  (* The processor itself has a memory line wait for the scalars of its address,
     and a scalar line for what vector lines write. *)
  let queues ~is_read =
    let any _ = true and none _ = false in
    let is_vcc n = n / 2 = vcc / 2 in
    let touches (_, reads, writes) n =
      List.mem_assoc n reads || List.mem_assoc n writes
    in
    let computes_on (time, reads, _) n =
      is_computed time && List.mem_assoc n reads
    in
    let computes_on_scalar ((time, reads, _) as use) n =
      computes_on use n || (time = Scalar && List.mem_assoc n reads)
    in
    let multiplies (_, reads, _) n =
      let is_factor = function r, Factor _ -> r = n | _ -> false in
      List.exists is_factor reads
    in
    let queue ?(is_ordered = false) ?(keeps = any) ?(ends = none) time over
        is_due =
      { time; over; is_ordered; keeps; is_due; ends }
    in
    let accesses = queue ~is_ordered:true ~ends:(( = ) Barrier) in
    let is_mask n = is_read n && not (is_vcc n) in
    let is_read_vcc n = is_read n && is_vcc n in
    [
      accesses Load (Counter wait_loads) touches;
      accesses Shared (Counter wait_shared) touches;
      queue Scalar_load (Counter wait_scalar_loads) touches;
      queue Scalar (Field 0x0001) computes_on_scalar ~keeps:is_read;
      queue Vector (Field 0x0002) computes_on ~keeps:is_read_vcc;
      queue Vector (Field 0x0e00) computes_on ~keeps:is_mask;
      queue Product Next_vector multiplies ~ends:is_computed;
    ]

  (* The most that a wait may leave in a queue: its field has 6 bits, and 63
     there waits for nothing. *)
  let most_left = 62

  (* Lines that wait until each queue has no more than it is given with. *)
  let waits left =
    let count (queue, n) =
      match queue.over with
      | Counter row -> Some (Ins (row, [ Immediate (min n most_left) ]))
      | Field _ | Next_vector -> None
    in
    let clear bits (queue, _) =
      match queue.over with
      | Field field -> bits land lnot field
      | Counter _ | Next_vector -> bits
    in
    let bits = List.fold_left clear 0xffff left in
    let is_next (queue, _) =
      match queue.over with Next_vector -> true | Counter _ | Field _ -> false
    in
    List.filter_map count left
    @ (if bits = 0xffff then [] else [ Ins (wait_computed, [ Immediate bits ]) ])
    @ if List.exists is_next left then [ Ins (nop, []) ] else []

  (* A barrier lets no thread pass before the others' accesses are made. *)
  let before_barrier =
    List.map
      (fun row -> Ins (row, [ Immediate 0 ]))
      [ wait_loads; wait_stores; wait_shared ]

  let settle lines =
    (* Each queue has the registers of the lines in it, the newest first. A wait
       for one leaves the lines newer than it, or none where they are over in
       any order. *)
    let wait is_due (queue, lines) =
      match List.find_index (List.exists (fun n -> is_due n queue)) lines with
      | None -> ((queue, lines), None)
      | Some newer ->
          let left = if queue.is_ordered then newer else 0 in
          ((queue, List.take left lines), Some (queue, left))
    in
    let settle_line unfinished line =
      let ((time, _, writes) as use) =
        match line with
        | Mark _ | Align _ | Data _ -> (Jump, [], [])
        | Ins ((row : row), args) ->
            let reads, writes = registers row args in
            let time = row.code.time in
            if time = Wait then refuse row "the lines wait already";
            (time, reads, writes)
      in
      (* Any line may come after a label or a jump. *)
      let is_due n queue = time = Jump || queue.is_due use n in
      let unfinished, left = List.split (List.map (wait is_due) unfinished) in
      let add (queue, lines) =
        let lines = if queue.ends time then [] else lines in
        let kept = List.filter queue.keeps (List.map fst writes) in
        (* A line that keeps none is still one of a counter's. *)
        let is_counted = queue.is_ordered && lines <> [] in
        if time = queue.time && (kept <> [] || is_counted) then
          (queue, kept :: lines)
        else (queue, lines)
      in
      let before = if time = Barrier then before_barrier else [] in
      ( List.map add unfinished,
        waits (List.filter_map Fun.id left) @ before @ [ line ] )
    in
    let queues = queues ~is_read:(read_by_vectors lines) in
    let empty = List.map (fun queue -> (queue, [])) queues in
    let _, settled = List.fold_left_map settle_line empty lines in
    Settled (reach_labels (List.concat settled))

  (* Registers

     A value of 64 bits is in two registers, its low half first, and a vector,
     which an access of memory alone moves, in as many as its bytes fill. Any
     other is in one, whose bits above the value's own are unspecified. *)

  open Selection

  let is = Ops.is
  let nth = Ops.nth
  let dtype = Ops.dtype

  (* What the system sets before a kernel starts: the address of its arguments,
     whose registers no value takes, and its thread's indices in one word. *)
  let arguments_at = Isa.reg ~units:2 0
  let indices_at = Isa.reg (vector 0)

  (* The runs of [units] registers from [first] up to [last]. *)
  let runs first last =
    let of_units units =
      let is_start n = n mod Isa.block units = 0 && n + units <= last in
      let starts = List.filter is_start (List.init last Fun.id) in
      let starts = List.filter (fun n -> n >= first) starts in
      (units, List.map (Isa.reg ~units) starts)
    in
    let made = List.map of_units [ 1; 2; 4; 8 ] in
    fun units -> List.assoc units made

  (* No value takes [vcc]: {!allocated} keeps [exec] there around an access. The
     scalars before it keep the threads that entered a branch, or a loop that
     they may leave apart, one for each of those around a line. *)
  let most_branches = 16
  let last_scalar = vcc - most_branches
  let mask_runs = runs last_scalar vcc
  let scalar_runs = runs 2 last_scalar
  let vector_runs = runs (vector 0) (vector 256)
  let units_of dt n = ((n * bits dt) + 31) / 32
  let is_scalar r = (Ops.param_arg_of r).slot < vector 0
  let by_name = Lines.by_name rows
  let row_of = Lines.row_of by_name

  (* Where values are

     A value is in scalars where every thread of a workgroup computes it alike
     ({!Uniform}) and scalar lines compute it, from others in scalars. Any other
     is in vectors, those that the threads compute alike among them. *)

  (* Whether the address [at] is of shared memory or of a thread's own. *)
  let is_near at =
    List.mem (Ops.addrspace at) Dtype.[ Some Local; Some Private ]

  (* The rows of 32 and of 64 bits that compute the operation [u] on scalars. *)
  let scalar_rows u =
    match Ops.op u with
    | Op.Add -> Some (s_add_co_u32, s_add_nc_u64)
    | Op.Sub | Op.Neg -> Some (s_sub_co_u32, s_sub_nc_u64)
    | Op.Mul -> Some (s_mul_i32, s_mul_u64)
    | Op.And -> Some (s_and_b32, s_and_b64)
    | Op.Or -> Some (s_or_b32, s_or_b64)
    | Op.Xor -> Some (s_xor_b32, s_xor_b64)
    | Op.Shl -> Some (s_lshl_b32, s_lshl_b64)
    | Op.Shr when signed (dtype u) -> Some (s_ashr_i32, s_ashr_i64)
    | Op.Shr -> Some (s_lshr_b32, s_lshr_b64)
    | _ -> None

  (* The row that computes the operation [u] on masks. *)
  let mask_row u =
    match Ops.op u with
    | Op.And | Op.Mul -> Some s_and_b32
    | Op.Or | Op.Add | Op.Max -> Some s_or_b32
    | Op.Xor | Op.Cmpne -> Some s_xor_b32
    | _ -> None

  (* Whether scalar lines compute the operation [u] of values in scalars. *)
  let has_scalar_line u =
    let is_integer x = Dtype.is_int (dtype x) || is_bool x in
    if lanes u > 1 then false
    else
      match Ops.op u with
      (* It is made of a product and a sum. *)
      | Op.Mulacc -> Dtype.is_int (dtype u)
      | Op.Cast -> List.for_all is_integer (u :: Ops.src u)
      | Op.Cmpeq | Op.Cmpne -> List.for_all is_integer (Ops.src u)
      | Op.Cmplt ->
          List.for_all is_integer (Ops.src u)
          && bits (Selection.compared u) < 64
      | Op.Where -> true
      | _ when is_bool u -> Option.is_some (mask_row u)
      | _ -> Dtype.is_int (dtype u) && Option.is_some (scalar_rows u)

  (* Whether each value is in scalars, given what {!Uniform} finds [varying] and
     whether a register buffer is a thread's [own], in vectors. *)
  let placed ~varying ~own =
    let made = Ops.Tbl.create 64 in
    let rec in_scalar u =
      match Ops.Tbl.find_opt made u with
      | Some answer -> answer
      | None ->
          let answer = decide u in
          Ops.Tbl.replace made u answer;
          answer
    and decide u =
      let is_computed_so () = List.for_all in_scalar (Ops.src u) in
      match (Ops.op u, Ops.src u) with
      | _ when Ops.is_literal u -> true
      | _ when Option.is_some (Gpu.seed u) -> false
      | _ when Option.is_some (Isa.code u) -> is_written_so u
      | (Op.After | Op.Bitcast), x :: _ -> in_scalar x
      | Op.Buffer, _ when Ops.addrspace u = Some Dtype.Reg ->
          if (Ops.param_arg_of u).slot >= 0 then is_scalar u else not (own u)
      | (Op.Param | Op.Special), _ -> not (varying u)
      | (Op.Index | Op.Shrink), _ -> is_computed_so ()
      (* A gated load is of the threads whose gate holds. *)
      | Op.Load, _ :: _ :: _ -> false
      (* Scalars are loaded from global memory alone. *)
      | Op.Load, at :: _ when is_near at -> false
      | Op.Load, _ -> is_computed_so () && not (varying u)
      (* The threads still in a loop have made as many trips, and those that
         left it read the count no more. *)
      | Op.Range, _ -> true
      | _ -> has_scalar_line u && is_computed_so ()
    (* An instruction is where its row writes. A boolean one may be a mask of
       threads that differ. *)
    and is_written_so u =
      match (row_of u, Isa.regs u) with
      | _ when is_bool u -> false
      | Some { operands = { kind = Sd _ | Maskd; _ } :: _; _ }, _ -> true
      | Some _, _ -> false
      | None, r :: _ when is Op.Stack r -> is_scalar (nth r 0)
      | None, r :: _ -> is_scalar (Isa.rdef r)
      | None, [] -> in_scalar (nth u 1)
    in
    in_scalar

  (* A register buffer is in scalars if all that is stored in it is. Each that
     is not may keep others from it, until none is left to find. *)
  let in_scalar ~varying sink =
    let stored u =
      match (Ops.op u, Ops.src u) with
      | Op.Store, at :: x :: _ ->
          let into buf = (Ops.without_after buf, at, x) in
          Option.map into (Isa.register_of at)
      | _ -> None
    in
    let stores = List.filter_map stored (Ops.toposort ~calls:Skip sink) in
    let rec settle own =
      let in_scalar = placed ~varying ~own:(Ops.Tbl.mem own) in
      let next = Ops.Tbl.copy own in
      let find (buf, at, x) =
        if varying (Ops.load at []) || not (in_scalar x) then
          Ops.Tbl.replace next buf ()
      in
      List.iter find stores;
      if Ops.Tbl.length next = Ops.Tbl.length own then in_scalar
      else settle next
    in
    settle (Ops.Tbl.create 8)

  (* Sources *)

  let ins = Lines.ins
  let nowhere = Isa.reg null

  (* The bits of the floats that a source names, by their type. *)
  let reals =
    let of_type dt =
      let bits v = Option.get (literal (Ops.cconst dt (`Float v))) in
      List.map (fun (v, _) -> ((dt, bits v), v)) floats
    in
    List.concat_map of_type Dtype.[ Float16; Float32; Float64 ]

  (* The constant [x] as a source without a literal names it: an integer, or a
     float, written as one of 32 bits. A source of 16-bit floats alone has
     theirs ([halves]). One of integers of 32 bits has those of float32. *)
  let inline ~halves x =
    let named_as dt =
      if Dtype.is_int dt && bits dt = 32 then Dtype.Float32 else dt
    in
    let is_named n =
      Int64.compare (Int64.of_int least_integer) n <= 0
      && Int64.compare n (Int64.of_int most_integer) <= 0
    in
    match literal x with
    | Some n when is_named n -> Some (imm64 n)
    | Some n when dtype x <> Dtype.Float16 || halves ->
        let real v = Ops.cconst Dtype.Float32 (`Float v) in
        Option.map real (List.assoc_opt (named_as (dtype x), n) reals)
    | _ -> None

  (* The constant [x] as an operand that is a literal of [kind]. *)
  let as_literal kind x =
    match (kind, literal x) with
    | Literal w, Some n ->
        Some (imm64 (Int64.logand n (Int64.of_int ((1 lsl w) - 1))))
    | High_half, Some n when Int64.(equal (shift_left n 32) 0L) ->
        let high = Int64.to_int (Int64.shift_right_logical n 32) in
        if high > most_integer then Some (imm high) else None
    | _ -> None

  let join dt files units us = Isa.join dt ~reg:(Isa.one_of (files units)) us

  (* The first of [family], rows that differ by which source is a literal, whose
     literal is a constant of [xs] that no source names. *)
  let chosen ~inline (family : (int option * row) list) xs =
    let names_it (_, (row : row)) =
      let results = List.length row.operands - List.length xs in
      let literal k { Word.kind; _ } =
        if k < results || not (is_literal kind) then None
        else
          let x = List.nth xs (k - results) in
          if inline x = None then as_literal kind x else None
      in
      List.exists Option.is_some (List.mapi literal row.operands)
    in
    match List.find_opt names_it family with
    | Some (_, row) -> row
    | None -> List.assoc None family

  (* The instruction of [family] on [xs], and after [deps], each source in what
     its operand takes. A vector line reads two scalars and literals at most, so
     what is past them goes to vectors first. *)
  let rec on in_scalar ?regs ?(deps = []) dt family xs =
    let halves =
      let has_half { Word.kind; _ } = kind = Literal 16 in
      List.exists
        (fun (_, (row : row)) -> List.exists has_half row.operands)
        family
    in
    let inline = inline ~halves in
    let row = chosen ~inline family xs in
    let results = List.length row.operands - List.length xs in
    let operands = List.drop results row.operands in
    let is_mask { Word.kind; _ } = kind = Mask in
    let literals =
      List.length (List.filter (fun o -> is_literal o.Word.kind) operands)
    in
    let masks = List.length (List.filter is_mask operands) in
    let room =
      if is_computed row.code.time then 2 - literals - masks else max_int
    in
    let source taken { Word.kind; _ } x =
      let x = after_effects in_scalar x in
      match kind with
      | (Src _ | Negated _ | Ssrc _) when inline x <> None ->
          (taken, Option.get (inline x))
      | (Src _ | Negated _) when in_scalar x && literal x = None ->
          if List.memq x taken then (taken, x)
          else if List.length taken < room then (x :: taken, x)
          else (taken, to_vectors in_scalar x)
      | Src _ | Negated _ | V _ | Factor _ -> (taken, to_vectors in_scalar x)
      | Ssrc _ | S _ | Base -> (taken, to_scalars in_scalar x)
      | Literal _ | High_half -> (taken, Option.get (as_literal kind x))
      | _ -> (taken, x)
    in
    let _, xs =
      List.fold_left_map
        (fun t (o, x) -> source t o x)
        [] (List.combine operands xs)
    in
    ins ?regs dt row (xs @ deps)

  (* A constant that is read after effects is in a register, which is ordered as
     they are. *)
  and after_effects in_scalar x =
    if is Op.After x && Ops.is_literal (Ops.without_after x) then
      Ops.after (to_scalars in_scalar (nth x 0)) (List.tl (Ops.src x))
    else x

  (* [x], a unit at a time, in [files] by the moves [row]. *)
  and moved in_scalar files row x =
    let dt = dtype x in
    let unit x = on in_scalar Dtype.Uint32 row [ x ] in
    let units =
      match Isa.part_of x with
      | Some (_, _, units) -> units
      | None -> units_of dt (lanes x)
    in
    match (units, literal x) with
    | 1, _ -> on in_scalar dt row [ x ]
    | n, Some v ->
        let half k = Int64.(shift_right (shift_left v (32 - (32 * k))) 32) in
        join dt files n (List.init n (fun k -> unit (imm64 (half k))))
    | n, None -> join dt files n (List.init n (fun k -> unit (Isa.part x k)))

  and to_vectors in_scalar x =
    let x = after_effects in_scalar x in
    if in_scalar x then moved in_scalar vector_runs v_mov_b32 x else x

  and to_scalars in_scalar x =
    let x = after_effects in_scalar x in
    if literal x <> None then moved in_scalar scalar_runs s_mov_b32 x
    else if in_scalar x || is_bool x then x
    else invalid_arg "a thread's value is asked for in scalars"

  (* [a] and [b] by the short line where one of them is in vectors, which it
     takes second. *)
  let on_two in_scalar ?(commutes = true) dt { long; short } a b =
    if not (in_scalar b) then on in_scalar dt short [ a; b ]
    else if commutes && not (in_scalar a) then on in_scalar dt short [ b; a ]
    else on in_scalar dt [ (None, long) ] [ a; b ]

  (* [x] and [y], the constant last. *)
  let constant_last x y = if literal x <> None then (y, x) else (x, y)

  (* 32 and 64 bits

     A value of 64 bits is two registers, the low half first. One of fewer than
     32 leaves the bits above its own unspecified. *)

  let number dt n = Ops.cconst dt (`Int (Bigint.of_int n))

  (* The low 32 bits of [v]. *)
  let word v =
    let v = Int64.(shift_right (shift_left v 32) 32) in
    Ops.cconst Dtype.Int32 (`Int (Bigint.of_int64 v))

  (* The opposite of the integer [x] of 32 bits at most, if [x] is a
     constant. *)
  let opposite x = Option.map (fun v -> word (Int64.neg v)) (literal x)

  let shifted_by in_scalar (scalar, vector) dt x n =
    if in_scalar x then on in_scalar dt scalar [ x; n ]
    else on_two in_scalar ~commutes:false dt vector n x

  let sign_of in_scalar x =
    shifted_by in_scalar (s_ashr_i32, v_ashrrev_i32) Dtype.Int32 x (imm 31)

  (* A load of fewer bits extends what it reads. What a gated one is where its
     gate fails is not extended. *)
  let is_extended x =
    is Op.Load x
    && List.is_empty (List.tl (Ops.src x))
    && lanes x = 1
    && (not (is_register (nth x 0)))
    && not (is_bool x)

  (* The integer [x], of 32 bits or fewer, with its value in a register's 32. *)
  let extended in_scalar x =
    let dt = dtype x in
    let w = bits dt in
    match literal x with
    | Some v when signed dt || w = 32 -> word v
    | Some v -> word (Int64.logand v (Int64.of_int ((1 lsl w) - 1)))
    | None when w = 32 || is_extended x -> x
    | None when in_scalar x ->
        let row = if signed dt then s_bfe_i32 else s_bfe_u32 in
        on in_scalar
          (if signed dt then Int32 else Uint32)
          row
          [ x; imm (w lsl 16) ]
    | None ->
        let row = if signed dt then v_bfe_i32 else v_bfe_u32 in
        on in_scalar
          (if signed dt then Int32 else Uint32)
          row
          [ x; imm 0; imm w ]

  (* The halves of [x], as sources. *)
  let halves in_scalar x =
    match (literal x, Gpu.narrower x) with
    | Some v, _ -> (word v, word (Int64.shift_right v 32))
    | None, Some y ->
        let low = extended in_scalar y in
        (low, if signed (dtype y) then sign_of in_scalar low else word 0L)
    | None, None -> (Isa.part x 0, Isa.part x 1)

  let of_halves in_scalar ~scalar dt (low, high) =
    if scalar then
      join dt scalar_runs 2
        [ to_scalars in_scalar low; to_scalars in_scalar high ]
    else
      join dt vector_runs 2
        [ to_vectors in_scalar low; to_vectors in_scalar high ]

  let on_halves in_scalar f a b =
    let al, ah = halves in_scalar a and bl, bh = halves in_scalar b in
    (f al bl, f ah bh)

  (* A count of a shift, whose bits past the width's are not read. *)
  let count in_scalar n =
    if bits (dtype n) = 64 then fst (halves in_scalar n)
    else if literal n <> None then extended in_scalar n
    else n

  (* Booleans

     One is a scalar with a bit for each thread, all ones or all zeros if it is
     in scalars. The bits of threads that do not run are unspecified. *)

  (* The threads that run, and those that a jump lets go on. *)
  let executing = Isa.reg exec
  let going_on = Isa.reg vcc

  let rec mask x =
    match literal x with
    | Some 0L -> word 0L
    | Some _ -> word (-1L)
    | None when is Op.After x ->
        Ops.after (mask (nth x 0)) (List.tl (Ops.src x))
    | None -> x

  (* The threads of both masks. The opposite of a mask is taken in the same
     line. *)
  let both in_scalar a b =
    let two row a b = on in_scalar Dtype.Bool row [ mask a; mask b ] in
    match (Selection.inverted a, Selection.inverted b) with
    | _, Some b -> two s_and_not1_b32 a b
    | Some a, None -> two s_and_not1_b32 b a
    | None, None -> two s_and_b32 a b

  let on_booleans in_scalar u =
    let two row a b = Some (on in_scalar Dtype.Bool row [ mask a; mask b ]) in
    match (Ops.op u, Ops.src u, mask_row u) with
    | (Op.And | Op.Mul), [ a; b ], _ -> Some (both in_scalar a b)
    | _, [ a; b ], Some row -> two row a b
    | Op.Cmpeq, [ a; b ], None when literal b <> None ->
        two s_xor_b32 a (Ops.cconst Dtype.Bool (`Bool (literal b = Some 0L)))
    | Op.Cmpeq, [ a; b ], None ->
        let other = on in_scalar Dtype.Bool s_xor_b32 [ mask a; mask b ] in
        two s_xor_b32 other (Ops.cconst Dtype.Bool (`Bool true))
    | Op.Cmplt, [ a; b ], None -> two s_and_not1_b32 b a
    | _ -> None

  (* Comparisons *)

  let compares_numbers u = compares u && Selection.compared u <> Dtype.Bool

  (* The line that sets [scc] where the comparison [u] of integers in scalars
     holds, and whether it sets it where [u] fails instead. *)
  let scalar_test in_scalar u =
    let a = nth u 0 and b = nth u 1 and dt = Selection.compared u in
    let test row a b = on in_scalar Dtype.Void row [ a; b ] in
    let whole = extended in_scalar in
    match Ops.op u with
    | Op.Cmpeq when bits dt = 64 -> test [ (None, s_cmp_eq_u64) ] a b
    | Op.Cmpne when bits dt = 64 -> test [ (None, s_cmp_lg_u64) ] a b
    | Op.Cmpeq -> test s_cmp_eq_u32 (whole a) (whole b)
    | Op.Cmpne -> test s_cmp_lg_u32 (whole a) (whole b)
    | _ ->
        let row = if signed dt then s_cmp_lt_i32 else s_cmp_lt_u32 in
        test row (whole a) (whole b)

  (* The line that sets [scc] where the boolean [c], in scalars, holds. *)
  let test in_scalar c =
    if compares_numbers c then scalar_test in_scalar c
    else on in_scalar Dtype.Void s_cmp_lg_u32 [ mask c; word 0L ]

  let chosen_by in_scalar test =
    on in_scalar ~deps:[ test ] Dtype.Bool s_cselect_b32 [ word (-1L); word 0L ]

  (* Whether the 32 bits [x] are not zero. *)
  let not_zero in_scalar ~scalar x =
    if scalar then
      chosen_by in_scalar (on in_scalar Dtype.Void s_cmp_lg_u32 [ x; word 0L ])
    else
      let differ = List.assoc (less + greater) v_cmp_u32 in
      on in_scalar Dtype.Bool differ [ word 0L; x ]

  (* The mask of a comparison of which one side is in vectors, or whose type
     scalars do not compare. *)
  let compared in_scalar { dt; a; b; holds } =
    let by rows a b =
      Some (on in_scalar Dtype.Bool (List.assoc holds rows) [ a; b ])
    in
    let whole = extended in_scalar in
    match dt with
    | Dtype.Float32 -> by v_cmp_f32 a b
    | Float64 -> by v_cmp_f64 a b
    | Float16 -> by v_cmp_f16 a b
    | _ when Dtype.is_float dt -> None
    | _ when bits dt = 64 -> by (if signed dt then v_cmp_i64 else v_cmp_u64) a b
    | _ -> by (if signed dt then v_cmp_i32 else v_cmp_u32) (whole a) (whole b)

  let boolean in_scalar u =
    match comparison u with
    | c when not (in_scalar u || Dtype.is_bool c.dt) -> compared in_scalar c
    | _ when compares_numbers u ->
        Some (chosen_by in_scalar (scalar_test in_scalar u))
    | _ -> on_booleans in_scalar u

  (* [a] in the threads where [c] holds, and [b] in the others. *)
  let by_thread in_scalar dt c a b =
    let choose dt a b = on in_scalar dt v_cndmask_b32 [ b; a; mask c ] in
    if Dtype.is_bool dt then
      let and_ = both in_scalar c a in
      let and_not = on in_scalar dt s_and_not1_b32 [ mask b; mask c ] in
      on in_scalar dt s_or_b32 [ and_; and_not ]
    else if bits dt = 64 then
      on_halves in_scalar (choose Dtype.Uint32) a b
      |> of_halves in_scalar ~scalar:false dt
    else choose dt a b

  (* The least or the greatest of the integers [a] and [b], of 32 bits or
     fewer. *)
  let extremum_of in_scalar ~scalar dt extremum a b =
    let a, b = constant_last (extended in_scalar a) (extended in_scalar b) in
    let on_scalars, on_vectors =
      match (extremum, signed dt) with
      | Selection.Least, true -> (s_min_i32, v_min_i32)
      | Least, false -> (s_min_u32, v_min_u32)
      | Greatest, true -> (s_max_i32, v_max_i32)
      | Greatest, false -> (s_max_u32, v_max_u32)
    in
    if scalar then on in_scalar dt on_scalars [ a; b ]
    else on_two in_scalar dt on_vectors a b

  let selected in_scalar u =
    let dt = dtype u and scalar = in_scalar u in
    let c = nth u 0 and a = nth u 1 and b = nth u 2 in
    match Selection.extremum u with
    | Some extremum when Dtype.is_int dt && bits dt < 64 ->
        extremum_of in_scalar ~scalar dt extremum a b
    | _ when Dtype.is_bool dt || not scalar -> by_thread in_scalar dt c a b
    | _ ->
        let deps = [ test in_scalar c ] in
        if bits dt = 64 then
          on in_scalar ~deps dt [ (None, s_cselect_b64) ] [ a; b ]
        else on in_scalar ~deps dt s_cselect_b32 [ a; b ]

  (* Integers *)

  let on_scalars in_scalar u =
    let dt = dtype u in
    let operands =
      match (Ops.op u, Ops.src u) with
      | Op.Neg, [ a ] -> [ number dt 0; a ]
      | Op.Shr, [ a; n ] when bits dt < 64 ->
          [ extended in_scalar a; count in_scalar n ]
      | (Op.Shl | Op.Shr), [ a; n ] -> [ a; count in_scalar n ]
      | _, operands -> operands
    in
    let by (narrow, wide) =
      let row = if bits dt = 64 then [ (None, wide) ] else narrow in
      on in_scalar dt row operands
    in
    Option.map by (scalar_rows u)

  (* Whether one line multiplies and adds the vectors [u]. *)
  let is_mad u =
    let fits x = bits (dtype u) = 32 && fits 24 x in
    fits (nth u 0) && fits (nth u 1)

  (* [a + b], in the line that computes one of them where that is a sum or a
     shift. *)
  let sum in_scalar dt a b =
    let onto c x =
      let by row a b = Some (on in_scalar dt row [ a; b; c ]) in
      match (Ops.op x, Ops.src x) with
      | _ when in_scalar x -> None
      | Op.Shl, [ a; n ] -> by v_lshl_add_u32 a (count in_scalar n)
      | Op.Add, [ a; b ] -> by v_add3_u32 a b
      | Op.Sub, [ a; b ] -> Option.bind (opposite b) (by v_add3_u32 a)
      | _ -> None
    in
    match List.find_map (fun (c, x) -> onto c x) [ (b, a); (a, b) ] with
    | Some x -> x
    | None -> on_two in_scalar dt v_add_nc_u32 a b

  let on_integers in_scalar u =
    let dt = dtype u in
    let two ?commutes row a b = Some (on_two in_scalar ?commutes dt row a b) in
    let shift row a n = two ~commutes:false row (count in_scalar n) a in
    match (Ops.op u, Ops.src u) with
    | Op.Add, [ a; b ] -> Some (sum in_scalar dt a b)
    | Op.Sub, [ a; b ] -> (
        match opposite b with
        | Some b -> Some (sum in_scalar dt a b)
        | None -> two ~commutes:false v_sub_nc_u32 a b)
    | Op.Neg, [ a ] -> two ~commutes:false v_sub_nc_u32 (word 0L) a
    | Op.Mul, [ a; b ] when is_mad u ->
        Some (on in_scalar dt v_mad_u32_u24 [ a; b; word 0L ])
    | Op.Mul, [ a; b ] -> Some (on in_scalar dt v_mul_lo_u32 [ a; b ])
    | Op.Mulacc, [ a; b; c ] when is_mad u ->
        Some (on in_scalar dt v_mad_u32_u24 [ a; b; c ])
    | Op.And, [ a; b ] -> two v_and_b32 a b
    | Op.Or, [ a; b ] -> two v_or_b32 a b
    | Op.Xor, [ a; b ] -> two v_xor_b32 a b
    | Op.Shl, [ a; n ] -> shift v_lshlrev_b32 a n
    | Op.Shr, [ a; n ] ->
        let row = if signed dt then v_ashrrev_i32 else v_lshrrev_b32 in
        shift row (extended in_scalar a) n
    | _ -> None

  (* What a line that carries writes where nothing reads its mask. *)
  let uncarried units = [ Isa.one_of (vector_runs units); nowhere ]

  (* A sum or a difference of 64 bits. The mask of the threads whose low half
     carries is its second result. *)
  let sum64 in_scalar dt (low, high) a b =
    let al, ah = halves in_scalar a and bl, bh = halves in_scalar b in
    let regs = [ Isa.one_of (vector_runs 1); Isa.one_of (scalar_runs 1) ] in
    let low = on in_scalar ~regs Dtype.Uint32 low [ al; bl ] in
    let carry = Isa.result low 1 in
    let regs = uncarried 1 in
    let high = on in_scalar ~regs Dtype.Uint32 high [ ah; bh; carry ] in
    of_halves in_scalar ~scalar:false dt (low, high)

  let product64 in_scalar dt a b =
    let wide row a b =
      on in_scalar ~regs:(uncarried 2) dt row [ a; b; imm 0 ]
    in
    match Gpu.factors a b with
    | Some (is_signed, a, b) ->
        let row = if is_signed then v_mad_co_i64_i32 else v_mad_co_u64_u32 in
        wide row (extended in_scalar a) (extended in_scalar b)
    | None ->
        let al, ah = halves in_scalar a and bl, bh = halves in_scalar b in
        let lows = wide v_mad_co_u64_u32 al bl in
        let low a b = on in_scalar Dtype.Uint32 v_mul_lo_u32 [ a; b ] in
        let high =
          on in_scalar Dtype.Uint32 v_add3_u32
            [ Isa.part lows 1; low al bh; low ah bl ]
        in
        of_halves in_scalar ~scalar:false dt (Isa.part lows 0, high)

  let on_integers64 in_scalar u =
    let dt = dtype u in
    let sum = (v_add_co_u32, v_add_co_ci_u32)
    and difference = (v_sub_co_u32, v_sub_co_ci_u32) in
    let by_half row a b =
      let on_half a b =
        let a, b = constant_last a b in
        let decided v = Gpu.decided (Ops.op u) v ~constant:b ~other:a in
        match Option.bind (literal b) decided with
        | Some x -> x
        | None -> on_two in_scalar Dtype.Uint32 row a b
      in
      on_halves in_scalar on_half a b
      |> of_halves in_scalar ~scalar:false dt
      |> Option.some
    in
    let shift row a n =
      Some (on in_scalar dt [ (None, row) ] [ count in_scalar n; a ])
    in
    match (Ops.op u, Ops.src u) with
    | Op.Add, [ a; b ] -> Some (sum64 in_scalar dt sum a b)
    | Op.Sub, [ a; b ] -> Some (sum64 in_scalar dt difference a b)
    | Op.Neg, [ a ] -> Some (sum64 in_scalar dt difference (number dt 0) a)
    | Op.Mul, [ a; b ] -> Some (product64 in_scalar dt a b)
    | Op.And, [ a; b ] -> by_half v_and_b32 a b
    | Op.Or, [ a; b ] -> by_half v_or_b32 a b
    | Op.Xor, [ a; b ] -> by_half v_xor_b32 a b
    | Op.Shl, [ a; n ] -> shift v_lshlrev_b64 a n
    | Op.Shr, [ a; n ] ->
        shift (if signed dt then v_ashrrev_i64 else v_lshrrev_b64) a n
    | _ -> None

  (* Floats *)

  let on_floats in_scalar ~sum ~difference ~product ~fma ~trunc u =
    let dt = dtype u in
    match (Ops.op u, Ops.src u) with
    | Op.Neg, _ -> Some (negate_bits u)
    | Op.Add, [ a; b ] -> Some (sum a b)
    | Op.Sub, [ a; b ] -> Some (difference a b)
    | Op.Mul, [ a; b ] -> Some (product a b)
    | Op.Mulacc, _ ->
        let signs, (a, b, c) = Selection.multiply_add u in
        Some (on in_scalar dt (List.assoc signs fma) [ a; b; c ])
    | Op.Trunc, [ a ] -> Some (on in_scalar dt [ (None, trunc) ] [ a ])
    | _ -> None

  let on_float in_scalar u =
    let dt = dtype u in
    let two ?commutes row a b = on_two in_scalar ?commutes dt row a b in
    let long row a b =
      let a, b = constant_last a b in
      on in_scalar dt row [ a; b ]
    in
    match dt with
    | Dtype.Float32 ->
        on_floats in_scalar u ~sum:(two v_add_f32)
          ~difference:(two ~commutes:false v_sub_f32)
          ~product:(two v_mul_f32) ~fma:v_fma_f32 ~trunc:v_trunc_f32
    | Float64 ->
        (* No line subtracts, and this rounds once as well. *)
        let minus_one = Ops.cconst dt (`Float (-1.)) in
        let difference a b = on in_scalar dt fused_f64 [ minus_one; b; a ] in
        on_floats in_scalar u ~sum:(two v_add_f64) ~difference
          ~product:(two v_mul_f64) ~fma:v_fma_f64 ~trunc:v_trunc_f64
    | Float16 ->
        on_floats in_scalar u ~sum:(long v_add_f16)
          ~difference:(fun a b -> on in_scalar dt v_sub_f16 [ a; b ])
          ~product:(long v_mul_f16) ~fma:v_fma_f16 ~trunc:v_trunc_f16
    | _ -> None

  (* Lanes *)

  (* The scalars [xs] in a run of vectors, those of fewer than 32 bits side by
     side. *)
  let packed in_scalar dt xs =
    let byte x = Ops.cast x Dtype.Uint8 in
    let xs = if Dtype.is_bool dt then List.map byte xs else xs in
    let xs = List.map (to_vectors in_scalar) xs and w = bits dt in
    let pair w low high =
      let bytes = if w = 8 then 0x0c0c0400 else 0x05040100 in
      on in_scalar Dtype.Uint32 v_perm_b32 [ high; low; imm bytes ]
    in
    match Gpu.words ~pair w xs with
    | [ word ] when w < 32 -> word
    | words -> join dt vector_runs (units_of dt (List.length xs)) words

  (* Conversions *)

  let two_to_32 = 0x1p32

  (* A float64 of 64 bits' halves, rounded once: the high one's product is
     exact. *)
  let float64_of in_scalar x =
    let dt = Dtype.Float64 in
    let low, high = halves in_scalar x in
    let of_high = if signed (dtype x) then v_cvt_f64_i32 else v_cvt_f64_u32 in
    let high = on in_scalar dt [ (None, of_high) ] [ high ] in
    let low = on in_scalar dt [ (None, v_cvt_f64_u32) ] [ low ] in
    on in_scalar dt fused_f64 [ high; Ops.cconst dt (`Float two_to_32); low ]

  (* The halves of the integer of 64 bits that the float64 [x] truncates to: its
     quotient by 2{^32}, rounded down, and what that leaves. *)
  let integer64_of in_scalar dt x =
    let on_f64 row xs = on in_scalar Dtype.Float64 row xs in
    let whole = on_f64 [ (None, v_trunc_f64) ] [ x ] in
    let f v = Ops.cconst Dtype.Float64 (`Float v) in
    let scaled = on_two in_scalar Dtype.Float64 v_mul_f64 whole (f 0x1p-32) in
    let high = on_f64 [ (None, v_floor_f64) ] [ scaled ] in
    let low = on_f64 fused_f64 [ high; f (-.two_to_32); whole ] in
    let to_high = if signed dt then v_cvt_i32_f64 else v_cvt_u32_f64 in
    let convert row x = on in_scalar Dtype.Uint32 [ (None, row) ] [ x ] in
    of_halves in_scalar ~scalar:false dt
      (convert v_cvt_u32_f64 low, convert to_high high)

  let converted in_scalar u =
    let x = nth u 0 in
    let dt = dtype u and dx = dtype x in
    let w = bits dt and wx = bits dx in
    let through dt' = Ops.cast (Ops.cast x dt') dt in
    let by row x = on in_scalar dt [ (None, row) ] [ x ] in
    let twice () = invalid_arg "a conversion that rounds twice" in
    match (Dtype.is_float dx, Dtype.is_float dt) with
    | _ when Dtype.equal dt dx -> x
    | _ when Dtype.is_bool dx -> Ops.where x (number dt 1) (number dt 0)
    | false, false when w = 64 && wx = 64 -> x
    | false, false when w = 64 ->
        of_halves in_scalar ~scalar:(in_scalar u) dt (halves in_scalar u)
    | false, false when wx = 64 -> fst (halves in_scalar x)
    | false, false -> if w > wx then extended in_scalar x else x
    | false, true when w = 16 -> through Dtype.Float32
    | false, true when wx < 64 ->
        let from_signed, from_unsigned =
          if w = 64 then (v_cvt_f64_i32, v_cvt_f64_u32)
          else (v_cvt_f32_i32, v_cvt_f32_u32)
        in
        by
          (if signed dx then from_signed else from_unsigned)
          (extended in_scalar x)
    | false, true when w = 64 -> float64_of in_scalar x
    | false, true -> twice ()
    | true, false when wx = 16 || wx = 8 -> through Dtype.Float32
    | true, false when w < 32 -> through Dtype.Int32
    | true, false when w = 32 -> (
        match (wx, signed dt) with
        | 32, true -> by v_cvt_i32_f32 x
        | 32, false -> by v_cvt_u32_f32 x
        | _, true -> by v_cvt_i32_f64 x
        | _, false -> by v_cvt_u32_f64 x)
    | true, false when wx = 32 -> through Dtype.Float64
    | true, false -> integer64_of in_scalar dt x
    | true, true -> (
        match (dx, dt) with
        | Dtype.Float16, Dtype.Float32 -> by v_cvt_f32_f16 x
        | Float32, Float16 -> by v_cvt_f16_f32 x
        | Float32, Float64 -> by v_cvt_f64_f32 x
        | Float64, Float32 -> by v_cvt_f32_f64 x
        | Fp8e4m3, Float32 -> by v_cvt_f32_fp8 x
        | Fp8e5m2, Float32 -> by v_cvt_f32_bf8 x
        | Float64, _ -> twice ()
        | _ -> through Dtype.Float32)

  let reinterpreted u =
    let x = nth u 0 in
    if is_bool x <> is_bool u then Ops.cast x (dtype u) else x

  (* Memory *)

  (* The kernel whose instructions are selected: where its arguments are, and
     where its values are. *)
  type kernel = {
    place : Ops.t -> int;
    shared : Gpu.shared;
    varying : Ops.t -> bool; (* Whether a value may be one thread's. *)
    in_scalar : Ops.t -> bool; (* Whether it is in scalars. *)
  }

  let rec log2 n = if n = 1 then 0 else 1 + log2 (n / 2)

  (* The greatest displacements that every load and store takes: of global
     memory and a frame, and of shared memory. *)
  let most_displaced = (1 lsl 23) - 1
  let most_displaced_shared = 0xffff
  let is_displacement d =
    let most = Int64.of_int most_displaced in
    Int64.(neg most <= d && d <= most)

  (* [base + scale * i + disp], an address of 64 bits in one value. *)
  let summed in_scalar base scale i disp =
    let scalar = List.for_all in_scalar (base :: Option.to_list i) in
    let dt = Dtype.Uint64 in
    let sum a b =
      if scalar then on in_scalar dt [ (None, s_add_nc_u64) ] [ a; b ]
      else sum64 in_scalar dt (v_add_co_u32, v_add_co_ci_u32) a b
    in
    let shifted i =
      let rows = ([ (None, s_lshl_b64) ], [ (None, v_lshlrev_b64) ]) in
      let i = Ops.cast i Dtype.Int64 and shift = imm (log2 scale) in
      if scalar then on in_scalar dt (fst rows) [ i; shift ]
      else on in_scalar dt (snd rows) [ shift; i ]
    in
    let add i =
      if scalar || bits (dtype i) = 64 then sum base (shifted i)
      else
        let row =
          if signed (dtype i) then v_mad_co_i64_i32 else v_mad_co_u64_u32
        in
        on in_scalar ~regs:(uncarried 2) dt row [ i; imm scale; base ]
    in
    let base = Option.fold i ~none:base ~some:add in
    if Int64.equal disp 0L then base else sum base (imm64 disp)

  (* Whether [scale * i] is an offset of 32 bits that is not negative. *)
  let is_offset scale i =
    let most = 0xffff_ffff / scale in
    Dtype.Value.(of_int 0 <= Ops.vmin i && Ops.vmax i <= of_int most)

  (* The address [at] in global memory: its base, its index and the bytes past
     it, those that no access takes being in the base. *)
  let rec address k at =
    let m = Selection.address ~pointer:(pointer k) at in
    let index = Option.map wide m.index in
    if is_displacement m.disp then (m.base, index, m.scale, m.disp)
    else (summed k.in_scalar m.base 1 None m.disp, index, m.scale, 0L)

  and pointer k at =
    let base, index, scale, disp = address k at in
    if index = None && Int64.equal disp 0L then base
    else summed k.in_scalar base scale index disp

  (* Where a vector access goes: its rows by width, the operands of its address,
     a vector and the scalars it is added to if there are, and a
     displacement. *)
  type reach = {
    loads : width -> row;
    stores : width -> row;
    at : Ops.t list;
    disp : Ops.t;
  }

  let reached_global k at =
    let { in_scalar; _ } = k in
    let base, index, scale, disp = address k at in
    let reach kind at =
      {
        loads = (fun w -> List.assoc (kind, w) global_load);
        stores = (fun w -> List.assoc (kind, w) global_store);
        at;
        disp = imm64 disp;
      }
    in
    match index with
    | Some i when in_scalar base && is_offset scale i ->
        let i = Ops.cast i Dtype.Uint32 in
        let i = Ops.shl i (Ops.int ~dtype:Dtype.Uint32 (log2 scale)) in
        reach Based [ i; base ]
    | _ ->
        let at =
          if index = None then base else summed in_scalar base scale index 0L
        in
        if in_scalar at then reach Based [ Ops.int ~dtype:Dtype.Uint32 0; at ]
        else reach Wide [ at ]

  (* The address [at] in the frame or in shared memory: the terms of 32 bits it
     sums and the bytes past them. A frame's buffer is the line that gives its
     place. A shared one, whose place is known, stays a source of the sum, by
     which the list knows of it. *)
  let rec near k at =
    let word = Ops.int ~dtype:Dtype.Uint32 in
    let m = Selection.address ~pointer:(near_pointer k) at in
    let buffer = Ops.without_after m.base in
    let is_shared = Gpu.is_shared buffer in
    let place = if is_shared then k.shared.place buffer else 0 in
    let disp = Int64.to_int m.disp + place in
    let shifted i = Ops.shl (Ops.cast i Dtype.Uint32) (word (log2 m.scale)) in
    let index = Option.to_list (Option.map shifted m.index) in
    (* A displacement is added to a sum that must not be negative. *)
    let is_apart =
      disp >= 0
      && (disp <= if is_shared then most_displaced_shared else most_displaced)
      && Option.fold ~none:true ~some:(is_offset m.scale) m.index
    in
    let terms =
      (if is_shared then [] else [ m.base ])
      @ index
      @ if is_apart then [] else [ word disp ]
    in
    let add = sum k.in_scalar Dtype.Uint32 in
    let sum =
      match terms with [] -> word 0 | x :: rest -> List.fold_left add x rest
    in
    ( (if is_shared then Ops.after sum [ m.base ] else sum),
      if is_apart then disp else 0 )

  and near_pointer k at =
    if is Op.Index (Ops.without_after at) || is Op.Shrink (Ops.without_after at)
    then
      let place, disp = near k at in
      let disp = Ops.int ~dtype:Dtype.Uint32 disp in
      sum k.in_scalar Dtype.Uint32 place disp
    else at

  let reached_near k at =
    let sum, disp = near k at in
    let loads, stores =
      if Ops.addrspace at = Some Dtype.Local then
        ((fun w -> List.assoc w ds_load), fun w -> List.assoc w ds_store)
      else
        ( (fun w -> List.assoc (Frame_at, w) scratch_load),
          fun w -> List.assoc (Frame_at, w) scratch_store )
    in
    { loads; stores; at = [ sum ]; disp = imm disp }

  let reached k at =
    if is_near at then reached_near k at else reached_global k at

  let access ~is_signed b =
    match b with
    | 8 -> if is_signed then I8 else U8
    | 16 -> if is_signed then I16 else U16
    | 32 -> B32
    | 64 -> B64
    | 128 -> B128
    | b -> invalid_arg (strf "an access of %d bits" b)

  (* A register buffer. One of the threads' booleans is a vector of zeros and
     ones: a mask is written whole, and would change those of the threads that
     do not run. *)

  let files_of k buf = if k.in_scalar buf then scalar_runs else vector_runs
  let is_kept_apart k buf = is_bool buf && not (k.in_scalar buf)

  let read k buf =
    let units = units_of (dtype buf) (lanes buf) in
    let x = Isa.copy ~reg:(Isa.one_of (files_of k buf units)) buf in
    if is_kept_apart k buf then not_zero k.in_scalar ~scalar:false x else x

  let written k buf x =
    let { in_scalar; _ } = k in
    let choices = files_of k buf (units_of (dtype buf) (lanes buf)) in
    if is_kept_apart k buf then
      let slot = (Ops.param_arg_of (Ops.without_after buf)).slot in
      let reg = Isa.vreg slot (dtype buf) choices in
      on in_scalar ~regs:[ reg ] Dtype.Bool v_cndmask_b32
        [ word 0L; word 1L; Ops.after (mask x) [ buf ] ]
    else
      let x = if is_bool x then mask x else x in
      let place = if in_scalar buf then to_scalars else to_vectors in
      Lines.store_register buf choices (place in_scalar x)

  (* [x], loaded where [gate] holds, and [alt] in the other threads. *)
  let gated in_scalar dt n gate x alt =
    if n = 1 then by_thread in_scalar dt gate x alt
    else
      let alt = packed in_scalar dt (List.init n (fun k -> lane k alt)) in
      let units = units_of dt n in
      let unit k =
        let part x = if units = 1 then x else Isa.part x k in
        by_thread in_scalar Dtype.Uint32 gate (part x) (part alt)
      in
      if units = 1 then unit 0
      else join dt vector_runs units (List.init units unit)

  (* The gate of an access: the mask of the threads that make it, a source past
     the operands of its row, which {!allocated} takes off. *)
  let gate_of in_scalar u =
    match Ops.src u with
    | [ _; _; gate ] -> [ to_scalars in_scalar (mask gate) ]
    | _ -> []

  let from_memory k u =
    let { in_scalar; _ } = k in
    let at = nth u 0 and dt = dtype u in
    let w = access ~is_signed:(signed dt) (lanes u * bits dt) in
    let is_lone_bool = is_bool u && lanes u = 1 in
    let dt = if is_lone_bool then Dtype.Uint32 else dt in
    let x =
      if in_scalar u then
        let base, index, scale, disp = address k at in
        let at, disp =
          if index = None && Int64.compare disp 0L >= 0 then (base, disp)
          else (summed in_scalar base scale index disp, 0L)
        in
        on in_scalar dt [ (None, List.assoc w s_load) ] [ at; imm64 disp ]
      else
        let { loads; at; disp; _ } = reached k at in
        on in_scalar ~deps:(gate_of in_scalar u) dt
          [ (None, loads w) ]
          (at @ [ disp ])
    in
    if is_lone_bool then not_zero in_scalar ~scalar:(in_scalar u) x else x

  let loaded k u =
    match (Isa.register_of (nth u 0), Ops.src u) with
    | Some buf, _ -> read k buf
    | None, [ _; alt; gate ] ->
        gated k.in_scalar (dtype u) (lanes u) gate (from_memory k u) alt
    | None, _ -> from_memory k u

  let stored k u =
    let at = nth u 0 and x = nth u 1 in
    let { in_scalar; _ } = k in
    let dt = dtype x and n = lanes at in
    match Isa.register_of at with
    | Some buf -> written k buf x
    | None ->
        let { stores; at; disp; _ } = reached k at in
        let x =
          if is_bool x && n = 1 then
            to_vectors in_scalar (Ops.cast x Dtype.Uint8)
          else to_vectors in_scalar x
        in
        let w = access ~is_signed:false (n * bits dt) in
        on in_scalar ~deps:(gate_of in_scalar u) Dtype.Void
          [ (None, stores w) ]
          ((List.hd at :: x :: List.tl at) @ [ disp ])

  (* A lane of fewer than 32 bits is some of a register's. *)
  let indexed k u =
    let { in_scalar; _ } = k in
    let v = nth u 0 and at = nth u 1 in
    if lanes v = 1 then v
    else
      match Lanes.lane_of u with
      | None -> Selection.indexed (fun i -> lane i v) (lanes v) at
      | Some (v, n) ->
          let w = bits (dtype v) in
          if w >= 32 then
            let units = w / 32 in
            Isa.part ~units v (n * units)
          else
            let word = Isa.part v (n * w / 32) and past = n * w mod 32 in
            let dt = if is_bool u then Dtype.Uint8 else dtype u in
            let x =
              if past = 0 then Ops.bitcast word dt
              else
                shifted_by in_scalar
                  (s_lshr_b32, v_lshrrev_b32)
                  dt word (imm past)
            in
            if is_bool u then Ops.cast x Dtype.Bool else x

  (* What the readers of [u] find where they look for it: the lines of a value
     in vectors may be of scalars alone. *)
  let computed k u =
    let { in_scalar; _ } = k in
    let dt = dtype u in
    let result =
      match Ops.op u with
      | Op.Stack -> Some (packed in_scalar dt (Ops.src u))
      | _ when lanes u > 1 -> None
      | Op.Cast -> Some (converted in_scalar u)
      | Op.Where -> Some (selected in_scalar u)
      | Op.Mulacc when Dtype.is_int dt && (in_scalar u || not (is_mad u)) ->
          let a = nth u 0 and b = nth u 1 and c = nth u 2 in
          Some Ops.O.((a * b) + c)
      | _ when Dtype.is_bool dt -> boolean in_scalar u
      | _ when in_scalar u -> on_scalars in_scalar u
      | _ when Dtype.is_float dt -> on_float in_scalar u
      | _ when bits dt = 64 -> on_integers64 in_scalar u
      | _ -> on_integers in_scalar u
    in
    let place x =
      if Dtype.is_bool dt || in_scalar u then x else to_vectors in_scalar x
    in
    Option.map place result

  (* A thread's index is 10 bits of one word, and a workgroup's a scalar or half
     of one. *)
  let index_of in_scalar u =
    let dt = dtype u in
    (* A value may take the registers that the system set, so what is there is
       moved out first. It is also what keeps the lines of a workgroup's index,
       which set [scc], from being run again between a comparison and its
       reader. *)
    let set n = Isa.copy ~reg:(Isa.one_of (scalar_runs 1)) (Isa.reg n) in
    match Gpu.index u with
    | Thread n ->
        let word = Isa.copy ~reg:(Isa.one_of (vector_runs 1)) indices_at in
        on in_scalar dt v_bfe_u32 [ word; imm (10 * n); imm 10 ]
    | Block 0 -> set (ttmp 9)
    | Block 1 -> on in_scalar dt s_and_b32 [ set (ttmp 7); imm 0xffff ]
    | Block _ -> on in_scalar dt s_lshr_b32 [ set (ttmp 7); imm 16 ]

  (* An estimate of a float64 is within 2{^-23} of what it estimates, and one of
     a float32 closer. *)
  let estimated in_scalar (seed, x) =
    let row =
      match (seed, dtype x) with
      | Gpu.Reciprocal, Dtype.Float64 -> v_rcp_f64
      | Reciprocal_sqrt, Float64 -> v_rsq_f64
      | Reciprocal, _ -> v_rcp_f32
      | Reciprocal_sqrt, _ -> v_rsq_f32
    in
    on in_scalar (dtype x) [ (None, row) ] [ x ]

  (* A product of matrices, whose factors of 8 bits are both signed. *)
  let product in_scalar u =
    let row, signs =
      match Ops.arg u with
      | Ops.Wmma { dims = 16, 16, 16; dtype_in; threads = _; upcast_axes = _ }
        -> (
          match (dtype_in, dtype u) with
          | Dtype.Float16, Dtype.Float32 -> (v_wmma_f32_f16, [])
          | Float16, Float16 -> (v_wmma_f16_f16, [])
          | Bfloat16, Float32 -> (v_wmma_f32_bf16, [])
          | Bfloat16, Bfloat16 -> (v_wmma_bf16_bf16, [])
          | Fp8e4m3, Float32 -> (v_wmma_f32_fp8, [])
          | Fp8e5m2, Float32 -> (v_wmma_f32_bf8, [])
          | Int8, Int32 -> (v_wmma_i32_iu8, [ imm 3 ])
          | _ -> invalid_arg "AMD has no product of matrices of these types")
      | _ -> invalid_arg "AMD has no product of matrices of these sizes"
    in
    let a = nth u 0 and b = nth u 1 and sum = nth u 2 in
    let to_vectors = to_vectors in_scalar in
    ins (dtype u) row (to_vectors sum :: to_vectors a :: to_vectors b :: signs)

  (* Launches

     A launch jumps to the program that a workgroup runs, whose code is as it is
     alone. A program finds its arguments and its thread's index in registers
     that a launch may write: it reads both as if it were started. The system
     alone writes those of its workgroup's index, so its lines that read them
     read scalars past the program's own, two that the launch puts there.

     The program ends the wave, with the threads that did not enter it: a
     workgroup runs one program, so they have no other to run. *)

  (* From which bit a thread finds each index, in [indices_at], in [ttmp 9] and
     in [ttmp 7]. *)
  let of_thread = function Gpu.Thread n -> Some (10 * n) | Block _ -> None
  let of_first = function Gpu.Block 0 -> Some 0 | _ -> None

  let of_others = function
    | Gpu.Block n when n > 0 -> Some (16 * (n - 1))
    | _ -> None

  (* The scalars past the program's own: the two of its workgroup's indices,
     then a pair for where its arguments start. *)
  let past_own prg =
    let indices = Gpu.past ~from:2 ~until:last_scalar prg in
    (indices, Helpers.round_up (indices + 2) 2)

  (* The jump to the program that [u] calls reads where its arguments start,
     then what the program finds in registers. *)
  let enter in_scalar u =
    match Ops.src_without_body u with
    | [] -> u
    | start :: indices ->
        let prg = Ops.body u in
        let past, pair = past_own prg in
        let indices = List.combine (List.map fst (Gpu.indices prg)) indices in
        let start, deps = Ops.with_deps start in
        let start =
          let low = to_scalars in_scalar (extended in_scalar start) in
          Isa.join Dtype.Uint64 ~reg:(Isa.reg ~units:2 pair)
            [ Ops.after low deps; to_scalars in_scalar (word 0L) ]
        in
        (* The register [r], by the row [move], of the indices that [place] puts
           there. *)
        let given r move ~added place =
          let add into (i, x) =
            match place i with
            | None -> into
            | Some 0 when literal into <> None -> x
            | Some at -> added x at into
          in
          let indices = List.fold_left add (word 0L) indices in
          on in_scalar
            ~regs:[ Isa.reg r ]
            Dtype.Uint32 move
            [ Ops.after indices deps ]
        in
        let in_vectors x at into =
          on in_scalar Dtype.Uint32 v_lshl_add_u32 [ x; imm at; into ]
        and in_scalars x at into =
          let x = on in_scalar Dtype.Uint32 s_lshl_b32 [ x; imm at ] in
          on in_scalar Dtype.Uint32 s_or_b32 [ x; into ]
        in
        ins Dtype.Void s_branch
          [
            Lines.code_of u;
            start;
            given (vector 0) v_mov_b32 ~added:in_vectors of_thread;
            given past s_mov_b32 ~added:in_scalars of_first;
            given (past + 1) s_mov_b32 ~added:in_scalars of_others;
          ]

  let own k u =
    let { in_scalar; place; _ } = k in
    match Ops.op u with
    | Op.Param ->
        (* A buffer's is its address, whatever its elements are. *)
        let is_flag = is_bool u && not (in_memory u) in
        let dt =
          if in_memory u then Dtype.Uint64
          else if is_flag then Uint32
          else dtype u
        in
        let w = if is_flag then 8 else bits dt in
        let row = List.assoc (access ~is_signed:(signed dt) w) s_load in
        let x =
          on in_scalar dt [ (None, row) ] [ arguments_at; imm (place u) ]
        in
        Some (if is_flag then not_zero in_scalar ~scalar:true x else x)
    | Op.Special -> Some (index_of in_scalar u)
    | Op.Call when Lines.calls_program u -> Some (enter in_scalar u)
    | Op.Call -> Option.map (estimated in_scalar) (Gpu.seed u)
    | Op.Wmma -> Some (product in_scalar u)
    | Op.Barrier ->
        (* A store or a jump last among a line's sources is a compare it
           reads. *)
        Some (ins Dtype.Void s_barrier_signal [ Ops.after nowhere (Ops.src u) ])
    | Op.Buffer -> Some k.shared.segment
    | _ -> None

  (* Threads that part

     A thread runs while its bit of [exec] is set, and a jump moves all of them.
     Where the condition [c] may differ between threads, those that go on run
     alone. A branch then jumps past its lines when none goes on, and a loop
     jumps back while some do. {!enter} writes the first line of these, [leave]
     the last, {!jump} the [and] and the jump, and {!allocated} the move between
     them. [m] is the threads that came, which the scalar [kept] holds: one that
     no value takes ({!mask_runs}).

     Allocation puts registers back between the [and] and the jump. [exec] is
     still whole there, so that the threads that leave have theirs too.

     Where no thread differs but [c] is a mask, the [and] alone sets [scc], by
     which all of them jump. *)
  (*
   * A branch:                  exec      vcc      kept
   *   s_mov_b32 kept, exec     m                  m
   *   s_and_b32 vcc, exec, c   m         m & c    m
   *   s_mov_b32 exec, vcc      m & c     m & c    m
   *   s_cbranch_execz L        m & c              m
   *   ...                      m & c              m
   * L:                         m & c              m
   *   s_mov_b32 exec, kept     m
   *
   * A loop, [n] being [m] at first, then those still in it:
   *   s_mov_b32 kept, exec     m                  m
   * L:                         n                  m
   *   ...                      n                  m
   *   s_and_b32 vcc, exec, c   n         n & c    m
   *   s_mov_b32 exec, vcc      n & c     n & c    m
   *   s_cbranch_execnz L       n & c              m
   *   s_mov_b32 exec, kept     m
   *
   * A counted loop that may make no trip is a loop in the place of a branch's
   * [...], without the first and the last of its own lines: its threads meet
   * at the branch's.
   *)

  (* The jump to [place] where the boolean [c] holds, or where it fails. *)
  let jump k ~holds c place =
    let by row test = ins Dtype.Void row [ place; test ] in
    let goes_on () =
      let both = List.assoc None s_and_b32 in
      ins Dtype.Void both [ going_on; executing; mask c ]
    in
    let by_flag = if holds then s_cbranch_scc1 else s_cbranch_scc0 in
    if k.in_scalar c then by by_flag (test k.in_scalar c)
    else if not (k.varying c) then by by_flag (goes_on ())
    else by (if holds then s_cbranch_execnz else s_cbranch_execz) (goes_on ())

  let selection sink =
    let varying = Uniform.varying sink in
    let k =
      {
        place = Gpu.places sink;
        shared = Gpu.shared sink;
        varying;
        in_scalar = in_scalar ~varying sink;
      }
    in
    {
      Lines.name = "AMD";
      rows = by_name;
      loaded = loaded k;
      stored = stored k;
      indexed = indexed k;
      reinterpreted;
      computed = computed k;
      jump = jump k;
      own = own k;
    }

  (* Lists

     What scalars have no room for goes to vectors, the same in every thread
     that runs, and one that runs then gives it back. *)

  let scalar_move = List.assoc None s_mov_b32

  let move x r =
    let row =
      match (is_scalar (Isa.rdef x), is_scalar r) with
      | true, true -> scalar_move
      | false, true -> v_readfirstlane_b32
      | _, false -> List.assoc None v_mov_b32
    in
    ins ~regs:[ r ] (dtype x) row [ x ]

  let set : _ Lines.set =
    {
      row_of;
      general = scalar_runs 1;
      choices =
        (fun operand ->
          match operand.Word.kind with
          | Vd units | Vsum units -> vector_runs units
          | Sd units -> scalar_runs units
          | _ -> scalar_runs 1);
      (* Only how many units it has is read from these: where it is, the kernel
         says, and each line that writes it states its file. *)
      buffer_choices = (fun u -> vector_runs (units_of (dtype u) (lanes u)));
      is_read_in_place =
        (fun u ->
          match row_of u with
          | Some { code = { time = Jump; _ }; _ } ->
              not (Lines.calls_program (nth u 1))
          | Some { code = { time = Scalar; _ }; _ } -> dtype u = Dtype.Void
          | Some _ -> false
          | None -> false);
      reserve = Gpu.reserve;
      unit_bytes = Fun.const 4;
      frame_address =
        (fun at -> on (Fun.const true) Dtype.Uint32 v_mov_b32 [ imm at ]);
      move;
    }

  (* Threads

     An access with a gate ({!gate_of}) is one line while registers are
     allocated, so that nothing is moved between those it is made of here. *)

  let set_executing x = ins ~regs:[ executing ] Dtype.Uint32 scalar_move [ x ]

  let allocated u =
    let narrowed (row : row) =
      let srcs = Ops.src_without_body u in
      let own = List.length row.operands - Lines.unread row u in
      match List.drop own srcs with
      | [] -> None
      | [ mask ] ->
          let u = Ops.replace u ~src:(Ops.body u :: List.take own srcs) in
          let narrow = ins Dtype.Void s_and_saveexec_b32 [ going_on; mask ] in
          Some (u, [ narrow; u; set_executing going_on ])
      | _ -> refuse row "it waits for more than its gate"
    in
    match row_of u with
    (* No value takes the register of the arguments' address, so it is moved to
       the program's here, right before the jump. *)
    | Some _ when Ops.src_without_body u <> [] && Lines.calls_program (nth u 1)
      ->
        let start = nth u 2 in
        let moved =
          ins ~regs:[ arguments_at ] Dtype.Uint64 s_add_nc_u64
            [ arguments_at; start ]
        in
        Some (u, [ moved; u ])
    | Some row when row == s_cbranch_execz || row == s_cbranch_execnz ->
        Some (u, [ set_executing going_on; u ])
    | Some row when row == s_barrier_signal ->
        Some (u, [ u; ins Dtype.Void s_barrier_wait [ nowhere ] ])
    | Some ({ code = { time = Load | Store | Shared; _ }; _ } as row) ->
        narrowed row
    | _ -> None

  (* The threads that a branch or a loop parts are kept before it and run again
     after. Their place tells the lines of two branches apart. *)
  let enter place =
    let regs = [ Isa.one_of (mask_runs 1) ] in
    ins ~regs Dtype.Uint32 scalar_move [ executing; place ]

  let spill at r =
    ins Dtype.Void (List.assoc (Frame, B32) scratch_store) [ r; imm at ]

  let fill at r =
    ins ~regs:[ r ] (dtype r) (List.assoc (Frame, B32) scratch_load) [ imm at ]

  let framed ctx lines =
    Gpu.frame ctx @ lines @ [ ins Dtype.Void s_endpgm [ nowhere ] ]

  (* The registers that an operand of [kind] is, where it is some. *)
  let units_of_kind = function
    | Vd n | Vsum n | V n | Factor n | Sd n | S n -> Some n
    | Src n | Negated n | Ssrc n -> Some n
    | Base -> Some 2
    | Maskd | Mask -> Some 1
    | _ -> None

  (* A value of another width than its operand's would be read in part, or with
     its neighbour. *)
  let arguments ~label (row : row) srcs =
    let srcs =
      match (row.operands, srcs) with
      | { Word.kind = Vsum _; _ } :: _, u :: a :: b :: signs ->
          u :: a :: b :: u :: signs
      | _ -> srcs
    in
    let of_node kind u =
      match kind with
      | Target -> Label (label u)
      | _ when not (Ops.is_literal u) -> (
          let r = Isa.rdef u in
          let slot = (Ops.param_arg_of r).slot in
          match units_of_kind kind with
          | Some n when slot <> null && Isa.units r <> n ->
              refuse row
                (strf "an operand of %d registers is given %d" n (Isa.units r))
          | _ -> Register slot)
      | _ when Dtype.is_float (dtype u) ->
          Real (Dtype.Value.to_float (Ops.vmin u))
      | _ -> Immediate (Int64.to_int (integer u))
    in
    let argument { Word.kind; _ } = function
      | [] -> None
      | u :: srcs -> Some (of_node kind u, srcs)
    in
    Lines.arguments argument row srcs

  let entered place lines =
    let past, _ = past_own (Ops.body place) in
    let given = function
      | Register r when r = ttmp 9 -> Register past
      | Register r when r = ttmp 7 -> Register (past + 1)
      | arg -> arg
    in
    let line = function
      | Ins (row, args) -> Ins (row, List.map given args)
      | (Mark _ | Align _ | Data _) as line -> line
    in
    List.map line lines

  let joins prg =
    let is_barrier u =
      match row_of u with Some row -> row == s_barrier_signal | None -> false
    in
    let may_have = Gpu.may_have ~is_barrier prg in
    let _, pair = past_own prg in
    let vectors =
      Gpu.past ~from:(vector 0) ~until:(vector 256) prg - vector 0
    in
    fun ~threads ->
      pair + 2 <= last_scalar
      && vectors <= Rig_amd_abi.Code_object.max_vectors ~threads
      && may_have ~threads

  let listing = Lines.listing ~entered ~row_of ~arguments

  let asm prg lines =
    let group_segment = Gpu.bytes Local lines in
    let private_segment = Gpu.bytes Private lines in
    let lines = listing lines in
    let processor =
      match Ops.arg prg with
      | Ops.Program info -> info.target.arch
      | _ -> invalid_arg "no program"
    in
    let entry =
      {
        Rig_amd_abi.Code_object.vectors = vectors lines;
        group_segment;
        private_segment;
        args = Gpu.argument_sizes prg;
      }
    in
    Rig_amd_abi.Code_object.of_code ~processor ~name:Compiled_text.symbol entry
      (assemble (settle lines))

  let isa =
    let files threads =
      let past = vector (Rig_amd_abi.Code_object.max_vectors ~threads) in
      let is_held r = (Ops.param_arg_of r).slot < past in
      let registers = List.filter is_held (vector_runs 1) in
      let vectors = { Isa.registers; overflow = Frame } in
      let scalars =
        { Isa.registers = scalar_runs 1; overflow = Into vectors }
      in
      let masks = { Isa.registers = mask_runs 1; overflow = Refused } in
      [ masks; scalars; vectors ]
    in
    Lines.isa ~reads_lanes:false ~selection ~allocated ~guards:true
      ~meeting:(Some { enter; leave = set_executing; waits = false })
      ~files ~spill ~fill ~framed ~joins ~asm set

  (* No line computes bfloat16 or floats of 8 bits. A conversion to the latter
     keeps an infinity that the instructions for it would lose. *)
  let extra_matcher =
    let emulated = Dtype.Bfloat16 :: Dtype.fp8_ocp in
    (* No line converts 64 bits to a float32: it goes through a float64, and is
       rounded once. *)
    let stepped =
      let of_long = Ops.Upat.var ~dtype:Dtype.[ Int64; Uint64 ] "x" in
      Ops.Pattern_matcher.v (fun () ->
          [
            Ops.Pattern_matcher.rule
              (Ops.Upat.op ~dtype:[ Dtype.Float32 ] ~src:[ of_long ] Op.Cast)
              (fun m ->
                let x = Decomp_dtype.narrow (m "x") Dtype.Float64 in
                Some (Ops.cast x Dtype.Float32));
          ])
    in
    (* A negation flips the sign alone, of a NaN too. *)
    let negated =
      Ops.Pattern_matcher.v (fun () ->
          [
            Ops.Pattern_matcher.rule
              (Ops.Upat.op ~dtype:emulated ~name:"u" Op.Neg) (fun m ->
                Some (negate_bits (m "u")));
          ])
    in
    let narrowed =
      let of_float32 dt =
        let open Ops in
        Pattern_matcher.rule
          (Upat.op ~dtype:[ dt ]
             ~src:[ Upat.var ~dtype:[ Dtype.Float32 ] "x" ]
             Op.Cast)
          (fun m ->
            let bits = bitcast (m "x") Dtype.Uint32 in
            Some (bitcast (Decomp_dtype.f2f bits Dtype.Float32 dt) dt))
      in
      Ops.Pattern_matcher.v (fun () -> List.map of_float32 Dtype.fp8_ocp)
    in
    Ops.Pattern_matcher.concat
      [
        Cstyle.pm_defined_shift;
        negated;
        Decomp_dtype.pm_through_float32 [ Dtype.Float16 ];
        stepped;
        Cstyle.create_non_native_float_pats emulated;
        Cstyle.pm_manual_bf16_cast;
        narrowed;
        pm_stacked_lanes;
      ]

  (* The registers the heuristic lets a thread's values hold
     ({!Renderer.t.thread_registers}): the most that a thread of any workgroup
     has, past which its values go to its frame. The heuristic asks before a
     workgroup has a size, and a thread of one past 320 threads has fewer, 96 at
     1,024. *)
  let thread_registers = Rig_amd_abi.Code_object.max_vectors ~threads:1

  let renderer (target : Helpers.Target.t) =
    if not (List.mem target.arch [ "gfx1200"; "gfx1201" ]) then
      failwith
        (strf
           "kernels in AMD instructions need a gfx1200 or a gfx1201, and this \
            one is %s: comgr compiles for it once GPU_RENDERERS is unset"
           target.arch);
    let render lines =
      let (Settled lines) = settle (listing lines) in
      print lines
    in
    Amd_plan.renderer ~name:"AMD" ~thread_registers ~launch_members:64
      ~extra_matcher ~seeds:Gpu.seeds ~code_for_op:Gpu.code_for_op ~render ~isa
      ~compiler:(Renderer.Compiler.none "AMD")
      target
end

let made = Helpers.Memo.create ()
let set () = Helpers.Memo.get made () (fun () -> (module Make () : S))

let rows () =
  let (module Set) = set () in
  Set.rows

let settle lines =
  let (module Set) = set () in
  Set.settle lines

let renderer target =
  let (module Set) = set () in
  Set.renderer target
