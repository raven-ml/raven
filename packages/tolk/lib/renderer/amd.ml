(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Listing

let strf = Printf.sprintf

(* Instructions *)

type kind =
  | Vd of int
  | V of int
  | Sd of int
  | S of int
  | Maskd
  | Mask
  | Src of int
  | Float_src of int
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

type part =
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

type row = (kind, part) Word.row

type arg =
  | Register of int
  | Minus of int
  | Immediate of int
  | Real of float
  | Label of int

type line = (kind Word.operand, part Word.code, arg) Listing.line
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
    | (Vd count | Sd count), Register n ->
        let written = named count n in
        ((if row.tied then written @ reads else reads), written @ writes)
    | Maskd, Register n -> (reads, named 1 n @ writes)
    | (V count | S count | Src count | Ssrc count | Factor count), Register n
    | Float_src count, (Register n | Minus n) ->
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

(* Waits *)

(* What lines may leave unfinished, by what says that it is over: a counter for
   each of the first three, a field of [s_wait_alu] for each of the next, and
   for sums, that any other vector line has started. *)
type queue =
  | Loads
  | Accesses (* Of shared memory. *)
  | Scalar_loads
  | Scalar_results
  | Mask_results
  | Vcc_results
  | Sums

let queues =
  [
    Loads;
    Accesses;
    Scalar_loads;
    Scalar_results;
    Mask_results;
    Vcc_results;
    Sums;
  ]

(* Whether its lines are over in their order. *)
let is_ordered = function Loads | Accesses -> true | _ -> false

(* The registers of [writes] that a line of [part] leaves in a queue, or [None]
   if it does not join it. *)
let left_in queue part writes ~is_read =
  let some = function [] -> None | registers -> Some registers in
  let is_vcc n = n / 2 = vcc / 2 in
  match (part, queue) with
  | Load, Loads | Shared, Accesses | Scalar_load, Scalar_loads | Product, Sums
    ->
      Some writes
  | Scalar, Scalar_results -> some (List.filter is_read writes)
  | Vector, (Mask_results | Vcc_results) ->
      let is_of_queue n = is_read n && is_vcc n = (queue = Vcc_results) in
      some (List.filter is_of_queue writes)
  | _ -> None

(* Whether a line of [part] waits for the register [n] that an earlier one left
   in a queue. The processor itself has a memory line wait for the scalars of
   its address, and a scalar line for what vector lines write. *)
let is_due part ~reads ~writes n = function
  | Loads | Accesses | Scalar_loads ->
      List.mem_assoc n reads || List.mem_assoc n writes
  | Scalar_results ->
      (is_computed part || part = Scalar) && List.mem_assoc n reads
  | Mask_results | Vcc_results -> is_computed part && List.mem_assoc n reads
  | Sums ->
      let is_factor = function r, Factor _ -> r = n | _ -> false in
      List.exists is_factor reads

(* Whether nothing in a queue is unfinished once a line of [part] has
   started. *)
let ends part = function
  | Sums -> is_computed part
  | Loads | Accesses -> part = Barrier
  | _ -> false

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
    | Minus _ | Label _ -> refuse_kind row
  in
  match (kind, arg) with
  | (Vd count | V count | Factor count), Register n -> vectors count n
  | Sd count, Register n ->
      let is_scalar = row.Listing.code.Word.time = Scalar in
      scalars count n ~others:(if is_scalar then [ zero_to_exec ] else [])
  | S count, Register n -> scalars count n
  | (Maskd | Mask), Register n when n <> vcc + 1 -> scalars 1 n ~others:[ zero ]
  | Base, Register n -> scalars 2 n ~others:[ set_before ] / 2
  | Float_src count, Minus n -> source count (Register n) lor (1 lsl 9)
  | Ssrc _, Register n when is_vector n -> refuse_kind row
  | (Src count | Float_src count | Ssrc count), _ -> source count arg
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
  let part = row.code.time in
  let add taken { Word.kind; _ } arg =
    match (kind, arg) with
    | (Src n | Float_src n | Ssrc n), (Register r | Minus r)
      when not (is_vector r || r = null) ->
        (r, n) :: taken
    | Mask, Register r when r <> null -> (r, 1) :: taken
    | (Literal _ | High_half), _ -> (literal, 1) :: taken
    | _ -> taken
  in
  let taken = List.sort_uniq compare (fold_args add [] row args) in
  if is_computed part && List.length taken > 2 then
    refuse row "it reads more than two scalars and literals";
  match args with
  | d :: _ :: _ :: sum :: _ when part = Product ->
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
  | (Vd _ | V _ | Factor _) when Word.width operand = 8 ->
      Some (Register (vector bits))
  | Vd _ | V _ | Factor _ ->
      if is_vector bits then Some (Register bits) else None
  | Sd _ | S _ | Maskd | Mask -> Some (Register bits)
  | Base -> Some (Register (2 * bits))
  | Src _ | Ssrc _ -> source bits
  | Float_src _ -> (
      let negated = bits lsr 9 = 1 in
      match source (bits land 0x1ff) with
      | Some (Register n) when negated -> Some (Minus n)
      | _ when negated -> None
      | arg -> arg)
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
    | Minus n -> add "-%s" (register_name count n)
    | Immediate n -> add "%d" n
    | Real v -> add "%.1f" v
    | Label _ -> refuse_kind row
  in
  match (kind, arg) with
  | (Vd count | V count | Factor count | Sd count | S count), Register n ->
      add_source count (Register n)
  | (Maskd | Mask), Register _ -> add_source 1 arg
  | Base, Register _ -> add_source 2 arg
  | (Src count | Float_src count | Ssrc count), _ -> add_source count arg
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
  | Vd n | V n | Factor n -> sized "v" n
  | Sd n | S n -> sized "s" n
  | Maskd | Mask -> "mask"
  | Src n | Float_src n -> sized "src" n
  | Ssrc n -> sized "ssrc" n
  | Base -> "s64"
  | Literal _ | High_half -> "literal"
  | Displacement | Offset _ -> "offset"
  | Signed_factors -> "signs"
  | Count -> "count"
  | Waited -> "parts"
  | Target -> "label"

module type S = sig
  val rows : row list
  val settle : line list -> settled
end

(* The rows are made when a kernel first asks for them, as arm64's are. *)
module Make () : S = struct
  let bit n = (n, 1, 1)
  let field at n v = (at, n, v)
  let operand kind place = { Word.kind; places = [ place ] }

  let row ?tied mnemonic part bytes fixed operands =
    Listing.row ?tied ~kind:kind_name mnemonic operands
      { Word.bytes; fixed; time = part }

  (* Instructions that compute

     A format has a word of [bytes], and the place of its [i]th source at
     [source i]. A source that is a literal says so there and follows the
     word. *)

  type format = {
    part : part;
    bytes : int;
    source : int -> int * int;
    fixed : int -> (int * int * int) list; (* By the opcode. *)
  }

  let compute ?tied format mnemonic opcode results sources =
    let is_literal = function Literal _ | High_half -> true | _ -> false in
    let operand_at i kind =
      let after = 8 * format.bytes in
      match kind with
      | Literal bits -> operand kind (after, bits)
      | High_half -> operand kind (after, 32)
      | Float_src _ -> { Word.kind; places = [ format.source i; (61 + i, 1) ] }
      | _ -> operand kind (format.source i)
    in
    let named i kind =
      let at, n = format.source i in
      if is_literal kind then [ field at n literal ] else []
    in
    let bytes =
      if List.exists is_literal sources then format.bytes + 4 else format.bytes
    in
    row ?tied mnemonic format.part bytes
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
    { part = Scalar; bytes = 4; source = (fun i -> (8 * i, 8)); fixed }

  let sop1 = scalar_format (fun n -> [ field 23 9 0x17d; field 8 8 n ])
  let sop2 = scalar_format (fun n -> [ field 30 2 2; field 23 7 n ])
  let sopc = scalar_format (fun n -> [ field 23 9 0x17e; field 16 7 n ])
  let sd count = [ operand (Sd count) (16, 7) ]

  let s_mov_b32 =
    or_literal [ 0 ] [ Ssrc 1 ] (compute sop1 "s_mov_b32" 0x00 (sd 1))

  let s_mov_b64 = compute sop1 "s_mov_b64" 0x01 (sd 2) [ Ssrc 2 ]

  let narrow mnemonic opcode =
    or_literal [ 1 ] [ Ssrc 1; Ssrc 1 ] (compute sop2 mnemonic opcode (sd 1))

  let wide ?(second = 2) mnemonic opcode =
    compute sop2 mnemonic opcode (sd 2) [ Ssrc 2; Ssrc second ]

  (* [d, a, b] is [a] where [scc] holds and [b] elsewhere. *)
  let s_cselect_b32 = narrow "s_cselect_b32" 0x30
  let s_cselect_b64 = wide "s_cselect_b64" 0x31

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
  let s_mul_hi_u32 = narrow "s_mul_hi_u32" 0x2d
  let s_mul_hi_i32 = narrow "s_mul_hi_i32" 0x2e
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

  let vector_format bytes source fixed = { part = Vector; bytes; source; fixed }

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

  let v_readlane_b32 =
    compute vop3 "v_readlane_b32" 0x360
      [ operand (Sd 1) (0, 7) ]
      [ V 1; Ssrc 1 ]

  let v_writelane_b32 =
    compute ~tied:true vop3 "v_writelane_b32" 0x361 (vd3 1) [ Ssrc 1; Ssrc 1 ]

  (* Of one source, by the registers written, then those read. *)
  let unary ?(into = 1) ?(from = 1) mnemonic opcode =
    compute vop1 (mnemonic ^ "_e32") opcode (vd into) [ Src from ]

  (* Of 16 bits. *)
  let unary_half mnemonic opcode =
    compute vop3 (mnemonic ^ "_e64") (0x180 + opcode) (vd3 1) [ Src 1 ]

  let v_not_b32 = unary "v_not_b32" 0x37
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

  let binary ?(source = Src 1) ?(count = 1) ?literal mnemonic opcode =
    {
      long =
        compute vop3 (mnemonic ^ "_e64") (0x100 + opcode) (vd3 count)
          [ source; source ];
      short =
        or_literal ?literal [ 0 ] [ Src count; V count ]
          (compute vop2 (mnemonic ^ "_e32") opcode (vd count));
    }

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
  let v_mul_hi_u32 = two "v_mul_hi_u32" 0x32d
  let v_mul_hi_i32 = two "v_mul_hi_i32" 0x32e
  let v_mad_u32_u24 = three "v_mad_u32_u24" 0x20b
  let v_bfe_u32 = three "v_bfe_u32" 0x210
  let v_bfe_i32 = three "v_bfe_i32" 0x211
  let v_lshl_add_u32 = three "v_lshl_add_u32" 0x246
  let v_add3_u32 = three "v_add3_u32" 0x255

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

  let v_add_f32 = binary ~source:(Float_src 1) "v_add_f32" 0x03
  let v_mul_f32 = binary ~source:(Float_src 1) "v_mul_f32" 0x08
  let binary_f64 = binary ~source:(Float_src 2) ~count:2 ~literal:High_half
  let v_add_f64 = binary_f64 "v_add_f64" 0x02
  let v_mul_f64 = binary_f64 "v_mul_f64" 0x06

  let half mnemonic opcode =
    or_literal ~literal:(Literal 16) [ 1 ]
      [ Float_src 1; Float_src 1 ]
      (compute vop3 mnemonic opcode (vd3 1))

  let v_add_f16 = half "v_add_f16_e64" 0x132
  let v_mul_f16 = half "v_mul_f16_e64" 0x135

  let fma ?literal ?(count = 1) mnemonic opcode =
    let source = Float_src count in
    or_literal ?literal [ 1; 2 ] [ source; source; source ]
      (compute vop3 mnemonic opcode (vd3 count))

  let v_fma_f16 = fma ~literal:(Literal 16) "v_fma_f16" 0x248
  let v_fma_f32 = fma "v_fma_f32" 0x213
  let v_fma_f64 = fma ~literal:High_half ~count:2 "v_fma_f64" 0x214

  (* [d, a, b]: the two nearest, [a]'s in the low byte. They have no field to
     negate a source, though an assembler takes one. *)
  let pack mnemonic opcode =
    compute vop3 mnemonic opcode (vd3 1) [ Src 1; Src 1 ]

  let v_cvt_pk_fp8_f32 = pack "v_cvt_pk_fp8_f32" 0x369
  let v_cvt_pk_bf8_f32 = pack "v_cvt_pk_bf8_f32" 0x36a

  (* [m, a, b]: [m] is the mask of the threads where it holds, with zeros for
     those that do not run. [Ne] holds for a NaN, and the others do not. *)
  type relation = Lt | Eq | Ne

  let relations = [ Lt; Eq; Ne ]

  let compares ?(is_float = false) name opcode row =
    family relations (fun relation ->
        let relation, n =
          match relation with
          | Lt -> ("lt", 1)
          | Eq -> ("eq", 2)
          | Ne -> if is_float then ("neq", 13) else ("ne", 5)
        in
        let mnemonic = strf "v_cmp_%s_%s_e64" relation name in
        row (compute vop3 mnemonic (opcode + n) [ mask ]))

  let float_compares ~literal count name opcode =
    compares ~is_float:true name opcode
      (or_literal ~literal [ 1 ] [ Float_src count; Float_src count ])

  let v_cmp_f16 = float_compares ~literal:(Literal 16) 1 "f16" 0x00
  let v_cmp_f32 = float_compares ~literal:(Literal 32) 1 "f32" 0x10
  let v_cmp_f64 = float_compares ~literal:High_half 2 "f64" 0x20
  let v_cmp_i32 = compares "i32" 0x40 (or_literal [ 1 ] [ Src 1; Src 1 ])
  let v_cmp_u32 = compares "u32" 0x48 (or_literal [ 1 ] [ Src 1; Src 1 ])
  let v_cmp_i64 = compares "i64" 0x50 (or_literal [] [ Src 2; Src 2 ])
  let v_cmp_u64 = compares "u64" 0x58 (or_literal [] [ Src 2; Src 2 ])

  (* [d, a, b, c] adds to [c] the products of the pairs, or fours, of [a] and
     [b]. The bits of the factors of 8 bits say which are signed. *)
  let signed_factors =
    { Word.kind = Signed_factors; places = [ (61, 1); (62, 1) ] }

  let with_signs (row : row) =
    { row with operands = row.operands @ [ signed_factors ] }

  let dot mnemonic opcode =
    compute vop3p mnemonic opcode (vd3 1) [ V 1; V 1; Src 1 ]

  let v_dot2_f32_f16 = dot "v_dot2_f32_f16" 0x13
  let v_dot2_f32_bf16 = dot "v_dot2_f32_bf16" 0x1a
  let v_dot4_i32_iu8 = with_signs (dot "v_dot4_i32_iu8" 0x16)

  (* The same for matrices: entry [i, j] of 16 by 16, over 16 elements. *)
  let product sum factor opcode ~sums ~factors =
    compute
      { vop3p with part = Product }
      (strf "v_wmma_%s_16x16x16_%s" sum factor)
      opcode (vd3 sums)
      [ Factor factors; Factor factors; V sums ]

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

  let s_load_b256 = scalar_load "b256" 8 0x03
  let s_load_b512 = scalar_load "b512" 16 0x04

  (* The address of global memory is a vector of 64 bits, or one of 32 added to
     a scalar one of 64. That of the frame is a vector of 32, or the offset
     alone, which is then not negative. *)
  type address = Wide | Based | Frame_at | Frame

  (* [load data] is [d, vector, scalar, offset] and [store data] is [vector,
     data, scalar, offset], less the parts that the address does not have. The
     text says [off] for those: after the mnemonic, or before the offset. *)
  let access part mnemonic opcode address data =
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
      if part = Load then (Some data, vector) else (vector, Some data)
    in
    let off operand text = if operand = None then text else "" in
    let after = off second "off, " ^ off scalar "off, " in
    let signed = address <> Frame in
    row
      (mnemonic ^ off first " off,")
      part 12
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
    let compares = List.concat_map (fun family -> all (List.map snd family)) in
    List.concat
      [
        all [ s_mov_b32; s_cselect_b32; s_add_co_u32; s_sub_co_u32 ];
        all [ s_lshl_b32; s_lshr_b32; s_ashr_i32; s_and_b32; s_or_b32 ];
        all [ s_xor_b32; s_and_not1_b32; s_bfe_u32; s_bfe_i32; s_mul_i32 ];
        all [ s_mul_hi_u32; s_mul_hi_i32 ];
        all [ s_cmp_lt_i32; s_cmp_eq_u32; s_cmp_lg_u32; s_cmp_lt_u32 ];
        [ s_mov_b64; s_cselect_b64; s_lshl_b64; s_lshr_b64; s_ashr_i64 ];
        [ s_and_b64; s_or_b64; s_xor_b64; s_add_nc_u64; s_sub_nc_u64 ];
        [ s_mul_u64; s_cmp_eq_u64; s_cmp_lg_u64; s_and_saveexec_b32; nop ];
        all [ v_mov_b32; v_cndmask_b32 ];
        [ v_readfirstlane_b32; v_readlane_b32; v_writelane_b32; v_not_b32 ];
        [ v_cvt_f32_i32; v_cvt_f32_u32; v_cvt_u32_f32; v_cvt_i32_f32 ];
        [ v_cvt_i32_f64; v_cvt_f64_i32; v_cvt_u32_f64; v_cvt_f64_u32 ];
        [ v_cvt_f32_f64; v_cvt_f64_f32; v_cvt_f32_fp8; v_cvt_f32_bf8 ];
        [ v_trunc_f32; v_trunc_f64; v_rcp_f32; v_rsq_f32; v_rcp_f64 ];
        [ v_rsq_f64; v_cvt_f16_f32; v_cvt_f32_f16; v_trunc_f16 ];
        both [ v_lshlrev_b32; v_lshrrev_b32; v_ashrrev_i32; v_and_b32 ];
        both [ v_or_b32; v_xor_b32; v_add_nc_u32; v_sub_nc_u32 ];
        both [ v_add_f32; v_mul_f32; v_add_f64; v_mul_f64 ];
        all [ v_mul_lo_u32; v_mul_hi_u32; v_mul_hi_i32; v_mad_u32_u24 ];
        all [ v_bfe_u32; v_bfe_i32; v_lshl_add_u32; v_add3_u32 ];
        all [ v_add_co_u32; v_sub_co_u32; v_add_co_ci_u32; v_sub_co_ci_u32 ];
        all [ v_mad_co_u64_u32; v_mad_co_i64_i32; v_add_f16; v_mul_f16 ];
        all [ v_fma_f16; v_fma_f32; v_fma_f64 ];
        [ v_lshlrev_b64; v_lshrrev_b64; v_ashrrev_i64 ];
        [ v_cvt_pk_fp8_f32; v_cvt_pk_bf8_f32 ];
        compares [ v_cmp_f16; v_cmp_f32; v_cmp_f64; v_cmp_i32; v_cmp_u32 ];
        compares [ v_cmp_i64; v_cmp_u64 ];
        [ v_dot2_f32_f16; v_dot2_f32_bf16; v_dot4_i32_iu8 ];
        [ v_wmma_f32_f16; v_wmma_f32_bf16; v_wmma_f16_f16; v_wmma_bf16_bf16 ];
        [ v_wmma_i32_iu8; v_wmma_f32_fp8; v_wmma_f32_bf8 ];
        all [ s_load ];
        [ s_load_b256; s_load_b512 ];
        all [ global_load; global_store; scratch_load; scratch_store ];
        all [ ds_load; ds_store ];
        [ s_branch; s_cbranch_scc0; s_cbranch_scc1; s_cbranch_execz ];
        [ s_cbranch_execnz; s_barrier_signal; s_barrier_wait; s_endpgm ];
        [ wait_loads; wait_stores; wait_shared ];
        [ wait_scalar_loads; wait_computed ];
      ]

  (* Settling *)

  (* The most that a wait may leave in a queue: its field has 6 bits, and 63
     there waits for nothing. *)
  let most_left = 62

  (* Lines that wait until each queue has no more than it is given with. *)
  let waits left =
    let counted =
      [
        (Loads, wait_loads);
        (Accesses, wait_shared);
        (Scalar_loads, wait_scalar_loads);
      ]
    in
    (* The fields of [s_wait_alu], whose ones wait for nothing. *)
    let fields =
      [
        (Scalar_results, 0x0001); (Vcc_results, 0x0002); (Mask_results, 0x0e00);
      ]
    in
    let count (queue, row) =
      let wait n = Ins (row, [ Immediate (min n most_left) ]) in
      Option.map wait (List.assoc_opt queue left)
    in
    let clear bits (queue, field) =
      if List.mem_assoc queue left then bits land lnot field else bits
    in
    let bits = List.fold_left clear 0xffff fields in
    List.filter_map count counted
    @ (if bits = 0xffff then [] else [ Ins (wait_computed, [ Immediate bits ]) ])
    @ if List.mem_assoc Sums left then [ Ins (nop, []) ] else []

  (* A barrier lets no thread pass before the others' accesses are made. *)
  let before_barrier =
    List.map
      (fun row -> Ins (row, [ Immediate 0 ]))
      [ wait_loads; wait_stores; wait_shared ]

  let settle lines =
    let is_read = read_by_vectors lines in
    (* Each queue has the registers of the lines in it, the newest first. A wait
       for one leaves the lines newer than it, or none where they are over in
       any order. *)
    let wait is_due (queue, lines) =
      match List.find_index (List.exists (fun n -> is_due n queue)) lines with
      | None -> ((queue, lines), None)
      | Some newer ->
          let left = if is_ordered queue then newer else 0 in
          ((queue, List.take left lines), Some (queue, left))
    in
    let settle_line unfinished line =
      let part, reads, writes =
        match line with
        | Mark _ | Align _ | Data _ -> (Jump, [], [])
        | Ins ((row : row), args) ->
            let reads, writes = registers row args in
            let part = row.code.time in
            if part = Wait then refuse row "the lines wait already";
            (part, reads, writes)
      in
      (* Any line may come after a label or a jump. *)
      let is_due n queue = part = Jump || is_due part ~reads ~writes n queue in
      let unfinished, left = List.split (List.map (wait is_due) unfinished) in
      let add (queue, lines) =
        let lines = if ends part queue then [] else lines in
        match left_in queue part (List.map fst writes) ~is_read with
        | None -> (queue, lines)
        | Some [] when lines = [] -> (queue, [])
        | Some registers -> (queue, registers :: lines)
      in
      let before = if part = Barrier then before_barrier else [] in
      ( List.map add unfinished,
        waits (List.filter_map Fun.id left) @ before @ [ line ] )
    in
    let empty = List.map (fun queue -> (queue, [])) queues in
    Settled (List.concat (snd (List.fold_left_map settle_line empty lines)))
end

let made = Helpers.Memo.create ()
let set () = Helpers.Memo.get made () (fun () -> (module Make () : S))

let rows () =
  let (module Set) = set () in
  Set.rows

let settle lines =
  let (module Set) = set () in
  Set.settle lines
