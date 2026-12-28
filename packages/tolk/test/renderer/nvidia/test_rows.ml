(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What each row computes, by its mnemonic, on a GPU. *)

open Windtrap
open Tolk
open Nvidia
open Listings
open On_gpu
open Row_cases

(* Each thread computes every case on three words of 64 bits of its own, [a],
   [b] and [c], in the registers of those names. A case leaves its result in [d]
   and the register after it, which start as zeros. *)

let threads = 64
let a = r 4
let b = r 6
let c = r 8
let d = r 12
let d_high = r 13
let spare = r 16
let shared_at = r 18
let frame_at = r 19
let memory_at = r 20
let each l f = List.concat_map f l

(* What a row reads of 64 bits: an immediate or a constant is [value], of which
   [immediate] is what the immediate says. A NaN is any other. *)
type format = {
  place : int; (* where its constant is *)
  value : int64;
  immediate : int;
  negate : int64 -> int64;
  to_float : int64 -> float; (* to compare results that may be off *)
}

let constants_at = params_at + 24

(* A negated integer is its complement and one, so that a sum has its carry. *)
let integer =
  let value = 0x0123_4567_89ab_cdefL in
  {
    place = constants_at;
    value;
    immediate = Int64.to_int (low value);
    negate = (fun x -> Int64.succ (low (Int64.lognot x)));
    to_float = (fun _ -> 0.);
  }

let inverted = { integer with negate = (fun x -> low (Int64.lognot x)) }

let float place dt =
  let value = to_bits dt 1.5 in
  {
    place = constants_at + (8 * place);
    value;
    immediate = Int64.to_int (if dt = Dtype.Float64 then high value else value);
    negate = (fun x -> to_bits dt (-.of_bits dt x));
    to_float = of_bits dt;
  }

let f64 = float 1 Float64
let f32 = float 2 Float32
let f16 = float 3 Float16
let bf16 = float 4 Bfloat16
let constants = [ integer; f64; f32; f16; bf16 ]

(* What the rows of one mnemonic compute: [f] gives the bits of the result from
   those of the sources, in the order of the text, each negated as the row says.
   [counts] are the immediates of 32 bits it is tried with, or its [sources]'
   alone. *)
type rule = {
  sources : format;
  result : format;
  counts : int list;
  error : float; (* what an estimate may be off by, relative *)
  f : int64 list -> int64;
}

let rule ?result ?counts ?(error = 0.) sources f =
  {
    sources;
    result = Option.value ~default:sources result;
    counts = Option.value ~default:[] counts;
    error;
    f;
  }

(* Where a comparison holds, given the order of its two sides. *)
let holds comparison order =
  match Int64.to_int comparison land 7 with
  | 1 -> order < 0
  | 2 -> order = 0
  | 3 -> order <= 0
  | 4 -> order > 0
  | 5 -> order <> 0
  | _ -> order >= 0

let float_holds x y comparison =
  if Float.is_nan x || Float.is_nan y then Int64.to_int comparison > 7
  else holds comparison (Float.compare (x +. 0.) (y +. 0.))

(* Bit [4x + 2y + z] of [table], for each bit of the three. *)
let by_table ~bits x y z table =
  let bit n v = Int64.to_int (Int64.shift_right_logical v n) land 1 in
  let at n = (4 * bit n x) + (2 * bit n y) + bit n z in
  let add acc n =
    Int64.logor acc (Int64.shift_left (Int64.of_int (bit (at n) table)) n)
  in
  List.fold_left add 0L (List.init bits Fun.id)

(* A comparison and a boolean: both hold, or either. *)
let joined compared =
  let by join = quaternary (fun x y c how -> join (compared x y how) c) in
  [ ("and", by Int64.logand); ("or", by Int64.logor) ]

let integer_rules =
  let open Int64 in
  let sum3 x y z = low (add (add x y) z) in
  let wide widen x y z = add (mul (widen x) (widen y)) z in
  let compared widen x y how =
    of_bool (holds how (Int64.compare (widen x) (widen y)))
  in
  let compare_by widen = ternary (compared widen) in
  let extremum widen is_chosen =
    let choose x y =
      let order = Int64.compare (widen x) (widen y) in
      low (if is_chosen order then x else y)
    in
    rule integer (binary choose)
  in
  let least order = order < 0 and greatest order = order > 0 in
  let joined_by of_type widen =
    let named (join, f) =
      (Printf.sprintf "isetp.%s.%s" join of_type, rule integer f)
    in
    List.map named (joined (compared widen))
  in
  (* The low halves' comparison decides where the high ones are equal. *)
  let compare_high widen =
    quaternary (fun x y lower how ->
        let order = Int64.compare (widen x) (widen y) in
        if order = 0 then lower else of_bool (holds how order))
  in
  let take_byte x y n =
    logand (shift_right_logical (if n < 4 then x else y) (8 * (n land 3))) 0xffL
  in
  let permute x places y =
    let byte at =
      let n = Stdlib.((to_int places lsr (4 * at)) land 7) in
      shift_left (take_byte x y n) (8 * at)
    in
    List.fold_left logor 0L (List.map byte [ 0; 1; 2; 3 ])
  in
  let extend x count =
    let n = 64 - to_int count in
    low (shift_right (shift_left x n) n)
  in
  [
    ("mov", rule integer (unary low));
    ("sel", rule integer (ternary (fun x y p -> low (if p = 1L then x else y))));
    ("iadd3", rule integer (ternary sum3));
    ("iadd.co", rule integer (binary add));
    ("iadd.x", rule inverted (ternary sum3));
    ("imad", rule integer (ternary (fun x y z -> low (add (mul x y) z))));
    ("imad.wide.u32", rule integer (ternary (wide low)));
    ("imad.wide.s32", rule integer (ternary (wide signed)));
    ("lop3", rule integer (quaternary (by_table ~bits:32)));
    ( "lop3.ne",
      let set l = of_bool (quaternary (by_table ~bits:32) l <> 0L) in
      rule integer set );
    ("sgxt", rule integer ~counts:[ 1; 9; 31 ] (binary extend));
    ("prmt", rule integer (ternary permute));
    ("plop3", rule integer (quaternary (by_table ~bits:1)));
    ("isetp.u32", rule integer (compare_by low));
    ("isetp.s32", rule integer (compare_by signed));
    ("imnmx.min.u32", extremum low least);
    ("imnmx.min.s32", extremum signed least);
    ("imnmx.max.u32", extremum low greatest);
    ("imnmx.max.s32", extremum signed greatest);
    ("isetp.ex.u32", rule integer (compare_high low));
    ("isetp.ex.s32", rule integer (compare_high signed));
  ]
  @ joined_by "u32" low @ joined_by "s32" signed

let shift_rules =
  let open Int64 in
  let counts = [ 0; 1; 31; 32; 33; 63; 64; 1 lsl 31 ] in
  let rule name ~bits f =
    let shift x count y =
      let count = low count in
      f (logor (low x) (on_high y)) (to_int (min count (of_int bits)))
    in
    (name, rule integer ~counts (ternary shift))
  in
  let left x n = if n = 64 then 0L else shift_left x n in
  let right x n = if n = 64 then 0L else shift_right_logical x n in
  let right_signed x n = shift_right x (Stdlib.min n 63) in
  [
    rule "shf.l.u32" ~bits:32 (fun x n -> low (left (low x) n));
    rule "shf.l.u64.hi" ~bits:64 (fun x n -> high (left x n));
    rule "shf.r.u64" ~bits:64 (fun x n -> low (right x n));
    rule "shf.r.s64" ~bits:64 (fun x n -> low (right_signed x n));
    rule "shf.r.u32.hi" ~bits:32 (fun x n -> right (high x) n);
    rule "shf.r.s32.hi" ~bits:32 (fun x n ->
        low (right_signed (signed (high x)) n));
  ]

let float_rules =
  (* A result of 16 bits is in both halves. *)
  let arithmetic format dt ~add ~mul ~fma:fused ~compare =
    let on f x y = to_bits dt (f (of_bits dt x) (of_bits dt y)) in
    let sum_of_product x y z =
      to_bits dt (fma dt (of_bits dt x) (of_bits dt y) (of_bits dt z))
    in
    let compared x y how =
      of_bool (float_holds (of_bits dt x) (of_bits dt y) how)
    in
    [
      (add, rule format (binary (on ( +. ))));
      (mul, rule format (binary (on ( *. ))));
      (fused, rule format (ternary sum_of_product));
      (compare, rule format ~result:integer (ternary compared));
    ]
  in
  let half = arithmetic ~add:"hadd2" ~mul:"hmul2" ~compare:"hsetp2" in
  let fsetp_joined (join, f) = ("fsetp." ^ join, rule f32 ~result:integer f) in
  let float_compared x y how =
    of_bool (float_holds (of_bits Float32 x) (of_bits Float32 y) how)
  in
  List.map fsetp_joined (joined float_compared)
  @ arithmetic f64 Float64 ~add:"dadd" ~mul:"dmul" ~fma:"dfma" ~compare:"dsetp"
  @ arithmetic f32 Float32 ~add:"fadd" ~mul:"fmul" ~fma:"ffma" ~compare:"fsetp"
  @ half f16 Float16 ~fma:"hfma2"
  (* bfloat16 has no more than this of its own. *)
  @ List.filter
      (fun (name, _) -> name = "hfma2.bf16")
      (half bf16 Bfloat16 ~fma:"hfma2.bf16")

(* Conversions *)

(* The float of [dt] nearest to [x]: [x] without its last 11 bits is exact as a
   double, and odd where those are not zeros. *)
let of_integer dt ~is_signed x =
  let is_negative = is_signed && Int64.compare x 0L < 0 in
  let size = if is_negative then Int64.neg x else x in
  let last = Int64.logand size 0x7ffL in
  let value =
    if Int64.shift_right_logical size 53 = 0L then Int64.to_float size
    else
      let main = Int64.to_float (Int64.shift_right_logical size 11) *. 2048. in
      if dt = Dtype.Float64 then main +. Int64.to_float last
      else to_odd main ~rest:(Int64.to_float last)
  in
  to_bits dt (if is_negative then -.value else value)

let conversion_rules =
  let floats = [ ("f32", f32, Dtype.Float32); ("f64", f64, Float64) ] in
  let of_f16 x = to_bits Float32 (of_bits Float16 x) in
  let convert into result from source =
    rule source ~result (unary (fun x -> to_bits into (of_bits from x)))
  in
  (* The first source is the high half. A NaN is the one of every bit but the
     sign's. *)
  let half dt x = if Float.is_nan x then 0x7fffL else to_bits dt x in
  let halves dt x y =
    Int64.logor (Int64.shift_left (half dt x) 16) (half dt y)
  in
  let pack dt =
    binary (fun x y -> halves dt (of_bits Float32 x) (of_bits Float32 y))
  in
  let unpack dt =
    let byte n x = of_bits dt (Int64.shift_right_logical x (8 * n)) in
    unary (fun x -> halves Float16 (byte 1 x) (byte 0 x))
  in
  each
    [ (false, 32); (false, 64); (true, 32); (true, 64) ]
    (fun (is_signed, bits) ->
      each floats (fun (name, format, dt) ->
          let letter = if is_signed then "s" else "u" in
          (* A NaN is zero within 32 bits, and the highest bit alone past
             them. *)
          let nan =
            if bits = 64 then Int64.min_int
            else if dt = Float64 then 0x8000_0000L
            else 0L
          in
          let widen x =
            if bits = 64 then x else if is_signed then signed x else low x
          in
          [
            ( Printf.sprintf "f2i.%s%d.%s" letter bits name,
              rule format ~result:integer
                (unary (fun x ->
                     to_integer ~nan ~is_signed ~bits (of_bits dt x))) );
            ( Printf.sprintf "i2f.%s.%s%d" name letter bits,
              rule integer ~result:format
                (unary (fun x -> of_integer dt ~is_signed (widen x))) );
          ]))
  @ each floats (fun (name, format, dt) ->
      let trunc x = to_bits dt (Float.trunc (of_bits dt x)) in
      [ ("frnd.trunc." ^ name, rule format (unary trunc)) ])
  @ [
      ("f2f.f32.f64", convert Float32 f32 Float64 f64);
      ("f2f.f64.f32", convert Float64 f64 Float32 f32);
      ("hadd2.f32", rule f16 ~result:f32 (unary of_f16));
      ("f2fp.f16", rule f32 ~result:f16 (pack Float16));
      ("f2fp.bf16", rule f32 ~result:bf16 (pack Bfloat16));
      ("f2fp.f16.e4m3", rule integer ~result:f16 (unpack Fp8e4m3));
      ("f2fp.f16.e5m2", rule integer ~result:f16 (unpack Fp8e5m2));
    ]

(* Estimates take a subnormal for a zero, and a power of two gives one so. *)
let flushed ~least x = if Float.abs x < least then Float.copy_sign 0. x else x
let flushed32 = flushed ~least:0x1p-126

let estimate_rules =
  let inverse x = 1. /. x and inverse_root x = 1. /. Float.sqrt x in
  let single f =
    rule f32 ~error:0x1p-22
      (unary (fun x -> to_bits Float32 (f (flushed32 (of_bits Float32 x)))))
  in
  (* A high half for a high half. *)
  let double f =
    let of_high x = flushed ~least:0x1p-1022 (of_bits Float64 (on_high x)) in
    rule integer
      ~result:{ f64 with to_float = of_high }
      ~error:0x1p-20
      (unary (fun x -> high (to_bits Float64 (f (of_high x)))))
  in
  [
    ("mufu.ex2", single (fun x -> flushed32 (Float.exp2 x)));
    ("mufu.rcp", single inverse);
    ("mufu.rsq", single inverse_root);
    ("mufu.rcp64h", double inverse);
    ("mufu.rsq64h", double inverse_root);
  ]

let rules =
  List.concat
    [
      integer_rules; shift_rules; float_rules; conversion_rules; estimate_rules;
    ]

(* A choice of an argument, with what the instruction reads of it, given the
   words of its thread, and the sources that it negates and those of which each
   lane reads its own half. *)
type choice = {
  arg : arg;
  read : (int64 * int64 * int64 -> int64) option;
  negated : string;
  in_order : string;
}

let comparisons_of rule =
  let ordered = [ 1; 2; 3; 4; 5; 6 ] in
  if rule.sources == integer then ordered
  else ordered @ List.map (( + ) 8) ordered

let choices (row : row) rule (registers, predicates) { Word.kind; _ } =
  let choice ?read ?(negated = "") ?(in_order = "") arg =
    { arg; read; negated; in_order }
  in
  let constant n = choice (i n) ~read:(fun _ -> Int64.of_int n) in
  let rest = (registers, predicates) in
  match kind with
  | Rd _ -> (rest, [ choice d ])
  | Pd -> (rest, [ choice (p 0) ])
  | R (units, _) ->
      let arg, read = List.hd registers in
      let read words = if units = 1 then low (read words) else read words in
      ((List.tl registers, predicates), [ choice arg ~read ])
  | P ->
      let arg, read = List.hd predicates in
      ((registers, List.tl predicates), [ choice arg ~read ])
  | Constant ->
      let is_wide = row.code.time = Double || row.code.time = Wide in
      let value = rule.sources.value in
      let value = if is_wide then value else low value in
      (rest, [ choice (i rule.sources.place) ~read:(fun _ -> value) ])
  | (Bits 32 | Halves) when rule.counts = [] ->
      let { immediate; value; _ } = rule.sources in
      let value = if row.code.time = Double then value else low value in
      (rest, [ choice (i immediate) ~read:(fun _ -> value) ])
  | Bits 32 -> (rest, List.map constant rule.counts)
  | Bits 16 -> (rest, List.map constant [ 0x6240; 0x7351 ])
  | Bits _ -> (rest, List.map constant [ 0xca; 0x10; 0x02; 0x96; 0x80 ])
  | Compare -> (rest, List.map constant (comparisons_of rule))
  | When -> (rest, List.map constant [ 0; 1 ])
  | Signs letters | Sum_signs letters | In_order letters ->
      let n = String.length letters in
      let of_mask mask =
        let is_set (at, _) = mask land (1 lsl at) <> 0 in
        let set = String.to_seqi letters |> Seq.filter is_set in
        let set = String.of_seq (Seq.map snd set) in
        if kind = In_order letters then choice (i mask) ~in_order:set
        else choice (i mask) ~negated:set
      in
      let masks = List.init (1 lsl n) Fun.id in
      let is_sum = kind = Sum_signs letters in
      let is_refused mask =
        is_sum && String.starts_with letters ~prefix:"ab" && mask land 3 = 3
      in
      let masks = List.filter (fun m -> not (is_refused m)) masks in
      (rest, List.map of_mask masks)
  | _ -> failf "%s has an operand of no rule" row.name

let below x y = of_bool (Int64.compare (low x) (low y) < 0)

(* Whether each of two lanes agrees. *)
let by_half agrees ~want got =
  let half n x = Int64.(logand (shift_right_logical x (16 * n)) 0xffffL) in
  let agrees n = agrees ~want:(half n want) (half n got) in
  agrees 0 && agrees 1

(* The instruction's own line, then those that bring the predicate it writes
   into [d], or after the number it writes there. *)
let cases_of_row (row : row) =
  let rule = List.assoc row.mnemonic rules in
  let registers =
    [
      (a, fun (x, _, _) -> x); (b, fun (_, y, _) -> y); (c, fun (_, _, z) -> z);
    ]
  in
  let predicates =
    [
      (p 1, fun (x, y, _) -> below x y);
      (p 2, fun (_, y, z) -> below y z);
      (p 3, fun (x, _, z) -> below x z);
    ]
  in
  let _, operands =
    List.fold_left_map (choices row rule) (registers, predicates) row.operands
  in
  let product rest choices =
    each rest (fun l -> List.map (fun c -> c :: l) choices)
  in
  let has kind = List.exists (fun o -> o.Word.kind = kind) row.operands in
  let is_guarded = has When and held = ins "mov r, r" [ d; c ] in
  let flag =
    if not (has Pd) then []
    else
      [
        ins "mov r, imm" [ spare; i 1 ];
        ins "sel r, r, r, p"
          [ (if has (Rd 1) then d_high else d); spare; rz; p 0 ];
      ]
  in
  let case choices =
    let choices = List.rev choices in
    let line = Listing.Ins (row, List.map (fun c -> c.arg) choices) in
    let letters of_ = String.concat "" (List.map of_ choices) in
    let negated = letters (fun c -> c.negated)
    and in_order = letters (fun c -> c.in_order) in
    let reads = List.filter_map (fun c -> c.read) choices in
    let source ?(half = 0) words at read =
      let is_in letters =
        String.contains letters (Char.chr (Char.code 'a' + at))
      in
      let half = if is_in in_order then half else 0 in
      let x = Int64.shift_right_logical (read words) (16 * half) in
      if is_in negated then rule.sources.negate x else x
    in
    let computes_lanes =
      List.exists
        (fun { Word.kind; _ } ->
          match kind with In_order _ -> true | _ -> false)
        row.operands
    in
    (* The last two that a guarded row reads are its guard. Elsewhere [d] keeps
       [c]. *)
    let computed z values =
      match List.rev values with
      | holds :: unless :: sources when is_guarded ->
          if holds <> unless then rule.f (List.rev sources) else low z
      | _ -> rule.f values
    in
    let want x y z =
      let of_half half =
        computed z (List.mapi (source ~half (x, y, z)) reads)
      in
      if computes_lanes then
        Int64.logor (of_half 0) (Int64.shift_left (of_half 1) 16)
      else of_half 0
    in
    {
      name = String.trim (print [ word line ]);
      lines = (if is_guarded then [ held; line ] else line :: flag);
      want;
      agrees =
        (let agrees = agrees rule.result.to_float ~error:rule.error in
         if computes_lanes then by_half agrees else agrees);
    }
  in
  List.map case (List.fold_left product [ [] ] operands)

(* The rows that compute, but for those of a thread's place and no work. *)
let computing =
  let is_one (row : row) =
    match row.code.time with
    | Alu | Fma | Wide | Half | Half_alu | Half_f32 | Double | Late ->
        not (List.mem row.mnemonic [ "nop"; "s2r" ])
    | _ -> false
  in
  List.filter is_one (rows ())

(* Memory: each thread has 16 bytes of its own in each, which its register [at]
   names. *)

let moves name lines want =
  { name; lines; want; agrees = agrees integer.to_float }

let memories =
  let extend bits x =
    let n = 64 - bits in
    low (Int64.shift_right (Int64.shift_left x n) n)
  in
  let widths =
    [
      ("u8", "r", "u8", Int64.logand 0xffL);
      ("s8", "r", "u8", extend 8);
      ("u16", "r", "u16", Int64.logand 0xffffL);
      ("s16", "r", "u16", extend 16);
      ("b32", "r", "b32", low);
      ("b64", "r64", "b64", Fun.id);
    ]
  in
  let flag = ins "isetp.u32 p, r, r, cmp" [ p 1; a; b; i 1 ] in
  let of_memory (memory, address, at) =
    let load width reg =
      Printf.sprintf "ld%s.%s %s, %s, imm" memory width reg address
    in
    let store width reg =
      Printf.sprintf "st%s.%s %s, imm, %s" memory width address reg
    in
    let of_width (width, reg, stored, value) =
      let name = load width reg in
      let load = ins name [ d; at; i 8 ] in
      let guarded_load = ins (name ^ ", when, p") [ d; at; i 8; i 0; p 1 ] in
      let store = ins (store stored reg)
      and guarded_store = ins (store stored reg ^ ", when, p") in
      let choose x y = if below x y = 1L then x else y in
      [
        moves name [ store [ at; i 8; a ]; load ] (fun x _ _ -> value x);
        moves (name ^ ", if")
          [ flag; store [ at; i 8; a ]; ins "mov r, r" [ d; c ]; guarded_load ]
          (fun x y z -> if below x y = 1L then value x else low z);
        moves
          (name ^ " of a guarded store")
          [
            flag;
            store [ at; i 8; b ];
            guarded_store [ at; i 8; a; i 0; p 1 ];
            load;
          ]
          (fun x y _ -> value (choose x y));
        moves
          (name ^ " of a store elsewhere")
          [
            flag;
            store [ at; i 8; a ];
            guarded_store [ at; i 8; b; i 1; p 1 ];
            load;
          ]
          (fun x y _ -> value (choose x y));
      ]
    in
    (* Four registers, of which the last two are read back. *)
    moves (load "b128" "r128")
      [
        ins (store "b128" "r128") [ at; i 0; a ];
        ins (load "b128" "r128") [ r 24; at; i 0 ];
        ins "mov r, r" [ d; r 26 ];
        ins "mov r, r" [ d_high; r 27 ];
      ]
      (fun _ y _ -> y)
    :: each widths of_width
  in
  each
    [ ("g", "r64", memory_at); ("s", "r", shared_at); ("l", "r", frame_at) ]
    of_memory

(* A constant from a place that a register and an immediate add up to. *)
let constants_read =
  let load (width, reg, value) =
    let name = Printf.sprintf "ldc.%s %s, r, c[]" width reg in
    moves name
      [
        ins "mov r, imm" [ spare; i 8 ];
        ins name [ d; spare; i (integer.place - 8) ];
      ]
      (fun _ _ _ -> value integer.value)
  in
  List.map load [ ("b32", "r", low); ("b64", "r64", Fun.id) ]

(* The kernel of the cases: results to its first buffer, a row of threads each,
   from the inputs in its second, with its third to write in. *)

let case_bytes = 8 * threads

let cases_kernel cases =
  let thread = r 0 and stack = r 1 and from = r 2 and into = r 14 in
  let element d param bytes = element d param ~bytes ~n:thread ~spare in
  let start =
    List.concat
      [
        [
          ins "s2r r, sr" [ thread; i tid ];
          ins "mov r, c[]" [ stack; i 0x28 ];
          ins "iadd3 r, r, imm, r, signs" [ frame_at; stack; i (-16); rz; i 0 ];
          ins "shf.l.u32 r, r, imm, r" [ shared_at; thread; i 4; rz ];
        ];
        element into 0 8;
        element from 1 24;
        element memory_at 2 16;
        [
          ins "ldg.b64 r64, r64, imm" [ a; from; i 0 ];
          ins "ldg.b64 r64, r64, imm" [ b; from; i 8 ];
          ins "ldg.b64 r64, r64, imm" [ c; from; i 16 ];
          ins "isetp.u32 p, r, r, cmp" [ p 1; a; b; i 1 ];
          ins "isetp.u32 p, r, r, cmp" [ p 2; b; c; i 1 ];
          ins "isetp.u32 p, r, r, cmp" [ p 3; a; c; i 1 ];
        ];
      ]
  in
  let of_case n case =
    (ins "mov r, r" [ d; rz ] :: ins "mov r, r" [ d_high; rz ] :: case.lines)
    @ [ ins "stg.b64 r64, imm, r64" [ into; i (n * case_bytes); d ] ]
  in
  {
    params = List.init 8 (fun _ -> 8);
    stack = 16;
    shared = 16 * threads;
    lines = start @ List.concat (List.mapi of_case cases) @ [ ins "exit" [] ];
  }

let rows_agree device =
  let cases = each computing cases_of_row @ memories @ constants_read in
  let d = lazy (device ()) in
  let kernel = lazy (load (Lazy.force d) (cases_kernel cases)) in
  let params =
    String.concat "" (List.map (fun k -> word64 k.value) constants)
  in
  test_cases "a row computes what its mnemonic says" cases ~threads
    (fun words ->
      let d = Lazy.force d in
      let out = buffer d (String.make (List.length cases * case_bytes) '\xff')
      and memory = buffer d (String.make (16 * threads) '\000') in
      List.hd
        (launch (Lazy.force kernel) ~blocks:1 ~threads ~params ~outs:[ out ]
           [ buffer d words; memory ]))

let () =
  exit @@ run "Nvidia's rows" (on_each (fun device -> [ rows_agree device ]))
