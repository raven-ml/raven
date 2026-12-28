(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What each row computes, by its mnemonic, on an AMD GPU. *)

open Windtrap
open Tolk
open Amd
open Row_cases

let each l f = List.concat_map f l
let row name = List.find (fun (row : row) -> row.name = name) (rows ())
let ins name args = Listing.Ins (row name, args)
let s n = Register n
let v n = Register (vector n)
let i n = Immediate n

(* Kernels *)

(* The processor of [d], if the rows are of it. *)
let processor_of d =
  match Rig.arch d with
  | ("gfx1200" | "gfx1201") as processor -> processor
  | arch -> skip ~reason:(arch ^ " has other instructions") ()

(* [lines] settled and loaded, with the [memory] bytes each thread has of its
   frame and each group of shared memory, and its number of arguments. *)
let load_kernel ?(memory = 0) ~args lines =
  let d = Gpus.without_compiler "AMD" in
  let processor = processor_of d in
  let lines = lines @ [ ins "s_endpgm" [] ] in
  let (Settled waiting as settled) = settle lines in
  let entry =
    {
      Rig_amd_abi.Code_object.vectors = vectors lines;
      group_segment = memory;
      private_segment = memory;
      args = List.init args (fun _ -> 8);
    }
  in
  let code = assemble settled in
  let obj = Rig_amd_abi.Code_object.of_code ~processor ~name:"k" entry code in
  (d, Gpu_launch.load d obj ~name:"k" ~listing:(print waiting))

(* What the buffer of [out] bytes at the kernel's first argument holds after a
   launch, whose second argument is a buffer of [given]. *)
let launch (d, kernel) ~blocks ~threads ~out given =
  let out = Gpu_launch.buffer d (String.make out '\xff') in
  Gpu_launch.launch kernel ~blocks ~threads ~params:"" ~outs:[ out ]
    [ Gpu_launch.buffer d given ]
  |> List.hd

(* The registers a kernel starts with ({!Rig_amd_abi.Code_object.of_code}). *)
let argument d n = ins "s_load_b64 s64, s64, offset" [ d; s 0; i (8 * n) ]
let index = v 0
let block = s (ttmp 9)

(* Registers of the cases

   Each thread is alone in its group, so that a scalar is its own too, and
   computes every case on three words of 64 bits of its own, [a], [b] and [c],
   which are in vectors and in scalars. A case leaves its result in [d] and the
   vector after it, or in [sd] and the scalar after it, or in [mask] or [scc].
   All but [scc] start as [kept], of which an instruction that writes fewer than
   64 bits leaves the rest. *)

let sources = [ v 4; v 6; v 8 ]
let scalar_sources = [ s 16; s 18; s 20 ]
let d = v 12
let sd = s 26
let mask = s 28
let is_below = s 30 (* Whether [a] is below [b], as a mask. *)
let kept = 0x5aa5_c33c_5aa5_c33cL
let move d a = ins "v_mov_b32_e32 v, src" [ d; a ]
let scalar_move d a = ins "s_mov_b32 s, ssrc" [ d; a ]

let next = function
  | Register n -> Register (n + 1)
  | _ -> invalid_arg "no register"

(* Rules *)

(* What a mnemonic computes from the bits of its sources, in the order of the
   text. Constants and opposites are of the type [sources]. *)
type rule = {
  sources : Dtype.t;
  result : Dtype.t;
  error : float; (* What an estimate may be off by, relative. *)
  f : int64 list -> int64;
}

let rule ?(error = 0.) ?result sources f =
  { sources; result = Option.value result ~default:sources; error; f }

let u32 f = rule Dtype.Uint32 f
let u64 f = rule Dtype.Uint64 f
let flag f = rule Dtype.Uint32 (fun l -> of_bool (f l))
let count bits n = Int64.to_int n land (bits - 1)
let is_less x y = Int64.unsigned_compare x y < 0
let is_less_signed x y = Int64.compare x y < 0
let sum x y = Int64.add (low x) (low y)

(* The [n] bits from [at] of the 32 of [x], which [widen] gives 64. *)
let field widen x at n =
  let x = Int64.shift_right (widen x) (count 32 at) and out = 64 - min n 32 in
  if n = 0 then 0L
  else if widen 0x8000_0000L < 0L then
    low (Int64.shift_right (Int64.shift_left x out) out)
  else Int64.shift_right_logical (Int64.shift_left x out) out

(* [s_bfe]'s count is from the bit 16 of its second source. *)
let scalar_field widen =
  binary (fun x y -> field widen x y (count 128 (Int64.shift_right y 16)))

let vector_field widen = ternary (fun x at n -> field widen x at (count 32 n))

(* Each byte is one of [y] or [x], the sign of one of their halves, a zero, or
   ones. *)
let permute x y places =
  let both = Int64.logor y (on_high x) in
  let byte k =
    let place = Int64.to_int (Int64.shift_right places (8 * k)) land 0xff in
    let bits =
      if place > 12 then 0xffL
      else if place = 12 then 0L
      else if place < 8 then Int64.shift_right both (8 * place)
      else Int64.shift_right (Int64.shift_left both (16 * (11 - place))) 63
    in
    Int64.shift_left (Int64.logand bits 0xffL) (8 * k)
  in
  List.fold_left Int64.logor 0L (List.map byte [ 0; 1; 2; 3 ])

let selected x y holds = if holds = 1L then x else y

let integer_rules =
  let open Int64 in
  let narrow f = u32 (binary (fun x y -> low (f x y))) in
  let on32 shift widen = fun x n -> low (shift (widen x) (count 32 n)) in
  let on64 shift = fun x n -> shift x (count 64 n) in
  let flipped f x y = f y x in
  let shifts =
    [
      ("lshl", "b", on32 shift_left low, on64 shift_left);
      ("lshr", "b", on32 shift_right_logical low, on64 shift_right_logical);
      ("ashr", "i", on32 shift_right signed, on64 shift_right);
    ]
  in
  let product widen =
    u64 (ternary (fun x y z -> add (mul (widen x) (widen y)) z))
  in
  let low24 x = logand x 0xff_ffffL in
  [
    ("s_mov_b32", u32 (unary Fun.id));
    ("s_cselect_b32", u32 (ternary selected));
    ("s_cselect_b64", u64 (ternary selected));
    ("s_add_co_u32", narrow add);
    ("s_sub_co_u32", narrow sub);
    ("s_and_b32", narrow logand);
    ("s_or_b32", narrow logor);
    ("s_xor_b32", narrow logxor);
    ("s_and_not1_b32", narrow (fun x y -> logand x (lognot y)));
    ("s_bfe_u32", u32 (scalar_field low));
    ("s_bfe_i32", u32 (scalar_field signed));
    ("s_mul_i32", narrow mul);
    ("s_and_b64", u64 (binary logand));
    ("s_or_b64", u64 (binary logor));
    ("s_xor_b64", u64 (binary logxor));
    ("s_add_nc_u64", u64 (binary add));
    ("s_sub_nc_u64", u64 (binary sub));
    ("s_mul_u64", u64 (binary mul));
    (* The mask it saves, of one thread. *)
    ("s_and_saveexec_b32", u32 (unary (fun _ -> 1L)));
    ("v_readfirstlane_b32", u32 (unary Fun.id));
    ("v_mov_b32", u32 (unary Fun.id));
    ("v_cndmask_b32", u32 (ternary (flipped selected)));
    ("v_and_b32", narrow logand);
    ("v_or_b32", narrow logor);
    ("v_xor_b32", narrow logxor);
    ("v_add_nc_u32", narrow add);
    ("v_sub_nc_u32", narrow sub);
    ("v_mul_lo_u32", narrow mul);
    ("v_bfe_u32", u32 (vector_field low));
    ("v_bfe_i32", u32 (vector_field signed));
    ("v_perm_b32", u32 (ternary permute));
    ("v_add_co_u32", narrow add);
    ("v_sub_co_u32", narrow sub);
    ("v_mad_co_u64_u32", product low);
    ("v_mad_co_i64_i32", product signed);
  ]
  @ List.map
      (fun (name, f) -> (name, u32 (ternary (fun x y z -> low (f x y z)))))
      [
        ("v_mad_u32_u24", fun x y z -> add (mul (low24 x) (low24 y)) z);
        ("v_add3_u32", fun x y z -> add (add x y) z);
        ("v_lshl_add_u32", fun x n y -> add (shift_left x (count 32 n)) y);
        ( "v_alignbit_b32",
          fun x y n -> shift_right_logical (logor y (on_high x)) (count 32 n) );
        ("v_add_co_ci_u32", fun x y carry -> add (add x y) carry);
        ("v_sub_co_ci_u32", fun x y carry -> sub (sub x y) carry);
      ]
  @ each
      [ ("i32", signed); ("u32", low) ]
      (fun (name, widen) ->
        let least x y = min (widen x) (widen y)
        and greatest x y = max (widen x) (widen y) in
        each [ "s"; "v" ] (fun file ->
            [
              (Printf.sprintf "%s_min_%s" file name, narrow least);
              (Printf.sprintf "%s_max_%s" file name, narrow greatest);
            ]))
  @ each shifts (fun (name, kind, f32, f64) ->
      [
        (Printf.sprintf "s_%s_%s32" name kind, u32 (binary f32));
        (Printf.sprintf "s_%s_%s64" name kind, u64 (binary f64));
        (Printf.sprintf "v_%srev_%s32" name kind, u32 (binary (flipped f32)));
        (Printf.sprintf "v_%srev_%s64" name kind, u64 (binary (flipped f64)));
      ])

let float_rules =
  let floats = Dtype.[ ("f16", Float16); ("f32", Float32); ("f64", Float64) ] in
  let arithmetic (name, dt) =
    let on f = rule dt (fun l -> to_bits dt (f (List.map (of_bits dt) l))) in
    [
      ("v_add_" ^ name, on (binary ( +. )));
      ("v_sub_" ^ name, on (binary ( -. )));
      ("v_mul_" ^ name, on (binary ( *. )));
      ("v_fma_" ^ name, on (ternary (fma dt)));
      ("v_trunc_" ^ name, on (unary Float.trunc));
      ("v_floor_" ^ name, on (unary Float.floor));
    ]
  in
  (* Those of a float32 take a subnormal for zero. *)
  let estimates (name, dt, error) =
    let read x =
      let x = of_bits dt x in
      let is_zero = dt = Dtype.Float32 && Float.abs x < least_normal dt in
      if is_zero then Float.copy_sign 0. x else x
    in
    let estimate f =
      rule dt ~error (unary (fun x -> to_bits dt (f (read x))))
    in
    [
      ("v_rcp_" ^ name, estimate (fun x -> 1. /. x));
      ("v_rsq_" ^ name, estimate (fun x -> 1. /. Float.sqrt x));
    ]
  in
  (* What [Renderer.seeds] allows. *)
  let error = 1.25 *. 0x1p-20 in
  each floats arithmetic
  @ each [ ("f32", Dtype.Float32, error); ("f64", Float64, error) ] estimates

let conversion_rules =
  let floats = Dtype.[ ("f32", Float32); ("f64", Float64) ] in
  let integers = [ ("i32", signed, true); ("u32", low, false) ] in
  let convert ?(sources = fun dt -> dt) (into_name, into) (name, from) =
    ( Printf.sprintf "v_cvt_%s_%s" into_name name,
      rule (sources from) ~result:into
        (unary (fun x -> to_bits into (of_bits from x))) )
  in
  let f16 = ("f16", Dtype.Float16) and f32 = ("f32", Dtype.Float32) in
  let f64 = ("f64", Dtype.Float64) in
  let of_8 = convert ~sources:(fun _ -> Dtype.Uint32) f32 in
  [ convert f32 f64; convert f64 f32; convert f16 f32; convert f32 f16 ]
  @ [ of_8 ("fp8", Fp8e4m3); of_8 ("bf8", Fp8e5m2) ]
  @ each floats (fun (name, dt) ->
      each integers (fun (of_name, widen, is_signed) ->
          let integer x = to_integer ~nan:0L ~is_signed ~bits:32 (of_bits dt x)
          and float x = to_bits dt (Int64.to_float (widen x)) in
          [
            ( Printf.sprintf "v_cvt_%s_%s" of_name name,
              rule dt ~result:Uint32 (unary integer) );
            ( Printf.sprintf "v_cvt_%s_%s" name of_name,
              rule Uint32 ~result:dt (unary float) );
          ]))

let values = integer_rules @ float_rules @ conversion_rules

(* What the mask that a mnemonic writes holds, or [scc] after it. That of
   [v_mad_co_*], [s_min_*] and [s_max_*] is not checked: tolk reads none. *)
let flags =
  let open Int64 in
  let float_compares (name, dt) =
    let by how holds =
      ( Printf.sprintf "v_cmp_%s_%s" how name,
        {
          (flag (binary (fun x y -> holds (of_bits dt x) (of_bits dt y)))) with
          sources = dt;
        } )
    in
    [
      by "lt" (fun (x : float) y -> x < y);
      by "eq" (fun (x : float) y -> x = y);
      by "le" (fun (x : float) y -> x <= y);
      by "nlt" (fun (x : float) y -> not (x < y));
      by "neq" (fun (x : float) y -> x <> y);
      by "nle" (fun (x : float) y -> not (x <= y));
    ]
  and compares (name, widen, is_less) =
    let by how holds =
      ( Printf.sprintf "v_cmp_%s_%s" how name,
        flag (binary (fun x y -> holds (widen x) (widen y))) )
    in
    [
      by "lt" is_less;
      by "eq" Int64.equal;
      by "ne" (fun x y -> x <> y);
      by "ge" (fun x y -> not (is_less x y));
    ]
  in
  let is_past_32 x = shift_right x 32 <> 0L in
  let borrows = flag (binary is_less) in
  let not_zero =
    [ "s_lshl_b32"; "s_lshr_b32"; "s_ashr_i32"; "s_lshl_b64"; "s_lshr_b64" ]
    @ [ "s_ashr_i64"; "s_and_b32"; "s_or_b32"; "s_xor_b32"; "s_and_not1_b32" ]
    @ [ "s_bfe_u32"; "s_bfe_i32"; "s_and_b64"; "s_or_b64"; "s_xor_b64" ]
  in
  each
    Dtype.[ ("f16", Float16); ("f32", Float32); ("f64", Float64) ]
    float_compares
  @ each
      [
        ("i32", signed, is_less_signed);
        ("u32", low, is_less);
        ("i64", Fun.id, is_less_signed);
        ("u64", Fun.id, is_less);
      ]
      compares
  @ List.map
      (fun name ->
        let { f; _ } = List.assoc name values in
        (name, flag (fun l -> f l <> 0L)))
      not_zero
  @ [
      ( "s_cmp_lt_i32",
        flag (binary (fun x y -> is_less_signed (signed x) (signed y))) );
      ("s_cmp_lt_u32", borrows);
      ("s_cmp_eq_u32", flag (binary Int64.equal));
      ("s_cmp_lg_u32", flag (binary (fun x y -> x <> y)));
      ("s_cmp_eq_u64", flag (binary Int64.equal));
      ("s_cmp_lg_u64", flag (binary (fun x y -> x <> y)));
      ("s_and_saveexec_b32", flag (unary (fun x -> logand x 1L = 1L)));
      ("s_add_co_u32", flag (binary (fun x y -> is_past_32 (sum x y))));
      ("s_sub_co_u32", borrows);
      ("v_add_co_u32", flag (binary (fun x y -> is_past_32 (sum x y))));
      ("v_sub_co_u32", borrows);
      ( "v_add_co_ci_u32",
        flag (ternary (fun x y carry -> is_past_32 (add (sum x y) carry))) );
      ( "v_sub_co_ci_u32",
        flag (ternary (fun x y carry -> is_past_32 (sub (sub x y) carry))) );
    ]

(* Cases of the rows that compute *)

(* A choice of an argument, with what the instruction reads of it, given the
   words of its thread. *)
type choice = { arg : arg; read : (int64 list -> int64) option }

let of_width units x = if units = 1 then low x else x

let below = function
  | x :: y :: _ -> of_bool (is_less (low x) (low y))
  | _ -> 0L

(* The arguments of the operand [at] of the sources. *)
let choices ~is_scalar { sources = dt; _ } at { Word.kind; _ } =
  let choice ?read arg = [ { arg; read } ] in
  let constant units arg bits =
    choice arg ~read:(fun _ -> of_width units bits)
  in
  let is_float = Dtype.is_float dt in
  let register units =
    let registers = if is_scalar then scalar_sources else sources in
    choice (List.nth registers at) ~read:(fun words ->
        of_width units (List.nth words at))
  in
  let one_and_half = if is_float then to_bits dt 1.5 else 0L in
  match kind with
  | Vd _ -> choice d
  | Sd _ -> choice sd
  | Maskd -> choice mask
  | V units | S units -> register units
  | Src units | Ssrc units ->
      register units
      @ constant units (i 64) 64L
      @ constant units (i (-3)) (-3L)
      @ if is_float then constant units (Real (-4.)) (to_bits dt (-4.)) else []
  | Negated units ->
      let sign = Int64.shift_left 1L (Dtype.bitsize dt - 1) in
      let opposite { arg; read } =
        let read =
          Option.map (fun f words -> Int64.logxor sign (f words)) read
        in
        { arg; read }
      in
      List.map opposite (register units)
  | Mask -> choice is_below ~read:below
  | High_half ->
      choice
        (i (Int64.to_int (high one_and_half)))
        ~read:(fun _ -> one_and_half)
  | Literal _ ->
      let bits = if is_float then one_and_half else 0x89ab_cdefL in
      choice (i (Int64.to_int bits)) ~read:(fun _ -> bits)
  | _ -> fail "an operand of no rule"

(* The mnemonic by which the rules name the row. *)
let mnemonic (row : row) =
  let name = row.mnemonic in
  let ends_with suffix = String.ends_with ~suffix name in
  if ends_with "_e32" || ends_with "_e64" then
    String.sub name 0 (String.length name - 4)
  else name

let is_result { Word.kind; _ } =
  match kind with Vd _ | Sd _ | Maskd -> true | _ -> false

let writes kind (row : row) =
  List.exists (fun o -> kind o.Word.kind) row.operands

let from_scalars = [ move d sd; move (next d) (next sd) ]

(* A result of [dt] as its thread's word has it. *)
let with_kept dt x =
  let bits = Dtype.bitsize dt in
  if bits = 64 then x
  else Int64.(logor x (shift_left (shift_right_logical kept bits) bits))

let cases_of_row (row : row) =
  let name = mnemonic row in
  let is_scalar = row.code.time = Scalar in
  let reads_scc = String.starts_with ~prefix:"s_cselect" name in
  let before =
    if not reads_scc then []
    else
      let a = List.hd scalar_sources in
      [ ins "s_cmp_lt_u32 ssrc, ssrc" [ a; List.nth scalar_sources 1 ] ]
  in
  let restored =
    if name <> "s_and_saveexec_b32" then [] else [ scalar_move (s exec) (i 1) ]
  in
  let cases_of bring rule =
    let add (at, lists) operand =
      let choices = choices ~is_scalar rule at operand in
      ( (if is_result operand then at else at + 1),
        each lists (fun l -> List.map (fun c -> c :: l) choices) )
    in
    let _, lists = List.fold_left add (0, [ [] ]) row.operands in
    let case choices =
      let choices = List.rev choices in
      let line = Listing.Ins (row, List.map (fun c -> c.arg) choices) in
      let reads = List.filter_map (fun c -> c.read) choices in
      let reads = if reads_scc then reads @ [ below ] else reads in
      let to_float x = of_bits rule.result x in
      let is_float = Dtype.is_float rule.result in
      let agrees ~want got =
        let bits = Dtype.bitsize rule.result in
        let rest x =
          if bits = 64 then 0L else Int64.shift_right_logical x bits
        in
        want = got
        || is_float
           && rest want = rest got
           && agrees ~error:rule.error to_float ~want got
      in
      {
        name = String.trim (print [ line ]);
        lines = before @ (line :: restored) @ bring;
        want =
          (fun x y z ->
            rule.f (List.map (fun read -> read [ x; y; z ]) reads)
            |> with_kept rule.result);
        agrees;
      }
    in
    List.map case lists
  in
  let value =
    if writes (function Sd _ -> true | _ -> false) row then from_scalars
    else []
  and flag =
    if writes (( = ) Maskd) row then
      [ ins "v_cndmask_b32_e64 v, src, src, mask" [ d; i 0; i 1; mask ] ]
    else [ ins "s_cselect_b32 s, ssrc, ssrc" [ sd; i 1; i 0 ]; move d sd ]
  in
  let of_table bring table =
    Option.fold (List.assoc_opt name table) ~none:[] ~some:(cases_of bring)
  in
  match of_table value values @ of_table flag flags with
  | [] -> failf "%s has no rule" name
  | cases -> cases

(* The rows that compute, but for the products of matrices. *)
let computing =
  let is_one (row : row) =
    match row.code.time with
    | Scalar | Vector -> row.name <> "v_nop"
    | _ -> false
  in
  List.filter is_one (rows ())

(* Cases of the rows that access memory

   Each thread has [room] bytes of its own in each memory, which start with its
   words. A load reads some of these. A store writes some bytes of [b] and [c]
   past them, over three times [a], and what is there is then read back. *)

let room = 64
let stores_at = 24

(* Where these bytes start in shared memory and in the frame. *)
let near_start = 64
let words_at = s 4
let global_at = v 3
let wide_at = v 18
let scalar_at = s 32
let near_at = v 22

(* A way to memory: the names of its rows, by the width and the registers of the
   data, and the arguments of the address, before the data of a store and after
   it. *)
type space = {
  name : string;
  load : (string -> string -> string, unit, string) format;
  store : (string -> string -> string, unit, string) format option;
  address : arg list;
  base : arg list;
  start : int;
  is_near : bool; (* Whether the kernel puts the words there first. *)
  takes_any : bool; (* Whether an access may start at any byte. *)
}

let spaces =
  let space ?store ?(base = []) ?(start = 0) ?(is_near = false)
      ?(takes_any = false) name load address =
    { name; load; store; address; base; start; is_near; takes_any }
  in
  let near = space ~is_near:true in
  [
    space "global memory, by an address" "global_load_%s %s, v64, offset"
      [ wide_at ] ~store:"global_store_%s v64, %s, offset";
    space "global memory, from a base" "global_load_%s %s, v, s64, offset"
      [ global_at ] ~base:[ words_at ]
      ~store:"global_store_%s v, %s, s64, offset";
    space "global memory, by scalars" "s_load_%s %s, s64, offset" [ scalar_at ];
    near "shared memory" "ds_load_%s %s, v, offset" [ near_at ]
      ~store:"ds_store_%s v, %s, offset";
    near "the frame, from a vector" "scratch_load_%s %s, v, offset" [ near_at ]
      ~store:"scratch_store_%s v, %s, offset" ~takes_any:true;
    near "the frame, by an offset alone" "scratch_load_%s %s, offset" []
      ~store:"scratch_store_%s off, %s, offset" ~start:near_start
      ~takes_any:true;
  ]

let access row kind width size =
  let registers = if size > 4 then string_of_int (8 * size) else "" in
  Printf.sprintf row width (kind ^ registers)

let load ({ base; start; _ } as space) width size x at =
  let kind = if space.store = None then "s" else "v" in
  ins
    (access space.load kind width size)
    ((x :: space.address) @ base @ [ i (start + at) ])

let store { address; base; start; _ } row width size x at =
  ins (access row "v" width size) (address @ [ x ] @ base @ [ i (start + at) ])

let places space size =
  (if size = 16 then 0 else 16 - size)
  :: (if space.takes_any then [ 3 ] else [])

let bytes_of words =
  let b = Bytes.create (8 * List.length words) in
  List.iteri (fun k x -> Bytes.set_int64_le b (8 * k) x) words;
  b

(* The bytes at [at] as a load of [width] leaves them. Of 16, the last 8. *)
let loaded width bytes at =
  let of_32 n = with_kept Uint32 (low (Int64.of_int n)) in
  match width with
  | "u8" -> of_32 (Bytes.get_uint8 bytes at)
  | "i8" -> of_32 (Bytes.get_int8 bytes at)
  | "u16" -> of_32 (Bytes.get_uint16_le bytes at)
  | "i16" -> of_32 (Bytes.get_int16_le bytes at)
  | "b32" -> of_32 (Int32.to_int (Bytes.get_int32_le bytes at))
  | "b64" -> Bytes.get_int64_le bytes at
  | _ -> Bytes.get_int64_le bytes (at + 8)

let exactly ~want got = want = got

let loads space =
  let x, x4, bring =
    if space.store = None then (sd, s 24, from_scalars) else (d, v 10, [])
  in
  let widths = [ ("u8", 1); ("i8", 1); ("u16", 2); ("i16", 2); ("b32", 4) ] in
  each
    (widths @ [ ("b64", 8); ("b128", 16) ])
    (fun (width, size) ->
      let x = if size = 16 then x4 else x in
      let case at =
        let line = load space width size x at in
        {
          name = String.trim (print [ line ]);
          lines = line :: bring;
          want = (fun x y z -> loaded width (bytes_of [ x; y; z ]) at);
          agrees = exactly;
        }
      in
      List.map case (places space size))

let stores space row =
  let store = store space row in
  let a = v 4 and b = v 6 and c = v 8 in
  each
    [ ("b8", 1); ("b16", 2); ("b32", 4); ("b64", 8); ("b128", 16) ]
    (fun (width, size) ->
      let case at from =
        let x = if size = 16 then b else c in
        let line = store width size x (stores_at + at) in
        let over k = store "b64" 8 a (stores_at + (8 * k)) in
        let name = String.trim (print [ line ]) in
        {
          name = Printf.sprintf "%s, bytes from %d" name from;
          lines =
            List.init 3 over @ [ line; load space "b64" 8 d (stores_at + from) ];
          want =
            (fun x y z ->
              let bytes = bytes_of [ x; x; x ] in
              let data = bytes_of (if size = 16 then [ y; z ] else [ z ]) in
              Bytes.blit data 0 bytes at size;
              Bytes.get_int64_le bytes from);
          agrees = exactly;
        }
      in
      each (places space size) (fun at -> List.map (case at) [ 0; 8; 16 ]))

let cases_of_space space =
  loads space @ Option.fold space.store ~none:[] ~some:(stores space)

(* The kernel of the cases: results to its first buffer, a row of the threads'
   each, from the second, which holds each thread's bytes. *)

let blocks = 64
let word k = v (4 + k)

(* What puts the thread's words in [space]. *)
let filled space =
  match space.store with
  | Some row when space.is_near ->
      List.init 3 (fun k -> store space row "b64" 8 (word (2 * k)) (8 * k))
  | _ -> []

let cases_kernel ?(first = []) cases =
  let out = s 2 and group = v 1 and at = v 2 in
  let start =
    [
      argument out 0;
      argument words_at 1;
      move group block;
      ins "v_lshlrev_b32_e32 v, src, v" [ at; i 3; group ];
      ins "v_lshlrev_b32_e32 v, src, v" [ global_at; i 6; group ];
      ins "v_add_co_u32 v, mask, src, src"
        [ wide_at; mask; words_at; global_at ];
      ins "v_add_co_ci_u32_e64 v, mask, src, src, mask"
        [ next wide_at; s null; next words_at; i 0; mask ];
      ins "v_readfirstlane_b32 s, v" [ scalar_at; wide_at ];
      ins "v_readfirstlane_b32 s, v" [ next scalar_at; next wide_at ];
      move near_at (i near_start);
    ]
    @ List.init 3 (fun k ->
        ins "global_load_b64 v64, v64, offset"
          [ word (2 * k); wide_at; i (8 * k) ])
    @ List.init 6 (fun k ->
        ins "v_readfirstlane_b32 s, v" [ s (16 + k); word k ])
    @ [ ins "v_cmp_lt_u32_e64 mask, src, src" [ is_below; word 0; word 2 ] ]
    @ first
  in
  let low_kept = Int64.to_int (low kept) in
  let of_case n case =
    let to_kept row d = ins row [ d; i low_kept ] in
    let vector = to_kept "v_mov_b32_e32 v, literal"
    and scalar = to_kept "s_mov_b32 s, literal" in
    [ vector d; vector (next d); scalar sd; scalar (next sd) ]
    @ case.lines
    @ [
        ins "global_store_b64 v, v64, s64, offset"
          [ at; d; out; i (8 * blocks * n) ];
      ]
  in
  start @ List.concat (List.mapi of_case cases)

let agree name ?memory ?first cases =
  let kernel = lazy (load_kernel (cases_kernel ?first cases) ?memory ~args:2) in
  test_cases name cases ~threads:blocks (fun words ->
      let own = Bytes.make (room * blocks) '\000' in
      for t = 0 to blocks - 1 do
        Bytes.blit_string words (24 * t) own (room * t) 24
      done;
      launch (Lazy.force kernel) ~blocks ~threads:1
        ~out:(8 * blocks * List.length cases)
        (Bytes.to_string own))

let rows_agree =
  agree "a row computes what its mnemonic says" (each computing cases_of_row)

let space_agrees space =
  let memory = if space.is_near then Some (near_start + room) else None in
  agree space.name ?memory ~first:(filled space) (cases_of_space space)

(* Products of matrices

   Thread [t] of a wave holds eight elements of the row [t mod 16] of the first
   factor, of the column [t mod 16] of the second and of that column of the sum,
   from the lowest bits. *)

let side = 16
let wave = 32

(* Where the element [e] of the thread [t] stands along the summed axis, and
   along the sum's rows. *)
let summed t e = e land 3 lor ((t / side) lsl 2) lor ((e lsr 2) lsl 3)
let line t e = e lor ((t / side) lsl 3)
let entry m row column = m.((side * row) + column)
let encode dt x = if Dtype.is_int dt then Int64.of_float x else to_bits dt x

(* [bytes] bytes: the elements [at] gives, then zeros. *)
let elements dt ~bytes at =
  let b = Bytes.make (max bytes 64) '\000' in
  let size = Dtype.itemsize dt in
  for e = 0 to 7 do
    let x = Bytes.create 8 in
    Bytes.set_int64_le x 0 (encode dt (at e));
    Bytes.blit x 0 b (size * e) size
  done;
  Bytes.sub_string b 0 bytes

(* The row, the types of a factor and of the sum, and which factors are signed,
   of integers. *)
let products =
  let open Dtype in
  let floats =
    [
      ("v_wmma_f32_16x16x16_f16 v256, v128, v128, v256", Float16, Float32);
      ("v_wmma_f32_16x16x16_bf16 v256, v128, v128, v256", Bfloat16, Float32);
      ("v_wmma_f16_16x16x16_f16 v128, v128, v128, v128", Float16, Float16);
      ("v_wmma_bf16_16x16x16_bf16 v128, v128, v128, v128", Bfloat16, Bfloat16);
      ("v_wmma_f32_16x16x16_fp8_fp8 v256, v64, v64, v256", Fp8e4m3, Float32);
      ("v_wmma_f32_16x16x16_bf8_bf8 v256, v64, v64, v256", Fp8e5m2, Float32);
    ]
  in
  let bytes = "v_wmma_i32_16x16x16_iu8 v256, v64, v64, v256" in
  List.map (fun (name, factor, sum) -> (name, factor, sum, None)) floats
  @ List.init 4 (fun signs -> (bytes, Int8, Int32, Some signs))

let product_kernel name signs =
  let thread = index and from = v 1 and into = v 2 in
  let out = s 2 and inputs = s 4 in
  let quad k = v (4 + (4 * k)) in
  let load k =
    ins "global_load_b128 v128, v, s64, offset"
      [ quad k; from; inputs; i (16 * k) ]
  and store k =
    ins "global_store_b128 v, v128, s64, offset"
      [ into; quad (2 + k); out; i (16 * k) ]
  in
  let signs = Option.to_list (Option.map i signs) in
  [
    argument out 0;
    argument inputs 1;
    ins "v_lshlrev_b32_e32 v, src, v" [ from; i 6; thread ];
    ins "v_lshlrev_b32_e32 v, src, v" [ into; i 5; thread ];
  ]
  @ List.init 4 load
  @ [ ins name ([ quad 2; quad 0; quad 1; quad 2 ] @ signs); store 0; store 1 ]

(* What {!Amd} promises that an entry is off by at most, of the added magnitudes
   of its terms. *)
let units_lost dt =
  let _, mantissa = Dtype.finfo dt in
  Float.ldexp (if dt = Dtype.Float32 then 21. else 5.) (-mantissa)

let product_agrees (name, factor, sum, signs) =
  let element =
    if Dtype.is_int factor then Gen.map float_of_int (Gen.int_range (-128) 127)
    else
      (* Of exponents far apart, so that some sums hide some terms. *)
      Gen.map
        (fun (x, e) -> Float.ldexp x e)
        (Gen.pair (Gen.float_range (-1.) 1.) (Gen.int_range (-6) 4))
  in
  let matrix = Gen.array ~size:(Gen.constant (side * side)) element in
  let kernel = lazy (load_kernel (product_kernel name signs) ~args:2) in
  let title =
    match signs with
    | None -> name
    | Some signs -> Printf.sprintf "%s, %d" name signs
  in
  prop ~count:40 title (Gen.triple matrix matrix matrix) (fun (x, y, z) ->
      let given t =
        let column = t mod side in
        elements factor ~bytes:16 (fun e -> entry x column (summed t e))
        ^ elements factor ~bytes:16 (fun e -> entry y (summed t e) column)
        ^ elements sum ~bytes:32 (fun e -> entry z (line t e) column)
      in
      let out =
        launch (Lazy.force kernel) ~blocks:1 ~threads:wave ~out:(32 * wave)
          (String.concat "" (List.init wave given))
      in
      let read nth x =
        match signs with
        | None -> of_bits factor (to_bits factor x)
        | Some signs when signs land nth = 0 && x < 0. -> x +. 256.
        | Some _ -> x
      in
      let size dt x =
        if Dtype.is_int dt then 0.
        else Float.max (Float.abs x) (least_normal dt)
      in
      for t = 0 to wave - 1 do
        for e = 0 to 7 do
          let row = line t e and column = t mod side in
          let start =
            if signs = None then of_bits sum (to_bits sum (entry z row column))
            else entry z row column
          in
          let add (total, sizes) k =
            let a = read 1 (entry x row k) and b = read 2 (entry y k column) in
            (total +. (a *. b), sizes +. (size factor a *. size factor b))
          in
          let want, sizes =
            List.fold_left add (start, size sum start) (List.init side Fun.id)
          in
          let got =
            let at = (32 * t) + (Dtype.itemsize sum * e) in
            if sum = Int32 then Int32.to_float (String.get_int32_le out at)
            else if sum = Float32 then
              Int32.float_of_bits (String.get_int32_le out at)
            else of_bits sum (Int64.of_int (String.get_uint16_le out at))
          in
          let bound = if signs = None then units_lost sum *. sizes else 0. in
          (* A NaN is within no bound. *)
          if not (Float.abs (got -. want) <= bound) then
            failf "%h is not within %h of %h at %d, %d" got bound want row
              column
        done
      done)

(* Whether a test below runs the row. *)
let is_held =
  let memory (row : row) =
    let is_of = function
      | Listing.Ins ((drawn : row), _) -> drawn.name = row.name
      | _ -> false
    in
    let holds case = List.exists is_of case.lines in
    List.exists (fun space -> List.exists holds (cases_of_space space)) spaces
  and product (row : row) =
    List.exists (fun (name, _, _, _) -> name = row.name) products
  in
  fun (row : row) ->
    match row.code.time with
    | Scalar | Vector -> true (* [cases_of_row] fails without a rule. *)
    | Product -> product row
    | Scalar_load | Load | Store | Shared -> memory row
    | Barrier | Jump | Wait | Control -> true

(* A wrong address may stop the GPU: the memories come last. *)
let () =
  exit
  @@ run "Amd's rows"
       [
         test "each row that computes or accesses memory has a case" (fun () ->
             let name (row : row) = row.name in
             let missing = List.filter (Fun.negate is_held) (rows ()) in
             equal (list string) [] (List.map name missing));
         rows_agree;
         group "products" (List.map product_agrees products);
         group "memory" (List.map space_agrees spaces);
       ]
