(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk
open Amd

(* The lines of encodings.txt *)

let s n = Register n
let v n = Register (vector n)
let imm n = Immediate n

(* Registers for each place of an operand, that no other has. *)
let number i = 16 * (i + 1)

(* Literals that no constant of a source is. *)
let literals = function
  | 16 -> [ 0x1234; 65; 0x8000; 0xffef ]
  | _ -> [ 0x1234_5678; 65; 0x8000_0000; 0x7fff_ffff; -17 ]

let held i { Word.kind; _ } =
  match kind with
  | Vd _ | Vsum _ | V _ | Src _ | Float_src _ | Factor _ -> v (number i)
  | Sd _ | S _ | Maskd | Mask | Ssrc _ | Base -> s (number i)
  | Literal bits -> imm (List.hd (literals bits))
  | High_half -> imm (List.hd (literals 32))
  | Displacement | Offset _ -> imm 16
  | Signed_factors | Count | Waited -> imm 1
  | Target -> Label 0

let edges (row : row) { Word.kind; places } =
  let has kind' = List.exists (fun o -> o.Word.kind = kind') row.operands in
  let vectors count = List.map v [ 0; 127; 128; 256 - count ] in
  let scalars count =
    let align = min count 4 in
    let last = 106 - count in
    List.map s ((last - (last mod align)) :: [ 0; 64 ])
    @ if count > 2 then [] else [ s vcc ]
  in
  let set_before = [ s (ttmp 0); s (ttmp 12) ] in
  let special count =
    s null :: s exec :: (if count = 1 then [ s m0 ] else [])
  in
  let constants =
    List.map imm [ 0; 1; 63; 64; -1; -15; -16 ]
    @ List.map (fun x -> Real x) [ 0.5; -0.5; 1.; -1.; 2.; -2.; 4.; -4. ]
  in
  (* A mask and a literal leave no room for another scalar. *)
  let is_full = has Mask && has (Literal 32) in
  let sources count = scalars count @ set_before @ special count in
  match kind with
  | Vd count | Vsum count | V count | Factor count -> vectors count
  | Sd count when row.code.time = Scalar -> scalars count @ special count
  | Sd count | S count -> scalars count
  | Maskd | Mask -> s null :: scalars 1
  | Base -> scalars 2 @ set_before
  | Src count ->
      vectors count @ (if is_full then [] else sources count) @ constants
  | Float_src count ->
      let negate = function Register n -> Minus n | arg -> arg in
      let registers = vectors count @ sources count in
      registers @ List.map negate registers @ constants
  | Ssrc count -> sources count @ constants
  | Literal bits -> List.map imm (literals bits)
  | High_half ->
      List.map imm [ 0x1234_5678; 65; 0x8000_0000; 0x7fff_ffff; 0xffff_ffef ]
  | Offset { signed = true; _ } ->
      List.map imm [ 0; 1; -1; 0x7f_ffff; -0x80_0000 ]
  | Displacement | Offset _ ->
      let most = (1 lsl Word.width { Word.kind; places }) - 1 in
      List.map imm [ 0; 1; 255; 256; most ]
  | Waited -> List.map imm [ 0; 0xfffe; 0xffff ]
  | Signed_factors -> List.map imm [ 0; 1; 2; 3 ]
  | Count ->
      let bits = Word.width { Word.kind; places } in
      List.map imm [ 0; (1 lsl bits) - 1 ]
  | Target -> [ Label 0; Label 1 ]

let amd : _ Encodings.t =
  let assemble lines = assemble (Settled lines) in
  { rows = rows (); print; assemble; label = (fun l -> Label l); held; edges }

(* What the bits of a row depend on but its opcode. *)
let shape (row : row) = (row.operands, row.code.bytes, row.code.time)
let corpus = Encodings.lines amd ~shape

(* The products of matrices, which are written over their sum: they may write it
   elsewhere, in no factor. The floats of 16 bits leave half a register too,
   which no reader of theirs sees. *)
let reads_destination (row : row) = row.code.time = Product

(* Reading *)

let of_hex s =
  String.init
    (String.length s / 2)
    (fun i -> Char.chr (int_of_string ("0x" ^ String.sub s (2 * i) 2)))

let words =
  lazy
    (In_channel.with_open_bin "encodings.txt" In_channel.input_all
    |> String.split_on_char '\n'
    |> List.filter (( <> ) "")
    |> List.map (fun line -> of_hex (List.hd (String.split_on_char '\t' line)))
    )

let reads_back () =
  let code = String.concat "" (Lazy.force words) in
  let read = reader (rows ()) code in
  let rec lines at =
    if at = String.length code then []
    else
      match read at with
      | Some (row, args) ->
          Listing.Ins (row, args) :: lines (at + row.code.bytes)
      | None -> failf "no row has the word at %d" at
  in
  (* A label that was read is a byte. *)
  let numbered = function
    | Listing.Ins (row, [ Label at ]) ->
        Listing.Ins (row, [ Label (Bool.to_int (at > 0)) ])
    | line -> line
  in
  equal text (print corpus) (print (List.map numbered (lines 0)))

(* Refusals *)

let refusals =
  let mov = "v_mov_b32_e32 v, src" and add = "s_add_co_u32 s, ssrc, ssrc" in
  let add3 = "v_add3_u32 v, src, src, src" in
  let add3_literal = "v_add3_u32 v, src, literal, src" in
  let and64 = "s_and_b64 s64, ssrc64, ssrc64" in
  let load = "s_load_b32 s, s64, offset" in
  let load4 = "s_load_b128 s128, s64, offset" in
  let add_f64 = "v_add_f64_e32 v64, literal, v64" in
  let fma = "v_fma_f64 v64, src64, src64, src64" in
  let product = "v_wmma_f32_16x16x16_f16 v256, v128, v128, v256" in
  let select = "v_cndmask_b32_e64 v, src, src, mask" in
  let zero = imm 0 in
  [
    ("a vector past the last", mov, [ v 256; v 0 ]);
    ("vectors that end past it", fma, [ v 255; v 0; v 2; v 4 ]);
    ("a scalar for a vector", mov, [ s 1; v 0 ]);
    ("a vector for a scalar", add, [ s 1; v 0; s 2 ]);
    ("scalars from an odd one", and64, [ s 3; s 4; s 6 ]);
    ("scalars that end past vcc's", and64, [ s 107; s 4; s 6 ]);
    ("4 from a multiple of 2", load4, [ s 2; s 0; zero ]);
    ("4 that end in vcc", load4, [ s 104; s 0; zero ]);
    ("a write of what the system sets", add, [ s (ttmp 0); s 0; s 1 ]);
    ("a load to the mask", load, [ s exec; s 0; zero ]);
    ("a load from zero", load, [ s 0; s null; zero ]);
    ("a load from the mask", load, [ s 0; s exec; zero ]);
    ("a load from below its base", load, [ s 0; s 2; imm (-4) ]);
    ( "a thread's value for the mask",
      "v_readfirstlane_b32 s, v",
      [ s exec; v 0 ] );
    ( "no address",
      "global_load_b32 v, v, s64, offset",
      [ v 0; v 1; s null; zero ] );
    ("a constant past 64", mov, [ v 0; imm 65 ]);
    ("one below -16", mov, [ v 0; imm (-17) ]);
    ("another float", mov, [ v 0; Real 3. ]);
    ("a negated integer", mov, [ v 0; Minus (vector 1) ]);
    ("three scalars", add3, [ v 0; s 1; s 2; s 3 ]);
    ("two scalars and a literal", add3_literal, [ v 0; s 1; imm 100; s 3 ]);
    ("two scalars and a mask", select, [ v 0; s 1; s 2; s vcc ]);
    ("the mask that computes as another", select, [ v 0; v 1; v 2; s exec ]);
    ("vcc's second scalar as a mask", select, [ v 0; v 1; v 2; s (vcc + 1) ]);
    ( "a literal of more than 32 bits",
      "v_mov_b32_e32 v, literal",
      [ v 0; imm 0x1_0000_0000 ] );
    ( "one of more than 16",
      "v_add_f16_e64 v, src, literal",
      [ v 0; v 1; imm 0x1_0000 ] );
    ("a float64's high half that reads as 64", add_f64, [ v 0; imm 64; v 2 ]);
    ( "an offset too far",
      "global_load_b32 v, v64, offset",
      [ v 0; v 2; imm 0x80_0000 ] );
    ( "a negative one of shared memory",
      "ds_load_b32 v, v, offset",
      [ v 0; v 2; imm (-4) ] );
    ( "a negative one alone into the frame",
      "scratch_load_b32 v, offset",
      [ v 0; imm (-4) ] );
    ("one past 64 KiB", "ds_load_b32 v, v, offset", [ v 0; v 2; imm 0x1_0000 ]);
    ("a product over a factor", product, [ v 0; v 4; v 8; v 12 ]);
    ("one over a part of its sum", product, [ v 0; v 16; v 20; v 4 ]);
    ("a label for a source", mov, [ v 0; Label 0 ]);
    ("too few arguments", mov, [ v 0 ]);
  ]

(* What the constant bus of a vector instruction carries. *)
let takes_two_scalars () =
  let is_taken name args =
    match amd.assemble [ Listing.Ins (Encodings.row amd name, args) ] with
    | (_ : string) -> true
    | exception Invalid_argument _ -> false
  in
  let takes args = is_taken "v_add3_u32 v, src, src, src" (v 0 :: args) in
  equal ~msg:"two" bool true (takes [ s 1; s 2; v 1 ]);
  equal ~msg:"two, one of them twice" bool true (takes [ s 1; s 2; s 1 ]);
  equal ~msg:"two and zero" bool true (takes [ s 1; s 2; s null ]);
  equal ~msg:"a literal and one" bool true
    (is_taken "v_add3_u32 v, src, literal, src" [ v 0; s 1; imm 100; v 1 ])

(* A run of them counts to its last, and a scalar does not. *)
let counts_vectors () =
  let lines =
    [
      Listing.Ins
        ( Encodings.row amd "v_fma_f64 v64, src64, src64, src64",
          [ v 6; v 2; v 4; s 104 ] );
      Ins (Encodings.row amd "v_mov_b32_e32 v, src", [ v 1; s 5 ]);
      Ins (Encodings.row amd "s_endpgm", []);
    ]
  in
  equal ~msg:"to 7" int 8 (vectors lines);
  equal ~msg:"none" int 0 (vectors [ List.nth lines 2 ])

(* An access waits for the mask of the threads that make it, and nothing
   else. *)
let waits_for_its_gate () =
  let target = Kernel_calls.target_of_string "AMD:AMD:gfx1201" in
  let isa = Option.get (renderer target).isa in
  let gate = Isa.reg 4 in
  let load gates =
    let row = Encodings.row amd "ds_load_b32 v, v, offset" in
    let regs = [ Isa.reg (vector 0) ] in
    Lines.ins ~regs Dtype.Uint32 row (Isa.reg (vector 1) :: Ops.int 0 :: gates)
  in
  let lines gates =
    let u = load gates in
    Ops.Pattern_matcher.rewrite isa.post_regalloc_matcher (Isa.linear_ctx []) u
    |> Option.fold ~none:1 ~some:(fun (_, lines) -> List.length lines)
  in
  equal ~msg:"with no gate" int 1 (lines []);
  equal ~msg:"between two lines, with one" int 3 (lines [ gate ]);
  raises_match
    (Exn.invalid_arg
       ~sub:"ds_load_b32 v, v, offset: it waits for more than its gate")
    (fun () -> lines [ gate; gate ])

let () =
  exit
  @@ run "Amd"
       [
         group "rows" (Encodings.row_tests amd ~reads_destination corpus);
         group "words"
           [
             Encodings.bytes_test amd corpus;
             test "are read back as they were written" reads_back;
             test "take two scalars in a vector instruction" takes_two_scalars;
             test "name as many vectors as they count" counts_vectors;
           ];
         group "refuses"
           (test "an access of two gates" waits_for_its_gate
           :: Encodings.refusal_tests amd ~jump:"s_cbranch_scc0 label" refusals
           );
       ]
