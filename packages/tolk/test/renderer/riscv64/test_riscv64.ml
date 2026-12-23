(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Tolk

(* The lines of encodings.txt *)

(* A register for each place of an operand, so that two exchanged show. *)
let number i = List.nth [ 10; 11; 12; 13 ] i
let x n = Riscv64.Register n
let f n = Riscv64.Register (32 + n)
let v n = Riscv64.Register (64 + n)
let imm n = Riscv64.Immediate (Int64.of_int n)
let at ?(disp = 0) base = Riscv64.Memory { base; disp }

(* Each [vtype] by the manual: a lane of 8 to 64 bits, its size from bit 3; a
   whole register, or a half of one, number 7, that holds half as much; the
   lanes past the last, at bit 6, and those a mask leaves out, at bit 7, left to
   chance. *)
let vtypes =
  let of_lane (size, bits) =
    let parts = if bits = 64 then [ 0 ] else [ 0; 7 ] in
    List.map (fun part -> 192 + (size lsl 3) + part) parts
  in
  List.concat_map of_lane [ (0, 8); (1, 16); (2, 32); (3, 64) ]

let immediates = function
  | Riscv64.Uint (bits, _) -> [ 0; 1; 1 lsl (bits - 1); (1 lsl bits) - 1 ]
  | Sint (bits, _) ->
      let bound = 1 lsl (bits - 1) in
      [ 0; 1; -1; bound - 1; -bound ]
  | Rounding -> [ 1 ]
  | Vtype -> vtypes

let held i = function
  | Riscv64.X _ -> x (number i)
  | F _ -> f (number i)
  | V _ -> v (number i)
  | V0 -> v 0
  | M Unit_stride -> at (number i)
  | M _ -> at (number i) ~disp:16
  | Imm Vtype -> imm 0xd0
  | Imm Rounding -> imm 1
  | Imm _ -> imm 5
  | Target _ -> Label 0

let edges (row : Riscv64.row) operand =
  match operand with
  | Riscv64.X _ -> List.map x [ 0; 1; 2; 15; 16; 31 ]
  | F _ -> List.map f [ 0; 15; 16; 31 ]
  (* What reads a mask has it in no other operand. *)
  | V _ when List.mem Riscv64.V0 row.operands -> List.map v [ 15; 16; 31 ]
  | V _ -> List.map v [ 0; 15; 16; 31 ]
  | V0 -> []
  | M Unit_stride -> List.map at [ 0; 2; 15; 16; 31 ]
  | M _ ->
      let disps = [ 0; 1; -1; 31; 32; 2047; -2048 ] in
      List.map at [ 0; 2; 15; 16; 31 ] @ List.map (fun disp -> at 2 ~disp) disps
  | Imm kind -> List.map imm (immediates kind)
  | Target _ -> [ Label 0; Label 1 ]

let riscv64 : _ Encodings.t =
  {
    rows = Riscv64.rows ();
    print = Riscv64.print;
    assemble = Riscv64.assemble;
    label = (fun l -> Riscv64.Label l);
    held;
    edges;
  }

(* A row that writes in no register it reads has edges of its own. *)
let shape (row : Riscv64.row) =
  (row.operands, List.mem row.writes Isa.[ Apart; Over_first_alone ])

let lines = Encodings.lines riscv64 ~shape

(* Refusals *)

let refusals =
  let add = "add x, x, x" and lw = "lw x, m" and vadd = "vadd.vv v, v, v" in
  let vsetivli = "vsetivli x, imm, vtype" in
  [
    ("gp", add, [ x 10; x 11; x 3 ]);
    ("tp as a base", lw, [ x 10; at 4 ]);
    ("a register of floats for a general one", add, [ x 10; x 11; f 12 ]);
    ("a general one for a float", "fadd.s f, f, f", [ f 0; f 1; x 2 ]);
    ("a vector register for a float", "fadd.s f, f, f", [ f 0; f 1; v 2 ]);
    ("a register of floats for a vector", vadd, [ v 1; v 2; f 3 ]);
    ("a register past the last", vadd, [ v 1; v 2; v 32 ]);
    ("a register below the first", add, [ x 10; x 11; x (-1) ]);
    ("a register for memory", lw, [ x 10; x 11 ]);
    ("memory for a register", add, [ x 10; x 11; at 12 ]);
    ("a displacement past 2047", lw, [ x 10; at 11 ~disp:2048 ]);
    ("a displacement below -2048", "sw x, m", [ x 10; at 11 ~disp:(-2049) ]);
    ("a displacement for lanes", "vle32.v v, m", [ v 1; at 11 ~disp:16 ]);
    ("a constant past 2047", "addi x, x, imm", [ x 10; x 11; imm 2048 ]);
    ("a constant below -2048", "addi x, x, imm", [ x 10; x 11; imm (-2049) ]);
    ( "a constant of 64 bits whose low ones fit",
      "addi x, x, imm",
      [ x 10; x 11; Immediate Int64.min_int ] );
    ("a constant of lanes past 15", "vadd.vi v, v, imm", [ v 1; v 2; imm 16 ]);
    ("a negative constant of 20 bits", "lui x, imm", [ x 10; imm (-1) ]);
    ("a count past the width", "slliw x, x, imm", [ x 10; x 11; imm 32 ]);
    ("more than 31 lanes by a constant", vsetivli, [ x 0; imm 32; imm 0xd0 ]);
    ("a group of two registers", vsetivli, [ x 0; imm 4; imm 0xd1 ]);
    ("lanes wider than their part", vsetivli, [ x 0; imm 1; imm 0xdf ]);
    ("lanes in a quarter of a register", vsetivli, [ x 0; imm 1; imm 0xc6 ]);
    ("a rounding to the nearest", "fcvt.w.s x, f, rm", [ x 10; f 10; imm 0 ]);
    ("a vector widened over itself", "vzext.vf2 v, v", [ v 2; v 2 ]);
    ( "one gathered over its lanes' numbers",
      "vrgather.vv v, v, v",
      [ v 2; v 1; v 2 ] );
    ("a merge over its mask", "vmerge.vvm v, v, v, v0", [ v 0; v 1; v 2; v 0 ]);
    ( "a merge from its mask",
      "vmerge.vim v, v, imm, v0",
      [ v 1; v 0; imm 3; v 0 ] );
    ("a merge of its mask", "vmerge.vvm v, v, v, v0", [ v 1; v 2; v 0; v 0 ]);
    ( "a mask in another register",
      "vmerge.vvm v, v, v, v0",
      [ v 1; v 2; v 3; v 4 ] );
    ("a register for a label", "blt x, x, label", [ x 10; x 11; x 12 ]);
    ("too few arguments", add, [ x 10; x 11 ]);
    ("too many", "ret", [ x 10 ]);
  ]

(* By the manual, the sums of products, whose register is a term, and
   [vslideup], which leaves the first lanes as they were. A function called may
   write the register its address is in. *)
let reads_destination (row : Riscv64.row) =
  List.exists
    (fun prefix -> String.starts_with ~prefix row.mnemonic)
    [
      "jalr";
      "vmacc.";
      "vfmacc.";
      "vfmsac.";
      "vfnmsac.";
      "vfnmacc.";
      "vslideup.";
    ]

(* By the manual, what widens, slides up or gathers: its result is in no
   register it reads. *)
let writes_apart (row : Riscv64.row) =
  List.exists
    (fun prefix -> String.starts_with ~prefix row.mnemonic)
    [ "vfwcvt."; "vsext."; "vzext."; "vrgather."; "vslideup." ]

let row = Encodings.row riscv64
let ins name (args : Riscv64.arg list) = Listing.Ins (row name, args)

let words lines =
  let code = Riscv64.assemble lines in
  Array.init
    (String.length code / 4)
    (fun i -> Int32.to_int (String.get_int32_le code (4 * i)) land 0xffffffff)

let encodes_vtypes () =
  let is_encoded n =
    match words [ ins "vsetivli x, imm, vtype" [ x 0; imm 4; imm n ] ] with
    | [| word |] ->
        equal ~msg:"its field" int n ((word lsr 20) land 1023);
        true
    | _ -> failf "%d: not one instruction" n
    | exception Invalid_argument _ -> false
  in
  equal (list int) (List.sort compare vtypes)
    (List.filter is_encoded (List.init 1024 Fun.id))

(* Each instruction of vectors, with its result over each vector it reads. *)
let refuses_overlaps () =
  let check (row : Riscv64.row) =
    let read = List.tl (List.mapi held row.operands) in
    let is_refused result =
      match Riscv64.assemble [ Listing.Ins (row, result :: read) ] with
      | (_ : string) -> false
      | exception Invalid_argument _ -> true
    in
    let check_over operand arg =
      match operand with
      | Riscv64.V _ ->
          equal ~msg:row.name bool (writes_apart row) (is_refused arg)
      | _ -> ()
    in
    List.iter2 check_over (List.tl row.operands) read
  in
  let writes_lanes (row : Riscv64.row) =
    match row.operands with V _ :: _ -> true | _ -> false
  in
  List.iter check (List.filter writes_lanes (Riscv64.rows ()))

(* Labels *)

let signed ~count n = if n >= 1 lsl (count - 1) then n - (1 lsl count) else n

(* The condition that the conditional jump [w] tests and its distance, by the
   manual's format. *)
let jump_of w =
  let field from count at = ((w lsr from) land ((1 lsl count) - 1)) lsl at in
  let d = field 31 1 12 + field 25 6 5 + field 8 4 1 + field 7 1 11 in
  if w land 127 = 0x63 then Some (field 12 3 0, signed ~count:13 d) else None

(* What the [auipc] and the [addi] at [at] leave in the register: the first adds
   its 20 bits times 4096 to its own address, and the second its 12. *)
let address words at ~register =
  let high = words.(at) and low = words.(at + 1) in
  equal ~msg:"auipc" int (0x17 + (register lsl 7)) (high land 0xfff);
  equal ~msg:"addi" int
    (0x13 + (register lsl 7) + (register lsl 15))
    (low land 0xfffff);
  (4 * at)
  + (signed ~count:20 (high lsr 12) * 4096)
  + signed ~count:12 (low lsr 20)

(* Where the jump at the [i]th of [words] ends, if [condition] holds or if it
   does not: at its label, or over a jump to the address in [t6]. A condition's
   inverse is one bit away. *)
let lands words ~condition ~holds i =
  let tested, d = require_some (jump_of words.(i)) in
  if tested = condition then if holds then i + (d / 4) else i + 1
  else begin
    equal ~msg:"the condition" int (condition lxor 1) tested;
    equal ~msg:"its distance" int 16 d;
    equal ~msg:"jr t6" int 0xf8067 words.(i + 3);
    if holds then address words (i + 1) ~register:31 / 4 else i + 4
  end

(* [addi zero, zero, n], which tells the places of a listing apart. *)
let mark n = ins "addi x, x, imm" [ x 0; x 0; imm n ]
let marked n = 0x13 lor (n lsl 20)
let nops n = List.init n (fun _ -> mark 0)

let conditions =
  [ ("beq", 0); ("bne", 1); ("blt", 4); ("bge", 5); ("bltu", 6); ("bgeu", 7) ]

(* Blocks of code: each starts by its label and the mark [1 + i], and ends by a
   jump to the label of one, then the mark [101 + i]. *)
let blocks =
  let block =
    Gen.(
      triple
        (frequency [ (1, int_range 0 20); (2, int_range 900 1100) ])
        (of_list conditions) (int_range 0 3))
  in
  Gen.list ~size:(Gen.constant 4) block

let reaches_labels =
  prop "a conditional jump goes where its label is, however far" blocks
  @@ fun blocks ->
  let block i (n, (name, _), target) =
    let jump = ins (name ^ " x, x, label") [ x 10; x 11; Label target ] in
    (Listing.Mark i :: mark (1 + i) :: nops n) @ [ jump; mark (101 + i) ]
  in
  let words = words (List.concat (List.mapi block blocks)) in
  let place n = require_some (Array.find_index (( = ) (marked n)) words) in
  let check i (n, (_, condition), target) =
    let jump = place (1 + i) + 1 + n in
    let lands holds = lands words ~condition ~holds jump in
    let is_far = place (101 + i) - jump = 4 in
    cover "one instruction" (not is_far);
    cover "four" is_far;
    equal ~msg:"taken" int (place (1 + target)) (lands true);
    equal ~msg:"not taken" int (place (101 + i)) (lands false)
  in
  List.iteri check blocks

(* The instructions of a jump over [n] others. *)
let jump_size ~ahead n =
  let jump = ins "blt x, x, label" [ x 10; x 11; Label 0 ] in
  let lines =
    if ahead then (jump :: nops n) @ [ Mark 0 ]
    else (Listing.Mark 0 :: nops n) @ [ jump ]
  in
  Array.length (words lines) - n

(* 4 KiB is 1024 instructions, four of which may be the jump's own. *)
let short_jumps () =
  equal ~msg:"ahead" (pair int int) (1, 4)
    (jump_size ~ahead:true 1019, jump_size ~ahead:true 1020);
  equal ~msg:"behind" (pair int int) (1, 4)
    (jump_size ~ahead:false 1023, jump_size ~ahead:false 1024)

let addresses =
  let gap =
    Gen.(one_of [ int_range 0 5000; map (fun k -> 4096 * k) (int_range 0 9) ])
  in
  prop "lla gives the address of its label" (Gen.pair Gen.bool gap)
  @@ fun (ahead, gap) ->
  let data = Listing.Data (String.make (4 * gap) '\000') in
  let lla = ins "lla x, label" [ x 10; Label 0 ] in
  let words, at, expected =
    if ahead then (words [ lla; data; Mark 0 ], 0, (4 * gap) + 8)
    else (words [ Mark 0; data; lla ], gap, 0)
  in
  equal ~msg:"the address" int expected (address words at ~register:10)

(* Bytes leave what follows them at any place, and a jump reaches even ones. *)
let odd_jump () =
  let jump = ins "beq x, x, label" [ x 10; x 11; Label 0 ] in
  raises_match (Exn.invalid_arg ~sub:"beq x, x, label: ") (fun () ->
      Riscv64.assemble [ jump; Data "\000\000\000"; Mark 0; ins "ret" [] ])

let aligns_data () =
  equal string "\x67\x80\x00\x00\000\000\000\000abc\000defg"
    (Riscv64.assemble
       [ ins "ret" []; Align 8; Data "abc"; Align 4; Data "defg" ])

(* A loop, as a kernel has it. *)
let loop =
  let i = x 5 and a = v 1 in
  [
    Listing.Mark 0;
    ins "bge x, x, label" [ i; x 6; Label 1 ];
    ins "sh2add x, x, x" [ x 7; i; x 11 ];
    ins "vsetivli x, imm, vtype" [ x 0; imm 8; imm 0xd0 ];
    ins "vle32.v v, m" [ a; at 7 ];
    ins "vfmacc.vf v, f, v" [ a; f 10; v 2 ];
    ins "vmfne.vv v, v, v" [ v 0; a; a ];
    ins "vmerge.vim v, v, imm, v0" [ a; a; imm (-1); v 0 ];
    ins "vse32.v v, m" [ a; at 7 ];
    ins "fcvt.w.s x, f, rm" [ x 12; f 8; imm 1 ];
    ins "sd x, m" [ x 12; at 2 ~disp:(-16) ];
    ins "addiw x, x, imm" [ i; i; imm 1 ];
    ins "beq x, x, label" [ x 0; x 0; Label 0 ];
    Mark 1;
    ins "ret" [];
  ]

let test_print () =
  print_string (Riscv64.print loop);
  expect (output ())
  @@ __POS_OF__
       {|
    .L0:
            bge     t0, t1, .L1
            sh2add  t2, t0, a1
            vsetivli zero, 8, e32, m1, ta, ma
            vle32.v v1, 0(t2)
            vfmacc.vf v1, fa0, v2
            vmfne.vv v0, v1, v1
            vmerge.vim v1, v1, -1, v0
            vse32.v v1, 0(t2)
            fcvt.w.s a2, fs0, rtz
            sd      a2, -16(sp)
            addiw   t0, t0, 1
            beq     zero, zero, .L0
    .L1:
            ret
    |}

(* The text of a jump past 4 KiB. *)
let far_text () =
  Riscv64.print
    ((ins "bltu x, x, label" [ x 10; x 11; Label 3 ] :: nops 1022) @ [ Mark 3 ])
  |> String.split_on_char '\n'
  |> List.filter (fun line -> String.trim line <> "addi    zero, zero, 0")
  |> String.concat "\n" |> print_string;
  expect (output ())
  @@ __POS_OF__
       {|
            bgeu    a0, a1, .L4
            lla     t6, .L3
            jr      t6
    .L4:
    .L3:
    |}

let () =
  exit
    (run "Riscv64"
       [
         group "rows" (Encodings.row_tests riscv64 ~reads_destination lines);
         group "assemble"
           [
             Encodings.bytes_test riscv64 lines;
             test "encodes each vtype that leaves other lanes to chance"
               encodes_vtypes;
             test "refuses a result over an operand where the manual does"
               refuses_overlaps;
             reaches_labels;
             test "a jump takes four instructions from 4 KiB" short_jumps;
             addresses;
             test "pads with zeros to a boundary" aligns_data;
           ];
         group "assemble refuses"
           (test "a jump to an odd byte" odd_jump
           :: Encodings.refusal_tests riscv64 ~jump:"beq x, x, label" refusals);
         group "print"
           [
             test "writes a line for each instruction and label" test_print;
             test "writes a jump past 4 KiB as three" far_text;
             test "refuses an argument of another kind" (fun () ->
                 raises_match (Exn.invalid_arg ?sub:None) (fun () ->
                     Riscv64.print [ ins "add x, x, x" [ x 0; x 1; v 2 ] ]));
           ];
       ])
