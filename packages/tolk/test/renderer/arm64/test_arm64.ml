open Windtrap
open Tolk

(* The lines of encodings.txt *)

(* A register for each place of an operand, so that two exchanged show. *)
let number i = List.nth [ 1; 2; 3; 6 ] i
let x n = Arm64.Register n
let sp = x 31
let v n = Arm64.Register (32 + n)
let lane n i = Arm64.Element (32 + n, i)
let imm n = Arm64.Immediate (Int64.of_int n)
let at ?(disp = 0) base = Arm64.Memory { base; offset = Disp disp }
let indexed base n scale = Arm64.Memory { base; offset = Index (n, scale) }

(* The immediates of a logical instruction on [w] bits: a run of [ones] ones
   rotated [r] to the right in an element of [size] bits, repeated. Each is with
   the field the manual gives it. *)
let logicals w =
  let immediate size ones r =
    let set v i =
      if (i + r) mod size < ones then Int64.(logor v (shift_left 1L i)) else v
    in
    let n = if size = 64 then 1 lsl 22 else 0 in
    let element =
      match size with 2 -> 60 | 4 -> 56 | 8 -> 48 | 16 -> 32 | _ -> 0
    in
    ( (size, ones, r),
      List.fold_left set 0L (List.init w Fun.id),
      n lor (r lsl 16) lor ((element lor (ones - 1)) lsl 10) )
  in
  let of_size size =
    List.concat_map
      (fun ones -> List.init size (immediate size ones))
      (List.init (size - 1) succ)
  in
  List.concat_map of_size
    (List.filter (fun s -> s <= w) [ 2; 4; 8; 16; 32; 64 ])

let logical_edges w =
  let is_edge (size, ones, r) =
    (ones = 1 || ones = size - 1) && (r <= 1 || r = size - 1)
  in
  List.filter_map
    (fun (shape, v, _) -> if is_edge shape then Some v else None)
    (logicals w)

let immediates kind =
  let ints = List.map Int64.of_int in
  match kind with
  | Arm64.Logical w -> logical_edges w
  | Uint (bits, _) -> ints [ 0; 1; 1 lsl (bits - 1); (1 lsl bits) - 1 ]
  | Arith -> ints [ 0; 1; 4095; 4096; 0x800000; 0xfff000 ]
  | Halfword w -> ints (List.filter (fun n -> n < w) [ 0; 16; 32; 48 ])
  | Scale -> ints [ 0; 1; 32; 63 ]
  | Lsl w | Shl w -> ints [ 0; 1; w - 1 ]
  | Shr elt -> ints [ 1; 2; elt ]
  | Byte -> ints [ 0; 1; 16; 32; 128; 255 ]
  | Cond | Cond_not -> ints [ 0; 1; 2; 3; 4; 5; 10; 11 ]

(* A displacement is counted in the access's bytes up to 4095 of them, and
   otherwise in bytes from -256 to 255. *)
let addresses bits =
  let bytes = bits / 8 in
  let disps = [ 1; -1; 255; -256; bytes; 2048 * bytes; 4095 * bytes ] in
  List.concat
    [
      List.map at [ 0; 15; 16; 30; 31 ];
      List.map (fun disp -> at 2 ~disp) disps;
      List.map (fun n -> indexed 2 n bytes) [ 0; 15; 16; 30 ];
      [ indexed 2 9 1; indexed 31 9 bytes ];
    ]

let held i = function
  | Arm64.R _ | Sp _ -> x (number i)
  | V _ -> v (number i)
  | Lane _ -> lane (number i) 1
  | M _ -> at (number i) ~disp:16
  | Imm (Logical _) -> imm 6
  | Imm (Halfword _) -> imm 16
  | Imm _ -> imm 5
  | Target _ -> Label 0

let edges _ = function
  | Arm64.R _ -> List.map x [ 0; 15; 16; 30 ]
  | Sp _ -> List.map x [ 0; 15; 16; 30; 31 ]
  | V _ -> List.map v [ 0; 15; 16; 31 ]
  | Lane (elt, _, index) ->
      let last = (128 / elt) - 1 in
      let lanes = List.filter (fun i -> i <= last) [ 0; 1; 2; 4; 8 ] in
      let registers =
        if elt = 16 && index = Hlm then [ 0; 15 ] else [ 0; 15; 16; 31 ]
      in
      List.map (fun n -> lane n 1) registers
      @ List.map (lane 1) (lanes @ [ last ])
  | M bits -> addresses bits
  | Imm kind -> List.map (fun v -> Arm64.Immediate v) (immediates kind)
  | Target _ -> [ Label 0; Label 1 ]

let arm64 : _ Encodings.t =
  {
    rows = Arm64.rows ();
    print = Arm64.print;
    assemble = Arm64.assemble;
    label = (fun l -> Arm64.Label l);
    held;
    edges;
  }

(* The place of each operand: a register's width shows elsewhere in the word. *)
let shape (row : Arm64.row) =
  let operand = function
    | Arm64.R (_, at) -> Arm64.R (0, at)
    | V (_, at) -> V ((0, 0), at)
    | o -> o
  in
  List.map operand row.operands

(* No assembler names the matrix unit's operations. *)
let amx_rows, named =
  List.partition
    (fun (r : Arm64.row) -> String.starts_with ~prefix:"amx." r.mnemonic)
    (Arm64.rows ())

let lines = Encodings.lines { arm64 with rows = named } ~shape

(* Refusals *)

let refusals =
  let add = "add x, x, x" and load = "ldr w, m" and fmla = "fmla v.4s, v.4s" in
  let vadd = "add v.4s, v.4s, v.4s" in
  [
    ("x18", add, [ x 0; x 1; x 18 ]);
    ("x18 as a base", load, [ x 0; at 18 ]);
    ("x18 as an index", load, [ x 0; indexed 1 18 4 ]);
    ("x18 for the matrix unit", "amx.ldx x", [ x 18 ]);
    ("the stack pointer for a general register", add, [ sp; x 1; x 2 ]);
    ("it as an index", load, [ x 0; indexed 1 31 4 ]);
    ("a vector register for a general one", add, [ x 0; x 1; v 2 ]);
    ("a general one for a vector", vadd, [ v 0; v 1; x 2 ]);
    ("a vector register past the last", vadd, [ v 0; v 1; v 32 ]);
    ("a register for a lane", fmla ^ ", v.s[]", [ v 0; v 1; v 2 ]);
    ("a lane past the last", fmla ^ ", v.s[]", [ v 0; v 1; lane 2 4 ]);
    ( "a lane of halves past v15",
      "fmla v.8h, v.8h, v.h[]",
      [ v 0; v 1; lane 16 0 ] );
    ("a register for memory", load, [ x 0; x 1 ]);
    ("memory for a register", add, [ x 0; x 1; at 2 ]);
    ("a displacement below -256", load, [ x 0; at 1 ~disp:(-257) ]);
    ("one past 255 and no element", load, [ x 0; at 1 ~disp:257 ]);
    ("one past 4095 elements", load, [ x 0; at 1 ~disp:16384 ]);
    ("a scale", load, [ x 0; indexed 1 2 2 ]);
    ("an immediate that is negative", "add x, x, imm", [ x 0; x 1; imm (-1) ]);
    ("one past 12 bits", "add x, x, imm", [ x 0; x 1; imm 4097 ]);
    ("one past 24", "add x, x, imm", [ x 0; x 1; imm 0x1000000 ]);
    ("one past 16", "movz x, imm, lsl imm", [ x 0; imm 0x10000; imm 0 ]);
    ( "one of 64 bits whose low ones fit",
      "movz x, imm, lsl imm",
      [ x 0; Immediate Int64.min_int; imm 0 ] );
    ( "a part of a constant past 32 bits",
      "movz w, imm, lsl imm",
      [ x 0; imm 1; imm 32 ] );
    ("a count past the width", "lsl w, w, imm", [ x 0; x 1; imm 32 ]);
    ( "a right shift of lanes by none",
      "ushr v.4s, v.4s, imm",
      [ v 0; v 1; imm 0 ] );
    ("a condition there is not", "cset w, cond", [ x 0; imm 12 ]);
    ("a register for a label", "b.lt label", [ x 0 ]);
    ("too few arguments", add, [ x 0; x 1 ]);
    ("too many", "ret", [ x 0 ]);
  ]

(* By the manual, those that insert, those that add to a register, and [bsl],
   whose destination chooses. A function called may write the register its
   address is in. *)
let reads_destination (row : Arm64.row) =
  row.mnemonic = "blr"
  || List.mem row.mnemonic
       [ "movk"; "ins"; "mla"; "fmla"; "bsl"; "sdot"; "udot"; "usdot"; "smmla" ]

(* Words *)

let row = Encodings.row arm64
let ins name (args : Arm64.arg list) = Listing.Ins (row name, args)

let words lines =
  let code = Arm64.assemble lines in
  List.init
    (String.length code / 4)
    (fun i -> Printf.sprintf "%08lx" (String.get_int32_le code (4 * i)))

(* The field of [v] in the [and] of [w] bits, if it has one. *)
let field w v =
  let name = if w = 64 then "and x, x, imm" else "and w, w, imm" in
  match words [ ins name [ x 0; x 0; Immediate v ] ] with
  | [ word ] -> Some (int_of_string ("0x" ^ word) land 0x7ffc00)
  | _ -> None
  | exception Invalid_argument _ -> None

let encodes_logicals w () =
  let fields = List.map (fun (_, v, field) -> (v, Some field)) (logicals w) in
  equal
    (list (pair int64 (option int)))
    fields
    (List.map (fun (v, _) -> (v, field w v)) fields)

let logical_or_refused =
  let all = logicals 64 in
  let fields =
    Hashtbl.of_seq (List.to_seq all |> Seq.map (fun (_, v, f) -> (v, f)))
  in
  let run = Gen.of_list (List.map (fun (_, v, _) -> v) all) in
  let flipped =
    Gen.(
      let+ v = run and+ i = int_range 0 63 in
      Int64.(logxor v (shift_left 1L i)))
  in
  prop "refuses the integers that are not runs"
    (Gen.one_of [ run; flipped; Gen.int64 ])
    (fun v ->
      let attested = Hashtbl.find_opt fields v in
      cover "a run" (attested <> None);
      cover "none" (attested = None);
      equal (option int) attested (field 64 v))

(* A label's distance from a conditional jump has 19 bits, in instructions. *)
let around inner =
  let nop = ins "nop" [] in
  List.concat
    [
      [ Listing.Mark 0; ins "b.ge label" [ Label 1 ] ];
      List.init inner (fun _ -> nop);
      [ ins "b.lt label" [ Label 0 ]; Mark 1 ];
    ]

let ends words = List.filter (fun w -> w <> "d503201f") words

(* A listing one line short of 2^18, and one of as many. *)
let near = around ((1 lsl 18) - 5)
let far = around ((1 lsl 18) - 4)

let far_jumps () =
  equal (list string) [ "547fffaa"; "5480008b" ] (ends (words near));
  equal (list string)
    [ "5400004b"; "1403ffff"; "5400004a"; "17fc0001" ]
    (ends (words far))

(* The text of the same instructions. *)
let far_text () =
  Arm64.print far |> String.split_on_char '\n'
  |> List.filter (fun line -> String.trim line <> "nop")
  |> String.concat "\n" |> print_string;
  expect (output ())
  @@ __POS_OF__
       {|
    .L0:
            b.lt    .L3
            b       .L1
    .L3:
            b.ge    .L262144
            b       .L0
    .L262144:
    .L1:
    |}

(* The words of nx's amx.h: 0x201000 + 32 times the operation's number + the
   register's, and for [set] and [clr], of the number 17, + 0 and 1. *)
let amx =
  [
    ("amx.ldx x", [ "00201003" ]);
    ("amx.ldy x", [ "00201023" ]);
    ("amx.ldz x", [ "00201083" ]);
    ("amx.stz x", [ "002010a3" ]);
    ("amx.fma32 x", [ "00201183" ]);
    ("amx.set", [ "00201220" ]);
    ("amx.clr", [ "00201221" ]);
  ]

let amx_words () =
  let on_x3 (r : Arm64.row) =
    (r.name, words [ Ins (r, List.map (fun _ -> x 3) r.operands) ])
  in
  equal (list (pair string (list string))) amx (List.map on_x3 amx_rows)

(* A loop, as a kernel has it. *)
let test_print () =
  let i = x 2 and a = v 0 in
  print_string
    (Arm64.print
       [
         Mark 0;
         ins "cmp w, w" [ i; x 3 ];
         ins "b.ge label" [ Label 1 ];
         ins "add x, x, x, lsl imm" [ x 4; x 1; i; imm 2 ];
         ins "ldr q, m" [ a; at 4 ~disp:(-16) ];
         ins "ldr s, m" [ v 1; indexed 1 2 4 ];
         ins "fmla v.4s, v.4s, v.s[]" [ a; a; lane 1 0 ];
         ins "str q, m" [ a; at 31 ];
         ins "movz w, imm, lsl imm" [ x 5; imm 16256; imm 16 ];
         ins "csel w, w, w, cond" [ x 5; x 5; x 6; imm 11 ];
         ins "amx.fma32 x" [ x 5 ];
         ins "b label" [ Label 0 ];
         Mark 1;
         ins "ret" [];
       ]);
  expect (output ())
  @@ __POS_OF__
       {|
    .L0:
            cmp     w2, w3
            b.ge    .L1
            add     x4, x1, x2, lsl #2
            ldr     q0, [x4, #-16]
            ldr     s1, [x1, x2, lsl #2]
            fmla    v0.4s, v0.4s, v1.s[0]
            str     q0, [sp]
            movz    w5, #16256, lsl #16
            csel    w5, w5, w6, lt
            amx.fma32 x5
            b       .L0
    .L1:
            ret
    |}

let () =
  exit
    (run "Arm64"
       [
         group "rows" (Encodings.row_tests arm64 ~reads_destination lines);
         group "assemble"
           [
             Encodings.bytes_test arm64 lines;
             test "encodes each logical immediate of 32 bits"
               (encodes_logicals 32);
             test "encodes each logical immediate of 64 bits"
               (encodes_logicals 64);
             logical_or_refused;
             test "reaches past 1 MiB with two instructions" far_jumps;
             test "gives the matrix unit's words" amx_words;
           ];
         group "assemble refuses"
           (Encodings.refusal_tests arm64 ~jump:"b label" refusals);
         group "print"
           [
             test "writes a line for each instruction and label" test_print;
             test "writes a jump past 1 MiB as two" far_text;
             test "refuses an argument of another kind" (fun () ->
                 raises_match (Exn.invalid_arg ?sub:None) (fun () ->
                     Arm64.print [ ins "add w, w, w" [ x 0; x 1; v 2 ] ]));
           ];
       ])
