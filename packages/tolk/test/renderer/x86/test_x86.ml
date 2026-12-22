open Windtrap
open Tolk

(* The lines of encodings.txt: every row's, and those of its form on memory. *)

let rows =
  List.concat_map
    (fun row -> row :: Option.to_list (X86.on_memory row))
    (X86.rows ())

(* A register for each place of an operand, so that two exchanged show. *)
let number i = List.nth [ 1; 2; 3; 6 ] i
let vector n = X86.Register (16 + n)
let at ?index ?(disp = 0) base = X86.Memory { base; index; disp }

(* Where an encoding changes: an immediate or a displacement leaves one byte, or
   reaches a bound of its width. *)
let around_byte = [ 0; 1; -1; 127; -127; 128; -128; -129 ]
let least bits = Int64.(neg (shift_left 1L (bits - 1)))
let greatest bits = Int64.(sub (shift_left 1L (bits - 1)) 1L)

let immediates (row : X86.row) bits =
  let unsigned = bits < 32 || (bits = 32 && row.code.prefix <> X86.Legacy 64) in
  let bounds =
    [ least bits; greatest bits ]
    @ if unsigned then [ Int64.(sub (shift_left 1L bits) 1L) ] else []
  in
  let near =
    if bits = 8 then [ 0L; 1L; 2L ] else List.map Int64.of_int around_byte
  in
  List.map (fun v -> X86.Immediate v) (near @ bounds)

(* Bases 4 and 12 take a SIB byte, 5 and 13 a displacement. *)
let addresses =
  let bases = [ 0; 4; 5; 7; 8; 12; 13; 15 ] in
  let disps = around_byte @ [ -0x8000_0000; 0x7fff_ffff ] in
  List.concat
    [
      List.map (fun base -> at base) bases;
      List.map (fun base -> at base ~index:(1, 4)) bases;
      List.map (fun base -> at base ~disp:8) bases;
      List.map (fun i -> at 0 ~index:(i, 8)) [ 0; 5; 7; 8; 12; 13; 15 ];
      List.map (fun scale -> at 3 ~index:(9, scale)) [ 1; 2; 4; 8 ];
      List.map (fun disp -> at 0 ~disp) disps;
      List.map (fun disp -> at 12 ~index:(13, 2) ~disp) disps;
    ]

let held i = function
  | X86.R (_, Rax) -> X86.Register 0
  | R _ -> Register (number i)
  | V _ -> vector (number i)
  | M _ -> at (number i) ~index:(9, 4) ~disp:64
  | Imm _ -> Immediate 5L
  | Target -> Label 0

let edges (row : X86.row) = function
  | X86.R (_, Rax) -> []
  | R (w, _) ->
      (* Bytes 4 to 7 are the low ones of rsp, rbp, rsi and rdi. *)
      let more = if w = 8 then [ 3; 4; 5; 6 ] else [] in
      List.map (fun n -> X86.Register n) ([ 0; 7; 8; 15 ] @ more)
  | V _ -> List.map vector [ 0; 7; 8; 15 ]
  | M 0 -> [ Label 0; Label 1 ]
  | M _ -> addresses @ [ Label 0; Label 1 ]
  | Imm (bits, _) -> immediates row bits
  | Target -> [ Label 0; Label 1 ]

let x86 : _ Encodings.t =
  {
    rows;
    print = X86.print;
    assemble = X86.assemble;
    label = (fun l -> X86.Label l);
    held;
    edges;
  }

(* Arithmetic on rax holds an immediate apart. *)
let on_rax (row : X86.row) =
  match row.operands with
  | [ R _; Imm (_, Arith) ] ->
      Encodings.vary x86 row [ X86.Register 0; Immediate 5L ]
  | _ -> []

(* The form of the prefix, and the place of each operand with what of its width
   shows in bytes. What takes a label is a shape of its own. *)
let shape (row : X86.row) =
  let operand = function
    | X86.R (w, place) -> X86.R ((if w = 8 then 8 else 0), place)
    | V (_, place) -> V (0, place)
    | M _ -> M 0
    | (Imm _ | Target) as o -> o
  in
  let prefix =
    match row.code.prefix with
    | Legacy size -> `Legacy size
    | Vex { map; w; _ } -> `Vex (map = 1 && not w)
  in
  let takes_label o = o = X86.Target || o = X86.M 0 in
  let label = if List.exists takes_label row.operands then row.name else "" in
  (prefix, List.map operand row.operands, label)

let lines = Encodings.lines x86 ~shape ~more:on_rax

(* Refusals *)

let rax = X86.Register 0
let load = "mov r32, m32"

let refusals =
  [
    ("an index rsp", load, [ rax; at 0 ~index:(4, 1) ]);
    ("a scale", load, [ rax; at 0 ~index:(1, 3) ]);
    ("a displacement too large", load, [ rax; at 0 ~disp:0x8000_0000 ]);
    ("one too small", load, [ rax; at 0 ~disp:(-0x8000_0001) ]);
    ("a vector register as a base", load, [ rax; at 16 ]);
    ("one as an index", load, [ rax; at 0 ~index:(16, 1) ]);
    ("one for a general", "add r32, r32", [ rax; vector 0 ]);
    ( "a general for a vector",
      "vpxor xmm, xmm, xmm",
      [ vector 0; vector 0; rax ] );
    ( "a vector register past the last",
      "vpxor xmm, xmm, xmm",
      [ vector 0; vector 0; vector 16 ] );
    ("a register for memory", load, [ rax; rax ]);
    ("memory for a register", "add r32, r32", [ rax; at 0 ]);
    ("an integer for a register", "add r32, r32", [ rax; Immediate 0L ]);
    ("a register for a label", "jl rel32", [ rax ]);
    ("an immediate past 8 bits", "shl r32, imm8", [ rax; Immediate 256L ]);
    ("one past 32", "add r32, imm32", [ rax; Immediate 0x1_0000_0000L ]);
    ( "one past 32 signed, extended to 64",
      "add r64, imm32",
      [ rax; Immediate 0x8000_0000L ] );
    ("too few arguments", "add r32, r32", [ rax ]);
    ("too many", "ret", [ rax ]);
    ("a dividend out of rax", "idiv r32, r32", [ Register 1; Register 2 ]);
  ]

(* The instructions that read the register they write, by their mnemonic and
   number of operands: [imul] of three writes a product of the other two, and a
   function called by its address may write the register that holds it. *)
let reads_destination (row : X86.row) =
  match (row.mnemonic, List.length row.operands) with
  | ("add" | "or" | "and" | "sub" | "xor" | "imul"), 2 -> true
  | "neg", 1 -> true
  | "call", 1 -> row.operands <> [ X86.Target ]
  | ("shl" | "shr" | "sar" | "div" | "idiv"), 2 -> true
  | mnemonic, 2 when String.starts_with ~prefix:"cmov" mnemonic -> true
  | mnemonic, 3 ->
      let starts prefix = String.starts_with ~prefix mnemonic in
      List.exists starts [ "vfmadd"; "vfmsub"; "vfnmadd"; "vfnmsub" ]
  | _ -> false

let row = Encodings.row x86

let places_data () =
  let of_table l = Listing.Ins (row "lea r64, m", [ rax; X86.Label l ]) in
  let code = X86.assemble [ Mark 0; of_table 1; Mark 1; Data "ab" ] in
  equal string "\x48\x8d\x05\x00\x00\x00\x00ab" code

let aligns_data () =
  let code = X86.assemble [ Data "ab"; Align 8; Data "cd"; Align 2 ] in
  equal string "ab\000\000\000\000\000\000cd" code

(* A loop, as a kernel has it. *)
let test_print () =
  let i = X86.Register 2 and x = vector 0 in
  let a = at 1 ~index:(8, 4) ~disp:32 in
  print_string
    (X86.print
       [
         Mark 0;
         Ins (row "cmp r32, imm32", [ i; Immediate 64L ]);
         Ins (row "jge rel32", [ Label 1 ]);
         Ins (row "vmovups ymm, m256", [ x; a ]);
         Ins (row "vaddps ymm, ymm, ymm", [ x; x; vector 9 ]);
         Ins (row "vmovups m256, ymm", [ a; x ]);
         Ins (row "lea r64, m", [ Register 8; at 4 ~disp:(-8) ]);
         Ins (row "jl rel32", [ Label 0 ]);
         Mark 1;
         Ins (row "lea r64, m", [ Register 8; Label 2 ]);
         Ins (row "ret", []);
         Align 32;
         Mark 2;
         Data (String.init 18 Char.chr);
       ]);
  expect (output ())
  @@ __POS_OF__
       {|
    .L0:
            cmp     edx, 64
            jge     .L1
            vmovups ymm0, ymmword ptr [rcx + 4*r8 + 32]
            vaddps  ymm0, ymm0, ymm9
            vmovups ymmword ptr [rcx + 4*r8 + 32], ymm0
            lea     r8, [rsp - 8]
            jl      .L0
    .L1:
            lea     r8, [rip + .L2]
            ret
            .balign 32, 0
    .L2:
            .byte   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
            .byte   16, 17
    |}

let () =
  exit
    (run "X86"
       [
         group "rows" (Encodings.row_tests x86 ~reads_destination lines);
         group "assemble"
           [
             Encodings.bytes_test x86 lines;
             test "gives data as it is" places_data;
             test "pads with zeros to a boundary" aligns_data;
           ];
         group "assemble refuses"
           (Encodings.refusal_tests x86 ~jump:"jl rel32" refusals);
         group "print"
           [
             test
               "writes a line for each instruction and label, and data by bytes"
               test_print;
             test "refuses an argument of another kind" (fun () ->
                 raises_match (Exn.invalid_arg ?sub:None) (fun () ->
                     X86.print [ Ins (row "add r32, r32", [ rax; vector 0 ]) ]));
           ];
       ])
