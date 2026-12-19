open Windtrap
open Tolk

(* The lines of encodings.txt. Every row has one, as has its form on memory, and
   the first row of each shape has one for each edge of each operand, the others
   held. *)

let rows =
  List.concat_map
    (fun row -> row :: Option.to_list (X86.on_memory row))
    X86.rows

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
  let unsigned = bits < 32 || (bits = 32 && row.prefix <> X86.Legacy 64) in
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

let edges row = function
  | X86.R (_, Rax) -> []
  | R (w, _) ->
      (* Bytes 4 to 7 are the low ones of rsp, rbp, rsi and rdi. *)
      let more = if w = 8 then [ 3; 4; 5; 6 ] else [] in
      List.map (fun n -> X86.Register n) ([ 0; 7; 8; 15 ] @ more)
  | V _ -> List.map vector [ 0; 7; 8; 15 ]
  | M _ -> addresses
  | Imm (bits, _) -> immediates row bits
  | Target -> [ Label 0; Label 1 ]

let replace l i x = List.mapi (fun j y -> if j = i then x else y) l

let edge_lines (row : X86.row) =
  let held = List.mapi held row.operands in
  let vary args =
    List.concat
      (List.mapi
         (fun i operand ->
           List.map (fun x -> replace args i x) (edges row operand))
         row.operands)
  in
  (* Arithmetic on rax holds an immediate apart. *)
  let on_rax =
    match row.operands with
    | [ R _; Imm (_, Arith) ] -> vary (replace held 0 (X86.Register 0))
    | _ -> []
  in
  List.map (fun args -> X86.Ins (row, args)) (vary held @ on_rax)

let is_jump (row : X86.row) = List.mem X86.Target row.operands
let takes_label (row : X86.row) = List.mem (X86.M 0) row.operands
let line_text line = String.trim (X86.print [ line ])

(* What an encoding depends on but its opcode: the form of its prefix, and the
   place of each operand with what of its width shows in bytes. *)
let shape (row : X86.row) =
  let operand = function
    | X86.R (w, place) -> X86.R ((if w = 8 then 8 else 0), place)
    | V (_, place) -> V (0, place)
    | M _ -> M 0
    | (Imm _ | Target) as o -> o
  in
  let prefix =
    match row.prefix with
    | Legacy size -> `Legacy size
    | Vex { map; w; _ } -> `Vex (map = 1 && not w)
  in
  (prefix, List.map operand row.operands)

(* A jump goes to the first line and past the last, each farther from it than a
   distance of one byte reaches. *)
let lines =
  let shapes = Hashtbl.create 64 in
  let of_row (row : X86.row) =
    let shape = shape row in
    let fresh = not (Hashtbl.mem shapes shape) in
    Hashtbl.replace shapes shape ();
    let line = X86.Ins (row, List.mapi held row.operands) in
    let of_label l = X86.Ins (row, [ Register (number 0); Label l ]) in
    (line :: (if fresh || is_jump row then edge_lines row else []))
    @ if takes_label row then [ of_label 0; of_label 1 ] else []
  in
  let seen = Hashtbl.create 4096 in
  List.concat_map of_row rows
  |> List.filter (fun line ->
      let text = line_text line in
      let fresh = not (Hashtbl.mem seen text) in
      Hashtbl.replace seen text ();
      fresh)

let hex s =
  String.concat ""
    (List.map
       (fun c -> Printf.sprintf "%02x" (Char.code c))
       (List.of_seq (String.to_seq s)))

(* The corpus

   Its lines are an instruction's bytes, a tab and its text. *)

let corpus = Filename.concat (Sys.getcwd ()) "encodings.txt"

let attested () =
  let parse line =
    match String.split_on_char '\t' line with
    | [ bytes; text ] -> (text, bytes)
    | _ -> failwith ("encodings.txt: not an encoding: " ^ line)
  in
  In_channel.with_open_bin corpus In_channel.input_all
  |> String.split_on_char '\n'
  |> List.filter (fun l -> l <> "")
  |> List.map parse

let write encodings =
  let line (text, bytes) = Printf.sprintf "%s\t%s\n" bytes text in
  String.concat "" (List.map line encodings)

(* Under [-u] a new line is written without bytes, which gen/assemble.py
   fills. *)
let test_lines () =
  let bytes = Hashtbl.of_seq (List.to_seq (attested ())) in
  let keep line =
    let text = line_text line in
    (text, Option.value (Hashtbl.find_opt bytes text) ~default:"")
  in
  expect_file ~file:corpus (write (List.map keep lines))

let encodings () =
  let code = X86.assemble ((X86.Mark 0 :: lines) @ [ X86.Mark 1 ]) in
  let start = ref 0 in
  let encoding line =
    let size = String.length (X86.assemble [ X86.Mark 0; line; Mark 1 ]) in
    let bytes = String.sub code !start size in
    start := !start + size;
    (line_text line, hex bytes)
  in
  let encodings = List.map encoding lines in
  equal ~msg:"bytes of no line" int (String.length code) !start;
  encodings

let test_bytes () = equal text (write (attested ())) (write (encodings ()))

(* Refusals *)

let row name =
  match List.find_opt (fun (r : X86.row) -> r.name = name) rows with
  | Some r -> r
  | None -> failwith ("no row " ^ name)

let refuses name args =
  raises_match
    (function
      | Invalid_argument m -> String.starts_with ~prefix:(name ^ ": ") m
      | _ -> false)
    (fun () -> X86.assemble [ Ins (row name, args) ])

let rax = X86.Register 0
let load = "mov r32, m32"

let refusals =
  let refuses name args () = refuses name args in
  [
    ("an index rsp", refuses load [ rax; at 0 ~index:(4, 1) ]);
    ("a scale", refuses load [ rax; at 0 ~index:(1, 3) ]);
    ("a displacement too large", refuses load [ rax; at 0 ~disp:0x8000_0000 ]);
    ("one too small", refuses load [ rax; at 0 ~disp:(-0x8000_0001) ]);
    ("a vector register as a base", refuses load [ rax; at 16 ]);
    ("one as an index", refuses load [ rax; at 0 ~index:(16, 1) ]);
    ("one for a general", refuses "add r32, r32" [ rax; vector 0 ]);
    ( "a general for a vector",
      refuses "vpxor xmm, xmm, xmm" [ vector 0; vector 0; rax ] );
    ( "a vector register past the last",
      refuses "vpxor xmm, xmm, xmm" [ vector 0; vector 0; vector 16 ] );
    ("a register for memory", refuses load [ rax; rax ]);
    ("memory for a register", refuses "add r32, r32" [ rax; at 0 ]);
    ("an integer for a register", refuses "add r32, r32" [ rax; Immediate 0L ]);
    ("a register for a label", refuses "jl rel32" [ rax ]);
    ("an immediate past 8 bits", refuses "shl r32, imm8" [ rax; Immediate 256L ]);
    ("one past 32", refuses "add r32, imm32" [ rax; Immediate 0x1_0000_0000L ]);
    ( "one past 32 signed, extended to 64",
      refuses "add r64, imm32" [ rax; Immediate 0x8000_0000L ] );
    ("too few arguments", refuses "add r32, r32" [ rax ]);
    ("too many", refuses "ret" [ rax ]);
    ("a dividend out of rax", refuses "idiv r32, r32" [ Register 1; Register 2 ]);
  ]

let refuses_label lines () =
  raises_match
    (function
      | Invalid_argument m -> String.starts_with ~prefix:"label 3 " m
      | _ -> false)
    (fun () -> X86.assemble lines)

let jump = X86.Ins (row "jl rel32", [ Label 3 ])

let names () =
  let names = List.map (fun (r : X86.row) -> r.name) X86.rows in
  equal (list string) (List.sort_uniq compare names) (List.sort compare names)

(* The instructions that read the register they write, by their mnemonic and
   number of operands: [imul] of three writes a product of the other two, and a
   function called may write the register its address is in. *)
let reads_destination (row : X86.row) =
  match (row.mnemonic, List.length row.operands) with
  | ("add" | "or" | "and" | "sub" | "xor" | "imul"), 2 -> true
  | ("neg" | "call"), 1 -> true
  | ("shl" | "shr" | "sar" | "div" | "idiv"), 2 -> true
  | ("cmovb" | "cmovae" | "cmove" | "cmovne" | "cmovl" | "cmovge"), 2 -> true
  | ("vfmadd213ss" | "vfmadd213sd" | "vfmadd213ps" | "vfmadd213pd"), 3 -> true
  | ("vfmadd231ss" | "vfmadd231sd" | "vfmadd231ps" | "vfmadd231pd"), 3 -> true
  | _ -> false

let tied () =
  let names p =
    List.map (fun (r : X86.row) -> r.name) (List.filter p X86.rows)
  in
  equal (list string) (names reads_destination) (names (fun r -> r.tied))

let places_data () =
  let of_table l = X86.Ins (row "lea r64, m", [ rax; Label l ]) in
  let code = X86.assemble [ Mark 0; of_table 1; Mark 1; Data "ab" ] in
  equal string "488d0500000000" (hex (String.sub code 0 7));
  equal string "ab" (String.sub code 7 2)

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
    .L2:
            .byte   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
            .byte   16, 17
    |}

let () =
  exit
    (run "X86"
       [
         group "rows"
           [
             test "each have a name of their own" names;
             test "are tied where they read the register they write" tied;
             test "each have a line in encodings.txt, and each shape its edges"
               test_lines;
           ];
         group "assemble"
           [
             test "gives the bytes of encodings.txt" test_bytes;
             test "gives data as it is" places_data;
           ];
         group "assemble refuses"
           (List.map (fun (name, f) -> test name f) refusals
           @ [
               test "a jump to a label placed nowhere" (refuses_label [ jump ]);
               test "a label placed twice"
                 (refuses_label [ X86.Mark 3; X86.Mark 3 ]);
             ]);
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
