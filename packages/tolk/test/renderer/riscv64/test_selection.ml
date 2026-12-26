open Windtrap
open Tolk
open Selection_kernels

(* What riscv64's instructions are for the kernels that the suite of the host's
   runs. Nothing here runs, and no host changes it. *)

let target arch =
  { Helpers.Target.empty with device = "CPU"; renderer = "RISCV64"; arch }

(* Each kernel has its registers and the lanes it sets checked. *)
let compile arch =
  let r = Riscv64.renderer (target arch) in
  let vector_bits =
    Option.fold r.registers ~none:0 ~some:(fun (f : Renderer.registers) ->
        8 * f.bytes)
  in
  let r = Checked.renderer r in
  fun k ->
    let prg = Selection_kernels.compile r k in
    Lane_state.check ~vector_bits prg;
    prg

(* A processor with no extension, one with the shortest vectors, one with
   vectors alone, and one with each extension that kernels use. *)
let base = "riscv64,rv64gc"
let shortest = "riscv64,rv64gc,v"
let vectors = "riscv64,rv64gc,v,zvl256b"
let each = "riscv64,rv64gc,v,zba,zbb,zfh,zfhmin,zvfh,zvfhmin,zvl256b"
let longest = "riscv64,rv64gc,v,zba,zbb,zfh,zfhmin,zvfh,zvfhmin,zvl512b"

(* An element alone and vectors that fill a register select every row but those
   of [programs_of_longest] and [sum_of_floats]. *)
let programs = lazy (List.map (compile each) (all ~bytes:32 [ 1 ]))

(* Each operation on some lanes, and the larger kernels, for processors that
   lack extensions. Without vectors each lane is the same code again, so two
   show it. *)
let programs_lacking ~lanes arch =
  lazy
    (List.map (fun c -> compile arch (one c lanes)) computations
    @ List.map (fun (k : kernel) -> compile arch k.sink) (kernels @ chosen))

(* Lanes past the 31st, whose number is in a register: one of a vector before a
   run of another, and a run after 40 lanes of another. *)
let programs_of_longest =
  let gathered lanes =
    compile longest (gathers ~n:64 { dt = Uint8; lanes; whole = true })
  in
  lazy
    [
      gathered
        (List.init 8 (fun i -> if i = 0 then First 40 else Second (40 + i)));
      gathered (List.init 64 (fun i -> if i < 40 then First i else Second i));
    ]

let programs_of_base = programs_lacking ~lanes:2 base
let programs_of_vectors = programs_lacking ~lanes:8 vectors
let programs_of_shortest = programs_lacking ~lanes:8 shortest
let compile = compile each

(* The sum that keeps a register of floats over its loop, which moves one float
   to another. *)
let sum_of_floats = lazy [ compile (total ~n:300 Add Float32).sink ]

(* The bits in all of the lanes that the line [l] sets, or 0. *)
let bits_set l =
  Scanf.sscanf_opt l " vsetivli zero, %d, e%d, m1," ( * )
  |> Option.value ~default:0

let computes_vectors k =
  let s = listing (compile k.sink) in
  satisfies ~claim:"sets lanes of 256 bits, and adds and stores some" string
    (fun s ->
      List.exists (fun l -> bits_set l = 256) (lines s)
      && (contains "vfadd.v" s || contains "vadd.v" s)
      && contains "vse" s)
    s

let is_jump = String.starts_with ~prefix:"b"

let keeps_rows k =
  satisfies ~claim:"multiplies whole rows, their lanes in order" string
    (fun s ->
      contains "vfmul.vv" s
      && List.for_all
           (fun shuffle -> not (contains shuffle s))
           [ "vslide"; "vrgather"; "vcompress" ])
    (String.concat "\n"
       (List.concat (innermost ~is_jump (listing (compile k.sink)))))

let loads_one_by_one k =
  satisfies ~claim:"loads an element at a time" string
    (fun s -> not (contains "vle" s))
    (listing (compile k.sink))

let copies_four_registers k =
  let is_store l = String.starts_with ~prefix:"vse" (String.trim l) in
  satisfies ~claim:"stores four registers a trip" string
    (fun s -> List.length (List.filter is_store (lines s)) >= 4)
    (listing (compile k.sink))

let compares_once k =
  satisfies ~claim:"compares two floats by one instruction" string
    (fun s ->
      List.for_all
        (fun second -> not (contains second s))
        [ "or  "; "vmor"; "feq"; "vmfeq" ])
    (listing (compile k.sink))

let combines_vectors k =
  satisfies ~claim:"combines lanes of 256 bits" string
    (fun s ->
      List.exists (fun l -> bits_set l = 256) (lines s)
      && (contains "vmax.vv" s || contains "vadd.vv" s))
    (listing (compile k.sink))

let holds_its_tile (height, width) =
  let s = listing (compile (product ~height ~width).sink) in
  match innermost ~is_jump s with
  | [ body ] ->
      let is_outside l = contains "(sp)" l || contains "vset" l in
      equal ~msg:"its accesses of the stack, and the lanes it sets"
        (list string) []
        (List.filter is_outside body)
  | loops -> failf "%d innermost loops in\n%s" (List.length loops) s

(* By the manual, what is an extension's starts so. *)
let of_integers =
  [ "sh1add"; "sh2add"; "sh3add"; "add.uw"; "min"; "max"; "sext."; "zext." ]

let of_halves =
  [ "flh"; "fsh"; "fmv.x.h"; "fmv.h.x"; "fcvt.h."; "fcvt.s.h"; "fcvt.d.h" ]

let has_none_of prefixes programs () =
  let is_named l =
    List.exists (fun prefix -> String.starts_with ~prefix l) prefixes
  in
  let check program =
    let s = listing program in
    equal ~msg:s (list string) [] (List.filter is_named (lines s))
  in
  List.iter check (Lazy.force programs)

(* What the stack pointer moves by in each move: by a constant, or by that and
   the one that the two lines before add to it in [t6]. *)
let stack_moves s =
  let move (far, moves) l =
    let scan format = Scanf.sscanf_opt l format Fun.id in
    match scan " lui t6, %d" with
    | Some n -> (Int32.(to_int (shift_left (of_int n) 12)), moves)
    | None -> (
        match (scan " addi sp, sp, %d", scan " addi sp, t6, %d") with
        | Some n, _ -> (far, n :: moves)
        | _, Some n -> (far, (far + n) :: moves)
        | None, None -> (far, moves))
  in
  List.rev (snd (List.fold_left move (0, []) (lines s)))

(* No instruction names the registers of the system, [gp] and [tp], and no
   access is below the stack pointer, which moves down once by a multiple of 16
   and back by as much. *)
let leaves_the_state_it_found () =
  let is_below l = Scanf.sscanf_opt l " %s@, -%d(sp)" (fun _ _ -> ()) <> None in
  let names l =
    String.map (function ',' | '(' | ')' -> ' ' | c -> c) l
    |> String.split_on_char ' '
  in
  let is_wrong l =
    is_below l
    || List.exists (fun name -> List.mem name (names l)) [ "gp"; "tp" ]
  in
  let check program =
    let s = listing program in
    equal ~msg:s (list string) [] (List.filter is_wrong (lines s));
    let is_move l = Scanf.sscanf_opt l " %s sp, " ignore <> None in
    equal ~msg:s int
      (List.length (List.filter is_move (lines s)))
      (List.length (stack_moves s));
    match stack_moves s with
    | [] -> ()
    | [ down; up ] when down < 0 && down mod 16 = 0 ->
        equal ~msg:s int (-down) up
    | moves ->
        failf "%d moves of the stack pointer in\n%s" (List.length moves) s
  in
  List.iter check (Lazy.force programs)

(* The jumps that a listing makes of others. *)
let unselected = [ "jr"; "blt"; "bge"; "bltu"; "bgeu" ]

let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  let note_all program = List.iter note (Ops.src (Ops.nth program 1)) in
  List.iter
    (fun programs -> List.iter note_all (Lazy.force programs))
    [ programs; programs_of_longest; sum_of_floats ];
  let missing (row : Riscv64.row) =
    not (Hashtbl.mem selected row.name || List.mem row.mnemonic unselected)
  in
  equal (list string) []
    (List.map
       (fun (row : Riscv64.row) -> row.name)
       (List.filter missing (Riscv64.rows ())))

let recorded k =
  print_string (listing (compile k));
  expect (output ())

(* A vector of any length is one access, whose length the processor is set. *)
let sets_its_length (dt, n) =
  let code = lines (listing (compile (negative_run dt n))) in
  let having part = List.filter (contains part) code in
  let bits = Dtype.bitsize dt in
  let length = Printf.sprintf "vsetivli zero, %d, e%d," n bits in
  let moves = Printf.sprintf "v%ce%d.v" in
  equal ~msg:"lengths set" int 1 (List.length (having "vset"));
  equal ~msg:"the length" int 1 (List.length (having length));
  equal ~msg:"reads" int 1 (List.length (having (moves 'l' bits)));
  equal ~msg:"writes" int 1 (List.length (having (moves 's' bits)))

let () =
  let tile (h, w) = Printf.sprintf "%d x %d" h w in
  exit
  @@ run "riscv64 selection"
       [
         cases "a vector of any length is one access"
           ~id:(fun (dt, n) -> Format.asprintf "%d %a" n Dtype.pp dt)
           Dtype.
             [
               (Float64, 3);
               (Float32, 3);
               (Float32, 5);
               (Float32, 7);
               (Uint8, 13);
               (Uint8, 15);
             ]
           sets_its_length;
         cases "a kernel of any length computes vectors"
           ~id:(fun (k : kernel) -> k.name)
           [
             polynomials Float32 64;
             polynomials Float32 67;
             polynomials Float32 1030;
             places Uint64 67;
             rows_plus_column Float32 64 1027;
           ]
           computes_vectors;
         cases "a vector holds lanes a store writes at consecutive addresses"
           ~id:(fun k -> k.name)
           [
             spaced_rows Float32 32;
             spaced_rows Float32 128;
             small_matrices Float32 1024;
             marked_rows Float32 64;
           ]
           keeps_rows;
         cases "a copy takes four registers a trip"
           ~id:(fun k -> k.name)
           [ copied Uint8 10000; copied Float32 4096; copied Float64 1001 ]
           copies_four_registers;
         cases "a loop that only stores takes vectors"
           ~id:(fun k -> k.name)
           [
             loops_of_rows Float32 64;
             loops_of_rows Int32 67;
             loops_of_rows ~ends:1 Int32 67;
             two_widths 67;
           ]
           computes_vectors;
         cases "a loop whose trips store over each other loads one by one"
           ~id:(fun k -> k.name)
           [ stored_twice Int32 64 ]
           loads_one_by_one;
         cases "a reduction of any length combines vectors"
           ~id:(fun k -> k.name)
           [ total ~n:201 Max Int32; total ~n:1000 Add Int32 ]
           combines_vectors;
         cases "a tile of a product stays in registers in its innermost loop"
           ~id:tile
           [ (4, 16); (6, 16); (8, 8) ]
           holds_its_tile;
         test "a kernel leaves the machine's state as it found it"
           leaves_the_state_it_found;
         group "a processor without them has no instruction of"
           [
             test "vectors" (has_none_of [ "v" ] programs_of_base);
             test "integers" (has_none_of of_integers programs_of_vectors);
             test "halves" (has_none_of of_halves programs_of_vectors);
           ];
         test "kernels of 8 lanes set no more than registers of 128 bits hold"
           (fun () -> ignore (Lazy.force programs_of_shortest));
         test "every row is selected" selects_every_row;
         cases "whether a float is at most another is one comparison"
           ~id:(fun k -> k.name)
           ordered_floats compares_once;
         group "a listing"
           [
             test "of a product by tiles of 8 x 8" (fun () ->
                 recorded (product ~height:8 ~width:8).sink
                 @@ __POS_OF__
                      {|
                           addi    sp, sp, -32
                           sd      s0, 24(sp)
                           sd      s1, 16(sp)
                           sd      s2, 8(sp)
                           addiw   t0, a2, 0
                           addiw   t1, a1, 0
                           subw    t0, t0, t1
                           bge     zero, t0, .L0
                           addi    t2, zero, 2
                           addi    t3, zero, 72
                           addi    t4, zero, 9
                           ld      a3, 0(a0)
                           ld      a4, 16(a0)
                           ld      a5, 8(a0)
                           addi    a6, zero, 0
                           vsetivli zero, 8, e32, m1, ta, ma
                           vmv.v.i v1, 0
                   .L1:
                           addw    a7, t1, a6
                           mulw    a0, a7, t3
                           slliw   a7, a7, 7
                           addi    a1, zero, 0
                   .L2:
                           slliw   a2, a1, 3
                           vmv1r.v v2, v1
                           vmv1r.v v3, v1
                           vmv1r.v v4, v1
                           vmv1r.v v5, v1
                           vmv1r.v v6, v1
                           vmv1r.v v7, v1
                           vmv1r.v v8, v1
                           vmv1r.v v9, v1
                           addi    s0, zero, 0
                   .L3:
                           addw    s1, a0, s0
                           sh2add  s1, s1, a5
                           flw     ft0, 0(s1)
                           slliw   s2, s0, 4
                           addw    s2, a2, s2
                           sh2add  s2, s2, a4
                           vle32.v v10, 0(s2)
                           vfmacc.vf v2, ft0, v10
                           flw     ft0, 36(s1)
                           vfmacc.vf v3, ft0, v10
                           flw     ft0, 72(s1)
                           vfmacc.vf v4, ft0, v10
                           flw     ft0, 108(s1)
                           vfmacc.vf v5, ft0, v10
                           flw     ft0, 144(s1)
                           vfmacc.vf v6, ft0, v10
                           flw     ft0, 180(s1)
                           vfmacc.vf v7, ft0, v10
                           flw     ft0, 216(s1)
                           vfmacc.vf v8, ft0, v10
                           flw     ft0, 252(s1)
                           vfmacc.vf v9, ft0, v10
                           addiw   s0, s0, 1
                           blt     s0, t4, .L3
                           addw    a2, a7, a2
                           sh2add  a2, a2, a3
                           vse32.v v2, 0(a2)
                           addi    s0, a2, 64
                           vse32.v v3, 0(s0)
                           addi    s0, a2, 128
                           vse32.v v4, 0(s0)
                           addi    s0, a2, 192
                           vse32.v v5, 0(s0)
                           addi    s0, a2, 256
                           vse32.v v6, 0(s0)
                           addi    s0, a2, 320
                           vse32.v v7, 0(s0)
                           addi    s0, a2, 384
                           vse32.v v8, 0(s0)
                           addi    a2, a2, 448
                           vse32.v v9, 0(a2)
                           addiw   a1, a1, 1
                           blt     a1, t2, .L2
                           addiw   a6, a6, 1
                           blt     a6, t0, .L1
                   .L0:
                           ld      s0, 24(sp)
                           ld      s1, 16(sp)
                           ld      s2, 8(sp)
                           addi    sp, sp, 32
                           ret
                   |});
             test "of scalars" (fun () ->
                 recorded scalars
                 @@ __POS_OF__
                      {|
                           addiw   t0, a2, 0
                           addiw   t1, a1, 0
                           subw    t0, t0, t1
                           bge     zero, t0, .L0
                           lui     t2, 349525
                           addiw   t2, t2, 1366
                           ld      t3, 0(a0)
                           ld      t4, 16(a0)
                           ld      a3, 8(a0)
                           addi    a4, zero, 0
                   .L1:
                           addw    a5, t1, a4
                           sh2add  a6, a5, a3
                           lw      a6, 0(a6)
                           sh2add  a7, a5, t4
                           lw      a7, 0(a7)
                           min     a6, a6, a7
                           mul     a7, a6, t2
                           srli    a7, a7, 32
                           addiw   a7, a7, 0
                           sraiw   a6, a6, 31
                           subw    a6, a7, a6
                           fcvt.d.w ft0, a6
                           sh3add  a5, a5, t3
                           fsd     ft0, 0(a5)
                           addiw   a4, a4, 1
                           blt     a4, t0, .L1
                   .L0:
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           addi    t0, zero, 1
                           slli    t1, t0, 31
                           slli    t2, t0, 32
                           ld      t3, 0(a0)
                           addi    t4, zero, 0
                   .L0:
                           slli    a3, t4, 1
                           add     a3, t3, a3
                           add     a3, a3, t1
                           sb      t0, 0(a3)
                           addi    t4, t4, 1
                           blt     t4, t2, .L0
                           ret
                   |});
           ];
         test "no kernel is written for an x86-64 processor" (fun () ->
             let arch = "x86_64,x86-64-v3" in
             raises_match (Exn.invalid_arg ~sub:arch) (fun () ->
                 Riscv64.renderer (target arch)));
       ]
