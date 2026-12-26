open Windtrap
open Tolk
open Selection_kernels

(* What arm64's instructions are for the kernels that the suite of the host's
   runs. Nothing here runs, and no host changes it. *)

let target arch =
  { Helpers.Target.empty with device = "CPU"; renderer = "ARM64"; arch }

let compile arch =
  Selection_kernels.compile (Checked.renderer (Arm64.renderer (target arch)))

(* A processor with instructions for halves has rows the others lack. *)
let halves = "arm64,generic,fp16"
let compile_halves = compile halves
let compile = compile "arm64,generic"

(* An element alone and vectors that fill a register select every row. *)
let every = lazy (all ~bytes:16 [ 1 ])
let programs = lazy (List.map compile (Lazy.force every))

let programs_of_halves =
  let has_halves k =
    List.exists (fun u -> Ops.dtype u = Float16) (Ops.toposort ~calls:Skip k)
  in
  lazy (List.map compile_halves (List.filter has_halves (Lazy.force every)))

let computes_vectors k =
  let s = listing (compile k.sink) in
  satisfies ~claim:"adds and stores on 16 bytes" string
    (fun s ->
      (contains "fadd    v" s || contains "add     v" s)
      && contains "str     q" s)
    s

let loads_one_by_one k =
  satisfies ~claim:"loads an element at a time" string
    (fun s -> not (contains "ldr     q" s))
    (listing (compile k.sink))

let copies_four_registers k =
  satisfies ~claim:"stores 64 bytes a trip" string
    (fun s ->
      List.exists
        (fun l -> contains "str     q" l && contains "#48]" l)
        (lines s))
    (listing (compile k.sink))

let masks_comparisons (k, masks) =
  let s = listing (compile k.sink) in
  equal ~msg:"comparisons in registers" int masks
    (List.length (List.filter (contains "cset") (lines s)))

let is_jump = String.starts_with ~prefix:"b."

let keeps_rows k =
  satisfies ~claim:"multiplies vectors of a row, their lanes in order" string
    (fun s ->
      contains "fmul    v" s
      && List.for_all
           (fun shuffle -> not (contains shuffle s))
           [ "zip"; "uzp"; "trn"; "ext"; "ins "; "tbl" ])
    (String.concat "\n"
       (List.concat (innermost ~is_jump (listing (compile k.sink)))))

let compares_once k =
  satisfies ~claim:"compares two floats by one instruction" string
    (fun s ->
      (not (contains "orr " s || contains "fcmeq" s))
      && List.length (List.filter (contains "cset") (lines s)) <= 1)
    (listing (compile k.sink))

let combines_vectors k =
  satisfies ~claim:"combines 16 bytes" string
    (fun s -> contains "smax    v" s || contains "add     v" s)
    (listing (compile k.sink))

(* An element of a table after a store, its place read after a loop. *)
let reads_a_table_in_turn () =
  let zero = Ops.int 0 and j = range 4 in
  let one = Ops.const ~dtype:Uint8 (`Int Bigint.one) in
  let loop = Ops.end_ (Ops.store (at (buffer 1 4 Uint8) j) one) [ j ] in
  let stored = Ops.store (at (buffer 2 1 Uint8) zero) one in
  let table = Ops.v ~arg:(Bytes "\003\001\004\001") Op.Binary in
  let i = Ops.load (at (buffer 3 1 Int32) zero) [] in
  let place = at (Ops.after table [ stored ]) (Ops.after i [ loop ]) in
  let out = Ops.store (at (buffer 0 1 Uint8) zero) (Ops.load place []) in
  let s = listing (compile (sink "table" [ out ])) in
  equal ~msg:s int 1 (List.length (List.filter (contains "adr ") (lines s)))

let holds_its_tile (height, width) =
  let s = listing (compile (product ~height ~width).sink) in
  match innermost ~is_jump s with
  | [ body ] ->
      equal ~msg:"its accesses of the stack" (list string) []
        (List.filter (contains "[sp") body)
  | loops -> failf "%d innermost loops in\n%s" (List.length loops) s

(* No instruction names the floating-point state or x18, which are the system's,
   and no access is below the stack pointer, which moves down once and back by
   as much. *)
let leaves_the_state_it_found () =
  let check prg =
    let s = listing prg in
    let named =
      [ "fpcr"; "fpsr"; "x18"; "w18"; "[sp, #-"; "x29"; "w29"; "w30" ]
    in
    let is_wrong l = List.exists (fun name -> contains name l) named in
    equal ~msg:s (list string) [] (List.filter is_wrong (lines s));
    let moves mnemonic =
      let prefix = Printf.sprintf "%-8ssp, sp, " mnemonic in
      List.filter_map
        (fun l ->
          if String.starts_with ~prefix l then
            let n = String.length prefix in
            Some (String.sub l n (String.length l - n))
          else None)
        (lines s)
    in
    equal ~msg:s (list string) (moves "sub") (moves "add")
  in
  List.iter check (Lazy.force programs)

(* Every row but [b], which [Arm64.assemble] needs for a label far away. *)
let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  let note_all prg = List.iter note (Ops.src (Ops.nth prg 1)) in
  List.iter note_all (Lazy.force programs);
  List.iter note_all (Lazy.force programs_of_halves);
  let unselected (row : Arm64.row) =
    if Hashtbl.mem selected row.name then None else Some row.name
  in
  equal (list string) [ "b label" ] (List.filter_map unselected (Arm64.rows ()))

let reads_high_halves k =
  equal ~msg:"shifts" (list string) []
    (List.filter (contains "shr ") (lines (listing (compile k.sink))))

let recorded k =
  print_string (listing (compile k));
  expect (output ())

(* The mnemonics of [s]'s instructions among [names]. *)
let named names s =
  List.sort_uniq String.compare
    (List.filter_map
       (fun l ->
         match String.split_on_char ' ' l with
         | m :: _ when List.mem m names -> Some m
         | _ -> None)
       (lines s))

(* The least or the greatest of vectors of integers, by their sign: smin, umin,
   smax or umax. *)
let extrema =
  let extremum (c : computation) =
    let is ~prefix = String.starts_with ~prefix c.name in
    let least = is ~prefix:"WHERE least of " in
    match c.sources with
    | [ s; _ ]
      when (least || is ~prefix:"WHERE most of ")
           && Dtype.mem s.dt Dtype.ints
           && Dtype.bitsize s.dt < 64 ->
        let sign = if Dtype.is_unsigned s.dt then "u" else "s" in
        Some (c, sign ^ if least then "min" else "max")
    | _ -> None
  in
  List.filter_map extremum computations

let takes_its_extremum ((c : computation), mnemonic) =
  equal (list string) [ mnemonic ]
    (named [ "smin"; "umin"; "smax"; "umax" ] (listing (compile (one c 16))))

(* The greatest of three int32 as an int64. A register holds two int64, and the
   element left over is compared as it is read: the one conversion of a scalar
   is the result's. *)
let compares_narrow () =
  let i = range 3 in
  let x = Ops.cast (at (buffer 1 3 Int32) i) Int64 in
  let greatest = Ops.reduce x Op.Max [ i ] in
  let out = at (buffer 0 1 Int64) (Ops.int 0) in
  let kernel = Ops.kernel_info ~name:"greatest" () in
  let s = listing (compile (Ops.sink ~kernel [ Ops.store out greatest ])) in
  equal ~msg:"conversions" int 1
    (List.length (List.filter (contains "sxtw") (lines s)))

(* The condition of the first jump of [k], the branch that a row's gate makes
   before the loop over the row: it jumps past the row where the gate fails. *)
let branches_unless (k, condition) =
  match List.find_opt is_jump (lines (listing (compile k.sink))) with
  | Some l -> equal string condition (List.hd (String.split_on_char ' ' l))
  | None -> fail "no jump"

let () =
  let tile (h, w) = Printf.sprintf "%d x %d" h w in
  exit
  @@ run "arm64 selection"
       [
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
         cases "selections share a condition, and one alone selects in turn"
           ~id:(fun (k, _) -> k.name)
           [
             (selected_by_two ~readers:1 Int64, 0);
             (selected_by_two ~readers:4 Float64, 2);
           ]
           masks_comparisons;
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
         cases "the high halves of lanes are read without a shift"
           ~id:(fun k -> k.name)
           (List.map high_halves
              Dtype.[ (Int64, Int32); (Uint64, Uint32); (Uint32, Uint16) ])
           reads_high_halves;
         test "a kernel leaves the machine's state as it found it"
           leaves_the_state_it_found;
         test "every row is selected" selects_every_row;
         cases "whether a float is at most another is one comparison"
           ~id:(fun k -> k.name)
           ordered_floats compares_once;
         cases "the least or the greatest of integers takes its sign's"
           ~id:(fun ((c : computation), _) -> c.name)
           extrema takes_its_extremum;
         test "an element that a vector leaves over is converted once"
           compares_narrow;
         (* Where [x < 3] or [3 < x] fails: of signed integers, greater or
            equal; of unsigned ones, higher or same; of floats, not less, a NaN
            included. Where a float is not at most 3: higher, a NaN included. *)
         cases "a branch jumps past where its gate fails"
           ~id:(fun ((k : kernel), _) -> k.name)
           ((gated_rows At_most Float32, "b.hi")
           :: List.concat_map
                (fun side ->
                  [
                    (gated_rows side Uint32, "b.hs");
                    (gated_rows side Int64, "b.ge");
                    (gated_rows side Float32, "b.pl");
                    (gated_rows side Uint8, "b.hs");
                  ])
                [ Below; Above ])
           branches_unless;
         group "a listing"
           [
             test "of a product by tiles of 8 x 8" (fun () ->
                 recorded (product ~height:8 ~width:8).sink
                 @@ __POS_OF__
                      {|
                           sub     w3, w2, w1
                           movz    w4, #0, lsl #0
                           cmp     w4, w3
                           b.ge    .L0
                           ldr     x5, [x0]
                           ldr     x6, [x0, #16]
                           ldr     x7, [x0, #8]
                           mov     x8, x4
                           movi    v0.16b, #0
                           movz    w9, #72, lsl #0
                   .L1:
                           add     w10, w1, w8
                           lsl     w11, w10, #7
                           mov     x12, x4
                   .L2:
                           lsl     w13, w12, #3
                           orr     v1.16b, v0.16b, v0.16b
                           orr     v2.16b, v0.16b, v0.16b
                           orr     v3.16b, v0.16b, v0.16b
                           orr     v4.16b, v0.16b, v0.16b
                           orr     v5.16b, v0.16b, v0.16b
                           orr     v6.16b, v0.16b, v0.16b
                           orr     v7.16b, v0.16b, v0.16b
                           orr     v16.16b, v0.16b, v0.16b
                           orr     v17.16b, v0.16b, v0.16b
                           orr     v18.16b, v0.16b, v0.16b
                           orr     v19.16b, v0.16b, v0.16b
                           orr     v20.16b, v0.16b, v0.16b
                           orr     v21.16b, v0.16b, v0.16b
                           orr     v22.16b, v0.16b, v0.16b
                           orr     v23.16b, v0.16b, v0.16b
                           orr     v24.16b, v0.16b, v0.16b
                           mov     x14, x4
                   .L3:
                           lsl     w15, w14, #4
                           add     w15, w13, w15
                           add     x15, x6, x15, lsl #2
                           ldr     q25, [x15]
                           madd    w16, w10, w9, w14
                           ldr     s26, [x7, x16, lsl #2]
                           fmla    v1.4s, v25.4s, v26.s[0]
                           ldr     q27, [x15, #16]
                           fmla    v17.4s, v27.4s, v26.s[0]
                           add     x15, x7, x16, lsl #2
                           ldr     s26, [x15, #36]
                           fmla    v18.4s, v25.4s, v26.s[0]
                           fmla    v19.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #72]
                           fmla    v20.4s, v25.4s, v26.s[0]
                           fmla    v21.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #108]
                           fmla    v22.4s, v25.4s, v26.s[0]
                           fmla    v23.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #144]
                           fmla    v24.4s, v25.4s, v26.s[0]
                           fmla    v2.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #180]
                           fmla    v3.4s, v25.4s, v26.s[0]
                           fmla    v4.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #216]
                           fmla    v5.4s, v25.4s, v26.s[0]
                           fmla    v6.4s, v27.4s, v26.s[0]
                           ldr     s26, [x15, #252]
                           fmla    v7.4s, v25.4s, v26.s[0]
                           fmla    v16.4s, v27.4s, v26.s[0]
                           add     w14, w14, #1
                           cmp     w14, #9
                           b.lt    .L3
                           add     w13, w11, w13
                           add     x13, x5, x13, lsl #2
                           str     q1, [x13]
                           str     q17, [x13, #16]
                           str     q18, [x13, #64]
                           str     q19, [x13, #80]
                           str     q20, [x13, #128]
                           str     q21, [x13, #144]
                           str     q22, [x13, #192]
                           str     q23, [x13, #208]
                           str     q24, [x13, #256]
                           str     q2, [x13, #272]
                           str     q3, [x13, #320]
                           str     q4, [x13, #336]
                           str     q5, [x13, #384]
                           str     q6, [x13, #400]
                           str     q7, [x13, #448]
                           str     q16, [x13, #464]
                           add     w12, w12, #1
                           cmp     w12, #2
                           b.lt    .L2
                           add     w8, w8, #1
                           cmp     w8, w3
                           b.lt    .L1
                   .L0:
                           ret
                   |});
             test "of scalars" (fun () ->
                 recorded scalars
                 @@ __POS_OF__
                      {|
                           sub     w3, w2, w1
                           movz    w4, #0, lsl #0
                           cmp     w4, w3
                           b.ge    .L0
                           ldr     x5, [x0]
                           ldr     x6, [x0, #16]
                           ldr     x7, [x0, #8]
                           movz    x8, #21846, lsl #0
                           movk    x8, #21845, lsl #16
                   .L1:
                           add     w9, w1, w4
                           ldr     w10, [x7, x9, lsl #2]
                           ldr     w11, [x6, x9, lsl #2]
                           cmp     w10, w11
                           csel    w10, w10, w11, lt
                           sxtw    x11, w10
                           mul     x11, x11, x8
                           lsr     x11, x11, #32
                           asr     w10, w10, #31
                           sub     w10, w11, w10
                           scvtf   d0, w10
                           str     d0, [x5, x9, lsl #3]
                           add     w4, w4, #1
                           cmp     w4, w3
                           b.lt    .L1
                   .L0:
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           ldr     x3, [x0]
                           movz    x4, #0, lsl #0
                           movz    x5, #32768, lsl #16
                           movz    w6, #1, lsl #0
                           movz    x7, #1, lsl #32
                   .L0:
                           lsl     x8, x4, #1
                           add     x8, x3, x8, lsl #0
                           add     x8, x8, x5
                           strb    w6, [x8]
                           add     x4, x4, #1
                           cmp     x4, x7
                           b.lt    .L0
                           ret
                   |});
             test "of an element 2^63 bytes from its base" (fun () ->
                 recorded half_around
                 @@ __POS_OF__
                      {|
                           ldr     x3, [x0]
                           ldr     x4, [x0, #8]
                           ldr     x4, [x4]
                           add     x3, x3, x4, lsl #1
                           movz    x4, #32768, lsl #48
                           add     x3, x3, x4
                           movz    w4, #1, lsl #0
                           strh    w4, [x3]
                           ret
                   |});
           ];
         test "a table read after a store and a loop is at its label's address"
           reads_a_table_in_turn;
         test "no kernel is written for an x86-64 processor" (fun () ->
             let arch = "x86_64,x86-64-v3" in
             raises_match (Exn.invalid_arg ~sub:arch) (fun () ->
                 Arm64.renderer (target arch)));
       ]
