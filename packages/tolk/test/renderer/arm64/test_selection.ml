open Windtrap
open Tolk
open Selection_kernels

(* What arm64's instructions are for the kernels that the suite of the host's
   runs. Nothing here runs, and no host changes it. *)

let target arch =
  { Helpers.Target.empty with device = "CPU"; renderer = "ARM64"; arch }

let compile arch =
  let r = Arm64.renderer (target arch) in
  let r = Renderer.with_isa (Allocation.checked (Option.get r.isa)) r in
  Selection_kernels.compile r

(* A processor with instructions for halves has rows the others lack. *)
let halves = "arm64,generic,fp16"
let compile_halves = compile halves
let compile = compile "arm64,generic"

(* An element alone and vectors that fill a register select every row. *)
let every = lazy (all [ 1; 16 ])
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

let is_jump = String.starts_with ~prefix:"b."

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

(* The rows a kernel's instructions do not use: the jump that [Arm64.assemble]
   needs for a label far away, and those of sums of products of bytes and of the
   matrix unit. *)
let unselected = [ "b"; "sdot"; "udot"; "usdot"; "smmla"; "nop" ]

let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  let note_all prg = List.iter note (Ops.src (Ops.nth prg 1)) in
  List.iter note_all (Lazy.force programs);
  List.iter note_all (Lazy.force programs_of_halves);
  let is_stated (row : Arm64.row) =
    List.mem row.mnemonic unselected
    || String.starts_with ~prefix:"amx" row.mnemonic
  in
  let rows = List.filter (fun row -> not (is_stated row)) (Arm64.rows ()) in
  equal (list string) []
    (List.filter_map
       (fun (row : Arm64.row) ->
         if Hashtbl.mem selected row.name then None else Some row.name)
       rows)

let recorded k =
  print_string (listing (compile k));
  expect (output ())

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
         cases "a tile of a product stays in registers in its innermost loop"
           ~id:tile
           [ (4, 16); (6, 16); (8, 8) ]
           holds_its_tile;
         test "a kernel leaves the machine's state as it found it"
           leaves_the_state_it_found;
         test "every row is selected" selects_every_row;
         (* Where [x < 3] fails: of signed integers, greater or equal; of
            unsigned ones, higher or same; of floats, not less, a NaN
            included. *)
         cases "a branch jumps past where its gate fails"
           ~id:(fun ((k : kernel), _) -> k.name)
           [
             (gated_rows Uint32, "b.hs");
             (gated_rows Int64, "b.ge");
             (gated_rows Float32, "b.pl");
             (gated_rows Uint8, "b.hs");
           ]
           branches_unless;
         group "a listing"
           [
             test "of a product by tiles of 8 x 8" (fun () ->
                 recorded (product ~height:8 ~width:8).sink
                 @@ __POS_OF__
                      {|
                           movi    v0.16b, #0
                           mov     x3, x2
                           mov     x4, x0
                           ldr     w5, [x4, #28]
                           sxtw    x5, w5
                           cmp     x3, x5
                           csel    x3, x3, x5, lt
                           mov     x5, x1
                           sub     w3, w3, w5
                           movz    w6, #72, lsl #0
                           ldr     x7, [x4]
                           ldr     x8, [x4, #16]
                           ldr     x4, [x4, #8]
                           movz    w9, #0, lsl #0
                           cmp     w9, w3
                           b.ge    .L0
                   .L1:
                           add     w10, w5, w9
                           lsl     w11, w10, #7
                           movz    w12, #0, lsl #0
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
                           movz    w14, #0, lsl #0
                   .L3:
                           lsl     w15, w14, #4
                           add     w15, w13, w15
                           add     x15, x8, x15, lsl #2
                           ldr     q25, [x15]
                           madd    w16, w10, w6, w14
                           sxtw    x16, w16
                           ldr     s26, [x4, x16, lsl #2]
                           fmla    v1.4s, v25.4s, v26.s[0]
                           ldr     q27, [x15, #16]
                           fmla    v17.4s, v27.4s, v26.s[0]
                           add     x15, x4, x16, lsl #2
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
                   .L4:
                           add     w13, w11, w13
                           sxtw    x13, w13
                           add     x13, x7, x13, lsl #2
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
                   .L5:
                           add     w9, w9, #1
                           cmp     w9, w3
                           b.lt    .L1
                   .L0:
                           ret
                   |});
             test "of scalars" (fun () ->
                 recorded scalars
                 @@ __POS_OF__
                      {|
                           mov     x3, x2
                           mov     x4, x0
                           ldr     w5, [x4, #28]
                           sxtw    x5, w5
                           cmp     x3, x5
                           csel    x3, x3, x5, lt
                           mov     x5, x1
                           sub     w3, w3, w5
                           movz    w6, #3, lsl #0
                           ldr     x7, [x4]
                           ldr     x8, [x4, #16]
                           ldr     x4, [x4, #8]
                           movz    w9, #0, lsl #0
                           cmp     w9, w3
                           b.ge    .L0
                   .L1:
                           add     w10, w5, w9
                           sxtw    x10, w10
                           ldr     w11, [x4, x10, lsl #2]
                           ldr     w12, [x8, x10, lsl #2]
                           cmp     w11, w12
                           csel    w11, w11, w12, lt
                           sdiv    w11, w11, w6
                           scvtf   d0, w11
                           str     d0, [x7, x10, lsl #3]
                           add     w9, w9, #1
                           cmp     w9, w3
                           b.lt    .L1
                   .L0:
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           movz    w3, #1, lsl #0
                           mov     x4, x0
                           ldr     x4, [x4]
                           movz    x5, #1, lsl #32
                           movz    x6, #32768, lsl #16
                           movz    w7, #0, lsl #0
                           cmp     x7, x5
                           b.ge    .L0
                   .L1:
                           add     x8, x4, x7, lsl #0
                           add     x8, x8, x6
                           strb    w3, [x8]
                           add     x7, x7, #1
                           cmp     x7, x5
                           b.lt    .L1
                   .L0:
                           ret
                   |});
           ];
         test "no kernel is written for an x86-64 processor" (fun () ->
             let arch = "x86_64,x86-64-v3" in
             raises_match (Exn.invalid_arg ~sub:arch) (fun () ->
                 Arm64.renderer (target arch)));
       ]
