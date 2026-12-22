open Windtrap
open Tolk
open Selection_kernels

(* What x86-64's instructions are for the kernels that the suite of the host's
   runs. Nothing here runs, and no host changes it. *)

let target arch =
  { Helpers.Target.empty with device = "CPU"; renderer = "X86"; arch }

let renderer =
  let r = X86.renderer (target "x86_64,x86-64-v3") in
  Renderer.with_isa (Allocation.checked (Option.get r.isa)) r

let compile = Selection_kernels.compile renderer

(* An element alone, and the lanes of each length of vector by each type, select
   every row. *)
let programs = lazy (List.map compile (all [ 1; 2; 4; 32 ]))

let computes_vectors k =
  let s = listing (compile k.sink) in
  satisfies ~claim:"adds and stores on 32 bytes" string
    (fun s ->
      List.exists
        (fun add -> contains add s)
        [ "vaddps  ymm"; "vpaddd  ymm"; "vpaddq  ymm" ]
      && contains "vmovups ymmword ptr" s)
    s

let copies_four_registers k =
  satisfies ~claim:"stores 128 bytes a trip" string (contains "+ 96], ymm")
    (listing (compile k.sink))

let selects_nothing k =
  satisfies ~claim:"makes no selection" string
    (fun s -> not (contains "blend" s))
    (listing (compile k.sink))

(* No address reads the last round's place: it alone is a vector's, of two
   registers. *)
let selects_a_round k =
  let is_selection = contains "blend" in
  equal ~msg:"selections of vectors" int 2
    (List.length (List.filter is_selection (lines (listing (compile k.sink)))))

let computes_codes_in_vectors k =
  satisfies ~claim:"computes on vectors what every row stores" string
    (contains "vpxor   ymm")
    (listing (compile k.sink))

let keeps_masks_in_vectors k =
  satisfies ~claim:"moves no mask through a general register" string
    (fun s -> not (contains "neg " s || contains "vpextrd" s))
    (listing (compile k.sink))

let masks_comparisons (k, masks) =
  let s = listing (compile k.sink) in
  equal ~msg:"comparisons in registers" int masks
    (List.length (List.filter (contains "vcmpsd") (lines s)))

let keeps_rows k =
  satisfies ~claim:"multiplies whole rows, their lanes in order" string
    (fun s ->
      contains "vmulps  ymm" s
      && List.for_all
           (fun shuffle -> not (contains shuffle s))
           [ "vpunpck"; "vperm"; "vinsert"; "vshuf" ])
    (listing (compile k.sink))

let combines_vectors k =
  satisfies ~claim:"combines 32 bytes" string
    (fun s -> contains "vpmaxsd ymm" s || contains "vpaddd  ymm" s)
    (listing (compile k.sink))

let holds_its_tile (height, width) =
  let s = listing (compile (product ~height ~width).sink) in
  match innermost ~is_jump:(String.starts_with ~prefix:"j") s with
  | [ body ] ->
      equal ~msg:"its accesses of the stack" (list string) []
        (List.filter (contains "[rsp") body)
  | loops -> failf "%d innermost loops in\n%s" (List.length loops) s

let recorded k =
  print_string (listing (compile k));
  expect (output ())

let refuses arch =
  raises_match
    (function
      | Renderer.Uncomputable why ->
          String.includes ~affix:"x86-64-v3" why
          && String.includes ~affix:arch why
      | _ -> false)
    (fun () -> X86.renderer (target arch))

(* The lines of the program [prg] without the tables after them. *)
let instructions prg =
  Seq.take_while
    (Fun.negate (String.starts_with ~prefix:".balign"))
    (List.to_seq (lines (listing prg)))
  |> List.of_seq

(* No instruction names MXCSR, no address is below the stack pointer, and a
   kernel that writes a ymm register clears its upper half before it returns. *)
let leaves_the_state_it_found () =
  let check prg =
    let s = listing prg and lines = instructions prg in
    equal ~msg:s (list string) []
      (List.filter (fun l -> contains "mxcsr" l || contains "[rsp -" l) lines);
    let last = List.filteri (fun i _ -> i < 3) (List.rev lines) in
    if contains "ymm" s then
      satisfies ~msg:s ~claim:"ends with vzeroupper and ret" (list string)
        (fun last ->
          List.filter (( <> ) "") last |> List.take 2 = [ "ret"; "vzeroupper" ])
        last
  in
  List.iter check (Lazy.force programs)

(* An instruction that allocation reads from memory was selected with a
   register. The simplifier gives what is not above a constant as what is below
   the next one, so no operation alone has the two conditions left. *)
let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  List.iter
    (fun prg -> List.iter note (Ops.src (Ops.nth prg 1)))
    (Lazy.force programs);
  let is_selected (row : X86.row) =
    Hashtbl.mem selected row.name || Hashtbl.mem selected (row.name ^ " m")
  in
  let left = List.filter (Fun.negate is_selected) (X86.rows ()) in
  equal (list string) [ "setbe r8"; "setle r8" ]
    (List.map (fun (row : X86.row) -> row.name) left)

let () =
  let tile (h, w) = Printf.sprintf "%d x %d" h w in
  exit
  @@ run "x86 selection"
       [
         cases "a kernel of any length computes vectors"
           ~id:(fun k -> k.name)
           [
             polynomials Float32 64;
             polynomials Float32 66;
             polynomials Float32 67;
             polynomials Float32 1026;
             polynomials Float32 1030;
             places Uint64 64;
             places Uint64 67;
             places Uint64 1026;
             rows_plus_column Float32 64 1027;
           ]
           computes_vectors;
         cases "a vector holds lanes a store writes at consecutive addresses"
           ~id:(fun k -> k.name)
           [ spaced_rows Float32 32; spaced_rows Float32 128 ]
           keeps_rows;
         cases "a copy takes four registers a trip"
           ~id:(fun k -> k.name)
           [ copied Uint8 10000; copied Float32 4096; copied Float64 1001 ]
           copies_four_registers;
         cases "an equality with a choice of constants is not chosen"
           ~id:(fun k -> k.name)
           [ statuses Int32 32; statuses Int64 32 ]
           selects_nothing;
         cases "the rounds of a search are computed once"
           ~id:(fun k -> k.name)
           [ searched Int64 32; searched Float64 32 ]
           selects_a_round;
         cases "lanes read only in a branch are computed there"
           ~id:(fun k -> k.name)
           [ coded_where_flagged 5 ]
           computes_codes_in_vectors;
         cases "a scalar's comparisons choose where they are computed"
           ~id:(fun k -> k.name)
           [ greatest_of_rows 3; greatest_of_rows 4 ]
           keeps_masks_in_vectors;
         cases "selections share a condition, and one alone selects in turn"
           ~id:(fun (k, _) -> k.name)
           [
             (selected_by_two ~readers:1 Int64, 0);
             (selected_by_two ~readers:4 Float64, 2);
           ]
           masks_comparisons;
         cases "a loop that only stores takes vectors"
           ~id:(fun k -> k.name)
           [ loops_of_rows Float32 64; loops_of_rows Int32 67 ]
           computes_vectors;
         cases "a reduction of any length combines vectors"
           ~id:(fun k -> k.name)
           [ total ~n:201 Max Int32; total ~n:1000 Add Int32 ]
           combines_vectors;
         cases "a tile of a product stays in registers in its innermost loop"
           ~id:tile
           [ (4, 16); (6, 16) ]
           holds_its_tile;
         test "a kernel leaves the machine's state as it found it"
           leaves_the_state_it_found;
         test "every row is selected" selects_every_row;
         group "a listing"
           [
             test "of a product by tiles of 6 x 16" (fun () ->
                 recorded (product ~height:6 ~width:16).sink
                 @@ __POS_OF__
                      {|
                           mov     rax, rsp
                           sub     rsp, 56
                           and     rsp, -32
                           mov     qword ptr [rsp + 48], rax
                           mov     qword ptr [rsp], rbx
                           mov     qword ptr [rsp + 8], rbp
                           mov     qword ptr [rsp + 16], r12
                           mov     qword ptr [rsp + 24], r13
                           mov     qword ptr [rsp + 32], r14
                           mov     qword ptr [rsp + 40], r15
                           mov     r8d, dword ptr [rdi + 28]
                           movsxd  r8, r8d
                           cmp     rdx, r8
                           cmovl   r8, rdx
                           sub     r8d, esi
                           mov     r9, qword ptr [rdi]
                           mov     r10, qword ptr [rdi + 16]
                           mov     r11, qword ptr [rdi + 8]
                           mov     edi, 0
                           vpxor   xmm0, xmm0, xmm0
                           cmp     edi, r8d
                           jge     .L0
                   .L1:
                           mov     rcx, rsi
                           add     ecx, edi
                           imul    ebx, ecx, 192
                           imul    ecx, ecx, 54
                           mov     ebp, 0
                   .L2:
                           mov     r12, rbp
                           shl     r12d, 4
                           vmovups ymm1, ymm0
                           vmovups ymm2, ymm0
                           vmovups ymm3, ymm0
                           vmovups ymm4, ymm0
                           vmovups ymm5, ymm0
                           vmovups ymm6, ymm0
                           vmovups ymm7, ymm0
                           vmovups ymm8, ymm0
                           vmovups ymm9, ymm0
                           vmovups ymm10, ymm0
                           vmovups ymm11, ymm0
                           vmovups ymm12, ymm0
                           mov     r13d, 0
                   .L3:
                           mov     r14, rcx
                           add     r14d, r13d
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14]
                           mov     r15, r13
                           shl     r15d, 5
                           mov     rdx, r12
                           add     edx, r15d
                           vmovups ymm14, ymmword ptr [r10 + 4*rdx]
                           vfmadd231ps ymm1, ymm13, ymm14
                           vmovups ymm15, ymmword ptr [r10 + 4*rdx + 32]
                           vfmadd231ps ymm5, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14 + 36]
                           vfmadd231ps ymm6, ymm13, ymm14
                           vfmadd231ps ymm7, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14 + 72]
                           vfmadd231ps ymm8, ymm13, ymm14
                           vfmadd231ps ymm9, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14 + 108]
                           vfmadd231ps ymm10, ymm13, ymm14
                           vfmadd231ps ymm11, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14 + 144]
                           vfmadd231ps ymm12, ymm13, ymm14
                           vfmadd231ps ymm2, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r11 + 4*r14 + 180]
                           vfmadd231ps ymm3, ymm13, ymm14
                           vfmadd231ps ymm4, ymm13, ymm15
                           add     r13d, 1
                           cmp     r13d, 9
                           jl      .L3
                   .L4:
                           mov     r13, rbx
                           add     r13d, r12d
                           vmovups ymmword ptr [r9 + 4*r13], ymm1
                           vmovups ymmword ptr [r9 + 4*r13 + 32], ymm5
                           vmovups ymmword ptr [r9 + 4*r13 + 128], ymm6
                           vmovups ymmword ptr [r9 + 4*r13 + 160], ymm7
                           vmovups ymmword ptr [r9 + 4*r13 + 256], ymm8
                           vmovups ymmword ptr [r9 + 4*r13 + 288], ymm9
                           vmovups ymmword ptr [r9 + 4*r13 + 384], ymm10
                           vmovups ymmword ptr [r9 + 4*r13 + 416], ymm11
                           vmovups ymmword ptr [r9 + 4*r13 + 512], ymm12
                           vmovups ymmword ptr [r9 + 4*r13 + 544], ymm2
                           vmovups ymmword ptr [r9 + 4*r13 + 640], ymm3
                           vmovups ymmword ptr [r9 + 4*r13 + 672], ymm4
                           add     ebp, 1
                           cmp     ebp, 2
                           jl      .L2
                   .L5:
                           add     edi, 1
                           cmp     edi, r8d
                           jl      .L1
                   .L0:
                           mov     rbx, qword ptr [rsp]
                           mov     rbp, qword ptr [rsp + 8]
                           mov     r12, qword ptr [rsp + 16]
                           mov     r13, qword ptr [rsp + 24]
                           mov     r14, qword ptr [rsp + 32]
                           mov     r15, qword ptr [rsp + 40]
                           mov     rsp, qword ptr [rsp + 48]
                           vzeroupper
                           ret
                   |});
             test "of scalars" (fun () ->
                 recorded scalars
                 @@ __POS_OF__
                      {|
                           mov     rax, rsp
                           sub     rsp, 32
                           and     rsp, -32
                           mov     qword ptr [rsp + 24], rax
                           mov     qword ptr [rsp], rbx
                           mov     qword ptr [rsp + 8], rbp
                           mov     qword ptr [rsp + 16], r12
                           mov     r8d, dword ptr [rdi + 28]
                           movsxd  r8, r8d
                           cmp     rdx, r8
                           cmovl   r8, rdx
                           sub     r8d, esi
                           mov     r9, qword ptr [rdi]
                           mov     r10, qword ptr [rdi + 16]
                           mov     r11, qword ptr [rdi + 8]
                           mov     edi, 0
                           mov     ecx, 2863311531
                           cmp     edi, r8d
                           jge     .L0
                   .L1:
                           mov     rbx, rsi
                           add     ebx, edi
                           mov     ebp, dword ptr [r11 + 4*rbx]
                           mov     r12d, dword ptr [r10 + 4*rbx]
                           cmp     ebp, r12d
                           cmovl   r12d, ebp
                           mov     rbp, r12
                           sar     ebp, 31
                           xor     r12d, ebp
                           sub     r12d, ebp
                           imul    r12, rcx
                           shr     r12, 33
                           xor     r12d, ebp
                           sub     r12d, ebp
                           vmovd   xmm0, r12d
                           vcvtdq2pd xmm0, xmm0
                           vmovsd  qword ptr [r9 + 8*rbx], xmm0
                           add     edi, 1
                           cmp     edi, r8d
                           jl      .L1
                   .L0:
                           mov     rbx, qword ptr [rsp]
                           mov     rbp, qword ptr [rsp + 8]
                           mov     r12, qword ptr [rsp + 16]
                           mov     rsp, qword ptr [rsp + 24]
                           vzeroupper
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           mov     r8, qword ptr [rdi]
                           mov     r9d, 0
                           movabs  r10, 4294967296
                           mov     r11d, 2147483648
                           cmp     r9, r10
                           jge     .L0
                   .L1:
                           mov     rsi, r9
                           shl     rsi, 1
                           add     rsi, r11
                           mov     byte ptr [r8 + rsi], 1
                           add     r9, 1
                           cmp     r9, r10
                           jl      .L1
                   .L0:
                           ret
                   |});
           ];
         cases "no kernel is written for" ~id:Fun.id
           [ "x86_64,x86-64-v2"; "x86_64,x86-64-v3,-avx2"; "arm64,apple-m1" ]
           refuses;
       ]
