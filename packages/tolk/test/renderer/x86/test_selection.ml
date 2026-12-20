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
      (contains "vaddps  ymm" s || contains "vpaddq  ymm" s)
      && contains "vmovups ymmword ptr" s)
    s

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
      | Invalid_argument why ->
          String.includes ~affix:"x86-64-v3" why
          && String.includes ~affix:arch why
      | _ -> false)
    (fun () -> X86.renderer (target arch))

(* No instruction names MXCSR, no address is below the stack pointer, and a
   kernel that writes a ymm register clears its upper half before it returns. *)
let leaves_the_state_it_found () =
  let check prg =
    let s = listing prg in
    equal ~msg:s (list string) []
      (List.filter
         (fun l -> contains "mxcsr" l || contains "[rsp -" l)
         (lines s));
    let last = List.filteri (fun i _ -> i < 3) (List.rev (lines s)) in
    if contains "ymm" s then
      satisfies ~msg:s ~claim:"ends with vzeroupper and ret" (list string)
        (fun last ->
          List.filter (( <> ) "") last |> List.take 2 = [ "ret"; "vzeroupper" ])
        last
  in
  List.iter check (Lazy.force programs)

let selects_every_row () =
  let selected = Hashtbl.create 512 in
  let note u =
    Option.iter (fun c -> Hashtbl.replace selected c ()) (Isa.code u)
  in
  List.iter
    (fun prg -> List.iter note (Ops.src (Ops.nth prg 1)))
    (Lazy.force programs);
  let names = List.map (fun (row : X86.row) -> row.name) (X86.rows ()) in
  equal (list string) []
    (List.filter (fun n -> not (Hashtbl.mem selected n)) names)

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
                           mov     r8, rdx
                           mov     r9, rdi
                           mov     r10d, dword ptr [r9 + 28]
                           movsxd  r10, r10d
                           cmp     r8, r10
                           cmovl   r10, r8
                           mov     r8, rsi
                           sub     r10d, r8d
                           mov     r11, qword ptr [r9]
                           mov     rsi, qword ptr [r9 + 16]
                           mov     r9, qword ptr [r9 + 8]
                           mov     edi, 0
                           vmovd   xmm0, edi
                           mov     edi, 0
                           cmp     edi, r10d
                           jge     .L0
                   .L1:
                           mov     rcx, r8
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
                           movsxd  r14, r14d
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14]
                           mov     r15, r13
                           shl     r15d, 5
                           mov     rdx, r12
                           add     edx, r15d
                           vmovups ymm14, ymmword ptr [rsi + 4*rdx]
                           vfmadd231ps ymm1, ymm13, ymm14
                           vmovups ymm15, ymmword ptr [rsi + 4*rdx + 32]
                           vfmadd231ps ymm5, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14 + 36]
                           vfmadd231ps ymm6, ymm13, ymm14
                           vfmadd231ps ymm7, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14 + 72]
                           vfmadd231ps ymm8, ymm13, ymm14
                           vfmadd231ps ymm9, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14 + 108]
                           vfmadd231ps ymm10, ymm13, ymm14
                           vfmadd231ps ymm11, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14 + 144]
                           vfmadd231ps ymm12, ymm13, ymm14
                           vfmadd231ps ymm2, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [r9 + 4*r14 + 180]
                           vfmadd231ps ymm3, ymm13, ymm14
                           vfmadd231ps ymm4, ymm13, ymm15
                           add     r13d, 1
                           cmp     r13d, 9
                           jl      .L3
                   .L4:
                           mov     r13, rbx
                           add     r13d, r12d
                           movsxd  r12, r13d
                           vmovups ymmword ptr [r11 + 4*r12], ymm1
                           vmovups ymmword ptr [r11 + 4*r12 + 32], ymm5
                           vmovups ymmword ptr [r11 + 4*r12 + 128], ymm6
                           vmovups ymmword ptr [r11 + 4*r12 + 160], ymm7
                           vmovups ymmword ptr [r11 + 4*r12 + 256], ymm8
                           vmovups ymmword ptr [r11 + 4*r12 + 288], ymm9
                           vmovups ymmword ptr [r11 + 4*r12 + 384], ymm10
                           vmovups ymmword ptr [r11 + 4*r12 + 416], ymm11
                           vmovups ymmword ptr [r11 + 4*r12 + 512], ymm12
                           vmovups ymmword ptr [r11 + 4*r12 + 544], ymm2
                           vmovups ymmword ptr [r11 + 4*r12 + 640], ymm3
                           vmovups ymmword ptr [r11 + 4*r12 + 672], ymm4
                           add     ebp, 1
                           cmp     ebp, 2
                           jl      .L2
                   .L5:
                           add     edi, 1
                           cmp     edi, r10d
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
                           mov     r8d, 3
                           mov     r9, rdx
                           mov     r10, rdi
                           mov     r11d, dword ptr [r10 + 28]
                           movsxd  r11, r11d
                           cmp     r9, r11
                           cmovl   r11, r9
                           mov     r9, rsi
                           sub     r11d, r9d
                           mov     rsi, qword ptr [r10]
                           mov     rdi, qword ptr [r10 + 16]
                           mov     r10, qword ptr [r10 + 8]
                           mov     ecx, 0
                           cmp     ecx, r11d
                           jge     .L0
                   .L1:
                           mov     rbx, r9
                           add     ebx, ecx
                           movsxd  rbx, ebx
                           mov     ebp, dword ptr [r10 + 4*rbx]
                           mov     r12d, dword ptr [rdi + 4*rbx]
                           cmp     ebp, r12d
                           cmovl   r12d, ebp
                           mov     rax, r12
                           mov     rdx, rax
                           sar     edx, 31
                           idiv    eax, r8d
                           mov     rbp, rax
                           vmovd   xmm0, ebp
                           vcvtdq2pd xmm0, xmm0
                           vmovsd  qword ptr [rsi + 8*rbx], xmm0
                           add     ecx, 1
                           cmp     ecx, r11d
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
                           mov     r8d, 2147483648
                           movabs  r9, 4294967296
                           mov     r10, rdi
                           mov     r10, qword ptr [r10]
                           mov     r11d, 0
                           cmp     r11, r9
                           jge     .L0
                   .L1:
                           mov     rsi, r11
                           add     rsi, r8
                           mov     byte ptr [r10 + rsi], 1
                           add     r11, 1
                           cmp     r11, r9
                           jl      .L1
                   .L0:
                           ret
                   |});
           ];
         cases "no kernel is written for" ~id:Fun.id
           [ "x86_64,x86-64-v2"; "x86_64,x86-64-v3,-avx2"; "arm64,apple-m1" ]
           refuses;
       ]
