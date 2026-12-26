open Windtrap
open Tolk
open Selection_kernels

(* What x86-64's instructions are for the kernels that the suite of the host's
   runs. Nothing here runs, and no host changes it. *)

let target arch =
  { Helpers.Target.empty with device = "CPU"; renderer = "X86"; arch }

let renderer = Checked.renderer (X86.renderer (target "x86_64,x86-64-v3"))
let compile = Selection_kernels.compile renderer

(* An element alone, two, and the lanes that fill a register select every
   row. *)
let programs = lazy (List.map compile (all ~bytes:32 [ 1; 2 ]))

let computes_vectors k =
  let s = listing (compile k.sink) in
  satisfies ~claim:"adds and stores on 32 bytes" string
    (fun s ->
      List.exists
        (fun add -> contains add s)
        [ "vaddps  ymm"; "vpaddd  ymm"; "vpaddq  ymm" ]
      && contains "vmovups ymmword ptr" s)
    s

let loads_one_by_one k =
  satisfies ~claim:"loads an element at a time" string
    (fun s -> not (contains "vmovups ymm" s))
    (listing (compile k.sink))

let copies_four_registers k =
  satisfies ~claim:"stores 128 bytes a trip" string (contains "+ 96], ymm")
    (listing (compile k.sink))

let selects_nothing k =
  satisfies ~claim:"makes no selection" string
    (fun s -> not (contains "blend" s))
    (listing (compile k.sink))

let chooses_once k =
  selects_nothing k;
  let count sub =
    List.length (List.filter (contains sub) (lines (listing (compile k.sink))))
  in
  equal ~msg:"extremes chosen" int 2 (count "vpmaxub" + count "vpminub")

(* The maxima that the operation named [name] on two of [dt] takes, 8 at a
   time. *)
let maxima name dt =
  let name = Format.asprintf "%s %a %a" name Dtype.pp dt Dtype.pp dt in
  let c = List.find (fun (c : computation) -> c.name = name) computations in
  let s = listing (compile (one c 8)) in
  List.length (List.filter (contains "vmaxp") (lines s))

let repeated = [ "(x, y), y"; "y, (x, y)"; "(y, x), y"; "y, (y, x)" ]

let is_chosen_once (order, dt) =
  let once = maxima "MAX" dt in
  at_least int ~than:1 once;
  equal int once (maxima ("MAX " ^ order) dt)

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
    (String.concat "\n"
       (List.concat
          (innermost
             ~is_jump:(String.starts_with ~prefix:"j")
             (listing (compile k.sink)))))

let joins_second_halves k =
  let having mnemonic =
    List.filter (contains mnemonic) (lines (listing (compile k.sink)))
  in
  equal ~msg:"halves taken out alone" (list string) [] (having "vextracti128");
  greater int ~msg:"halves joined" ~than:0 (List.length (having "vperm2i128"))

(* Each of the 3 columns is two blends of three vectors and one permutation. *)
let blends_columns k =
  let count mnemonics =
    let has l = List.exists (fun m -> contains m l) mnemonics in
    List.length (List.filter has (lines (listing (compile k.sink))))
  in
  equal int ~msg:"blends" 6 (count [ "vpblendd" ]);
  equal int ~msg:"moves of lanes" 3
    (count [ "vperm"; "vpshuf"; "vshuf"; "vpunpck"; "vinsert"; "vextract" ])

(* The even lanes of one vector in turn with the odd ones of another: each
   vector's are picked, and the two interleaved. *)
let interleaves_picked dt =
  let lane i = if i mod 2 = 0 then First i else Second i in
  let a = { dt; lanes = List.init (held dt / 2) lane; whole = true } in
  let moves =
    List.filter
      (fun l ->
        List.exists
          (fun m -> contains m l)
          [ "vpshuf"; "vpunpck"; "vpsrldq"; "vextract"; "vinsert" ])
      (lines (listing (compile (gathers a))))
  in
  equal int ~msg:"moves of lanes" 3 (List.length moves)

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

(* The kernel of the quotients of [dt] by -3 and, if [both], the remainders
   divides as often as that of the quotients alone. *)
let divides_once (dt, dividing) =
  let divisions ~both =
    let i = range 32 in
    let x = at (buffer 1 32 dt) i in
    let stored slot o =
      Ops.store (at (buffer slot 32 dt) i) (Ops.alu x o [ Ops.int (-3) ])
    in
    let quotients = stored 0 Op.Truncdiv in
    let stores =
      if both then [ quotients; stored 2 Op.Truncmod ] else [ quotients ]
    in
    let k =
      let eight =
        Opt.Split { axis = 0; amount = 8; target = Upcast; top = false }
      in
      sink ~opts:[ eight ] "divided" [ Ops.end_ (Ops.group stores) [ i ] ]
    in
    let divides l =
      List.exists (fun m -> String.starts_with ~prefix:m l) dividing
    in
    List.length (List.filter divides (lines (listing (compile k))))
  in
  let alone = divisions ~both:false in
  greater int ~than:0 alone;
  equal int alone (divisions ~both:true)

(* The halves of lanes of 64 bits are paired by one instruction, and no lane is
   shifted, in a vector or alone. *)
let reads_high_halves pair =
  let code = lines (listing (compile (high_halves pair).sink)) in
  let shifts l = List.exists (fun s -> contains s l) [ "vpsr"; "shr"; "sar" ] in
  equal ~msg:"shifts" (list string) [] (List.filter shifts code);
  greater int ~msg:"halves paired" ~than:0
    (List.length (List.filter (contains "vshufps") code))

(* Two vectors of wider elements are packed by one instruction, whichever halves
   of the elements are kept. *)
let packs_halves (from, into) =
  let packs name sink =
    let code = lines (listing (compile sink)) in
    let having mnemonic = List.filter (contains mnemonic) code in
    greater int ~msg:(name ^ " halves packed") ~than:0
      (List.length (having "vpackus"));
    equal
      ~msg:(name ^ " halves picked apart")
      (list string) [] (having "vpshufb")
  in
  let name = Format.asprintf "CAST to %a of %a" Dtype.pp into Dtype.pp from in
  let c = List.find (fun (c : computation) -> c.name = name) computations in
  packs "low" (one c 16);
  packs "high" (high_halves (from, into)).sink

(* Lanes of 64 bits shift with their signs in vector registers. *)
let shifts_in_vectors name =
  let c = List.find (fun (c : computation) -> c.name = name) computations in
  let code = lines (listing (compile (one c 4))) in
  equal ~msg:"shifts of one lane" (list string) []
    (List.filter (contains "sar") code);
  greater int ~msg:"shifts of lanes" ~than:0
    (List.length (List.filter (contains "vpsrl") code))

(* Three bytes loaded whole, as this kernel's last ones after its loops, are 16
   bits and the 8 past them. Each part is narrower than a move from memory into
   a vector register, and loads there by one instruction, through no general
   register. *)
let loads_three_bytes dt =
  let code = lines (listing (compile (run_over_itself dt))) in
  let runs_on l = not (String.starts_with ~prefix:"jl" l) in
  let last = List.rev (List.take_while runs_on (List.rev code)) in
  let having mnemonic = List.filter (contains mnemonic) last in
  equal ~msg:"through a general register" (list string) []
    (having "vmovd   xmm");
  equal ~msg:"parts loaded" (pair int int) (1, 1)
    (List.length (having "vpbroadcastw"), List.length (having "vpbroadcastb"))

(* The lines of the kernel of the computation named [name] on one element at a
   time that have one of [mnemonics]. *)
let having name mnemonics =
  let c = List.find (fun (c : computation) -> c.name = name) computations in
  let has l = List.exists (fun m -> contains m l) mnemonics in
  List.filter has (lines (listing (compile (one c 1))))

(* An extremum has an instruction for 32 bits. *)
let takes_one_instruction (order, dt, mnemonic) =
  let name =
    Format.asprintf "WHERE %s of %a %a, the bits of floats" order Dtype.pp dt
      Dtype.pp dt
  in
  equal ~msg:"compared or chosen" (list string) []
    (having name [ "vpcmp"; "vblendv" ]);
  equal int ~msg:"extrema" 1 (List.length (having name [ mnemonic ]))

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
           [
             spaced_rows Float32 32;
             spaced_rows Float32 128;
             small_matrices Float32 1024;
             marked_rows Float32 64;
           ]
           keeps_rows;
         cases "the second halves of two vectors are joined by one instruction"
           ~id:(fun k -> k.name)
           [ transposed Float64 ~side:4 5; transposed Int32 ~side:8 3 ]
           joins_second_halves;
         cases "the halves of two vectors' elements are packed at once"
           ~id:(fun (from, into) ->
             Format.asprintf "%a of %a" Dtype.pp into Dtype.pp from)
           Dtype.
             [
               (Uint32, Uint16); (Int32, Int16); (Uint16, Uint8); (Int16, Int8);
             ]
           packs_halves;
         cases "the columns of rows of 3 are blended, then permuted"
           ~id:(fun k -> k.name)
           [
             norms_of_rows Float32 ~width:3 32; norms_of_rows Int64 ~width:3 12;
           ]
           blends_columns;
         cases "two vectors' narrow lanes in turn are picked, then interleaved"
           ~id:(Format.asprintf "%a" Dtype.pp)
           [ Uint8; Int16 ] interleaves_picked;
         cases "a copy takes four registers a trip"
           ~id:(fun k -> k.name)
           [ copied Uint8 10000; copied Float32 4096; copied Float64 1001 ]
           copies_four_registers;
         cases "an equality with a choice of constants is not chosen"
           ~id:(fun k -> k.name)
           [ statuses Int32 32; statuses Int64 32 ]
           selects_nothing;
         cases "an extreme that is stored and compared is not chosen twice"
           ~id:(fun k -> k.name)
           [ extreme_and_test ~least:false 64; extreme_and_test ~least:true 64 ]
           chooses_once;
         cases "a maximum of a maximum and its operand is chosen once"
           ~id:(fun (order, dt) -> Format.asprintf "%s %a" order Dtype.pp dt)
           (List.concat_map
              (fun dt -> List.map (fun order -> (order, dt)) repeated)
              Dtype.[ Float16; Float32; Float64 ])
           is_chosen_once;
         cases "a lone extremum of the bits of floats takes one instruction"
           ~id:(fun (_, _, mnemonic) -> mnemonic)
           Dtype.
             [
               ("least", Int32, "vpminsd");
               ("most", Int32, "vpmaxsd");
               ("least", Uint32, "vpminud");
               ("most", Uint32, "vpmaxud");
             ]
           takes_one_instruction;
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
         cases "a quotient and a remainder by one negative constant divide once"
           ~id:(fun (dt, _) -> Format.asprintf "%a" Dtype.pp dt)
           Dtype.[ (Int32, [ "vpmuludq"; "vpmuldq" ]); (Int64, [ "idiv" ]) ]
           divides_once;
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
           [ (4, 16); (6, 16) ]
           holds_its_tile;
         cases "the high halves of 64 bits are read without a shift"
           ~id:(fun pair -> (high_halves pair).name)
           Dtype.[ (Int64, Int32); (Uint64, Uint32) ]
           reads_high_halves;
         cases "lanes of 64 bits shift with their signs in vector registers"
           ~id:Fun.id
           [
             Format.asprintf "SHR by 3 %a" Dtype.pp Int64;
             Format.asprintf "SHR %a %a" Dtype.pp Int64 Dtype.pp Int64;
           ]
           shifts_in_vectors;
         cases "three bytes load into a vector register"
           ~id:(Format.asprintf "%a" Dtype.pp)
           Dtype.[ Int8; Uint8 ]
           loads_three_bytes;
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
                           sub     edx, esi
                           cmp     edx, 0
                           jle     .L0
                           mov     r8d, 0
                           mov     r9, r8
                           mov     r10, qword ptr [rdi]
                           mov     r11, qword ptr [rdi + 16]
                           mov     rdi, qword ptr [rdi + 8]
                           vpxor   xmm0, xmm0, xmm0
                   .L1:
                           mov     rcx, r8
                           mov     rbx, rsi
                           add     ebx, r9d
                           imul    ebp, ebx, 192
                           imul    ebx, ebx, 54
                   .L2:
                           mov     r12, r8
                           mov     r13, rcx
                           shl     r13d, 4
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
                   .L3:
                           mov     r14, rbx
                           add     r14d, r12d
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14]
                           mov     r15, r12
                           shl     r15d, 5
                           add     r15d, r13d
                           vmovups ymm14, ymmword ptr [r11 + 4*r15]
                           vfmadd231ps ymm1, ymm13, ymm14
                           vmovups ymm15, ymmword ptr [r11 + 4*r15 + 32]
                           vfmadd231ps ymm5, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14 + 36]
                           vfmadd231ps ymm6, ymm13, ymm14
                           vfmadd231ps ymm7, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14 + 72]
                           vfmadd231ps ymm8, ymm13, ymm14
                           vfmadd231ps ymm9, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14 + 108]
                           vfmadd231ps ymm10, ymm13, ymm14
                           vfmadd231ps ymm11, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14 + 144]
                           vfmadd231ps ymm12, ymm13, ymm14
                           vfmadd231ps ymm2, ymm13, ymm15
                           vpbroadcastd ymm13, dword ptr [rdi + 4*r14 + 180]
                           vfmadd231ps ymm3, ymm13, ymm14
                           vfmadd231ps ymm4, ymm13, ymm15
                           add     r12d, 1
                           cmp     r12d, 9
                           jl      .L3
                           add     r13d, ebp
                           vmovups ymmword ptr [r10 + 4*r13], ymm1
                           vmovups ymmword ptr [r10 + 4*r13 + 32], ymm5
                           vmovups ymmword ptr [r10 + 4*r13 + 128], ymm6
                           vmovups ymmword ptr [r10 + 4*r13 + 160], ymm7
                           vmovups ymmword ptr [r10 + 4*r13 + 256], ymm8
                           vmovups ymmword ptr [r10 + 4*r13 + 288], ymm9
                           vmovups ymmword ptr [r10 + 4*r13 + 384], ymm10
                           vmovups ymmword ptr [r10 + 4*r13 + 416], ymm11
                           vmovups ymmword ptr [r10 + 4*r13 + 512], ymm12
                           vmovups ymmword ptr [r10 + 4*r13 + 544], ymm2
                           vmovups ymmword ptr [r10 + 4*r13 + 640], ymm3
                           vmovups ymmword ptr [r10 + 4*r13 + 672], ymm4
                           add     ecx, 1
                           cmp     ecx, 2
                           jl      .L2
                           add     r9d, 1
                           cmp     r9d, edx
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
                           sub     rsp, 16
                           and     rsp, -32
                           mov     qword ptr [rsp + 8], rax
                           mov     qword ptr [rsp], rbx
                           sub     edx, esi
                           cmp     edx, 0
                           jle     .L0
                           mov     r8d, 0
                           mov     r9, qword ptr [rdi]
                           mov     r10, qword ptr [rdi + 16]
                           mov     r11, qword ptr [rdi + 8]
                   .L1:
                           mov     rdi, rsi
                           add     edi, r8d
                           mov     ecx, dword ptr [r11 + 4*rdi]
                           mov     ebx, dword ptr [r10 + 4*rdi]
                           cmp     ecx, ebx
                           cmovl   ebx, ecx
                           movsxd  rcx, ebx
                           imul    rcx, rcx, 1431655766
                           shr     rcx, 32
                           sar     ebx, 31
                           sub     ecx, ebx
                           vmovd   xmm0, ecx
                           vcvtdq2pd xmm0, xmm0
                           vmovsd  qword ptr [r9 + 8*rdi], xmm0
                           add     r8d, 1
                           cmp     r8d, edx
                           jl      .L1
                   .L0:
                           mov     rbx, qword ptr [rsp]
                           mov     rsp, qword ptr [rsp + 8]
                           vzeroupper
                           ret
                   |});
             test "of a loop and an address past 32 bits" (fun () ->
                 recorded far
                 @@ __POS_OF__
                      {|
                           mov     r8d, 0
                           mov     r9, qword ptr [rdi]
                           mov     r10d, 2147483648
                           lea     r9, [r9 + r10]
                           movabs  r10, 4294967296
                   .L0:
                           mov     r11, r8
                           shl     r11, 1
                           mov     byte ptr [r9 + r11], 1
                           add     r8, 1
                           cmp     r8, r10
                           jl      .L0
                           ret
                   |});
           ];
         cases "no kernel is written for" ~id:Fun.id
           [ "x86_64,x86-64-v2"; "x86_64,x86-64-v3,-avx2"; "arm64,apple-m1" ]
           refuses;
       ]
