(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Launch rules: the classes a launch takes, its banks, the driver's parameters,
   and its shared memory, local memory and threads. *)

open Windtrap
open Rig_nv_abi
module S = Rig_nv_abi_support

let strf = Printf.sprintf
let pp_error = Format.pp_print_string

let classes =
  group "classes"
    [
      cases "a class the GPU names takes a launch" ~id:S.class_name S.classes
        (fun cls ->
          is_ok ~pp:pp_error
            (Launch.make (S.gpu ~compute_class:cls ()) (S.kernel ())));
      cases "another class is refused" ~id:S.class_name
        [ 0; -1; 0xc6c0; 0xc8c0; 0xcbc0; 0xcdc0; 0xcfc0; 0xc7b5 ] (fun cls ->
          raises_match (Exn.invalid_arg ~sub:"Launch.make") (fun () ->
              Launch.make (S.gpu ~compute_class:cls ()) (S.kernel ())));
      cases "a SASS version of a byte takes a launch" ~id:string_of_int
        [ 0; 0x89; 0xff ] (fun v ->
          is_ok ~pp:pp_error
            (Launch.make (S.gpu ~sass_version:v ()) (S.kernel ())));
      cases "a SASS version past a byte is refused" ~id:string_of_int
        [ min_int; -1; 0x100; max_int ] (fun v ->
          raises_match (Exn.invalid_arg ~sub:"Launch.make") (fun () ->
              Launch.make (S.gpu ~sass_version:v ()) (S.kernel ())));
    ]

(* What a launch can take: 100 KiB of shared memory, the driver's 1 KiB
   included; 255 registers a thread; banks 0 to 7 of at most 64 KiB; parameters
   inside bank 0, of 352 bytes where the kernel has none. *)

let limit = (100 * 1024) - 1024

let edges ~max =
  Gen.frequency
    [
      (3, Gen.int_range 0 (2 * max));
      ( 1,
        Gen.of_list ~pp:Format.pp_print_int
          [ 0; max - 1; max; max + 1; max_int - 1023; max_int ] );
    ]

let bank0_bytes banks =
  match List.find_opt (fun (b : Cubin.bank) -> b.index = 0) banks with
  | Some b -> b.bytes
  | None -> 352

let kernel_gen =
  let open Gen in
  let bank =
    let+ index =
      frequency
        [
          (4, int_range 0 7);
          (1, of_list ~pp:Format.pp_print_int [ min_int; -1; 8; max_int ]);
        ]
    and+ bytes = edges ~max:0x10000 in
    { Cubin.index; offset = 0; bytes }
  in
  let* shared_bytes = edges ~max:limit
  and+ registers = edges ~max:255
  and+ banks = list ~size:(int_range 0 2) bank in
  let held = Int.min 0x10000 (bank0_bytes banks) in
  let* stop =
    frequency
      [ (3, int_range 0 held); (1, constant held); (1, constant (held + 1)) ]
  in
  let+ params_offset = int_range 0 stop in
  S.kernel ~shared_bytes ~registers ~banks ~params_offset
    ~params_bytes:(stop - params_offset) ()

let fits (k : Cubin.kernel) =
  k.shared_bytes <= limit && k.registers <= 255
  && List.for_all
       (fun (b : Cubin.bank) ->
         b.index >= 0 && b.index <= 7 && b.bytes <= 0x10000)
       k.banks
  && k.params_offset + k.params_bytes <= bank0_bytes k.banks

let memory =
  group "memory"
    [
      prop ~count:500
        "a launch takes a kernel within its limits and refuses one past any"
        (Gen.pair S.compute_class (Gen.with_pp S.pp_kernel kernel_gen))
        (fun (cls, k) ->
          cover "the most shared memory" (k.shared_bytes = limit);
          cover "a byte of shared memory more" (k.shared_bytes = limit + 1);
          cover "255 registers" (k.registers = 255);
          cover "256 registers" (k.registers = 256);
          cover "a bank of 64 KiB"
            (List.exists (fun (b : Cubin.bank) -> b.bytes = 0x10000) k.banks);
          cover "a bank of 64 KiB and a byte"
            (List.exists (fun (b : Cubin.bank) -> b.bytes = 0x10001) k.banks);
          cover "a bank past 7"
            (List.exists (fun (b : Cubin.bank) -> b.index > 7) k.banks);
          let past = k.params_offset + k.params_bytes - bank0_bytes k.banks in
          cover "parameters to bank 0's end" (past = 0);
          cover "parameters a byte past bank 0" (past = 1);
          cover "a kernel within" (fits k);
          equal ~msg:"Ok" bool (fits k)
            (Result.is_ok (Launch.make (S.gpu ~compute_class:cls ()) k)));
      test "a kernel of max_int bytes of shared memory is refused" (fun () ->
          is_error (Launch.make (S.gpu ()) (S.kernel ~shared_bytes:max_int ())));
      prop "a thread's local memory is its stack and 576 bytes"
        (Gen.pair S.compute_class (Gen.int_range 0 0x10_0000))
        (fun (cls, stack_bytes) ->
          equal int (stack_bytes + 576)
            (Launch.local_bytes
               (S.launch
                  (S.gpu ~compute_class:cls ())
                  (S.kernel ~stack_bytes ()))));
    ]

(* Banks *)

let banks_gen =
  let open Gen in
  let* indices = subsequence [ 0; 1; 2; 3; 4; 5; 6; 7 ] in
  let* indices = permutation indices in
  let+ sizes =
    list ~size:(constant (List.length indices)) (int_range 0 0xffff)
  in
  List.mapi
    (fun j (index, bytes) -> { Cubin.index; offset = 0x400 * j; bytes })
    (List.combine indices sizes)

let banks =
  group "banks"
    [
      prop
        "a launch addresses the kernel's banks, after a bank 0 of 352 bytes if \
         it has none" (Gen.pair S.compute_class banks_gen) (fun (cls, banks) ->
          let has_0 = List.exists (fun (b : Cubin.bank) -> b.index = 0) banks in
          cover "a bank 0" has_0;
          cover "no bank 0" (not has_0);
          cover "bank 0 after another"
            (match banks with b :: _ -> has_0 && b.index <> 0 | [] -> false);
          let expected =
            if has_0 then banks
            else { Cubin.index = 0; offset = 0; bytes = 352 } :: banks
          in
          equal (list S.bank) expected
            (Launch.banks
               (S.launch (S.gpu ~compute_class:cls ()) (S.kernel ~banks ()))));
      test "a kernel's bank 0 keeps its place" (fun () ->
          let banks =
            [
              { Cubin.index = 1; offset = 0; bytes = 16 };
              { index = 0; offset = 0x100; bytes = 16 };
            ]
          in
          equal (list S.bank) banks
            (Launch.banks (S.launch (S.gpu ()) (S.kernel ~banks ()))));
    ]

(* The driver's parameters *)

let find s sub =
  let n = String.length sub in
  let rec go i =
    if i + n > String.length s then None
    else if String.sub s i n = sub then Some i
    else go (i + 4)
  in
  go 0

let launch cls ?(params_offset = 0) ?shared_window ?local_window () =
  let bank0 =
    { Cubin.index = 0; offset = 0; bytes = Int.max 352 params_offset }
  in
  S.launch
    (S.gpu ~compute_class:cls ?shared_window ?local_window ())
    (S.kernel ~params_offset ~banks:[ bank0 ] ())

let zero = Template.Int 0

(* A launch's values, all [0], without banks. *)
let base =
  {
    Qmd.program = zero;
    local = zero;
    banks = [];
    grid = (zero, zero, zero);
    block = (zero, zero, zero);
    shared = None;
    chain = None;
    releases = [];
  }

let parameters cls ?params_offset ?shared_window ?local_window () =
  let l = launch cls ?params_offset ?shared_window ?local_window () in
  (Qmd.parameters l base).bytes

(* Where CUDA's code reads a block's sizes and then its grid's, three 32-bit
   words each, as nvdisasm shows NVCC 13.4's code for sm_89 and sm_120 reading
   blockDim and gridDim: c[0x0][0x0] to [0x14], and c[0x0][0x360] to [0x368] and
   [0x370] to [0x378]. *)
let sizes_at cls = if cls = S.blackwell then (0x360, 0x370) else (0x0, 0xc)
let dims = Qmd.[ Block X; Block Y; Block Z; Grid X; Grid Y; Grid Z ]

let word_at dim cls =
  let block, grid = sizes_at cls in
  match dim with
  | Qmd.Block X -> block
  | Block Y -> block + 4
  | Block Z -> block + 8
  | Grid X -> grid
  | Grid Y -> grid + 4
  | Grid Z -> grid + 8

(* A window at or above 2^40 and below 2^49 whose six low bytes are nonzero, so
   that its bytes are found where it is and nowhere else. *)
let window =
  let open Gen in
  let+ bytes = list ~size:(constant 5) (int_range 1 255)
  and+ top = int_range 1 255 in
  List.fold_left (fun w b -> (w lsl 8) lor b) top bytes

let driver =
  group "driver parameters"
    [
      prop "the parameters are 72 or 896 bytes, wherever the kernel's start"
        Gen.(
          pair S.compute_class
            (frequency [ (1, int_range 0 71); (3, int_range 0 0x1000) ]))
        (fun (cls, params_offset) ->
          let n = if cls = S.blackwell then 896 else 72 in
          let p = parameters cls ~params_offset () in
          cover "the kernel's past them" (params_offset > n);
          cover "the kernel's within them" (params_offset < n);
          equal ~msg:"length" int n (String.length p);
          equal string (parameters cls ()) p);
      prop "the parameters hold the two windows in place of zeros"
        Gen.(triple S.compute_class window window)
        (fun (cls, s, l) ->
          assume (s <> l);
          let p = parameters cls ~shared_window:s ~local_window:l ()
          and zero = parameters cls ~shared_window:0 ~local_window:0 () in
          let at w =
            match find p (S.le64 (Int64.of_int w)) with
            | Some i -> i
            | None -> failf "no window 0x%x in the parameters" w
          in
          let b = Bytes.of_string zero in
          List.iter
            (fun w ->
              let i = at w in
              equal ~msg:"under a window" string (String.make 8 '\000')
                (String.sub zero i 8);
              Bytes.blit_string (S.le64 (Int64.of_int w)) 0 b i 8)
            [ s; l ];
          equal string (Bytes.to_string b) p);
      prop "the parameters hold the launch's sizes where CUDA's code reads them"
        Gen.(pair S.compute_class (list ~size:(constant 6) (int_range 0 1024)))
        (fun (cls, sizes) ->
          let sizes =
            List.map2 (fun d n -> Int.min n (Qmd.max_size d)) dims sizes
          in
          let i = List.map (fun n -> Template.Int n) sizes in
          let d =
            {
              base with
              block = (List.nth i 0, List.nth i 1, List.nth i 2);
              grid = (List.nth i 3, List.nth i 4, List.nth i 5);
            }
          in
          let p = (Qmd.parameters (launch cls ()) d).bytes in
          List.iter2
            (fun d n ->
              equal ~msg:"a size" int n
                (Int32.to_int (String.get_int32_le p (word_at d cls))))
            dims sizes);
      prop "the parameters address their own current bank"
        Gen.(pair S.compute_class window)
        (fun (cls, address) ->
          let address = address land lnot 63 in
          let params_offset = if cls = S.blackwell then 0x380 else 0x160 in
          let at, bias =
            if cls = S.blackwell then (0x348, params_offset) else (0x40, 0)
          in
          let l = launch cls ~params_offset () in
          let known = { base with banks = [ (0, Template.Int address) ] } in
          let slots =
            { base with banks = [ (0, Slot 0) ]; block = (Slot 1, zero, zero) }
          in
          let read p = String.get_int64_le p at in
          let t = Qmd.parameters l slots in
          cover "Blackwell" (cls = S.blackwell);
          cover "before Blackwell" (cls <> S.blackwell);
          equal ~msg:"patches in address order" (list int)
            (List.sort Int.compare [ at; word_at (Block X) cls ])
            (List.map (fun (p : Template.patch) -> p.at) t.patches);
          equal ~msg:"a known address" int64
            (Int64.of_int (address + bias))
            (read (Qmd.parameters l known).bytes);
          equal ~msg:"an address filled" int64
            (Int64.of_int (address + bias))
            (read (Template.fill (fun _ -> Int64.of_int address) t)));
      cases "a size left to a slot is a patch of the parameters"
        ~id:S.class_name S.classes (fun cls ->
          let d =
            {
              base with
              grid = (Slot 1, zero, zero);
              block = (zero, Slot 2, zero);
            }
          in
          let s = Qmd.parameters (launch cls ()) d in
          equal ~msg:"patches"
            (list (pair int int))
            (List.sort compare
               [ (word_at (Grid X) cls, 32); (word_at (Block Y) cls, 32) ])
            (List.map (fun (p : Template.patch) -> (p.at, p.bits)) s.patches);
          let p = Template.fill (fun v -> Int64.of_int (7 * v)) s in
          List.iter
            (fun (d, n) ->
              equal ~msg:"a size" int n
                (Int32.to_int (String.get_int32_le p (word_at d cls))))
            [ (Qmd.Grid X, 7); (Block Y, 14) ]);
      test "each class's parameters" (fun () ->
          let show cls =
            let p = parameters cls () in
            strf "%s: %d bytes\n%s" (S.class_name cls) (String.length p)
              (String.concat "\n"
                 (List.filter_map
                    (fun (i, w) ->
                      if w = 0 then None
                      else Some (strf "  word %d: 0x%08x" i w))
                    (List.mapi (fun i w -> (i, w)) (S.words p))))
          in
          expect (String.concat "\n" (List.map show S.classes))
          @@ __POS_OF__
               {|
            ampere: 72 bytes
              word 7: 0x00007294
              word 9: 0x00007293
              word 10: 0x00fffdc0
            ada: 72 bytes
              word 7: 0x00007294
              word 9: 0x00007293
              word 10: 0x00fffdc0
            blackwell: 896 bytes
              word 189: 0x00007294
              word 191: 0x00007293
              word 223: 0x00fffdc0
            |});
    ]

(* Threads: the register file of 65536 registers, allocated per warp in units of
   256, and warps in units of 4 (CUDA C++ Programming Guide, "Technical
   Specifications per Compute Capability", and its Occupancy Calculator's
   allocation granularities for compute capability 8.x). *)

let threads =
  group "threads"
    [
      cases "a block takes 1024 threads, fewer for many registers"
        ~id:(fun (r, _) -> strf "%d registers" r)
        [
          (0, 1024);
          (16, 1024);
          (64, 1024);
          (72, 896);
          (128, 512);
          (168, 384);
          (255, 256);
        ]
        (fun (registers, n) ->
          equal int n
            (Launch.max_threads (S.launch (S.gpu ()) (S.kernel ~registers ()))));
      prop "more registers never take more threads"
        (Gen.pair (Gen.int_range 0 255) (Gen.int_range 0 255))
        (fun (a, b) ->
          let threads registers =
            -Launch.max_threads (S.launch (S.gpu ()) (S.kernel ~registers ()))
          in
          assume (a <> b);
          Law.monotone int int threads (a, b));
      prop "max_registers is the most a block of that many threads takes"
        (Gen.int_range 1 1024) (fun threads ->
          let fits registers =
            Launch.max_threads (S.launch (S.gpu ()) (S.kernel ~registers ()))
            >= threads
          in
          let most = Launch.max_registers ~threads in
          cover "every register" (most = 255);
          cover "fewer" (most < 255);
          equal (list int)
            (List.filter fits (List.init 256 Fun.id))
            (List.init (most + 1) Fun.id));
      cases "max_registers takes 1 to 1024 threads" ~id:string_of_int
        [ -1; 0; 1025 ] (fun threads ->
          raises_match (Exn.invalid_arg ~sub:"expected 1 to 1024") (fun () ->
              Launch.max_registers ~threads));
    ]

(* Dynamic shared memory: what the block's own leaves of 100 KiB, its own the
   kernel's and the driver's 1 KiB rounded up to 128 bytes. *)
let dynamic =
  group "dynamic shared memory"
    [
      cases "a block takes what its own leaves of 100 KiB"
        ~id:(fun (n, _) -> strf "%d bytes of the kernel's" n)
        [
          (0, 0x19000 - 0x400);
          (1, 0x19000 - 0x480);
          (128, 0x19000 - 0x480);
          (129, 0x19000 - 0x500);
          (0x19000 - 0x400, 0);
        ]
        (fun (shared_bytes, n) ->
          equal int n
            (Launch.dynamic_shared
               (S.launch (S.gpu ()) (S.kernel ~shared_bytes ()))));
    ]

let () =
  exit
    (run "rig_nv_abi.launch"
       [ classes; memory; banks; driver; threads; dynamic ])
