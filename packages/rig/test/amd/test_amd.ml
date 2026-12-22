(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module A = Rig_amd
module S = Rig_amd_support
module E = S.Edge
module H = Rig_gpu_support.Host

let maps = Rig_gpu_support.mapped
module Abi = Rig_amd_abi
module Gpu = Abi.Gpu
module Pm4 = Abi.Pm4

type memory = Rig_edge.memory = Device | Pinned | Mapped

let strf = Printf.sprintf

(* The function an entry answered, which the test needs. *)
let found : Rig_edge.entry_answer -> Rig_edge.entry = function
  | Entry e -> e
  | Absent -> fail "no such function"
  | Refused why -> failwith why
  | No_memory n -> failf "no memory for %d bytes" n

(* The refusal an entry answered, if it answered one. *)
let refusal : Rig_edge.entry_answer -> string = function
  | Refused why -> why
  | Entry _ | Absent | No_memory _ -> ""

(* The code of the function an entry answered, if it answered one. *)
let code_of : Rig_edge.entry_answer -> int option = function
  | Entry e -> Some e.code
  | Absent | Refused _ | No_memory _ -> None

let still = Rig_gpu_support.still
let host r = Option.get (A.locate r).host
let address r = Option.get (A.locate r).address
let submit g ~v ps = E.submit g ~v ps

let le64 n =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 (Int64.of_int n);
  Bytes.to_string b

let le32s ns =
  let b = Bytes.create (4 * List.length ns) in
  List.iteri (fun i n -> Bytes.set_int32_le b (4 * i) (Int32.of_int n)) ns;
  Bytes.to_string b

let answer =
  Testable.make
    ~pp:(fun ppf -> function
      | `Ok -> Format.pp_print_string ppf "`Ok"
      | `Failed why -> Format.fprintf ppf "`Failed %S" why)
    ~equal:( = )

let pp_room ppf = function
  | `Fits -> Format.pp_print_string ppf "`Fits"
  | `Later -> Format.pp_print_string ppf "`Later"
  | `Never -> Format.pp_print_string ppf "`Never"
  | `Grow -> Format.pp_print_string ppf "`Grow"

let room_answer = Testable.make ~pp:pp_room ~equal:( = )

(* GPUs *)

(* A path to no GPU, as [gpu] describes it: [make] checks a path's facts before
   it calls any of its functions. *)
let unused () = fail "make used the path"

let path_of gpu : unit A.path =
  {
    key = Type.Id.make ();
    index = 0;
    gpu;
    waves = 32;
    lds = 65536;
    clock_hz = 100_000_000;
    clock = Round_trip;
    mec = 1;
    wgps = [| [| 1 |] |];
    budget = 1 lsl 30;
    available = None;
    granules = [ (0, 4096) ];
    cache_bytes = None;
    alloc = (fun _ _ -> unused ());
    map_host = None;
    reaches = (fun _ -> unused ());
    map_peer = (fun _ -> unused ());
    free = (fun _ -> unused ());
    bus = None;
    dma = (fun _ ~fn:_ -> unused ());
    queue = (fun _ ~ring:_ ~bytes:_ ~read:_ ~write:_ -> unused ());
    retire = (fun _ -> unused ());
    most_ring = (fun _ -> unused ());
    hdp = None;
    combines = false;
    interrupt = 1;
    hang_ms = None;
    interrupts = unused;
    sleep = (fun ~ms:_ ~after:_ -> unused ());
    stable_power = unused;
    stop = (fun ~fault:_ -> unused ());
    halted = unused;
  }

let gfx1201 : Gpu.t =
  {
    target = (12, 0, 1);
    gc = (12, 0, 1);
    sdma = (7, 0, 0);
    xccs = 1;
    shader_engines = 4;
    compute_units = 32;
    array_units = 4;
    scratch_slots = 32;
  }

(* A device's capacity is its path's budget and the free figure the path
   reads at each call, where it reads one: on an R9700, the 34208743424
   bytes its topology states (amdgpu's fixtures) and a free figure below
   them. *)
let capacity =
  let reported p =
    Option.map
      (fun (c : Rig_edge.capacity) -> (c.total, c.free))
      (A.path_capacity p)
  in
  let r9700 = 34208743424 in
  group "capacity"
    [
      test "a path that reports no free memory gives none" (fun () ->
          equal (option (pair int int)) None
            (reported { (path_of gfx1201) with budget = r9700 }));
      test "a path's budget and its free figure, read at each call"
        (fun () ->
          let reads = ref 0 in
          let available () =
            incr reads;
            r9700 - (!reads lsl 21)
          in
          let available = Some available in
          let p = { (path_of gfx1201) with budget = r9700; available } in
          equal ~msg:"the first" (option (pair int int))
            (Some (r9700, r9700 - (1 lsl 21)))
            (reported p);
          equal ~msg:"the second" (option (pair int int))
            (Some (r9700, r9700 - (2 lsl 21)))
            (reported p));
    ]

(* Each GPU's units that each hold a whole group, from AMD's specifications of
   its compute units: an R9700's 64 (gfx1201) and an RX 7900 XTX's 96 (gfx1100),
   in work-group processors of two; an RX Vega 64's 64 (gfx900); and an MI300X's
   304, 38 on each of its 8 dies (gfx942). *)
let units =
  let r9700 =
    {
      Gpu.target = (12, 0, 1);
      gc = (12, 0, 1);
      sdma = (7, 0, 1);
      xccs = 1;
      shader_engines = 4;
      compute_units = 64;
      array_units = 8;
      scratch_slots = 32;
    }
  in
  [
    ("an R9700", r9700, 32);
    ( "an RX 7900 XTX",
      {
        r9700 with
        target = (11, 0, 0);
        gc = (11, 0, 0);
        sdma = (6, 0, 0);
        shader_engines = 6;
        compute_units = 96;
      },
      48 );
    ( "an RX Vega 64",
      {
        r9700 with
        target = (9, 0, 0);
        gc = (9, 0, 1);
        sdma = (4, 0, 0);
        compute_units = 64;
        array_units = 16;
      },
      64 );
    ( "an MI300X",
      {
        r9700 with
        target = (9, 4, 2);
        gc = (9, 4, 3);
        sdma = (4, 4, 2);
        xccs = 8;
        compute_units = 38;
        array_units = 10;
      },
      304 );
  ]

let counts =
  [
    ("xccs", { gfx1201 with xccs = 0 });
    ("shader_engines", { gfx1201 with shader_engines = 0 });
    ("compute_units", { gfx1201 with compute_units = -1 });
    ("scratch_slots", { gfx1201 with scratch_slots = 0 });
  ]

let gpus =
  group "GPUs"
    [
      cases "compute units"
        ~id:(fun (name, _, n) -> strf "%s states %d compute units" name n)
        units
        (fun (_, gpu, n) -> equal int n (A.path_compute_units (path_of gpu)));
      cases "counts"
        ~id:(fun (field, _) -> strf "make refuses a GPU of %s below 1" field)
        counts
        (fun (field, gpu) ->
          raises_match
            (Exn.invalid_arg ~sub:("Rig_amd.make: the GPU's " ^ field))
            (fun () -> A.make ~word:(H.word ()) (path_of gpu)));
      (* SQ_WAVES and SQ_WAVES_SAVED, which a device counts whether listed or
         not, and a counter it counts only when listed. *)
      cases "listed twice"
        ~id:(strf "make refuses to measure %s listed twice")
        [ "SQ_WAVES"; "SQ_WAVES_SAVED"; "SQ_INSTS_VALU" ]
        (fun n ->
          let measure = { A.counters = [ n; n ] } in
          match A.make ~measure ~word:(H.word ()) (path_of gfx1201) with
          | Ok _ -> failf "make measured %s listed twice" n
          | Error why -> contains ~sub:(n ^ " is listed twice") why);
      test "AMD's display controllers and accelerators are GPUs" (fun () ->
          equal bool ~msg:"display" true
            (A.is_gpu ~vendor:0x1002 ~class_:0x030000);
          equal bool ~msg:"accelerator" true
            (A.is_gpu ~vendor:0x1002 ~class_:0x120000);
          equal bool ~msg:"audio" false
            (A.is_gpu ~vendor:0x1002 ~class_:0x040300);
          equal bool ~msg:"bridge" false
            (A.is_gpu ~vendor:0x1002 ~class_:0x060400);
          equal bool ~msg:"another vendor" false
            (A.is_gpu ~vendor:0x10de ~class_:0x030000));
    ]

type gpu = S.t = { d : Rig.t; g : A.t }

let waits_on g =
  if not (A.facts g).waits then
    skip ~reason:"the GPU's compute queue does not wait on words" ()

(* Code objects *)

let read_fixture name =
  In_channel.with_open_bin ("fixtures/" ^ name) In_channel.input_all

let kernels_bin = lazy (read_fixture "kernels_gfx1201.hsaco")
let work_bin = lazy (read_fixture "work_gfx1201.hsaco")
let launch_bin = lazy (read_fixture "launch_gfx1201.hsaco")
let launch_bin_942 = lazy (read_fixture "launch_gfx942.hsaco")

let launch_kernel name =
  let co = Result.get_ok (Abi.Code_object.of_string (Lazy.force launch_bin)) in
  Option.get (Abi.Code_object.kernel co name)

(* [bin] laid over new [`Device] memory of [g]: the image, its memory and the
   bytes to copy there. *)
let load g bin =
  match A.image g bin with
  | Error why -> fail why
  | Ok (Rig_edge.Loaded _) -> fail "an image the device placed itself"
  | Ok (Rig_edge.Place (n, lay)) ->
      let r = Option.get (A.alloc g Device n) in
      let m, bytes = lay r in
      (m, r, bytes)

(* [bin] as [load] lays it, its bytes copied to its memory's start on the copy
   queue from [Pinned] memory, so that its kernels run. *)
let placed g bin =
  let m, r, bytes = load g bin in
  let n = String.length bytes in
  let src = Option.get (A.alloc g Pinned n) in
  H.write (host src) bytes;
  let v = S.signaled g + 1 in
  (match E.submit g ~v [| E.copy ~dst:(address r) ~src:(address src) n |] with
  | `Ok -> ()
  | `Failed why -> fail why);
  S.reached g v;
  A.free g src;
  (m, r)

(* Misuse *)

(* What rig_amd_room answers for a part the device does not run. *)
let c_room () =
  let never = room_answer in
  S.with_ @@ fun { g; _ } ->
  let none = `Words 0 in
  equal never ~msg:"a part of 16 words" `Fits
    (E.room g [| E.raw ~queue:0 ~work:(`Words 16) () |]);
  equal never ~msg:"a copy on the compute queue" `Never
    (E.room g [| E.raw ~queue:0 ~work:(`Copy 64) () |]);
  List.iter
    (fun queue ->
      equal never ~msg:"a ring C call" `Never
        (E.room g [| E.raw ~queue ~work:`C_call () |]))
    [ 0; 1 ];
  equal never ~msg:"a part of no kind" `Never (E.room g [| E.raw ~queue:0 () |]);
  equal never ~msg:"after its own index" `Never
    (E.room g [| E.raw ~queue:1 ~work:none ~after:[| 0 |] () |]);
  equal never ~msg:"a queue of no index" `Never
    (E.room g [| E.raw ~queue:2 ~work:none () |]);
  equal never ~msg:"a negative queue" `Never
    (E.room g [| E.raw ~queue:(-1) ~work:none () |])

let misuse =
  group "misuse" [ test "the C room refuses what part refuses" c_room ]

(* Images *)

let loads () =
  S.with_ @@ fun { g; _ } ->
  let bin = Lazy.force kernels_bin in
  let co = Result.get_ok (Abi.Code_object.of_string bin) in
  (match A.image g bin with
  | Ok (Rig_edge.Place (n, _)) ->
      equal int ~msg:"the image's size" (Abi.Code_object.size co) n
  | Ok (Rig_edge.Loaded _) | Error _ -> fail "no image to place");
  match load g bin with
  | m, r, bytes ->
      at_most int ~msg:"the image's bytes" ~than:(Abi.Code_object.size co)
        (String.length bytes);
      List.iter
        (fun name ->
          let k = Option.get (Abi.Code_object.kernel co name) in
          equal (option int) ~msg:name
            (Some (address r + k.descriptor))
            (code_of (A.entry m name));
          let e = found (A.entry m name) in
          equal
            (pair (option int) (option int))
            ~msg:(name ^ ": params and threads")
            (Some k.explicit_size, Some k.max_threads)
            (e.params, e.threads))
        [ "empty"; "double_index"; "spin"; "wild" ];
      equal (option int) ~msg:"no kernel" None (code_of (A.entry m "nothing"));
      equal (option int) ~msg:"a symbol of no kernel" None
        (code_of (A.entry m "__clang_ocl_kern_imp_spin"));
      A.unload g m;
      A.free g r

(* A code object for another processor, and bytes that are none. *)
let refusals () =
  S.with_ @@ fun { g; _ } ->
  let result =
    Testable.make
      ~pp:(fun ppf -> function
        | Ok _ -> Format.pp_print_string ppf "Ok _"
        | Error e -> Format.fprintf ppf "Error %S" e)
      ~equal:(fun a b ->
        match (a, b) with
        | Error a, Error b -> a = b
        | Ok _, Ok _ -> true
        | _ -> false)
  in
  let image bin = Result.map ignore (A.image g bin) in
  let arch = (A.facts g).arch in
  let other, processor =
    if arch = "gfx942" then (kernels_bin, "gfx1201")
    else (launch_bin_942, "gfx942")
  in
  equal result ~msg:"another processor"
    (Error (strf "a code object for %s; the GPU is %s" processor arch))
    (image (Lazy.force other));
  equal result ~msg:"not a code object"
    (Result.map ignore (Abi.Code_object.of_string "\127ELF but not one"))
    (image "\127ELF but not one")

let images =
  group "images"
    [
      test "an image names its kernels' descriptors in its code" loads;
      test "an image refuses what the GPU cannot run, saying why" refusals;
    ]

(* Entries *)

(* The bytes of [ids]'s parameters: [out]'s offset into its buffer, [a], [b] and
   [f]. *)
let ids_params ~out ~a ~b ~f =
  let p = Bytes.create 24 in
  Bytes.set_int64_le p 0 (Int64.of_int out);
  Bytes.set_int64_le p 8 (Int64.of_int a);
  Bytes.set_int32_le p 16 (Int32.of_int b);
  Bytes.set_int32_le p 20 (Int32.bits_of_float f);
  Bytes.to_string p

(* What [entry] makes of a kernel: a launch, once, with its scratch; and what it
   refuses. *)
let entries () =
  S.with_ @@ fun { g; _ } ->
  let m, r, _ = load g (Lazy.force launch_bin) in
  let e = found (A.entry m "ids") in
  not_equal nativeint ~msg:"a PM4 queue's launch" 0n e.launch;
  equal nativeint ~msg:"made once" e.launch (found (A.entry m "ids")).launch;
  contains ~msg:"a kernel with scratch that reads its dispatch packet"
    ~sub:"dispatch packet"
    (refusal (A.entry m "packet_scratch"));
  not_equal nativeint ~msg:"a kernel with scratch" 0n
    (found (A.entry m "scratch")).launch;
  contains ~msg:"a kernel that reads its dispatch packet" ~sub:"dispatch packet"
    (refusal (A.entry m "packet"));
  A.unload g m;
  A.free g r;
  let m, r, _ = load g (read_fixture "hidden_gfx1201.hsaco") in
  contains ~msg:"a kernel that reads a runtime's service"
    ~sub:"hidden_printf_buffer"
    (refusal (A.entry m "every"));
  A.unload g m;
  A.free g r

(* What the room check answers for a launch: a launch fits within its function's
   256 work-items per group and the GPU's 64 KiB of LDS less the 256 bytes
   [lds] takes itself; it never fits past them, or with fewer parameter bytes
   than its function reads. *)
let launch_room () =
  S.with_ @@ fun { g; _ } ->
  let m, r, _ = load g (Lazy.force launch_bin) in
  let ids = found (A.entry m "ids") and lds = found (A.entry m "lds") in
  let params = ids_params ~out:0 ~a:0 ~b:0 ~f:0. in
  let room ?(e = ids) ?shared groups threads =
    E.room g [| E.launch e ~groups ~threads ?shared params [ (0, 0) ] |]
  in
  equal room_answer ~msg:"256 work-items" `Fits (room (1, 1, 1) (64, 2, 2));
  equal room_answer ~msg:"16 of the 24 bytes of ids's parameters" `Never
    (E.room g
       [|
         E.launch ids ~groups:(1, 1, 1) ~threads:(64, 1, 1)
           (String.sub params 0 16)
           [ (0, 0) ];
       |]);
  equal room_answer ~msg:"257 work-items" `Never (room (1, 1, 1) (257, 1, 1));
  equal room_answer ~msg:"the GPU's LDS" `Fits
    (room ~e:lds ~shared:(65536 - 256) (1, 1, 1) (64, 1, 1));
  equal room_answer ~msg:"past the GPU's LDS" `Never
    (room ~e:lds ~shared:(65536 - 255) (1, 1, 1) (64, 1, 1));
  A.unload g m;
  A.free g r

let entries =
  group "entries"
    [
      test
        "entry makes a launch once, with its scratch, and refuses what a \
         launch cannot write"
        entries;
      test "a launch fits within its function's and the GPU's limits"
        launch_room;
    ]

(* NOPs

   A PM4 NOP one word long (count 0x3fff), the word Linux's amdgpu driver pads
   compute rings with (gfx_v12_0.c). SDMA reads a zero word as a NOP, as the
   writer's own padding does. Words of 2^i NOPs, one per queue and size up to
   2^20, move a ring along cheaply. *)

let pm4_nop = 0xffff1000
let pads = Hashtbl.create 42

let pad ~compute i =
  match Hashtbl.find_opt pads (compute, i) with
  | Some f -> f
  | None ->
      let w = if compute then pm4_nop else 0 in
      let f =
        E.words
          ~queue:(if compute then "COMPUTE:0" else "COPY:0")
          (Array.make (1 lsl i) w)
      in
      Hashtbl.add pads (compute, i) f;
      f

(* The largest 2^i at most [n], up to 2^20. *)
let log2 n =
  let i = ref 0 in
  while !i < 20 && 1 lsl (!i + 1) <= n do
    incr i
  done;
  !i

(* Room

   [room] answers [`Later] only while one of the device's values is unreached:
   once the word holds the last value, it answers what it answers on a device
   that ran nothing. A wait on a host word holds the values unreached until the
   test runs them. *)

type work = Words of int | Copy of int
type spec = { compute : bool; work : work; after : int list }
type step = Submit of spec list | Burst of int | Run

let nops = lazy (Array.make (1 lsl 21) pm4_nop)
let zeros = lazy (Array.make (1 lsl 21) 0)

(* [specs] as parts of [g], whose copies run between [src] and [dst]. *)
let parts (src, dst) specs =
  let part s =
    let after = Array.of_list s.after in
    match s.work with
    | Words n when s.compute ->
        E.words ~queue:"COMPUTE:0" ~after (Array.sub (Lazy.force nops) 0 n)
    | Words n ->
        E.words ~queue:"COPY:0" ~after (Array.sub (Lazy.force zeros) 0 n)
    | Copy n -> E.copy ~after ~dst:(address dst) ~src:(address src) n
  in
  Array.of_list (List.map part specs)

let spec =
  let open Gen in
  let* compute = bool in
  let* work =
    if compute then
      map (fun n -> Words n) (of_list [ 1; 64; 1 lsl 16; 1 lsl 20; 1 lsl 21 ])
    else
      frequency
        [
          (4, map (fun n -> Words n) (of_list [ 1; 64; 1 lsl 19; 1 lsl 20 ]));
          (1, map (fun n -> Copy n) (of_list [ 1; 4096 ]));
        ]
  in
  let compute = compute && match work with Copy _ -> false | _ -> true in
  let+ after = list ~size:(int_range 0 2) (int_range 0 3) in
  { compute; work; after }

(* Steps that pass each ring's end and meet a full ring while a value is
   unreached. The rings a device opens with hold 2^22 words, of which a
   submission takes fewer than the compute ring's and at most half the copy
   ring's: the third step's 2^21 words do not fit beside the second's, both
   held. *)
let program =
  let c n = { compute = true; work = Words n; after = [] }
  and z n = { compute = false; work = Words n; after = [] }
  and copy n ~after = { compute = false; work = Copy n; after } in
  [
    Submit [ c 1; z 64; copy 4096 ~after:[ 0 ] ];
    Submit [ c (1 lsl 21) ];
    Submit [ c (1 lsl 21) ];
    Run;
    Burst 100;
    Submit [ c (1 lsl 20); copy 1 ~after:[ 0 ]; z (1 lsl 20) ];
    Submit [ z (1 lsl 20) ];
    Run;
    Submit [ z (1 lsl 20) ];
    Submit [ z (1 lsl 20) ];
    Run;
    Submit [ z (1 lsl 20); c (1 lsl 21) ];
    Run;
  ]

(* Another device of the GPU, beside the one [S.open_] gives, which the caller
   stops. A process takes a GPU with no kernel driver once. *)
let second () =
  if not (S.present ()) then skip ~reason:"no AMD GPU" ();
  match S.second ~word:(H.word ()) with
  | None -> skip ~reason:"one device of the GPU at a time" ()
  | Some r -> require_ok r

let regions g =
  (Option.get (A.alloc g Pinned 4096), Option.get (A.alloc g Pinned 4096))

(* The fresh device: a second device of the GPU that runs nothing, which the
   laws compare with. *)
let fresh =
  fixture
    ~teardown:(fun (f, _) -> A.stop f ~fault:None)
    (fun () ->
      let f = second () in
      (f, regions f))

let room_from_the_word () =
  let f, fr = fresh () in
  S.with_ @@ fun { g; _ } ->
  waits_on g;
  let rs = regions g in
  let flag = Option.get (A.alloc g Pinned 8) in
  let last = ref (S.signaled g) and laters = ref 0 in
  let hold () =
    H.set64 (host flag) 0;
    incr last;
    equal answer ~msg:"the hold" `Ok
      (E.submit g ~v:!last ~waits:[| (address flag, 1) |] [||])
  in
  let run () =
    H.set64 (host flag) 1;
    S.reached g !last
  in
  let one specs =
    let ps = parts rs specs in
    let reference () = E.room f (parts fr specs) in
    (* The word read before the room check: the check reads it at least as far
       along. *)
    let idle = S.signaled g = !last in
    let a = E.room g ps in
    if idle then equal room_answer ~msg:"every value reached" (reference ()) a;
    let a =
      if a <> `Later then a
      else begin
        incr laters;
        run ();
        let a = E.room g ps in
        equal room_answer ~msg:"once the word reached the last value"
          (reference ()) a;
        a
      end
    in
    if a = `Fits then begin
      incr last;
      equal answer ~msg:"submit" `Ok (submit g ~v:!last ps)
    end
  in
  hold ();
  List.iter
    (function
      | Submit specs -> one specs
      | Burst n ->
          for _ = 1 to n do
            one []
          done
      | Run ->
          run ();
          hold ())
    program;
  run ();
  at_least int ~msg:"rooms that answered Later" ~than:1 !laters;
  let wrapped q =
    let placed, size = A.ring g q in
    greater int ~msg:(q ^ ": the words placed on its ring") ~than:size placed
  in
  wrapped "COMPUTE:0";
  wrapped "COPY:0"

let rank = function `Fits -> 0 | `Later -> 1 | `Grow -> 2 | `Never -> 3

(* Adding actual parts cannot make work fit that was refused. *)
let more = Gen.pair (Gen.list ~size:(Gen.int_range 0 4) spec) spec

let grows_with_work (ss, s) =
  let f, fr = fresh () in
  let room ss =
    E.room f (parts fr (List.map (fun s -> { s with after = [] }) ss))
  in
  let before = room ss and alone = room [ s ] and after = room (ss @ [ s ]) in
  at_least int ~msg:"with one part more" ~than:(rank before) (rank after);
  at_least int ~msg:"with parts before it" ~than:(rank alone) (rank after)

let room =
  group "room"
    [
      test "room is Later only while a value is unreached" room_from_the_word;
      prop ~count:100
        "room never fits work with more parts than work it refused" more
        grows_with_work;
    ]

(* Growth

   A growth makes a larger argument segment, which the next room that needs it
   installs once the device is idle: while a value the device holds is
   unreached, that room answers [`Later], and so does every room after it, also
   for work that fits, until the value is reached and the segment installed. *)

let pp_grown ppf = function
  | Rig_edge.Grown -> Format.pp_print_string ppf "Grown"
  | Short n -> Format.fprintf ppf "Short %d" n

let grown = Testable.make ~pp:pp_grown ~equal:( = )

let held_growth () =
  S.with_ @@ fun { g; _ } ->
  waits_on g;
  let n = 200 in
  let flag = Option.get (A.alloc g Pinned 8) in
  let out = Option.get (A.alloc g Pinned (4 * n)) in
  H.set64 (host flag) 0;
  H.write (host out) (String.make (4 * n) '\000');
  let m, r = placed g (read_fixture "hidden_gfx1201.hsaco") in
  let wide = found (A.entry m "wide") in
  let v = S.signaled g + 1 in
  equal answer ~msg:"the hold" `Ok
    (E.submit g ~v ~waits:[| (address flag, 1) |] [||]);
  let params i = le64 (4 * i) ^ le32s [ i + 1; 0 ] in
  let launches =
    Array.init n (fun i ->
        E.launch wide ~groups:(1, 1, 1) ~threads:(1, 1, 1) (params i)
          [ (0, 0) ])
  in
  let fits = [| E.raw ~queue:0 ~work:(`Words 16) () |] in
  equal room_answer ~msg:"work that fits, before the growth" `Fits
    (E.room g fits);
  equal room_answer ~msg:"200 launches of 8 KiB of arguments" `Grow
    (E.room g launches);
  equal grown ~msg:"the growth" Grown (A.grow g);
  equal room_answer ~msg:"the launches, the value held" `Later
    (E.room g launches);
  equal room_answer ~msg:"work that fits, the value held" `Later
    (E.room g fits);
  H.set64 (host flag) 1;
  S.reached g v;
  equal room_answer ~msg:"the launches, the value reached" `Fits
    (E.room g launches);
  equal answer ~msg:"the launches" `Ok
    (E.submit g ~v:(v + 1) ~slots:[| address out |] launches);
  S.reached g (v + 1);
  equal string ~msg:"the stored words"
    (le32s (List.init n (fun i -> i + 1)))
    (H.read (host out) (4 * n));
  A.unload g m;
  List.iter (A.free g) [ r; flag; out ]

let growth =
  group "growth"
    [
      test "a growth is installed once the device is idle, every room waiting"
        held_growth;
    ]

(* On a GPU *)

(* Work through rig, on a device [S.open_] opened *)

let buffer ?(memory = Rig.Device) t n = Rig.Buffer.create ~memory t.d n
let view b first length = Rig.Buffer.view b ~first ~length

let host_buffer s =
  let b = Bigarray.(Array1.create char c_layout (String.length s)) in
  String.iteri (fun i c -> b.{i} <- c) s;
  Rig.Buffer.of_bigarray b

(* The host writes [s] at [b]'s start; it reads [b]'s bytes. *)
let put b s =
  Rig.Buffer.copy ~src:(host_buffer s) ~dst:(view b 0 (String.length s))

let get b =
  let n = Rig.Buffer.length b in
  let a = Bigarray.(Array1.create char c_layout n) in
  Rig.Buffer.copy ~src:b ~dst:(Rig.Buffer.of_bigarray a);
  String.init n (fun i -> a.{i})

let copy ~dst src =
  Rig_gpu_support.work Rig.Submission.(copy ~src:(Buffer src) ~dst:(Buffer dst))

(* Submits [ps] and waits for their point. *)
let run t ps = Rig.Point.wait (S.submit_work t (Array.to_list ps))

let pattern n seed =
  String.init n (fun i -> Char.chr ((seed + (i * 7)) land 0xff))

(* Kernels *)

(* A fixture's code object: its bytes and its description. *)
type code = { binary : string; co : Abi.Code_object.t }

let code_of bin =
  lazy
    (let binary = Lazy.force bin in
     { binary; co = Result.get_ok (Abi.Code_object.of_string binary) })

let kernels = code_of kernels_bin
let other = code_of (lazy (read_fixture "other_gfx1201.hsaco"))
let work_code = code_of work_bin

let words p =
  let s = Abi.Packet.encode Int64.of_int p in
  Array.init
    (String.length s / 4)
    (fun i -> Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff)

(* The words of a dispatch of [name] of [of_] over [groups] workgroups of 64,
   its arguments at [args], its descriptor at [entry name]. *)
let dispatch ?(of_ = kernels) gpu entry name ~args ~groups =
  let k = Option.get (Abi.Code_object.kernel (Lazy.force of_).co name) in
  let base = entry name - k.descriptor in
  words
    (Pm4.run gpu
       (Pm4.dispatch gpu k ~program:(base + k.entry) ~scratch:0 ~args ~packet:0
          ~threads:(64, 1, 1) ~groups:(groups, 1, 1) ()))

let image ?(of_ = kernels) t =
  match Rig.Image.load t.d (Lazy.force of_).binary with
  | Ok p -> p
  | Error why -> fail why

let gfx1201_only (t : gpu) =
  let c = A.capability t.g in
  if c.gpu.target <> (12, 0, 1) then
    skip ~reason:(Gpu.processor c.gpu ^ " runs no gfx1201 code") ()

(* Fixed-address packets are encoded after their submission owns the memory. The
   words' count is independent of the addresses placed in them. *)
let encoded_words ~units ~fixed encode =
  let b = Rig.Buffer.create Rig.host (4 * units) in
  let work = Rig_gpu_support.work (Rig.Submission.words b) in
  {
    work with
    fixed;
    init =
      (fun s ->
        Rig.Buffer.write b Bigarray.int32 (fun data ->
            Array.iteri (fun i w -> data.{i} <- Int32.of_int w) (encode s));
        None);
  }

let kernel ?of_ t p name ~groups ~fixed args =
  let a = buffer ~memory:Pinned t 4096 in
  let entry f = Rig.Image.entry (Option.get (Rig.Image.resolve p f)) in
  let dispatch args =
    dispatch ?of_ (A.capability t.g).gpu entry name ~args ~groups
  in
  let units = Array.length (dispatch 0) in
  let work =
    encoded_words ~units ~fixed:((a, Rig.Read) :: fixed)
      (fun s ->
        let addr = Rig.Submission.address s in
        let values = args addr in
        Rig.Buffer.blit_from_string values 0 a 0 (String.length values);
        dispatch (addr a))
  in
  { work with keep = Kept p }

let multiples k n = le32s (List.init n (fun i -> k * i))
let doubled = multiples 2

(* Launches on the GPU *)

module Sub = Rig.Submission

let launch_code = code_of launch_bin

(* The values of a launch over [groups] of [threads] (each defaults to one)
   with [shared] bytes of LDS and [params] bytes of parameters, 0. *)
let launch_args ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1)) ?(shared = 0)
    params =
  { Sub.groups; threads; shared; params = Bytes.make params '\000' }

(* Submits one launch of [p]'s [name] over [groups] of [threads], its groups
   taking [shared] bytes, whose parameters [set] writes, using each buffer of
   [uses] with its access, and waits for it. *)
let launch t p name ~params ~refs ~groups ~threads ?(shared = 0) ~set ~uses
    () =
  let buffers, access = Array.split (Array.of_list uses) in
  let ref_ (at, slot) =
    match access.(slot) with
    | Rig.Read -> Sub.read slot ~at
    | Read_write -> Sub.write slot ~at
  in
  let refs = Array.of_list (List.map ref_ refs) in
  let fn = Option.get (Rig.Image.resolve p name) in
  let s = Sub.make t.d [| Sub.launch ~refs fn ~params |] in
  let v = launch_args ~groups ~threads ~shared params in
  set v.Sub.params;
  Rig.Point.wait (Rig.submit s ~buffers ~args:[| v |])

(* What [p]'s [scratch] kernel stores, over a group of 64 work-items each
   storing 5 times its index through its scratch. *)
let scratch_stores t p =
  let out = buffer ~memory:Pinned t (4 * 64) in
  launch t p "scratch" ~params:12
    ~refs:[ (0, 0) ]
    ~groups:(1, 1, 1) ~threads:(64, 1, 1)
    ~set:(fun b -> Bytes.set_int32_le b 8 5l)
    ~uses:[ (out, Rig.Read_write) ]
    ();
  get out

let scratch_launch () =
  S.with_ @@ fun t ->
  let p = image ~of_:launch_code t in
  equal string ~msg:"out" (multiples 5 64) (scratch_stores t p)

(* [binary] with [n] bytes of scratch per lane for each kernel that takes some:
   the second word of its descriptor (llvm's AMDGPUUsage, Kernel Descriptor),
   which the file holds at a multiple of 64 bytes. *)
let with_scratch n { binary; co } =
  let b = Bytes.of_string binary in
  let taken =
    (Option.get (Abi.Code_object.kernel co "scratch")).private_segment
  in
  for i = 0 to (Bytes.length b / 64) - 1 do
    let at = (64 * i) + 4 in
    if Bytes.get_int32_le b at = Int32.of_int taken then
      Bytes.set_int32_le b at (Int32.of_int n)
  done;
  (taken, code_of (lazy (Bytes.to_string b)))

(* A kernel that takes more scratch replaces the device's, which a retire gives
   back once its work is done. *)
let replaced_scratch () =
  S.with_ @@ fun t ->
  gfx1201_only t;
  let held () =
    match S.vram 0 with
    | Some n -> n
    | None -> skip ~reason:"KFD shows no count of this process's GPU memory" ()
  in
  let taken, larger = with_scratch 32768 (Lazy.force launch_code) in
  let run of_ =
    let p = image ~of_ t in
    equal string ~msg:"out" (multiples 5 64) (scratch_stores t p);
    p
  in
  let ps = [ run launch_code; run larger ] in
  let before = held () in
  A.retire t.g;
  at_least int ~msg:"the GPU memory given back"
    ~than:(Abi.Scratch.size (A.capability t.g).gpu taken)
    (before - held ());
  ignore (Sys.opaque_identity ps)

(* [n] words of [t]'s compute queue that do nothing, [n] a multiple of 16:
   PM4 NOPs, or AQL packets of the vendor's format that each run an indirect
   buffer of one PM4 NOP, in a word of [t]'s memory the work holds. *)
let nop_words (t : S.t) n =
  let b = Rig.Buffer.create Rig.host (4 * n) in
  let fill words =
    Rig.Buffer.write b Bigarray.int32 (fun data ->
        for i = 0 to n - 1 do
          data.{i} <- Int32.of_int words.(i mod Array.length words)
        done)
  in
  let work = Rig_gpu_support.work (Sub.words b) in
  match (A.capability t.g).compute with
  | Pm4 ->
      fill [| pm4_nop |];
      work
  | Aql _ ->
      let nop = buffer ~memory:Pinned t 4 in
      put nop (le32s [ pm4_nop ]);
      {
        work with
        fixed = [ (nop, Rig.Read) ];
        init =
          (fun s ->
            fill
              (words
                 (Abi.Aql.indirect_buffer (Sub.address s nop) ~dwords:1));
            None);
      }

(* An AQL compute ring grows as a new queue, with a descriptor of its own: a
   submission of AQL packets that do nothing ([nop_words]) past the ring's
   room runs whole, and the scratch kernel then runs on the new queue, whose
   descriptor holds the scratch the old one's last value left. A GPU whose
   compute queue reads PM4 packets skips. *)
let aql_growth () =
  S.with_ @@ fun t ->
  (match (A.capability t.g).compute with
  | Pm4 -> skip ~reason:"the compute queue reads PM4 packets" ()
  | Aql _ -> ());
  let p = image ~of_:launch_code t in
  equal string ~msg:"before the growth" (multiples 5 64) (scratch_stores t p);
  let _, size = A.ring t.g "COMPUTE:0" in
  Rig.Point.wait (S.submit_work t [ nop_words t (size + 16) ]);
  let _, grown = A.ring t.g "COMPUTE:0" in
  at_least int ~msg:"the ring's size" ~than:(2 * size) grown;
  equal string ~msg:"after the growth" (multiples 5 64) (scratch_stores t p)

(* [lds] over a group of 64 work-items, its tile of [n] words in the dynamic LDS
   after the 256 bytes it takes itself: the tile's last words, which only a
   group segment grown by the launch's shared memory holds. *)
let lds_launch n () =
  S.with_ @@ fun t ->
  let p = image ~of_:launch_code t in
  let out = buffer ~memory:Pinned t (4 * 64) in
  let own = (launch_kernel "lds").group_segment in
  launch t p "lds" ~params:16
    ~refs:[ (0, 0) ]
    ~groups:(1, 1, 1) ~threads:(64, 1, 1) ~shared:(4 * n)
    ~set:(fun b ->
      Bytes.set_int32_le b 8 (Int32.of_int own);
      Bytes.set_int32_le b 12 (Int32.of_int n))
    ~uses:[ (out, Rig.Read_write) ]
    ();
  equal string ~msg:"out" (multiples 1 64) (get out)

(* Many submissions in flight reuse the argument segment while each launch
   writes a distinct output. Every ref must keep the value its submit copied. *)
let launch_segments_hw () =
  S.with_ @@ fun t ->
  let p = image t in
  let count = 64 and rounds = 32 and lanes = 64 in
  let out = buffer ~memory:Pinned t (4 * count * rounds * lanes) in
  put out (String.make (Rig.Buffer.length out) '\255');
  let sizes = [| 4096; 4096; 4096; 8; 63; 64; 65 |] in
  let fn = require_some (Rig.Image.resolve p "double_index") in
  let ps =
    Array.init count (fun i ->
        Sub.launch ~refs:[| Sub.write 0 ~at:0 |] fn
          ~params:sizes.(i mod Array.length sizes))
  in
  let s = Sub.make t.d ps in
  let args =
    Array.init count (fun i ->
        launch_args ~threads:(lanes, 1, 1) sizes.(i mod Array.length sizes))
  in
  let last = ref None in
  for round = 0 to rounds - 1 do
    Array.iteri
      (fun i v ->
        let at = 4 * lanes * ((round * count) + i) in
        Bytes.set_int64_le v.Sub.params 0 (Int64.of_int at))
      args;
    last := Some (Rig.submit s ~buffers:[| out |] ~args)
  done;
  Rig.Point.wait (Option.get !last);
  equal string ~msg:"every launch's output"
    (String.concat "" (List.init (count * rounds) (fun _ -> doubled lanes)))
    (get out)

(* A submission of [n] launches of [wide], whose arguments take 8 KiB each, runs
   whole: from 128 on they exceed half the device's first argument segment,
   which grows. A launch takes the room its arguments take. Launch [i] stores
   [i + 1] at word [i] of [out]. *)
let hidden_code = code_of (lazy (read_fixture "hidden_gfx1201.hsaco"))

(* What a submission of [n] launches of [p]'s [wide] on [t] stores into a
   buffer of its own: launch [i] stores [i + 1] at word [i]. *)
let tokens n = le32s (List.init n (fun i -> i + 1))

let stores_wide t p n =
  let out = buffer ~memory:Pinned t (4 * n) in
  let fn = Option.get (Rig.Image.resolve p "wide") in
  let s =
    Sub.make t.d
      (Array.init n (fun _ ->
           Sub.launch ~refs:[| Sub.write 0 ~at:0 |] fn ~params:16))
  in
  let values i =
    let v = launch_args 16 in
    Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (4 * i));
    Bytes.set_int32_le v.Sub.params 8 (Int32.of_int (i + 1));
    v
  in
  Rig.Point.wait
    (Rig.submit s ~buffers:[| out |] ~args:(Array.init n values));
  get out

let wide_launches n =
  S.with_ @@ fun t ->
  equal string ~msg:"the stored words" (tokens n)
    (stores_wide t (image ~of_:hidden_code t) n)

(* Two domains submit to one device opened with first rings of 16 KiB and a
   first segment of 32 KiB ([A.set_first_sizes]): launches of 8 KiB of
   arguments, words that do nothing and copies of 16 bytes. A small draw is one
   submission that fits; a past draw on a worker domain is two, each past what
   the device's segment, compute ring or copy ring holds before it, so the
   first grows that kind and the second grows it again, until it has grown to
   16 times its first size. Each submission runs whole, launches and copies storing their bytes,
   whatever growth the other's needed. A copy ring that keeps its first size
   takes small draws only: the rings group states its [`Never]. *)
type grower = {
  t : S.t;
  wide : Rig.Image.t;
  home : Domain.id; (* the test's domain, which starts the device *)
  first : int array; (* each kind's first size, in [sizes]' order *)
  seen : int list Atomic.t array; (* each kind's sizes after a call *)
}

let ring_bytes = 16 lsl 10
let segment_bytes = 32 lsl 10

(* The kinds that grow, in [sizes]' order. *)
let kinds = [| "the segment"; "the compute ring"; "the copy ring" |]

(* Each kind's size: the segment's bytes, then the compute and copy rings'
   words. *)
let sizes (t : S.t) =
  [| A.segment t.g; snd (A.ring t.g "COMPUTE:0"); snd (A.ring t.g "COPY:0") |]

(* Adds each kind's size now to the sizes [x] has seen, from either domain. *)
let observe x =
  let rec add seen n =
    let l = Atomic.get seen in
    if not (List.mem n l || Atomic.compare_and_set seen l (n :: l)) then
      add seen n
  in
  let now = sizes x.t in
  Array.iteri (fun i seen -> add seen now.(i)) x.seen

(* Whether [g]'s copy ring keeps the 16 MiB it opens with, and room answers
   [`Never] past it: on SDMA 4 over PCI, whose path programs one copy queue
   (rig_amd.mli). *)
let copy_ring_fixed g =
  S.driverless ()
  &&
  let major, _, _ = (A.capability g).gpu.sdma in
  major = 4

(* Whether the copy ring keeps its first size, on a device of its own. *)
let copy_fixed = lazy (S.with_ (fun t -> copy_ring_fixed t.g))

type draw = Small | Past

let draw =
  Gen.of_list
    ~pp:(fun ppf d ->
      Format.pp_print_string ppf
        (match d with Small -> "small" | Past -> "past"))
    [ Small; Past; Past; Past ]

(* The answers of draw [d] for kind [k] of [x]: [run small], or for a past
   draw on a worker domain [run (past now)] twice, [now] what kind [k] holds
   before each, while it has not grown to 16 times its first. A draw on the
   test's domain, which runs alone, is small, so the growths happen beside
   the other domain's work. *)
let drawn x d k ~small ~past run =
  let d = if Domain.self () = x.home then Small else d in
  let once () =
    let now = (sizes x.t).(k) in
    run (if now < 16 * x.first.(k) then past now else small)
  in
  match d with
  | Small -> [ run small ]
  | Past ->
      let a = once () in
      [ a; once () ]

(* A draw's answer: its submissions' one answer, or each in turn. *)
let draw_answer l =
  let a = List.hd l in
  if List.for_all (( = ) a) l then a else String.concat ", then " l

let stored = "stored"

(* The copy ring's words per copy of 16 bytes, as AMD's room counts them:
   SDMA's linear copy and the fence after it. *)
let copy_words = 7 + 4

(* A launch's bytes of the segment, at least: its 8 KiB of arguments. *)
let launch_bytes = 8192

(* Past half the segment, as a submission's arguments never wrap. *)
let launches_on x d =
  draw_answer
  @@ drawn x d 0 ~small:1
    ~past:(fun b -> (b / 2 / launch_bytes) + 1)
    (fun n ->
      let r =
        if stores_wide x.t x.wide n = tokens n then stored else "wrong"
      in
      observe x;
      r)

(* Past the compute ring, a power of two of words. *)
let nops_on x d =
  ignore
    (drawn x d 1 ~small:16
       ~past:(fun w -> w + 16)
       (fun n ->
         Rig.Point.wait (S.submit_work x.t [ nop_words x.t n ]);
         observe x)
      : unit list)

(* Past half the copy ring, as SDMA packets never wrap, but on a copy ring
   that keeps its first size. Copy [i] of [n] takes bytes [16 i] to
   [16 i + 15] of a pattern. *)
let copies_on x d =
  let d = if Lazy.force copy_fixed then Small else d in
  draw_answer
  @@ drawn x d 2 ~small:1
    ~past:(fun w -> (w / 2 / copy_words) + 1)
    (fun n ->
      let t = x.t in
      let src = buffer ~memory:Pinned t (16 * n)
      and dst = buffer ~memory:Pinned t (16 * n) in
      put src (pattern (16 * n) 7);
      let part i = copy ~dst:(view dst (16 * i) 16) (view src (16 * i) 16) in
      Rig.Point.wait (S.submit_work t (List.init n part));
      observe x;
      if get dst = pattern (16 * n) 7 then stored else "wrong")

(* The device a program's starts give, opened at its first with the first
   sizes above, but a copy ring that keeps its first at 16 MiB: a second start
   gives it again, so that a program's calls reach one device, which a path
   that opens a GPU once per process also holds. The release closes it. *)
let started = ref None

let start () =
  match !started with
  | Some x -> x
  | None ->
      let copy = if Lazy.force copy_fixed then 16 lsl 20 else ring_bytes in
      let was =
        A.set_first_sizes ~compute:ring_bytes ~copy ~segment:segment_bytes
      in
      let t =
        Fun.protect
          ~finally:(fun () ->
            let compute, copy, segment = was in
            ignore
              (A.set_first_sizes ~compute ~copy ~segment : int * int * int))
          S.open_
      in
      let first = sizes t in
      let x =
        {
          t;
          wide = image ~of_:hidden_code t;
          home = Domain.self ();
          first;
          seen = Array.map (fun n -> Atomic.make [ n ]) first;
        }
      in
      started := Some x;
      x

(* Covers each kind's growth and its second, two and three sizes seen, but
   a copy ring that keeps its first. *)
let release x =
  started := None;
  Array.iteri
    (fun i seen ->
      if not (i = 2 && Lazy.force copy_fixed) then begin
        let n = List.length (Atomic.get seen) in
        cover (kinds.(i) ^ " grew") (n >= 2);
        cover (kinds.(i) ^ " grew twice") (n >= 3)
      end)
    x.seen;
  S.close x.t

let grower = abstract "g" ~release

let growth_commands =
  [
    command "start" (Gen.unit @-> makes grower) (fun () -> ()) start;
    command "launches"
      (grower ^-> draw @-> returns string)
      (fun _ _ -> stored)
      launches_on;
    command "nops"
      (grower ^-> draw @-> returns unit)
      (fun _ _ -> ())
      nops_on;
    command "copies"
      (grower ^-> draw @-> returns string)
      (fun () _ -> stored)
      copies_on;
  ]

(* The lap law

   Every group of every launch reads the arguments its submit wrote. The
   device's argument plane reuses its bytes lap after lap, and the GPU's L2
   may keep their lines from an earlier lap, so a launch reads its own only
   if they are invalidated after the host wrote them. A case laps a first
   segment of 32 KiB 8 times, grows it, and laps the grown one twice, with
   each kind of wait a submission's first dispatch may follow: the
   dispatches before it, a copy of its own submission, a value the copy
   queue released. *)

let args_code = code_of (lazy (read_fixture "args_gfx1201.hsaco"))

(* [lap]'s parameters: [out] at 0, [seq] at 8, [groups] at 12, then
   [lap_words] words. Group [g] stores [seq] at word [g] of [out] if each
   word [i] is [(seq lsl 12) lor i] and its grid is [groups] groups of 32
   (fixtures/args.cl). *)
let lap_params = 4096
let lap_words = 1020
let lap_groups = 1024

(* The bytes a launch of [lap] stores. *)
let window = 4 * lap_groups

(* [lap8]'s parameters: [out] at 0, [seq] at 8, then [lap8_words] words. Its
   one group stores [seq] at word 0 of [out] if each word [i] is
   [(seq lsl 12) lor i], and the low 32 bits of its arguments' address at
   word 1. *)
let lap8_params = 44
let lap8_words = 8

(* The bytes of a line of GFX12's L2 (Mesa's ac_gpu_info.c). Consecutive
   [lap8] arguments lie 128 bytes apart, so that two in one aligned span of
   these bytes share a line, and a dispatch fetches its successor's
   arguments with its own, only if the L2 fills a whole line on a miss,
   which no source states. *)
let l2_line = 256

(* A copy the device runs with its copy kernel: one row of 2 MiB within its
   Device memory. *)
let kernel_copy_bytes = 2 lsl 20

(* The size of a device's first rings unless a test sets it
   ([A.set_first_sizes]). *)
let default_ring_bytes = 16 lsl 20

type lap_step =
  | Wide of int (* a submission of [n] launches of [lap] *)
  | Joined (* a copy into the first launch's output, then two launches *)
  | Filled of { head : int; words : int; tail : int; byte : char }
    (* a fill of Device memory, then a launch *)
  | Kernel_copy (* a fill, then a copy the copy kernel runs *)
  | Adjacent of int (* [k] submissions of one launch of [lap8] *)

let pp_lap_step ppf = function
  | Wide n -> Format.fprintf ppf "Wide %d" n
  | Joined -> Format.pp_print_string ppf "Joined"
  | Filled { head; words; tail; byte } ->
      Format.fprintf ppf
        "Filled { head = %d; words = %d; tail = %d; byte = %C }" head words
        tail byte
  | Kernel_copy -> Format.pp_print_string ppf "Kernel_copy"
  | Adjacent k -> Format.fprintf ppf "Adjacent %d" k

(* A round: each kind of step once, in any order. A fill's first [head] and
   last [tail] bytes lie outside whole words, one byte at least. *)
let lap_round =
  let open Gen in
  let* n = int_range 1 3 in
  let* head = int_range 0 3 in
  let* tail = int_range (if head = 0 then 1 else 0) 3 in
  let* words = int_range 0 8 in
  let* byte = char_range 'a' 'z' in
  let* k = int_range 16 32 in
  permutation ~pp:pp_lap_step
    [
      Wide n;
      Joined;
      Filled { head; words; tail; byte };
      Kernel_copy;
      Adjacent k;
    ]

let lap_schedule = Gen.list ~size:(Gen.int_range 2 4) lap_round

(* A submission of launches, and the values its submits pass. *)
type laps = { sub : Sub.t; args : Sub.args array }

(* A case's device, what its steps submit, and what they reached. *)
type lapper = {
  dev : S.t;
  wides : laps array; (* [wides.(n - 1)] holds [n] launches *)
  behind : Rig.Buffer.t -> laps; (* one launch, that also reads the buffer *)
  joined : laps;
  four : laps; (* past half the first segment *)
  small : laps; (* one launch of [lap8] *)
  out : Rig.Buffer.t; (* 4 windows, one per launch *)
  smalls : Rig.Buffer.t; (* [lap8]'s two words *)
  fills : Rig.Buffer.t; (* Device memory *)
  filled : Bytes.t; (* what [fills] holds *)
  source : Rig.Buffer.t; (* Device memory, holding [counting] *)
  counting : string;
  target : Rig.Buffer.t; (* Device memory *)
  mutable seq : int; (* the last launch's *)
  mutable bytes : int; (* the parameters launched since the phase began *)
  mutable copies : int;
  mutable passed : Sub.args array list; (* each submit's values *)
  mutable kept : bool;
  mutable slot_waited : bool;
  mutable copy_released : bool;
  mutable kernel_copied : bool;
  mutable shared_span : bool;
}

let u32 s i = Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff

(* The index of the first byte where [a] and [b] differ, if any. *)
let differs a b =
  let n = min (String.length a) (String.length b) in
  let rec from i =
    if i = n then if String.length a = String.length b then None else Some n
    else if a.[i] <> b.[i] then Some i
    else from (i + 1)
  in
  from 0

(* [n] bytes whose 32-bit word [w] holds [w], so that two windows at different
   offsets differ. *)
let indices n =
  String.init n (fun b -> Char.chr (((b / 4) lsr (8 * (b land 3))) land 0xff))

(* A submission of [n] launches of [lap], launch [i] storing through slot [i],
   after a copy of [junk] into slot 0 if given: the first launch then waits for
   the copy. It also uses the [fixed] memory. *)
let laps ?junk ?(fixed = []) (t : S.t) lap n =
  let launch i =
    Sub.launch ~refs:[| Sub.write i ~at:0 |] lap ~params:lap_params
  in
  let copy =
    match junk with
    | None -> []
    | Some b -> [ Sub.(copy ~src:(Buffer b) ~dst:(Slot 0)) ]
  in
  let sub = Sub.make ~fixed t.d (Array.of_list (copy @ List.init n launch)) in
  let values _ =
    launch_args ~groups:(lap_groups, 1, 1) ~threads:(32, 1, 1) lap_params
  in
  { sub; args = Array.init n values }

let lapper (t : S.t) =
  let p = image ~of_:args_code t in
  let fn name = Option.get (Rig.Image.resolve p name) in
  let lap = fn "lap" in
  let junk = buffer ~memory:Pinned t window in
  Rig.Buffer.fill junk '\xee';
  let out = buffer ~memory:Pinned t (4 * window) in
  Rig.Buffer.fill out '\xff';
  let fills = buffer t 64 in
  Rig.Buffer.fill fills '\000';
  let source = buffer t (kernel_copy_bytes + 4096) in
  let counting = indices (Rig.Buffer.length source) in
  put source counting;
  let refs = [| Sub.write 0 ~at:0 |] in
  {
    dev = t;
    wides = Array.init 3 (fun n -> laps t lap (n + 1));
    behind = (fun b -> laps ~fixed:[ (b, Rig.Read) ] t lap 1);
    joined = laps ~junk t lap 2;
    four = laps t lap 4;
    small =
      {
        sub =
          Sub.make t.d [| Sub.launch ~refs (fn "lap8") ~params:lap8_params |];
        args = [| launch_args ~threads:(32, 1, 1) lap8_params |];
      };
    out;
    smalls = buffer ~memory:Pinned t 8;
    fills;
    filled = Bytes.make 64 '\000';
    source;
    counting;
    target = buffer t kernel_copy_bytes;
    seq = 0;
    bytes = 0;
    copies = 0;
    passed = [];
    kept = false;
    slot_waited = false;
    copy_released = false;
    kernel_copied = false;
    shared_span = false;
  }

(* Notes whether an earlier submit passed [args]. *)
let pass x args =
  if List.memq args x.passed then x.kept <- true
  else x.passed <- args :: x.passed

let next_seq x =
  x.seq <- x.seq + 1;
  x.seq

(* Writes into [v] the parameters of a launch of [lap] that checks [seq]. *)
let set_lap v seq =
  let b = v.Sub.params in
  Bytes.set_int32_le b 8 (Int32.of_int seq);
  Bytes.set_int32_le b 12 (Int32.of_int lap_groups);
  for i = 0 to lap_words - 1 do
    Bytes.set_int32_le b (16 + (4 * i)) (Int32.of_int ((seq lsl 12) lor i))
  done

(* A submit of launches, their windows from [from] on, and their seqs. *)
type submitted = { point : Rig.Point.t; from : int; seqs : int array }

(* Submits [l], each launch with a new seq, launch [i] storing into window [from
   + i] of [x.out]. *)
let submit_laps ?(from = 0) x l =
  pass x l.args;
  let seqs =
    Array.map
      (fun v ->
        let seq = next_seq x in
        set_lap v seq;
        seq)
      l.args
  in
  x.bytes <- x.bytes + (lap_params * Array.length seqs);
  let windows =
    Array.mapi (fun i _ -> view x.out (window * (from + i)) window) seqs
  in
  { point = Rig.submit l.sub ~buffers:windows ~args:l.args; from; seqs }

(* Fails with [msg] unless each launch of [l] stored its seq in every
   group's word: else at most 8 of the words that differ. *)
let check_laps x msg l =
  Rig.Point.wait l.point;
  let got =
    get (view x.out (window * l.from) (window * Array.length l.seqs))
  in
  let wrong w =
    let seq = l.seqs.(w / lap_groups) in
    if u32 got w = seq then None
    else
      Some (strf "seq %d, group %d: 0x%x" seq (w mod lap_groups) (u32 got w))
  in
  let words = List.init (String.length got / 4) Fun.id in
  let wrong = List.filter_map wrong words in
  equal (list string) ~msg [] (List.filteri (fun i _ -> i < 8) wrong)

(* [k] submissions of one launch of [lap8], each submitted once the one
   before it is reached: where the L2 fills whole lines ([l2_line]), its
   dispatch read the line that the next one's arguments share with its own,
   before the host wrote them. *)
let adjacent x k =
  let b = x.small.args.(0).Sub.params in
  let addresses = Array.make k 0 and wrong = ref [] in
  for j = 0 to k - 1 do
    pass x x.small.args;
    let seq = next_seq x in
    Bytes.set_int32_le b 8 (Int32.of_int seq);
    for i = 0 to lap8_words - 1 do
      Bytes.set_int32_le b (12 + (4 * i)) (Int32.of_int ((seq lsl 12) lor i))
    done;
    x.bytes <- x.bytes + lap8_params;
    Rig.Point.wait
      (Rig.submit x.small.sub ~buffers:[| x.smalls |] ~args:x.small.args);
    let got = get x.smalls in
    if u32 got 0 <> seq then
      wrong := strf "seq %d: 0x%x" seq (u32 got 0) :: !wrong;
    addresses.(j) <- u32 got 1
  done;
  for j = 1 to k - 1 do
    if addresses.(j - 1) / l2_line = addresses.(j) / l2_line then
      x.shared_span <- true
  done;
  equal (list string)
    ~msg:(strf "%d submissions of a launch of 44 bytes" k)
    [] (List.rev !wrong)

(* A fill of [x.fills] whose first [head] and last [tail] bytes lie outside
   whole words, alone on the copy engine, then a launch: its submission's
   first dispatch follows a value the copy queue released. *)
let filled x ~head ~words ~tail ~byte =
  let first = 8 + ((4 - head) land 3) and length = head + (4 * words) + tail in
  let fill = view x.fills first length in
  ignore (Rig.Buffer.submit_fill fill byte : Rig.Point.t);
  Bytes.fill x.filled first length byte;
  x.copy_released <- true;
  check_laps x "a launch after a fill" (submit_laps x x.wides.(0));
  equal (option int) ~msg:"the first byte of the fills that differs" None
    (differs (Bytes.to_string x.filled) (get x.fills))

(* A copy the copy kernel runs, into [x.target], which a fill cleared, from
   an offset of [x.source] other than the copies' before it: its dispatch
   follows a value the copy queue released. A submission of a copy on SDMA
   places no word on the compute ring, so words the copy's submit placed
   there are the copy kernel's dispatch. *)
let kernel_copy x =
  let at = 16 * (x.copies land 255) in
  x.copies <- x.copies + 1;
  ignore (Rig.Buffer.submit_fill x.target '\000' : Rig.Point.t);
  let src = view x.source at kernel_copy_bytes in
  let placed () = fst (A.ring x.dev.g "COMPUTE:0") in
  let before = placed () in
  Rig.Point.wait
    (S.submit x.dev [| Sub.(copy ~src:(Buffer src) ~dst:(Buffer x.target)) |]);
  if placed () > before then x.kernel_copied <- true;
  equal (option int) ~msg:"the first byte of the kernel's copy that differs"
    None
    (differs (String.sub x.counting at kernel_copy_bytes) (get x.target))

let run_step x = function
  | Wide n ->
      check_laps x
        (strf "a submission of %d launches" n)
        (submit_laps x x.wides.(n - 1))
  | Joined ->
      x.slot_waited <- true;
      check_laps x "two launches after a copy into the first's output"
        (submit_laps x x.joined)
  | Filled { head; words; tail; byte } -> filled x ~head ~words ~tail ~byte
  | Kernel_copy -> kernel_copy x
  | Adjacent k -> adjacent x k

(* Runs [schedule]'s rounds in turn, its first again after its last, until
   the launches took [target] bytes of parameters. *)
let lap_until x target schedule =
  let rounds = Array.of_list schedule and i = ref 0 in
  while x.bytes < target do
    List.iter (run_step x) rounds.(!i mod Array.length rounds);
    incr i
  done

(* Four submissions of one launch. Where the GPU's queue waits on a word of the
   host, the first reads host memory a gate writes, and the gate opens once all
   four are submitted, so that each writes its arguments while the values before
   it are unreached. Only there is that case covered. *)
let lap_prefix x =
  let f = A.facts x.dev.g in
  let one = x.wides.(0) in
  if not (f.waits && f.maps_host) then
    for from = 0 to 3 do
      check_laps x "a submission of one launch" (submit_laps ~from x one)
    done
  else begin
    let gate, gp = Rig_support.Polled.open_ "amd:lap-gate" in
    Fun.protect ~finally:(fun () -> Rig.close gate) @@ fun () ->
    let h = Rig_support.shared () in
    let written = Rig_support.fixing gate [ (h, Rig.Read_write) ] in
    ignore (Rig.submit written ~buffers:[||] ~args:[||] : Rig.Point.t);
    let behind = x.behind (Option.get (Rig.Buffer.borrow x.dev.d h)) in
    let first = submit_laps x behind in
    let rest = List.map (fun from -> submit_laps ~from x one) [ 1; 2; 3 ] in
    cover "submits while the values before them are unreached"
      (not (Rig.Point.reached first.point));
    ignore (Rig_support.Polled.run gp : int);
    List.iter (check_laps x "a submission behind a gate") (first :: rest)
  end

let lap_law schedule =
  let was =
    A.set_first_sizes ~compute:default_ring_bytes ~copy:default_ring_bytes
      ~segment:segment_bytes
  in
  let t =
    Fun.protect
      ~finally:(fun () ->
        let compute, copy, segment = was in
        ignore (A.set_first_sizes ~compute ~copy ~segment : int * int * int))
      S.open_
  in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  gfx1201_only t;
  equal int ~msg:"the first segment" segment_bytes (A.segment t.g);
  let x = lapper t in
  lap_prefix x;
  lap_until x (8 * segment_bytes) schedule;
  let first_held = A.segment t.g = segment_bytes in
  check_laps x "four launches, past half the segment" (submit_laps x x.four);
  let grown = A.segment t.g in
  x.bytes <- 0;
  lap_until x (2 * grown) schedule;
  cover "the launches lapped the first segment 8 times" first_held;
  cover "the segment grew" (grown > segment_bytes);
  cover "the launches lapped the grown segment twice"
    (grown > segment_bytes && A.segment t.g = grown);
  cover "a first dispatch after a copy of its submission" x.slot_waited;
  cover "a first dispatch after the copy queue's release" x.copy_released;
  cover "a copy by the copy kernel, on the compute ring" x.kernel_copied;
  cover "values an earlier submit passed" x.kept;
  cover "consecutive values' arguments within one aligned 256 B span"
    x.shared_span

let launching =
  group "launching"
    [
      test "launch arguments survive segment reuse with work in flight"
        launch_segments_hw;
      test "a launch of a kernel that takes scratch computes" scratch_launch;
      test "an AQL compute ring grows, its scratch kept" aql_growth;
      test "a retire gives back the scratch a larger one replaced"
        replaced_scratch;
      cases "a submission of launches of 8 KiB of arguments each runs whole"
        ~id:string_of_int [ 1; 128; 300; 1000 ] wide_launches;
      stateful ~count:18 ~steps:8 ~domains:2
        "submissions from two domains run whole while the segment and rings \
         grow"
        growth_commands;
      cases "a launch's dynamic LDS follows the kernel's own" ~id:string_of_int
        [ 64; 4096; 16320 ] (fun n -> lds_launch n ());
      prop ~count:2
        "every group of every launch reads the arguments its submit wrote"
        lap_schedule lap_law;
    ]

(* rig finds the record the device's facts declare, and none on the host. *)
let declared () =
  S.with_ @@ fun t ->
  (match Rig.capability t.d Abi.key with
  | Some c -> equal bool ~msg:"the record" true (c == A.capability t.g)
  | None -> fail "no record under the key");
  is_none ~msg:"the host" (Rig.capability Rig.host Abi.key)

(* Through amdgpu, a device's last-level cache is the L2 and the MALL behind
   it, as the kernel driver states them: KFD's caches of level 2 and 3. KFD
   lists a cache once for each group of compute units that shares it. A kernel
   that states no L2 to amdgpu's query may still list one in KFD, from a table
   of its own: rig then states none, as rig_amd.mli says. *)
let kfd_caches () =
  if S.driverless () then skip ~reason:"amdgpu does not hold the GPU" ();
  S.with_ @@ fun t ->
  let bus = require_some ~msg:"the device's bus" (Rig.bus t.d) in
  let caches =
    match S.caches bus with
    | Some cs -> cs
    | None -> skip ~reason:"KFD lists no node of the GPU" ()
  in
  let level l =
    let at_l (l', n) = if l' = l then Some n else None in
    match List.sort_uniq compare (List.filter_map at_l caches) with
    | [] -> 0
    | [ n ] -> n
    | ns ->
        failf "caches of level %d of several sizes: %s" l
          (String.concat ", " (List.map string_of_int ns))
  in
  match Rig.cache_bytes t.d with
  | None -> skip ~reason:"amdgpu states no L2 of the GPU" ()
  | Some n ->
      equal int ~msg:"the L2's and the MALL's bytes" (level 2 + level 3) n

(* [locate] names a region by its GPU address, its handle too, and the host
   addresses every region but Device memory. *)
let locates () =
  S.with_ @@ fun { g; _ } ->
  let regions =
    List.filter_map
      (fun (name, kind, hosted) ->
        Option.map (fun r -> (name, r, hosted)) (A.alloc g kind 4096))
      [
        ("Device", Device, false);
        ("Pinned", Pinned, true);
        ("Mapped", Mapped, true);
      ]
  in
  List.iter
    (fun (name, r, hosted) ->
      let l = A.locate r in
      equal bool ~msg:(name ^ ": host") hosted (Option.is_some l.host);
      equal (option nativeint) ~msg:(name ^ ": handle")
        (Option.map Nativeint.of_int l.address)
        (Some l.handle);
      A.free g r)
    regions

(* [map_host] maps host pages for writing: it refuses read-only pages and, on
   amdgpu, pages of which some but not all lie within a mapping of the GPU. *)
let map_host_refusals () =
  S.with_ @@ fun { g; _ } ->
  let n = 4096 in
  if not (A.facts g).maps_host then
    skip ~reason:"the device maps no host memory" ();
  let read_only = H.pages ~read_only:true n in
  equal string ~msg:"read-only pages" "Never"
    (Rig_gpu_support.refusal (A.map_host g read_only n));
  H.free_pages read_only n;
  if not (S.driverless ()) then begin
    let pages = H.pages (2 * n) in
    let m = Option.get (maps (A.map_host g pages n)) in
    is_none ~msg:"pages partly within a mapping"
      (maps (A.map_host g pages (2 * n)));
    A.free g m;
    H.free_pages pages (2 * n)
  end

(* The hooks that read a device's rings refuse once it stopped, whose stop
   freed them. *)
let hooks_after_close () =
  let t = S.open_ () in
  S.close t;
  raises (Invalid_argument "Rig_amd.ring: the device stopped") (fun () ->
      A.ring t.g "COMPUTE:0");
  raises (Invalid_argument "Rig_amd.renumber: the device stopped") (fun () ->
      A.renumber t.g (1 lsl 32))

let work =
  group "work"
    [
      test "locate names a region by its GPU address" locates;
      test "map_host refuses pages it cannot map for writing" map_host_refusals;
      test "the ring hooks refuse once the device closed" hooks_after_close;
      test "an opened GPU's facts are its capability's" (fun () ->
          S.with_ @@ fun t ->
          let c = A.capability t.g in
          let f = A.facts t.g in
          let runs =
            List.map (function
              | Rig_edge.Words -> "words"
              | C_call -> "C call"
              | Copy -> "copy"
              | Launch -> "launch")
          in
          equal string ~msg:"arch" (Gpu.processor c.gpu) f.arch;
          greater int ~msg:"budget" ~than:0 f.budget;
          equal
            (list (pair string (list string)))
            ~msg:"queues"
            [
              ("COMPUTE:0", [ "words"; "launch" ]);
              ("COPY:0", [ "words"; "copy" ]);
            ]
            (List.map
               (fun (q : Rig_edge.queue) -> (q.name, runs q.runs))
               f.queues);
          equal (option int) ~msg:"the copy engine" (Some 1) f.copy_engine;
          equal bool ~msg:"completion is the word" true (f.completion = Store);
          equal bool ~msg:"may block" false f.may_block;
          equal bool ~msg:"host addresses" false f.host_addresses;
          equal int ~msg:"alignment" 4096 f.alignment;
          equal (option int) ~msg:"hang bound" None f.hang_ms;
          greater int ~msg:"clock" ~than:0 c.clock_hz;
          equal int ~msg:"shader engines"
            (c.gpu.shader_engines * c.gpu.xccs)
            (Array.length c.wgps);
          equal bool ~msg:"AQL" (c.gpu.xccs > 1)
            (match c.compute with Aql _ -> true | Pm4 -> false));
      test "rig finds its record" declared;
      test "amdgpu states the L2 and the MALL that KFD lists" kfd_caches;
      test "an allocation past the GPU's memory is None" (fun () ->
          S.with_ @@ fun t ->
          equal bool ~msg:"none" true
            (Option.is_none (A.alloc t.g Device (2 * (A.facts t.g).budget))));
    ]

(* Memory *)

(* The device the property tests share, closed when the run ends. *)
let shared = fixture ~teardown:S.close S.open_

(* Copies of the copy engine's largest packet and its neighbours: the bytes
   before each copy's end arrive, those after stay as they were. Two windows are
   read: the start, and the packet's end. *)
let around_the_packet () =
  let t = shared () in
  let max = Abi.Sdma.max_copy (A.capability t.g).gpu in
  let w = 4096 in
  let n = max + (w / 2) in
  let src = buffer ~memory:Pinned t n and dst = buffer t n in
  let zeros = buffer ~memory:Pinned t w and back = buffer ~memory:Pinned t w in
  put zeros (String.make w '\000');
  let windows = [ 0; max - (w / 2) ] in
  List.iteri (fun i o -> put (view src o w) (pattern w (i + 1))) windows;
  List.iter
    (fun k ->
      run t
        (Array.of_list
           (List.map (fun o -> copy ~dst:(view dst o w) zeros) windows));
      run t [| copy ~dst:(view dst 0 k) (view src 0 k) |];
      List.iteri
        (fun i o ->
          run t [| copy ~dst:back (view dst o w) |];
          let arrived = Int.max 0 (Int.min w (k - o)) in
          let expected =
            String.sub (pattern w (i + 1)) 0 arrived
            ^ String.make (w - arrived) '\000'
          in
          equal string ~msg:(strf "%d bytes, at %d" k o) expected (get back))
        windows)
    [ max - 1; max; max + 1 ]

let memory =
  group "memory"
    [
      test "copies around the copy engine's packet size are the identity"
        around_the_packet;
    ]

(* Another function's DMA

   The GPU's own function stands for the other one, as every machine has it.
   The bus carries a function's requests to its own BAR, which a process
   that cannot read the function's ACS controls cannot tell: such an export
   of GPU memory is refused, and the test skips. Through amdgpu the device
   exports a dma-buf, which amdgpu maps for the host whatever its memory:
   KFD sets no AMDGPU_GEM_CREATE_NO_CPU_ACCESS (amdgpu_amdkfd_gpuvm.c), which
   alone makes amdgpu_gem_object_mmap refuse. A host read of VRAM outside
   the BAR moves the object into it first, so on a GPU whose BAR is smaller
   than its memory the read checks the bytes after a move. Over PCI it
   gives bus ranges and keeps the GPU taken until its process exits, so a
   child of the suite makes that export, and the GPU opens again once the
   child is gone. *)

module B = Rig.Buffer
module Dmabuf = Rig_gpu_support.Dmabuf

let dma_child = "--dma-over-pci"
let dma_sizes = [ 1; 4095; 4096; 4097; 1 lsl 22 ]
let small_bar = "memory BAR is smaller than its memory"

(* An [fn] that is no bus address, or no function of the machine, is refused
   naming it. *)
let refuses_strangers d =
  List.iter
    (fun fn ->
      match B.dma (B.create d 64) ~fn with
      | Ok _ -> failf "%s reaches the memory" fn
      | Error why -> contains ~msg:fn ~sub:fn why)
    [ "41:00.0"; "ffff:ff:1f.7" ]

let gpu_bus d =
  let fn = require_some ~msg:"the device's bus" (Rig.bus d) in
  equal ~msg:"GPU 0's function" (option string)
    (List.nth_opt (require_ok (Rig_amd_amdgpu.buses ())) 0)
    (Some fn);
  fn

let exported d fn ~memory n =
  let b = B.create ~memory d n in
  B.fill b 'y';
  match B.dma b ~fn with
  | Error why when memory <> Pinned && String.includes ~affix:"ACS controls" why
    ->
      skip ~reason:why ()
  | Error why -> failf "%d bytes: %s" n why
  | Ok (Bus _) -> fail "the amdgpu path gives a dma-buf"
  | Ok (Dmabuf { fd; offset }) -> (
      Fun.protect ~finally:(fun () -> Dmabuf.close fd) @@ fun () ->
      equal ~msg:"close-on-exec" bool true (Dmabuf.cloexec fd);
      equal ~msg:"the region's offset" int 0 offset;
      (match Dmabuf.size fd with
      | Some bytes -> at_least ~msg:"its bytes" int ~than:n bytes
      | None -> fail "the descriptor is no dma-buf");
      match Dmabuf.read fd ~at:offset n with
      | Some s -> equal ~msg:"its bytes, mapped" string (String.make n 'y') s
      | None -> fail "amdgpu maps no dma-buf of this memory")

(* Pinned memory first: only an export of the GPU's memory, Device or Mapped
   where the device makes it, checks the route, which a process without
   CAP_SYS_ADMIN may not tell. *)
let exports_dmabuf () =
  S.with_ @@ fun { d; _ } ->
  let fn = gpu_bus d in
  exported d fn ~memory:Pinned 4097;
  refuses_strangers d;
  List.iter (exported d fn ~memory:Device) dma_sizes;
  if Rig.offers d Mapped then exported d fn ~memory:Mapped 4097

(* In the child: the bytes at the ranges are the buffer's, through BAR 0, the
   memory BAR, and a reopen of the GPU in the process is refused. The export is
   refused, and the test skips, where the memory BAR is smaller than the GPU's
   memory, as on a host that caps the BAR. *)
let exports_bus () =
  let t = S.open_ () in
  let fn = gpu_bus t.d in
  let n = 1 lsl 16 in
  let b = B.create t.d n in
  B.fill b 'x';
  (match B.dma b ~fn with
  | Error why when String.includes ~affix:small_bar why ->
      S.close t;
      Rig_support.skipped why
  | Error why -> failf "refused: %s" why
  | Ok (Dmabuf _) -> fail "the path over PCI gives bus ranges"
  | Ok (Bus runs) ->
      satisfies ~msg:"the ranges" ~claim:"pages that hold the buffer"
        (list (pair int int))
        (fun runs ->
          List.for_all (fun (a, k) -> a mod 4096 = 0 && k mod 4096 = 0) runs
          && List.fold_left (fun s (_, k) -> s + k) 0 runs >= n)
        runs;
      equal ~msg:"the bytes through the BAR" string (String.make n 'x')
        (Rig_gpu_support.bar_bytes fn ~bar:0 runs n));
  refuses_strangers t.d;
  S.close t;
  match Rig.open_ (S.gpu ()) with
  | Ok d ->
      Rig.close d;
      fail "the GPU opened again in the process"
  | Error why -> contains ~sub:"given to another PCI function" why

let exports () =
  if S.driverless () then begin
    print_string (Rig_support.child_output [ dma_child ]);
    S.with_ ignore
  end
  else exports_dmabuf ()

let dma =
  group "another function's DMA"
    [
      test
        "dma exports a dma-buf through amdgpu, or bus ranges over PCI that \
         keep the GPU until the process exits"
        exports;
    ]

let spin t p flag n =
  kernel t p "spin" ~groups:1
    ~fixed:[ (flag, Rig.Read_write) ]
    (fun addr -> le64 (addr flag) ^ le64 n)

(* Code placed where other code ran runs as placed: each image is unloaded once
   unreachable and its work done, and the next load reuses the memory. *)
let stale_code () =
  S.with_ @@ fun t ->
  let out = buffer ~memory:Pinned t (4 * 64) in
  let load of_ =
    let p = image ~of_ t in
    run t
      [|
        kernel ~of_ t p "double_index" ~groups:1
          ~fixed:[ (out, Rig.Read_write) ]
          (fun addr -> le64 (addr out));
      |];
    let fn = Option.get (Rig.Image.resolve p "double_index") in
    let at = Rig.Image.entry fn in
    (at, get out)
  in
  let first, doubled_out = load kernels in
  equal string ~msg:"the first object's" (doubled 64) doubled_out;
  Gc.full_major ();
  let second, tripled_out = load other in
  equal string ~msg:"the second object's" (multiples 3 64) tripled_out;
  let base f m =
    m
    - (Option.get (Abi.Code_object.kernel (Lazy.force f).co "double_index"))
        .descriptor
  in
  (* The case an instruction cache could serve stale: the system's addresses for
     the second object are the first's. *)
  if base kernels first <> base other second then
    skip ~reason:"the second object got other addresses" ()

(* A worker domain's sleep on the word is held after it read the word and
   before the path's sleep ([Rig_amd.hold_sleeps]). Meanwhile the test's
   domain submits work, reads the word until the work's release wrote it, and
   sleeps on the new word, which takes the release's interrupt. The held sleep
   then waits: the word differs from its [seen], so it returns well before its
   bound (Rig_edge's [sleep]). *)
let held_sleep () =
  if (not (S.driverless ())) && not (Rig_amd_amdgpu.event_age ()) then
    skip ~reason:"KFD before 1.14 keeps no event age (rig_amd_amdgpu.mli)" ();
  S.with_ @@ fun t ->
  let seen = S.signaled t.g in
  let sleeper = Atomic.make None in
  let held = Atomic.make false and go = Atomic.make false in
  A.hold_sleeps (fun () ->
      if Atomic.get sleeper = Some (Domain.self ()) then begin
        Atomic.set sleeper None;
        Atomic.set held true;
        while not (Atomic.get go) do
          Domain.cpu_relax ()
        done
      end);
  Fun.protect ~finally:(fun () ->
      A.hold_sleeps ignore;
      Atomic.set go true)
  @@ fun () ->
  let worker =
    Domain.spawn (fun () ->
        Atomic.set sleeper (Some (Domain.self ()));
        let t0 = Rig_clock.now () in
        A.sleep t.g ~seen ~still_ms:5_000;
        (Rig_clock.now () - t0) / 1_000_000)
  in
  while not (Atomic.get held) do
    Domain.cpu_relax ()
  done;
  let v = Rig.Point.value (S.submit_work t [ nop_words t 16 ]) in
  while S.signaled t.g < v do
    Domain.cpu_relax ()
  done;
  A.sleep t.g ~seen:v ~still_ms:1_000;
  Atomic.set go true;
  less int ~msg:"ms the held sleep slept" ~than:1_000 (Domain.join worker)

let code =
  group "kernels"
    [
      test "a kernel loaded from its image computes" (fun () ->
          S.with_ @@ fun t ->
          let p = image t in
          let out = buffer ~memory:Pinned t (4 * 256) in
          run t
            [|
              kernel t p "double_index" ~groups:4
                ~fixed:[ (out, Rig.Read_write) ]
                (fun addr -> le64 (addr out));
            |];
          equal string ~msg:"out" (doubled 256) (get out));
      test "code placed where other code ran runs as placed" stale_code;
      test "Words places its packets" (fun () ->
          S.with_ @@ fun t ->
          let word = buffer ~memory:Pinned t 8 in
          put word (le64 0);
          let encode addr = words (Pm4.write_data (Memory addr) 0xc0ffee) in
          let work =
            encoded_words
              ~units:(Array.length (encode 0))
              ~fixed:[ (word, Rig.Read_write) ]
              (fun s -> encode (Sub.address s word))
          in
          run t [| work |];
          equal string ~msg:"word" (le64 0xc0ffee) (get word));
      test "a release wakes a sleeper well before its bound" (fun () ->
          (* A few milliseconds of work, slept on with a bound of seconds: the
             release's interrupt, not the bound, ends the sleep. *)
          S.with_ @@ fun t ->
          let p = image t in
          let flag = buffer ~memory:Pinned t 8 in
          put flag (le64 0);
          let v = Rig.Point.value (S.submit_work t [ spin t p flag 2_000 ]) in
          let t0 = Rig_clock.now () in
          while S.signaled t.g < v do
            A.sleep t.g ~seen:(S.signaled t.g) ~still_ms:5_000
          done;
          less int ~msg:"ms asleep" ~than:1_000
            ((Rig_clock.now () - t0) / 1_000_000));
      test
        "a release wakes a sleep that waits once another domain's sleep read \
         its interrupt"
        held_sleep;
      test "closing completes submitted work" (fun () ->
          (* Close waits for the kernel. Its mapped output remains readable. *)
          S.with_ @@ fun t ->
          let p = image t in
          let flag = buffer ~memory:Pinned t 8 in
          H.set64 (H.at flag) 0;
          let v = Rig.Point.value (S.submit_work t [ spin t p flag 2_000 ]) in
          S.close t;
          equal int ~msg:"the word" v (Rig.signaled t.d);
          equal int ~msg:"the kernel's flag" 1 (H.get64 (H.at flag));
          equal (option string) ~msg:"the device ended" (Some "closed")
            (Rig.lost t.d));
    ]

(* Work in order on one queue

   Parts on one queue run in array order: a compute part after another sees its
   writes, whatever the sizes and whether a copy part sits between them. *)

(* The shared device's image of fixtures/work.cl, loaded once. *)
let work_image = lazy (image ~of_:work_code (shared ()))

module Chain = struct
  (* A submission of [incs] compute parts, each adding 1 to the words its
     predecessor wrote, with a copy part between two of them where [via] says,
     after a submission released on COMPUTE:0 or on COPY:0. *)
  type t = { words : int; incs : bool list; after_copy : bool }

  let pp ppf c =
    Format.fprintf ppf "{%d words; %s; after a %s release}" c.words
      (String.concat ", "
         (List.map
            (fun via -> if via then "words then copy" else "words")
            c.incs))
      (if c.after_copy then "COPY:0" else "COMPUTE:0")

  let most = 1 lsl 20
  let buffers = 8

  (* Parts back to back and a copy part between two; a value released before
     on each queue; a part of 2^20 words, which keeps every compute unit busy,
     and one of 1000, whose last group is partly empty. *)
  let examples =
    [
      { words = most; incs = [ false; true; false ]; after_copy = false };
      { words = 1000; incs = [ true; false; true; false ]; after_copy = true };
    ]

  type sys = {
    input : Rig.Buffer.t;
    garbage : Rig.Buffer.t;
    out : Rig.Buffer.t;
    bufs : Rig.Buffer.t array;
  }

  let sys =
    lazy
      (let t = shared () in
       let pinned () = buffer ~memory:Pinned t (4 * most) in
       let input = pinned () and garbage = pinned () and out = pinned () in
       put input
         (le32s (List.init most (fun i -> i * 2654435761 land 0xffff_ffff)));
       put garbage (String.make (4 * most) '\xee');
       {
         input;
         garbage;
         out;
         bufs = Array.init buffers (fun _ -> buffer t (4 * most));
       })

  let law c =
    let t = shared () in
    let s = Lazy.force sys in
    let n = c.words and bytes = 4 * c.words in
    let part b = view b 0 bytes in
    let k = List.length c.incs in
    (* Garbage in every buffer, then the input in the first. *)
    run t
      (Array.map
         (fun b -> copy ~dst:(part b) (part s.garbage))
         (Array.append s.bufs [| s.out |]));
    run t [| copy ~dst:(part s.bufs.(0)) (part s.input) |];
    if c.after_copy then
      run t [| copy ~dst:(view s.out 0 4) (view s.garbage 0 4) |]
    else
      run t
        [|
          Rig_gpu_support.work (S.words_part [| pm4_nop |]);
        |];
    let parts = ref [] in
    let add p =
      parts := p :: !parts;
      List.length !parts - 1
    in
    let src = ref s.bufs.(0) and next = ref 1 and copied = ref None in
    List.iteri
      (fun i via ->
        let out = s.bufs.(!next) in
        incr next;
        let src_buffer = !src in
        let p =
          kernel ~of_:work_code t (Lazy.force work_image) "inc"
            ~groups:((n + 63) / 64)
            ~fixed:[ (out, Rig.Read_write); (src_buffer, Rig.Read) ]
            (fun addr -> le64 (addr out) ^ le64 (addr src_buffer) ^ le32s [ n ])
        in
        ignore (add p);
        copied := None;
        src := out;
        if via && i < k - 1 then begin
          let mid = s.bufs.(!next) in
          incr next;
          copied := Some (add (copy ~dst:(part mid) (part out)));
          src := mid
        end)
      c.incs;
    ignore (add (copy ~dst:(part s.out) (part !src)));
    run t (Array.of_list (List.rev !parts));
    let input = get (part s.input) in
    let expected = Bytes.create bytes in
    for i = 0 to n - 1 do
      Bytes.set_int32_le expected (4 * i)
        (Int32.add (String.get_int32_le input (4 * i)) (Int32.of_int k))
    done;
    equal string ~msg:"the last part's words" (Bytes.to_string expected)
      (get (part s.out))
end

let queue_order =
  group "in order"
    [
      cases
        "compute parts run in array order, each reading its predecessor's \
         writes"
        ~id:(Format.asprintf "%a" Chain.pp)
        Chain.examples Chain.law;
    ]

(* Through the C entries *)

(* A device's values, numbered on from its word's as the test hands them to its
   C entries. *)
type run = { g : A.t; mutable v : int }

let device g = { g; v = S.signaled g }

let go r ps =
  r.v <- r.v + 1;
  equal answer ~msg:"submit" `Ok (submit r.g ~v:r.v ps);
  S.reached r.g r.v

(* Rings wrap

   Submissions wrap each ring three times, landing a submission exactly at the
   end, one word short of it or one word past it, each after submissions of
   every shape. Each is chosen from where its ring stands ([A.ring]), and every
   value completes in order and writes what it should. *)

module Wrap = struct
  let slots = 4096

  type shape =
    | Pad of bool * int (* 2^i NOPs on COMPUTE:0 (true) or COPY:0 *)
    | Nops of int (* COMPUTE:0: NOP words, then the value's write *)
    | Zeros of int (* COPY:0: zero words, then the value's copy *)
    | Both of int * int (* Nops and Zeros in one submission *)

  type target = Compute | Copy
  type fit = Exact | Short | Over

  (* Each ring's three landings, the rings in turn, each after submissions. *)
  let goals =
    [
      (Compute, Exact, [ Nops 7; Zeros 4096 ]);
      (Copy, Short, [ Pad (true, 20); Both (13, 3) ]);
      (Compute, Over, [ Zeros 1; Nops (1 lsl 16) ]);
      (Copy, Exact, [ Pad (false, 10); Nops 0; Both (0, 0) ]);
      (Compute, Short, [ Pad (false, 0); Zeros 0 ]);
      (Copy, Over, [ Nops 4096; Zeros (1 lsl 16); Pad (true, 0) ]);
    ]

  (* The memory shapes write: a slot per value for compute's writes, and the
     slots copies move. *)
  type sink = { res : A.region; src : A.region; dst : A.region }

  let sink g =
    let res = Option.get (A.alloc g Pinned (4 * slots)) in
    let src = Option.get (A.alloc g Pinned (8 * slots)) in
    let dst = Option.get (A.alloc g Pinned (8 * slots)) in
    H.write (host res) (String.make (4 * slots) '\000');
    H.write (host src)
      (String.concat "" (List.init slots (fun i -> le64 (i + 1))));
    H.write (host dst) (String.make (8 * slots) '\000');
    { res; src; dst }

  let write k v =
    words (Pm4.write_data (Memory (address k.res + (4 * (v mod slots)))) v)

  (* [shape]'s parts as value [v]. *)
  let parts k v shape =
    let compute n =
      E.words ~queue:"COMPUTE:0"
        (Array.append (Array.make n pm4_nop) (write k v))
    in
    let copy n =
      let o = 8 * (v mod slots) in
      (if n = 0 then [] else [ E.words ~queue:"COPY:0" (Array.make n 0) ])
      @ [ E.copy ~dst:(address k.dst + o) ~src:(address k.src + o) 8 ]
    in
    match shape with
    | Pad (c, i) -> [| pad ~compute:c i |]
    | Nops n -> [| compute n |]
    | Zeros n -> Array.of_list (copy n)
    | Both (n, z) -> Array.of_list (compute n :: copy z)

  (* Submits each shape as the next value from [first], once its parts fit: the
     word never moves back. *)
  let submitter g k ~first =
    let v = ref (first - 1) and seen = ref 0 in
    let rec room ps =
      match E.room g ps with
      | `Fits -> ()
      | `Never -> fail "Never"
      | `Grow -> fail "Grow"
      | `Later ->
          S.reached g (S.signaled g + 1);
          room ps
    in
    fun shape ->
      incr v;
      let ps = parts k !v shape in
      room ps;
      equal answer ~msg:"submit" `Ok (submit g ~v:!v ps);
      let w = S.signaled g in
      at_least int ~msg:"the word" ~than:!seen w;
      seen := w

  (* Once the word reaches the last of [shapes], the values from [first], the
     slots hold what the last value that wrote each wrote. *)
  let check g k ~first shapes =
    S.reached g (first + List.length shapes - 1);
    let res = Bytes.make (4 * slots) '\000'
    and dst = Bytes.make (8 * slots) '\000' in
    List.iteri
      (fun i shape ->
        let v = first + i in
        let o = v mod slots in
        let compute () = Bytes.set_int32_le res (4 * o) (Int32.of_int v) in
        let copy () = Bytes.set_int64_le dst (8 * o) (Int64.of_int (o + 1)) in
        match shape with
        | Pad _ -> ()
        | Nops _ -> compute ()
        | Zeros _ -> copy ()
        | Both _ ->
            compute ();
            copy ())
      shapes;
    equal string ~msg:"the compute writes" (Bytes.to_string res)
      (H.read (host k.res) (4 * slots));
    equal string ~msg:"the copies" (Bytes.to_string dst)
      (H.read (host k.dst) (8 * slots))

  (* Runs [shapes] as the values from [first] of [g]. *)
  let run g ~first shapes =
    let k = sink g in
    List.iter (submitter g k ~first) shapes;
    check g k ~first shapes

  (* Runs shapes that reach [goals] on a fresh device, each chosen from where
     its ring stands. *)
  let law () =
    S.with_ @@ fun { g; _ } ->
    let k = sink g in
    let first = S.signaled g + 1 in
    let submit = submitter g k ~first in
    let shapes = ref [] in
    let go shape =
      submit shape;
      shapes := shape :: !shapes
    in
    let shift = function Exact -> 0 | Short -> -1 | Over -> 1 in
    (* [mk n] places [n >= least] words of its own and [o] more, measured on a
       second one so that its queue released the value before it. Pads of NOPs
       approach the end, each leaving more room than its own release takes. *)
    let land_ring q ~compute:c mk ~least f =
      let at () = fst (A.ring g q) and size = snd (A.ring g q) in
      go (mk 64);
      let p = at () in
      go (mk 64);
      let o = at () - p - 64 in
      let rec landing () =
        let p = at () in
        let stop = (((p / size) + 1) * size) + shift f in
        let n = stop - p - o in
        if n > 4096 then (
          go (Pad (c, log2 (n - 256)));
          landing ())
        else if n < least then (
          go (Pad (c, 20));
          landing ())
        else begin
          go (mk n);
          (* SDMA packets never wrap: past the end, the last one goes after
             it. *)
          if not (q = "COPY:0" && f = Over) then
            equal int ~msg:(strf "where the %s landing ends" q) stop (at ())
        end
      in
      landing ()
    in
    let wd = Array.length (write k 0) in
    List.iter
      (fun (t, f, mix) ->
        List.iter go mix;
        match t with
        | Compute ->
            land_ring "COMPUTE:0" ~compute:true
              (fun n -> Nops (n - wd))
              ~least:wd f
        | Copy ->
            land_ring "COPY:0" ~compute:false (fun n -> Zeros n) ~least:1 f)
      goals;
    let thrice q =
      let placed, size = A.ring g q in
      greater int ~msg:(q ^ ": the words placed on its ring") ~than:(2 * size)
        placed
    in
    thrice "COMPUTE:0";
    thrice "COPY:0";
    check g k ~first (List.rev !shapes)

  (* Values from 2^32 - [k], where a value's release goes on the queue of its
     submission's last part and slot words compare 32 bits: the edge's own
     numbering, which rig's values reach only after 2^32 submits. The value at
     2^32 is the shape at [k], which ends on each queue in one case. *)
  let carried =
    [
      ( "COMPUTE:0",
        (2, [ Both (13, 3); Zeros 0; Nops 0; Both (0, 0); Zeros 0 ]) );
      ("COPY:0", (1, [ Nops 0; Both (13, 3); Nops 0; Zeros 0 ]));
    ]

  let across_carry (k, shapes) =
    S.with_ @@ fun { g; _ } ->
    (* The first carry the word can still reach k values ahead of. *)
    let carry = (((S.signaled g + k) lsr 32) + 1) lsl 32 in
    let first = carry - k in
    A.renumber g first;
    run g ~first shapes
end

(* Waits on words

   Where the compute queue compares 64-bit words ([waits_on]), a submission
   holds its work until each word it waits on, as unsigned 64 bits, reaches its
   value; a 32-bit compare would pass a word whose low half alone is above. The
   words here are the host's, in memory the device maps. *)

(* A wait for [t] at or past 2^32 and the word's first value [w0] below it: a
   wait for 2^32, whose low half is 0, and a word at 2^32 - 1, whose low half
   is above the wait's. *)
let crossing = [ ((1 lsl 32) - 2, 1 lsl 32); ((1 lsl 32) - 1, (1 lsl 32) + 1) ]

let crossing_name (w0, t) =
  strf "word 2^32%+d, wait for 2^32%+d" (w0 - (1 lsl 32)) (t - (1 lsl 32))

let held (w0, t) =
  S.with_ @@ fun { g; _ } ->
  waits_on g;
  let base = S.signaled g in
  let word = Option.get (A.alloc g Pinned 8) in
  let src = Option.get (A.alloc g Pinned 64)
  and dst = Option.get (A.alloc g Pinned 64) in
  let zeros = String.make 64 '\000' in
  H.write (host src) (String.make 64 'w');
  H.write (host dst) zeros;
  H.write (host word) (le64 w0);
  let below =
    List.sort_uniq compare
      (List.filter
         (fun x -> x >= w0)
         ((t - 1) :: (((t lsr 32) lsl 32) - 1) :: [ w0 ]))
  in
  equal answer ~msg:"submit" `Ok
    (E.submit g ~v:(base + 1)
       ~waits:[| (address word, t) |]
       [| E.copy ~dst:(address dst) ~src:(address src) 64 |]);
  List.iter
    (fun x ->
      H.write (host word) (le64 x);
      still
        ~msg:(strf "the copy, the word at %d (sampled)" x)
        string zeros
        (fun () -> H.read (host dst) 64)
        ~ms:20;
      equal int
        ~msg:(strf "the timeline, the word at %d" x)
        base (S.signaled g))
    below;
  H.write (host word) (le64 t);
  S.reached g (base + 1);
  equal string ~msg:"the copy, the word reached" (String.make 64 'w')
    (H.read (host dst) 64);
  List.iter (A.free g) [ word; src; dst ]

(* A submission waits in its compute queue on every producer it follows,
   however many: 300 Polled devices' values, more than a fixed reserve of
   waits held, none of them reached when the submit returns. *)
let many_waits () =
  S.with_ @@ fun { d; g } ->
  waits_on g;
  if not (A.facts g).maps_host then
    skip ~reason:"the GPU maps no host word to wait on" ();
  let module P = Rig_support.Polled in
  let producers = List.init 300 (fun i -> P.open_ (strf "amd:wait-%d" i)) in
  let close () = List.iter (fun (p, _) -> Rig.close p) producers in
  Fun.protect ~finally:close @@ fun () ->
  (* Host memory each producer writes, which the submission reads. *)
  let written (p, _) =
    let h = Rig_support.shared () in
    let s = Rig_support.fixing p [ (h, Rig.Read_write) ] in
    ignore (Rig.submit s ~buffers:[||] ~args:[||] : Rig.Point.t);
    (h, Rig.Read)
  in
  let s = Rig_support.fixing d (List.map written producers) in
  let v = Rig.submit s ~buffers:[||] ~args:[||] in
  let reached = List.filter (fun (_, p) -> P.queued p = 0) producers in
  equal int ~msg:"producers reached on the host" 0 (List.length reached);
  List.iter (fun (_, p) -> ignore (P.run p)) producers;
  Rig.Point.wait v

let waits =
  group "waits"
    [
      cases
        "a wait holds the work until the word reaches it, across 2^32 (sampled)"
        ~id:crossing_name crossing held;
      test "a submission waits in its queue on 300 producers" many_waits;
    ]

(* Joins past 512 parts

   A submission of [n] parts alternates between the queues: each compute part
   writes a token, and the copy part after it copies the token out, so every
   part but the first joins the one before it on the other queue. A wait that
   passed before its signal would copy a cell before its token. Half the draws
   take the value 2^32, whose low 32 bits are 0. *)
let joins =
  Gen.(
    with_pp
      (fun ppf (n, carry) ->
        Format.fprintf ppf "%d parts%s" n (if carry then " at 2^32" else ""))
      (pair
         (frequency
            [
              (2, of_list [ 1; 2; 511; 512 ]);
              (3, of_list [ 513; 514; 1024 ]);
              (3, constant 4096);
            ])
         bool))

let joined (n, carry) =
  cover "more than 512 parts" (n > 512);
  cover "4096 parts" (n = 4096);
  S.with_ @@ fun { g; _ } ->
  let cells = (n + 1) / 2 in
  let bytes = 4 * cells in
  let src = Option.get (A.alloc g Pinned bytes) in
  let out = Option.get (A.alloc g Pinned bytes) in
  H.write (host src) (String.make bytes '\000');
  H.write (host out) (String.make bytes '\000');
  let token m = m + 1 in
  let at r m = address r + (4 * m) in
  if carry then A.renumber g (((S.signaled g lsr 32) + 1) lsl 32);
  let v = S.signaled g + 1 in
  let ps =
    Array.init n (fun i ->
        let m = i / 2 and after = if i = 0 then [||] else [| i - 1 |] in
        if i mod 2 = 0 then
          E.words ~queue:"COMPUTE:0" ~after
            (words (Pm4.write_data (Memory (at src m)) (token m)))
        else E.copy ~after ~dst:(at out m) ~src:(at src m) 4)
  in
  equal room_answer ~msg:"room" `Fits (E.room g ps);
  equal answer ~msg:(strf "value %d" v) `Ok (submit g ~v ps);
  S.reached g v;
  let got = H.read (host out) bytes in
  for m = 0 to (n / 2) - 1 do
    equal int ~msg:(strf "cell %d" m) (token m)
      (Int32.to_int (String.get_int32_le got (4 * m)) land 0xffff_ffff)
  done;
  A.free g src;
  A.free g out

(* Rings grow

   Words past a ring's room ask for a growth, which makes a new queue on a
   larger ring, and once the device is idle they run on it, and so does work
   after them. The compute queue's words are PM4: a GPU whose compute queue
   reads AQL packets skips. On SDMA 4 over PCI the copy ring keeps its first
   size, and room answers [`Never] past it ([copy_ring_fixed]). *)

(* [g]'s ring of queue [q], of [size] words, grows for the words [past], which
   then run on the new queue through [r], as does a write or a copy after them.
   *)
let grows_past g q r size past =
  let compute = q = "COMPUTE:0" in
  equal room_answer ~msg:"words past the ring" `Grow (E.room g [| past |]);
  equal grown ~msg:"the growth" Grown (A.grow g);
  equal room_answer ~msg:"once grown, the device idle" `Fits
    (E.room g [| past |]);
  let _, grown_size = A.ring g q in
  at_least int ~msg:"the ring's size" ~than:(2 * size) grown_size;
  go r [| past |];
  let out = Option.get (A.alloc g Pinned 64) in
  let src = Option.get (A.alloc g Pinned 64) in
  H.write (host out) (String.make 64 '\000');
  H.write (host src) (String.make 64 'w');
  if compute then begin
    go r
      [|
        E.words ~queue:q (words (Pm4.write_data (Memory (address out)) 0x2a));
      |];
    equal string ~msg:"the word written after the growth" (le32s [ 0x2a ])
      (H.read (host out) 4)
  end
  else begin
    go r [| E.copy ~dst:(address out) ~src:(address src) 64 |];
    equal string ~msg:"the copy after the growth" (String.make 64 'w')
      (H.read (host out) 64)
  end;
  A.free g out;
  A.free g src

let grown_ring compute () =
  S.with_ @@ fun { g; _ } ->
  (match (A.capability g).compute with
  | Aql _ when compute -> skip ~reason:"the compute queue reads AQL packets" ()
  | Aql _ | Pm4 -> ());
  let q = if compute then "COMPUTE:0" else "COPY:0" in
  let fill n =
    E.words ~queue:q (Array.make n (if compute then pm4_nop else 0))
  in
  let r = device g in
  let _, size = A.ring g q in
  let past = fill (if compute then size else size / 2) in
  if (not compute) && copy_ring_fixed g then
    equal room_answer ~msg:"words past the ring it keeps" `Never
      (E.room g [| past |])
  else grows_past g q r size past

(* A growth that needs more than a queue a growth made and no room installed
   replaces that queue: while a value is held, words [fill first] past the ring
   of queue [q] ask for a growth, then words [fill past] past the handed ring
   ask for another, and once the value is reached the larger queue is
   installed, runs the words, and [after] then runs on it. A growth's ring
   holds twice what it was asked for, so [past] is past the ring the first
   growth handed. Over PCI, which holds two queues of a kind, the second growth
   takes back the first's queue and makes its own in the slot that frees. *)
let regrown_past g q fill ~first ~past ~after =
  waits_on g;
  let flag = Option.get (A.alloc g Pinned 8) in
  H.set64 (host flag) 0;
  let v = S.signaled g + 1 in
  equal answer ~msg:"the hold" `Ok
    (E.submit g ~v ~waits:[| (address flag, 1) |] [||]);
  equal room_answer ~msg:"words past the ring" `Grow
    (E.room g [| fill first |]);
  equal grown ~msg:"the first growth" Grown (A.grow g);
  let n = past in
  let past = fill n in
  equal room_answer ~msg:"words past the handed ring" `Grow
    (E.room g [| past |]);
  equal grown ~msg:"the second growth" Grown (A.grow g);
  equal room_answer ~msg:"the value held" `Later (E.room g [| past |]);
  H.set64 (host flag) 1;
  S.reached g v;
  equal room_answer ~msg:"the value reached" `Fits (E.room g [| past |]);
  let _, size = A.ring g q in
  at_least int ~msg:"the installed ring's size" ~than:(2 * n) size;
  let r = device g in
  go r [| past |];
  after r;
  A.free g flag

let regrown () =
  S.with_ @@ fun { g; _ } ->
  let fill n = E.words ~queue:"COPY:0" (Array.make n 0) in
  let _, size = A.ring g "COPY:0" in
  if copy_ring_fixed g then
    equal room_answer ~msg:"words past the ring it keeps" `Never
      (E.room g [| fill (size / 2) |])
  else
    let after r =
      let out = Option.get (A.alloc g Pinned 64) in
      let src = Option.get (A.alloc g Pinned 64) in
      H.write (host out) (String.make 64 '\000');
      H.write (host src) (String.make 64 'w');
      go r [| E.copy ~dst:(address out) ~src:(address src) 64 |];
      equal string ~msg:"the copy after the growths" (String.make 64 'w')
        (H.read (host out) 64);
      List.iter (A.free g) [ out; src ]
    in
    (* The copy ring's room is half its words. *)
    regrown_past g "COPY:0" fill ~first:(size / 2) ~past:(2 * size) ~after

(* [g]'s compute queue words of the PM4 packets [pm4]: those, or on an AQL
   queue the words of a packet that runs them as an indirect buffer from
   [Pinned] memory, which it returns to be freed. *)
let compute_words g pm4 =
  match (A.capability g).compute with
  | Pm4 -> (pm4, None)
  | Aql _ ->
      let ib = Option.get (A.alloc g Pinned (4 * Array.length pm4)) in
      H.write (host ib) (le32s (Array.to_list pm4));
      ( words
          (Abi.Aql.indirect_buffer (address ib) ~dwords:(Array.length pm4)),
        Some ib )

(* The compute ring's twin of [regrown], with words that do nothing as
   [nop_words] makes them, and a write on the installed queue after them. *)
let regrown_compute () =
  S.with_ @@ fun { g; _ } ->
  let nop, ib = compute_words g [| pm4_nop |] in
  let fill n =
    E.words ~queue:"COMPUTE:0"
      (Array.init n (fun i -> nop.(i mod Array.length nop)))
  in
  let _, size = A.ring g "COMPUTE:0" in
  let after r =
    let out = Option.get (A.alloc g Pinned 64) in
    H.write (host out) (String.make 64 '\000');
    let write, ib =
      compute_words g (words (Pm4.write_data (Memory (address out)) 0x2a))
    in
    go r [| E.words ~queue:"COMPUTE:0" write |];
    equal string ~msg:"the word written after the growths" (le32s [ 0x2a ])
      (H.read (host out) 4);
    List.iter (A.free g) (out :: Option.to_list ib)
  in
  (* The compute ring's room is its words less one, and [size] is a multiple
     of an AQL packet's 16 words. *)
  regrown_past g "COMPUTE:0" fill ~first:size ~past:(4 * size) ~after;
  Option.iter (A.free g) ib

(* A growth destroys the queue an install replaced beside the installed one,
   on which a value waits: the compute ring grows and its queue is installed,
   the queue's first work is a value held behind a word, the ring grows again
   past it at once, which destroys the replaced queue, and once the word lets
   the value go it is reached, and a write after it, on the larger queue,
   lands. The device opens on a small compute ring, so that both growths make
   larger ones. *)
let regrown_beside_held () =
  let c, k, s =
    A.set_first_sizes ~compute:ring_bytes ~copy:(16 lsl 20)
      ~segment:(2 lsl 20)
  in
  ignore (A.set_first_sizes ~compute:ring_bytes ~copy:k ~segment:s);
  let t =
    Fun.protect
      ~finally:(fun () ->
        ignore (A.set_first_sizes ~compute:c ~copy:k ~segment:s))
      S.open_
  in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  let g = t.g in
  waits_on g;
  let nop, ib = compute_words g [| pm4_nop |] in
  let fill n =
    E.words ~queue:"COMPUTE:0"
      (Array.init n (fun i -> nop.(i mod Array.length nop)))
  in
  let _, size = A.ring g "COMPUTE:0" in
  equal room_answer ~msg:"words past the ring" `Grow (E.room g [| fill size |]);
  equal grown ~msg:"the first growth" Grown (A.grow g);
  equal room_answer ~msg:"once grown, the device idle" `Fits
    (E.room g [| fill size |]);
  let _, installed = A.ring g "COMPUTE:0" in
  at_least int ~msg:"the installed ring's size" ~than:(2 * size) installed;
  let flag = Option.get (A.alloc g Pinned 8) in
  H.set64 (host flag) 0;
  let v = S.signaled g + 1 in
  equal answer ~msg:"the hold" `Ok
    (E.submit g ~v ~waits:[| (address flag, 1) |] [||]);
  let past = fill installed in
  equal room_answer ~msg:"words past the installed ring" `Grow
    (E.room g [| past |]);
  equal grown ~msg:"the growth beside the held value" Grown (A.grow g);
  H.set64 (host flag) 1;
  S.reached g v;
  equal room_answer ~msg:"the value reached" `Fits (E.room g [| past |]);
  let out = Option.get (A.alloc g Pinned 64) in
  H.write (host out) (String.make 64 '\000');
  let write, ib' =
    compute_words g (words (Pm4.write_data (Memory (address out)) 0x2a))
  in
  let r = device g in
  go r [| past |];
  go r [| E.words ~queue:"COMPUTE:0" write |];
  equal string ~msg:"the word written after the growths" (le32s [ 0x2a ])
    (H.read (host out) 4);
  List.iter (A.free g) ((flag :: out :: Option.to_list ib) @ Option.to_list ib')

let rings =
  group "rings"
    [
      test "a second growth before an install replaces the first's queue"
        regrown;
      test
        "a second compute growth before an install replaces the first's queue"
        regrown_compute;
      test
        "a compute growth destroys the replaced queue beside one holding a \
         value"
        regrown_beside_held;
      test "the compute ring grows as a new queue" (grown_ring true);
      test "the copy ring grows as a new queue" (grown_ring false);
      prop ~count:24 "a submission of parts joined across the queues runs whole"
        joins joined;
      test
        "submissions landing at, short of and past each ring's end complete in \
         order"
        Wrap.law;
    ]

let timeline =
  group "timeline"
    [
      cases "values across 2^32 complete in order, ending on either queue"
        ~id:(fun (q, _) -> "the value at 2^32 ending on " ^ q)
        Wrap.carried
        (fun (_, c) -> Wrap.across_carry c);
    ]

(* Two devices of one GPU *)

(* With no kernel driver, a process takes a GPU once: a second open is refused,
   naming the GPU taken, and the first device goes on from its last value,
   which is past 0 where an earlier device held its slot. *)
let one_gpu_driverless t =
  let before = Rig.submitted t.d in
  (match S.open_gpu ~word:(Rig_gpu_support.Host.word ()) with
  | Ok g' ->
      A.stop g' ~fault:None;
      fail "a second open of a GPU the process took"
  | Error why -> contains ~sub:"is open in this process" why);
  let p = S.submit t [||] in
  equal int ~msg:"the first device's next value" (before + 1)
    (Rig.Point.value p);
  Rig.Point.wait p

(* Through amdgpu, a process opens a GPU as often as it likes: the devices, [g]
   and one [second] opens, share its memory. *)
let one_gpu_shared ~second g =
  let g' = match second () with Ok g' -> g' | Error why -> fail why in
  Fun.protect ~finally:(fun () -> A.stop g' ~fault:None) @@ fun () ->
  let r = device g and r' = device g' in
  let n = 4096 in
  let p = pattern n 9 in
  let staging' = Option.get (A.alloc g' Pinned n) in
  let theirs = Option.get (A.alloc g' Device n) in
  let copy d s = E.copy ~dst:(address d) ~src:(address s) n in
  H.write (host staging') p;
  go r' [| copy theirs staging' |];
  let back = Option.get (A.alloc g Pinned n) in
  let read_through view =
    H.write (host back) (String.make n '\000');
    go r [| copy back view |];
    H.read (host back) n
  in
  equal bool ~msg:"peers" true (A.peer g g');
  (match A.map_peer g g' theirs with
  | Never | No_room -> fail "a device refused memory of its own GPU"
  | Maps view ->
      equal string ~msg:"read through the view" p (read_through view);
      A.free g view);
  H.write (host staging') (String.make n '\000');
  go r' [| copy staging' theirs |];
  equal string ~msg:"the memory, its view unmapped" p (H.read (host staging') n);
  (* A device whose facts declare no Mapped memory makes none; the host's
     writes into another's are seen once their owner flushed them. *)
  (match A.alloc g' Mapped n with
  | None -> equal bool ~msg:"Mapped memory" false (A.facts g').mapped
  | Some mapped' -> (
      match A.map_peer g g' mapped' with
      | Never | No_room -> fail "a device refused Mapped memory of its own GPU"
      | Maps view ->
          let p = pattern n 11 in
          H.write (host mapped') p;
          A.flush g';
          equal string ~msg:"the host's writes, read through a view" p
            (read_through view);
          A.free g view;
          A.free g' mapped'));
  (* A host page maps once per GPU: the second device's region shares the
     first's mapping, which outlives the first region's free. *)
  let page = H.pages n in
  let m = Option.get (maps (A.map_host g page n)) in
  let m' =
    require_some ~msg:"a page the other device maps"
      (maps (A.map_host g' page n))
  in
  let back' = Option.get (A.alloc g' Pinned n) in
  let read_on_second view =
    H.write (host back') (String.make n '\000');
    go r' [| copy back' view |];
    H.read (host back') n
  in
  H.write page (pattern n 13);
  equal string ~msg:"the host's bytes, through the shared mapping"
    (pattern n 13) (read_on_second m');
  A.free g m;
  H.write page (pattern n 15);
  equal string ~msg:"the host's bytes, once the first region is freed"
    (pattern n 15) (read_on_second m');
  A.free g' m';
  (match A.map_host g' page n with
  | Never | No_room -> fail "a page no device maps refused"
  | Maps m' -> A.free g' m');
  H.free_pages page n;
  List.iter (A.free g') [ staging'; theirs; back' ];
  A.free g back

let one_gpu () =
  S.with_ @@ fun t ->
  if S.driverless () then one_gpu_driverless t
  else
    one_gpu_shared
      ~second:(fun () -> S.open_gpu ~word:(Rig_gpu_support.Host.word ()))
      t.g

(* Every root shows this machine: a root that links to [/] reaches the same GPU,
   whose address space the process holds once, so devices opened through either
   root share its memory, whichever opens first. The link lives in a fresh
   directory, and the test unlinks it before the runner removes the directory,
   so nothing walks it: one left in a source tree, from which a cached test is
   run again, has dune walk the whole filesystem. *)
let two_roots () =
  if S.driverless () then skip ~reason:"amdgpu does not hold the GPU" ();
  let mirror = Filename.concat (temp_dir ()) "mirror" in
  Unix.symlink "/" mirror;
  Fun.protect ~finally:(fun () -> Unix.unlink mirror) @@ fun () ->
  let through_mirror () =
    Rig_gpu_support.opened (Rig_amd_amdgpu.gpu_under ~root:mirror 0)
  in
  S.with_ (fun t -> one_gpu_shared ~second:through_mirror t.g);
  let g = match through_mirror () with Ok g -> g | Error why -> fail why in
  Fun.protect ~finally:(fun () -> A.stop g ~fault:None) @@ fun () ->
  one_gpu_shared
    ~second:(fun () -> S.open_gpu ~word:(Rig_gpu_support.Host.word ()))
    g

(* Host memory of fewer than 64 KiB, which no device maps, copies into Device
   memory through the host's staging memory, which the process keeps: devices of
   one GPU, one after another and two at once, each map it. *)
let staged t seed =
  let n = 16384 in
  let s = pattern n seed in
  let b = buffer t n in
  put b s;
  equal string ~msg:(strf "the copy of seed %d" seed) s (get b)

let staged_devices () =
  if S.driverless () then skip ~reason:"the path maps no host memory" ();
  S.with_ (fun t -> staged t 1);
  S.with_ (fun t -> staged t 2);
  S.with_ @@ fun t ->
  let d =
    require_ok ~pp:Format.pp_print_string
      (Rig.open_
         { name = "AMD:test-second"; driver = (module A); make = S.open_gpu })
  in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
  staged t 3;
  staged { t with d } 4;
  staged t 5

(* A host page's mapping, shared by two devices of one GPU, outlives the first
   device's stop and its region's free after it: the second device's work reads
   the host's bytes through it all along. *)
let shared_after_stop () =
  if S.driverless () then skip ~reason:"the path maps no host memory" ();
  S.with_driver @@ fun g' ->
  let g =
    match S.open_gpu ~word:(Rig_gpu_support.Host.word ()) with
    | Ok g -> g
    | Error why -> fail why
  in
  let n = 4096 in
  let page = H.pages n in
  let first = Option.get (maps (A.map_host g page n)) in
  let shared =
    require_some ~msg:"the second device's map"
      (maps (A.map_host g' page n))
  in
  let back = Option.get (A.alloc g' Pinned n) in
  let r = device g' in
  let read what seed =
    H.write page (pattern n seed);
    H.write (host back) (String.make n '\000');
    go r [| E.copy ~dst:(address back) ~src:(address shared) n |];
    equal string ~msg:what (pattern n seed) (H.read (host back) n)
  in
  read "both devices open" 21;
  A.stop g ~fault:None;
  read "the first device stopped" 22;
  A.free g first;
  read "the first region freed" 23;
  A.free g' shared;
  A.free g' back;
  H.free_pages page n

(* Two devices of one GPU, both opened through rig, write their words in rig's
   array, which the GPU maps once for both. The other device's copy reads host
   memory a Polled device writes, so it waits in its queue for the Polled
   device's point, which the test reaches last: a copy on the first device of
   memory the other wrote, submitted before, reads the other's word in the
   array, or it would copy the memory unwritten. Once the other closes, the
   first still waits through the array. *)
let two_in_array () =
  if S.driverless () then skip ~reason:"one device of the GPU at a time" ();
  S.with_ @@ fun t ->
  waits_on t.g;
  let raw = ref None in
  let make ~word =
    Result.map
      (fun g ->
        raw := Some g;
        g)
      ((S.gpu ()).make ~word)
  in
  let d' =
    require_ok ~pp:Format.pp_print_string
      (Rig.open_ { name = "AMD:second-in-array"; driver = (module A); make })
  in
  let t' = { d = d'; g = Option.get !raw } in
  let start, bytes = Rig_edge_primitive.words () in
  let in_array g =
    match (A.locate (A.facts g).word).host with
    | Some a -> a >= start && a + 8 <= start + bytes
    | None -> false
  in
  equal (pair bool bool) ~msg:"both words lie in rig's array" (true, true)
    (in_array t.g, in_array t'.g);
  let gate, gp = Rig_support.Polled.open_ "amd:gate" in
  (* [ws] on [d], after the gate's write of host memory they read. *)
  let gated d ws =
    let h = Rig_support.shared () in
    let s = Rig_support.fixing gate [ (h, Rig.Read_write) ] in
    let q = Rig.submit s ~buffers:[||] ~args:[||] in
    let read = (Option.get (Rig.Buffer.borrow d h), Rig.Read) in
    let s, buffers, args = Rig_gpu_support.prepare ~fixed:[ read ] d ws in
    (q, Rig.submit s ~buffers ~args)
  in
  let n = 1 lsl 20 in
  let p = pattern n 29 in
  let src = buffer ~memory:Pinned t' n and mid = buffer ~memory:Pinned t' n in
  put src p;
  ignore (gated d' [ copy ~dst:mid src ]);
  let dst = buffer t n in
  let borrowed = Option.get (Rig.Buffer.borrow t.d mid) in
  let after = S.submit_work t [ copy ~dst borrowed ] in
  ignore (Rig_support.Polled.run gp);
  Rig.Point.wait after;
  equal string ~msg:"the copy after the other device's" p (get dst);
  Rig.close d';
  let dst' = buffer t n in
  let _, last = gated t.d [ copy ~dst:dst' dst ] in
  ignore (Rig_support.Polled.run gp);
  Rig.Point.wait last;
  equal string ~msg:"a wait through the array once the other closed" p
    (get dst');
  Rig.close gate

let two =
  group "one GPU"
    [
      test "two devices of one GPU opened through rig share rig's array"
        two_in_array;
      test
        "two devices of one GPU share its memory, mapping each page once, \
         where the path allows a second device"
        one_gpu;
      test "devices of one GPU opened through two roots share its memory"
        two_roots;
      test
        "devices of one GPU, one after another and two at once, copy through \
         the host's staging memory"
        staged_devices;
      test
        "a host mapping two devices of one GPU share outlives the first's stop \
         and free"
        shared_after_stop;
    ]

(* The stable power state, and devices that measure counters *)

(* The level the kernel driver holds GPU 0's clocks at. *)
let level () =
  match Rig_amd_amdgpu.buses () with
  | Error _ | Ok [] -> None
  | Ok (bus :: _) ->
      let file =
        "/sys/bus/pci/devices/" ^ bus ^ "/power_dpm_force_performance_level"
      in
      Option.map String.trim
        (try Some (In_channel.with_open_text file In_channel.input_all)
         with Sys_error _ -> None)

(* What an open to measure answers while another process holds the GPU's
   stable power state, and while a profile no process holds keeps the state
   from being taken ([Rig_amd_amdgpu]'s stable power state). The machine, not
   the device, decides both. rig reads the level it names in the second, so
   the test skips on it only while amdgpu's file reads a profile too, and
   fails otherwise: a misread level would skip every test that counts. *)
let held = "another process holds the GPU's stable power state"
let unheld = "and no process holds it"

let machine_decides why =
  if String.includes ~affix:held why then true
  else if not (String.includes ~affix:unheld why) then false
  else
    match level () with
    | Some l when String.starts_with ~prefix:"profile_" l -> true
    | l ->
        failf "%s; power_dpm_force_performance_level reads %s" why
          (Option.value l ~default:"nothing")

(* GPU 0 through amdgpu, if it is a gfx1201: the measured suites need one. *)
let measured_gpu () =
  if S.driverless () || S.gpus () = 0 then
    skip ~reason:"no AMD GPU through amdgpu" ();
  match Result.map Rig_amd_amdgpu.gpus_of (Rig_amd_amdgpu.machine_at "/") with
  | Ok ((_, Ok g) :: _) when g.target = (12, 0, 1) -> g
  | Ok ((_, Ok g) :: _) ->
      skip ~reason:(Gpu.processor g ^ " runs no gfx1201 code") ()
  | Ok [] -> skip ~reason:"no AMD GPU" ()
  | Ok ((_, Error why) :: _) | Error why -> skip ~reason:why ()

let measured = [ "SQ_INSTS_VALU" ]

(* Opens GPU 0 to measure [counters], answering its handle too. *)
let open_measured counters =
  let raw = ref None in
  let o = Rig_amd_amdgpu.gpu ~measure:{ counters } 0 in
  let make ~word =
    Result.map
      (fun g ->
        raw := Some g;
        g)
      (o.make ~word)
  in
  Result.map (fun d -> { d; g = Option.get !raw }) (Rig.open_ { o with make })

(* [f] of GPU 0 opened to measure [counters], skipped while the machine keeps
   the GPU's stable power state from the process. *)
let measuring ?(counters = measured) f =
  ignore (measured_gpu ());
  match open_measured counters with
  | Ok t -> Fun.protect ~finally:(fun () -> Rig.close t.d) (fun () -> f t)
  | Error why when machine_decides why -> skip ~reason:why ()
  | Error why -> fail why

(* Traces *)

(* [f] of GPU 0 opened to trace, over PCI, the path that offers traces;
   skipped through amdgpu. *)
let tracing f =
  match S.traced_gpu () with
  | None -> skip ~reason:"thread traces are offered over PCI" ()
  | Some o -> (
      if S.gpus () = 0 then skip ~reason:"no AMD GPU" ();
      S.release ();
      let raw = ref None in
      let make ~word =
        Result.map
          (fun g ->
            raw := Some g;
            g)
          (o.make ~word)
      in
      match Rig.open_ { o with make } with
      | Ok d ->
          Fun.protect
            ~finally:(fun () -> Rig.close d)
            (fun () -> f { d; g = Option.get !raw })
      | Error why -> fail why)

(* The trace buffers of [t], a device opened to trace. *)
let buffers (t : gpu) =
  match (A.capability t.g).trace with
  | Some tr -> tr
  | None -> fail "a device opened to trace has no trace buffers"

let traces =
  group "traces"
    [
      test "a device opened without trace has no trace buffers" (fun () ->
          S.with_ @@ fun { g; _ } ->
          is_none ~msg:"the trace buffers" (A.capability g).trace);
      test "through amdgpu, a measuring device has no trace buffers"
        (fun () ->
          measuring @@ fun { g; _ } ->
          is_none ~msg:"the trace buffers" (A.capability g).trace);
      test
        "a device opened to trace holds a window per shader engine and slot, \
         the host reading their ends"
        (fun () ->
          tracing @@ fun t ->
          let c = A.capability t.g and tr = buffers t in
          equal int ~msg:"engines"
            (c.gpu.shader_engines * c.gpu.xccs)
            tr.engines;
          greater int ~msg:"slots" ~than:0 tr.slots;
          equal int ~msg:"window, a multiple of 4096" 0 (tr.window mod 4096);
          H.write tr.ends_host (String.make (4 * tr.slots * tr.engines) 'x');
          equal string ~msg:"the ends, host memory" (String.make 4 'x')
            (H.read tr.ends_host 4));
    ]

(* Counters and traces of a launch, as words around it *)

module Counter = Abi.Counter
module Thread_trace = Abi.Thread_trace

let counts_code = code_of (lazy (read_fixture "counts_gfx1201.hsaco"))

(* [valu]'s groups of 64 work-items run two waves of 32, each of [16 * k] VALU
   instructions (fixtures/README.md). An undisturbed count saves none of its
   waves (Counter's counting). *)
let threads = 64
let expected ~groups ~k = [ 2 * groups; 2 * groups * 16 * k; 0 ]
let counted = [ "SQ_WAVES"; "SQ_INSTS_VALU"; "SQ_WAVES_SAVED" ]
let sums = List.map (List.fold_left ( + ) 0)

(* Skips a count of which the GPU saved [saved] waves: it preempted the
   count, which no process can prevent (Counter's counting). *)
let unpreempted saved =
  if saved > 0 then
    skip
      ~reason:
        (strf "the GPU preempted the count and saved %d of its waves" saved)
      ()

(* The sums of a count's values, once [unpreempted]. *)
let undisturbed (values, _) =
  let s = sums values in
  unpreempted (List.nth s 2);
  s

(* [f] of GPU 0, a gfx1201, in its stable power state, which counting needs:
   through amdgpu a device opened to measure counters, which counts only the
   work rig times, and over PCI a device opened to trace. *)
let steadily f =
  if not (S.driverless ()) then measuring f
  else
    tracing @@ fun t ->
    gfx1201_only t;
    f t

(* The VMID of this process on [t]'s GPU, bits 27 to 24 of the HW_ID2 that a
   wave of [hw_id2] stores. *)
let vmid (t : gpu) p =
  let out = buffer ~memory:Pinned t 4 in
  launch t p "hw_id2" ~params:8
    ~refs:[ (0, 0) ]
    ~groups:(1, 1, 1) ~threads:(1, 1, 1)
    ~set:ignore
    ~uses:[ (out, Rig.Read_write) ]
    ();
  (Int32.to_int (String.get_int32_le (get out) 0) lsr 24) land 0xf

(* The bytes of a words block. Its words are known only once the submission
   gives the addresses they hold, so the block is made larger than they are and
   its rest is NOPs: PACKET3_NOP (soc15d.h, nvd.h) of [n - 2] for [n] words, or
   of count 0x3fff, a header alone, for one, as amdgpu pads its compute
   rings. *)
let words_room = 16384
let nop = 0x10

let padded w =
  let n = String.length w in
  if n > words_room then
    failf "%d bytes of words, past the %d made room for" n words_room;
  let header count = (3 lsl 30) lor (count lsl 16) lor (nop lsl 8) in
  match (words_room - n) / 4 with
  | 0 -> w
  | 1 -> w ^ le32s [ header 0x3fff ]
  | pad -> w ^ le32s (header (pad - 2) :: List.init (pad - 1) (fun _ -> 0))

(* Counts [counted] around one launch of [valu] over [groups] groups with [k],
   in one submission: [filter] storing this process's filter word, or, with
   [vmid], the host storing [vmid]'s; then Counter.start, the launch,
   Counter.stop and, without [vmid], [filter] again. The counts are exact only
   while the word holds the process's VMID (Counter's counting), which another
   process's queue may move. A word that differs after the stop skips the
   count, naming that cause, since no process can prevent it. The values of
   each counter, one per place, and the filter word. *)
let count (t : gpu) p ?vmid ~groups ~k () =
  let c = A.capability t.g in
  let l =
    require_ok ~pp:Format.pp_print_string ~msg:"layout"
      (Counter.layout c.gpu counted)
  in
  let samples = buffer ~memory:Pinned t l.bytes
  and word = buffer ~memory:Pinned t 4
  and after = buffer ~memory:Pinned t 4 in
  put samples (String.make l.bytes '\xee');
  put word
    (le32s
       [ (match vmid with Some v -> Counter.filter c.gpu ~vmid:v | None -> 0) ]);
  put after (le32s [ 0 ]);
  let fn name = Option.get (Rig.Image.resolve p name) in
  let start = Rig.Buffer.create Rig.host words_room
  and stop = Rig.Buffer.create Rig.host words_room in
  let filter =
    match vmid with
    | Some _ -> []
    | None -> [ Sub.launch (fn "filter") ~params:8 ]
  in
  let s =
    Sub.make
      ~fixed:
        [
          (samples, Rig.Read_write);
          (word, Rig.Read_write);
          (after, Rig.Read_write);
        ]
      t.d
      (Array.of_list
         (filter
         @ [ Sub.words start; Sub.launch (fn "valu") ~params:8; Sub.words stop ]
         @ filter))
  in
  let at = Sub.address s in
  let fill b w = Rig.Buffer.blit_from_string (padded w) 0 b 0 words_room in
  fill start (Counter.start c.gpu l ~filter_address:(at word));
  fill stop (Counter.stop c.gpu ~wgps:c.wgps l ~address:(at samples));
  let address into =
    let v = launch_args 8 in
    Bytes.set_int64_le v.Sub.params 0 (Int64.of_int (at into));
    v
  in
  let v = launch_args ~groups:(groups, 1, 1) ~threads:(threads, 1, 1) 8 in
  Bytes.set_int32_le v.Sub.params 0 (Int32.of_int k);
  let args =
    if filter <> [] then [| address word; v; address after |] else [| v |]
  in
  Rig.Point.wait (Rig.submit s ~buffers:[||] ~args);
  let bytes = get samples in
  let values (c : Counter.t) =
    List.init (c.engines * c.arrays * c.wgps) (fun i ->
        Int64.to_int (String.get_int64_le bytes (c.offset + (8 * i))))
  in
  let read b = Int32.to_int (String.get_int32_le (get b) 0) land 0xffff_ffff in
  let before = read word in
  if filter <> [] && read after <> before then
    skip
      ~reason:
        (strf
           "the process's VMID moved during the count: filter word %08x \
            before Counter.start, %08x after Counter.stop"
           before (read after))
      ();
  (List.map values l.counters, before)

let sizes = [ (1, 1); (7, 3); (64, 10); (1024, 100); (8192, 1000) ]
let reps = 3

let counts_idle () =
  steadily @@ fun t ->
  let c = A.capability t.g in
  let p = image ~of_:counts_code t in
  let _, word = count t p ~groups:1 ~k:1 () in
  let own = vmid t p in
  equal int ~msg:"the filter word [filter] stores"
    (Counter.filter c.gpu ~vmid:own)
    word;
  equal (list int) ~msg:"the filter word the host stores"
    (expected ~groups:1024 ~k:100)
    (undisturbed (count t p ~vmid:own ~groups:1024 ~k:100 ()));
  List.iter
    (fun (groups, k) ->
      for i = 1 to reps do
        equal (list int)
          ~msg:(strf "%d groups, k %d, run %d" groups k i)
          (expected ~groups ~k)
          (undisturbed (count t p ~groups ~k ()))
      done)
    sizes

(* A count whose processors average 5/4 of 2^32 - 1 VALU instructions. Each
   processor's SQ_INSTS_VALU is [16 * k] for each wave its SQ_WAVES counts, up
   to 2^32 - 1, at which it saturates. Some processor passes it, since their
   sum does. *)
let saturates () =
  steadily @@ fun t ->
  let c = A.capability t.g in
  let p = image ~of_:counts_code t in
  let most = (1 lsl 32) - 1 in
  let places =
    let l =
      require_ok ~pp:Format.pp_print_string ~msg:"layout"
        (Counter.layout c.gpu counted)
    in
    let c = List.hd l.counters in
    c.engines * c.arrays * c.wgps
  in
  let groups = 8192 in
  let k = 5 * places * (1 lsl 32) / 4 / (2 * groups * 16) in
  match fst (count t p ~groups ~k ()) with
  | [ waves; valu; saved ] ->
      unpreempted (List.fold_left ( + ) 0 saved);
      equal int ~msg:"SQ_WAVES" (2 * groups) (List.fold_left ( + ) 0 waves);
      equal (list int)
        ~msg:(strf "SQ_INSTS_VALU, k %d" k)
        (List.map (fun w -> min (w * 16 * k) most) waves)
        valu;
      equal bool ~msg:"a processor saturated" true (List.mem most valu)
  | _ -> fail "three counters"

(* The child of [counts_beside] and [counts_preempted], given a number [n] of
   devices of GPU 0. It says "ready" and its VMID, then, on "go", launches
   [valu] over 8192 groups on each device, two launches in flight on each,
   until SIGTERM, the end of its input or 60 s. It says "busy" once each
   device's first launch has completed and its second is queued. *)
let busy_child = "--busy-gpu"
let busy_seconds = 60.

let busy n =
  let stop = ref false in
  Sys.set_signal Sys.sigterm (Sys.Signal_handle (fun _ -> stop := true));
  S.with_ @@ fun t ->
  (* [Rig.open_] answers the open device of a name, so each other device
     takes a name of its own. *)
  let o = S.gpu () in
  let others =
    List.init (n - 1) (fun i ->
        match Rig.open_ { o with name = strf "%s:busy%d" o.name i } with
        | Ok d -> d
        | Error why -> failwith why)
  in
  Fun.protect ~finally:(fun () -> List.iter Rig.close others) @@ fun () ->
  let load d =
    match Rig.Image.load d (Lazy.force counts_code).binary with
    | Ok p -> p
    | Error why -> failwith why
  in
  let valu d p =
    let fn = Option.get (Rig.Image.resolve p "valu") in
    Sub.make d [| Sub.launch fn ~params:8 |]
  in
  let p = load t.d in
  let subs = valu t.d p :: List.map (fun d -> valu d (load d)) others in
  print_endline (strf "ready %d" (vmid t p));
  match input_line stdin with
  | exception End_of_file -> ()
  | line when line <> "go" -> ()
  | _ ->
      let v = launch_args ~groups:(8192, 1, 1) ~threads:(threads, 1, 1) 8 in
      Bytes.set_int32_le v.Sub.params 0 20_000l;
      let submit s = Rig.submit s ~buffers:[||] ~args:[| v |] in
      let deadline = Rig_clock.now () + Float.to_int (busy_seconds *. 1e9) in
      let first = List.map submit subs in
      let second = List.map submit subs in
      List.iter Rig.Point.wait first;
      print_endline "busy";
      let rec go prev =
        if !stop || Rig_clock.now () > deadline then
          List.iter Rig.Point.wait prev
        else begin
          let next = List.map submit subs in
          List.iter Rig.Point.wait prev;
          go next
        end
      in
      go second

(* Ends [child]: SIGTERM, then SIGKILL if it has not exited after
   [reap_seconds]. *)
let reap_seconds = 5.

let reap child =
  (try Unix.kill child Sys.sigterm with Unix.Unix_error _ -> ());
  let deadline = Rig_clock.now () + Float.to_int (reap_seconds *. 1e9) in
  let rec go () =
    match Unix.waitpid [ WNOHANG ] child with
    | 0, _ when Rig_clock.now () < deadline ->
        Unix.sleepf 0.01;
        go ()
    | 0, _ ->
        (try Unix.kill child Sys.sigkill with Unix.Unix_error _ -> ());
        snd (Unix.waitpid [] child)
    | _, status -> status
  in
  go ()

(* Counts beside another process of the test: with the child's VMID while it
   runs nothing, then with this process's while the child keeps the GPU
   busy. *)
let counts_beside () =
  if S.driverless () then skip ~reason:"amdgpu does not hold the GPU" ();
  steadily @@ fun t ->
  let p = image ~of_:counts_code t in
  let child_in, to_child = Unix.pipe ~cloexec:true ()
  and from_child, child_out = Unix.pipe ~cloexec:true () in
  let child =
    Unix.create_process Sys.executable_name
      [| Sys.executable_name; busy_child; "1" |]
      child_in child_out Unix.stderr
  in
  Unix.close child_in;
  Unix.close child_out;
  let ic = Unix.in_channel_of_descr from_child
  and oc = Unix.out_channel_of_descr to_child in
  let ended = ref None in
  let end_child () =
    match !ended with
    | Some status -> status
    | None ->
        close_out_noerr oc;
        let status = reap child in
        ended := Some status;
        status
  in
  let finally () =
    (try ignore (end_child ()) with Unix.Unix_error _ -> ());
    close_in_noerr ic
  in
  Fun.protect ~finally @@ fun () ->
  let theirs =
    match Scanf.sscanf (input_line ic) "ready %d" Fun.id with
    | v -> v
    | exception (End_of_file | Scanf.Scan_failure _ | Failure _) ->
        fail "the child did not say ready"
  in
  equal (list int) ~msg:"the child's VMID, while it runs nothing"
    [ 0; 0; 0 ]
    (undisturbed (count t p ~vmid:theirs ~groups:64 ~k:10 ()));
  output_string oc "go\n";
  flush oc;
  (match input_line ic with
  | "busy" -> ()
  | line -> failf "the child said %S" line
  | exception End_of_file -> fail "the child did not say busy");
  let results =
    List.concat_map
      (fun (groups, k) ->
        List.init reps (fun i ->
            ( strf "%d groups, k %d, run %d" groups k (i + 1),
              expected ~groups ~k,
              undisturbed (count t p ~groups ~k ()) )))
      [ (64, 10); (1024, 100); (8192, 1000) ]
  in
  let running =
    match Unix.waitpid [ WNOHANG ] child with
    | 0, _ -> true
    | _, status ->
        ended := Some status;
        false
  in
  let status = end_child () in
  equal bool ~msg:"the child ran throughout" true running;
  List.iter (fun (msg, want, got) -> equal (list int) ~msg want got) results;
  match status with
  | WEXITED 0 -> ()
  | WEXITED c -> failf "the child exited %d" c
  | WSIGNALED n | WSTOPPED n -> failf "the child stopped on signal %d" n

(* The busy child on [devices] devices, started and busy: its VMID, and its
   end. *)
let busy_beside ~devices =
  let child_in, to_child = Unix.pipe ~cloexec:true ()
  and from_child, child_out = Unix.pipe ~cloexec:true () in
  let child =
    Unix.create_process Sys.executable_name
      [| Sys.executable_name; busy_child; string_of_int devices |]
      child_in child_out Unix.stderr
  in
  Unix.close child_in;
  Unix.close child_out;
  let ic = Unix.in_channel_of_descr from_child
  and oc = Unix.out_channel_of_descr to_child in
  let ended = ref false in
  let end_child () =
    if not !ended then begin
      ended := true;
      close_out_noerr oc;
      ignore (reap child);
      close_in_noerr ic
    end
  in
  match Scanf.sscanf (input_line ic) "ready %d" Fun.id with
  | vmid ->
      output_string oc "go\n";
      flush oc;
      (match input_line ic with
      | "busy" -> ()
      | line ->
          end_child ();
          failf "the child said %S" line
      | exception End_of_file ->
          end_child ();
          fail "the child did not say busy");
      (vmid, end_child)
  | exception (End_of_file | Scanf.Scan_failure _ | Failure _) ->
      end_child ();
      fail "the child did not say ready"

(* A load that preempts a counting queue. Through amdgpu on Linux 6.12 a
   gfx1201 runs 4 compute queues of all processes at once, and the busy
   child's, with the one that counts, are 5 with work. A launch of [valu]
   over 8192 groups at [preempted_k] takes about a second beside them. Where
   the GPU runs more queues at once, [counts_preempted] fails as it would if
   SQ_WAVES_SAVED counted nothing. *)
let busy_devices = 4
let preempted_k = 262_144

(* Counts while another process keeps [busy_devices] compute queues busy:
   the GPU preempts each count and saves some of its waves, which
   SQ_WAVES_SAVED counts and SQ_WAVES counts again as their restores
   start. *)
let counts_preempted () =
  if S.driverless () then skip ~reason:"amdgpu does not hold the GPU" ();
  steadily @@ fun t ->
  let p = image ~of_:counts_code t in
  let _, end_child = busy_beside ~devices:busy_devices in
  Fun.protect ~finally:end_child @@ fun () ->
  let groups = 8192 in
  for i = 1 to reps do
    match sums (fst (count t p ~groups ~k:preempted_k ())) with
    | [ waves; _; saved ] ->
        let msg = strf "run %d" i in
        greater int ~msg:(msg ^ ": SQ_WAVES_SAVED") ~than:0 saved;
        equal int
          ~msg:(msg ^ ": SQ_WAVES, the waves launched and those restored")
          ((2 * groups) + saved)
          waves
    | _ -> fail "three counters"
  done

(* A trace of each engine that runs work, around a launch of [valu]: its length
   within the window, its waves and its clock. Over PCI, the path that offers
   traces. The windows may be write-combined, so the loads from them follow a
   fence. *)
let traced_launch () =
  tracing @@ fun t ->
  gfx1201_only t;
  let tr = buffers t in
  let c = A.capability t.g in
  let p = image ~of_:counts_code t in
  H.write tr.ends_host (String.make (4 * tr.engines) '\xff');
  let start =
    Thread_trace.start c.gpu ~wgps:c.wgps ~size:tr.window ~address:tr.buffers
  and stop = Thread_trace.stop c.gpu ~wgps:c.wgps ~address:tr.ends in
  let fn = Option.get (Rig.Image.resolve p "valu") in
  let b0 = Rig.Buffer.create Rig.host (String.length start)
  and b1 = Rig.Buffer.create Rig.host (String.length stop) in
  Rig.Buffer.blit_from_string start 0 b0 0 (String.length start);
  Rig.Buffer.blit_from_string stop 0 b1 0 (String.length stop);
  let s =
    Sub.make t.d [| Sub.words b0; Sub.launch fn ~params:8; Sub.words b1 |]
  in
  let v = launch_args ~groups:(1024, 1, 1) ~threads:(threads, 1, 1) 8 in
  Bytes.set_int32_le v.Sub.params 0 1l;
  Rig.Point.wait (Rig.submit s ~buffers:[||] ~args:[| v |]);
  H.fence_loads ();
  for e = 0 to tr.engines - 1 do
    if Array.exists (( <> ) 0) c.wgps.(e) then begin
      let w =
        Int32.to_int (String.get_int32_le (H.read (tr.ends_host + (4 * e)) 4) 0)
        land 0xffff_ffff
      in
      let n =
        Thread_trace.length c.gpu ~buffer:(tr.buffers + (e * tr.window)) w
      in
      let msg = strf "engine %d" e in
      at_least int ~msg ~than:0 n;
      at_most int ~msg ~than:tr.window n;
      let trace = H.read (tr.buffers_host + (e * tr.window)) n in
      greater int ~msg ~than:0 (List.length (Thread_trace.waves c.gpu trace));
      is_some ~msg (Thread_trace.clock c.gpu trace)
    end
  done

let counters =
  group "counters"
    [
      test
        "a launch between Counter.start and Counter.stop on an idle GPU counts \
         its waves and VALU instructions, filtered by the word that a kernel \
         of the process or the host stores"
        counts_idle;
      test "a processor's count saturates at 2^32 - 1" saturates;
      test
        "another process's VMID counts none of this process's waves, and this \
         process's counts stay exact while that process keeps the GPU busy"
        counts_beside;
      test
        "a count the GPU preempts beside another process's busy queues \
         counts its saved waves, and their restores as waves"
        counts_preempted;
      test
        "a launch between Thread_trace.start and stop traces each engine that \
         runs work"
        traced_launch;
    ]

(* Measures: a device that counts around each timed launch *)

module Prof = Rig.Profile
module G = Rig_program

(* Submits a launch of [valu] for each [(groups, k)], in one submission. *)
let submit_valu (t : gpu) p launches =
  let fn = Option.get (Rig.Image.resolve p "valu") in
  let s =
    Sub.make t.d
      (Array.of_list (List.map (fun _ -> Sub.launch fn ~params:8) launches))
  in
  let values (groups, k) =
    let v = launch_args ~groups:(groups, 1, 1) ~threads:(threads, 1, 1) 8 in
    Bytes.set_int32_le v.Sub.params 0 (Int32.of_int k);
    v
  in
  Rig.submit s ~buffers:[||] ~args:(Array.of_list (List.map values launches))

(* The events a profile holds of [f]'s work, once it is done. *)
let profiled f = snd (Prof.take (fun () -> Rig.Point.wait (f ())))

(* Each [Counters] event's counters, summed over their places, ordered by
   start; and the runs [Unmeasured] events count. *)
let measures events =
  let counted =
    List.filter_map
      (function
        | Prof.Counters c ->
            Some
              ( c.start,
                List.map
                  (fun (n, v) -> (n, Array.fold_left ( + ) 0 v))
                  c.counters )
        | _ -> None)
      events
  in
  let unmeasured =
    List.fold_left
      (fun a -> function Prof.Unmeasured u -> a + u.runs | _ -> a)
      0 events
  in
  (List.map snd (List.stable_sort (fun (a, _) (b, _) -> compare a b) counted),
   unmeasured)

let exact ~groups ~k =
  [
    ("SQ_WAVES", 2 * groups);
    ("SQ_WAVES_SAVED", 0);
    ("SQ_INSTS_VALU", 2 * groups * 16 * k);
  ]

let counts = list (pair string int)

(* The values of counter [n] on [gpu], one per place its layout counts it
   in. *)
let values gpu n =
  match Counter.layout gpu [ n ] with
  | Ok l -> l.bytes / 8
  | Error why -> fail why

(* 1. A launch on an idle GPU, measured. *)
let launch_sizes =
  Gen.(
    with_pp
      (fun ppf (g, k) -> Format.fprintf ppf "(%d groups, k %d)" g k)
      (pair
         (frequency
            [ (3, constant 1); (2, of_list [ 7; 64; 1024 ]); (3, constant 8192) ])
         (frequency
            [ (3, constant 1); (2, of_list [ 3; 10; 100 ]); (3, constant 1000) ])))

let measured_launch (groups, k) =
  cover "one group" (groups = 1);
  cover "8192 groups" (groups = 8192);
  cover "k 1" (k = 1);
  cover "k 1000" (k = 1000);
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let events = profiled (fun () -> submit_valu t p [ (groups, k) ]) in
  let counted, unmeasured = measures events in
  equal int ~msg:"unmeasured runs" 0 unmeasured;
  equal (list counts) ~msg:"the launch's counts" [ exact ~groups ~k ] counted;
  List.iter
    (function
      | Prof.Counters c ->
          equal string ~msg:"its function" "valu" c.name;
          List.iter
            (function
              | Prof.Work w ->
                  at_least int ~msg:"its start, within the work" ~than:w.start
                    c.start;
                  at_most int ~msg:"its stop, within the work" ~than:w.stop
                    c.stop
              | _ -> ())
            events;
          at_most int ~msg:"its start" ~than:c.stop c.start;
          equal (list (pair string int))
            ~msg:"its values, one per place"
            (List.map (fun (n, v) -> (n, Array.length v)) c.counters)
            (List.map
               (fun (n, _) -> (n, values (A.capability t.g).gpu n))
               c.counters)
      | _ -> ())
    events

(* 2. A count that saturates: some processor's SQ_INSTS_VALU passes 2^32 - 1
   when the processors' average is 5/4 of it. *)
let saturated () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let groups = 8192 and places = 32 in
  let k = 5 * places * (1 lsl 32) / 4 / (2 * groups * 16) in
  let counted, unmeasured =
    measures (profiled (fun () -> submit_valu t p [ (groups, k) ]))
  in
  equal (list counts) ~msg:"counts" [] counted;
  equal int ~msg:"unmeasured runs" 1 unmeasured

(* 3. A bracket that loads another process's filter, as after a move of the
   VMID: the GPU counts that process's waves that start under it. *)
let stale_filter () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let c = A.capability t.g in
  let theirs, end_child = busy_beside ~devices:1 in
  Fun.protect ~finally:end_child @@ fun () ->
  let small = (64, 10) in
  let each launches =
    measures (profiled (fun () -> submit_valu t p launches))
  in
  let check msg (counted, _) =
    List.iter (equal counts ~msg (exact ~groups:64 ~k:10)) counted
  in
  let before = each [ small ] in
  equal (pair (list counts) int) ~msg:"before" ([ exact ~groups:64 ~k:10 ], 0)
    before;
  A.stale_filter t.g (Counter.filter c.gpu ~vmid:theirs);
  let stale = each [ small; small ] in
  equal (pair (list counts) int) ~msg:"the stale bracket and the one after"
    ([], 2) stale;
  let beside = List.init 20 (fun _ -> each [ small ]) in
  List.iter (check "beside the child") beside;
  end_child ();
  let rec clean n =
    let r = each [ small ] in
    check "after the child" r;
    if fst r = [] && n > 0 then clean (n - 1) else r
  in
  equal (pair (list counts) int) ~msg:"once a drain reads nothing"
    ([ exact ~groups:64 ~k:10 ], 0)
    (clean 50)

(* A child process that, on "go", opens its own device of GPU 0 and says
   "opened" with the host's clock before and after the open, runs [work] on
   it and says "done" with the interval [work] answers, then waits for the
   end of its input. *)
let newcomer_child = "--newcomer"
let counter_child = "--count-beside"

let newcomer work =
  match input_line stdin with
  | exception End_of_file -> ()
  | line when line <> "go" -> ()
  | _ ->
      let before = Rig_clock.now () in
      S.with_ @@ fun t ->
      print_endline (strf "opened %d %d" before (Rig_clock.now ()));
      let p = image ~of_:counts_code t in
      let start, stop = work t p in
      print_endline (strf "done %d %d" start stop);
      (try ignore (input_line stdin) with End_of_file -> ())

(* The interval the first [Work] of [events] ran in. *)
let worked events =
  List.find_map
    (function Prof.Work w -> Some (w.start, w.stop) | _ -> None)
    events

(* The work of [counter_child]: a count of its own, Counter.start and
   Counter.stop around a launch, and the interval its submission ran in. *)
let count_beside t p =
  let _, events = Prof.take (fun () -> ignore (count t p ~groups:1 ~k:1 ())) in
  match worked events with
  | Some w -> w
  | None -> failwith "the count recorded no Work"

let spawn mode =
  let child_in, to_child = Unix.pipe ~cloexec:true ()
  and from_child, child_out = Unix.pipe ~cloexec:true () in
  let child =
    Unix.create_process Sys.executable_name
      [| Sys.executable_name; mode |]
      child_in child_out Unix.stderr
  in
  Unix.close child_in;
  Unix.close child_out;
  (child, Unix.in_channel_of_descr from_child, Unix.out_channel_of_descr to_child)

(* Host pages KFD maps for [g], then unmapped and the mapping freed: KFD
   evicts every queue of the process and restores them. *)
let evict_bytes = 1 lsl 20

let evict g =
  let pages = H.pages evict_bytes in
  let m = Option.get (maps (A.map_host g pages evict_bytes)) in
  H.free_pages pages evict_bytes;
  A.free g m

let long = (8192, 300_000)

(* The interval a child said after [word]. *)
let said ic word =
  let line =
    try input_line ic
    with End_of_file -> failf "the child did not say %s" word
  in
  match Scanf.sscanf line "%s %d %d%!" (fun w a b -> (w, a, b)) with
  | w, a, b when w = word -> (a, b)
  | _ | (exception (Scanf.Scan_failure _ | Failure _ | End_of_file)) ->
      failf "the child said %S, expected %s" line word

(* The interval [start, stop] lies inside [outer], times of the host's
   clock. *)
let inside msg (start, stop) ~outer:(from, until) =
  greater int ~msg:(msg ^ ": start after the long launch's") ~than:from start;
  less int ~msg:(msg ^ ": end before the long launch's") ~than:until stop

(* A long launch measured while a child process, 50 ms in, opens its device
   and runs [mode]'s work; with [churn], evictions of this process's queues
   meanwhile, 20. A short launch goes first, after the child is spawned:
   spawning a process, even one that never opens a GPU, holds this
   process's queues for about 100 ms, which would start the long launch
   after the child's work. Then 30 short launches. Every count is exact or
   unmeasured. Answers the long launch's events and the interval its work
   ran in, and the intervals of the child's open and of its work. *)
let beside_newcomer t ~mode ~churn =
  let p = image ~of_:counts_code t in
  let child, ic, oc = spawn mode in
  Fun.protect ~finally:(fun () ->
      close_out_noerr oc;
      ignore (reap child);
      close_in_noerr ic)
  @@ fun () ->
  ignore (profiled (fun () -> submit_valu t p [ (64, 10) ]));
  let opened = ref (0, 0) and theirs = ref (0, 0) in
  let events =
    profiled (fun () ->
        let pt = submit_valu t p [ long ] in
        Unix.sleepf 0.05;
        output_string oc "go\n";
        flush oc;
        for _ = 1 to (if churn then 20 else 0) do
          evict t.g
        done;
        opened := said ic "opened";
        theirs := said ic "done";
        pt)
  in
  let launch =
    match worked events with
    | Some w -> w
    | None -> fail "the long launch recorded no Work"
  in
  List.iter
    (equal counts ~msg:"the long launch" (exact ~groups:8192 ~k:300_000))
    (fst (measures events));
  for _ = 1 to 30 do
    let counted, _ =
      measures (profiled (fun () -> submit_valu t p [ (64, 10) ]))
    in
    List.iter (equal counts ~msg:"a short launch" (exact ~groups:64 ~k:10))
      counted
  done;
  (events, launch, !opened, !theirs)

(* 4. A newcomer's queue starting while this process's queues are evicted,
   which moved this process's VMID in 9 of 10 runs: no count is wrong,
   whether the VMID moved or not. The evictions' restores alone leave the
   long launch unmeasured through SQ_WAVES, so the filter comparison and
   the drain are test 3's and test 12's to check. *)
let newcomer_beside () =
  measuring @@ fun t ->
  let _, launch, opened, _ =
    beside_newcomer t ~mode:newcomer_child ~churn:true
  in
  inside "the child's open" opened ~outer:launch

(* 5. Another process starts and stops counting while the long launch's
   waves start: its start resets the counters and filters its own VMID, and
   its stop stops them. *)
let counting_beside () =
  measuring @@ fun t ->
  let events, launch, _, counting =
    beside_newcomer t ~mode:counter_child ~churn:false
  in
  inside "the child's count" counting ~outer:launch;
  equal (pair (list counts) int) ~msg:"the long launch" ([], 1)
    (measures events)

(* 6. Opens refused. *)
let measure_open_child = "--measure-open"

(* The child of [refused_opens] and [reopened]: tries to open GPU 0 to
   measure, and says "opened", then stops the device, or says why not. *)
let measure_open () =
  match open_measured measured with
  | Ok t ->
      print_endline "opened";
      Rig.close t.d
  | Error why -> print_endline why

(* A child of [measure_open], started: its pid and what it said. A wait for its
   line that the test's timeout ends kills the child. *)
let measure_open_beside () =
  let from_child, child_out = Unix.pipe ~cloexec:true () in
  let child =
    Unix.create_process Sys.executable_name
      [| Sys.executable_name; measure_open_child |]
      Unix.stdin child_out Unix.stderr
  in
  Unix.close child_out;
  let ic = Unix.in_channel_of_descr from_child in
  Fun.protect ~finally:(fun () -> close_in_noerr ic) @@ fun () ->
  Rig_support.reaping child @@ fun () ->
  let said = try input_line ic with End_of_file -> "" in
  (child, said)

let refused_opens () =
  let gpu = measured_gpu () in
  let refused counters =
    match open_measured counters with
    | Ok t ->
        Rig.close t.d;
        failf "opened to measure %s" (String.concat ", " counters)
    | Error why -> why
  in
  let names = Counter.names gpu in
  let block n =
    match Counter.layout gpu [ n ] with
    | Ok { counters = [ c ]; _ } -> c.block
    | _ -> ""
  in
  let always = [ "SQ_WAVES"; "SQ_WAVES_SAVED" ] in
  let sq =
    List.filter (fun n -> block n = "SQ" && not (List.mem n always)) names
  in
  let gl2c = List.find (fun n -> block n = "GL2C") names in
  contains ~msg:"an unknown counter" ~sub:"SQ_FOO" (refused [ "SQ_FOO" ]);
  contains ~msg:"a GL2C counter" ~sub:gl2c (refused [ gl2c ]);
  contains
    ~msg:"more than 4 SQ counters, SQ_WAVES and SQ_WAVES_SAVED two of them"
    ~sub:"at most 4"
    (refused (List.filteri (fun i _ -> i < 3) sq));
  (match open_measured (List.filteri (fun i _ -> i < 2) sq) with
  | Ok t -> Rig.close t.d
  | Error why ->
      failf "4 SQ counters, SQ_WAVES and SQ_WAVES_SAVED two of them: %s" why);
  ( S.with_ @@ fun _ ->
    contains ~msg:"beside a plain device" ~sub:"another device"
      (refused measured) );
  ( measuring @@ fun _ ->
    match Rig.open_ (S.gpu ()) with
    | Ok d ->
        Rig.close d;
        fail "a plain device opened beside a measuring one"
    | Error why ->
        contains ~msg:"a plain device beside" ~sub:"measures counters" why );
  (* A child process asks for the GPU's stable power state while this process's
     measuring device holds it. *)
  measuring @@ fun _ ->
  let child, said = measure_open_beside () in
  ignore (reap child);
  contains ~msg:"another process's stable state" ~sub:held said

(* 10. The stable power state, held while a measuring device is open and
   given back at its stop, then an open just after a stop in this process, and
   one just after a child process stopped its device and exited. Giving it back
   sets the level to auto, where amdgpu's file can be read. *)
let reopened () =
  ignore (measured_gpu ());
  let before = level () in
  measuring (fun _ ->
      if Option.is_some before then
        equal (option string) ~msg:"the level while the device is open"
          (Some "profile_standard") (level ()));
  if Option.is_some before then
    equal (option string) ~msg:"the level once the measuring device stopped"
      (Some "auto") (level ());
  let reopen msg =
    match open_measured measured with
    | Ok t -> Rig.close t.d
    | Error why -> failf "%s: %s" msg why
  in
  reopen "an open just after a stop";
  let child, said = measure_open_beside () in
  (* The child stops its device, then exits of itself. *)
  ignore (Rig_support.reaping child (fun () -> Unix.waitpid [] child));
  equal string ~msg:"the child's open" "opened" said;
  reopen "an open just after the child's exit"

(* 9. Records past the first segment, and values past the stamp slots. *)
let many_launches () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let sizes n = List.init n (fun i -> (1 + (i mod 7), 1 + (i mod 13))) in
  let want n = List.map (fun (groups, k) -> exact ~groups ~k) (sizes n) in
  let segment = A.segment t.g in
  let counted, unmeasured =
    measures (profiled (fun () -> submit_valu t p (sizes 2000)))
  in
  equal int ~msg:"unmeasured in one submission" 0 unmeasured;
  equal (list counts) ~msg:"2000 launches in one submission" (want 2000)
    counted;
  greater int ~msg:"the segment grew" ~than:segment (A.segment t.g);
  let n = 5000 in
  let _, events =
    Prof.take (fun () ->
        let points = List.map (fun l -> submit_valu t p [ l ]) (sizes n) in
        List.iter Rig.Point.wait points)
  in
  let counted, unmeasured = measures events in
  equal int ~msg:"unmeasured over 5000 values" 0 unmeasured;
  equal (list counts) ~msg:"5000 values of one launch each" (want n) counted

(* 8. Two profiles taken at once, by two domains, each hold every launch. *)
let two_profiles () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let n = 50 in
  let started = Atomic.make 0 and submitted = Atomic.make false in
  let take () =
    snd
      (Prof.take (fun () ->
           Atomic.incr started;
           while not (Atomic.get submitted) do
             Domain.cpu_relax ()
           done))
  in
  let other = Domain.spawn take in
  let mine =
    Domain.spawn (fun () ->
        while Atomic.get started < 1 do
          Domain.cpu_relax ()
        done;
        take ())
  in
  while Atomic.get started < 2 do
    Domain.cpu_relax ()
  done;
  let points = List.init n (fun _ -> submit_valu t p [ (64, 10) ]) in
  List.iter Rig.Point.wait points;
  Atomic.set submitted true;
  let want = (List.init n (fun _ -> exact ~groups:64 ~k:10), 0) in
  equal (pair (list counts) int) ~msg:"the first profile" want
    (measures (Domain.join other));
  equal (pair (list counts) int) ~msg:"the second profile" want
    (measures (Domain.join mine))

(* 7. A program's loop: its one submission runs once per trip, trip [i]
   launching [valu] over 64 groups with [k = i + 1], the trip read from the
   run's ints. *)
let program_loop () =
  measuring @@ fun t ->
  let trips = 5 and groups = 64 in
  let fixed n = { G.add = n; terms = [||] } in
  let k = { G.at = 0; width = W32; value = { add = 1; terms = [| (0, 1) |] } } in
  let launch =
    G.Launch
      {
        image = 0;
        name = "valu";
        label = "valu";
        params = String.make 8 '\000';
        scalars = [| k |];
        refs = [||];
        groups = (fixed groups, fixed 1, fixed 1);
        threads = (fixed threads, fixed 1, fixed 1);
        shared = fixed 0;
      }
  in
  let description =
    {
      G.devices = [| Rig.arch t.d |];
      memory = [||];
      images =
        [|
          { G.device = 0; binary = (Lazy.force counts_code).binary };
        |];
      inputs = [||];
      ints = 1;
      steps =
        [|
          G.Loop
            {
              trips = fixed trips;
              trip = Some 0;
              flag = None;
              body = [| G.Submit { device = 0; parts = [| launch |] } |];
            };
        |];
    }
  in
  let p =
    require_ok ~pp:Format.pp_print_string (G.load description [| t.d |])
  in
  let frame = { G.inputs = [||]; ints = [||] } in
  let events =
    snd (Prof.take (fun () -> Array.iter Rig.Point.wait (G.run p frame)))
  in
  equal (pair (list counts) int) ~msg:"one Counters per trip, each its own k"
    (List.init trips (fun i -> exact ~groups ~k:(i + 1)), 0)
    (measures events)

(* 11. A measuring open of the GPU with other counters, while one is open. *)
let other_counters () =
  measuring @@ fun _ ->
  match
    Rig.open_
      (Rig_amd_amdgpu.gpu ~measure:{ counters = [ "SQ_WAVE_CYCLES" ] } 0)
  with
  | Ok _ -> fail "a second measuring device opened with other counters"
  | Error why ->
      contains ~msg:"the second open's error" ~sub:"measures counters" why

(* 12. A drain whose filter word differs from its value's first launch's:
   the VMID moved again during the drain, so the value is unmeasured and
   the device stays marked until a drain reads nothing under the filter its
   launch loads. VMID 15's filter, which [stale_filter] forces, stands for
   the old VMID. *)
let drain_moved () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let c = A.capability t.g in
  let small = (64, 10) in
  let each launches =
    measures (profiled (fun () -> submit_valu t p launches))
  in
  let old = Counter.filter c.gpu ~vmid:15 in
  A.stale_filter t.g old;
  equal (pair (list counts) int) ~msg:"a launch under another filter" ([], 1)
    (each [ small ]);
  A.stale_filter t.g old;
  equal (pair (list counts) int)
    ~msg:"a value whose drain stored another filter word" ([], 1)
    (each [ small ]);
  let rec clean n =
    let r = each [ small ] in
    List.iter (equal counts ~msg:"after" (exact ~groups:64 ~k:10)) (fst r);
    if fst r = [] && n > 0 then clean (n - 1) else r
  in
  equal (pair (list counts) int) ~msg:"once a drain reads nothing"
    ([ exact ~groups:64 ~k:10 ], 0)
    (clean 50)

(* 13. Launches measured while another process keeps [busy_devices] compute
   queues busy: the GPU preempts them, and each is unmeasured or exact. *)
let measured_preempted () =
  measuring @@ fun t ->
  let p = image ~of_:counts_code t in
  let _, end_child = busy_beside ~devices:busy_devices in
  Fun.protect ~finally:end_child @@ fun () ->
  let groups = 8192 and k = preempted_k in
  let counted, unmeasured =
    measures
      (profiled (fun () ->
           submit_valu t p (List.init reps (fun _ -> (groups, k)))))
  in
  List.iter (equal counts ~msg:"a measured launch" (exact ~groups ~k)) counted;
  greater int ~msg:"unmeasured launches" ~than:0 unmeasured

let measures_group =
  group "measures"
    [
      prop ~count:40
        "a measured launch on an idle GPU has one Counters event of its own \
         waves and VALU instructions"
        launch_sizes measured_launch;
      test "a launch whose count saturates is unmeasured" saturated;
      test
        "a bracket under another process's filter, and every launch until a \
         drain reads nothing, is unmeasured, and no count is wrong"
        stale_filter;
      test
        "an open to measure refuses unknown, non-SQ and too many counters, \
         another device of the GPU, and another process's stable state"
        refused_opens;
      test
        "launches past the first segment, and values past the stamp slots, \
         are each measured exactly"
        many_launches;
      test "two profiles taken at once each hold every launch's counters"
        two_profiles;
      test "a program's loop of 5 trips has one Counters event per trip"
        program_loop;
      test
        "a measuring open of the GPU with other counters than the open \
         one's is refused"
        other_counters;
      test
        "a value whose drain stored another filter word than its launch is \
         unmeasured, until a drain reads nothing"
        drain_moved;
      test
        "the stable power state is held while a measuring device is open and \
         given back at its stop, and an open to measure succeeds just after, \
         in this process or after one that exited"
        reopened;
      test
        "launches during and after another process's queue starts while \
         this process's are evicted are each exact or unmeasured"
        newcomer_beside;
      test
        "a launch during which another process counts is unmeasured"
        counting_beside;
      test
        "launches the GPU preempts beside another process's busy queues are \
         each exact or unmeasured, and some are unmeasured"
        measured_preempted;
    ]

let () =
  if Array.length Sys.argv = 3 && Sys.argv.(1) = busy_child then begin
    busy (int_of_string Sys.argv.(2));
    exit 0
  end;
  if Array.length Sys.argv = 2 && Sys.argv.(1) = measure_open_child then begin
    measure_open ();
    exit 0
  end;
  if Array.length Sys.argv = 2 && Sys.argv.(1) = newcomer_child then begin
    newcomer (fun t p ->
        let at = Rig_clock.now () in
        ignore (submit_valu t p [ (256, 6_000_000) ]);
        (at, at));
    exit 0
  end;
  if Array.length Sys.argv = 2 && Sys.argv.(1) = counter_child then begin
    newcomer count_beside;
    exit 0
  end;
  if Array.length Sys.argv = 2 && Sys.argv.(1) = dma_child then
    exit
      (match exports_bus () with
      | () -> 0
      | exception e ->
          prerr_endline (Printexc.to_string e);
          1);
  exit
    (Windtrap.run "rig_amd"
       [
         dma;
         gpus;
         capacity;
         misuse;
         images;
         entries;
         room;
         growth;
         work;
         code;
         launching;
         waits;
         two;
         traces;
         counters;
         measures_group;
         rings;
         memory;
         queue_order;
         timeline;
       ])
