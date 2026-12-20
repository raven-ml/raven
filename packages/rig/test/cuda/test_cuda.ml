(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module C = Rig_cuda
module S = Rig_cuda_support
module H = Rig_gpu_support.Host

let maps = Rig_gpu_support.mapped

let strf = Printf.sprintf

(* The function an entry answered, which the test needs. *)
let found : Rig_edge.entry_answer -> Rig_edge.entry = function
  | Entry e -> e
  | Absent -> fail "no such function"
  | Refused why -> failwith why
  | No_memory n -> failf "no memory for %d bytes" n

(* The code of the function an entry answered, if it answered one. *)
let code_of : Rig_edge.entry_answer -> int option = function
  | Entry e -> Some e.code
  | Absent | Refused _ | No_memory _ -> None

let watchdog = 17 (* CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT *)
let l2_cache_size = 38 (* CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE *)
let multiprocessor_count = 16 (* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT *)
let second = 1_000_000_000
let address r = Option.get (C.locate r).address
let host r = Option.get (C.locate r).host
let still = Rig_gpu_support.still
let word g = host (C.facts g).word

module B = Rig.Buffer

(* The reason of the loss [f ()] raises. *)
let lost f =
  match f () with _ -> failf "no loss" | exception Rig.Lost (_, why) -> why

(* Opening *)

let gpu_once () =
  let t = S.open_ () in
  let e = require_error (Rig_gpu_support.opened (C.gpu 0)) in
  contains ~sub:"open" e;
  S.close t;
  C.stop (require_ok (Rig_gpu_support.opened (C.gpu 0))) ~fault:None

(* The scheduling of a context, the three low bits of its flags, and CUDA's
   values of it (cuDevicePrimaryCtxSetFlags). *)
let scheduling_bits = 0x07

let schedulings =
  [
    ("CU_CTX_SCHED_AUTO", 0x00);
    ("CU_CTX_SCHED_SPIN", 0x01);
    ("CU_CTX_SCHED_YIELD", 0x02);
    ("CU_CTX_SCHED_BLOCKING_SYNC", 0x04);
  ]

(* An open finds the primary context's flags with the scheduling [s], as
   another library set them, and leaves them. The flags are the process's,
   so the case sets back those it found, whatever happens. *)
let keeps_scheduling (_, s) =
  let found = S.with_driver (fun _ -> S.context_flags ()) in
  Fun.protect ~finally:(fun () -> S.set_context_flags found) @@ fun () ->
  S.set_context_flags ((found land lnot scheduling_bits) lor s);
  let before = S.context_flags () in
  equal ~msg:"the scheduling set" int s (before land scheduling_bits);
  S.with_driver ignore;
  equal ~msg:"the flags after the open" int before (S.context_flags ())

(* The test's executable, run with [unloadable], prints what count and GPU
   0's make answer. *)
let unloadable = "--unloadable"

let print_unloadable () =
  (match C.count () with
  | Ok n -> Printf.printf "%d\n%!" n
  | Error why -> Printf.printf "Error %s\n%!" why);
  match Rig_gpu_support.opened (C.gpu 0) with
  | Ok _ -> print_string "opened"
  | Error why -> print_string why

(* count and make in a process whose search path finds no CUDA library that
   loads, whatever the machine installed: each is an error naming the
   library. *)
let test_unloadable () =
  let names, var =
    (* Linux stops at the empty library. macOS keeps looking, but has no other
       CUDA library to find. *)
    match Rig_support.system with
    | Linux -> ([ "libcuda.so.1"; "libcuda.so" ], "LD_LIBRARY_PATH")
    | Macos -> ([ "libcuda.dylib" ], "DYLD_LIBRARY_PATH")
    | Other when Sys.win32 ->
        skip ~reason:"Windows searches its system directory before PATH" ()
    | Other -> skip ~reason:"unknown CUDA library search path" ()
  in
  let dir = temp_dir () in
  List.iter
    (fun n -> Out_channel.with_open_bin (Filename.concat dir n) ignore)
    names;
  let path =
    match Sys.getenv_opt var with Some p -> dir ^ ":" ^ p | None -> dir
  in
  setenv var (Some path);
  let out = Rig_support.child_output [ unloadable ] in
  match String.split_on_char '\n' out with
  | [ count; why ] ->
      starts_with ~msg:"count" ~prefix:"Error " count;
      contains ~msg:"count's error" ~sub:(List.hd names) count;
      contains ~msg:"make's error" ~sub:(List.hd names) why
  | _ -> failf "the child printed %S" out

(* Where CUDA lists its GPUs, buses is one address per GPU, in the form
   /sys/bus/pci names them, and on Linux each is there; where it cannot, both
   answer the same error. *)
let buses () =
  match (C.count (), C.buses ()) with
  | Error why, b ->
      equal (result (list string) string) (Error why) b
  | Ok n, Error why -> failf "count is %d, buses is Error %S" n why
  | Ok n, Ok buses ->
      equal ~msg:"one per GPU" int n (List.length buses);
      let hex c = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') in
      let address b =
        match String.split_on_char ':' b with
        | [ domain; bus; slot ] ->
            String.length domain >= 4
            && String.length bus = 2
            && String.length slot = 4
            && slot.[2] = '.'
            && String.for_all hex (domain ^ bus ^ String.sub slot 0 2)
            && slot.[3] >= '0' && slot.[3] <= '7'
        | _ -> false
      in
      let listed b = Sys.file_exists ("/sys/bus/pci/devices/" ^ b) in
      List.iter
        (fun b ->
          satisfies ~claim:"a bus address" string address b;
          if Sys.file_exists "/sys/bus/pci/devices" then
            satisfies ~claim:"a function of /sys/bus/pci" string listed b)
        buses

let opening =
  group "opening"
    [
      test "count never raises" (fun () ->
          ignore (C.count () : (int, string) result));
      test
        "with no CUDA library that loads, count and make are errors naming \
         the library"
        test_unloadable;
      test "buses has a sysfs address per GPU CUDA sees" buses;
      test "names GPU 0 CUDA and GPU i CUDA:i" (fun () ->
          equal (list string)
            [ "CUDA"; "CUDA:1"; "CUDA:7" ]
            (List.map (fun i -> (C.gpu i).name) [ 0; 1; 7 ]));
      test "a negative GPU raises" (fun () ->
          raises_match Exn.invalid_arg (fun () ->
              Rig_gpu_support.opened (C.gpu (-1)));
          raises_match Exn.invalid_arg (fun () -> (C.gpu (-1)).name));
      test "a GPU past the count is an error naming the count" (fun () ->
          let n = Result.value (C.count ()) ~default:0 in
          let e = require_error (Rig_gpu_support.opened (C.gpu n)) in
          contains ~sub:(if n = 0 then "CUDA" else strf "CUDA sees %d" n) e);
      test "a GPU has one device until it is closed" gpu_once;
      cases "an open leaves the context's scheduling as it finds it" ~id:fst
        schedulings keeps_scheduling;
      cases
        "a call inside a lock of its thread's raises naming it, changing \
         nothing"
        ~id:fst
        [
          ("count", fun () () -> ignore (C.count () : (int, string) result));
          ( "buses",
            fun () () -> ignore (C.buses () : (string list, string) result) );
          ( "gpu",
            fun () ->
              let o = C.gpu (Result.value (C.count ()) ~default:0) in
              fun () -> ignore (Rig_gpu_support.opened o : _ result) );
        ]
        (fun (fn, prepare) ->
          let call = prepare () in
          let prefix = strf "Rig_cuda.%s: called from" fn in
          let inside =
            Rig_support.inside_lock @@ fun () ->
            match call () with
            | () -> "ran"
            | exception Invalid_argument why when String.starts_with ~prefix why
              ->
                "refused"
          in
          equal ~msg:"inside the lock" string "refused" inside;
          call ());
    ]

(* Facts *)

let facts () =
  S.with_ @@ fun { g; d; _ } ->
  let f = C.facts g in
  equal int ~msg:"length of the arch" 5 (String.length f.arch);
  starts_with ~prefix:"sm_" f.arch;
  greater int ~than:0 f.budget;
  let runs (q : Rig_edge.queue) =
    let kind : Rig_edge.kind -> string = function
      | Words -> "Words"
      | Fill -> "Fill"
      | Copy -> "Copy"
      | Launch -> "Launch"
    in
    (q.name, List.map kind q.runs)
  in
  equal
    (list (pair string (list string)))
    ~msg:"queues"
    [
      ("COMPUTE:0", [ "Fill"; "Copy"; "Launch" ]); ("COPY:0", [ "Fill"; "Copy" ]);
    ]
    (List.map runs f.queues);
  equal (option int) ~msg:"the copy engine" (Some 1) f.copy_engine;
  equal int ~msg:"alignment" 256 f.alignment;
  equal (option int) ~msg:"the L2's bytes, as CUDA states them"
    (Some (S.attribute l2_cache_size))
    (Rig.cache_bytes d);
  equal (option int) ~msg:"the SMs, as CUDA states them"
    (Some (S.attribute multiprocessor_count))
    (Rig.compute_units d);
  equal bool ~msg:"completion is the store" true (f.completion = Store);
  equal bool ~msg:"waits on words" true f.waits;
  equal bool ~msg:"submit may block" true f.may_block;
  equal (option int) ~msg:"the hang bound" None f.hang_ms;
  equal nativeint ~msg:"the word's handle is its host address"
    (Nativeint.of_int (word g))
    (C.locate f.word).handle;
  equal int ~msg:"the word starts at 0" 0 (S.signaled g)

let symbols () =
  S.with_ @@ fun { g; _ } ->
  let symbol = (C.capability g).symbol in
  let found n = Option.is_some (symbol n) in
  equal (list bool)
    [ true; true; true; false; false ]
    (List.map found
       [
         "cuLaunchKernel";
         "cuMemcpyAsync";
         "cuLaunchHostFunc";
         "cuNoSuchFunction";
         "cuLaunchKernel\000";
       ])

(* rig finds the record the device's facts declare, and none on the host. *)
let declared () =
  S.with_ @@ fun t ->
  (match Rig.capability t.d Rig_cuda_abi.key with
  | Some c -> equal bool ~msg:"the record" true (c == C.capability t.g)
  | None -> fail "no record under the key");
  is_none ~msg:"the host" (Rig.capability Rig.host Rig_cuda_abi.key)

(* The capacity is cuMemGetInfo's pair, whose total starts the budget: its free
   lies between two reads of CUDA's around it, but where another program moves
   it there and back meanwhile. *)
let capacity () =
  S.with_ @@ fun t ->
  let outside () =
    let before = S.free_memory () in
    let c = require_some (Rig.capacity t.d) in
    let after = S.free_memory () in
    equal int ~msg:"the budget" (Rig.budget t.d) c.total;
    let low = Int.min before after and high = Int.max before after in
    Int.max 0 (Int.max (low - c.free) (c.free - high))
  in
  equal int ~msg:"free, outside CUDA's reads by" 0
    (Rig_gpu_support.median outside)

(* The GPU's pool takes memory from CUDA in blocks of 32 MiB, which its
   allocations share, each taking its bytes in multiples of 512 at the pool's
   next free address: [k] buffers count [k] times a buffer's bytes so in the
   device's allocated bytes, rig's own count, and take the whole blocks those
   bytes need of the kernel driver's count of this process's memory, which no
   other program changes. *)
let counts_blocks () =
  S.with_ @@ fun t ->
  let mib = 1 lsl 20 in
  let block = 32 * mib in
  let blocks bytes = (bytes + block - 1) / block * block in
  equal int ~msg:"1 MiB" mib (Rig.allocation t.d mib);
  List.iter
    (fun (n, taken) ->
      equal ~msg:(strf "%d bytes" n) int taken (Rig.allocation t.d n);
      Rig.free_cache t.d;
      let used = Rig_gpu_support.used () and allocated = Rig.allocated t.d in
      let buffer k =
        let b = Rig.Buffer.create t.d n in
        let msg = strf "%d buffers of %d bytes" (k + 1) n in
        let bytes = (k + 1) * taken in
        equal ~msg int bytes (Rig.allocated t.d - allocated);
        equal ~msg:(msg ^ ", by the driver's count") int (blocks bytes)
          (Rig_gpu_support.used () - used);
        b
      in
      let buffers = List.init 4 buffer in
      List.iter (fun b -> ignore (Rig.Buffer.free b : bool)) buffers)
    [
      (1, 512);
      (mib + 4096, mib + 4096);
      ((2 * mib) + 1, (2 * mib) + 512);
      ((8 * mib) + 1, (8 * mib) + 512);
      ((32 * mib) + 1, (32 * mib) + 512);
    ]

let facts =
  group "facts"
    [
      test "states a GPU's facts" facts;
      test "finds the functions a fill calls" symbols;
      test "rig finds its record" declared;
      test "reports cuMemGetInfo's capacity" capacity;
      test "counts an allocation in multiples of 512 of the pool's blocks"
        counts_blocks;
    ]

(* Memory *)

let pattern n seed =
  String.init n (fun i -> Char.chr (((i * 7) + seed) land 255))

let past_memory () =
  S.with_ @@ fun { g; _ } -> is_none (C.alloc g Device (2 * (C.facts g).budget))

(* [write_gpu]'s bytes are in the GPU's memory once it returns, whatever runs on
   CUDA's default stream: a copy on one of rig's streams, which wait for no
   other stream, reads them right after, behind a 50 ms kernel there. *)
let written_on_return () =
  S.with_ @@ fun ({ d; g } as t) ->
  let _, kernel = S.kernels g in
  let flag = require_some (C.alloc g Pinned 8) in
  H.set64 (host flag) 0;
  let n = 64 in
  let src = B.create d n and dst = B.create ~memory:Pinned d n in
  let data = pattern n 11 in
  S.stall (kernel "spin") ~flag:(address flag) ~ns:(second / 20);
  let addresses = Rig.Submission.make ~fixed:[ (src, Read_write) ] d [||] in
  S.write_gpu (Nativeint.of_int (Rig.Submission.address addresses src)) data;
  Rig.Point.wait
    (S.submit t Rig.Submission.[| copy ~src:(Buffer src) ~dst:(Buffer dst) |]);
  equal string ~msg:"the bytes copied" data
    (H.read (H.at dst) n);
  C.free g flag

(* Another function's DMA. The GPU's own function stands for the other one,
   as every machine has it. CUDA exports a dma-buf of an allocation on the
   host's page, where its kernel driver can: an export is [Ok] iff the
   buffer spans an allocation that starts on the page and is a whole number
   of pages, and then lies at offset 0. A buffer that spans no allocation,
   as one rig rounded up, says nothing of it and is skipped. *)
let dma_sizes = [ 1; 4095; 4096; 4097; 8192; 1 lsl 22; (1 lsl 22) + 1 ]

let gpu_fn d =
  let fn = require_some ~msg:"the device's bus" (Rig.bus d) in
  equal ~msg:"GPU 0's function" (option string)
    (List.nth_opt (require_ok (C.buses ())) 0)
    (Some fn);
  fn

let export_law d ~fn memory n =
  let module Dmabuf = Rig_gpu_support.Dmabuf in
  let b = B.create ~memory d n in
  let on_pages = B.phase b H.page = 0 && n mod H.page = 0 in
  match B.dma b ~fn with
  | Error why when String.includes ~affix:"_DMA_BUF_SUPPORTED is false" why ->
      skip ~reason:why ()
  | _ when not (B.spans b) -> ()
  | Error why ->
      equal ~msg:(strf "%d bytes refused: %s" n why) bool false on_pages;
      contains ~msg:"its cause" ~sub:"off the host's page" why
  | Ok (Bus _) -> fail "CUDA gives a dma-buf"
  | Ok (Dmabuf { fd; offset }) -> (
      Fun.protect ~finally:(fun () -> Dmabuf.close fd) @@ fun () ->
      equal ~msg:(strf "%d bytes exported" n) bool true on_pages;
      equal ~msg:"close-on-exec" bool true (Dmabuf.cloexec fd);
      equal ~msg:"its offset" int 0 offset;
      match Dmabuf.size fd with
      | Some bytes -> at_least ~msg:"its bytes" int ~than:n bytes
      | None -> fail "the descriptor is no dma-buf")

let exports () =
  S.with_ @@ fun { d; _ } ->
  let fn = gpu_fn d in
  List.iter (export_law d ~fn Device) dma_sizes;
  List.iter
    (fun fn ->
      match B.dma (B.create d 64) ~fn with
      | Ok _ -> failf "%s reaches the memory" fn
      | Error why -> contains ~msg:fn ~sub:fn why)
    [ "41:00.0"; "ffff:ff:1f.7" ]

(* Page-locked host memory exports only where CUDA says it can, which it
   says apart from GPU memory: a case of its own, so a GPU that refuses it
   still reports the export of its own memory. *)
let exports_pinned () =
  S.with_ @@ fun { d; _ } -> export_law d ~fn:(gpu_fn d) Pinned (1 lsl 22)

let memory =
  group "memory"
    [
      test "an allocation past the GPU's memory is None" past_memory;
      test "write_gpu's bytes are on the GPU when it returns" written_on_return;
      test
        "dma exports an allocation on the host's page as a dma-buf, and \
         refuses another"
        exports;
      test "dma exports page-locked host memory where CUDA says it can"
        exports_pinned;
    ]

(* Host memory *)

(* A copy between a host buffer and the GPU passes through rig's staging
   memory and locks none of the buffer. A borrow of it on the GPU locks it, a
   copy from the borrow runs on the GPU's copy engine from it, and the borrow's
   end unlocks it once the GPU ran that copy, while the buffer lives on: a
   borrow made again locks it again, until its collection. *)
let host_copies () =
  S.with_ @@ fun { d; _ } ->
  let n = 1 lsl 20 in
  let h = B.create Rig.host n and g = B.create d n in
  B.write h Bigarray.char (fun a -> Bigarray.Array1.fill a 'h');
  let locked () = S.locked (H.at h) && S.locked (H.at h + n - 1) in
  B.copy ~src:h ~dst:g;
  B.copy ~src:g ~dst:h;
  equal ~msg:"copies to and from the buffer" bool false (locked ());
  let on_g = require_some (B.borrow d h) in
  equal ~msg:"the borrow" bool true (locked ());
  B.copy ~src:on_g ~dst:g;
  equal ~msg:"the borrow ended" bool true (B.unborrow on_g);
  ignore (B.create d 0);
  equal ~msg:"once the copy ran" bool false (locked ());
  equal ~msg:"the buffer lives" (option string) None (B.dead h);
  (fun () ->
    let again = require_some (B.borrow d h) in
    equal ~msg:"a borrow made again" bool true (locked ());
    B.copy ~src:g ~dst:again)
    ();
  Gc.full_major ();
  Gc.full_major ();
  ignore (B.create d 0);
  equal ~msg:"once collected" bool false (locked ());
  equal ~msg:"the bytes" char 'h'
    (B.read h Bigarray.char (fun a -> Bigarray.Array1.get a (n - 1)))

(* A copy from the GPU into a host buffer returns once its bytes are there,
   as the host moves them out of staging memory last: its point is reached at
   the return. Into a borrow of the buffer the GPU copies directly, and the
   point is the GPU's. *)
let into_host_waits () =
  S.with_ @@ fun { d; _ } ->
  let n = 1 lsl 20 in
  let src = B.create d n and h = B.create Rig.host n in
  B.copy ~src:(B.create Rig.host n) ~dst:src;
  let p = B.submit_copy ~src ~dst:h [| B.row n |] in
  equal ~msg:"a host buffer: reached at the return" (pair bool bool)
    (true, true)
    (Rig.Point.reached p, B.reached h Read_write);
  let on_d = require_some (B.borrow d h) in
  let p = B.submit_copy ~src ~dst:on_d [| B.row n |] in
  equal ~msg:"a borrow: the GPU's point" bool true
    (Option.fold ~none:false ~some:(Rig.equal d) (Rig.Point.device p));
  Rig.Point.wait p

(* Dropped Pinned memory of the GPU, which counts in the host's budget, paces
   the collector as host buffers do, by the host's memory: GPU memory held
   live changes nothing. Over 400 drops of 4 MiB the host holds about as much
   of it at most as of dropped host buffers of that size, never most of
   what was dropped. *)
let pinned_paced () =
  S.with_ @@ fun { d; _ } ->
  let n = 4 lsl 20 and drops = 400 in
  let peak make =
    Gc.full_major ();
    ignore (B.create d 0);
    ignore (B.create Rig.host 0);
    let start = Rig.allocated Rig.host and most = ref 0 in
    for _ = 1 to drops do
      ignore (Sys.opaque_identity (make ()));
      most := Int.max !most (Rig.allocated Rig.host - start)
    done;
    !most
  in
  let host () = B.create Rig.host n
  and pinned () = B.create ~memory:Pinned d n in
  ignore (peak pinned);
  let held = peak host in
  let live = B.create d (4 lsl 30) in
  let pinned_held = peak pinned in
  less ~msg:"pinned memory held, beside 4 GiB of the GPU's" int
    ~than:((4 * held) + (64 lsl 20)) pinned_held;
  less ~msg:"of what was dropped" int ~than:(drops * n / 4) pinned_held;
  ignore (Sys.opaque_identity live)

let host_memory =
  group "host memory"
    [
      test
        "a copy locks no host buffer it does not name; a borrow locks it until \
         it goes"
        host_copies;
      test "a copy into a host buffer returns once its bytes are there"
        into_host_waits;
      test "dropped Pinned memory paces the collector by the host's memory"
        pinned_paced;
      test "map_host answers Never for read-only pages" (fun () ->
          S.with_ @@ fun { g; _ } ->
          let p = H.pages ~read_only:true H.page in
          equal string "Never" (Rig_gpu_support.refusal (C.map_host g p 64));
          H.free_pages p H.page);
    ]

(* Work *)

let fills_in_a_fresh_domain () =
  S.with_ @@ fun t ->
  let f = S.context () in
  let before = Rig.submitted t.d in
  let r, current =
    Domain.join
      (Domain.spawn (fun () ->
           let v = S.submit_work t [ S.part t.d f ] in
           (v, S.current ())))
  in
  equal int ~msg:"the value" (before + 1) (Rig.Point.value r);
  equal nativeint ~msg:"the domain's thread has no context after" 0n current;
  Rig.Point.wait r;
  not_equal nativeint ~msg:"the fill saw a context" 0n (S.seen f)

(* Returns once [t]'s word reached [v], which a lost device's stop brings it
   to. *)
let drained (t : S.t) v =
  while Rig.signaled t.d < v do
    Domain.cpu_relax ()
  done

(* A copy on COPY:0, then a fill on COMPUTE:0 that fails: the failed value is
   still reached after the copy. *)
let failed_fill () =
  S.with_ @@ fun ({ d; _ } as t) ->
  let src = B.create d 64 and dst = B.create ~memory:Pinned d 64 in
  let data = pattern 64 3 in
  let addresses = Rig.Submission.make ~fixed:[ (src, Read_write) ] d [||] in
  S.write_gpu (Nativeint.of_int (Rig.Submission.address addresses src)) data;
  let parts =
    [|
      Rig_gpu_support.work
        Rig.Submission.(copy ~src:(Buffer src) ~dst:(Buffer dst));
      S.part t.d (S.failing 1);
    |]
  in
  let why = lost (fun () -> S.submit_work t (Array.to_list parts)) in
  starts_with ~prefix:"running a fill: CUDA_ERROR_INVALID_VALUE: " why;
  S.close t;
  drained t 1;
  equal string ~msg:"copied before the word" data
    (H.read (H.at dst) 64)

let no_bytes () =
  S.with_ @@ fun { g; _ } ->
  let raises name f = raises_match ~msg:name Exn.invalid_arg f in
  raises "alloc of 0 bytes" (fun () -> C.alloc g Device 0);
  raises "map_host of 0 bytes" (fun () -> C.map_host g (word g) 0)

let work =
  group "work"
    [
      test "a fill runs with the context current from a fresh domain"
        fills_in_a_fresh_domain;
      test "a failed fill loses the device, and its value still drains"
        failed_fill;
      test "an allocation or a mapping of no bytes raises" no_bytes;
    ]

(* Images *)

let images () =
  S.with_ @@ fun { g; _ } ->
  let m = S.loaded (require_ok (C.image g (S.fixture "kernels.ptx"))) in
  is_some ~msg:"double_index" (code_of (C.entry m "double_index"));
  is_none ~msg:"a missing kernel" (code_of (C.entry m "missing"));
  let entry () =
    let e = found (C.entry m "empty") in
    (e.code, e.launch)
  in
  let first = entry () in
  equal (pair int nativeint) ~msg:"a second entry" first (entry ());
  let e = require_error (C.image g "not a module") in
  starts_with ~prefix:"loading the image: CUDA_ERROR_" e;
  let arch = (C.facts g).arch in
  (match C.image g (S.fixture "kernels.cubin") with
  | Ok i ->
      equal string ~msg:"the cubin's GPU" "sm_89" arch;
      C.unload g (S.loaded i)
  | Error e ->
      not_equal string ~msg:"the cubin's GPU" "sm_89" arch;
      starts_with ~prefix:"loading the image: CUDA_ERROR_" e);
  C.unload g m

(* Loading places every function's code, whatever CUDA_MODULE_LOADING says: a
   function CUDA loads lazily, at its [entry], could fail there for lack of
   memory. One entry, which loads its own function, shows the others. *)
let loads_every_function () =
  S.with_ @@ fun { g; _ } ->
  let m = S.loaded (require_ok (C.image g (S.fixture "kernels.ptx"))) in
  equal (pair int int) (5, 5)
    (S.functions_loaded (found (C.entry m "empty")).code);
  C.unload g m

let images =
  group "images"
    [
      test "load, find their kernels and unload" images;
      test "loading places every function's code" loads_every_function;
    ]

(* Launches, through rig. The laws every driver's launches keep are the
   conformance suite's; these are CUDA's limits. *)

module Sub = Rig.Submission

let launch_image = Rig_gpu_support.loader (fun () -> S.fixture "launch.ptx")

(* [count] launches (defaults to 1) of [kernel] of fixtures/launch.ptx on
   [d], each of [params] bytes of parameters whose first 8 point into the
   submit's one buffer, a write, over [groups] of [threads] with [shared]
   bytes of dynamic shared memory: their submission and its values, whose
   parameters are 0. *)
let launching ?(kernel = "ids") ?(params = 24) ?(count = 1) d ~groups
    ~threads ~shared =
  let refs = [| Sub.write 0 ~at:0 |] in
  let fn = require_some (Rig.Image.resolve (launch_image d) kernel) in
  let part _ = Sub.launch ~refs fn ~params in
  let s = Sub.make d (Array.init count part) in
  let values _ =
    { Sub.groups; threads; shared; params = Bytes.make params '\000' }
  in
  (s, Array.init count values)

let submitted (s, args) buffers = Rig.submit s ~buffers ~args

(* The 32-bit words [b] holds. *)
let words b n =
  Array.init n (fun i ->
      H.get32 (H.at b + (4 * i)))

(* cuda.h's CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN. *)
let largest_shared = 97

(* Launches the GPU or the function cannot run are refused before any value, and
   the device stays live: an sm_89 has at most 65535 groups along z, 1024
   threads along x and 1024 threads in a group. *)
let refused_launches () =
  S.with_ @@ fun { d; _ } ->
  (* A device's values go on past those of its slot's earlier devices. *)
  let opened = Rig.submitted d in
  let out = B.create ~memory:Pinned d 4096 in
  let refuses msg ?kernel ?params ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1))
      ?(shared = 0) () =
    let run = launching ?kernel ?params d ~groups ~threads ~shared in
    raises_match ~msg (Exn.invalid_arg ~sub:"never fit") (fun () ->
        submitted run [| out |])
  in
  (* More threads than the function has, which submit refuses. *)
  List.iter
    (fun threads ->
      let l = launching d ~groups:(1, 1, 1) ~threads ~shared:0 in
      raises_match (Exn.invalid_arg ~sub:"threads per group") (fun () ->
          submitted l [| out |]))
    [ (1025, 1, 1); (1024, 2, 1) ];
  refuses "no groups along x" ~groups:(0, 1, 1) ();
  refuses "no threads along z" ~threads:(1, 1, 0) ();
  refuses "65536 groups along z" ~groups:(1, 1, 65536) ();
  refuses "a byte of shared memory past the largest" ~kernel:"rotate" ~params:16
    ~shared:(S.attribute largest_shared + 1)
    ();
  equal int ~msg:"values assigned" opened (Rig.submitted d);
  equal (option string) ~msg:"the device's loss" None (Rig.lost d);
  let n = 65535 * 1024 in
  let run =
    launching d ~groups:(1, 1, 65535) ~threads:(1024, 1, 1) ~shared:0
  in
  let big = B.create d (4 * n) in
  Rig.Point.wait (submitted run [| big |])

(* A launch takes as much dynamic shared memory as the GPU gives a group, past
   the 48 KiB CUDA allows by default: one word past it, 64 KiB and the largest,
   99 KiB on sm_89. [rotate] stores into each word the value of the next thread
   of its group, through the last 1 KiB of its shared memory, and at the
   largest through the first 1 KiB too. *)
let largest_shared_memory () =
  S.with_ @@ fun { d; _ } ->
  let largest = S.attribute largest_shared in
  let last shared = (shared, (shared / 4) - 256) in
  List.iter
    (fun (shared, first) ->
      let ((_, args) as l) =
        launching ~kernel:"rotate" ~params:16 d ~groups:(1, 1, 1)
          ~threads:(256, 1, 1) ~shared
      in
      Bytes.set_int32_le args.(0).Sub.params 8 5l;
      Bytes.set_int32_le args.(0).Sub.params 12 (Int32.of_int first);
      let out = B.create ~memory:Pinned d (4 * 256) in
      Rig.Point.wait (submitted l [| out |]);
      equal (array int)
        ~msg:(Printf.sprintf "the words of %d bytes from word %d" shared first)
        (Array.init 256 (fun t -> 5 + (3 * ((t + 1) mod 256))))
        (words out 256))
    [ last ((48 * 1024) + 4); last (64 * 1024); last largest; (largest, 0) ]

(* A cached submission of [count] launches, their values written anew each time,
   allocates nothing: one launch runs plain, and two play through the graph
   their second submit made, each later submit rewriting a node. *)
let no_allocation count () =
  S.with_ @@ fun { d; g } ->
  let ((_, args) as l) =
    launching ~count d ~groups:(1, 1, 1) ~threads:(32, 1, 1) ~shared:0
  in
  let buffers = [| B.create d 4096 |] in
  let once i =
    for j = 0 to count - 1 do
      let b = args.(j).Sub.params in
      Bytes.set_int64_le b 0 0L;
      Bytes.set_int64_le b 8 (Int64.of_int i);
      Bytes.set_int32_le b 16 3l;
      Bytes.set_int32_le b 20 (Int32.bits_of_float 1.5)
    done;
    Sys.opaque_identity (submitted l buffers)
  in
  Rig.Point.wait (once 0);
  let last = ref (once 1) in
  let runs, plain = C.replays g in
  let bytes =
    Rig_support.allocated_bytes (fun () ->
        for i = 2 to 100 do
          last := once i
        done)
  in
  Rig.Point.wait !last;
  equal int ~msg:(strf "bytes of 99 submits of %d launches" count) 0 bytes;
  let played = if count = 1 then (0, 99) else (99, 0) in
  equal (pair int int) ~msg:"runs played and plain launches" played
    (let p, l = C.replays g in
     (p - runs, l - plain))

(* The kernels of nv/fixtures/deep.cu: [deep] and [shallow], whose threads keep
   480 KiB and 4 KiB of local memory. *)
let deep_image =
  Rig_gpu_support.loader (fun () ->
      S.fixture ~dir:"../nv/fixtures" "deep_sm89.cubin")

(* cuda.h's CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT and
   CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR. *)
let multiprocessors = 16
let threads_per_multiprocessor = 39

(* A kernel the GPU has no local memory for: CUDA holds a thread's local
   memory for every thread the GPU runs at once, and [deep]'s 480 KiB a
   thread need some 70 GiB of it on an RTX 5000 Ada, where a launch fails and
   ends the device. Its resolve runs the rounds of reclamation, which give a
   dropped buffer back to CUDA, then raises Out_of_memory for those bytes. It
   made nothing: the device lives, and [shallow], of the same image, computes
   right. A GPU that holds the bytes skips. *)
let no_local_memory () =
  S.with_ @@ fun { g; d; _ } ->
  let resident =
    S.attribute multiprocessors * S.attribute threads_per_multiprocessor
  in
  let bytes = 480 * 1024 * resident in
  let arch = (C.facts g).arch in
  if arch <> "sm_89" then
    skip ~reason:(strf "deep's cubin is for sm_89, not %s" arch) ();
  if bytes <= Rig.budget d then
    skip
      ~reason:(strf "the GPU holds deep's %d bytes of local memory" bytes)
      ();
  let image = deep_image d in
  let dropped = 64 * 1024 * 1024 in
  let[@inline never] drop () =
    ignore (Sys.opaque_identity (B.create d dropped))
  in
  drop ();
  Gc.full_major ();
  let before = Rig.allocated d in
  let refused =
    match Rig.Image.resolve image "deep" with
    | _ -> fail "deep's local memory was made"
    | exception Rig.Out_of_memory (d', n) -> (Rig.equal d d', n)
  in
  equal (pair bool int) ~msg:"Out_of_memory's device and bytes" (true, bytes)
    refused;
  at_most ~msg:"the device's bytes, the dropped buffer reclaimed" int
    ~than:(before - dropped) (Rig.allocated d);
  equal (option string) ~msg:"the device's loss" None (Rig.lost d);
  (* shallow's threads keep [stack] words: thread i writes i + i mod stack. *)
  let n = 2048 and stack = 1024 in
  let fn = require_some (Rig.Image.resolve image "shallow") in
  let refs = [| Sub.write 0 ~at:0 |] in
  let s = Sub.make d [| Sub.launch ~refs fn ~params:12 |] in
  let params = Bytes.make 12 '\000' in
  Bytes.set_int32_le params 8 (Int32.of_int n);
  let v =
    { Sub.groups = (n / 256, 1, 1); threads = (256, 1, 1); shared = 0; params }
  in
  let out = B.create ~memory:Pinned d (4 * n) in
  Rig.Point.wait (submitted (s, [| v |]) [| out |]);
  equal (array int) ~msg:"shallow's words"
    (Array.init n (fun i -> i + (i mod stack)))
    (words out n)

let launches =
  group "launches"
    [
      test "launches the GPU cannot run are refused" refused_launches;
      test
        "a kernel the GPU has no local memory for raises Out_of_memory, \
         having made nothing"
        no_local_memory;
      test "a launch takes shared memory past 48 KiB, up to the largest"
        largest_shared_memory;
      test "a cached launch allocates nothing" (no_allocation 1);
      test "a cached submission of two launches allocates nothing"
        (no_allocation 2);
    ]

(* Timeline and loss *)

(* A launch that runs a kernel until [flag]'s first word is not 0, for at most
   10 seconds. *)
let spinning (t : S.t) flag =
  H.set64 (host flag) 0;
  S.launch t "spin" (address flag) (10 * second)

(* [spin t flag] submits {!spinning} as [t]'s first value, and is its
   point. *)
let spin (t : S.t) flag =
  let base = Rig.submitted t.d in
  let p = S.submit_work t [ spinning t flag ] in
  equal int ~msg:"the value" (base + 1) (Rig.Point.value p);
  p

(* A copy of 4 bytes within [t]'s memory, on COPY:0, as [t]'s next value. *)
let copy_value (t : S.t) =
  let src = Rig.Buffer.create t.d 4 and dst = Rig.Buffer.create t.d 4 in
  S.submit t [| Rig.Submission.copy ~src:(Buffer src) ~dst:(Buffer dst) |]

(* A spin of a microsecond on COMPUTE:0, as [t]'s next value. *)
let short_spin (t : S.t) = S.submit_work t [ S.spin t ~ns:1_000 ]

(* A wait for a value returns once its work and the work before it are done,
   while later work runs, whatever was asked of the later value first: value 1
   is a short spin or a copy, value 2 spins until [flag] is set, and the wait
   for value 1 returns meanwhile, value 2 unreached. Asking whether value 2 is
   reached commits it. *)
let wait_before_later (_, ask_later, first) =
  S.with_ @@ fun ({ g; _ } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let flag = require_some (C.alloc g Pinned 8) in
  let first = first t in
  let later = spin t flag in
  Fun.protect ~finally:(fun () ->
      H.set64 (host flag) 1;
      Rig.Point.wait later;
      C.free g flag)
  @@ fun () ->
  if ask_later then
    equal bool ~msg:"the later value reached at first" false
      (Rig.Point.reached later);
  Rig.Point.wait first;
  equal bool ~msg:"the later value reached" false (Rig.Point.reached later)

(* A wait for a value of no work returns while later work runs: the value
   after it spins until [flag] is set, unreached when the wait returns. *)
let wait_empty_before_later () =
  S.with_ @@ fun ({ g; _ } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let flag = require_some (C.alloc g Pinned 8) in
  let empty = S.submit t [||] in
  let later = spin t flag in
  Fun.protect ~finally:(fun () ->
      H.set64 (host flag) 1;
      Rig.Point.wait later;
      C.free g flag)
  @@ fun () ->
  Rig.Point.wait empty;
  equal bool ~msg:"the later value reached" false (Rig.Point.reached later)

(* Memory whose uses are done goes back to CUDA while later work runs: a 64 MiB
   buffer freed into the cache leaves it at the allocation that ends an epoch,
   behind the spin [first] that runs then. Once [first] ended, the spin [later]
   runs until a domain sets its flag a second later, and the drain that frees
   the buffer returns before then, the memory gone from what [t] holds. A free
   that waits for all of the context's work, as cuMemFree may, returns only
   once the flag is set. *)
let free_beside_running_work () =
  S.with_ @@ fun ({ g; _ } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let restore = Rig.set_cache_epoch 1 in
  let flag = require_some (C.alloc g Pinned 8)
  and flag' = require_some (C.alloc g Pinned 8) in
  let b = Rig.Buffer.create t.d (64 * 1024 * 1024) in
  equal bool ~msg:"the free" true (Rig.Buffer.free b);
  ignore (Sys.opaque_identity (Rig.Buffer.create t.d 0));
  let held = Rig.allocated t.d in
  let first = spin t flag' in
  for _ = 1 to 2 do
    Gc.major ();
    ignore (Sys.opaque_identity (Rig.Buffer.create Rig.host 64))
  done;
  equal int ~msg:"the memory held behind the first spin" held
    (Rig.allocated t.d);
  let later = spin t flag in
  H.set64 (host flag') 1;
  Rig.Point.wait first;
  let set = Atomic.make false in
  let setter =
    Domain.spawn (fun () ->
        Unix.sleepf 1.;
        Atomic.set set true;
        H.set64 (host flag) 1)
  in
  Fun.protect ~finally:(fun () ->
      Domain.join setter;
      Rig.Point.wait later;
      C.free g flag;
      C.free g flag';
      ignore (Rig.set_cache_epoch restore : int))
  @@ fun () ->
  ignore (Sys.opaque_identity (Rig.Buffer.create t.d 0));
  equal bool ~msg:"the flag set before the drain returned" false
    (Atomic.get set);
  is_true ~msg:"the memory left the device's"
    (Rig.allocated t.d <= held - (64 * 1024 * 1024))

(* [lose t flag] submits {!spinning}, then a fill that fails, and closes the
   lost [t]: its stop runs while the kernel runs. *)
let lose (t : S.t) flag =
  let fails = S.part t.d (S.failing 1) in
  ignore (lost (fun () -> S.submit_work t [ spinning t flag; fails ]));
  Rig.close t.d

(* GPU 0, opened once the work a stop left running ended, which that work's
   kernel bounds to 10 s. *)
let rec reopened () =
  match Rig_gpu_support.opened (C.gpu 0) with
  | Ok g -> g
  | Error _ ->
      Domain.cpu_relax ();
      reopened ()

(* A collection needs every domain at a safe point, so it waits for a domain
   whose C call holds the runtime: here, an unload that CUDA holds until the
   GPU's running work ends. *)
let unload_aside () =
  S.with_ @@ fun ({ g; _ } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let flag = require_some (C.alloc g Pinned 8) in
  Fun.protect ~finally:(fun () -> H.set64 (host flag) 1) @@ fun () ->
  let other, _ = S.kernels g in
  let p = spin t flag in
  let before = Rig.Point.value p - 1 in
  equal int ~msg:"the word" before (Rig.signaled t.d);
  let unloading = Atomic.make false in
  let d =
    Domain.spawn (fun () ->
        Atomic.set unloading true;
        C.unload g other)
  in
  while not (Atomic.get unloading) do
    Domain.cpu_relax ()
  done;
  still ~msg:"the work while unload waits" int before
    (fun () -> S.signaled g)
    ~ms:50;
  Gc.full_major ();
  equal int ~msg:"the work after a collection" before (S.signaled g);
  H.set64 (host flag) 1;
  Domain.join d;
  Rig.Point.wait p

(* The 256 MiB global of fixtures/global.ptx, loaded on [g]: the load places it
   with every function's code. *)
let global = 256 * 1024 * 1024

(* The process, which holds [without] bytes of the GPU without the global, holds
   it now, or no longer. *)
let global_held msg without =
  at_least int ~msg ~than:(without + (global / 2)) (Rig_gpu_support.used ())

let global_gone msg without =
  at_most int ~msg ~than:(without + (global / 2)) (Rig_gpu_support.used ())

let load_global t =
  S.loaded (require_ok (C.image t.S.g (S.fixture "global.ptx")))

(* A stop unloads no image: the global's memory returns at the unload that
   follows it. *)
let unload_after_stop () =
  S.with_ @@ fun ({ g; _ } as t) ->
  let without = Rig_gpu_support.used () in
  let m = load_global t in
  global_held "loaded" without;
  S.close t;
  global_held "stopped" without;
  C.unload g m;
  global_gone "unloaded" without

(* A stop that finds work running leaves the GPU to that work; once it ended,
   the GPU opens again, and the old device's unload then returns its image's
   memory and leaves the new device working. *)
let unload_after_reopen () =
  S.with_ @@ fun ({ g; _ } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let flag = require_some (C.alloc g Pinned 8) in
  Fun.protect ~finally:(fun () -> H.set64 (host flag) 1) @@ fun () ->
  let without = Rig_gpu_support.used () in
  let m = load_global t in
  lose t flag;
  S.close t;
  H.set64 (host flag) 1;
  C.stop (reopened ()) ~fault:None;
  S.with_ @@ fun t' ->
  global_held "reopened" without;
  C.unload g m;
  global_gone "unloaded" without;
  Rig.Point.wait (S.submit t' [||])

let stop_idle () =
  S.with_ @@ fun ({ d; g } as t) ->
  let p = H.pages H.page in
  let r = require_some (maps (C.map_host g p 64)) in
  equal bool ~msg:"locked" true (S.locked p);
  let last = S.submit t [||] in
  Rig.Point.wait last;
  S.close t;
  equal int ~msg:"the word" (Rig.Point.value last) (Rig.signaled d);
  C.free g r;
  equal bool ~msg:"locked after free" false (S.locked p);
  H.free_pages p H.page

(* A stop after the work ended, its last value not yet committed: value 1, of
   no parts, is short of the 64 values that commit on their own. *)
let stop_ended () =
  if not (S.present ()) then skip ~reason:"the machine has no CUDA GPU" ();
  S.release ();
  let g = require_ok (Rig_gpu_support.opened (C.gpu 0)) in
  is_none ~msg:"value 1" (S.submit_edge g ~v:1 []);
  equal int ~msg:"the word before the stop" 0 (S.signaled g);
  C.stop g ~fault:None;
  equal int ~msg:"the word as the stop returns" 1 (S.signaled g);
  let g =
    require_ok ~msg:"the GPU opened again" (Rig_gpu_support.opened (C.gpu 0))
  in
  C.stop g ~fault:None

let stop_running () =
  if not (S.present ()) then skip ~reason:"the machine has no CUDA GPU" ();
  S.release ();
  let opener = C.gpu 0 in
  let close g = C.stop g ~fault:None in
  let checked = ref false and flag_at = ref 0 and base = ref 0 in
  (* Checks while the kernel's gate is still held. *)
  let module Driver = struct
    include C

    let stop g ~fault =
      C.stop g ~fault;
      Fun.protect ~finally:(fun () -> H.set64 !flag_at 1) @@ fun () ->
      equal int ~msg:"the work still runs after stop" !base (S.signaled g);
      let opened = Rig_gpu_support.opened opener in
      Result.iter close opened;
      let e = require_error opened in
      contains ~sub:"still runs" e;
      checked := true
  end in
  let made = ref None in
  let make ~word =
    let r = opener.make ~word in
    Result.iter (fun g -> made := Some g) r;
    r
  in
  let d = require_ok (Rig.open_ { opener with driver = (module Driver); make }) in
  let g = Option.get !made in
  base := Rig.submitted d;
  S.bind g;
  if S.attribute watchdog <> 0 then begin
    Rig.close d;
    skip ~reason:"a display watchdog ends long kernels" ()
  end;
  let flag = require_some (C.alloc g Pinned 8) in
  flag_at := host flag;
  let t = { S.d; g } in
  Fun.protect
    ~finally:(fun () ->
      H.set64 (host flag) 1;
      Rig.close d;
      close (reopened ());
      C.free g flag)
  @@ fun () ->
  lose t flag;
  equal bool ~msg:"the stop checked reopening while work ran" true !checked;
  H.set64 (host flag) 1;
  close (reopened ());
  equal int ~msg:"the word once the work ended" (Rig.submitted d)
    (S.signaled g)

(* After a failure, a submit's write of its value still follows every earlier
   value: here value 1, a kernel that runs on COPY:0 until [flag] is set. Value
   2 fails on COPY:0, and value 3 comes after the failure. *)
let write_after_failure () =
  if not (S.present ()) then skip ~reason:"the machine has no CUDA GPU" ();
  S.release ();
  let g = require_ok (Rig_gpu_support.opened (C.gpu 0)) in
  S.bind g;
  let flag = require_some (C.alloc g Pinned 8) in
  let _, kernel = S.kernels g in
  H.set64 (host flag) 0;
  let spinning = S.spinning (kernel "spin") ~flag:(address flag) ~ns:second in
  (* Value 2's write follows value 1's kernel, whatever value 3's does. *)
  let ended () =
    H.set64 (host flag) 1;
    while S.signaled g < 2 do
      Domain.cpu_relax ()
    done
  in
  Fun.protect ~finally:(fun () ->
      ended ();
      C.stop g ~fault:None;
      C.free g flag)
  @@ fun () ->
  is_none ~msg:"value 1" (S.submit_edge g ~v:1 [ (1, spinning) ]);
  is_some ~msg:"value 2" (S.submit_edge g ~v:2 [ (1, S.failing 1) ]);
  is_some ~msg:"value 3" (S.submit_edge g ~v:3 []);
  still ~msg:"the word while value 1 runs" int 0
    (fun () -> S.signaled g)
    ~ms:50;
  ended ();
  while S.signaled g < 3 do
    Domain.cpu_relax ()
  done

(* A value of no work after a value that ended on COPY:0 is reached while the
   next value's work runs there: value 1 is a spin on COPY:0 that ends at once,
   value 2 has no work, and value 3 spins on COPY:0 until [flag] is set, for at
   most 10 s. No commit runs, so value 3's submit writes value 2. *)
let empty_before_copy_spin () =
  if not (S.present ()) then skip ~reason:"the machine has no CUDA GPU" ();
  S.release ();
  let g = require_ok (Rig_gpu_support.opened (C.gpu 0)) in
  S.bind g;
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let set = require_some (C.alloc g Pinned 8) in
  let flag = require_some (C.alloc g Pinned 8) in
  let _, kernel = S.kernels g in
  H.set64 (host set) 1;
  H.set64 (host flag) 0;
  let spin_ns = 10 * second in
  let spinning f = S.spinning (kernel "spin") ~flag:(address f) ~ns:spin_ns in
  Fun.protect ~finally:(fun () ->
      H.set64 (host flag) 1;
      while S.signaled g < 3 do
        Domain.cpu_relax ()
      done;
      C.stop g ~fault:None;
      C.free g set;
      C.free g flag)
  @@ fun () ->
  let start = Rig_clock.now () in
  is_none ~msg:"value 1" (S.submit_edge g ~v:1 [ (1, spinning set) ]);
  is_none ~msg:"value 2" (S.submit_edge g ~v:2 []);
  is_none ~msg:"value 3" (S.submit_edge g ~v:3 [ (1, spinning flag) ]);
  while S.signaled g < 2 do
    Domain.cpu_relax ()
  done;
  less int ~msg:"the time to value 2, before value 3's spin ends" ~than:spin_ns
    (Rig_clock.now () - start);
  equal int ~msg:"the word while value 3 runs" 2 (S.signaled g)

(* Two fills on one queue in one C submission, the first with 64 bytes of
   argument: each runs on its own argument, wherever the first placed its
   own, and the second's failure answers the submit. Its value still drains,
   on the GPU: the stop waits for it, or a GPU that another process shares
   may not have run the write yet, and the next open finds work running. *)
let fills_own_arguments () =
  if not (S.present ()) then skip ~reason:"the machine has no CUDA GPU" ();
  S.release ();
  let g = require_ok (Rig_gpu_support.opened (C.gpu 0)) in
  Fun.protect ~finally:(fun () -> C.stop g ~fault:None) @@ fun () ->
  is_some ~msg:"the second fill's failure"
    (S.submit_edge g ~v:1 [ (1, S.failing ~bytes:64 0); (1, S.failing 3) ]);
  while S.signaled g < 1 do
    Domain.cpu_relax ()
  done

let registry_is_the_process () =
  let p = H.pages H.page in
  let a = S.open_ () in
  let ra = require_some (maps (C.map_host a.g p 256)) in
  S.close a;
  S.with_ @@ fun b ->
  let rb = require_some (maps (C.map_host b.g (p + 64) 64)) in
  C.free a.g ra;
  equal bool ~msg:"locked after the first free" true (S.locked p);
  C.free b.g rb;
  equal bool ~msg:"locked after the last free" false (S.locked p);
  H.free_pages p H.page

(* A device whose clock's measure is 8 s old measures again at its next timed
   submit. [C.backdate_measure] dates the measure 8 s back, which also makes it
   8 s wrong. A span converted against it would lie 8 s early, held at the end
   of the span before, and last no time. That submission's span, and one before,
   lie within the host's times around their submit and their wait, up to the
   error rig_cuda.mli states (S.clock_error), and last at least their spin. *)
let spin_ns = 100_000

let spans_after_measure () =
  let opened = Rig_clock.now () in
  S.with_ @@ fun t ->
  let within what =
    let t0 = Rig_clock.now () in
    let (), events =
      Rig.Profile.take (fun () ->
          Rig.Point.wait (S.submit_work t [ S.spin t ~ns:spin_ns ]))
    in
    let t1 = Rig_clock.now () in
    let error = S.clock_error t ~since:(t1 - opened) in
    match
      List.filter_map
        (function
          | Rig.Profile.Work { device; start; stop; _ } when device == t.d ->
              Some (start, stop)
          | _ -> None)
        events
    with
    | [ (start, stop) ] ->
        at_least int ~msg:(what ^ ": the span's start") ~than:(t0 - error)
          start;
        at_most int ~msg:(what ^ ": the span's stop") ~than:(t1 + error) stop;
        at_least int
          ~msg:(what ^ ": the span's length")
          ~than:spin_ns (stop - start)
    | spans ->
        equal int ~msg:(what ^ ": the device's spans") 1 (List.length spans)
  in
  within "before the new measure";
  C.backdate_measure t.g;
  within "after the new measure"

(* How long {!own_word_after_running} waits for its kernel before it gives
   the device up. *)
let give_up_ns = 300_000_000

(* A device on a word of its own, given up while a kernel runs, gives its
   word back once that work ended, which writes the last value, and a drain
   found it stopped. The GPU's next open asks whether the stopped device's
   work ended, and reads the value its edge kept, never the freed word. *)
let own_word_after_running () =
  let module W = Rig_gpu_support.Watch (C) in
  (* The process's first failure keeps its slot, and so its word: a Polled
     device fails first. *)
  if Rig.failure () = None then begin
    let d, p = Rig_support.Polled.open_ "CUDA:first-failure" in
    Rig_support.Polled.fault p "the first failure";
    ignore (lost (fun () -> Rig.Buffer.create d 8));
    Rig.close d
  end;
  let rounds = 3 in
  for i = 1 to rounds do
    let t = S.open_own (module W) in
    if S.attribute watchdog <> 0 then begin
      S.close t;
      skip ~reason:"a display watchdog ends long kernels" ()
    end;
    let flag = require_some (C.alloc t.g Pinned 8) in
    H.set64 (host flag) 0;
    (* The kernel runs from a module the driver loaded, which rig does not
       hold: nothing of the device stays reachable once it closed. *)
    let m, kernel = S.kernels t.g in
    let spinning =
      S.spinning (kernel "spin") ~flag:(address flag) ~ns:(10 * second)
    in
    let p = S.submit_work t [ S.part t.d spinning ] in
    equal ~msg:"the bounded wait for the spinning kernel" bool false
      (Rig.Point.wait_for ~ns:give_up_ns p);
    Rig.lose t.d "given up";
    S.close t;
    H.set64 (host flag) 1;
    (* The submission's record holds the slot until it is collected. *)
    while
      Gc.full_major ();
      Rig.free_cache t.d;
      W.word_frees t.g = 0
    do
      Unix.sleepf 0.01
    done;
    equal int ~msg:(strf "round %d: the word's frees" i) 1 (W.word_frees t.g);
    C.unload t.g m;
    C.free t.g flag
  done;
  S.with_ @@ fun t -> Rig.Point.wait (S.submit t [||])

let timeline =
  group "timeline"
    [
      test
        "unload lets other domains run while CUDA waits for the GPU (sampled)"
        unload_aside;
      cases "a wait for a value returns while later work runs"
        ~id:(fun (id, _, _) -> id)
        [
          ("asked alone", false, short_spin);
          ("after asking of the later value", true, short_spin);
          ("a copy, asked alone", false, copy_value);
          ("a copy, after asking of the later value", true, copy_value);
        ]
        wait_before_later;
      test "a wait for a value of no work returns while later work runs"
        wait_empty_before_later;
      test "a free of memory whose uses are reached returns while later work \
            runs"
        free_beside_running_work;
      test "a close of an idle device leaves the word at the last value"
        stop_idle;
      test "a span after a new measure of the clock lies within its window"
        spans_after_measure;
      test "a stop after the work ended leaves the word at the last value"
        stop_ended;
      test "a loss that stops running work leaves the GPU closed until it ends"
        stop_running;
      test "a write after a failure follows the work before it"
        write_after_failure;
      test "a value of no work is reached while a spin on COPY:0 runs after it"
        empty_before_copy_spin;
      test "each fill of a submission runs on its own argument"
        fills_own_arguments;
      test "page-locking is the process's" registry_is_the_process;
      test "an image a close left loaded is unloaded after it" unload_after_stop;
      test "an unload after the GPU opened again leaves the new device working"
        unload_after_reopen;
      test "a word of its own goes back once the running work ended"
        own_word_after_running;
    ]

(* Replay *)

let kernels_image = Rig_gpu_support.loader (fun () -> S.fixture "kernels.ptx")

(* [f ()], and the runs played through a graph and the plain launches of [g]'s
   submits meanwhile. *)
let replaying g f =
  let played, plain = C.replays g in
  let r = f () in
  let played', plain' = C.replays g in
  (r, (played' - played, plain' - plain))

(* [f ()], and the graphs [g]'s submits made meanwhile. *)
let making g f =
  let made = C.made g in
  let r = f () in
  (r, C.made g - made)

(* The runs played through a graph and the plain launches of runs of [runs]
   launches whose keys each played before, as rig_cuda.mli's Replay section
   plays them: a run of one launches plain, and a longer one plays through its
   key's graph. *)
let played runs =
  let count n = if n = 1 then (0, 1) else (1, 0) in
  List.fold_left
    (fun (p, l) n ->
      let p', l' = count n in
      (p + p', l + l'))
    (0, 0)
    (List.filter (fun n -> n > 0) runs)

(* A launch of [fn] of [params] bytes over [groups] of [threads] with
   [shared] bytes of dynamic shared memory, its first 8 bytes a write of
   the buffer [slot] unless [slot] is negative, its other bytes 0 but what
   [store] writes. *)
type launch = {
  fn : Rig.Image.func;
  params : int;
  slot : int;
  groups : int * int * int;
  threads : int * int * int;
  shared : int;
  store : Bytes.t -> unit;
}

let launch ?(slot = 0) ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1))
    ?(shared = 0) ?(store = ignore) fn ~params =
  { fn; params; slot; groups; threads; shared; store }

(* A submission of [ls] on [d] and its values. *)
let run_of d ls =
  let part l =
    let refs = if l.slot < 0 then [||] else [| Sub.write l.slot ~at:0 |] in
    Sub.launch ~refs l.fn ~params:l.params
  in
  let s = Sub.make d (Array.of_list (List.map part ls)) in
  let values l =
    let b = Bytes.make l.params '\000' in
    l.store b;
    {
      Sub.groups = l.groups;
      threads = l.threads;
      shared = l.shared;
      params = b;
    }
  in
  (s, Array.of_list (List.map values ls))

let func image name = require_some (Rig.Image.resolve image name)

(* [ids] over one thread, storing [v] into word [j] of its buffer, the
   offset its ref holds. *)
let store_id d j v =
  launch (func (launch_image d) "ids") ~params:24 ~store:(fun b ->
      Bytes.set_int64_le b 0 (Int64.of_int (4 * j));
      Bytes.set_int64_le b 8 (Int64.of_int v))

(* A launch of [l]'s function and parameters over one group of one thread, or of
   32 threads and 128 bytes of shared memory where [l] takes shared memory, a
   word for each thread as [rotate] takes. *)
let small l =
  if l.shared > 0 then
    { l with groups = (1, 1, 1); threads = (32, 1, 1); shared = 128 }
  else { l with groups = (1, 1, 1); threads = (1, 1, 1) }

(* A graph's node runs the bounds a plain launch runs, made from them or
   rewritten to them from a launch over one group of few threads: each case
   plays its run twice, the second time through the graph that play makes, then
   the run over [small] bounds and the run again, which rewrite each node that
   differs. The words are the last play's. A grid of 2{^31} - 1 groups along x
   is left out, as it takes 2 s. *)
let graph_bounds () =
  S.with_ @@ fun ({ d; g } as t) ->
  let fn = func (launch_image d) in
  let pinned n = B.create ~memory:Pinned d n in
  let plays msg ls buffers =
    let run = run_of d ls and smaller = run_of d (List.map small ls) in
    let play run = Rig.Point.wait (submitted run buffers) in
    let ((), made), counts =
      replaying g (fun () ->
          making g (fun () ->
              play run;
              play run))
    in
    equal int ~msg:(msg ^ ": graphs made") 1 made;
    equal (pair int int)
      ~msg:(msg ^ ": runs played and plain launches")
      (1, List.length ls)
      counts;
    let (), counts =
      replaying g (fun () ->
          play smaller;
          play run)
    in
    equal (pair int int)
      ~msg:(msg ^ ": runs played and plain launches, rewritten")
      (2, 0) counts
  in
  (* [mark] takes no parameters. *)
  let marks = Array.init 2 (fun _ -> pinned 4) in
  let mark = launch (fn "mark") ~params:0 ~slot:(-1) in
  let count slot = launch (fn "marks") ~params:8 ~slot in
  plays "no parameters" [ count 0; mark; mark; mark; count 1 ] marks;
  equal int ~msg:"marks" 3 (H.get32 (H.at marks.(1)));
  (* Each launch [j] stores its words [10j + 1] and on into its own buffer. *)
  let wide msg ~name ~params ats ls =
    let words_of = List.length ats in
    let outs = Array.init (List.length ls) (fun _ -> pinned (4 * words_of)) in
    let each j f =
      launch f ~params ~slot:j ~store:(fun b ->
          List.iteri
            (fun k at ->
              Bytes.set_int32_le b at (Int32.of_int ((10 * j) + k + 1)))
            ats)
    in
    plays msg (List.mapi each ls) outs;
    Array.iteri
      (fun j out ->
        equal (array int)
          ~msg:(strf "%s %d's words" name j)
          (Array.init (List.length ats) (fun k -> (10 * j) + k + 1))
          (words out (List.length ats)))
      outs
  in
  wide "4,096 bytes of parameters" ~name:"page" ~params:4096 [ 8; 4092 ]
    [ fn "page"; fn "page" ];
  (match S.wide_binary t with
  | None -> ()
  | Some binary ->
      let widest = func (require_ok (Rig.Image.load d binary)) "widest" in
      wide "32,764 bytes of parameters" ~name:"widest" ~params:32764
        [ 8; 16384; 32760 ] [ widest; widest; widest ]);
  (* [rotate] at 1 KiB, the largest, 48 KiB and a word, and the largest. *)
  let largest = S.attribute largest_shared in
  let shared = [ 1024; largest; (48 * 1024) + 4; largest ] in
  let outs = Array.init 4 (fun _ -> pinned (4 * 256)) in
  let rotate j shared =
    launch (fn "rotate") ~params:16 ~slot:j ~threads:(256, 1, 1) ~shared
      ~store:(fun b -> Bytes.set_int32_le b 8 (Int32.of_int (5 + j)))
  in
  plays "dynamic shared memory" (List.mapi rotate shared) outs;
  Array.iteri
    (fun j out ->
      equal (array int)
        ~msg:(strf "rotate %d's words" j)
        (Array.init 256 (fun i -> 5 + j + (3 * ((i + 1) mod 256))))
        (words out 256))
    outs;
  (* [ids] over 65535 groups along each axis, and 1024 threads along x and
     y, each storing [j + (j + 1)k] into word [k] of one buffer. *)
  let n = 65535 * 1024 in
  let big = B.create d (4 * n) in
  let shapes =
    [
      ((1, 1, 65535), (1024, 1, 1));
      ((65535, 1, 1), (1, 1024, 1));
      ((1, 65535, 1), (1024, 1, 1));
      ((65535, 1, 1), (1024, 1, 1));
      ((1, 1, 65535), (16, 64, 1));
      ((1, 65535, 1), (1, 1024, 1));
    ]
  in
  let ids j (groups, threads) =
    launch (fn "ids") ~params:24 ~groups ~threads ~store:(fun b ->
        Bytes.set_int64_le b 8 (Int64.of_int j);
        Bytes.set_int32_le b 16 (Int32.of_int (j + 1)))
  in
  plays "the largest grids" (List.mapi ids shapes) [| big |];
  let s = Sub.make ~fixed:[ (big, Read) ] d [||] in
  let at k = Nativeint.of_int (Sub.address s big + (4 * k)) in
  let word k = String.get_int32_le (S.read_gpu (at k) 4) 0 in
  List.iter
    (fun k ->
      equal int32 ~msg:(strf "word %d" k)
        (Int32.of_int (5 + (6 * k)))
        (word k))
    [ 0; 1; n / 2; n - 1 ]

(* A node CUDA refuses runs its run plain, at the make after [plays] = 1 play of
   the run or at the rewrite after [plays] = 2. No image of a function whose
   launches CUDA runs and whose nodes it refuses, such as one that launches
   kernels from the GPU, loads without CUDA's linker, so the refusal comes from
   a bound: [rotate]'s largest shared memory, lowered behind rig's back below
   the 1 KiB its launches take, which CUDA then refuses at the node and at the
   plain launch that follows it. The lost submit's value still drains, on the
   GPU: the close waits for it, or a GPU that another process shares may not
   have run the write yet, and the next open finds work running. *)
let refused_node plays () =
  S.with_ @@ fun ({ d; g } as t) ->
  let fn = func (launch_image d) "rotate" in
  let rotate k =
    launch fn ~params:16 ~threads:(256, 1, 1) ~shared:1024 ~store:(fun b ->
        Bytes.set_int32_le b 8 (Int32.of_int k))
  in
  let out = B.create ~memory:Pinned d (4 * 256) in
  let run k = run_of d [ rotate k; rotate k ] in
  let (), made =
    making g (fun () ->
        for k = 1 to plays do
          Rig.Point.wait (submitted (run k) [| out |])
        done)
  in
  equal int ~msg:"graphs made before" (plays - 1) made;
  S.limit_shared (Rig.Image.entry fn) 512;
  let (why, made), counts =
    replaying g (fun () ->
        making g (fun () ->
            lost (fun () -> submitted (run (plays + 1)) [| out |])))
  in
  drained t (Rig.submitted d);
  starts_with ~prefix:"launching a kernel: CUDA_ERROR_INVALID_VALUE" why;
  equal int ~msg:"graphs made after" 0 made;
  equal (pair int int) ~msg:"runs played and plain launches after" (0, 1) counts

(* The order law. A copy that follows nothing runs on COPY:0, then come [a]
   steps of a counter, then, if [across], [twice] of the copy's last words,
   which follows the copy, then [b] steps: the counter counts every step and
   [twice] reads the words the copy wrote. Unless [named], the steps name no
   buffer and step a counter the driver allocated, out of rig's sight: they
   follow nothing, run on COMPUTE:0 in their order, and play as rig_cuda.mli
   cuts them, [a] then [1 + b] launches with [twice] and [a + b] without.
   [named] steps name a buffer, which may share memory with the copy, so each
   follows it; the first launch's wait covers the others, which play with it as
   one run. Each case plays twice, so that its second play finds each run's key
   played before, and plays it through its graph. The copy is large, so that a
   [twice] that did not wait reads words of the play before. *)
let copied = 1 lsl 20
let tail = 256
let twice_c = 7
let order_buffers = ref None
let order_plays = ref 0

let order_law (named, a, across, b) =
  S.with_shared @@ fun ({ d; g } as t) ->
  let src, dst, out, stepped =
    match !order_buffers with
    | Some (d', buffers) when d' == d -> buffers
    | Some _ | None ->
        let pinned n = B.create ~memory:Pinned d n in
        let buffers =
          ( pinned (4 * copied),
            pinned (4 * copied),
            pinned (4 * tail),
            pinned 8 )
        in
        order_buffers := Some (d, buffers);
        buffers
  in
  let counter = require_some (C.alloc g Pinned 8) in
  let step i =
    if not named then S.launch t "step" (address counter) i
    else
      Rig_gpu_support.launching (kernels_image d) "step" ~params:16
        [| (stepped, Rig.Read_write, 0) |]
        (fun b -> Bytes.set_int64_le b 8 (Int64.of_int i))
  in
  let twice =
    Rig_gpu_support.launching (launch_image d) "twice" ~params:20 ~threads:tail
      [| (out, Rig.Read_write, 0); (dst, Rig.Read, 8) |]
      (fun b ->
        Bytes.set_int64_le b 8 (Int64.of_int (4 * (copied - tail)));
        Bytes.set_int32_le b 16 (Int32.of_int twice_c))
  in
  let copy =
    Rig_gpu_support.work Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst))
  in
  let works =
    (copy :: List.init a step)
    @ (if across then [ twice ] else [])
    @ List.init b (fun i -> step (a + i))
  in
  let twices = if across then 1 else 0 in
  let runs =
    if named then [ a + twices + b ]
    else if across then [ a; 1 + b ]
    else [ a + b ]
  in
  cover "a cut before a launch after COPY:0" ((not named) && across && a > 0);
  cover "a launch after COPY:0 an earlier launch's wait covers"
    (named && across && a > 0);
  cover "a run of more than 32 launches" (List.exists (fun n -> n > 32) runs);
  cover "a run of one launch" (List.mem 1 runs);
  let play msg =
    incr order_plays;
    let first = 1000 * !order_plays in
    for j = 0 to tail - 1 do
      H.set32 (H.at src + (4 * (copied - tail + j))) (first + j)
    done;
    H.set64 (host counter) 0;
    H.set64 (H.at stepped) 0;
    let (), counts =
      replaying g (fun () -> Rig.Point.wait (S.submit_work t works))
    in
    let steps = H.get64 (if named then H.at stepped else host counter) in
    equal int ~msg:(msg ^ ": steps") (a + b) steps;
    if across then
      equal (array int) ~msg:(msg ^ ": twice's words")
        (Array.init tail (fun j -> (2 * (first + j)) + twice_c))
        (words out tail);
    counts
  in
  ignore (play "the first play" : int * int);
  let counts = play "the second play" in
  C.free g counter;
  equal (pair int int) ~msg:"runs played and plain launches" (played runs)
    counts

let run_length =
  Gen.frequency
    [
      (2, Gen.of_list ~pp:Format.pp_print_int [ 0; 1; 2; 31; 32; 33; 64; 65 ]);
      (1, Gen.int_range 0 70);
    ]

let order_case =
  Gen.with_pp
    (fun ppf (named, a, across, b) ->
      Format.fprintf ppf "(%b, %d, %b, %d)" named a across b)
    (Gen.quad Gen.bool run_length Gen.bool run_length)

(* Collects what nothing reaches, and the images it held. *)
let collect d =
  for _ = 1 to 4 do
    Gc.full_major ();
    ignore (B.create d 0)
  done

(* An image unloads while a graph holds its function: the memory of its 256 MiB
   global returns. Its keys go with it: an image loaded after an unload plays
   its run's first play plain and makes its graph at the second. A key left
   behind would show only where the new image's functions lie where the first
   image's lay, as the C library's allocator tends to place them. *)
let unload_graphed () =
  S.with_ @@ fun { d; g } ->
  let without = Rig_gpu_support.used () in
  let[@inline never] play () =
    let image = require_ok (Rig.Image.load d (S.fixture "global.ptx")) in
    let touch = launch (func image "touch") ~params:16 ~slot:(-1) in
    let run = run_of d [ touch; touch ] in
    let ((), made), counts =
      replaying g (fun () ->
          making g (fun () ->
              for _ = 1 to 2 do
                Rig.Point.wait (submitted run [||])
              done))
    in
    equal int ~msg:"touch's graphs made" 1 made;
    equal (pair int int) ~msg:"touch's runs played and plain launches" (1, 2)
      counts;
    global_held "loaded" without
  in
  play ();
  collect d;
  global_gone "unloaded" without;
  let out = B.create ~memory:Pinned d 8 in
  let[@inline never] ids first =
    let image = require_ok (Rig.Image.load d (S.fixture "launch.ptx")) in
    let id j =
      launch (func image "ids") ~params:24 ~store:(fun b ->
          Bytes.set_int64_le b 0 (Int64.of_int (4 * j));
          Bytes.set_int64_le b 8 (Int64.of_int (first + j)))
    in
    let run = run_of d [ id 0; id 1 ] in
    let play () =
      snd (replaying g (fun () -> Rig.Point.wait (submitted run [| out |])))
    in
    let plays, made =
      making g (fun () ->
          let first = play () in
          [ first; play () ])
    in
    equal (array int) ~msg:"ids' words" [| first; first + 1 |] (words out 2);
    (plays, made)
  in
  let plays = pair (list (pair int int)) int in
  let msg = "runs played and plain launches of two plays, graphs made" in
  equal plays ~msg ([ (0, 2); (1, 0) ], 1) (ids 1);
  collect d;
  equal plays ~msg:(msg ^ ", after the unload") ([ (0, 2); (1, 0) ], 1) (ids 11)

(* A run of [n] launches of [ids] that store [first + j] into word [j] of their
   buffer. *)
let stores d ~first n =
  run_of d (List.init n (fun j -> store_id d j (first + j)))

(* One submission submitted over grids of each size makes one graph, whose nodes
   each later submit rewrites, as eager code submits a cached submission at each
   call's shape: each launch [j] of submit [i] stores [a + k] into word [k] of
   its own 128 words, over [(i + j) mod 4 + 1] groups of 32 threads. *)
let many_grids () =
  S.with_ @@ fun { d; g } ->
  let launches = 3 and plays = 10 in
  let s, _ =
    launching ~count:launches d ~groups:(1, 1, 1) ~threads:(32, 1, 1) ~shared:0
  in
  let out = B.create ~memory:Pinned d (4 * 128 * launches) in
  let a i j = (1000 * i) + (100 * j) in
  let groups i j = ((i + j) mod 4) + 1 in
  let values i j =
    let params = Bytes.make 24 '\000' in
    Bytes.set_int64_le params 0 (Int64.of_int (4 * 128 * j));
    Bytes.set_int64_le params 8 (Int64.of_int (a i j));
    Bytes.set_int32_le params 16 1l;
    {
      Sub.groups = (groups i j, 1, 1);
      threads = (32, 1, 1);
      shared = 0;
      params;
    }
  in
  let play i =
    Rig.Point.wait (submitted (s, Array.init launches (values i)) [| out |]);
    for j = 0 to launches - 1 do
      let n = 32 * groups i j in
      equal (array int)
        ~msg:(strf "submit %d, launch %d's words" i j)
        (Array.init n (fun k -> a i j + k))
        (Array.init n (fun k -> H.get32 (H.at out + (4 * ((128 * j) + k)))))
    done
  in
  let ((), made), counts =
    replaying g (fun () ->
        making g (fun () ->
            for i = 0 to plays - 1 do
              play i
            done))
  in
  equal int ~msg:"graphs made" 1 made;
  equal (pair int int) ~msg:"runs played and plain launches"
    (plays - 1, launches)
    counts

(* free_cache destroys a device's graphs and forgets its keys: a submission's
   next play is its first again, plain, and the one after makes its graph again.
   Each play stores its launches' own values. *)
let graphs_freed () =
  S.with_ @@ fun { d; g } ->
  let n = 37 in
  let out = B.create ~memory:Pinned d (4 * n) in
  let play first =
    let ((), made), counts =
      replaying g (fun () ->
          making g (fun () ->
              Rig.Point.wait (submitted (stores d ~first n) [| out |])))
    in
    equal (array int) ~msg:"the launches' words"
      (Array.init n (fun j -> first + j))
      (words out n);
    (made, counts)
  in
  let counts = pair int (pair int int) in
  let msg what = what ^ ": graphs made, runs played and plain launches" in
  equal counts ~msg:(msg "the first play") (0, (0, n)) (play 1);
  equal counts ~msg:(msg "the second play") (1, (1, 0)) (play 101);
  Rig.free_cache d;
  equal counts
    ~msg:(msg "the first play after free_cache")
    (0, (0, n))
    (play 201);
  equal counts
    ~msg:(msg "the second play after free_cache")
    (1, (1, 0))
    (play 301)

(* A free_cache while a graph's launches wait on COMPUTE:0 behind a kernel that
   spins destroys the graph all the same, and its queued launches run their own
   values once the kernel ends: a run of the graph's functions then plays plain,
   and its next play makes the graph again. The image loads before the kernel,
   since a load waits for the context's queued work. *)
let graphs_freed_queued () =
  S.with_ @@ fun ({ d; g } as t) ->
  if S.attribute watchdog <> 0 then
    skip ~reason:"a display watchdog ends long kernels" ();
  let n = 5 in
  let out = B.create ~memory:Pinned d (4 * 2 * n) in
  let run first =
    run_of d (List.init n (fun j -> store_id d (first + j) (first + j + 1)))
  in
  let first = run 0 and second = run n in
  for _ = 1 to 2 do
    Rig.Point.wait (submitted first [| out |])
  done;
  H.write (H.at out) (String.make (4 * 2 * n) '\000');
  let flag = require_some (C.alloc g Pinned 8) in
  let queued, after =
    Fun.protect ~finally:(fun () -> H.set64 (host flag) 1) @@ fun () ->
    let spun = spin t flag in
    let (), queued =
      replaying g (fun () -> ignore (submitted first [| out |] : Rig.Point.t))
    in
    Rig.free_cache d;
    equal bool ~msg:"the kernel, still spinning" false (Rig.Point.reached spun);
    let after =
      replaying g @@ fun () ->
      making g @@ fun () ->
      ignore (submitted second [| out |] : Rig.Point.t);
      let later = submitted second [| out |] in
      H.set64 (host flag) 1;
      Rig.Point.wait later
    in
    (queued, after)
  in
  C.free g flag;
  equal (pair int int) ~msg:"the queued run's played and plain launches" (1, 0)
    queued;
  let ((), made), counts = after in
  equal int ~msg:"the graphs made after free_cache" 1 made;
  equal (pair int int) ~msg:"runs played and plain launches after free_cache"
    (1, n) counts;
  equal (array int) ~msg:"each launch's own words"
    (Array.init (2 * n) (fun j -> j + 1))
    (words out (2 * n))

(* The test's executable, run with [jitless] where CUDA compiles no PTX, prints
   what loading fixtures/kernels.ptx on GPU 0 answers, then the counter of two
   submits of two [step]s each of fixtures/kernels.cubin, and the device's runs
   played through a graph and plain launches. *)
let jitless = "--jitless"

let print_jitless () =
  let ({ S.d; g } as t) = S.open_ () in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  (match Rig.Image.load d (S.fixture "kernels.ptx") with
  | Ok _ -> print_endline "loaded"
  | Error why -> print_endline why);
  match Rig.Image.load d (S.fixture "kernels.cubin") with
  | Error why -> print_string why
  | Ok image ->
      let counter = B.create ~memory:Pinned d 8 in
      H.set64 (H.at counter) 0;
      let step i =
        Rig_gpu_support.launching image "step" ~params:16
          [| (counter, Rig.Read_write, 0) |]
          (fun b -> Bytes.set_int64_le b 8 (Int64.of_int i))
      in
      Rig.Point.wait (S.submit_work t [ step 0; step 1 ]);
      Rig.Point.wait (S.submit_work t [ step 2; step 3 ]);
      let played, plain = C.replays g in
      Printf.printf "%d %d %d\n%!" (H.get64 (H.at counter)) played plain

(* A GPU whose driver compiles no PTX, as under CUDA_DISABLE_PTX_JIT=1 in a
   process of its own, loads a cubin, whose run of two launches plays plain,
   then through the graph its second play makes. *)
let jitless_graphs () =
  let arch = S.with_ (fun { g; _ } -> (C.facts g).arch) in
  if arch <> "sm_89" then
    skip ~reason:"fixtures/kernels.cubin is compiled for sm_89" ();
  setenv "CUDA_DISABLE_PTX_JIT" (Some "1");
  let out = Rig_support.child_output [ jitless ] in
  match String.split_on_char '\n' out with
  | [ ptx; ran; "" ] ->
      contains ~msg:"kernels.ptx's load"
        ~sub:"loading the image: CUDA_ERROR_JIT_COMPILATION_DISABLED" ptx;
      equal string ~msg:"the counter, runs played and plain launches" "4 1 2"
        ran
  | _ -> failf "the child printed %S" out

(* An allocation that CUDA refuses while the device's graphs hold its memory
   succeeds: the reclamation's second round destroys the graphs, whose memory
   then serves it, and the next play of their runs is their first again. A
   ceiling ([C.set_ceiling]) stands for a full GPU: it refuses what would not
   fit beside the memory the graphs hold, so the test fills no GPU. A kernel
   that spins for [graph_spin] is queued when the allocation starts: the round
   that destroys the graphs waits for the device's work, which may still read
   them, before it tries again, so the spin has ended when the allocation
   returns. *)
let graph_keys = 16
let graph_room = 48 * 1024 * 1024
let graph_spin = second / 20

let graph_memory_returns () =
  S.with_ @@ fun ({ S.d; g; _ } as t) ->
  let mark = launch (func (launch_image d) "mark") ~params:0 ~slot:(-1) in
  let runs =
    Array.init graph_keys (fun k ->
        run_of d (List.init (512 + k) (fun _ -> mark)))
  in
  let play run = Rig.Point.wait (submitted run [||]) in
  let (), made =
    making g (fun () ->
        Array.iter
          (fun run ->
            play run;
            play run)
          runs)
  in
  equal int ~msg:"graphs made" graph_keys made;
  let held = C.graph_bytes g in
  let nodes = List.init graph_keys (fun k -> 512 + k) in
  equal int ~msg:"bytes the graphs hold"
    ((graph_keys * 85 * 1024) + (8500 * List.fold_left ( + ) 0 nodes))
    held;
  let flag = require_some (C.alloc g Pinned 8) in
  H.set64 (host flag) 0;
  let spun = S.submit_work t [ S.launch t "spin" (address flag) graph_spin ] in
  C.set_ceiling g (held + graph_room - 1);
  Fun.protect ~finally:(fun () ->
      C.set_ceiling g 0;
      Rig.Point.wait spun;
      C.free g flag)
  @@ fun () ->
  (match B.create d graph_room with
  | b -> ignore (B.free b : bool)
  | exception Rig.Out_of_memory _ -> failf "%d bytes were refused" graph_room);
  equal bool ~msg:"the spin's value, as the allocation returns" true
    (Rig.Point.reached spun);
  equal int ~msg:"bytes the graphs hold after" 0 (C.graph_bytes g);
  let (), (_, plain) = replaying g (fun () -> play runs.(0)) in
  equal int ~msg:"the first run's next play, plain launches" 512 plain

let replay =
  group "replay"
    [
      test "a graph's node runs the bounds of a launch, made and rewritten"
        graph_bounds;
      test "a node CUDA refuses to make runs its run plain" (refused_node 1);
      test "a node CUDA refuses to rewrite runs its run plain" (refused_node 2);
      prop ~count:200
        "runs play in order, through a graph from a key's second play, cut at \
         a launch's first wait for COPY:0"
        order_case order_law;
      test "an image unloads while a graph holds its function" unload_graphed;
      test "one submission over many grids makes one graph" many_grids;
      test "free_cache gives back the graphs a submission made" graphs_freed;
      test
        "free_cache gives back a graph whose launches are queued, which run \
         their own values"
        graphs_freed_queued;
      test "a GPU whose driver compiles no PTX plays a cubin through a graph"
        jitless_graphs;
      test "an allocation takes the memory the device's graphs hold"
        graph_memory_returns;
    ]

(* The shared device: the stateful tests' programs use one device, opened by the
   first and closed when the run ends. *)

let shared = fixture ~teardown:S.close S.open_

(* map_host: the registry *)

module Registry = struct
  type area = Arena | Foreign | Split | Read_only
  type entry = { start : int; bytes : int; mutable maps : int }
  type region = Counted of entry | Uncounted
  type t = { mutable entries : entry list; mutable regions : region list }

  let arena = 4
  let pages a n = (a / H.page, (a + n - 1) / H.page)

  let shares (a, n) e =
    let lo, hi = pages a n and lo', hi' = pages e.start e.bytes in
    lo <= hi' && lo' <= hi

  let make () = { entries = []; regions = [] }

  let map ?(cover = fun label cond -> cover label cond) m (area, a, n) =
    match area with
    | Split ->
        let inside lo = lo <= a && a + n <= lo + H.page in
        let one = inside 0 || inside (2 * H.page) in
        cover "a range inside one of another owner's two allocations" one;
        cover "a range across another owner's two allocations"
          (a < H.page && a + n > 2 * H.page);
        if one then m.regions <- m.regions @ [ Uncounted ];
        one
    | Read_only ->
        cover "read-only memory" true;
        false
    | Foreign ->
        cover "memory CUDA locked for another owner" true;
        m.regions <- m.regions @ [ Uncounted ];
        true
    | Arena -> (
        let inside e = e.start <= a && a + n <= e.start + e.bytes in
        match List.find_opt inside m.entries with
        | Some e ->
            cover "a range inside a registered one, elsewhere"
              (a <> e.start || n <> e.bytes);
            cover "a range equal to a registered one"
              (a = e.start && n = e.bytes);
            e.maps <- e.maps + 1;
            m.regions <- m.regions @ [ Counted e ];
            true
        | None
          when List.exists
                 (fun e -> a < e.start + e.bytes && e.start < a + n)
                 m.entries ->
            cover "a range overlapping a registered one" true;
            false
        | None ->
            cover "a range sharing only a page with a registered one"
              (List.exists (shares (a, n)) m.entries);
            let e = { start = a; bytes = n; maps = 1 } in
            m.entries <- e :: m.entries;
            m.regions <- m.regions @ [ Counted e ];
            true)

  let free m i =
    let r = List.nth m.regions i in
    m.regions <- List.filteri (fun j _ -> j <> i) m.regions;
    match r with
    | Uncounted -> ()
    | Counted e ->
        e.maps <- e.maps - 1;
        if e.maps = 0 then begin
          cover "the last free of a registration" true;
          m.entries <- List.filter (fun e' -> e' != e) m.entries
        end

  (* The system *)

  type sys = {
    g : C.t;
    base : int;
    foreign : C.region;
    split : int; (* pages 0 and 2 page-locked by another owner *)
    read_only : int;
    lock : Mutex.t;
    mutable live : C.region list;
  }

  let at s a = s.base + a

  let start () =
    let g = (shared ()).g in
    let foreign = Option.get (C.alloc g Pinned (2 * H.page)) in
    let split = H.pages (3 * H.page) in
    S.register split H.page;
    S.register (split + (2 * H.page)) H.page;
    {
      g;
      base = H.pages (arena * H.page);
      foreign;
      split;
      read_only = H.pages ~read_only:true H.page;
      lock = Mutex.create ();
      live = [];
    }

  let release s =
    List.iter (C.free s.g) s.live;
    C.free s.g s.foreign;
    S.unregister s.split;
    S.unregister (s.split + (2 * H.page));
    H.free_pages s.split (3 * H.page);
    H.free_pages s.base (arena * H.page);
    H.free_pages s.read_only H.page

  let map_sys s (area, a, n) =
    let a =
      match area with
      | Arena -> at s a
      | Foreign -> host s.foreign + a
      | Split -> s.split + a
      | Read_only -> s.read_only + a
    in
    match C.map_host s.g a n with
    | Maps r ->
        Mutex.protect s.lock (fun () -> s.live <- s.live @ [ r ]);
        true
    | Never | No_room -> false

  let free_sys s i =
    C.free s.g (List.nth s.live i);
    Mutex.protect s.lock (fun () ->
        s.live <- List.filteri (fun j _ -> j <> i) s.live)

  (* CUDA holds every registered range locked, and no arena page that no
     registration shares. *)
  let invariant m s =
    List.iter
      (fun e ->
        equal bool
          ~msg:(strf "first byte of [%d, %d)" e.start (e.start + e.bytes))
          true
          (S.locked (at s e.start));
        equal bool
          ~msg:(strf "last byte of [%d, %d)" e.start (e.start + e.bytes))
          true
          (S.locked (at s (e.start + e.bytes - 1))))
      m.entries;
    for p = 0 to arena - 1 do
      if not (List.exists (shares (p * H.page, H.page)) m.entries) then
        equal bool ~msg:(strf "page %d" p) false (S.locked (at s (p * H.page)))
    done

  let range =
    let point = [ 0; 8; 2048; 4088; 4096; 4104; 8192; 12280 ] in
    let length = [ 8; 64; 2048; 4096; 4104; 8192 ] in
    let pp ppf (area, a, n) =
      Format.fprintf ppf "(%s, %d, %d)"
        (match area with
        | Arena -> "arena"
        | Foreign -> "foreign"
        | Split -> "split"
        | Read_only -> "read-only")
        a n
    in
    let scale x = x * H.page / 4096 in
    Gen.with_pp pp
      (Gen.frequency
         [
           ( 8,
             Gen.such_that
               (fun (_, a, n) -> a + n <= arena * H.page)
               (Gen.map
                  (fun (a, n) -> (Arena, scale a, scale n))
                  (Gen.pair (Gen.of_list point) (Gen.of_list length))) );
           (* One range drawn often, so that a range equal to a registered one
              is drawn too. It leaves most of its page to ranges that share only
              the page with it. *)
           (2, Gen.constant (Arena, 0, scale 64));
           ( 1,
             Gen.map
               (fun a -> (Foreign, scale a, 64))
               (Gen.of_list [ 0; 8; 4096 ]) );
           (* A split range starts in another owner's page: map_host would
              page-lock one in page 1 itself. *)
           ( 2,
             Gen.such_that
               (fun (_, a, n) -> a + n <= 3 * H.page)
               (Gen.map
                  (fun (a, n) -> (Split, scale a, scale n))
                  (Gen.pair
                     (Gen.of_list [ 0; 8; 4088; 8192; 8200 ])
                     (Gen.of_list [ 8; 64; 4096; 8200; 12288 ]))) );
           (1, Gen.constant (Read_only, 0, 64));
         ])
end

let registry =
  abstract "r" ~invariant:Registry.invariant ~release:Registry.release

let mapped =
  among int registry (fun m ->
      List.init (List.length m.Registry.regions) Fun.id)

(* On two domains which ranges a call finds registered depends on the order the
   calls ran in, so the model labels nothing there. *)
let registry_commands ~cover =
  [
    command "start" (Gen.unit @-> makes registry) Registry.make Registry.start;
    command "map_host"
      (registry ^-> Registry.range @-> returns bool)
      (Registry.map ~cover) Registry.map_sys;
    command "free"
      (registry ^-> mapped ^-> returns unit)
      Registry.free Registry.free_sys;
  ]

(* Graphs with launches queued *)

module Graphs = struct
  (* A part of a submit. [Step w] steps counter [w] through kernels.ptx's
     [step], which stores the next value only if the counter holds the launch's
     own. [Ids] runs launch.ptx's [ids] over [groups] of [threads], which stores
     [a + b k] into word [at + k] of out [o] for each thread [k]. [Copy o]
     copies the source's words into out [o], a part that is no launch, so it
     cuts the run. A launch that ran another launch's parameters, bounds or
     buffer, or out of order, leaves a counter or an out off the model's. *)
  type part =
    | Step of int
    | Ids of {
        o : int;
        at : int;
        a : int;
        b : int;
        groups : int;
        threads : int;
      }
    | Copy of int

  (* The functions of a submit's launches: one of a few sequences, so that keys
     recur, the last longer than 32. *)
  type fn = S | I

  let templates =
    [|
      [ S; I; I; S; I ]; List.init 34 (fun i -> if i mod 2 = 0 then I else S);
    |]

  (* The words of an out, and the most words an [Ids] stores. *)
  let out_words = 64
  let ids_words = 32

  (* A submit: its template, the out of its copy, if any, and the parts of each
     of its rounds, which share their functions, so a submit plays a shape one
     to three times. *)
  type submit = { template : int; copy : int option; rounds : part list list }

  let pp_part ppf = function
    | Step w -> Format.fprintf ppf "step%d" w
    | Ids { o; at; a; b; groups; threads } ->
        Format.fprintf ppf "ids%d@%d:%d+%dk/%dx%d" o at a b groups threads
    | Copy o -> Format.fprintf ppf "copy%d" o

  let pp ppf s =
    let round ppf ps =
      Format.fprintf ppf "[%a]"
        (Format.pp_print_list ~pp_sep:Format.pp_print_space pp_part)
        ps
    in
    Format.pp_print_list ~pp_sep:Format.pp_print_space round ppf s.rounds

  let part_of =
    let open Gen in
    function
    | S -> map (fun w -> Step w) (int_range 0 1)
    | I ->
        let+ o = int_range 0 1
        and+ at = int_range 0 (out_words - ids_words)
        and+ a = int_range 0 1000
        and+ b = int_range 0 3
        and+ groups = int_range 1 4
        and+ threads = int_range 1 (ids_words / 4) in
        Ids { o; at; a; b; groups; threads }

  (* A submit's rounds take a template's functions, and one submit in four puts
     a copy amid them. *)
  let submits : submit Gen.t =
    let open Gen in
    let parts fns =
      List.fold_right
        (fun f rest ->
          let+ p = part_of f and+ ps = rest in
          p :: ps)
        fns (constant [])
    in
    let amid copy ps =
      match copy with
      | None -> ps
      | Some o ->
          let at = List.length ps / 2 in
          List.filteri (fun i _ -> i < at) ps
          @ (Copy o :: List.filteri (fun i _ -> i >= at) ps)
    in
    with_pp pp
      (let* template = int_range 0 (Array.length templates - 1) in
       let+ rounds = list ~size:(int_range 1 3) (parts templates.(template))
       and+ copy =
         frequency [ (3, constant None); (1, map Option.some (int_range 0 1)) ]
       in
       { template; copy; rounds = List.map (amid copy) rounds })

  (* The source's word [k]. *)
  let source k = 5000 + k

  (* The reference: each counter's and each out's words once the work submitted
     ends; and the plays of each shape, a template and whether a copy cuts it,
     since the last free_cache, and the shapes played before it. A shape's first
     run, before any copy, is one key: copies and outs cut only the runs after a
     copy. The system's device starts with no key. *)
  type model = {
    counters : int array;
    outs : int array array;
    plays : (int * bool, int) Hashtbl.t;
    before : (int * bool, unit) Hashtbl.t;
  }

  let make () =
    {
      counters = [| 0; 0 |];
      outs = Array.init 2 (fun _ -> Array.make out_words 0);
      plays = Hashtbl.create 8;
      before = Hashtbl.create 8;
    }

  let run_part m = function
    | Step w -> m.counters.(w) <- m.counters.(w) + 1
    | Ids { o; at; a; b; groups; threads } ->
        for k = 0 to (groups * threads) - 1 do
          m.outs.(o).(at + k) <- a + (b * k)
        done
    | Copy o -> m.outs.(o) <- Array.init out_words source

  (* A shape's first play launches its first run plain, its second makes that
     run's graph, and later plays rewrite it. *)
  let submit ?(cover = fun label cond -> cover label cond) m s =
    let shape = (s.template, s.copy <> None) in
    cover "a run of more than 32 launches" (s.template = 1 && s.copy = None);
    cover "a run cut by a copy" (s.copy <> None);
    List.iter
      (fun parts ->
        let plays = Option.value ~default:0 (Hashtbl.find_opt m.plays shape) in
        cover "a shape's first play" (plays = 0);
        cover "a shape's second play" (plays = 1);
        cover "a shape's later play" (plays >= 2);
        cover "a shape's first play after a free_cache"
          (plays = 0 && Hashtbl.mem m.before shape);
        Hashtbl.replace m.plays shape (plays + 1);
        List.iter (run_part m) parts)
      s.rounds

  let free_cache m =
    Hashtbl.iter (fun shape _ -> Hashtbl.replace m.before shape ()) m.plays;
    Hashtbl.reset m.plays

  let read m = Array.concat (m.counters :: Array.to_list m.outs)

  (* The system: submits never wait, so a submit rewrites graphs whose earlier
     launches are still queued, and a free_cache destroys graphs whose launches
     may still be queued. A lock orders each value's calls, and two values'
     calls run concurrently; a free_cache takes no lock, so on two domains it
     runs beside a submit. *)
  type sys = {
    t : S.t;
    counters : B.t array;
    outs : B.t array;
    src : B.t;
    values : int array;
    lock : Mutex.t;
    mutable last : Rig.Point.t option;
  }

  let start () =
    let t = shared () in
    Rig.free_cache t.d;
    let pinned n = B.create ~memory:Pinned t.d n in
    let counter _ =
      let b = pinned 8 in
      H.set64 (H.at b) 0;
      b
    in
    let filled f =
      let b = pinned (4 * out_words) in
      for k = 0 to out_words - 1 do
        H.set32 (H.at b + (4 * k)) (f k)
      done;
      b
    in
    {
      t;
      counters = Array.init 2 counter;
      outs = Array.init 2 (fun _ -> filled (fun _ -> 0));
      src = filled source;
      values = [| 0; 0 |];
      lock = Mutex.create ();
      last = None;
    }

  let work s = function
    | Step w ->
        let v = s.values.(w) in
        s.values.(w) <- v + 1;
        Rig_gpu_support.launching (kernels_image s.t.d) "step" ~params:16
          [| (s.counters.(w), Rig.Read_write, 0) |]
          (fun b -> Bytes.set_int64_le b 8 (Int64.of_int v))
    | Ids { o; at; a; b; groups; threads } ->
        Rig_gpu_support.launching (launch_image s.t.d) "ids" ~params:24 ~groups
          ~threads
          [| (s.outs.(o), Rig.Read_write, 0) |]
          (fun p ->
            Bytes.set_int64_le p 0 (Int64.of_int (4 * at));
            Bytes.set_int64_le p 8 (Int64.of_int a);
            Bytes.set_int32_le p 16 (Int32.of_int b))
    | Copy o ->
        Rig_gpu_support.work
          Sub.(copy ~src:(Buffer s.src) ~dst:(Buffer s.outs.(o)))

  let submit_sys s sub =
    Mutex.protect s.lock (fun () ->
        List.iter
          (fun parts ->
            s.last <- Some (S.submit_work s.t (List.map (work s) parts)))
          sub.rounds)

  let free_cache_sys s = Rig.free_cache s.t.d
  let wait s = Option.iter Rig.Point.wait s.last

  let read_sys s =
    Mutex.protect s.lock (fun () ->
        wait s;
        let counter w = H.get64 (H.at s.counters.(w)) in
        let out o = words s.outs.(o) out_words in
        Array.concat [ [| counter 0; counter 1 |]; out 0; out 1 ])

  let release s = Mutex.protect s.lock (fun () -> wait s)
end

let graphs = abstract "c" ~release:Graphs.release

(* On two domains a submit's covers count once per order, so the model labels
   nothing there. *)
let graphs_commands ~cover =
  [
    command "start" (Gen.unit @-> makes graphs) Graphs.make Graphs.start;
    command "submit"
      (graphs ^-> Graphs.submits @-> returns unit)
      (Graphs.submit ~cover) Graphs.submit_sys;
    command "free_cache"
      (graphs ^-> returns unit)
      Graphs.free_cache Graphs.free_cache_sys;
    command "read" (graphs ^-> returns (array int)) Graphs.read Graphs.read_sys;
  ]

let stateful =
  group "stateful"
    [
      stateful ~count:100 ~steps:20 "map_host shares a host range both ways"
        (registry_commands ~cover);
      stateful ~count:20 ~domains:2
        "map_host from two domains shares a host range both ways"
        (registry_commands ~cover:(fun _ _ -> ()));
      stateful ~count:100 ~steps:30
        "runs play each launch's own values through graphs with launches \
         queued, across free_caches"
        (graphs_commands ~cover);
      stateful ~count:5 ~domains:2
        "runs from two domains play each launch's own values through graphs, \
         across free_caches"
        (graphs_commands ~cover:(fun _ _ -> ()));
    ]

let () =
  match Sys.argv with
  | [| _; arg |] when arg = unloadable -> print_unloadable ()
  | [| _; arg |] when arg = jitless -> print_jitless ()
  | _ ->
      exit
        (run "rig_cuda"
           [
             opening;
             facts;
             memory;
             host_memory;
             work;
             images;
             launches;
             timeline;
             replay;
             stateful;
           ])
