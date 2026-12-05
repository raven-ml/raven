(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The driver's work runs as programs hand it over, through rig. *)

open Windtrap
module N = Rig_nv
module A = Rig_nv_abi
module B = Rig.Buffer
module S = Rig_nv_support
module H = Rig_gpu_support.Host

let maps = Rig_gpu_support.mapped

let strf = Printf.sprintf

(* The code of the function an entry answered, if it answered one. *)
let code_of : Rig_edge.entry_answer -> int option = function
  | Entry e -> Some e.code
  | Absent | No_memory _ -> None

let second = 1_000_000_000
let host = S.host
let address = S.address
let alloc g kind n = require_some (N.alloc g kind n)
let on d b = require_some ~msg:"a borrow of host memory" (B.borrow d b)

(* Submits [producer]'s write of [h]. *)
let write_by producer h =
  let s = Rig_support.fixing producer [ (h, Rig.Read_write) ] in
  ignore (Rig.submit s ~buffers:[||] ~args:[||] : Rig.Point.t)

(* [d]'s read of host memory that [producer]'s work, submitted here, writes:
   work that uses it follows that work. *)
let behind producer d =
  let h = Rig_support.shared () in
  write_by producer h;
  (on d h, Rig.Read)
let still = Rig_gpu_support.still

(* Waits for [g]'s word to reach [v], then checks that it stays at [v] for
   [ms]. The work up to [v] runs once the GPU's other processes let it, and
   the work the test holds keeps the word at [v] after. *)
let held_at ?(msg = "the word") g v ~ms =
  while N.signaled g < v do
    Domain.cpu_relax ()
  done;
  still ~msg int v (fun () -> N.signaled g) ~ms

(* The [n] unsigned 32-bit words at [a]. *)
let words32 a n = List.init n (fun i -> H.get32 (a + (4 * i)))

(* [f ()], the host word [w] set to [x] after it whether it returns or raises,
   so that work held on [w] ends. *)
let releasing w x f = Fun.protect ~finally:(fun () -> H.set64 (host w) x) f

(* The entry of a segment that writes [x] at [a] once the channel's earlier work
   completed, and of one that waits until the word at [a] is at least [x]. *)
let release l a x = S.segment l (A.Method.release (Int a) (Int x))
let acquire l a x = S.segment l (A.Method.acquire (Int a) (Int x))

(* A kernel that copies [n] bytes from the address [src] to [dst], starting [ns]
   nanoseconds late. *)
let copy_after l k ?(ns = 0) ~dst ~src n =
  S.launch l k "copy_after" ~blocks:1 [ ns; dst; src; n ]

(* Driver devices the tests stop themselves *)

(* The GPU in rig under a name of its own, opened by [make] (defaults to the
   suite's open), for the tests of the driver's own stop: rig hands it work, and
   the test stops its handle itself. *)
let handed =
  let n = Atomic.make 0 in
  fun ?make () -> S.handed ?make (strf "NV:own-%d" (Atomic.fetch_and_add n 1))

(* GPUs *)

let gpus =
  group "GPUs"
    [
      test "an NVIDIA display controller is a GPU" (fun () ->
          equal (list bool)
            [ true; true; false; false ]
            (List.map
               (fun (vendor, class_) -> N.is_gpu ~vendor ~class_)
               [
                 (0x10de, 0x030000);
                 (0x10de, 0x030200);
                 (0x10de, 0x040300);
                 (0x1002, 0x030000);
               ]));
    ]

(* A path's locks *)

(* What a take of [l] answers: ["refused"] for the [Invalid_argument] of a
   take inside a path's lock, ["taken"] once it returns. *)
let take l =
  match N.Lock.protect l ignore with
  | () -> "taken"
  | exception Invalid_argument why
    when String.starts_with
           ~prefix:"Rig_nv: a lock taken inside one of its rank or a later one"
           why ->
      "refused"

(* A lock counts among its thread's locks while it is held. Its holder's
   take of it or of another path's lock raises having taken nothing, and its
   holder's try of either answers [false]; it is given back as its function
   returns or raises. *)
let test_lock () =
  let l = N.Lock.create () and other = N.Lock.create () in
  let before = Rig_edge_primitive.holds () in
  let held, again, nested, tried, tried_other =
    N.Lock.protect l (fun () ->
        let held = Rig_edge_primitive.holds () - before in
        let again = take l and nested = take other in
        let tried = N.Lock.try_protect l (fun () -> fail "ran") in
        let tried_other = N.Lock.try_protect other (fun () -> fail "ran") in
        (held, again, nested, tried, tried_other))
  in
  equal ~msg:"locks held inside" int 1 held;
  equal ~msg:"the holder's take" string "refused" again;
  equal ~msg:"the holder's take of another path's lock" string "refused"
    nested;
  equal ~msg:"the holder's try" bool false tried;
  equal ~msg:"the holder's try of another path's lock" bool false tried_other;
  equal ~msg:"the other lock outside" string "taken" (take other);
  equal ~msg:"locks held after" int 0 (Rig_edge_primitive.holds () - before);
  raises Exit (fun () -> N.Lock.protect l (fun () -> raise Exit));
  equal ~msg:"locks held after a raise" int 0
    (Rig_edge_primitive.holds () - before);
  equal ~msg:"a take after" string "taken" (take l);
  equal ~msg:"a try after" bool true (N.Lock.try_protect l ignore)

(* A try answers [false], having run nothing, while another thread holds the
   lock. *)
let test_try_held () =
  let l = N.Lock.create () in
  let taken = Atomic.make false and release = Atomic.make false in
  let holder =
    Domain.spawn (fun () ->
        N.Lock.protect l (fun () ->
            Atomic.set taken true;
            while not (Atomic.get release) do
              Domain.cpu_relax ()
            done))
  in
  while not (Atomic.get taken) do
    Domain.cpu_relax ()
  done;
  let tried = N.Lock.try_protect l (fun () -> fail "ran") in
  Atomic.set release true;
  Domain.join holder;
  equal ~msg:"a try while another thread holds it" bool false tried;
  equal ~msg:"a try after" bool true (N.Lock.try_protect l ignore)

let locks =
  group "a path's locks"
    [
      test "count while held, refuse their holder's take, and go back"
        test_lock;
      test "answer a try while another thread holds them" test_try_held;
    ]

(* Parameters *)

let widths = [ 1; 2; 4; 8 ]
let bytes_of p = List.init (Bigarray.Array1.dim p) (fun i -> Char.code p.{i})

(* A field of 1, 2, 4 or 8 bytes in parameters of up to 32 bytes, its last
   possible place drawn at a fixed weight, and a value to write to it. *)
let field =
  let open Gen in
  let* n = of_list ~pp:Format.pp_print_int widths in
  let* size = int_range n 32 in
  let+ at = frequency [ (3, int_range 0 (size - n)); (1, constant (size - n)) ]
  and+ x = int in
  (size, (at, n), x)

let field_law (size, (at, n), x) =
  cover "the field ends the parameters" (at + n = size);
  cover "8 bytes" (n = 8);
  let p = N.params size in
  N.set p (at, n) x;
  let byte i =
    if i < at || i >= at + n then 0 else (x asr (8 * (i - at))) land 0xff
  in
  equal (list int) ~msg:"the bytes, little-endian" (List.init size byte)
    (bytes_of p);
  let unsigned = if n = 8 then x else x land ((1 lsl (8 * n)) - 1) in
  equal int ~msg:"the field read back" unsigned (N.get p (at, n))

let refused msg f = raises_match ~msg Exn.invalid_arg f

let parameters =
  group "parameters"
    [
      cases "params n is n zero bytes" ~id:string_of_int [ 0; 1; 17 ] (fun n ->
          equal (list int) (List.init n (fun _ -> 0)) (bytes_of (N.params n)));
      prop "a field reads back the low bytes written to it, little-endian"
        field field_law;
      cases "a field of another width is refused" ~id:string_of_int
        [ 0; 3; 5; 16; -1 ]
        (fun n ->
          let p = N.params 32 in
          refused "get" (fun () -> N.get p (0, n));
          refused "set" (fun () -> N.set p (0, n) 0));
      cases "a field past the parameters is refused" ~id:string_of_int widths
        (fun n ->
          let p = N.params 8 in
          List.iter
            (fun at ->
              refused "get" (fun () -> N.get p (at, n));
              refused "set" (fun () -> N.set p (at, n) 0))
            [ -1; 8 - n + 1 ]);
    ]

(* Facts *)

let digits s = String.for_all (function '0' .. '9' -> true | _ -> false) s

let facts () =
  S.with_driver @@ fun g ->
  let f = N.facts g in
  starts_with ~prefix:"sm_" f.arch;
  equal bool
    ~msg:(strf "%s ends in digits" f.arch)
    true
    (String.length f.arch > 3
    && digits (String.sub f.arch 3 (String.length f.arch - 3)));
  greater int ~msg:"budget" ~than:0 f.budget;
  equal
    (list (pair string (list string)))
    [ ("COMPUTE:0", [ "Words"; "Launch" ]); ("COPY:0", [ "Words"; "Copy" ]) ]
    (List.map
       (fun (q : Rig_edge.queue) ->
         ( q.name,
           List.map
             (function
               | Rig_edge.Words -> "Words"
               | Fill -> "Fill"
               | Copy -> "Copy"
               | Launch -> "Launch")
             q.runs ))
       f.queues);
  equal (option int) ~msg:"the copy engine" (Some 1) f.copy_engine;
  equal int ~msg:"alignment" 4096 f.alignment;
  equal bool ~msg:"completion is the store" true (f.completion = Store);
  equal (list bool) ~msg:"waits on stores, hosts" [ true; true ]
    [ f.waits.stores; f.waits.hosts ];
  equal bool ~msg:"may block" false f.may_block;
  let w = N.locate f.word in
  equal nativeint ~msg:"the word's handle is its address"
    (Nativeint.of_int (Option.get w.address))
    w.handle;
  equal int ~msg:"the word starts at 0" 0 (H.get64 (Option.get w.host));
  equal int ~msg:"signaled reads the word" 0 (N.signaled g)

let capability () =
  S.with_driver @@ fun g ->
  let c = N.capability g in
  mem int ~msg:"compute class" c.compute_class [ 0xc7c0; 0xc9c0; 0xcec0 ];
  List.iter
    (fun (what, n) -> greater int ~msg:what ~than:0 n)
    [
      ("gpcs", c.gpcs);
      ("tpcs_per_gpc", c.tpcs_per_gpc);
      ("sms_per_tpc", c.sms_per_tpc);
      ("warps_per_sm", c.warps_per_sm);
    ];
  List.iter
    (fun (what, w) ->
      at_least int ~msg:what ~than:N.windows w;
      less int ~msg:what ~than:(1 lsl 40) w)
    [ ("shared window", c.shared_window); ("local window", c.local_window) ];
  equal (result unit string) ~msg:"local 0" (Ok ()) (c.local 0)

(* rig finds the record the device's facts declare, and none on the host. *)
let declared () =
  S.with_ @@ fun t ->
  (match Rig.capability t.d A.key with
  | Some c -> equal bool ~msg:"the record" true (c == N.capability t.g)
  | None -> fail "no record under the key");
  is_none ~msg:"the host" (Rig.capability Rig.host A.key)

(* The host addresses every kind but Device memory. The GPU addresses the
   kinds the host addresses below the windows, and Device memory outside
   them. Mapped memory is made where the facts say. *)
let kinds_of_memory () =
  S.with_driver @@ fun g ->
  List.iter
    (fun (name, kind) ->
      let r = alloc g kind 4096 in
      equal bool
        ~msg:(name ^ ": the host addresses it")
        (kind <> Device)
        (Option.is_some (N.locate r).host);
      let first = address r and last = address r + 4095 in
      if kind <> Device then
        less int ~msg:(name ^ ": its last byte") ~than:N.windows last
      else if last >= N.windows then
        at_least int ~msg:"Device: its first byte, its last past the windows"
          ~than:(1 lsl 40) first;
      N.free g r)
    (Rig_edge.[ ("Device", Device); ("Pinned", Pinned) ]
    @ if (N.facts g).mapped then [ ("Mapped", Rig_edge.Mapped) ] else []);
  if not (N.facts g).mapped then
    is_none ~msg:"Mapped memory where the facts say none"
      (N.alloc g Rig_edge.Mapped 4096);
  if (N.facts g).maps_host then begin
    let p = H.pages H.page in
    let r =
      require_some ~msg:"map_host"
        (maps (N.map_host g p H.page))
    in
    less int ~msg:"map_host: its last byte" ~than:N.windows
      (address r + H.page - 1);
    N.free g r;
    H.free_pages p H.page
  end

let facts =
  group "facts"
    [
      test "states a GPU's facts" facts;
      test "declares the GPU to compiled code" capability;
      test "rig finds its record" declared;
      test "gives memory of each kind where the host and the GPU reach it"
        kinds_of_memory;
    ]

(* Memory *)

(* A copy of more bytes than the copy engine moves at once, out to GPU memory at
   an odd offset and back. *)
let long_copy () =
  S.with_ @@ fun t ->
  let n = A.Method.max_copy + 4099 in
  let h, ha = S.shared t n in
  let d = B.view (B.create t.d (n + 1)) ~first:1 ~length:n in
  S.pattern ha n 3;
  S.run t [| S.copy ~dst:d h |];
  S.pattern ha n 4;
  S.run t [| S.copy ~dst:h d |];
  equal int ~msg:"the first byte that differs" (-1) (S.mismatch ha n 3)

let refusal () =
  S.with_driver @@ fun g ->
  for _ = 1 to 100 do
    is_none ~msg:"twice the budget" (N.alloc g Device (2 * (N.facts g).budget))
  done;
  N.free g (require_some ~msg:"64 MiB after" (N.alloc g Device (64 lsl 20)))

(* Host memory no page backs is refused for good: map_host answers Never. *)
let refused_host () =
  S.with_driver @@ fun g ->
  let p = H.pages H.page in
  H.free_pages p H.page;
  let refusal = Rig_gpu_support.refusal in
  equal string ~msg:"an unmapped page" "Never" (refusal (N.map_host g p 8));
  equal string ~msg:"address 0" "Never" (refusal (N.map_host g 0 8))

(* So is a page of a file mapped shared, where Linux refuses the kernel
   driver's long-term pin for writing: on x86-64 from Linux 6.5 on, for a file
   whose file system tracks its dirty pages. The file lies beside the suite. *)
let kernel () =
  In_channel.with_open_text "/proc/sys/kernel/osrelease" input_line

let pins_refused () =
  Rig.instruction_set Rig.host = "x86_64"
  && Scanf.sscanf (kernel ()) "%d.%d" (fun major minor ->
         major > 6 || (major = 6 && minor >= 5))

(* The type of the file system that holds [path]: that of the mount point in
   /proc/self/mounts that is its longest prefix. *)
let file_system path =
  let mounts =
    In_channel.with_open_text "/proc/self/mounts" In_channel.input_lines
  in
  let within (best, kind) l =
    match String.split_on_char ' ' l with
    | _ :: dir :: k :: _ when String.starts_with ~prefix:dir path ->
        if String.length dir > String.length best then (dir, k)
        else (best, kind)
    | _ -> (best, kind)
  in
  snd (List.fold_left within ("", "") mounts)

let refused_file () =
  S.with_driver @@ fun g ->
  if not (pins_refused ()) then
    skip ~reason:"Linux takes long-term pins of shared file mappings" ();
  if file_system (Sys.getcwd ()) = "tmpfs" then
    skip ~reason:"tmpfs tracks no dirty pages" ();
  let path = Filename.temp_file ~temp_dir:(Sys.getcwd ()) "rig-nv" ".map" in
  Fun.protect ~finally:(fun () -> Sys.remove path) @@ fun () ->
  let fd = Unix.openfile path [ O_RDWR ] 0o600 in
  let file =
    Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
    Unix.map_file fd Bigarray.char Bigarray.c_layout true [| H.page |]
  in
  let a = H.data (Bigarray.array1_of_genarray file) in
  equal string ~msg:"a file's shared mapping" "Never"
    (Rig_gpu_support.refusal (N.map_host g a 8));
  ignore (Sys.opaque_identity file)

(* Two host ranges that end in one page at different places both map, and
   each frees on its own: [0, 1.5) pages and [1.25, 3) pages. *)
let shared_page () =
  S.with_driver @@ fun g ->
  if (N.facts g).maps_host then begin
    let p = H.pages (3 * H.page) in
    let q = H.page / 4 in
    let a = require_some ~msg:"the first" (maps (N.map_host g p (6 * q))) in
    let b =
      require_some ~msg:"the second, which shares a page"
        (maps (N.map_host g (p + (5 * q)) (7 * q)))
    in
    N.free g a;
    N.free g b;
    H.free_pages p (3 * H.page)
  end

(* Views a GPU's reopened device makes of memory the GPU already maps: each
   view keeps it mapped until its own free, whichever view goes first, and the
   memory's own region goes after them, as rig frees them. *)
let views_of_mapped () =
  let n = 4096 in
  let a = S.driver () in
  let src = alloc a Pinned n in
  S.pattern (host src) n 5;
  S.stop_driver a;
  S.with_ @@ fun t ->
  let view () =
    require_some ~msg:"a view of memory its GPU maps"
      (maps (N.map_peer t.g a src))
  in
  let v = view () in
  let v' = view () in
  N.free t.g v;
  let k = S.kernels t in
  let l = S.launches t.g in
  let out = alloc t.g Pinned n in
  S.run t [| S.words (copy_after l k ~dst:(address out) ~src:(address v') n) |];
  equal int ~msg:"the first byte that differs" (-1) (S.mismatch (host out) n 5);
  S.free_launches l;
  N.free t.g out;
  N.free t.g v';
  N.free a src

(* The process is the only user of a GPU it drives over PCI, whose
   capacity's free is the page tables' own count: a buffer lowers it by at
   least its pages, and once rig returns the buffer's memory it is back where
   it was. *)
let pci_capacity () =
  if S.path () <> Some Pci then
    skip ~reason:"no GPU that the process drives over PCI" ();
  S.with_ @@ fun t ->
  let free () = (require_some ~msg:"capacity" (Rig.capacity t.S.d)).free in
  let before = free () in
  let n = 64 lsl 20 in
  let b = B.create t.S.d n in
  at_least ~msg:"the pages it took" int ~than:n (before - free ());
  is_true ~msg:"freed" (B.free b);
  Rig.free_cache t.S.d;
  equal ~msg:"returned" int before (free ())

let memory =
  group "memory"
    [
      test "over PCI, a buffer's pages leave the free memory until it goes"
        pci_capacity;
      test "a view of memory its GPU maps lasts until its own free"
        views_of_mapped;
      test "a copy longer than the copy engine's is the identity" long_copy;
      test
        "an allocation past the GPU's memory is None, and gives back what it \
         took"
        refusal;
      test "map_host answers Never for host memory no page backs" refused_host;
      test
        "map_host answers Never for a file's shared mapping Linux will not pin"
        refused_file;
      test "map_host maps host ranges that share a page at different ends"
        shared_page;
    ]

(* Another function's DMA

   The GPU's own function stands for the other one, as every machine has it.
   Through NVIDIA's kernel driver the device exports a dma-buf. Its bytes are
   not checked here: the export leaves bAllowMmap off, so the host cannot map
   the dma-buf (nv-dmabuf.c), and no other API of this process imports one.
   Only a NIC that registers it can read them. Over PCI, a GPU taken
   physically gives bus ranges and stays taken until its process exits, so a
   child of the suite makes that export, and the GPU opens again once the
   child is gone. Behind an IOMMU that translates, which a device that maps
   host memory shows, no other function reaches the memory at a bus address:
   the export is refused, naming the GPU, and keeps nothing, so the GPU opens
   again in the process. *)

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
    (List.nth_opt (require_ok (Rig_nv_pci.buses ())) 0)
    (Some fn);
  fn

let exports_dmabuf () =
  S.with_ @@ fun { d; _ } ->
  let fn = gpu_bus d in
  List.iter
    (fun n ->
      match B.dma (B.create d n) ~fn with
      | Error why when Rig_gpu_support.has ~sub:"open kernel modules" why ->
          skip ~reason:why ()
      | Error why -> failf "%d bytes: %s" n why
      | Ok (Bus _) -> fail "the kernel driver's path gives a dma-buf"
      | Ok (Dmabuf { fd; offset }) -> (
          Fun.protect ~finally:(fun () -> Rig_gpu_support.Dmabuf.close fd)
          @@ fun () ->
          equal ~msg:"close-on-exec" bool true
            (Rig_gpu_support.Dmabuf.cloexec fd);
          equal ~msg:"the region's offset" int 0 offset;
          match Rig_gpu_support.Dmabuf.size fd with
          | Some bytes -> at_least ~msg:"its bytes" int ~than:n bytes
          | None -> fail "the descriptor is no dma-buf"))
    dma_sizes;
  refuses_strangers d

(* In the child: the bytes at the ranges are the buffer's, through BAR 1, the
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
  | Error why when Rig_gpu_support.has ~sub:small_bar why ->
      S.close t;
      Rig_gpu_support.skipped why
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
        (Rig_gpu_support.bar_bytes fn ~bar:1 runs n));
  refuses_strangers t.d;
  S.close t;
  match Rig.open_ (S.opener 0) with
  | Ok d ->
      Rig.close d;
      fail "the GPU opened again in the process"
  | Error why -> contains ~sub:"given to another PCI function" why

(* Whether the GPU is behind an IOMMU that translates; if it is, [dma] refuses
   and the export is checked here. *)
let refused_behind_iommu () =
  S.with_ @@ fun t ->
  if not (N.facts t.g).maps_host then false
  else begin
    let fn = gpu_bus t.d in
    let why = require_error (B.dma (B.create t.d (1 lsl 16)) ~fn) in
    contains ~msg:"names the GPU" ~sub:fn why;
    contains ~msg:"names the IOMMU" ~sub:"IOMMU" why;
    refuses_strangers t.d;
    true
  end

let exports () =
  match S.path () with
  | Some Pci ->
      if not (refused_behind_iommu ()) then Rig_gpu_support.child dma_child;
      S.with_ ignore
  | Some Kernel | None -> exports_dmabuf ()

let dma =
  group "another function's DMA"
    [
      test
        "dma exports a dma-buf through the kernel driver, or over PCI bus \
         ranges that keep the GPU until the process exits, refused behind an \
         IOMMU"
        exports;
    ]

(* Work *)

(* [t] launches [double_index], which computes. *)
let doubles t =
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1000 in
  let out = alloc t.g Pinned (4 * n) in
  S.run t
    [| S.words (S.launch l k "double_index" ~blocks:4 [ address out; n ]) |];
  equal (list int) (List.init n (fun i -> 2 * i)) (words32 (host out) n);
  S.free_launches l;
  N.free t.g out

let launch () = S.with_ doubles

let misuse () =
  S.with_driver @@ fun g ->
  let raises name f = raises_match ~msg:name Exn.invalid_arg f in
  raises "alloc of 0 bytes" (fun () -> N.alloc g Device 0);
  raises "map_host of 0 bytes" (fun () -> N.map_host g (host (S.word g)) 0)

(* A wait on another device's word in host memory wherever the process placed
   it, such as above 2^40, the widest address a channel's semaphore names: a
   Polled device's. *)
let high_word () =
  S.with_ @@ fun t ->
  let module P = Rig_support.Polled in
  let pd, p = P.open_ "POLLED:high" in
  Fun.protect ~finally:(fun () -> Rig.close pd) @@ fun () ->
  let word = require_some (P.locate (P.facts p).word).host in
  at_least int ~msg:"the word's host address" ~than:(1 lsl 40) word;
  let after = behind pd t.d in
  let b = alloc t.g Pinned 16 in
  H.set64 (host b) 0;
  let l = S.launches t.g in
  let s =
    Rig.Submission.make ~fixed:[ after ] t.d
      [| S.words (release l (address b) 9) |]
  in
  let v = Rig.submit s ~buffers:[||] ~args:[||] in
  held_at t.g (Rig.Point.value v - 1) ~ms:20;
  ignore (P.run p);
  Rig.Point.wait v;
  equal int ~msg:"released" 9 (H.get64 (host b));
  S.free_launches l;
  N.free t.g b

(* A submission waits in its channels on every producer it follows, however
   many: 300 Polled devices' values, more than a fixed reserve of waits held,
   none of them reached when the submit returns. *)
let many_waits () =
  S.with_ @@ fun t ->
  let module P = Rig_support.Polled in
  let producers = List.init 300 (fun i -> P.open_ (strf "POLLED:wait-%d" i)) in
  let close () = List.iter (fun (d, _) -> Rig.close d) producers in
  Fun.protect ~finally:close @@ fun () ->
  let afters = List.map (fun (d, _) -> behind d t.d) producers in
  let s = Rig.Submission.make ~fixed:afters t.d [||] in
  let v = Rig.submit s ~buffers:[||] ~args:[||] in
  let reached = List.filter (fun (_, p) -> P.queued p = 0) producers in
  equal int ~msg:"producers reached on the host" 0 (List.length reached);
  List.iter (fun (_, p) -> ignore (P.run p)) producers;
  Rig.Point.wait v

(* A ring entry cut in half is refused when submitted, and no value is
   assigned. *)
let refused () =
  S.with_ @@ fun t ->
  let base = Rig.submitted t.d in
  raises_match ~msg:"one ring word" (Exn.invalid_arg ~sub:"never fit")
    (fun () -> S.submit t [| S.words [| 0 |] |]);
  equal int ~msg:"values assigned" base (Rig.submitted t.d)

let work =
  group "work"
    [
      test "a kernel scheduled from a ring entry computes" launch;
      test "an allocation or mapping of no bytes raises" misuse;
      test "a wait holds work on another device's host word above 2^40"
        high_word;
      test "a submission waits in its channels on 300 producers" many_waits;
      test "a submission of half a ring entry raises" refused;
    ]

(* Launches, through rig. The conformance suite states the laws every driver's
   launches keep; these are NV's. *)

module Sub = Rig.Submission

let launch_image =
  Rig_gpu_support.loader (fun () -> S.fixture "launch_sm89.cubin")

let kernel_image =
  Rig_gpu_support.loader (fun () -> S.fixture "kernels_sm89.cubin")

let grid_image =
  Rig_gpu_support.loader (fun () -> S.fixture "grid_params_sm89.cubin")

(* A ref at [at] to [slot], which the work writes unless [use] says. *)
let refer ?(use = Sub.write) at slot = use slot ~at

(* [kernel] of [image], with [params] bytes of parameters. *)
let launch_part image kernel ~params refs =
  Sub.launch ~refs (require_some (Rig.Image.resolve image kernel)) ~params
let copy_part ~dst src = Sub.(copy ~src:(Buffer src) ~dst:(Buffer dst))

(* The [n] 32-bit words of [b] from byte [at], copied to the host. *)
let words b ~at n =
  let h = B.create Rig.host (4 * n) in
  B.copy ~src:(B.view b ~first:at ~length:(4 * n)) ~dst:h;
  B.read h Bigarray.int32 (fun a ->
      Array.init n (fun i -> Int32.to_int a.{i} land 0xffff_ffff))

let submitted (s, args) ~buffers = Rig.submit s ~buffers ~args

(* The values of a launch over [groups] of [threads] (each defaults to one)
   with [shared] bytes of dynamic shared memory and [params] bytes of
   parameters, 0. *)
let launch_args ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1)) ?(shared = 0)
    params =
  { Sub.groups; threads; shared; params = Bytes.make params '\000' }

(* Writes [ids]'s parameters into [v]: its words from [out] [offset] bytes on
   hold [a + b * k]. *)
let ids_params v ~offset ~a ~b =
  Bytes.set_int64_le v.Sub.params 0 (Int64.of_int offset);
  Bytes.set_int64_le v.Sub.params 8 (Int64.of_int a);
  Bytes.set_int32_le v.Sub.params 16 (Int32.of_int b)

(* A launch of [kernel] (fixtures/launch.cu) over [groups] of [threads] with
   [shared] bytes of dynamic shared memory, on [d], into a buffer of its own:
   its submission and its values. *)
let launching ?(kernel = "ids") ?(params = 24) d ~groups ~threads ~shared =
  let image = launch_image d in
  let s =
    Sub.make d [| launch_part image kernel ~params [| refer 0 0 |] |]
  in
  (s, [| launch_args ~groups ~threads ~shared params |])

(* The most dynamic shared memory a block of [rotate] takes on [g]. *)
let dynamic_shared g =
  let c =
    require_ok ~pp:Format.pp_print_string
      (A.Cubin.of_string (S.fixture "launch_sm89.cubin"))
  in
  let k = require_some (A.Cubin.kernel c "rotate") in
  A.Launch.dynamic_shared
    (require_ok ~pp:Format.pp_print_string (A.Launch.make (N.capability g) k))

(* Launches past NV's limits are refused before any value, and the device stays
   live. The image's load takes values of its own. *)
let refused_launches () =
  S.with_ @@ fun { d; g } ->
  let out = B.create d 4096 in
  ignore (launch_image d);
  let loaded = Rig.submitted d in
  let refuses msg ?kernel ?params ?(groups = (1, 1, 1)) ?(threads = (1, 1, 1))
      ?(shared = 0) () =
    let run = launching ?kernel ?params d ~groups ~threads ~shared in
    raises_match ~msg (Exn.invalid_arg ~sub:"never fit") (fun () ->
        submitted run ~buffers:[| out |])
  in
  (* More threads than the function has, which submit refuses. *)
  List.iter
    (fun threads ->
      let l = launching d ~groups:(1, 1, 1) ~threads ~shared:0 in
      raises_match (Exn.invalid_arg ~sub:"threads per group") (fun () ->
          submitted l ~buffers:[| out |]))
    [ (1025, 1, 1); (1024, 2, 1) ];
  refuses "65536 groups along y" ~groups:(1, 65536, 1) ();
  refuses "65536 groups along z" ~groups:(1, 1, 65536) ();
  refuses "2^31 groups along x" ~groups:(1 lsl 31, 1, 1) ();
  refuses "65 threads along z" ~threads:(1, 1, 65) ();
  refuses "a byte of shared memory past the most, rounded to 128"
    ~kernel:"rotate" ~params:16
    ~shared:(dynamic_shared g + 1)
    ();
  equal int ~msg:"values assigned" loaded (Rig.submitted d);
  equal (option string) ~msg:"the device's loss" None (Rig.lost d);
  let ((_, args) as l) =
    launching d ~groups:(1, 1, 65535) ~threads:(1024, 1, 1) ~shared:0
  in
  ids_params args.(0) ~offset:0 ~a:0 ~b:1;
  let out = B.create d (4 * 65535 * 1024) in
  Rig.Point.wait (submitted l ~buffers:[| out |])

(* A launch takes as much dynamic shared memory as a block may beside its
   own: one word past 48 KiB, 64 KiB and the most, 99 KiB on sm_89. [rotate]
   goes through the last 1 KiB of its shared memory, and at the most through
   the first 1 KiB too. *)
let most_shared_memory () =
  S.with_ @@ fun { d; g } ->
  let value i g = (5 + (3 * i) + (7 * g)) land 0xffff_ffff in
  let last shared = (shared, (shared / 4) - 256) in
  List.iter
    (fun (shared, first) ->
      let ((_, args) as l) =
        launching ~kernel:"rotate" ~params:16 d ~groups:(2, 1, 1)
          ~threads:(256, 1, 1) ~shared
      in
      Bytes.set_int32_le args.(0).Sub.params 8 5l;
      Bytes.set_int32_le args.(0).Sub.params 12 (Int32.of_int first);
      let out = B.create d (4 * 512) in
      Rig.Point.wait (submitted l ~buffers:[| out |]);
      equal (array int)
        ~msg:(strf "the words of %d bytes from word %d" shared first)
        (Array.init 512 (fun i ->
             let g = i / 256 in
             value ((g * 256) + ((i + 1) mod 256)) g))
        (words out ~at:0 512))
    [
      last ((48 * 1024) + 4);
      last (64 * 1024);
      last (dynamic_shared g);
      (dynamic_shared g, 0);
    ]

(* Functions with static shared memory run with no dynamic shared memory, alone
   and chained, over one group and over several. *)
let static_shared () =
  S.with_ @@ fun { d; _ } ->
  let image = launch_image d in
  let value k i g = (k + (3 * i) + (7 * g)) land 0xffff_ffff in
  let expect ~groups ~threads k =
    Array.init (groups * threads) (fun i ->
        let g = i / threads in
        value k ((g * threads) + ((i + 1) mod threads)) g)
  in
  List.iter
    (fun (groups, threads) ->
      let n = groups * threads in
      let a = B.create d (4 * n) and b = B.create d (4 * n) in
      let turn slot = launch_part image "turn" ~params:12 [| refer 0 slot |] in
      let s =
        Sub.make d
          [| turn 0; turn 1 |]
      in
      let args =
        Array.map
          (fun k ->
            let v =
              launch_args ~groups:(groups, 1, 1) ~threads:(threads, 1, 1) 12
            in
            Bytes.set_int32_le v.Sub.params 8 (Int32.of_int k);
            v)
          [| 5; 9 |]
      in
      Rig.Point.wait (submitted (s, args) ~buffers:[| a; b |]);
      let msg = strf "%d groups of %d" groups threads in
      equal (array int) ~msg (expect ~groups ~threads 5) (words a ~at:0 n);
      equal (array int) ~msg (expect ~groups ~threads 9) (words b ~at:0 n))
    [ (1, 1); (1, 32); (4, 256) ]

(* A function whose switch is a jump table in its constant bank 2 reads it: pick
   (fixtures/launch.cu) over one group of 32 threads, for each type of element.
   Bank 0 is not the only bank a launch binds. *)
let jump_table () =
  S.with_ @@ fun { d; _ } ->
  let image = launch_image d in
  let n = 32 in
  let data = Bytes.create (8 * n) in
  for i = 0 to n - 1 do
    Bytes.set_int64_le data (8 * i)
      (Int64.of_int (i * 0x0123_4567_89ab lxor (-1 lsl 40)))
  done;
  let floats = Bytes.create (8 * n) and doubles = Bytes.create (8 * n) in
  for i = 0 to n - 1 do
    let x = (float_of_int i *. 1.5) -. 7. in
    Bytes.set_int32_le floats (4 * i) (Int32.bits_of_float x);
    Bytes.set_int64_le doubles (8 * i) (Int64.bits_of_float x)
  done;
  let u32 x = x land 0xffff_ffff in
  let integer b i = function
    | 0 -> Bytes.get_uint8 b i
    | 1 -> Bytes.get_uint16_le b (2 * i)
    | 2 -> Int32.to_int (Bytes.get_int32_le b (4 * i))
    | 3 -> Int64.to_int (Bytes.get_int64_le b (8 * i))
    | 4 -> Bytes.get_int8 b i
    | 5 -> Bytes.get_int16_le b (2 * i)
    | 6 -> Int32.to_int (Bytes.get_int32_le b (4 * i))
    | _ -> Int64.to_int (Bytes.get_int64_le b (8 * i))
  in
  let truncated x = Int64.to_int (Int64.of_float x) in
  List.iter
    (fun t ->
      let src, value =
        match t with
        | 8 ->
            ( floats,
              fun i ->
                truncated
                  (Int32.float_of_bits (Bytes.get_int32_le floats (4 * i))) )
        | 9 ->
            ( doubles,
              fun i ->
                truncated
                  (Int64.float_of_bits (Bytes.get_int64_le doubles (8 * i))) )
        | t -> (data, fun i -> integer data i t)
      in
      let input = B.create d (Bytes.length src) in
      B.copy ~src:(B.of_string (Bytes.to_string src)) ~dst:input;
      let out = B.create d (4 * n) in
      let s =
        Sub.make d
          [|
            launch_part image "pick" ~params:20
              [| refer 0 1; refer ~use:Sub.read 8 0 |];
          |]
      in
      let v = launch_args ~threads:(n, 1, 1) 20 in
      Bytes.set_int32_le v.Sub.params 16 (Int32.of_int t);
      Rig.Point.wait (submitted (s, [| v |]) ~buffers:[| input; out |]);
      equal (array int) ~msg:(strf "type %d" t)
        (Array.init n (fun i -> u32 (value i)))
        (words out ~at:0 n))
    (List.init 10 Fun.id)

(* A cached launch, its values written anew each time, allocates
   nothing. *)
let no_allocation () =
  S.with_ @@ fun { d; _ } ->
  let ((_, args) as l) =
    launching d ~groups:(1, 1, 1) ~threads:(32, 1, 1) ~shared:0
  in
  let buffers = [| B.create d 4096 |] in
  let b = args.(0).Sub.params in
  let once i =
    Bytes.set_int64_le b 0 0L;
    Bytes.set_int64_le b 8 (Int64.of_int i);
    Bytes.set_int32_le b 16 1l;
    Bytes.set_int32_le b 20 (Int32.bits_of_float 1.5);
    Sys.opaque_identity (submitted l ~buffers)
  in
  Rig.Point.wait (once 0);
  let last = ref (once 1) in
  let bytes =
    Rig_support.allocated_bytes (fun () ->
        for i = 2 to 100 do
          last := once i
        done)
  in
  Rig.Point.wait !last;
  equal int ~msg:"bytes of 99 launches" 0 bytes

(* Public launches and a private copy kernel share the compute channel: a
   copy of 256 KiB, from which the driver's kernel runs it. The edges their
   memory derives still put the copy between the launches. *)
let launch_copy_launch () =
  S.with_ @@ fun { d; _ } ->
  let image = launch_image d in
  let n = 64 * 1024 in
  let out = B.create d (4 * n) and mid = B.create d (4 * n) in
  let dst = B.create d (4 * n) in
  let s =
    Sub.make d
      [|
        launch_part image "ids" ~params:24 [| refer 0 0 |];
        copy_part ~dst:mid out;
        launch_part image "twice" ~params:20
          [| refer 0 2; refer ~use:Sub.read 8 1 |];
      |]
  in
  let grid params =
    launch_args ~groups:(n / 256, 1, 1) ~threads:(256, 1, 1) params
  in
  let ids = grid 24 and twice = grid 20 in
  ids_params ids ~offset:0 ~a:11 ~b:3;
  Bytes.set_int32_le twice.Sub.params 16 1l;
  Rig.Point.wait
    (submitted (s, [| ids; twice |]) ~buffers:[| out; mid; dst |]);
  equal (array int)
    (Array.init n (fun k -> (2 * (11 + (3 * k))) + 1))
    (words dst ~at:0 n)

(* Launches past the end of the compute channel's launch ring: each writes its
   own word, through a ref whose offset names it. *)
let launches_wrap () =
  S.with_ @@ fun { d; _ } ->
  let n = 4000 in
  let out = B.create d (4 * n) in
  let ((_, args) as l) =
    launching d ~groups:(1, 1, 1) ~threads:(1, 1, 1) ~shared:0
  in
  let last = ref None in
  for i = 0 to n - 1 do
    ids_params args.(0) ~offset:(4 * i) ~a:i ~b:0;
    last := Some (submitted l ~buffers:[| out |])
  done;
  Option.iter Rig.Point.wait !last;
  equal (array int) (Array.init n Fun.id) (words out ~at:0 n)

(* A submission of [n] launches on [d], launch [i] writing [i] into the 32-bit
   word [i] of its buffer, and its values. It also uses the [fixed] memory. *)
let numbered ?(fixed = []) d n =
  let image = launch_image d in
  let s =
    Sub.make ~fixed d
      (Array.init n (fun _ ->
           launch_part image "ids" ~params:24 [| refer 0 0 |]))
  in
  let values i =
    let v = launch_args 24 in
    ids_params v ~offset:(4 * i) ~a:i ~b:0;
    v
  in
  (s, Array.init n values)

(* [n] numbered launches submitted on [d], into a buffer of their own: their
   point, and the words they wrote, read once the point is reached. *)
let numbered_submit d n =
  let out = B.create d (4 * n) in
  let p = submitted (numbered d n) ~buffers:[| out |] in
  let written () =
    Rig.Point.wait p;
    words out ~at:0 n
  in
  (p, written)

(* One submission of more launches than the launch and segment rings hold
   runs once they grew, as one value, each launch writing its word. *)
let many_launches n =
  S.with_ @@ fun { d; _ } ->
  ignore (launch_image d);
  let before = Rig.submitted d in
  let p, written = numbered_submit d n in
  equal int ~msg:"its value" (before + 1) (Rig.Point.value p);
  equal (array int) (Array.init n Fun.id) (written ())

(* While a growth runs, holding no turn, a submission of another domain that
   needs a growth too takes the device's next value. The first submission
   takes the one after, and every launch of both writes its word. *)
let growth_interleaved () =
  let held = Atomic.make None and growths = Atomic.make 0 in
  let module Held = struct
    include N

    let grow g =
      Atomic.incr growths;
      Option.iter (fun f -> f ()) (Atomic.exchange held None);
      N.grow g
  end in
  let t = S.open_as (module Held) in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  ignore (launch_image t.d);
  let before = Rig.submitted t.d in
  let other = ref None in
  let submits () = numbered_submit t.d 2_000 in
  Atomic.set held
    (Some (fun () -> other := Some (Domain.join (Domain.spawn submits))));
  let p, written = numbered_submit t.d 4_096 in
  let q, other_written = Option.get !other in
  equal int ~msg:"the other domain's value" (before + 1) (Rig.Point.value q);
  equal int ~msg:"its value" (before + 2) (Rig.Point.value p);
  equal (array int) ~msg:"its words" (Array.init 4_096 Fun.id) (written ());
  equal (array int) ~msg:"the other's words" (Array.init 2_000 Fun.id)
    (other_written ());
  equal int ~msg:"growths" 2 (Atomic.get growths)

(* GPU 0 opened under a driver that counts its growths, and their count. *)
let counting () =
  let growths = Atomic.make 0 in
  let module Counted = struct
    include N

    let grow g =
      Atomic.incr growths;
      N.grow g
  end in
  (S.open_as (module Counted), growths)

(* The bytes of the GPU's mappings that are not reservations ([---p]). *)
let mapped_bytes () =
  List.fold_left
    (fun n line ->
      Scanf.sscanf line "%x-%x %s" (fun a b perms ->
          if perms = "---p" then n else n + (b - a)))
    0
    (Rig_nv_nvidia_support.mappings ())

(* Skips a test that counts the GPU's mappings where GPU 0 is over PCI. *)
let counts_mappings () =
  if S.path () = Some S.Pci then
    skip
      ~reason:
        "it counts mappings of NVIDIA's kernel driver's files; GPU 0 is over \
         PCI"
      ()

(* The bytes [t]'s process maps for the GPU once [n] numbered launches ran after
   [sizes] did, each in a submission of its own whose buffer stays alive, and a
   driver allocation followed. No free_cache runs: it would give back the rings
   in use too. *)
let mapped_after t sizes n =
  ignore (launch_image t.S.d);
  let run k =
    let out = B.create t.d (4 * k) in
    Rig.Point.wait (submitted (numbered t.d k) ~buffers:[| out |]);
    out
  in
  let outs = List.map run (sizes @ [ n ]) in
  N.free t.g (alloc t.g Pinned H.page);
  let mapped = mapped_bytes () in
  ignore (Sys.opaque_identity outs);
  mapped

(* The rings a growth replaces go back at an allocation once the device reached
   the work on them: a device whose rings grew in steps maps what one whose
   rings grew at once to the same size maps. Submissions the rings hold make
   nothing more. *)
let rings_given_back () =
  counts_mappings ();
  let n = 16_384 and last = 8_192 in
  S.with_ (fun t -> ignore (mapped_after t [] 1 : int));
  let at_once = S.with_ (fun t -> mapped_after t [ last ] n) in
  S.with_ @@ fun t ->
  let stepped = mapped_after t [ 1_024; 2_048; 4_096; last ] n in
  equal int ~msg:"grown in steps" at_once stepped;
  equal int ~msg:"after three more" stepped (mapped_after t [ n; n; n ] n)

(* The bytes the process maps for the GPU once [t]'s collected memory went back
   and a free_cache gave back what [t]'s queues grew into, three times over so
   that the finalisers of the memory freed run. *)
let mapped_trimmed t =
  for _ = 1 to 3 do
    Gc.full_major ();
    Rig.free_cache t.S.d
  done;
  mapped_bytes ()

(* A free_cache puts the rings back to those the device opened with once it
   reached the work on the grown ones: after a submission of 16,384 launches,
   which grew the launch ring, the process maps what it mapped after one launch,
   and again after the same submission grew the ring anew. *)
let rings_trimmed () =
  counts_mappings ();
  S.with_ @@ fun t ->
  ignore (launch_image t.d);
  ignore (snd (numbered_submit t.d 1) ());
  let one = mapped_trimmed t in
  ignore (snd (numbered_submit t.d 16_384) ());
  equal int ~msg:"after 16,384 launches" one (mapped_trimmed t);
  ignore (snd (numbered_submit t.d 16_384) ());
  equal int ~msg:"after they grew the ring again" one (mapped_trimmed t)

(* After each free_cache, a submission past the rings the device opened with
   grows them again, and each of its launches writes its word. *)
let rings_regrown () =
  let t, growths = counting () in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  ignore (launch_image t.d);
  let n = 16_384 in
  let s = numbered t.d n in
  let run () =
    let out = B.create t.d (4 * n) in
    Rig.Point.wait (submitted s ~buffers:[| out |]);
    words out ~at:0 n
  in
  equal (array int) ~msg:"its words" (Array.init n Fun.id) (run ());
  equal int ~msg:"its growths" 1 (Atomic.get growths);
  Rig.free_cache t.d;
  equal (array int) ~msg:"its words after free_cache" (Array.init n Fun.id)
    (run ());
  equal int ~msg:"the growths after free_cache" 2 (Atomic.get growths);
  Rig.free_cache t.d;
  equal (array int) ~msg:"its words after a second free_cache"
    (Array.init n Fun.id) (run ());
  equal int ~msg:"the growths after a second free_cache" 3 (Atomic.get growths)

(* A free_cache while a submission's launches wait for another device's value
   leaves them the launch ring they grew and puts the device back on the one it
   opened with, where a submission after it runs, behind them. Once both ran,
   the next free_cache gives the grown ring back, and the process maps what it
   mapped after one launch. *)
let rings_trimmed_queued () =
  counts_mappings ();
  S.with_ @@ fun t ->
  let module P = Rig_support.Polled in
  let pd, p = P.open_ "POLLED:trimmed" in
  Fun.protect ~finally:(fun () -> Rig.close pd) @@ fun () ->
  ignore (launch_image t.d);
  ignore (snd (numbered_submit t.d 1) ());
  let h = Rig_support.shared () in
  let read = (on t.d h, Rig.Read) in
  let one = mapped_trimmed t in
  write_by pd h;
  let n = 16_384 in
  let out = B.create t.d (4 * n) and next = B.create t.d 4 in
  let s, args = numbered ~fixed:[ read ] t.d n in
  let held = Rig.submit s ~buffers:[| out |] ~args in
  Rig.free_cache t.d;
  greater int ~msg:"while its launches wait" ~than:one (mapped_bytes ());
  let after = submitted (numbered t.d 1) ~buffers:[| next |] in
  equal bool ~msg:"the launches, held" false (Rig.Point.reached held);
  ignore (P.run p);
  Rig.Point.wait after;
  equal int ~msg:"once both ran" one (mapped_trimmed t);
  equal (array int) ~msg:"the held words" (Array.init n Fun.id)
    (words out ~at:0 n);
  equal (array int) ~msg:"the next words" [| 0 |] (words next ~at:0 1);
  ignore (Sys.opaque_identity h)

(* A function whose threads keep 2 KiB of local memory runs as a launch: its
   entry made the channel's local memory serve it. *)
let local_launch () =
  S.with_ @@ fun { d; _ } ->
  let n = 1024 in
  let out = B.create d (4 * n) in
  let s =
    Sub.make d
      [| launch_part (kernel_image d) "stack" ~params:12 [| refer 0 0 |] |]
  in
  let v = launch_args ~groups:(n / 256, 1, 1) ~threads:(256, 1, 1) 12 in
  Bytes.set_int32_le v.Sub.params 8 (Int32.of_int n);
  Rig.Point.wait (submitted (s, [| v |]) ~buffers:[| out |]);
  equal (array int)
    (Array.init n (fun i -> (512 * i) + 130816))
    (words out ~at:0 n)

(* Each kernel reads through a generic pointer into its own parameters. Two
   chained launches and fresh values on the next submission distinguish their
   parameter blocks from one another and from an earlier submit's. *)
let grid_parameters (groups, threads) =
  S.with_ @@ fun { d; _ } ->
  let image = grid_image d in
  let n = groups * threads in
  let buffers = Array.init 2 (fun _ -> B.create d (4 * n)) in
  let s =
    Sub.make d
      (Array.init 2 (fun i ->
           launch_part image "grid_params" ~params:24 [| refer 0 i |]))
  in
  let args =
    Array.init 2 (fun _ ->
        launch_args ~groups:(groups, 1, 1) ~threads:(threads, 1, 1) 24)
  in
  let values = [| 0; 0x7fff_ffff; 0x8000_0000; 0xffff_ffff |] in
  let value round part i = values.(i mod 4) lxor ((round * 7) + part) in
  for round = 0 to 2 do
    Array.iteri
      (fun part v ->
        for i = 0 to 3 do
          Bytes.set_int32_le v.Sub.params
            (8 + (4 * i))
            (Int32.of_int (value round part i))
        done)
      args;
    Rig.Point.wait (submitted (s, args) ~buffers);
    Array.iteri
      (fun part out ->
        equal (array int)
          ~msg:(strf "round %d, part %d" round part)
          (Array.init n (value round part))
          (words out ~at:0 n))
      buffers
  done

(* The release of the last launch of a chain follows every launch of the
   chain: the host sees it only once the earlier launches' writes are
   visible, which copy 4 KiB each after 2 ms and 1 ms. *)
let chain_delays = [ 2_000_000; 1_000_000 ]

let chain_release () =
  S.with_ @@ fun t ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 4096 in
  let src = alloc t.g Pinned n and word = alloc t.g Pinned 8 in
  let dsts = List.map (fun _ -> alloc t.g Pinned n) chain_delays in
  S.pattern (host src) n 11;
  List.iter (fun d -> S.pattern (host d) n 12) dsts;
  H.set64 (host word) 0;
  let copies =
    List.map2
      (fun ns d -> ("copy_after", 1, [ ns; address d; address src; n ]))
      chain_delays dsts
  in
  let e =
    S.chained l k (copies @ [ ("empty", 1, []) ]) ~release:(address word, 7)
  in
  let t0 = Rig.Profile.now () in
  let p = S.submit t [| S.words e |] in
  while H.get64 (host word) <> 7 do
    Domain.cpu_relax ()
  done;
  let waited = Rig.Profile.now () - t0 in
  List.iteri
    (fun i d ->
      equal int ~msg:(strf "copy %d's first byte that differs" i) (-1)
        (S.mismatch (host d) n 11))
    dsts;
  at_least int ~msg:"the ns until the release"
    ~than:(List.fold_left ( + ) 0 chain_delays)
    waited;
  Rig.Point.wait p;
  S.free_launches l;
  List.iter (N.free t.g) (src :: word :: dsts)

let launches =
  group "launches"
    [
      test "a chain's last release follows the chain's launches" chain_release;
      test "launches past NV's limits are refused" refused_launches;
      test "a launch takes dynamic shared memory past 48 KiB, up to the most"
        most_shared_memory;
      test "functions with static shared memory run alone and chained"
        static_shared;
      test "a function reads the jump table in its constant bank 2" jump_table;
      test "a cached launch allocates nothing" no_allocation;
      test "a launch after a copy after a launch reads the copy"
        launch_copy_launch;
      test "4,000 launches pass the launch ring's end" launches_wrap;
      cases "a submission of launches runs whatever their number"
        ~id:(strf "%d launches")
        [ 1; 1_000; 4_096; 16_384 ]
        many_launches;
      test "a submission of another domain runs while a growth runs"
        growth_interleaved;
      test "rings a growth replaced go back" rings_given_back;
      test "a free_cache puts the rings back to those the device opened with"
        rings_trimmed;
      test "a submission past the opened rings after a free_cache grows them"
        rings_regrown;
      test "a free_cache leaves queued launches their ring, until they ran"
        rings_trimmed_queued;
      test "a function with local memory runs as a launch" local_launch;
      cases "a kernel addresses its own parameters"
        ~id:(fun (g, t) -> strf "%d groups of %d" g t)
        [ (1, 1); (3, 32); (5, 256) ]
        grid_parameters;
    ]

(* Room *)

(* 40,000 submissions, empty ones on COMPUTE:0 between one-byte copies on
   COPY:0, wrap both channels' rings and segments; every byte arrives. *)
let wraps () =
  S.with_ @@ fun t ->
  let n = 20_000 in
  let src, sa = S.shared t n in
  let dst, da = S.shared t n in
  S.pattern sa n 5;
  S.pattern da n 6;
  let byte b i = B.view b ~first:i ~length:1 in
  let base = Rig.submitted t.d and last = ref None in
  for i = 0 to n - 1 do
    ignore (S.submit t [||]);
    last := Some (S.submit t [| S.copy ~dst:(byte dst i) (byte src i) |])
  done;
  Option.iter Rig.Point.wait !last;
  equal int ~msg:"the word" (base + (2 * n)) (N.signaled t.g);
  equal int ~msg:"the first byte that differs" (-1) (S.mismatch da n 5)

(* 40,000 copies of 16 bytes on COPY:0, each waited for, pass the end of the
   selected channel's segment and descriptor rings. *)
let sequential () =
  S.with_ @@ fun t ->
  let h, ha = S.shared t 16 in
  let a = B.create t.d 16 and b = B.create t.d 16 in
  S.pattern ha 16 7;
  S.run t [| S.copy ~dst:a h |];
  for i = 1 to 40_000 do
    if i mod 2 = 1 then S.run t [| S.copy ~dst:b a |]
    else S.run t [| S.copy ~dst:a b |]
  done;
  S.pattern ha 16 8;
  S.run t [| S.copy ~dst:h a |];
  equal int ~msg:"the first byte that differs" (-1) (S.mismatch ha 16 7)

(* Copies switch channels within their logical queue; alternating last
   channels must release every copy and the dependent words in order. The
   copy channel's join word, which the copy engine writes as two 32-bit
   words, crosses its 32-bit carry within its first thousand joins. *)
let join_alternation () =
  S.with_ @@ fun t ->
  let l = S.launches t.g in
  let scratch = alloc t.g Pinned 8 in
  let segment = release l (address scratch) 1 in
  let bytes = 1 lsl 20 in
  let h, ha = S.shared t bytes in
  let a = B.create t.d bytes and b = B.create t.d bytes in
  let parts length =
    let h = B.view h ~first:0 ~length in
    let a = B.view a ~first:0 ~length in
    let b = B.view b ~first:0 ~length in
    [|
      [|
        S.copy ~dst:a h;
        S.copy ~dst:b a;
        S.words segment;
        S.copy ~dst:h b;
      |];
      [|
        S.copy ~dst:a h;
        S.copy ~dst:b a;
        S.copy ~dst:h b;
        S.words segment;
      |];
    |]
  in
  let small = parts 16 and large = parts bytes in
  (* The words follow the copies by memory they name: their release stands for
     a use of [h] and [b], which the copies write. *)
  let fixed = [ (h, Rig.Read); (b, Rig.Read) ] in
  S.pattern ha bytes 7;
  let n = 2_000 in
  for i = 1 to n do
    (* Large copies exercise the private kernel without transferring a whole
       image at every value. *)
    let parts = if i > n - 16 then large else small in
    let s = Sub.make ~fixed t.d parts.(i land 1) in
    Rig.Point.wait (Rig.submit s ~buffers:[||] ~args:[||])
  done;
  equal int ~msg:"the compute part's release" 1 (H.get64 (host scratch));
  equal int ~msg:"the copied bytes" (-1) (S.mismatch ha bytes 7);
  S.free_launches l;
  N.free t.g scratch

(* The tear probe's unordered rounds. *)
let tear_rounds = 20_000

(* The copy engine's release of a 64-bit value and the compute engine's,
   unordered on one word across its 32-bit carry: whichever lands last, the word
   holds one of the two values, never a half of each. rig places no words on the
   copy queue, so the releases go to the driver's C entries as words, one part
   on each queue. Both channels announce they are ready before the host opens
   their gates. Two ordered rounds first establish each complete value;
   unordered rounds may choose either winner. *)
let carry_tear () =
  S.with_driver @@ fun g ->
  let l = S.launches g in
  let w = alloc g Pinned 8 in
  let gates = Array.init 2 (fun _ -> alloc g Pinned 8) in
  let ready = Array.init 2 (fun _ -> alloc g Pinned 8) in
  let below = (1 lsl 32) - 1 and above = 1 lsl 32 in
  let gated i command =
    S.segment l
      (A.Template.concat
         [
           A.Method.release (Int (address ready.(i))) (Int 1);
           A.Method.acquire (Int (address gates.(i))) (Int 1);
           command;
         ])
  in
  let parts =
    [|
      (1, gated 0 (A.Method.copy_release (Int (address w)) (Int below)));
      (0, gated 1 (A.Method.release (Int (address w)) (Int above)));
    |]
  in
  let v = ref 0 in
  let wait_word r x =
    while H.get64 (host r) <> x do
      Domain.cpu_relax ()
    done
  in
  let words = (w :: Array.to_list gates) @ Array.to_list ready in
  let start () =
    List.iter (fun r -> H.set64 (host r) 0) words;
    incr v;
    S.Edge.submit g ~v:!v parts;
    Array.iter (fun r -> wait_word r 1) ready
  in
  let reached () =
    while N.signaled g < !v do
      Domain.cpu_relax ()
    done
  in
  let open_gate i = H.set64 (host gates.(i)) 1 in
  let torn = ref [] in
  Array.iteri
    (fun first value ->
      start ();
      open_gate first;
      wait_word w value;
      open_gate (1 - first);
      reached ();
      equal int
        ~msg:(strf "engine %d releases last" (1 - first))
        (if first = 0 then above else below)
        (H.get64 (host w)))
    [| below; above |];
  for i = 1 to tear_rounds do
    start ();
    open_gate (i land 1);
    open_gate (1 - (i land 1));
    reached ();
    let x = H.get64 (host w) in
    if x <> below && x <> above then torn := x :: !torn
  done;
  equal (list int) ~msg:"torn values" [] !torn;
  S.free_launches l;
  List.iter (N.free g) words

(* Words parts of no words take no ring entry: after a part that writes a
   word, more of them than a channel's ring holds run as one value, and the
   first part's write lands. *)
let empty_words () =
  S.with_ @@ fun t ->
  let l = S.launches t.g and w = alloc t.g Pinned 8 in
  H.set64 (host w) 0;
  let none = Sub.words (B.view (B.create Rig.host 8) ~first:0 ~length:0) in
  let parts = Array.make 20_001 none in
  parts.(0) <- S.words (release l (address w) 1);
  let before = Rig.submitted t.d in
  let p = S.submit t parts in
  Rig.Point.wait p;
  equal int ~msg:"its value" (before + 1) (Rig.Point.value p);
  equal int ~msg:"the first part's word" 1 (H.get64 (host w));
  equal (option string) ~msg:"the device's loss" None (Rig.lost t.d);
  S.free_launches l;
  N.free t.g w

(* One submission of more parts than 16 bits number, alternating channels:
   launch [j] writes [j] into a word, which copy [j] then copies into word [j]
   of [out]. The edges their memory derives join each part to the one before
   it, which ran on the other channel, and the joins cross each join word's
   32-bit carry. *)
let joined_parts () =
  S.with_ @@ fun t ->
  let image = launch_image t.d in
  let n = 33_000 in
  let cell = B.create t.d 4 and out = B.create t.d (4 * n) in
  let part i =
    if i land 1 = 0 then launch_part image "ids" ~params:24 [| refer 0 0 |]
    else copy_part ~dst:(B.view out ~first:(4 * (i / 2)) ~length:4) cell
  in
  let s = Sub.make t.d (Array.init (2 * n) part) in
  let values j =
    let v = launch_args 24 in
    ids_params v ~offset:0 ~a:j ~b:0;
    v
  in
  let p = submitted (s, Array.init n values) ~buffers:[| cell |] in
  Rig.Point.wait p;
  equal (array int) (Array.init n Fun.id) (words out ~at:0 n)

let room =
  group "room"
    [
      test "20,000 Words parts of no words run as one value" empty_words;
      test "40,000 submissions wrap both channels and every copy arrives" wraps;
      test "40,000 copies one after the other pass the segment ring's end"
        sequential;
      test "work waiting on copies runs in order as their channels alternate"
        join_alternation;
      test "66,000 parts, each joined to the one before, run in order"
        joined_parts;
      test "two engines' releases across a 32-bit carry never tear" carry_tear;
    ]

(* Local memory *)

(* The 32-bit word i of the stack kernels' output. *)
let stacked i = (512 * i) + 130816

let local () =
  S.with_ @@ fun t ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1024 in
  let out = alloc t.g Pinned (4 * n) in
  let compute () =
    H.write (host out) (String.make (4 * n) '\000');
    S.run t [| S.words (S.launch l k "stack" ~blocks:4 [ address out; n ]) |];
    S.reset l;
    equal (list int) (List.init n stacked) (words32 (host out) n)
  in
  compute ();
  let { A.Gpu.local; _ } = N.capability t.g in
  equal (result unit string) ~msg:"a smaller one" (Ok ()) (local 1024);
  compute ();
  S.free_launches l;
  N.free t.g out

(* Ring entries past the 262,144 of a channel's ring at open run once the
   device made its channels anew, as one value. Then a kernel with local
   memory still computes, and a copy, words and a copy, joined across the
   channels, run in order: the new channels get the device's setup and local
   memory again. *)
let channels_grown () =
  S.with_ @@ fun t ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1024 in
  let out = alloc t.g Pinned (4 * n) in
  let b = alloc t.g Pinned 8 in
  H.set64 (host b) 0;
  let compute msg =
    H.write (host out) (String.make (4 * n) '\000');
    S.run t [| S.words (S.launch l k "stack" ~blocks:4 [ address out; n ]) |];
    S.reset l;
    equal (list int) ~msg (List.init n stacked) (words32 (host out) n)
  in
  compute "before";
  (* 300,000 entries that do nothing. *)
  let nops = S.words (Array.make 600_000 0) in
  let before = Rig.submitted t.d in
  S.run t [| nops; S.words (release l (address b) 9) |];
  S.reset l;
  equal int ~msg:"its value" (before + 1) (Rig.submitted t.d);
  equal int ~msg:"the release after the entries" 9 (H.get64 (host b));
  compute "after";
  let h, ha = S.shared t 16 and back, ba = S.shared t 16 in
  let a = B.create t.d 16 in
  S.pattern ha 16 3;
  S.run t
    [|
      S.copy ~dst:a h; S.words (release l (address b) 10); S.copy ~dst:back a;
    |];
  S.reset l;
  equal int ~msg:"the words between the copies" 10 (H.get64 (host b));
  equal int ~msg:"the first byte that differs" (-1) (S.mismatch ba 16 3);
  S.free_launches l;
  List.iter (N.free t.g) [ out; b ]

(* Waits until [g]'s word shows [v]. *)
let reach g v =
  while N.signaled g < v do
    Domain.cpu_relax ()
  done

(* A growth of the channels while a value is held on a host word: once a
   room asked for new channels and the growth made them, every room answers
   LATER until the device reached every value, after a second growth
   replaced the first set before its install too. The submission then
   starts on the new channels; after an allocation, which gives the replaced
   sets back where the RM frees objects, words on both channels, joined, run
   on the new ones. *)
let drained_growth () =
  S.with_driver @@ fun g ->
  let l = S.launches g in
  let gate = alloc g Pinned 8 and out = alloc g Pinned 16 in
  List.iter (fun a -> H.set64 a 0) [ host gate; host out; host out + 8 ];
  let base = N.signaled g in
  let reach = reach g in
  let grown = function
    | Rig_edge.Grown -> "Grown"
    | Short n -> strf "Short %d" n
  in
  let nops n = [| (0, Array.make (2 * n) 0) |] in
  (* The set [big] grows takes rings of 2^20 entries, which [bigger]
     exceeds. *)
  let big = nops 300_000 and bigger = nops 1_100_000 in
  let copy_release a x = S.segment l (A.Method.copy_release (Int a) (Int x)) in
  let small = [| (1, copy_release (address out) 1) |] in
  S.Edge.submit g ~v:(base + 1) [| (0, acquire l (address gate) 1) |];
  releasing gate 1 (fun () ->
      equal string ~msg:"past the rings" "GROW" (S.Edge.room g big);
      equal string ~msg:"the first growth" "Grown" (grown (N.grow g));
      equal string ~msg:"past the set handed" "GROW" (S.Edge.room g bigger);
      equal string ~msg:"the second growth" "Grown" (grown (N.grow g));
      equal string ~msg:"held" "LATER" (S.Edge.room g big);
      equal string ~msg:"a small room while held" "LATER" (S.Edge.room g small);
      H.set64 (host gate) 1;
      reach (base + 1);
      equal string ~msg:"once reached" "FITS" (S.Edge.room g bigger));
  S.Edge.submit g ~v:(base + 2) bigger;
  reach (base + 2);
  N.free g (alloc g Pinned H.page);
  S.Edge.submit g ~v:(base + 3)
    [| (1, copy_release (address out) 7); (0, release l (address out + 8) 8) |];
  reach (base + 3);
  equal (list int) ~msg:"the releases" [ 7; 8 ]
    [ H.get64 (host out); H.get64 (host out + 8) ];
  S.free_launches l;
  List.iter (N.free g) [ gate; out ]

(* Parts past the 1 MiB segment rings the device opened with, and not past its
   channels: 60,000 empty parts on each queue, each of which takes a release's
   words of its channel's segment ring. *)
let past_segments =
  Array.append (Array.make 60_000 (0, [||])) (Array.make 60_000 (1, [||]))

(* Parts past the segment rings and the channels the device opened with: 300,000
   entries that do nothing, then [past_segments]. *)
let past_opened = Array.append [| (0, Array.make 600_000 0) |] past_segments

(* Has a growth hand [g] what the room of [parts] asks for, with no submission
   after it. *)
let hand g parts =
  equal string ~msg:"the room" "GROW" (S.Edge.room g parts);
  match N.grow g with
  | Rig_edge.Grown -> ()
  | Short n -> fail (strf "the growth lacked %d bytes" n)

(* A trim gives back what a growth handed for [parts] and no room installed,
   once an allocation, which gives back what the device retired, follows: the
   process maps what it mapped at the open. *)
let handed_trimmed parts () =
  counts_mappings ();
  S.with_driver @@ fun g ->
  let opened = mapped_bytes () in
  hand g parts;
  greater int ~msg:"handed" ~than:opened (mapped_bytes ());
  S.Edge.trim g;
  N.free g (alloc g Pinned H.page);
  equal int ~msg:"trimmed" opened (mapped_bytes ())

(* After a trim of the rings and channels a growth handed, the room that asked
   for them asks again. *)
let handed_asked () =
  S.with_driver @@ fun g ->
  hand g past_opened;
  S.Edge.trim g;
  equal string ~msg:"the room after the trim" "GROW" (S.Edge.room g past_opened)

(* A trim while a room waits for the device to reach its work, to install the
   channels a growth handed, leaves them, also through the allocation after it:
   once the device reached that work, the room installs them, and its submission
   runs on them. *)
let handed_draining () =
  S.with_driver @@ fun g ->
  let l = S.launches g in
  let gate = alloc g Pinned 8 in
  H.set64 (host gate) 0;
  let base = N.signaled g in
  let big = [| (0, Array.make 600_000 0) |] in
  S.Edge.submit g ~v:(base + 1) [| (0, acquire l (address gate) 1) |];
  releasing gate 1 (fun () ->
      hand g big;
      equal string ~msg:"held" "LATER" (S.Edge.room g big);
      S.Edge.trim g;
      N.free g (alloc g Pinned H.page);
      equal string ~msg:"held, after a trim" "LATER" (S.Edge.room g big);
      H.set64 (host gate) 1;
      reach g (base + 1);
      equal string ~msg:"once reached" "FITS" (S.Edge.room g big));
  S.Edge.submit g ~v:(base + 2) big;
  reach g (base + 2);
  S.free_launches l;
  N.free g gate

(* A free_cache keeps the channels a growth installed: after a submission of
   300,000 entries that do nothing grew them, the same submission after a
   free_cache grows nothing, and runs. *)
let channels_kept () =
  let t, growths = counting () in
  Fun.protect ~finally:(fun () -> S.close t) @@ fun () ->
  let nops = [| S.words (Array.make 600_000 0) |] in
  S.run t nops;
  equal int ~msg:"the growths" 1 (Atomic.get growths);
  Rig.free_cache t.d;
  S.run t nops;
  equal int ~msg:"the growths after free_cache" 1 (Atomic.get growths)

(* The driver holds 32,768 values in flight: behind a value held on a host
   word, 32,767 more submissions return, and the next waits until the held
   value is reached. One submission of many launches first grows the compute
   channel's segment ring past what the empty submissions take. *)
let in_flight () =
  S.with_ @@ fun t ->
  let l = S.launches t.g in
  let gate = alloc t.g Pinned 8 in
  H.set64 (host gate) 0;
  ignore (snd (numbered_submit t.d 16_384) ());
  releasing gate 1 (fun () ->
      ignore (S.submit t [| S.words (acquire l (address gate) 1) |]);
      for _ = 2 to 32_768 do
        ignore (S.submit t [||])
      done;
      let next = Atomic.make false in
      let d =
        Domain.spawn (fun () ->
            Rig.Point.wait (S.submit t [||]);
            Atomic.set next true)
      in
      still ~msg:"the next submission" bool false
        (fun () -> Atomic.get next)
        ~ms:20;
      H.set64 (host gate) 1;
      Domain.join d);
  S.free_launches l;
  N.free t.g gate

(* A kernel holds its local memory while the device grows it and schedules a
   kernel on the new one: both compute right. *)
let growth () =
  S.with_ @@ fun t ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1024 in
  let flag = alloc t.g Pinned 8 in
  let first = alloc t.g Pinned (4 * n) in
  let next = alloc t.g Pinned (4 * n) in
  H.set64 (host flag) 0;
  releasing flag 1 (fun () ->
      let held =
        S.launch l k "stack_held" ~blocks:4
          [ address flag; 10 * second; address first; n ]
      in
      ignore (S.submit t [| S.words held |]);
      let { A.Gpu.local; _ } = N.capability t.g in
      equal (result unit string) ~msg:"grown" (Ok ()) (local 4096);
      let v =
        S.submit t
          [| S.words (S.launch l k "stack" ~blocks:4 [ address next; n ]) |]
      in
      held_at ~msg:"the word while held" t.g (Rig.Point.value v - 2) ~ms:20;
      H.set64 (host flag) 1;
      Rig.Point.wait v);
  let want = List.init n stacked in
  equal (list int) ~msg:"the held kernel" want (words32 (host first) n);
  equal (list int) ~msg:"the next kernel" want (words32 (host next) n);
  S.free_launches l;
  List.iter (N.free t.g) [ flag; first; next ]

(* Local memory handed over: each growth replaces it while kernels placed before
   it still keep 2 KiB a thread in the old one, each held until the test raises
   a flag of its own. The test then runs them one at a time and grows again
   after each, so the word moves on by single values and every growth frees what
   the word passed. Every kernel computes right and the device lives. A memory
   freed under a held kernel fails that: on an RTX 5000 Ada the kernel faults on
   its next read and the device is lost. Each memory takes some 600 MiB of the
   GPU. *)
let handover () =
  S.with_ @@ fun t ->
  let k = S.kernels t and l = S.launches t.g in
  let kernels = 4 and n = 1024 in
  let flags = alloc t.g Pinned (8 * kernels) in
  let out = alloc t.g Pinned (4 * n * kernels) in
  H.write (host flags) (String.make (8 * kernels) '\000');
  let held = Queue.create () and next = ref 0 and bytes = ref 3072 in
  let hand () =
    let i = !next in
    incr next;
    let flag = address flags + (8 * i) and at = address out + (4 * n * i) in
    let launch =
      S.launch l k "stack_held" ~blocks:4 [ flag; 10 * second; at; n ]
    in
    Queue.push (i, S.submit t [| S.words launch |]) held
  in
  let grow () =
    bytes := !bytes + 32;
    equal (result unit string)
      ~msg:(strf "local %d" !bytes)
      (Ok ())
      ((N.capability t.g).local !bytes)
  in
  let run () =
    let i, p = Queue.pop held in
    H.set64 (host flags + (8 * i)) 1;
    Rig.Point.wait p
  in
  let raise_all () = H.write (host flags) (String.make (8 * kernels) '\001') in
  Fun.protect ~finally:raise_all (fun () ->
      for _ = 2 to kernels do
        hand ();
        grow ()
      done;
      hand ();
      while not (Queue.is_empty held) do
        run ();
        grow ()
      done);
  let want = List.init n stacked in
  for i = 0 to kernels - 1 do
    equal (list int) ~msg:(strf "kernel %d" i) want
      (words32 (host out + (4 * n * i)) n)
  done;
  equal (option string) ~msg:"the device's loss" None (Rig.lost t.d);
  S.free_launches l;
  List.iter (N.free t.g) [ flags; out ]

let deep_image = Rig_gpu_support.loader (fun () -> S.fixture "deep_sm89.cubin")

(* The bytes of the local memory that serves launches on [g] of the function [f]
   of the fixture cubin [file]. *)
let local_of (g : A.Gpu.t) file f =
  let pp = Format.pp_print_string in
  let c = require_ok ~pp (A.Cubin.of_string (S.fixture file)) in
  let k = require_some (A.Cubin.kernel c f) in
  let l = require_ok ~pp (A.Launch.make g k) in
  (A.Local_memory.make g (A.Launch.local_bytes l)).bytes

(* The bytes of the local memory that serves [g]'s launches of deep
   (fixtures/deep.cu). *)
let deep_local g = local_of (N.capability g) "deep_sm89.cubin" "deep"

(* A function the GPU has no local memory for: [deep] keeps 480 KiB a thread
   (fixtures/deep.cu), and its local memory holds that for every thread the
   GPU may run at once, past the GPU's memory. Its resolve runs the rounds of
   reclamation, which give a dropped buffer back to the driver, then raises
   Out_of_memory for the bytes of that local memory. It made nothing: the
   device lives, and [shallow], of the same image, grows the local memory
   and computes right. The driver refuses one allocation past the GPU's
   memory, so no memory runs short; a GPU that holds it skips. *)
let no_local_memory () =
  S.with_ @@ fun { d; g } ->
  let bytes = deep_local g in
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
  let s =
    Sub.make d [| launch_part image "shallow" ~params:12 [| refer 0 0 |] |]
  in
  let v = launch_args ~groups:(n / 256, 1, 1) ~threads:(256, 1, 1) 12 in
  Bytes.set_int32_le v.Sub.params 8 (Int32.of_int n);
  let out = B.create d (4 * n) in
  Rig.Point.wait (submitted (s, [| v |]) ~buffers:[| out |]);
  equal (array int) ~msg:"shallow's words"
    (Array.init n (fun i -> i + (i mod stack)))
    (words out ~at:0 n)

let local =
  group "local memory"
    [
      test "local memory serves kernels that keep 2 KiB a thread" local;
      test "a growth leaves a running kernel's local memory intact" growth;
      test "a replaced local memory stays until the kernels on it ran"
        handover;
      test
        "a function the GPU has no local memory for raises Out_of_memory, \
         having made nothing"
        no_local_memory;
    ]

(* Local memory at free_cache. Each test opens GPU 0 through rig on a path that
   records the [Gpu] memory it gives, and runs functions through rig's images
   and submissions alone, so that only the images set the device's need, but in
   [locals_asked]. The local memories are the path's regions of at least the
   driver's reserve's: the tests' buffers and code take less. Their functions
   are locals.cu's [local0] and [local39], whose threads keep 64 and 2,560
   bytes, and deep.cu's [shallow], 4,096. *)

let locals_cubin = "locals_sm89.cubin"
let deep_cubin = "deep_sm89.cubin"

(* What a [recorded] path did: the address and bytes of each [Gpu] region it
   gave and has not taken back, and the bytes of each [Gpu] region it gave,
   newest first; and the bytes of [Gpu] memory it has none of, 0 for none. *)
type record = {
  mutable held : (int * int) list;
  mutable made : int list;
  mutable refused : int;
}

let new_record () = { held = []; made = []; refused = 0 }

(* GPU 0's opener on NVIDIA's kernel driver, whose path [r] records. *)
let recorded r =
  Rig_nv_nvidia.gpu_with 0 ~wrap:(fun p ->
      let alloc kind n =
        if kind = N.Gpu && n = r.refused then None
        else
          let m = p.alloc kind n in
          (match m with
          | Some m when kind = N.Gpu ->
              r.held <- (m.N.address, n) :: r.held;
              r.made <- n :: r.made
          | Some _ | None -> ());
          m
      in
      let free (m : _ N.memory) =
        r.held <- List.filter (fun (a, _) -> a <> m.N.address) r.held;
        p.free m
      in
      { p with alloc; free })

(* [(r, d)], [d] GPU 0 opened through rig on a path [r] records. Skips off
   NVIDIA's kernel driver, whose path alone a test wraps, and ends the GPU's
   device a test before left open. *)
let open_recorded () =
  if S.path () <> Some S.Kernel then
    skip ~reason:"it records the memory of NVIDIA's kernel driver's path" ();
  S.release ();
  let r = new_record () in
  (r, require_ok (Rig.open_ (recorded r)))

(* [f r d] for [(r, d)] {!open_recorded}, [d] closed after. *)
let with_recorded f =
  let r, d = open_recorded () in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () -> f r d

let gpu_of d = require_some (Rig.capability d A.key)

(* The bytes of the local memory that serves [d]'s launches of [f] of the
   fixture cubin [file]. *)
let local_bytes d file f = local_of (gpu_of d) file f

(* The bytes of the local memories [r]'s path holds for [d], in increasing
   order: its [Gpu] regions of at least the local memory of a function with no
   stack. *)
let local_regions r d =
  let least = local_bytes d "kernels_sm89.cubin" "empty" in
  List.sort compare
    (List.filter_map (fun (_, n) -> if n >= least then Some n else None) r.held)

(* Three rounds of a full collection and a free_cache of [d], so that the
   finalisers of what was dropped run and what it held goes back. *)
let trimmed d =
  for _ = 1 to 3 do
    Gc.full_major ();
    Rig.free_cache d
  done

(* Three rounds of a full collection and an allocation on [d], which unloads the
   images dropped before once the work submitted before it is done, with no
   free_cache. *)
let collected d =
  for _ = 1 to 3 do
    Gc.full_major ();
    ignore (Sys.opaque_identity (B.create d 4))
  done

let load d file = require_ok (Rig.Image.load d (S.fixture file))
let groups = 64
let threads = 256

(* The words the threads of a function of locals.cu or deep.cu write, whose
   array holds [w] words: thread i writes [i + i mod w] into word i. *)
let kept w = Array.init threads (fun i -> i + (i mod w))

(* A launch of [image]'s [f], of locals.cu or deep.cu, over [groups] groups of
   [threads] threads that also uses the [fixed] memory, into a buffer of its
   own: its point, and the words it wrote, read once the point is reached. *)
let launch_kept ?(fixed = []) d image f =
  let out = B.create d (4 * threads) in
  let s =
    Sub.make ~fixed d [| launch_part image f ~params:12 [| refer 0 0 |] |]
  in
  let v = launch_args ~groups:(groups, 1, 1) ~threads:(threads, 1, 1) 12 in
  Bytes.set_int32_le v.Sub.params 8 (Int32.of_int threads);
  let p = Rig.submit s ~buffers:[| out |] ~args:[| v |] in
  let written () =
    Rig.Point.wait p;
    words out ~at:0 threads
  in
  (p, written)

(* A launch of [image]'s [f], whose array holds [w] words, writes its words. *)
let computes ~msg d image f w =
  equal (array int) ~msg (kept w) (snd (launch_kept d image f) ())

(* Loads deep's image anew, launches [shallow], which writes its words, and
   drops the image. *)
let[@inline never] shallow_once d =
  computes ~msg:"shallow's words" d (load d deep_cubin) "shallow" 1024

(* With every image gone, a free_cache gives back all the local memory, the
   driver's reserve included. A function loaded after sets it up anew. *)
let locals_all_gone () =
  with_recorded @@ fun r d ->
  shallow_once d;
  trimmed d;
  equal (list int) ~msg:"with every image gone" [] (local_regions r d);
  shallow_once d

(* A local memory a larger one replaced goes back at a free_cache once the work
   on it is reached, with no submission after: [local0]'s, once [shallow]'s
   replaced it, both images held. *)
let locals_replaced () =
  with_recorded @@ fun r d ->
  let locals = load d locals_cubin and deep = load d deep_cubin in
  computes ~msg:"local0's words" d locals "local0" 16;
  computes ~msg:"shallow's words" d deep "shallow" 1024;
  trimmed d;
  equal (list int) ~msg:"both images held"
    [ local_bytes d deep_cubin "shallow" ]
    (local_regions r d);
  ignore (Sys.opaque_identity (locals, deep))

(* A free_cache replaces the local memory with one sized to the largest need of
   the images not unloaded: [local39]'s once [shallow]'s image is gone, which
   [local39] then runs on. *)
let locals_shrunk () =
  with_recorded @@ fun r d ->
  let locals = load d locals_cubin in
  computes ~msg:"local39's words" d locals "local39" 640;
  shallow_once d;
  trimmed d;
  equal (list int) ~msg:"shallow's image gone"
    [ local_bytes d locals_cubin "local39" ]
    (local_regions r d);
  computes ~msg:"local39's words after" d locals "local39" 640

(* Work queued before a free_cache keeps the local memory it was placed with: a
   [local39] launch held behind a Polled device's write of memory it reads,
   submitted on [shallow]'s memory once [shallow]'s image went, keeps it through
   the free_cache that sizes a new one to [local39]. A [local39] launch
   submitted after runs on the new one, behind the held launch. Once both ran,
   the new one alone stays. [local0] runs first, so that [local39]'s first entry
   comes with the held launch and no memory of [local39]'s bytes was made
   before. *)
let locals_queued () =
  with_recorded @@ fun r d ->
  let module P = Rig_support.Polled in
  let pd, p = P.open_ "POLLED:locals" in
  Fun.protect ~finally:(fun () -> Rig.close pd) @@ fun () ->
  let locals = load d locals_cubin in
  let local39 = local_bytes d locals_cubin "local39"
  and shallow = local_bytes d deep_cubin "shallow" in
  computes ~msg:"local0's words" d locals "local0" 16;
  shallow_once d;
  collected d;
  let after = behind pd d in
  let held, held_words = launch_kept ~fixed:[ after ] d locals "local39" in
  Rig.free_cache d;
  equal (list int) ~msg:"while the launch is held" [ local39; shallow ]
    (local_regions r d);
  let _, next_words = launch_kept d locals "local39" in
  equal bool ~msg:"the launch, held" false (Rig.Point.reached held);
  ignore (P.run p);
  equal (array int) ~msg:"the held launch's words" (kept 640) (held_words ());
  equal (array int) ~msg:"the next launch's words" (kept 640) (next_words ());
  trimmed d;
  equal (list int) ~msg:"once both ran" [ local39 ] (local_regions r d);
  ignore (Sys.opaque_identity locals)

(* Where the GPU has no memory for the smaller local memory, the larger stays
   and serves: with the path short of [local39]'s bytes, the free_caches after
   [shallow]'s image went keep [shallow]'s memory, the device lives and
   [local39] runs on it. The next free_cache the path serves gives it back. *)
let locals_no_room () =
  with_recorded @@ fun r d ->
  let locals = load d locals_cubin in
  let local39 = local_bytes d locals_cubin "local39" in
  computes ~msg:"local39's words" d locals "local39" 640;
  shallow_once d;
  r.refused <- local39;
  trimmed d;
  equal (list int) ~msg:"short of local39's bytes"
    [ local_bytes d deep_cubin "shallow" ]
    (local_regions r d);
  equal (option string) ~msg:"the device's loss" None (Rig.lost d);
  computes ~msg:"local39's words on shallow's memory" d locals "local39" 640;
  r.refused <- 0;
  trimmed d;
  equal (list int) ~msg:"served" [ local39 ] (local_regions r d);
  ignore (Sys.opaque_identity locals)

(* A free_cache allocates no local memory where the memory serves the live need
   already: with [local39] held, the free_caches leave its memory, the one its
   entry allocated. *)
let locals_kept () =
  with_recorded @@ fun r d ->
  let locals = load d locals_cubin in
  let local39 = local_bytes d locals_cubin "local39" in
  computes ~msg:"local39's words" d locals "local39" 640;
  trimmed d;
  Rig.free_cache d;
  equal int ~msg:"allocations of local39's bytes" 1
    (List.length (List.filter (Int.equal local39) r.made));
  equal (list int) ~msg:"the local memory" [ local39 ] (local_regions r d);
  ignore (Sys.opaque_identity locals)

(* What [Rig_nv_abi.Gpu.t.local] was asked for stays until the device stops:
   with no image, free_caches keep the memory that serves 4,660 bytes a thread,
   a need the memory rounds up, the one the call allocated. *)
let locals_asked () =
  with_recorded @@ fun r d ->
  let g = gpu_of d and n = 4660 in
  let bytes = (A.Local_memory.make g n).bytes in
  equal (result unit string) ~msg:"the call" (Ok ()) (g.local n);
  trimmed d;
  equal int ~msg:"allocations of its bytes" 1
    (List.length (List.filter (Int.equal bytes) r.made));
  equal (list int) ~msg:"after free_cache" [ bytes ] (local_regions r d)

(* GPU 0's opener on NVIDIA's kernel driver, whose path's allocation of
   [Atomic.get gated] bytes of [Gpu] memory sets [waiting], then waits until
   [go] is set. *)
let gated_gpu ~gated ~waiting ~go =
  Rig_nv_nvidia.gpu_with 0 ~wrap:(fun p ->
      let alloc kind n =
        if kind = N.Gpu && n = Atomic.get gated then begin
          Atomic.set waiting true;
          while not (Atomic.get go) do
            Domain.cpu_relax ()
          done
        end;
        p.alloc kind n
      in
      { p with alloc })

(* A free_cache waits for a growth of the local memory on another domain, then
   gives back what the device retired: with [local39]'s entry held in the path's
   allocation of its memory, a free_cache after a submission of 16,384 launches,
   which grew the launch ring, ends only once the growth does, and the process
   then maps what it mapped after one launch, with [locals] loaded. *)
let locals_growth_held () =
  if S.path () <> Some S.Kernel then
    skip ~reason:"it holds an allocation of NVIDIA's kernel driver's path" ();
  S.release ();
  let gated = Atomic.make 0
  and waiting = Atomic.make false
  and go = Atomic.make false in
  let d = require_ok (Rig.open_ (gated_gpu ~gated ~waiting ~go)) in
  (* An exception lets a held allocation go too, so it fails by its message
     rather than leaving the growth held. *)
  let finally () =
    Atomic.set go true;
    Rig.close d
  in
  Fun.protect ~finally @@ fun () ->
  ignore (snd (numbered_submit d 1) ());
  let locals = load d locals_cubin in
  trimmed d;
  let one = mapped_bytes () in
  ignore (snd (numbered_submit d 16_384) ());
  Gc.full_major ();
  Atomic.set gated (local_bytes d locals_cubin "local39");
  let resolved = Atomic.make false and ended = Atomic.make false in
  let growth =
    Domain.spawn (fun () ->
        let e = Rig.Image.resolve locals "local39" in
        Atomic.set resolved true;
        e)
  in
  while not (Atomic.get waiting || Atomic.get resolved) do
    Domain.cpu_relax ()
  done;
  let trim =
    Domain.spawn (fun () ->
        Rig.free_cache d;
        Atomic.set ended true)
  in
  (* 20 ms, watched here rather than by [still], so that both domains end before
     any check fails. *)
  let t0 = Rig.Profile.now () in
  while Rig.Profile.now () - t0 < 20_000_000 && not (Atomic.get ended) do
    Domain.cpu_relax ()
  done;
  let ended_early = Atomic.get ended in
  Atomic.set go true;
  let entry = Domain.join growth in
  Domain.join trim;
  equal bool ~msg:"the growth, held in its allocation" true (Atomic.get waiting);
  equal bool ~msg:"the free_cache, ended during the growth" false ended_early;
  ignore (require_some entry);
  equal int ~msg:"once the growth ended" one (mapped_bytes ())

(* The index of the first of [b]'s [n] bytes that differs from the pattern of
   [seed], or [-1] ({!S.mismatch}). *)
let mismatch_in b n seed =
  let h = B.create Rig.host n in
  B.copy ~src:b ~dst:h;
  S.mismatch (H.at h) n seed

(* The index of the first of [b]'s [n] bytes that is not [c], or [-1]. *)
let other_than c b n =
  let h = B.create Rig.host n in
  B.copy ~src:b ~dst:h;
  B.read h Bigarray.char (fun x ->
      let rec from i =
        if i = n then -1
        else if Bigarray.Array1.get x i <> c then i
        else from (i + 1)
      in
      from 0)

(* A device whose local memory was withdrawn runs the driver's kernels, new
   channels and a new function. Once every image went, a copy and a fill of 1
   MiB within Device memory, which the driver's kernels run on the compute
   channel; words past a channel's 262,144 entries, which make the device's
   channels anew, whose first submission places no local memory; a copy on them;
   then [shallow], loaded anew. Each computes right and the device lives. *)
let locals_withdrawn () =
  with_recorded @@ fun r d ->
  shallow_once d;
  trimmed d;
  equal (list int) ~msg:"withdrawn" [] (local_regions r d);
  let n = 1 lsl 20 in
  let h = B.create Rig.host n in
  S.pattern (H.at h) n 5;
  let a = B.create d n and b = B.create d n in
  B.copy ~src:h ~dst:a;
  B.copy ~src:a ~dst:b;
  equal int ~msg:"the copy's first byte that differs" (-1) (mismatch_in b n 5);
  B.fill a 'x';
  equal int ~msg:"the fill's first byte that differs" (-1) (other_than 'x' a n);
  let nops = Sub.make d [| S.words (Array.make 600_000 0) |] in
  Rig.Point.wait (Rig.submit nops ~buffers:[||] ~args:[||]);
  S.pattern (H.at h) n 7;
  B.copy ~src:h ~dst:a;
  B.copy ~src:a ~dst:b;
  equal int ~msg:"the copy on the new channels" (-1) (mismatch_in b n 7);
  shallow_once d;
  equal (option string) ~msg:"the device's loss" None (Rig.lost d)

let local_trimmed =
  group "local memory at free_cache"
    [
      test "with every image gone, free_cache gives back all local memory"
        locals_all_gone;
      test "free_cache gives back a replaced local memory its work passed"
        locals_replaced;
      test "free_cache sizes local memory to the images not unloaded"
        locals_shrunk;
      test "work queued before free_cache keeps its local memory" locals_queued;
      test "where the GPU has no room for less local memory, the larger stays"
        locals_no_room;
      test "free_cache allocates no local memory that serves the live need"
        locals_kept;
      test "free_cache keeps the local memory the capability was asked for"
        locals_asked;
      test
        "a device runs the driver's kernels, new channels and a new function \
         after its local memory was withdrawn"
        locals_withdrawn;
      test "free_cache waits for a local memory growth, then gives back"
        locals_growth_held;
    ]

(* An object the RM refuses keeps none of the memory the path gave for it.
   Over PCI a channel's instance block lies at addresses the GPUs share,
   which [Rig_nv_pci.taken] counts; its method buffer has none, and goes
   uncounted. The path refuses a channel whose USERD
   lies in memory of a handle it never gave; the GSP refuses one on the
   second graphics engine, which no channel runs on without MIG. *)

(* NV_CHANNEL_ALLOC_PARAMS of release 570 (nvos.h): its size and the fields
   the cases set; NV2080_ENGINE_TYPE_GR1 (cl2080_notification.h). *)
let channel_params = 368
let h_object_error = (0, 4)
let h_userd_memory = (0x20, 4)
let engine_type = (0x80, 4)
let gr1 = 2

let channel_refusals =
  [
    ( "by the path, for a USERD in no memory it gave",
      fun p ->
        N.set p h_object_error 1;
        N.set p h_userd_memory 0xbad );
    ("by the GSP, for the second graphics engine", fun p -> N.set p engine_type gr1);
  ]

let refused_channel (_, fill) =
  if S.path () <> Some S.Pci then
    skip ~reason:"the addresses it counts are those of GPUs over PCI" ();
  S.with_ @@ fun t ->
  let rm, device, gpu = N.rm t.g in
  equal ~msg:"the release whose layout the cases fill" int 570 rm.release;
  let p = N.params channel_params in
  fill p;
  let before = Rig_nv_pci.taken () in
  (match rm.alloc ~parent:device gpu.channel_class (Some p) with
  | Error _ -> ()
  | Ok h ->
      Option.iter (fun free -> ignore (free ~parent:device h)) rm.free;
      fail "the RM made the channel");
  equal ~msg:"the ranges of the GPUs' addresses taken" int before
    (Rig_nv_pci.taken ())

let channels =
  group "channels"
    [
      test "300,000 ring entries run, and kernels and joins run after"
        channels_grown;
      test "a growth of the channels waits for the work in flight"
        drained_growth;
      test "a trim gives back the rings and channels a growth handed"
        (handed_trimmed past_opened);
      test "a trim gives back the rings a growth handed"
        (handed_trimmed past_segments);
      test "a room asks again for what a trim gave back" handed_asked;
      test "a trim leaves the channels a draining room waits for"
        handed_draining;
      test "a free_cache keeps the channels the device grew" channels_kept;
      test "32,768 values stay in flight, and the next waits" in_flight;
      cases "a channel the RM refuses gives back its instance block" ~id:fst
        channel_refusals refused_channel;
    ]

(* Images *)

let images () =
  S.with_driver @@ fun g ->
  let bin = S.fixture "kernels_sm89.cubin" in
  let size = A.Cubin.size (require_ok (A.Cubin.of_string bin)) in
  let n, lay =
    match require_ok (N.image g bin) with
    | Place (n, lay) -> (n, lay)
    | Loaded _ -> fail "an image with nothing to place"
  in
  equal int ~msg:"the region's bytes" size n;
  let r = alloc g Device n in
  let i, bytes = lay r in
  equal int ~msg:"the image's bytes" size (String.length bytes);
  is_some ~msg:"double_index" (code_of (N.entry i "double_index"));
  equal (option int) ~msg:"a missing kernel" None
    (code_of (N.entry i "missing"));
  is_error ~msg:"not a cubin" (N.image g "not a cubin");
  N.unload g i;
  N.free g r

(* A cubin loads where another one's code ran and was unloaded: its launch runs
   its own code. The second cubin is laid over the first one's region, so that
   its code is where the first one's ran whatever the allocator answers. Each
   image goes to its region by a kernel that copies it from Pinned memory. *)
let reloaded () =
  S.with_ @@ fun t ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1000 in
  let out = alloc t.g Pinned (4 * n) in
  let copy_in code bytes =
    let staging = alloc t.g Pinned (String.length bytes) in
    H.write (host staging) bytes;
    S.run t
      [|
        S.words
          (copy_after l k ~dst:(address code) ~src:(address staging)
             (String.length bytes));
      |];
    N.free t.g staging
  in
  let compute bin code factor =
    H.write (host out) (String.make (4 * n) '\000');
    S.run t
      [|
        S.words
          (S.launch_at l ~code:(address code) bin "index" ~blocks:4
             [ address out; n ]);
      |];
    S.reset l;
    equal (list int) ~msg:(strf "%d i" factor)
      (List.init n (fun i -> factor * i))
      (words32 (host out) n)
  in
  let twice = S.fixture "twice_sm89.cubin" in
  let i, code, bytes = S.image t.g twice in
  copy_in code bytes;
  compute twice code 2;
  N.unload t.g i;
  let thrice = S.fixture "thrice_sm89.cubin" in
  let i', bytes' =
    match N.image t.g thrice with
    | Ok (Place (size, lay)) ->
        equal int ~msg:"the second's image is the first's size"
          (String.length bytes) size;
        lay code
    | Ok (Loaded _) -> fail "an image with nothing to place"
    | Error e -> failf "loading: %s" e
  in
  copy_in code bytes';
  compute thrice code 3;
  N.unload t.g i';
  N.free t.g code;
  S.free_launches l;
  N.free t.g out

let images =
  group "images"
    [
      test "load, find their kernels and unload" images;
      test "code loaded where other code ran runs as loaded" reloaded;
    ]

(* Timeline and loss *)

let stop_idle () =
  S.with_ @@ fun t ->
  let r = alloc t.g Device 64 in
  let a = H.pages H.page in
  let m = require_some (maps (N.map_host t.g a 64)) in
  S.run t [||];
  S.close t;
  equal int ~msg:"the word" (Rig.submitted t.d) (Rig.signaled t.d);
  N.free t.g r;
  N.free t.g m;
  H.free_pages a H.page;
  let { A.Gpu.local; _ } = N.capability t.g in
  is_error ~msg:"local after stop" (local 1024)

(* COMPUTE:0 waits on a host word nobody writes, a release queued behind the
   wait: stop returns with the word at the last value, and the waiting work
   never runs. *)
let stop_waiting () =
  let t = handed () in
  let l = S.launches t.g in
  let w = alloc t.g Pinned 8 in
  let marked = alloc t.g Pinned 8 in
  H.set64 (host w) 0;
  H.set64 (host marked) 0;
  let ws =
    Array.append (acquire l (address w) 1) (release l (address marked) 7)
  in
  let v = Rig.Point.value (S.submit t [| S.words ws |]) in
  held_at t.g (v - 1) ~ms:20;
  S.stop_driver t.g;
  equal int ~msg:"the word" v (N.signaled t.g);
  H.set64 (host w) 1;
  still ~msg:"the waiting work" int 0 (fun () -> H.get64 (host marked)) ~ms:200;
  S.free_launches l;
  List.iter (N.free t.g) [ w; marked ];
  S.with_ (fun t' -> S.run t' [||])

(* A kernel runs with a release queued behind it: stop returns with the word at
   the last value, and the queued work never runs. The stop may reset the
   compute engine: a kernel of the GPU's next device computes. *)
let stop_running () =
  let t = handed () in
  let k = S.kernels t in
  let l = S.launches t.g in
  let flag = alloc t.g Pinned 8 in
  let marked = alloc t.g Pinned 8 in
  H.set64 (host flag) 0;
  H.set64 (host marked) 0;
  releasing flag 1 (fun () ->
      let spin = S.launch l k "spin" ~blocks:1 [ address flag; 10 * second ] in
      let v1 = Rig.Point.value (S.submit t [| S.words spin |]) in
      let v2 =
        Rig.Point.value (S.submit t [| S.words (release l (address marked) 7) |])
      in
      held_at t.g (v1 - 1) ~ms:20;
      S.stop_driver t.g;
      equal int ~msg:"the word" v2 (N.signaled t.g));
  still ~msg:"the queued work" int 0 (fun () -> H.get64 (host marked)) ~ms:200;
  S.free_launches l;
  List.iter (N.free t.g) [ flag; marked ];
  launch ()

(* The grids of {!stop_grids}, of blocks that run 100 us. A long grid of 10^5
   blocks runs about 17 ms on an RTX 5000 Ada, past the 1 ms a stop waits for a
   group to leave the engine; a short one of 100 blocks runs them at once, and
   ends within it. A launches' memory holds 256 launches. *)
let block_ns = 100_000
let long_grid = 100_000
let short_grid = 100
let long_grids = 8
let short_grids = 200

(* A device's queue holds [grids] launches of a grid of [blocks] short blocks,
   the work nx hands a GPU, then a wait on a word nobody writes and a release:
   stopped once the first grid ended, with the next one running and others
   queued, the word is at the last value, the release never runs, and the GPU
   computes after. The wait holds the release back if the stop comes after the
   grids end. *)
let stop_grids ~blocks ~grids () =
  let t = handed () in
  let k = S.kernels t in
  let l = S.launches t.g in
  let never = alloc t.g Pinned 8 and marked = alloc t.g Pinned 8 in
  H.set64 (host never) 0;
  H.set64 (host marked) 0;
  let grid () =
    let g = S.launch l k "copy_after" ~blocks [ block_ns; 0; 0; 0 ] in
    S.submit t [| S.words g |]
  in
  let first = grid () in
  for _ = 2 to grids do
    ignore (grid () : Rig.Point.t)
  done;
  let held =
    Array.append (acquire l (address never) 1) (release l (address marked) 7)
  in
  let v = Rig.Point.value (S.submit t [| S.words held |]) in
  Rig.Point.wait first;
  S.stop_driver t.g;
  equal int ~msg:"the word" v (N.signaled t.g);
  still ~msg:"the queued work" int 0 (fun () -> H.get64 (host marked)) ~ms:200;
  S.free_launches l;
  List.iter (N.free t.g) [ never; marked ];
  launch ()

(* The flags of the children whose kernel runs beside the parent's stop or
   reset, and whose kernel is queued behind the parent's. *)
let kernel_child = "--kernel-beside-stop"
let queued_child = "--kernel-queued-behind-stop"

(* In the child: a kernel of a device of its own spins over one block until the
   parent writes a line, then the kernel's point is reached and the device
   computes. The child writes "running" once the kernel runs. *)
let kernel_beside () =
  let t = S.open_ () in
  let k = S.kernels t in
  let l = S.launches t.g in
  let flag = alloc t.g Pinned 8 in
  H.set64 (host flag) 0;
  let spin = S.launch l k "spin" ~blocks:1 [ address flag; 10 * second ] in
  let p = S.submit t [| S.words spin |] in
  held_at t.g (Rig.Point.value p - 1) ~ms:20;
  print_endline "running";
  ignore (In_channel.input_line stdin : string option);
  H.set64 (host flag) 1;
  Rig.Point.wait p;
  S.free_launches l;
  N.free t.g flag;
  doubles t;
  S.close t

(* In the child: once the parent writes a line, a kernel of a device of its own
   doubles 1000 indices, and the child writes "queued". Once the parent writes
   another line, the kernel's point is reached with its work done, and the
   device computes. *)
let kernel_queued () =
  let t = S.open_ () in
  let k = S.kernels t in
  let l = S.launches t.g in
  let n = 1000 in
  let out = alloc t.g Pinned (4 * n) in
  ignore (In_channel.input_line stdin : string option);
  let double = S.launch l k "double_index" ~blocks:4 [ address out; n ] in
  let p = S.submit t [| S.words double |] in
  print_endline "queued";
  ignore (In_channel.input_line stdin : string option);
  Rig.Point.wait p;
  equal (list int) (List.init n (fun i -> 2 * i)) (words32 (host out) n);
  S.free_launches l;
  N.free t.g out;
  doubles t;
  S.close t

(* Runs [f ~hear ~say] beside a child of the test's program given the flag
   [flag], then writes the child a last line and checks that it exits with 0.
   [hear line] fails unless the child's next line is [line]; [say line] writes
   the child [line]. A GPU has one device a process, so another process's work
   runs in a child. *)
let beside flag f =
  if S.path () <> Some S.Kernel then
    skip ~reason:"processes share a GPU through NVIDIA's kernel driver alone" ();
  let exe = Sys.executable_name in
  let child_in, to_child = Unix.pipe ~cloexec:true () in
  let from_child, child_out = Unix.pipe ~cloexec:true () in
  let pid =
    Unix.create_process exe [| exe; flag |] child_in child_out child_out
  in
  Unix.close child_in;
  Unix.close child_out;
  let ic = Unix.in_channel_of_descr from_child in
  let oc = Unix.out_channel_of_descr to_child in
  let finally () =
    close_out_noerr oc;
    close_in_noerr ic
  in
  Fun.protect ~finally @@ fun () ->
  Rig_support.reaping pid @@ fun () ->
  let hear line =
    match In_channel.input_line ic with
    | Some l when l = line -> ()
    | Some l -> failf "the child: %s\n%s" l (In_channel.input_all ic)
    | None -> failf "the child ended before it wrote %S" line
  in
  let say line =
    output_string oc (line ^ "\n");
    flush oc
  in
  f ~hear ~say;
  say "end";
  close_out oc;
  let said = In_channel.input_all ic in
  match snd (Unix.waitpid [] pid) with
  | Unix.WEXITED 0 -> ()
  | WEXITED c -> failf "the child exited with %d:\n%s" c said
  | WSIGNALED _ | WSTOPPED _ -> failf "a signal ended the child:\n%s" said

(* Runs [f] while another process's kernel holds the compute engine, then checks
   that [f] ended none of that kernel's work: the kernel's point is reached once
   it ends, and its device computes after. *)
let beside_kernel f =
  beside kernel_child @@ fun ~hear ~say:_ ->
  hear "running";
  f ()

(* Submits to [t] work that waits on a word nobody writes, a release of 7 to
   [marked] queued behind the wait, and returns once the wait holds the word one
   below the work's value. *)
let waiting t l ~w ~marked =
  H.set64 (host w) 0;
  H.set64 (host marked) 0;
  let ws =
    Array.append (acquire l (address w) 1) (release l (address marked) 7)
  in
  let v = Rig.Point.value (S.submit t [| S.words ws |]) in
  held_at t.g (v - 1) ~ms:20;
  v

(* While another process's kernel holds the compute engine, the stop of a device
   waiting on a word that never moves leaves its word at the last value, and
   ends none of that kernel's work. *)
let stop_beside_running () =
  beside_kernel @@ fun () ->
  let t = handed () in
  let l = S.launches t.g in
  let w = alloc t.g Pinned 8 in
  let marked = alloc t.g Pinned 8 in
  let v = waiting t l ~w ~marked in
  S.stop_driver t.g;
  equal int ~msg:"the word" v (N.signaled t.g);
  S.free_launches l;
  List.iter (N.free t.g) [ w; marked ]

(* [with_resets f] is [f t reset] on a device [t] whose path's RM records the
   compute channels [t] makes, each the parent of an object of the GPU's compute
   class. [reset ()] resets each of them with the path's reset, the one the stop
   sends, and fails the test if the RM refuses one. *)
let with_resets f =
  let compute = ref [] in
  let wrap (gpu : N.gpu) (rm : N.rm) =
    let alloc ~parent cls q =
      if cls = gpu.compute_class then compute := parent :: !compute;
      rm.alloc ~parent cls q
    in
    { rm with alloc }
  in
  let t = handed ~make:(S.opener_with ~wrap 0).make () in
  let rm, _, _ = N.rm t.g in
  let reset ch =
    match rm.reset ch with
    | Ok () -> ()
    | Error (N.Lacking e | Timed_out e | Refused e) ->
        failf "the reset of channel 0x%x: %s" ch e
  in
  f t (fun () -> List.iter reset !compute)

(* A reset of the compute channel of a device waiting on a word ends that
   channel's work: the wait met after the reset, the release queued behind it
   never runs. *)
let reset_waiting () =
  with_resets @@ fun t reset ->
  let l = S.launches t.g in
  let w = alloc t.g Pinned 8 in
  let marked = alloc t.g Pinned 8 in
  Fun.protect
    ~finally:(fun () -> S.stop_driver t.g)
    (fun () ->
      ignore (waiting t l ~w ~marked : int);
      reset ();
      H.set64 (host w) 1;
      still ~msg:"the reset channel's work" int 0
        (fun () -> H.get64 (host marked))
        ~ms:200);
  S.free_launches l;
  List.iter (N.free t.g) [ w; marked ]

(* A reset of the compute channel of a device whose kernel runs ends the kernel:
   the kernel's flag set after the reset, the release queued behind it never
   runs. The GPU computes after. *)
let reset_running () =
  with_resets @@ fun t reset ->
  let k = S.kernels t in
  let l = S.launches t.g in
  let flag = alloc t.g Pinned 8 in
  let marked = alloc t.g Pinned 8 in
  H.set64 (host flag) 0;
  H.set64 (host marked) 0;
  Fun.protect
    ~finally:(fun () -> S.stop_driver t.g)
    (fun () ->
      releasing flag 1 (fun () ->
          let spin =
            S.launch l k "spin" ~blocks:1 [ address flag; 10 * second ]
          in
          let v = Rig.Point.value (S.submit t [| S.words spin |]) in
          let queued = S.words (release l (address marked) 7) in
          ignore (S.submit t [| queued |] : Rig.Point.t);
          held_at t.g (v - 1) ~ms:20;
          reset ());
      still ~msg:"the work queued behind the kernel" int 0
        (fun () -> H.get64 (host marked))
        ~ms:200);
  S.free_launches l;
  List.iter (N.free t.g) [ flag; marked ];
  launch ()

(* While another process's kernel holds the compute engine, a reset of the
   compute channel of a device waiting on a word ends that channel's work, and
   none of the kernel's. The reset is the one the stop sends: a group may leave
   the engine between its preempt and its reset, and the reset then lands on a
   channel that waits while another process holds the engine. *)
let reset_beside_running () = beside_kernel reset_waiting

(* While a device's kernel holds the compute engine, another process's kernel is
   queued for it: the stop of the device leaves its word at the last value, and
   ends none of the other kernel's work, which then runs. The device's kernel
   spins over one block that does not end, which the GPU cannot preempt while
   rig's contexts wait for idle to switch, so the other kernel waits for the
   engine until the stop. *)
let stop_before_queued () =
  beside queued_child @@ fun ~hear ~say ->
  let t = handed () in
  let k = S.kernels t in
  let l = S.launches t.g in
  let flag = alloc t.g Pinned 8 in
  H.set64 (host flag) 0;
  releasing flag 1 (fun () ->
      let spin = S.launch l k "spin" ~blocks:1 [ address flag; 10 * second ] in
      let v = Rig.Point.value (S.submit t [| S.words spin |]) in
      held_at t.g (v - 1) ~ms:20;
      say "queue";
      hear "queued";
      S.stop_driver t.g;
      equal int ~msg:"the word" v (N.signaled t.g));
  S.free_launches l;
  N.free t.g flag

(* Opens and closes keep, of the C heap, each device's edge alone: 80 bytes,
   which glibc's allocator holds in a chunk of 96. Warm opens first make the
   process's client and the GPU's objects, which stay. The runtime's own tables
   may grow by a few hundred bytes over the run, so 16 opens through the
   kernel's driver fail on a leak of more than 64 bytes an open. Over PCI each
   open boots the GPU's GSP, and an open and its close take about 4.5 s, so
   there one warm open and 3 counted ones fit a test's time, and fail on a leak
   of more than 341 bytes an open, of the edge or of the C heap that only PCI's
   path takes, for its VFIO calls and the boot's firmware images and VBIOS. Over
   PCI each open also gives back every range of the GPUs' addresses it took,
   which a leak there shows at the first open, where the heap shows it only as
   its allocator's table doubles. *)
let edge_chunk = 96
let runtime_slack = 1024
let warm_opens = 4
let opens = 16
let pci_warm_opens = 1
let pci_opens = 3

let opens_keep_edges () =
  let heap () =
    match Rig_support.heap_bytes () with
    | Some n -> n
    | None -> skip ~reason:"the system counts no C heap" ()
  in
  let warm_opens, opens =
    match S.path () with
    | Some Pci -> (pci_warm_opens, pci_opens)
    | Some Kernel | None -> (warm_opens, opens)
  in
  let ranges = Rig_nv_pci.taken in
  let cycle () =
    let t = S.open_ () in
    ignore (B.create t.d 1 : B.t);
    S.run t [||];
    S.close t;
    Gc.full_major ();
    Rig.free_cache t.d
  in
  for _ = 1 to warm_opens do
    cycle ()
  done;
  let taken = ranges () and c = heap () in
  for _ = 1 to opens do
    cycle ()
  done;
  equal ~msg:"the ranges of the GPUs' addresses taken" int taken (ranges ());
  at_most int ~msg:"the C heap's growth over the opens"
    ~than:((opens * edge_chunk) + runtime_slack)
    (heap () - c)

let timeline =
  group "timeline"
    [
      test "a close of an idle device leaves the word at the last value"
        stop_idle;
      test "opens and closes keep each device's edge alone of the C heap"
        opens_keep_edges;
      test
        "stop of a device waiting on a word that never moves leaves the word \
         at the last value (sampled)"
        stop_waiting;
      test
        "stop of a running device leaves the word at the last value, its \
         queued work never runs, and the GPU computes after (sampled)"
        stop_running;
      test
        "stop of a device running long grids of short blocks leaves the word \
         at the last value, and its queued work never runs (sampled)"
        (stop_grids ~blocks:long_grid ~grids:long_grids);
      test
        "stop of a device running short grids leaves the word at the last \
         value, and its queued work never runs (sampled)"
        (stop_grids ~blocks:short_grid ~grids:short_grids);
      test
        "a reset of a waiting device's compute channel ends its work (sampled)"
        reset_waiting;
      test
        "a reset of a running device's compute channel ends its kernel, and \
         the GPU computes after (sampled)"
        reset_running;
      test
        "stop of a waiting device beside another process's running kernel ends \
         none of that kernel's work (sampled)"
        stop_beside_running;
      test
        "a reset of a waiting device's channel beside another process's \
         running kernel ends that channel's work and none of the kernel's \
         (sampled)"
        reset_beside_running;
      test
        "stop of a running device ends none of the work of another process's \
         kernel queued for the engine (sampled)"
        stop_before_queued;
    ]

(* The shared device: the stateful tests' programs use one device, opened by the
   first and closed when the run ends. *)

let shared = fixture ~teardown:S.close S.open_

(* map_host: host ranges. Every range of mapped host memory maps, whatever
   pages it shares with ranges mapped before, and frees on its own. *)

module Registry = struct
  type t = { mutable regions : (int * int) list } (* pages [lo, hi) *)

  let arena = 4
  let pages (a, n) = (a / H.page, ((a + n - 1) / H.page) + 1)
  let make () = { regions = [] }

  let map m (a, n) =
    let lo, hi = pages (a, n) in
    let same (lo', hi') = lo = lo' && hi = hi' in
    let inside (lo', hi') = lo' <= lo && hi <= hi' && not (same (lo', hi')) in
    let partly (lo', hi') =
      lo < hi' && lo' < hi && not (inside (lo', hi') || same (lo', hi'))
    in
    cover "a range of the same pages as a mapped one"
      (List.exists same m.regions);
    cover "a range inside a mapped one's pages" (List.exists inside m.regions);
    cover "a range that shares only some of a mapped one's pages"
      (List.exists partly m.regions);
    m.regions <- m.regions @ [ (lo, hi) ];
    true

  let free m i =
    let lo, hi = List.nth m.regions i in
    m.regions <- List.filteri (fun j _ -> j <> i) m.regions;
    cover "a free of pages another range still maps"
      (List.exists (fun (lo', hi') -> lo < hi' && lo' < hi) m.regions)

  (* The system *)

  type sys = {
    t : S.t;
    base : int;
    scratch : N.region;
    kernels : S.kernels;
    launches : S.launches;
    lock : Mutex.t;
    mutable live : (N.region * int * int) list;
  }

  let start () =
    let t = shared () in
    {
      t;
      base = H.pages (arena * H.page);
      scratch = Option.get (N.alloc t.g Pinned (arena * H.page));
      kernels = S.kernels t;
      launches = S.launches t.g;
      lock = Mutex.create ();
      live = [];
    }

  let release s =
    List.iter (fun (r, _, _) -> N.free s.t.g r) s.live;
    N.free s.t.g s.scratch;
    S.free_launches s.launches;
    H.free_pages s.base (arena * H.page)

  let map_sys s (a, n) =
    match N.map_host s.t.g (s.base + a) n with
    | Maps r ->
        Mutex.protect s.lock (fun () -> s.live <- s.live @ [ (r, a, n) ]);
        true
    | Never | No_room -> false

  let free_sys s i =
    let r, _, _ = List.nth s.live i in
    N.free s.t.g r;
    Mutex.protect s.lock (fun () ->
        s.live <- List.filteri (fun j _ -> j <> i) s.live)

  (* Each region shares its bytes both ways: a kernel reads what the host wrote,
     and the host reads what a kernel wrote. *)
  let invariant _ s =
    let across ~dst ~src n =
      S.run s.t [| S.words (copy_after s.launches s.kernels ~dst ~src n) |];
      S.reset s.launches
    in
    List.iteri
      (fun i (r, a, n) ->
        let at = s.base + a in
        S.pattern at n (2 * i);
        across ~dst:(address s.scratch) ~src:(address r) n;
        equal int
          ~msg:(strf "the GPU reads [%d, %d)" a (a + n))
          (-1)
          (S.mismatch (host s.scratch) n (2 * i));
        S.pattern (host s.scratch) n ((2 * i) + 1);
        across ~dst:(address r) ~src:(address s.scratch) n;
        equal int
          ~msg:(strf "the host reads [%d, %d)" a (a + n))
          (-1)
          (S.mismatch at n ((2 * i) + 1)))
      s.live

  let range =
    let point = [ 0; 8; 2048; 4088; 4096; 4104; 8192; 12280 ] in
    let length = [ 8; 64; 2048; 4096; 4104; 8192 ] in
    let scale x = x * H.page / 4096 in
    Gen.with_pp
      (fun ppf (a, n) -> Format.fprintf ppf "(%d, %d)" a n)
      (Gen.frequency
         [
           ( 8,
             Gen.such_that
               (fun (a, n) -> a + n <= arena * H.page)
               (Gen.map
                  (fun (a, n) -> (scale a, scale n))
                  (Gen.pair (Gen.of_list point) (Gen.of_list length))) );
           (* One range drawn often, so that ranges of the same pages are drawn
              too. *)
           (2, Gen.constant (0, H.page));
         ])
end

let registry =
  abstract "r" ~release:Registry.release ~invariant:Registry.invariant

let mapped_regions =
  among int registry (fun m ->
      List.init (List.length m.Registry.regions) Fun.id)

let registry_commands =
  [
    command "start" (Gen.unit @-> makes registry) Registry.make Registry.start;
    command "map_host"
      (registry ^-> Registry.range @-> returns bool)
      Registry.map Registry.map_sys;
    command "free"
      (registry ^-> mapped_regions ^-> returns unit)
      Registry.free Registry.free_sys;
  ]

let stateful =
  group "stateful"
    [
      stateful ~count:100 ~steps:20 "map_host shares a host range both ways"
        registry_commands;
    ]

(* A path's faults *)

(* The fault the path's [free] raises in these tests, once it gave the memory
   back. *)
let free_fault = "the free faulted"

(* [faulty frees armed] is GPU 0's opener on NVIDIA's kernel driver, whose
   path's [free] counts itself in [frees] and, after its work, raises
   [Fault free_fault] while [!armed]. *)
let faulty frees armed =
  Rig_nv_nvidia.gpu_with 0 ~wrap:(fun p ->
      {
        p with
        free =
          (fun m ->
            incr frees;
            p.free m;
            if !armed then raise (N.Fault free_fault));
      })

(* Skips off NVIDIA's kernel driver, and ends the GPU's device a test before
   left open. *)
let on_kernel () =
  if S.path () <> Some S.Kernel then
    skip ~reason:"the fault is injected into NVIDIA's kernel driver's path" ();
  S.release ()

(* A free the path fails, through rig, loses the device with the path's fault:
   memory the path keeps is never dropped in silence. *)
let free_faulted_rig () =
  on_kernel ();
  let armed = ref false in
  let d = require_ok (Rig.open_ (faulty (ref 0) armed)) in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
  let b = B.create d 4096 in
  armed := true;
  equal bool ~msg:"the early free" true (B.free b);
  Rig.free_cache d;
  armed := false;
  equal (option string) ~msg:"the loss" (Some free_fault) (Rig.lost d)

(* [stopped ~fail] stops a new device of GPU 0, its path's frees raising if
   [fail]: what the stop answered, and the frees it made. *)
let stopped ~fail =
  let frees = ref 0 and armed = ref false in
  let g = require_ok (Rig_gpu_support.opened (faulty frees armed)) in
  let before = !frees in
  armed := fail;
  let answer =
    match N.stop g ~fault:None with
    | () -> "returned"
    | exception N.Fault why -> why
  in
  armed := false;
  (answer, !frees - before)

(* A stop whose frees the path fails gives back all the device's memory, as a
   stop nothing fails does, then raises the path's fault, and the GPU opens
   again. *)
let stop_faulted () =
  on_kernel ();
  let answer, frees = stopped ~fail:false in
  equal string ~msg:"a stop nothing fails" "returned" answer;
  let answer, frees' = stopped ~fail:true in
  equal string ~msg:"a stop whose frees fail" free_fault answer;
  equal int ~msg:"the frees of each" frees frees';
  N.stop (require_ok (Rig_gpu_support.opened (S.opener 0))) ~fault:None

(* The bytes of a channel's error notifier, a page of [Pinned] memory
   (rig_nv.mli). A growth of the channels allocates their block, then their
   notifiers (rig_nv.ml's [channel_memory]), so a path that refuses a
   notifier makes the growth short with the block taken. *)
let notifier = 4096

(* [short_of_notifiers armed] is GPU 0's opener on NVIDIA's kernel driver,
   whose path, while [!armed], has no [Pinned] memory of [notifier] bytes and,
   after its work, raises [Fault free_fault] from the free of a region it gave
   while armed. *)
let short_of_notifiers armed =
  Rig_nv_nvidia.gpu_with 0 ~wrap:(fun p ->
      let given = ref [] in
      let alloc kind n =
        if !armed && kind = N.Host && n = notifier then None
        else
          let m = p.alloc kind n in
          (match m with
          | Some m when !armed -> given := m.N.address :: !given
          | Some _ | None -> ());
          m
      in
      let free (m : _ N.memory) =
        p.free m;
        if !armed && List.mem m.address !given then raise (N.Fault free_fault)
      in
      { p with alloc; free })

(* A growth of the channels the path has no notifier for gives back the memory
   it took for them: a free the path fails there raises the path's fault, which
   loses the device, as a free the path fails anywhere else does. *)
let growth_faulted () =
  on_kernel ();
  let armed = ref false in
  let g = require_ok (Rig_gpu_support.opened (short_of_notifiers armed)) in
  let stop () =
    armed := false;
    N.stop g ~fault:None
  in
  Fun.protect ~finally:stop @@ fun () ->
  let past_rings = [| (0, Array.make 600_000 0) |] in
  equal string ~msg:"past the rings" "GROW" (S.Edge.room g past_rings);
  armed := true;
  let answer =
    match N.grow g with
    | Grown -> "Grown"
    | Short n -> strf "Short %d" n
    | exception N.Fault why -> "Fault " ^ why
  in
  equal string ~msg:"the growth" ("Fault " ^ free_fault) answer

(* How the RM answers the frees of objects in [rm_keeping]. *)
type rm_free = Refuses | Faults

let rm_fault = "the RM's free faulted"

(* What the path of [rm_keeping] does: [recording], it counts the objects it
   makes under the device and the regions it gives; [lacking], it lacks the
   resources to schedule a channel group; [failing], it answers the free of
   each RM object as the test's [rm_free] says. *)
type switches = {
  mutable recording : bool;
  mutable lacking : bool;
  mutable failing : bool;
}

(* GPU 0's opener; the objects its path made under the device while
   recording; the frees of regions it gave while recording; those regions
   still taken; and, once the switches are off and the device stopped, the
   give-back of those objects, then of those regions. *)
type rm_keeping = {
  opener : N.t Rig_edge.opener;
  objects : unit -> int;
  frees : unit -> int;
  taken : unit -> int;
  release : unit -> unit;
}

(* [rm_keeping answer sw] is GPU 0 on NVIDIA's kernel driver, whose path does
   as [sw] says, its RM's frees answering as [answer] says while failing. *)
let rm_keeping answer sw =
  let frees = ref 0 and objects = ref [] and given = ref [] in
  let path = ref None in
  let wrap (p : _ N.path) =
    path := Some p;
    let rm_free = Option.get p.rm.free in
    let alloc ~parent cls q =
      let r = p.rm.alloc ~parent cls q in
      (match r with
      | Ok h when sw.recording && parent = p.device -> objects := h :: !objects
      | Ok _ | Error _ -> ());
      r
    in
    let schedule group q =
      if sw.lacking then Error (N.Lacking "no resources to schedule the group")
      else p.rm.schedule group q
    in
    let free ~parent h =
      match (sw.failing, answer) with
      | false, _ -> rm_free ~parent h
      | true, Refuses -> Error (N.Refused "the RM refused the free")
      | true, Faults -> raise (N.Fault rm_fault)
    in
    let rm = { p.rm with alloc; schedule; free = Some free } in
    let alloc kind n =
      let m = p.alloc kind n in
      (match m with
      | Some m when sw.recording -> given := m :: !given
      | Some _ | None -> ());
      m
    in
    let ours (m : _ N.memory) (m' : _ N.memory) = m.address = m'.address in
    let free m =
      if List.exists (ours m) !given then begin
        incr frees;
        given := List.filter (fun m' -> not (ours m m')) !given
      end;
      p.free m
    in
    { p with rm; alloc; free }
  in
  (* An object the device's stop freed already is refused again. An open that
     failed before it made the path leaves nothing to give back. *)
  let release () =
    Option.iter
      (fun (p : _ N.path) ->
        List.iter
          (fun h -> ignore (Option.get p.rm.free ~parent:p.device h))
          !objects;
        List.iter p.free !given)
      !path
  in
  {
    opener = Rig_nv_nvidia.gpu_with 0 ~wrap;
    objects = (fun () -> List.length !objects);
    frees = (fun () -> !frees);
    taken = (fun () -> List.length !given);
    release;
  }

(* [with_rm_keeping answer f] is [f k sw g] on a device [g] of [k], which is
   [rm_keeping answer sw], its switches all off at the start, and turned off
   before the device stops. The test then gives back what [k] kept, also after
   an open or a stop that failed. *)
let with_rm_keeping answer f =
  on_kernel ();
  let sw = { recording = false; lacking = false; failing = false } in
  let k = rm_keeping answer sw in
  Fun.protect ~finally:k.release @@ fun () ->
  let g = require_ok (Rig_gpu_support.opened k.opener) in
  let stop () =
    sw.recording <- false;
    sw.lacking <- false;
    sw.failing <- false;
    N.stop g ~fault:None
  in
  Fun.protect ~finally:stop (fun () -> f k sw g)

(* Parts of 300,000 entries, past the 262,144 of a channel's ring at open, and
   of 1,100,000, past the 2^20 the first growth's ring holds (rig_nv.mli). *)
let past_rings = [| (0, Array.make 600_000 0) |]
let past_grown = [| (0, Array.make 2_200_000 0) |]

let grown = function
  | Rig_edge.Grown -> "Grown"
  | Short _ -> "Short"

(* A growth whose channels the RM made but cannot schedule gives back what it
   took. Where the RM keeps a channel, refusing its free or faulting, the
   memory the channel names stays taken: the GPU may still read it. A refusal
   leaves the growth short; a fault raises it, which loses the device. *)
let rm_kept answer () =
  with_rm_keeping answer @@ fun k sw g ->
  equal string ~msg:"past the rings" "GROW" (S.Edge.room g past_rings);
  sw.recording <- true;
  sw.lacking <- true;
  sw.failing <- true;
  let got =
    match N.grow g with
    | a -> grown a
    | exception N.Fault why -> "Fault " ^ why
  in
  let frees = k.frees () in
  let want =
    match answer with Refuses -> "Short" | Faults -> "Fault " ^ rm_fault
  in
  equal string ~msg:"the growth" want got;
  at_least int ~msg:"the objects the growth made" ~than:1 (k.objects ());
  equal int ~msg:"the frees of what the growth took" 0 frees

(* Two growths replace the first set of channels before a room installed it,
   so the next allocation gives that set back. A fault of the RM's free there
   passes on from the allocation, and the set's memory stays taken. *)
let replaced_kept () =
  with_rm_keeping Faults @@ fun k sw g ->
  sw.recording <- true;
  equal string ~msg:"past the rings" "GROW" (S.Edge.room g past_rings);
  equal string ~msg:"the first growth" "Grown" (grown (N.grow g));
  equal string ~msg:"past the set handed" "GROW" (S.Edge.room g past_grown);
  equal string ~msg:"the second growth" "Grown" (grown (N.grow g));
  let frees = k.frees () in
  sw.failing <- true;
  let got =
    match N.alloc g Pinned H.page with
    | Some r ->
        N.free g r;
        "Some"
    | None -> "None"
    | exception N.Fault why -> "Fault " ^ why
  in
  equal string ~msg:"the allocation" ("Fault " ^ rm_fault) got;
  equal int ~msg:"the frees of the replaced set" frees (k.frees ())

(* [with_rm_unfreeing f] is [f g] on a device [g] of GPU 0 on NVIDIA's kernel
   driver, whose path's RM frees no object ([rm]'s [free] is [None]). The stop
   of such a device keeps its objects and the memory they name: the test then
   frees the objects the device made under the RM's device, through the RM's own
   free, then the regions the path still gives, also after an open or a stop
   that failed. *)
let with_rm_unfreeing f =
  on_kernel ();
  let objects = ref [] and given = ref [] and path = ref None in
  let wrap (p : _ N.path) =
    path := Some p;
    let alloc ~parent cls q =
      let r = p.rm.alloc ~parent cls q in
      (match r with
      | Ok h when parent = p.device -> objects := h :: !objects
      | Ok _ | Error _ -> ());
      r
    in
    let rm = { p.rm with alloc; free = None } in
    let alloc kind n =
      let m = p.alloc kind n in
      Option.iter (fun m -> given := m :: !given) m;
      m
    in
    let ours (m : _ N.memory) (m' : _ N.memory) = m.address = m'.address in
    let free m =
      given := List.filter (fun m' -> not (ours m m')) !given;
      p.free m
    in
    { p with rm; alloc; free }
  in
  let release () =
    Option.iter
      (fun (p : _ N.path) ->
        List.iter
          (fun h -> ignore (Option.get p.rm.free ~parent:p.device h))
          !objects;
        List.iter p.free !given)
      !path
  in
  Fun.protect ~finally:release @@ fun () ->
  let g =
    require_ok (Rig_gpu_support.opened (Rig_nv_nvidia.gpu_with 0 ~wrap))
  in
  Fun.protect ~finally:(fun () -> N.stop g ~fault:None) (fun () -> f g)

(* Where the path's RM frees no object, a trim leaves the channels a growth
   handed: a set it withdrew would stay with its objects, and the next growth
   would make another. The room that asked for them installs them, and its
   submission runs on them. *)
let handed_unfreed () =
  with_rm_unfreeing @@ fun g ->
  hand g past_rings;
  S.Edge.trim g;
  N.free g (alloc g Pinned H.page);
  equal string ~msg:"the room after the trim" "FITS" (S.Edge.room g past_rings);
  let v = N.signaled g + 1 in
  S.Edge.submit g ~v past_rings;
  reach g v

(* Where the path neither unregisters nor frees a device's channels, the stop
   keeps them, and their work finishes: once the wait of the work they hold is
   met, the word reaches the last value (rig_nv.mli). The stop of a device whose
   work waits keeps its channels off the runlist first, and must schedule the
   ones it keeps again. The test then ends the channels' registration, frees the
   objects the device made under the RM's device, then the regions the path
   still gives, also after an open or a stop that failed. *)
let stop_kept () =
  on_kernel ();
  let channels = ref [] and objects = ref [] and given = ref [] in
  let path = ref None in
  let wrap (p : _ N.path) =
    path := Some p;
    let alloc ~parent cls q =
      let r = p.rm.alloc ~parent cls q in
      (match r with
      | Ok h when parent = p.device -> objects := h :: !objects
      | Ok _ | Error _ -> ());
      r
    in
    let rm = { p.rm with alloc; free = None } in
    let alloc kind n =
      let m = p.alloc kind n in
      Option.iter (fun m -> given := m :: !given) m;
      m
    in
    let ours (m : _ N.memory) (m' : _ N.memory) = m.address = m'.address in
    let free m =
      given := List.filter (fun m' -> not (ours m m')) !given;
      p.free m
    in
    let unregister ch =
      channels := ch :: !channels;
      Error "the test keeps the channel"
    in
    { p with rm; alloc; free; unregister }
  in
  let release () =
    Option.iter
      (fun (p : _ N.path) ->
        List.iter (fun ch -> ignore (p.unregister ch)) !channels;
        List.iter
          (fun h -> ignore (Option.get p.rm.free ~parent:p.device h))
          !objects;
        List.iter p.free !given)
      !path
  in
  Fun.protect ~finally:release @@ fun () ->
  let t = handed ~make:(Rig_nv_nvidia.gpu_with 0 ~wrap).make () in
  let l = S.launches t.g in
  let w = alloc t.g Pinned 8 in
  H.set64 (host w) 0;
  let v =
    Rig.Point.value (S.submit t [| S.words (acquire l (address w) 1) |])
  in
  held_at t.g (v - 1) ~ms:20;
  S.stop_driver t.g;
  H.set64 (host w) 1;
  held_at ~msg:"the word after the stop" t.g v ~ms:20

(* The scheduling of the channels the RM refuses where it lacks the resources
   ([rm_keeping]'s [lacking]). *)
let unscheduled = "scheduling the channels: no resources to schedule the group"

(* [failed_open answer] opens GPU 0 on [rm_keeping], whose RM lacks the
   resources to schedule the channels, a step after the open made them, and
   answers the frees of RM objects as [answer] says, or frees them if [None]:
   the open's [Error], the frees of the regions it gave, and those still
   taken, before the test gives back what stayed. *)
let failed_open answer =
  on_kernel ();
  let failing = Option.is_some answer in
  let sw = { recording = true; lacking = true; failing } in
  let k = rm_keeping (Option.value answer ~default:Refuses) sw in
  let got = Rig_gpu_support.opened k.opener in
  let frees = k.frees () and taken = k.taken () in
  sw.recording <- false;
  sw.lacking <- false;
  sw.failing <- false;
  match got with
  | Ok g ->
      N.stop g ~fault:None;
      k.release ();
      failwith "the open succeeded"
  | Error why ->
      k.release ();
      (why, frees, taken)

(* A failed open gives back what it took. Where the RM keeps an object,
   refusing its free or faulting, the memory the object names stays taken, and
   the open's [Error] says so after its own reason. *)
let make_failed () =
  let why, frees, taken = failed_open None in
  equal string ~msg:"an open the RM frees after" unscheduled why;
  at_least int ~msg:"the frees of what it took" ~than:1 frees;
  equal int ~msg:"the regions still taken" 0 taken;
  let why, frees, taken = failed_open (Some Refuses) in
  equal string ~msg:"an open whose frees the RM refuses"
    (unscheduled
   ^ "; an object or registration the open made stayed, and the memory it \
      names stays taken")
    why;
  equal int ~msg:"the frees of what it took, kept" 0 frees;
  at_least int ~msg:"the regions still taken, kept" ~than:1 taken;
  let why, frees, _ = failed_open (Some Faults) in
  equal string ~msg:"an open whose frees the RM faults on"
    (unscheduled ^ "; giving back what the open made: " ^ rm_fault)
    why;
  equal int ~msg:"the frees of what it took, faulted" 0 frees

(* The RM answers each control under a lock that any process's call may hold,
   as one whose channels' teardown waits for this device's running work. Here
   every report of the multiprocessors' and the MMU's faults answers 1.5 s
   late, past the 1 s the work runs: a wait still loses the device once the
   word has stood still for the path's bound of 300 ms. *)
let late_rm_hang () =
  on_kernel ();
  let hang_ms = 300 and late_s = 1.5 in
  let wrap (p : _ N.path) =
    let late f debugger params =
      Unix.sleepf late_s;
      f debugger params
    in
    let rm =
      {
        p.rm with
        sm_errors = late p.rm.sm_errors;
        mmu_faults = late p.rm.mmu_faults;
      }
    in
    { p with rm; hang_ms = Some hang_ms }
  in
  let o = Rig_nv_nvidia.gpu_with 0 ~wrap and raw = ref None in
  let make ~word =
    Result.map
      (fun g ->
        raw := Some g;
        g)
      (o.make ~word)
  in
  let d = require_ok (Rig.open_ { o with make }) in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
  let t = { S.d; g = Option.get !raw } in
  let p = S.submit_work t [ S.spin t ~ns:second ] in
  let why = Printf.sprintf "no progress for %d ms" hang_ms in
  raises_match ~msg:"the wait"
    (function Rig.Lost (_, w) -> w = why | _ -> false)
    (fun () -> Rig.Point.wait p);
  equal (option string) ~msg:"the loss" (Some why) (Rig.lost d)

let faults =
  group "a path's faults"
    [
      test "a free the path fails loses the device through rig"
        free_faulted_rig;
      test "a stop gives back every memory, then raises a free's fault"
        stop_faulted;
      test "a growth short of memory raises a free's fault" growth_faulted;
      test "a growth keeps the memory of a channel the RM refused to free"
        (rm_kept Refuses);
      test "a growth raises the fault of an RM free, keeping its memory"
        (rm_kept Faults);
      test "a replaced set the RM faults on keeps its memory, raising"
        replaced_kept;
      test "a trim leaves the channels handed where the RM frees nothing"
        handed_unfreed;
      test
        "a stop whose channels the path keeps lets their work finish, and the \
         word reach the last value"
        stop_kept;
      test "a failed open names the memory an object the RM kept names"
        make_failed;
      test "a hang loses the device at its bound while the RM answers late"
        late_rm_hang;
    ]

(* Fetches from video memory *)

(* Each channel group an open makes has a miss in the GPU's caches fetch 128
   bytes from video memory for both units, as CUDA's context does with its
   L2 fetch granularity at 128 bytes, and the RM takes the command. The value
   2 is NV0090_CTRL_PROGRAM_VIDMEM_PROMOTE_SIZE_128B (ctrl0090.h), each unit's
   size a word of the parameters. *)
let fetches_128_bytes () =
  on_kernel ();
  let sent = ref [] in
  let wrap (p : _ N.path) =
    let promote group q =
      let r = p.rm.promote group q in
      let answer = match r with Ok () -> "taken" | Error _ -> "refused" in
      let l1 = N.get q (0, 4) and t1 = N.get q (4, 4) in
      sent := Printf.sprintf "l1 %d, t1 %d, %s" l1 t1 answer :: !sent;
      r
    in
    { p with rm = { p.rm with promote } }
  in
  let opener = Rig_nv_nvidia.gpu_with 0 ~wrap in
  N.stop (require_ok (Rig_gpu_support.opened opener)) ~fault:None;
  equal (list string) ~msg:"the commands" [ "l1 2, t1 2, taken" ] !sent

(* The command is a hint: an RM that refuses it leaves the fetches as they
   were, and the GPU opens and runs work. *)
let refused_promote () =
  on_kernel ();
  let wrap (p : _ N.path) =
    let promote _ _ = Error (N.Refused "the RM refused the promotion") in
    { p with rm = { p.rm with promote } }
  in
  let d = require_ok (Rig.open_ (Rig_nv_nvidia.gpu_with 0 ~wrap)) in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
  let b = B.create d 4096 and h = B.create Rig.host 4096 in
  B.fill b 'x';
  B.copy ~src:b ~dst:h;
  equal char ~msg:"a byte the GPU filled" 'x'
    (B.read h Bigarray.char (fun a -> Bigarray.Array1.get a 4095));
  equal (option string) ~msg:"the loss" None (Rig.lost d)

let fetches =
  group "fetches from video memory"
    [
      test "a channel group fetches 128 bytes a miss" fetches_128_bytes;
      test "a refused promotion leaves the open as it was" refused_promote;
    ]

(* Copying out *)

(* The 32-bit words a read takes, 1 MiB. *)
let read_words = 1 lsl 18

(* The bytes of the words [double_index] stores, little-endian. *)
let doubled =
  String.init (4 * read_words) (fun i ->
      Char.chr (((2 * (i / 4)) lsr (8 * (i mod 4))) land 0xff))

let contents h =
  B.read h Bigarray.char (fun a ->
      String.init (Bigarray.Array1.dim a) (Bigarray.Array1.get a))

(* [dst] blank, then the boxes [xs] of [src] submitted into it: its bytes. *)
let copied src xs =
  let dst = B.create Rig.host (4 * read_words) in
  B.write dst Bigarray.char (fun a -> Bigarray.Array1.fill a '.');
  ignore (B.submit_copy ~src ~dst xs : Rig.Point.t);
  contents dst

let box ~at ~width ~rows ~pitch =
  {
    B.src_offset = at;
    dst_offset = at;
    width;
    rows;
    src_pitch = pitch;
    dst_pitch = pitch;
  }

(* The reads, each with the bytes it gives of [doubled]. The last takes a part
   of a word for every other word, more parts than the channel's rings hold. *)
let reads =
  let all = Fun.id in
  [
    ( "Buffer.copy",
      (fun src ->
        let dst = B.create Rig.host (4 * read_words) in
        B.copy ~src ~dst;
        contents dst),
      all );
    ( "Buffer.submit_copy",
      (fun src ->
        let dst = B.create Rig.host (4 * read_words) in
        let p = B.submit_copy ~src ~dst [| B.row (4 * read_words) |] in
        equal ~msg:"the point reached at the return" bool true
          (Rig.Point.reached p);
        contents dst),
      all );
    ( "Buffer.blit_to_bytes",
      (fun src ->
        let b = Bytes.make (4 * read_words) '.' in
        B.blit_to_bytes src 0 b 0 (4 * read_words);
        Bytes.to_string b),
      all );
    ( "Buffer.submit_copy of three bytes of each word",
      (fun src -> copied src [| box ~at:0 ~width:3 ~rows:read_words ~pitch:4 |]),
      String.mapi (fun i c -> if i mod 4 = 3 then '.' else c) );
    ( "Buffer.submit_copy of every other word, a box each",
      (fun src ->
        copied src
          (Array.init (read_words / 2) (fun i ->
               box ~at:(8 * i) ~width:4 ~rows:1 ~pitch:4))),
      String.mapi (fun i c -> if i mod 8 >= 4 then '.' else c) );
  ]

(* A read of the GPU's memory into memory the host pages returns with the words
   a kernel stored, while a value submitted after the kernel's spins until the
   test sets [flag]: the device copies out on a channel of its own, and the copy
   reads every write of the work the word shows. A device whose path bounds
   progress copies out on its queues. *)
let read_beside (_, read, want) =
  if S.path () = Some Pci then
    skip ~reason:"over PCI the device copies out on its queues" ();
  S.with_shared @@ fun ({ g; d } as t) ->
  let threads = 256 in
  let src = B.create d (4 * read_words) in
  let store =
    Rig_gpu_support.launching (kernel_image d) "double_index" ~params:16
      ~groups:(read_words / threads) ~threads
      [| (src, Rig.Read_write, 0) |]
      (fun b -> Bytes.set_int64_le b 8 (Int64.of_int read_words))
  in
  ignore (S.submit_work t [ store ] : Rig.Point.t);
  let k = S.kernels t in
  let l = S.launches g in
  let flag = alloc g Pinned 8 in
  H.set64 (host flag) 0;
  let spin = S.launch l k "spin" ~blocks:1 [ address flag; 10 * second ] in
  let later = S.submit t [| S.words spin |] in
  let got, reached =
    Fun.protect ~finally:(fun () ->
        H.set64 (host flag) 1;
        Rig.Point.wait later;
        S.free_launches l;
        N.free g flag)
    @@ fun () ->
    let got = read src in
    (got, Rig.Point.reached later)
  in
  equal bool ~msg:"the later value reached at the return" false reached;
  equal string ~msg:"the words" (want doubled) got

(* The ticket a device's first copy out follows lies 2^10 below 2^32, so a fresh
   device's reads past 2^10 cross the wrap of the 32-bit word its copies
   release, and each returns the bytes it reads. *)
let wrap_reads = (1 lsl 10) + 64

let reads_across_wrap () =
  S.with_ @@ fun { d; _ } ->
  let src = B.create d 8 and b = Bytes.create 8 in
  for i = 0 to wrap_reads do
    let x = Bytes.create 8 in
    Bytes.set_int64_le x 0 (Int64.of_int i);
    B.blit_from_string (Bytes.to_string x) 0 src 0 8;
    B.blit_to_bytes src 0 b 0 8;
    equal int ~msg:(strf "read %d" i) i (Int64.to_int (Bytes.get_int64_le b 0))
  done

(* Reads that two domains start at once, each of more parts than the copy out
   channel's rings hold, each read their own source's bytes, across the wrap of
   the word: copies out serialise on the device, and a wait returns once its own
   copy's bytes are there. *)
let reads_from_domains () =
  S.with_ @@ fun { d; _ } ->
  let n = 4 * read_words in
  let pattern c = String.init n (fun i -> Char.chr (i * c land 0xff)) in
  let source c =
    let src = B.create d n in
    B.blit_from_string (pattern c) 0 src 0 n;
    src
  in
  let a = source 3 and b = source 5 in
  let want c =
    String.mapi (fun i x -> if i mod 8 >= 4 then '.' else x) (pattern c)
  in
  let boxes =
    Array.init (read_words / 2) (fun i ->
        box ~at:(8 * i) ~width:4 ~rows:1 ~pitch:4)
  in
  let small = B.create d 8 and into = Bytes.create 8 in
  for _ = 1 to (1 lsl 10) - 8 do
    B.blit_to_bytes small 0 into 0 8
  done;
  let reader src =
    Domain.spawn (fun () -> List.init 4 (fun _ -> copied src boxes))
  in
  let ra = reader a and rb = reader b in
  let got_a = Domain.join ra and got_b = Domain.join rb in
  equal (list string) ~msg:"the first domain's reads"
    (List.init 4 (fun _ -> want 3))
    got_a;
  equal (list string) ~msg:"the second domain's reads"
    (List.init 4 (fun _ -> want 5))
    got_b

(* A GPU whose RM refuses the copy out channel's copy engine object opens, and
   copies out on its queues. *)
let refused_out () =
  on_kernel ();
  let asked = ref 0 in
  let wrap (p : _ N.path) =
    let alloc ~parent c q =
      if c = p.gpu.copy_class && Option.is_some q then begin
        incr asked;
        Error (N.Refused "the RM refused the copy engine")
      end
      else p.rm.alloc ~parent c q
    in
    { p with rm = { p.rm with alloc } }
  in
  let d = require_ok (Rig.open_ (Rig_nv_nvidia.gpu_with 0 ~wrap)) in
  Fun.protect ~finally:(fun () -> Rig.close d) @@ fun () ->
  let b = B.create d 4096 and h = B.create Rig.host 4096 in
  B.fill b 'x';
  B.copy ~src:b ~dst:h;
  equal int ~msg:"the refused copy engines" 1 !asked;
  equal char ~msg:"a byte the GPU filled" 'x'
    (B.read h Bigarray.char (fun a -> Bigarray.Array1.get a 4095));
  equal (option string) ~msg:"the loss" None (Rig.lost d)

let copying =
  group "copying out"
    (test "reads cross the wrap of the word" reads_across_wrap
    :: test "two domains' reads each read their own bytes" reads_from_domains
    :: test "a refused copy out channel leaves copies out on the queues"
         refused_out
    :: List.map
         (fun ((name, _, _) as c) ->
           test (strf "%s returns while later work runs" name) (fun () ->
               read_beside c))
         reads)

(* Usage *)

(* The RM samples a GPU's load from the work it runs, every 200 ms on an RTX
   5000 Ada: after a kernel of three of its samples' periods, the load since its
   submit is more than none. A window from the submit holds the whole kernel,
   however late the wait returns. A kernel of one period showed a load of over
   50 in each of twelve tries there. *)
let busy_ns = 600_000_000

let busy_after_work () =
  if S.path () <> Some Kernel then
    skip ~reason:"no GPU that NVIDIA's kernel driver holds" ();
  S.with_ @@ fun t ->
  let submitted = Rig.Profile.now () in
  Rig.Point.wait (S.submit_work t [ S.spin t ~ns:busy_ns ]);
  let window = Float.of_int (Rig.Profile.now () - submitted) /. 1e9 in
  let u =
    require_ok ~pp:Format.pp_print_string (Rig_nv_nvidia.usage ~window 0)
  in
  match u.busy with
  | Some b -> greater ~msg:"busy" float_exact ~than:0. b
  | None -> fail "no sample of the work's seconds"

let usage =
  group "usage" [ test "a GPU that ran work was busy" busy_after_work ]

let () =
  if Array.length Sys.argv = 2 && Sys.argv.(1) = dma_child then
    exit
      (match exports_bus () with
      | () -> 0
      | exception e ->
          prerr_endline (Printexc.to_string e);
          1);
  let child f =
    exit
      (match f () with
      | () -> 0
      | exception e ->
          print_endline (Printexc.to_string e);
          1)
  in
  if Array.length Sys.argv = 2 && Sys.argv.(1) = kernel_child then
    child kernel_beside;
  if Array.length Sys.argv = 2 && Sys.argv.(1) = queued_child then
    child kernel_queued;
  exit
    (run "rig_nv"
       [
         gpus;
         locks;
         parameters;
         facts;
         memory;
         dma;
         work;
         launches;
         room;
         local;
         local_trimmed;
         channels;
         images;
         timeline;
         stateful;
         faults;
         fetches;
         copying;
         usage;
       ])
