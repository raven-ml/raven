(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Sources: the Linux kernel's include/uapi/linux/kfd_ioctl.h and
   include/uapi/drm/amdgpu_drm.h for the compute interface and the render
   node's queries, and drivers/gpu/drm/amd/amdkfd for signal events and their
   slots (kfd_events.c), the sizes of a queue's context save area
   (kfd_queue.c) and the topology under
   /sys/devices/virtual/kfd/kfd/topology. *)

(* The process's KFD state (its file, each GPU's address space, the event page)
   is made under its [opening]; a device's queues and events are its own. Any
   domain may call the path's functions. Its locks ([Rig_amd.Lock]) hold no
   other but [opening], which [queue] takes under a device's growth lock. *)

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let ( let* ) = Result.bind

module Amd = Rig_amd

(* The stubs raise [Unix.Unix_error] where a system call fails. *)

external open_file : string -> int = "caml_rig_amd_amdgpu_open"
external close_file : int -> unit = "caml_rig_amd_amdgpu_close"
external reserve : int -> int = "caml_rig_amd_amdgpu_reserve"

external map_file : int -> int -> int -> int64 -> int
  = "caml_rig_amd_amdgpu_map"

external unmap_mem : int -> int -> unit = "caml_rig_amd_amdgpu_unmap"
external store64 : int -> int -> unit = "caml_rig_amd_amdgpu_store64"
external clock : int -> int -> int = "caml_rig_amd_amdgpu_clock"

(* Requests

   The requests the path makes of KFD and of a GPU's render node, which the
   stubs pack in Linux's uapi structures. A request raises [Unix.Unix_error]
   for the kernel's refusal, and the stubs read and build the constructors of
   the variants here by their order. *)

(* The kinds of memory the path allocates: GPU memory, GPU memory the host maps
   through the BAR, system memory the kernel driver owns, the process's own
   memory, the page of registers the driver remaps, and system memory the
   kernel driver owns whose lines the GPU's L2 may keep. *)
type memory = Gpu | Bar | System | Userptr | Mmio | Cached

(* The kinds of events: a signal, a memory exception, a hardware exception. *)
type event = Signal | Memory | Hardware

(* The kinds of queues. *)
type queue = Pm4 | Aql | Sdma

(* A fault: as an exception event reports it, a memory fault of GPU [gpu] at
   [va] with its failure's bits and error type, or a hardware exception of GPU
   [gpu] with its reset's type and cause and whether memory was lost, all 0
   before Linux 6.8, whose KFD keeps them to itself; or as a GPU's render node
   keeps it, a page fault at [va] with the status its memory hub gave
   (VM_L2_PROTECTION_FAULT_STATUS). Only the stubs build one. *)
type fault = private
  | Memory_fault of {
      gpu : int;
      va : int;
      not_present : int;
      read_only : int;
      no_execute : int;
      imprecise : int;
      error_type : int;
    }
  | Hardware_exception of {
      gpu : int;
      reset_type : int;
      reset_cause : int;
      memory_lost : int;
    }
  | Page_fault of { va : int; status : int }

let fault_message = function
  | Memory_fault f ->
      Printf.sprintf
        "memory fault at 0x%x (not present %d, read-only %d, no execute %d, \
         imprecise %d, error type %d)"
        f.va f.not_present f.read_only f.no_execute f.imprecise f.error_type
  | Hardware_exception { gpu = 0; _ } ->
      "hardware exception of an AMD GPU, which Linux before 6.8 does not name"
  | Hardware_exception h ->
      Printf.sprintf
        "hardware exception of the AMD GPU with KFD id %d (reset type %d, \
         reset cause %d, memory lost %d)"
        h.gpu h.reset_type h.reset_cause h.memory_lost
  | Page_fault p ->
      Printf.sprintf "memory fault at 0x%x (status 0x%x)" p.va p.status

(* KFD *)

(* [kfd_version kfd] is KFD's version, major * 1000 + minor. *)
external kfd_version : int -> int = "caml_rig_amd_amdgpu_version"

(* [kfd_acquire_vm kfd drm gpu] gives the process the address space of GPU
   [gpu], whose render node is open as [drm]. *)
external kfd_acquire_vm : int -> int -> int -> unit
  = "caml_rig_amd_amdgpu_acquire_vm"

external kfd_runtime_enable : int -> unit
  = "caml_rig_amd_amdgpu_runtime_enable"

(* [kfd_available kfd gpu] is the bytes of GPU [gpu]'s memory KFD would still
   give the process. *)
external kfd_available : int -> int -> int = "caml_rig_amd_amdgpu_available"

(* [kfd_alloc kfd gpu va bytes m ~writable] allocates [bytes] bytes of [m] for
   GPU [gpu] at the address [va], which the GPU may write if [writable]: its
   handle and the offset to map it at. *)
external kfd_alloc :
  int -> int -> int -> int -> memory -> writable:bool -> int * int64
  = "caml_rig_amd_amdgpu_alloc_byte" "caml_rig_amd_amdgpu_alloc"

external kfd_free : int -> int -> unit = "caml_rig_amd_amdgpu_free"

(* [kfd_export kfd handle] is a new dma-buf descriptor over [handle],
   close-on-exec. *)
external kfd_export : int -> int -> int = "caml_rig_amd_amdgpu_export"

(* [kfd_map_gpu kfd handle gpu map] maps [handle] for GPU [gpu], or unmaps it
   if [map] is [false]: the GPUs it reached. *)
external kfd_map_gpu : int -> int -> int -> bool -> int
  = "caml_rig_amd_amdgpu_map_gpu"

(* [kfd_event kfd k page] makes an event of kind [k] on the event page whose
   handle is [page], or 0 for events after the page's first: its id. *)
external kfd_event : int -> event -> int -> int = "caml_rig_amd_amdgpu_event"

external kfd_destroy_event : int -> int -> unit
  = "caml_rig_amd_amdgpu_destroy_event"

(* [kfd_queue kfd k gpu ring ring_bytes eop eop_bytes save save_bytes
   ctl_stack write read] makes a queue of kind [k] on GPU [gpu]: its id and
   its doorbell's offset. *)
external kfd_queue :
  int ->
  queue ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int ->
  int * int64 = "caml_rig_amd_amdgpu_queue_byte" "caml_rig_amd_amdgpu_queue"

external kfd_destroy_queue : int -> int -> unit
  = "caml_rig_amd_amdgpu_destroy_queue"

(* [kfd_sleep kfd id ms after] waits at most [ms] for the signal event [id],
   with [after] as its last age. It is the event's age once it woke the wait,
   and [after] if it did not or the KFD keeps no age. It allocates nothing. *)
external kfd_sleep : int -> int -> int -> int -> int
  = "caml_rig_amd_amdgpu_sleep"

(* [kfd_faults kfd memory hardware] is the last fault that the memory exception
   event [memory] reports, then the last that the hardware exception event
   [hardware] does. It never waits, the events keep their reports, and before
   the process's first fault it makes one request and allocates nothing. *)
external kfd_faults : int -> int -> int -> fault list
  = "caml_rig_amd_amdgpu_faults"

external reraise : exn -> 'a = "%reraise"

(* [kfd_sleep] with the thread's signals unblocked, so that a signal's
   handler runs in its wait. *)
let kfd_nap fd event ms after =
  Rig_edge_primitive.unblock ();
  match kfd_sleep fd event ms after with
  | age ->
      Rig_edge_primitive.block ();
      age
  | exception e ->
      Rig_edge_primitive.block ();
      reraise e

(* The render node *)

(* [device_info drm] is the GPU's clock in kHz, its active compute units, 16
   masks engine-major as cu_bitmap lays them out, its L2 in KiB and its MALL
   in bytes. *)
external device_info : int -> int * int array * int * int
  = "caml_rig_amd_amdgpu_device_info"

(* [page_fault drm] is the last page fault in [drm]'s address space, which the
   kernel driver keeps from Linux 6.7, or [None]. *)
external page_fault : int -> fault option = "caml_rig_amd_amdgpu_page_fault"

(* The bytes of the last-level cache: the L2 and the MALL (Infinity Cache)
   behind it, from AMDGPU_INFO_DEV_INFO, which states the L2 in KiB and the
   MALL in bytes (amdgpu_kms.c sets them from gc_gl2c_per_gpu and mall_size,
   which kfd_crat.c reports as KiB and divides by 1024). The kernel states
   the L2 from the GC info of the discovery table from version 1.2 on, and 0
   for an older table or kernel, which leaves the sum unknown. *)
let cache_bytes ~l2_kib ~mall =
  if l2_kib > 0 then Some ((l2_kib * 1024) + mall) else None

(* The profiles among the GPU's power levels, which a context of its render
   node reads as AMDGPU_CTX_STABLE_PSTATE_ values (amdgpu_drm.h). Only the
   stubs build one. *)
type profile = private Standard | Min_sclk | Min_mclk | Peak

(* [new_ctx drm] is a new context of [drm], until [free_ctx drm] of its id or
   the process's end. Through the context [id]: [get_pstate drm id] is the
   GPU's profile, or [None] for any other level, auto among them
   (amdgpu_ctx.c, amdgpu_ctx_get_stable_pstate); [set_standard drm id] asks
   for profile_standard, and [set_pstate drm id p] for [p]. *)
external new_ctx : int -> int = "caml_rig_amd_amdgpu_new_ctx"

external get_pstate : int -> int -> profile option
  = "caml_rig_amd_amdgpu_get_pstate"

external set_standard : int -> int -> unit
  = "caml_rig_amd_amdgpu_set_standard"

external set_pstate : int -> int -> profile -> unit
  = "caml_rig_amd_amdgpu_set_pstate"

external free_ctx : int -> int -> unit = "caml_rig_amd_amdgpu_free_ctx"

(* Errors *)

let message = Unix.error_message
let fault step e = raise (Amd.Fault (strf "%s: %s" step (message e)))

(* [check step f] is [f ()], raising [Amd.Fault] if [step] fails. *)
let check step f = try f () with Unix.Unix_error (e, _, _) -> fault step e

(* [quietly f] is [f ()], whose failure leaves nothing to undo. *)
let quietly f = try f () with Unix.Unix_error _ -> ()
let page = 4096
let round_up n a = (n + a - 1) / a * a

(* [opened path what f] is [f] of a descriptor of [path], [what] of the GPU's.
   [f] closes it if it fails: nothing allocates before [f] has it. *)
let opened path what f =
  match open_file path with
  | fd -> f fd
  | exception Unix.Unix_error (EACCES, _, _) ->
      Error
        (strf
           "opening %s: %s; %s needs read and write access, which members of \
            the render group have"
           path (message EACCES) what)
  | exception Unix.Unix_error (e, _, _) ->
      Error (strf "opening %s: %s" path (message e))

(* The process's KFD *)

(* The process's tables are immutable maps, each changed by one store of a map
   made first, so an exception leaves them whole. *)
module Ids = Map.Make (Int)

module Pairs = Map.Make (struct
  type t = int * int

  let compare = compare
end)

(* Host memory mapped for a GPU. A process has one address space per GPU, which
   every device it opens on the GPU shares, and KFD maps a host page in it once:
   a mapping serves every device of the GPU, and ends at the last free of a
   region over it, from any device, stopped or not. *)
type registration = {
  gpu_id : int;
  start : int;
  bytes : int;
  mutable handle : int; (* set as it joins the registry *)
  mutable maps : int;
}

(* What a memory is: the path's own, or another's that it maps. *)
type kind = Own | Borrowed of registration | Peer | View

(* A machine's AMD GPUs in bus order, read once, with the topology node of each
   the kernel driver holds. A GPU the driver did not hold at the last look is
   looked at again at each use: a process may start while a driver-less session
   holds it detached, and open it once the driver holds it again. A node once
   found is kept, as the process's KFD state is tied to it. *)
type machine = {
  root : string;
  gpus : (string * (Topology.node, string) result) array;
  look : Amd.Lock.t;
}

(* What a process keeps, with the locks over it. A forked child makes its own,
   which starts empty ([here]): a thread of its parent may have held a lock, and
   KFD serves a file only to the process that opened it (kfd_chardev.c,
   kfd_ioctl). The parent's address spaces, event page, views and host mappings
   stay in the parent's, which the GPUs the child inherits still name. A
   grandchild that got its dead grandparent's pid, where the process between
   them opened nothing, takes the grandparent's for its own, and KFD refuses its
   requests with EBADF. *)
type process = {
  pid : int;
  opening : Amd.Lock.t;
  mutable state : kfd option; (* once it opened KFD's file, under [opening] *)
  reading : Amd.Lock.t;
  mutable machines : machine list;
      (* the machine as each root shows it, read at the root's first use that
         reads it, under [reading] *)
}

(* The process's KFD state.

   KFD writes a fault of any GPU to every exception event of its kind in the
   process (kfd_events.c, kfd_signal_vm_fault_event and kfd_signal_reset_event),
   so one of each reports all that more would. They last as long as the
   process. *)
and kfd = {
  process : process;
  fd : int;
  memory : int; (* the exception event for memory *)
  hardware : int; (* the exception event for hardware *)
  mutable acquired : gpu Ids.t;
      (* the GPUs whose address space the process acquired, by GPU id: the
         kernel driver lets a process acquire one once *)
  mutable vms : int Ids.t;
      (* the render node through which it acquired each, by GPU id *)
  mutable event_page : mem Amd.memory option;
      (* offered to KFD and never freed *)
  mutable page_held : bool; (* KFD holds the event page *)
  mutable page_taken : bool;
      (* a CREATE_EVENT that offered the page failed where KFD may have taken
         it *)
  views_lock : Amd.Lock.t;
  mutable views : int Pairs.t;
      (* the views of another GPU's memory, by its handle and the viewing GPU's
         id, under [views_lock]: KFD maps a memory once per GPU, so the first
         view maps it and the last view's free unmaps it. A count changes with
         its MAP or UNMAP, so that a free never unmaps a mapping a new view
         counts on *)
  registry_lock : Amd.Lock.t;
  mutable registry : registration list; (* under [registry_lock] *)
}

and gpu = {
  kfd : kfd;
  node : Topology.node;
  root : string; (* its machine's files *)
  bus : string;
  machine : Rig_pci.Machine.t; (* its machine's files, at the path's root *)
  version : int; (* KFD's, major * 1000 + minor *)
  drm : int; (* its render node *)
  mutable hdp : int option; (* the register whose store flushes the HDP *)
  clock_khz : int;
  clock : int; (* its clock's reader, for the process *)
  cus : int array; (* its active compute units, as cu_bitmap lays them out *)
  cache_bytes : int option;
  mutable doorbells : int; (* the page's address, or 0 before it is mapped *)
  mutable events_mapped : bool;
  mutable stable : int;
      (* the context of [drm] that holds the stable power state for the device
         that measures counters, or 0: the kernel driver numbers contexts from 1
         (amdgpu_ctx.c, amdgpu_ctx_alloc). Under the process's [opening] *)
  mutable devices : int;
      (* its devices open or opening in the process, under [opening] *)
  mutable measuring : bool; (* one of them measures counters *)
  faulted : string option Atomic.t;
      (* the first fault the kernel driver reported in the address space *)
  links : int list; (* the topology nodes this GPU has a link to *)
}

and mem = {
  mutable handle : int; (* set before the path gives it, once *)
  bytes : int;
  at : int; (* the process's addresses, unmapped at the free *)
  kind : kind;
  owner : gpu; (* the GPU it was allocated for *)
  vram : bool; (* whether it is the GPU's memory *)
}

let fresh () =
  {
    pid = Unix.getpid ();
    opening = Amd.Lock.create ();
    state = None;
    reading = Amd.Lock.create ();
    machines = [];
  }

let process = Atomic.make (fresh ())

(* What this process keeps. *)
let rec here () =
  let p = Atomic.get process in
  if p.pid = Unix.getpid () then p
  else begin
    ignore (Atomic.compare_and_set process p (fresh ()) : bool);
    here ()
  end

(* The process's first open makes its state from [dev/kfd], and later opens take
   it whatever their [dev]. Under [opening]. *)
let the_kfd process ~dev =
  match process.state with
  | Some k -> Ok k
  | None -> (
      let path = Filename.concat dev "kfd" in
      opened path "the compute interface" @@ fun fd ->
      match
        let memory = kfd_event fd Memory 0 in
        let hardware = kfd_event fd Hardware 0 in
        let k =
          {
            process;
            fd;
            memory;
            hardware;
            acquired = Ids.empty;
            vms = Ids.empty;
            event_page = None;
            page_held = false;
            page_taken = false;
            views_lock = Amd.Lock.create ();
            views = Pairs.empty;
            registry_lock = Amd.Lock.create ();
            registry = [];
          }
        in
        (* The answer is made first: nothing raises once the state is stored. *)
        let ok = Ok k in
        process.state <- Some k;
        ok
      with
      | ok -> ok
      | exception Unix.Unix_error (e, _, _) ->
          close_file fd;
          Error (strf "making KFD's exception events: %s" (message e))
      | exception e ->
          close_file fd;
          reraise e)

(* Memory *)

(* Maps or unmaps [handle] for GPU [gpu]. Raises [Unix.Unix_error], [EIO] if
   KFD did not reach the GPU: an exception made once, so that the raise
   allocates nothing where [free] and [map_host] keep their records whole. *)
let unreached = Unix.Unix_error (EIO, "ioctl", "")

let map_gpu fd handle gpu map =
  if kfd_map_gpu fd handle gpu map <> 1 then raise unreached

(* KFD's refusal [e] of a mapping: ENOMEM, a limit of TTM's or KFD's on the
   memory they map, which returning memory may undo, or for good. *)
let refusal e : _ Rig_edge.mapping =
  if e = Unix.ENOMEM then No_room else Never

(* Counts a view of [handle] for GPU [gpu], mapping it at the first: whether
   the GPU maps it, or KFD's refusal. The counted table is made before the
   MAP, so that nothing allocates between the MAP and its count. *)
let take_view k handle gpu : unit Rig_edge.mapping =
  let key = (handle, gpu) in
  Amd.Lock.protect k.views_lock @@ fun () ->
  let n = Option.value ~default:0 (Pairs.find_opt key k.views) in
  let counted = Pairs.add key (n + 1) k.views in
  match if n = 0 then map_gpu k.fd handle gpu true with
  | () ->
      k.views <- counted;
      Rig_edge.Maps ()
  | exception Unix.Unix_error (e, _, _) -> refusal e

(* Ends a view of [handle] for GPU [gpu], unmapping it at the last. A failed
   UNMAP raises and leaves no count, so that the next view maps again. The
   count goes once the UNMAP was made, failed or not, so that an exception
   before it, such as a signal handler's as the request releases the runtime,
   leaves the count and the mapping in step. *)
let give_view k handle gpu =
  let key = (handle, gpu) in
  Amd.Lock.protect k.views_lock @@ fun () ->
  match Pairs.find key k.views - 1 with
  | 0 -> (
      let removed = Pairs.remove key k.views in
      match map_gpu k.fd handle gpu false with
      | () -> k.views <- removed
      | exception (Unix.Unix_error _ as e) ->
          k.views <- removed;
          raise e)
  | n -> k.views <- Pairs.add key n k.views

(* Gives back the KFD memory [handle] and the [n] addresses at [at] reserved for
   it, allocating nothing before both have gone, then raises the failure of
   [step]. *)
let undo fd handle at n step e =
  (try kfd_free fd handle with Unix.Unix_error _ -> ());
  unmap_mem at n;
  fault step e

(* The GC versions on which [Host_read] memory is [Cached]: KFD's GTT memory
   without COHERENT or UNCACHED, which the GPU reaches snooped through its L2
   (MTYPE NC), since on them the acquire at system scope before a
   submission's first compute part drops its lines. A version enters once
   the lap law (test_amd.ml) passed on it through this path and the launch
   rows showed the gain. GC 12.0.1: the R9700. Elsewhere [Host_read] is
   [System], as [Host].

   [Cached] memory is read-only for the GPU, so that a store of the GPU's
   to launch arguments faults rather than sits in a line of the L2: without
   WRITABLE, KFD clears the write bit of the GPU's page table entries
   (amdgpu_amdkfd_gpuvm.c's get_pte_flags). The host maps it writable
   through the render node, as any other. *)
let caches_reads = [ (12, 0, 1) ]

(* [n] bytes placed at [kind] at addresses reserved in the process, mapped for
   the GPU, and for the host unless they are [Gpu] memory. The answer is made
   before KFD's allocation, so that nothing allocates or polls between it and
   the return, and an exception as it is made gives the addresses back. *)
let alloc fd g (kind : Amd.place) n : mem Amd.memory option =
  if kind = Amd.Bar && g.node.visible = 0 then None
  else
    let n = round_up n page in
    let at = check "reserving GPU addresses" (fun () -> reserve n) in
    let request : memory =
      match kind with
      | Amd.Gpu -> Gpu
      | Bar -> Bar
      | Host -> System
      | Host_read ->
          if List.mem g.node.gpu.gc caches_reads then Cached else System
    in
    let writable = request <> Cached in
    let data, made =
      match
        let host = if kind = Amd.Gpu then None else Some at in
        let vram =
          match kind with Amd.Gpu | Bar -> true | Host | Host_read -> false
        in
        let data = { handle = 0; bytes = n; at; kind = Own; owner = g; vram } in
        (data, Some { Amd.address = at; host; data })
      with
      | made -> made
      | exception e ->
          unmap_mem at n;
          reraise e
    in
    match kfd_alloc fd g.node.gpu_id at n request ~writable with
    | exception Unix.Unix_error (e, _, _) ->
        unmap_mem at n;
        if e = ENOMEM || (e = EINVAL && kind = Amd.Bar) then None
        else fault (strf "allocating %d bytes of GPU memory" n) e
    | handle, offset ->
        (try if kind <> Amd.Gpu then ignore (map_file g.drm at n offset : int)
         with Unix.Unix_error (e, _, _) ->
           undo fd handle at n "mapping GPU memory" e);
        (try map_gpu fd handle g.node.gpu_id true
         with Unix.Unix_error (e, _, _) ->
           undo fd handle at n "mapping memory for the GPU" e);
        data.handle <- handle;
        made

(* The kernel driver lets go of memory before the process unmaps it: unmapping
   host memory the driver still maps makes it evict every queue of the process
   and restore them later, which stalls the next work 5 to 10 ms. *)
let free fd g (m : mem Amd.memory) =
  let p = m.data in
  match p.kind with
  | View -> ()
  | Peer ->
      check "unmapping another GPU's memory" (fun () ->
          give_view g.kfd p.handle g.node.gpu_id)
  | Own ->
      quietly (fun () -> map_gpu fd p.handle g.node.gpu_id false);
      check "freeing GPU memory" (fun () -> kfd_free fd p.handle);
      unmap_mem p.at p.bytes
  | Borrowed e ->
      Amd.Lock.protect g.kfd.registry_lock @@ fun () ->
      if e.maps > 1 then e.maps <- e.maps - 1
      else begin
        (* The last region's free unlists the registration with nothing
           between its store and KFD's free that allocates or polls: KFD
           refuses every later map of a range that overlaps a mapping left
           unlisted. *)
        let rest = List.filter (fun e' -> e' != e) g.kfd.registry in
        e.maps <- 0;
        g.kfd.registry <- rest;
        (match map_gpu fd e.handle e.gpu_id false with
        | () -> ()
        | exception Unix.Unix_error _ -> ());
        match kfd_free fd e.handle with
        | () -> ()
        | exception Unix.Unix_error (err, _, _) ->
            fault "freeing GPU memory" err
      end

(* Pages within a mapping of the GPU share it; pages that only partly overlap
   one KFD refuses. A mapping's region, and a new mapping's registration, are
   made before its count or KFD's mapping, so that nothing allocates or polls
   between those and their record. *)
let map_host fd g a n : mem Amd.memory option Rig_edge.mapping =
  let start = a land lnot (page - 1) in
  let bytes = round_up (a + n - start) page in
  let gpu_id = g.node.gpu_id in
  let inside e =
    e.gpu_id = gpu_id && e.start <= start && start + bytes <= e.start + e.bytes
  in
  let data (e : registration) =
    {
      handle = e.handle;
      bytes;
      at = start;
      kind = Borrowed e;
      owner = g;
      vram = false;
    }
  in
  let region data =
    Rig_edge.Maps (Some { Amd.address = a; host = Some a; data })
  in
  Amd.Lock.protect g.kfd.registry_lock @@ fun () ->
  match List.find_opt inside g.kfd.registry with
  | Some e ->
      let r = region (data e) in
      e.maps <- e.maps + 1;
      r
  | None -> (
      let e = { gpu_id; start; bytes; handle = 0; maps = 1 } in
      let m = data e in
      let listed = e :: g.kfd.registry and r = region m in
      match kfd_alloc fd gpu_id start bytes Userptr ~writable:true with
      | exception Unix.Unix_error (err, _, _) -> refusal err
      | handle, _ -> (
          match map_gpu fd handle gpu_id true with
          | exception Unix.Unix_error (err, _, _) ->
              (match kfd_free fd handle with
              | () -> ()
              | exception Unix.Unix_error _ -> ());
              refusal err
          | () ->
              e.handle <- handle;
              m.handle <- handle;
              g.kfd.registry <- listed;
              r))

(* Memory of another device: of the same GPU, in this address space already; of
   a GPU the topology links this one to, mapped for it. *)
let linked g (n : Topology.node) =
  n.gpu_id = g.node.gpu_id || List.mem n.index g.links

let map_peer g (m : mem Amd.memory) : mem Amd.memory option Rig_edge.mapping =
  let o = m.data.owner in
  if o.node.gpu_id = g.node.gpu_id then
    Maps (Some { m with data = { m.data with kind = View } })
  else if not (linked g o.node) then Never
  else
    (* Made before the view counts, so that nothing allocates after. *)
    let view =
      Rig_edge.Maps (Some { m with data = { m.data with kind = Peer } })
    in
    match take_view g.kfd m.data.handle g.node.gpu_id with
    | Maps () -> view
    | Never -> Never
    | No_room -> No_room

(* Another function's DMA

   KFD exports a buffer object of the process as a dma-buf, KFD 1.12 on
   (kfd_chardev.c, kfd_ioctl_export_dmabuf), with the descriptor flags the
   caller gives. amdgpu decides at each attach whether the importer reaches
   the GPU's memory by peer-to-peer DMA (amdgpu_dma_buf.c,
   amdgpu_dma_buf_attach): it does not where neither an XGMI link nor
   Linux's p2pdma carries the importer's requests to the GPU's BAR, and then
   pins the object into system memory, under the GPU's own work too
   (amdgpu_dma_buf_pin). So GPU memory goes only to a function the bus
   carries, by p2pdma's rule, which Rig_pci.Machine.forwards states; a NIC
   has no XGMI link. The attach's other two refusals cannot arise: rig makes
   no GFX12 object with compressed metadata (AMDGPU_GEM_CREATE_GFX12_DCC),
   and the process's open KFD file keeps the GPU runtime-active. *)

let export_from = 1012

let known g fn =
  match Rig_pci.Machine.functions g.machine with
  | Error why -> Error why
  | Ok ids when List.exists (fun (id : Rig_pci.Machine.id) -> id.bus = fn) ids
    ->
      Ok ()
  | Ok _ -> Error (strf "%S names no PCI function of the machine" fn)

(* Whether the process reads the GPU's whole configuration space, where the
   bridges' ACS controls lie, as Machine.forwards needs to tell a route
   below a common bridge. *)
let reads_acs g =
  match
    In_channel.with_open_bin
      (Filename.concat g.root ("sys/bus/pci/devices/" ^ g.bus ^ "/config"))
      In_channel.input_all
  with
  | c -> String.length c > 64
  | exception Sys_error _ -> false

let unrouted g fn =
  if reads_acs g then
    strf
      "the bus does not carry %s's requests to %s's memory BAR, as Linux's \
       p2pdma decides, and amdgpu would serve them from system memory"
      fn g.bus
  else
    strf
      "this process cannot read the bridges' ACS controls, which needs \
       CAP_SYS_ADMIN, so it cannot tell whether the bus carries %s's \
       requests to %s's memory BAR, which amdgpu would otherwise serve from \
       system memory"
      fn g.bus

let dma fd g (m : mem Amd.memory) ~fn =
  let p = m.data in
  if p.kind <> Own then
    invalid_arg "Rig_amd_amdgpu.dma: memory alloc did not give";
  let* () = known g fn in
  if g.version < export_from then
    Error "KFD exports no dma-buf before its version 1.12, in Linux 6.4"
  else if
    p.vram
    && not (Rig_pci.Machine.forwards g.machine ~provider:g.bus ~client:fn)
  then Error (unrouted g fn)
  else
    match kfd_export fd p.handle with
    | dmabuf -> Ok (Rig_edge.Dmabuf { fd = dmabuf; offset = m.address - p.at })
    | exception Unix.Unix_error (e, _, _) ->
        Error (strf "exporting GPU memory as a dma-buf: %s" (message e))

(* The GPU's memory

   The budget is the topology's heaps of the GPU's own memory, which amdgpu
   sizes as its VRAM (amdgpu_amdkfd.c, amdgpu_amdkfd_get_local_mem_info). KFD
   reports the bytes of that memory it would still give a process from its
   version 1.9, in Linux 6.0 (kfd_ioctl.h, "1.9 - Add available memory
   ioctl"): the VRAM less what every process's KFD allocations hold, the
   pinned memory and a reserve for page tables and RAS
   (amdgpu_amdkfd_gpuvm.c, __get_available_memory), rounded down to 2 MiB on
   a discrete GPU and to a page on an APU that prefers GTT memory
   (kfd_chardev.c, kfd_ioctl_get_available_memory). On a discrete GPU it
   counts each allocation in whole 2 MiB (vram_used_aligned), where KFD
   admits a request against the allocations' bytes (vram_used,
   amdgpu_amdkfd_reserve_mem_limit), so it may be lower than the room KFD
   admits a request in. It leaves out the memory that other processes'
   graphics hold unpinned. Below 1.9 the path reports none. *)

let available_from = 1009
let reports_free version = version >= available_from

let free_memory fd g =
  check "reading the GPU's free memory" (fun () ->
      kfd_available fd g.node.gpu_id)

(* Opening a GPU *)

(* The page of registers the kernel driver remaps for the process, whose first
   word flushes the host data path, or [None] if it refuses it. *)
let remap_hdp fd gpu_id =
  match reserve page with
  | exception Unix.Unix_error _ -> None
  | at -> (
      match
        let mapped = Some at in
        let handle, offset = kfd_alloc fd gpu_id at page Mmio ~writable:true in
        (try ignore (map_file fd at page offset : int)
         with Unix.Unix_error _ as e ->
           quietly (fun () -> kfd_free fd handle);
           raise e);
        mapped
      with
      | mapped -> mapped
      | exception e -> (
          unmap_mem at page;
          match e with Unix.Unix_error _ -> None | e -> reraise e))

(* KFD 1.14 asks a process to enable its runtime before using queues, and
   refuses a second enable as busy. *)
let runtime_from = 1014

let runtime_enable fd =
  try kfd_runtime_enable fd with Unix.Unix_error (EBUSY, _, _) -> ()

let machine_at root =
  let node bus = (bus, Topology.node root bus) in
  let* buses = Topology.gpus root in
  Ok
    {
      root;
      gpus = Array.of_list (List.map node buses);
      look = Amd.Lock.create ();
    }

let nodes m =
  Amd.Lock.protect m.look @@ fun () ->
  Array.iteri
    (fun i (bus, node) ->
      if Result.is_error node then m.gpus.(i) <- (bus, Topology.node m.root bus))
    m.gpus;
  Array.copy m.gpus

let gpus_of m =
  Amd.Lock.guarded "Rig_amd_amdgpu.gpus_of" @@ fun () ->
  Array.to_list
    (Array.map
       (fun (bus, node) ->
         (bus, Result.map (fun (n : Topology.node) -> n.gpu) node))
       (nodes m))

(* The machine as [root] shows it. A read that fails is not kept, so the next
   use reads again. *)
let topology root =
  let* m =
    let p = here () in
    Amd.Lock.protect p.reading @@ fun () ->
    match List.find_opt (fun (m : machine) -> m.root = root) p.machines with
    | Some m -> Ok m
    | None ->
        let* m = machine_at root in
        p.machines <- m :: p.machines;
        Ok m
  in
  Ok (nodes m)

(* The GPU [node] at [bus] in [kfd]'s process. [gpus] is the machine's topology,
   as [topology] gave it.

   KFD answers a second acquire of a GPU's address space through the same render
   node file with 0 and through another with EBUSY (kfd_chardev.c,
   kfd_ioctl_acquire_vm: [pdd->drm_file == drm_file ? 0 : -EBUSY]), so the file
   stays open for the process once ACQUIRE_VM answered, and an open after one
   that failed past it takes the file and makes no second ACQUIRE_VM.

   Every close of a copy of that file, such as a child's at exec or exit, runs
   the render node's flush (amdgpu_drv.c, amdgpu_flush), whose
   amdgpu_vm_wait_idle waits on the fences of the VM root, KFD's eviction fence
   among them (amdgpu_amdkfd_gpuvm.c, init_kfd_vm). The wait enables that
   fence's signaling, which evicts the process's queues and restores them after
   PROCESS_RESTORE_TIME_MS, 100 ms (kfd_process.c, evict_process_worker).
   Mainline 1f02f2044bda ("drm/amdgpu: Avoid extra evict-restore process") makes
   the flush wait on the VM's scheduler entities instead; 6.12.y reverted it. *)
let acquire kfd ~root ~gpus ~bus (node : Topology.node) =
  let fd = kfd.fd in
  match Ids.find_opt node.gpu_id kfd.acquired with
  | Some g -> Ok g
  | None ->
      let failed step e = Error (strf "%s: %s" step (message e)) in
      let acquiring = "acquiring the GPU's address space" in
      let* drm =
        match Ids.find_opt node.gpu_id kfd.vms with
        | Some drm -> Ok drm
        | None -> (
            let path =
              Filename.concat root (strf "dev/dri/renderD%d" node.render)
            in
            opened path "the GPU's render node" @@ fun drm ->
            match
              (* Made before the request, so that nothing allocates between
                 KFD's answer and its record. *)
              let table = Ids.add node.gpu_id drm kfd.vms and ok = Ok drm in
              kfd_acquire_vm fd drm node.gpu_id;
              kfd.vms <- table;
              ok
            with
            | ok -> ok
            | exception Unix.Unix_error (e, _, _) ->
                close_file drm;
                failed acquiring e
            | exception e ->
                close_file drm;
                reraise e)
      in
      let ok step f =
        match f () with
        | v -> Ok v
        | exception Unix.Unix_error (e, _, _) -> failed step e
      in
      let* version = ok "reading KFD's version" (fun () -> kfd_version fd) in
      let* () =
        if version < runtime_from then Ok ()
        else ok acquiring (fun () -> runtime_enable fd)
      in
      let* clock_khz, cus, l2_kib, mall =
        ok "reading the GPU's facts" (fun () -> device_info drm)
      in
      let links =
        Array.to_list gpus
        |> List.filter_map (function
          | _, Ok (n : Topology.node)
            when Topology.linked root node.index n.index ->
              Some n.index
          | _ -> None)
      in
      let machine =
        if root = "/" then Rig_pci.Machine.this else Rig_pci.Machine.at root
      in
      let g =
        {
          kfd;
          node;
          root;
          bus;
          machine;
          version;
          drm;
          hdp = None;
          clock = clock fd node.gpu_id;
          clock_khz;
          cus;
          cache_bytes = cache_bytes ~l2_kib ~mall;
          doorbells = 0;
          events_mapped = false;
          stable = 0;
          devices = 0;
          measuring = false;
          faulted = Atomic.make None;
          links;
        }
      in
      let ok = Ok g and table = Ids.add node.gpu_id g kfd.acquired in
      g.hdp <- remap_hdp fd node.gpu_id;
      kfd.acquired <- table;
      ok

(* Events. On an interrupt from the GPU, the kernel driver sets a signal event
   only if the event's slot of the event page holds a value other than all ones,
   and puts all ones back. The host arms the slot, a signal event's id, when the
   event is made and after each wait, before the caller reads the timeline word
   again: an interrupt then finds the slot armed, or comes between a wait and
   its arm, before a read that sees the word the work wrote. *)

let event_page_bytes = 0x8000

let arm k id =
  match k.event_page with
  | Some m -> store64 (m.address + (8 * id)) id
  | None -> ()

(* The process's event page, made with a signal event of its own, which no
   device uses, so that device events have ids above 0, and mapped for [g]. The
   page is recorded before KFD is offered it, and offered again after an offer
   that failed. A refusal of the page after an offer that may have left it to
   KFD ([page_taken]) is KFD holding it, so the event is then made on the page
   KFD holds.

   KFD takes the event page before it makes the event (kfd_chardev.c,
   kfd_ioctl_create_event: kfd_kmap_event_page, then kfd_event_create), refusing
   the page with EINVAL while it holds one (EBUSY in kfd_event_page_set before
   Linux 6.0). Its other refusals of the page, EINVAL for an unknown GPU or
   handle, come before the take and would answer the first offer so too.

   One case is misread, and accepted as is: a first offer that KFD refused
   before the take with another errno, such as ENOMEM where it maps the page for
   the kernel, then a retry refused with EINVAL or EBUSY for a reason other than
   a held page. The events are then made on a page KFD makes itself, whose slots
   the host never arms, and the GPU's sleeps may wait out their bound. *)
let page_for fd g =
  let k = g.kfd in
  if Option.is_none k.event_page then
    k.event_page <- alloc fd g Amd.Host event_page_bytes;
  let { handle; owner; _ } =
    match k.event_page with
    | Some m -> m.data
    | None -> raise (Amd.Fault "no memory for the event page")
  in
  (if not k.page_held then
     let taken = k.page_taken in
     match kfd_event fd Signal handle with
     | (_ : int) -> k.page_held <- true
     | exception Unix.Unix_error ((EINVAL | EBUSY), _, _) when taken -> (
         match kfd_event fd Signal 0 with
         | (_ : int) -> k.page_held <- true
         | exception Unix.Unix_error (e, _, _) ->
             fault "making the event page" e)
     | exception Unix.Unix_error (e, _, _) ->
         if e <> EINVAL && e <> EBUSY then k.page_taken <- true;
         fault "making the event page" e);
  if owner != g && not g.events_mapped then
    check "mapping the event page" (fun () ->
        map_gpu fd handle g.node.gpu_id true);
  g.events_mapped <- true

(* A device *)

(* A queue: KFD's id, [-1] before KFD makes it, its doorbell's host address once
   mapped, [0] before, and its memory. Each is made before the first request to
   KFD and takes the answers by plain stores, so that no allocation or poll
   comes between a request and its record. *)
type made = {
  mutable id : int;
  mutable bell : int;
  mutable eop : mem Amd.memory option; (* its end-of-pipe buffer *)
  mutable save : mem Amd.memory option; (* its context save area *)
}

type device = {
  fd : int;
  gpu : gpu;
  mutable event : int;
      (* its signal event, which its releases' interrupts fire, or 0 before it
         is made *)
  age : int Atomic.t;
      (* the newest age of the event a wait gave back: [interrupts] *)
  mutable counted : bool;
      (* [admit] counted it, and [leave] has not uncounted it *)
  mutable queues : made list;
  measures : bool; (* it measures counters, holding the stable power state *)
}

(* [d]'s hold of the stable power state ended, under [opening]. Only the
   device that measures holds it, and no other device of the GPU is open
   meanwhile ([admit]). Its end frees the context that holds the state, which
   sets the level back to auto at once (the stable power state); the render
   node stays open for the process, and KFD closes it only as it releases the
   process, some time after the process ends. A free the kernel driver
   refuses leaves the state held until then. *)
let let_go d =
  let g = d.gpu in
  let ctx = g.stable in
  if d.measures && ctx <> 0 then begin
    g.stable <- 0;
    try free_ctx g.drm ctx with Unix.Unix_error _ -> ()
  end

(* Counts [d], or is why its GPU may not open it: no other device of a GPU is
   open while one that measures is. Under [opening]. *)
let admit d =
  let g = d.gpu in
  if g.measuring then
    Error "a device of the GPU that measures counters is open in the process"
  else if d.measures && g.devices > 0 then
    Error "measuring: another device of the GPU is open in the process"
  else begin
    g.devices <- g.devices + 1;
    g.measuring <- d.measures;
    d.counted <- true;
    Ok ()
  end

(* Makes [d]'s event, recorded by a plain store as KFD answers. *)
let make_event d =
  page_for d.fd d.gpu;
  match kfd_event d.fd Signal 0 with
  | id ->
      d.event <- id;
      arm d.gpu.kfd id
  | exception Unix.Unix_error (e, _, _) -> fault "making a KFD event" e

(* [leave d ()] uncounts [d], if [admit] counted it, and destroys its event,
   once: event ids are the process's, so one destroyed twice may already name
   another device's event, which the second destroy would take from it. Made
   before what may fail, [leave d] then uncounts with nothing that allocates, so
   no exception of its own keeps the count. *)
let leave d =
  let uncount () =
    d.counted
    && begin
      d.counted <- false;
      d.gpu.devices <- d.gpu.devices - 1;
      if d.measures then d.gpu.measuring <- false;
      let_go d;
      true
    end
  in
  fun () ->
    if Amd.Lock.protect d.gpu.kfd.process.opening uncount && d.event <> 0 then
      quietly (fun () -> kfd_destroy_event d.fd d.event)

let eop_bytes = 0x1000

(* The waves the context save area holds, as the kernel driver counts them
   (kfd_queue.c, kfd_queue_ctx_save_restore_size): 32 per compute unit from GFX
   10.1, before it 40 per compute unit up to 512 per shader engine. *)
let waves (n : Topology.node) =
  let g = n.gpu in
  if compare g.target (10, 1, 0) < 0 then
    Int.min (g.compute_units * 40) (g.shader_engines * g.xccs * 512)
  else g.compute_units * 32

(* A compute queue's context save area: each die's, and the debugger's 32 bytes
   per wave after it. *)
let save_bytes (n : Topology.node) =
  let debug = round_up (waves n * 32) 64 in
  round_up ((n.cwsr + debug) * n.gpu.xccs) page

(* The doorbell at [off] in the process's doorbell page of the GPU, which KFD
   maps from the page's own offset. *)
let doorbell d off =
  let g = d.gpu in
  let base = Int64.logand off (Int64.lognot 0x1fffL) in
  if g.doorbells = 0 then
    g.doorbells <-
      check "mapping the doorbell page" (fun () -> map_file d.fd 0 0x2000 base);
  g.doorbells + Int64.to_int (Int64.sub off base)

(* Gives back the memory of [q], which KFD does not hold, each by [free]. *)
let free_queue free q =
  Option.iter free q.eop;
  Option.iter free q.save

let queue d kind ~ring ~bytes ~read ~write =
  let compute = kind <> `Sdma in
  let node = d.gpu.node in
  let q = { id = -1; bell = 0; eop = None; save = None } in
  let give_back () = if q.id < 0 then free_queue (free d.fd d.gpu) q in
  let address = function Some (m : _ Amd.memory) -> m.address | None -> 0 in
  let held what m =
    if compute && Option.is_none m then
      Error (Amd.Lacking (strf "no GPU memory for a queue's %s" what))
    else Ok ()
  in
  match
    if compute then q.eop <- alloc d.fd d.gpu Amd.Gpu eop_bytes;
    let* () = held "end-of-pipe buffer" q.eop in
    if compute then q.save <- alloc d.fd d.gpu Amd.Gpu (save_bytes node);
    let* () = held "context save area" q.save in
    let kind : queue =
      match kind with `Pm4 -> Pm4 | `Aql -> Aql | `Sdma -> Sdma
    in
    let listed = q :: d.queues in
    match
      kfd_queue d.fd kind node.gpu_id ring bytes (address q.eop)
        (if compute then eop_bytes else 0)
        (address q.save)
        (if compute then node.cwsr else 0)
        (if compute then node.ctl_stack else 0)
        write read
    with
    | exception Unix.Unix_error (e, _, _) ->
        let why = strf "making a KFD queue: %s" (message e) in
        Error (if e = ENOMEM then Amd.Lacking why else Amd.Refused why)
    | id, doorbell_offset ->
        (* Listed before its doorbell is mapped, so that stop destroys it. *)
        q.id <- id;
        d.queues <- listed;
        q.bell <-
          Amd.Lock.protect d.gpu.kfd.process.opening (fun () ->
              doorbell d doorbell_offset);
        Ok q.bell
  with
  | Ok _ as r -> r
  | Error _ as r ->
      give_back ();
      r
  | exception e ->
      give_back ();
      reraise e

(* Destroys the queue whose doorbell is at [bell] and gives back its memory.
   The queue leaves the list with nothing between KFD's destroy and the store
   that allocates or polls: a destroyed id left listed would be destroyed
   again at stop, where KFD may have given it to another device's queue. *)
let retire d bell =
  match List.find_opt (fun q -> q.bell = bell) d.queues with
  | None -> invalid_arg "Rig_amd_amdgpu: no queue has that doorbell"
  | Some q ->
      let rest = List.filter (fun q' -> q' != q) d.queues in
      (match kfd_destroy_queue d.fd q.id with
      | () -> ()
      | exception Unix.Unix_error (e, _, _) ->
          fault "destroying a KFD queue" e);
      d.queues <- rest;
      free_queue (free d.fd d.gpu) q

(* KFD takes a ring's size, a power of two, as 32 bits (kfd_ioctl.h, ring_size
   of kfd_ioctl_create_queue_args). *)
let most_ring _ = 1 lsl 31

(* Records in [g] the fault that ended its work, if the kernel driver reported
   one. rig refuses the GPU for the rest of the process then, since by default
   (amdgpu's no_queue_eviction_on_vm_fault=0) the kernel driver schedules none
   of the process's queues on it again, those made after the fault too. The GPU
   keeps the first fault for every later sleep and open.

   A hardware exception ends the work of every GPU, whichever it names: a reset
   of one suspends the process's queues on all and resumes none (kfd_device.c,
   kgd2kfd_suspend and kgd2kfd_post_reset). From Linux 6.12 KFD may reset a
   GPU's hung queues alone and reports it as the same event, so a GPU that could
   still run is lost with it.

   A page fault ends the work of its GPU alone. An exception event holds the
   process's last fault, whichever GPU's, and stays set: KFD resets one only as
   a wait takes it, and then loses a fault that comes as the wait ends
   (kfd_events.c, set_event and free_waiters). So no sleep waits on it. Where it
   names another GPU, that fault may have replaced [g]'s, which [g]'s own render
   node still holds: the kernel driver records a page fault there before KFD
   sees its interrupt (amdgpu_irq.c, amdgpu_irq_dispatch). *)
let read_fault g =
  let { fd; memory; hardware; _ } = g.kfd in
  let ends_work = function
    | Memory_fault { gpu; _ } -> gpu = g.node.gpu_id
    | Hardware_exception _ | Page_fault _ -> true
  in
  match kfd_faults fd memory hardware with
  | [] -> ()
  | faults ->
      let found =
        match List.find_opt ends_work faults with
        | Some _ as f -> f
        | None -> page_fault g.drm
      in
      let record f =
        ignore (Atomic.compare_and_set g.faulted None (Some (fault_message f)))
      in
      Option.iter record found

let raise_fault g =
  match Atomic.get g.faulted with
  | Some why -> raise (Amd.Fault why)
  | None -> ()

(* The signal event resets as a wait takes it, and an interrupt latches it only
   while no wait is in the kernel's queue: a sleep that looked at the word
   while another waits would miss it. KFD counts the event's signals, from 1 at
   its creation (kfd_events.c, event_age), and a wait given the age a sleep
   read before the word returns at once if the event fired since. The newest
   age is stored once the slot is armed again, so that a sleep that reads it
   reads the word after the arm: an interrupt the unarmed slot dropped came
   after its release wrote the word. A KFD before ioctl 1.14 ignores the age
   and gives none back, so there a sleep between its look and the kernel's
   wait may still wait out [ms] ([event_age]). *)
let first_age = 1

let rec newer a v =
  let o = Atomic.get a in
  if v > o && not (Atomic.compare_and_set a o v) then newer a v

(* A sleep looks for a fault whenever its wait ends, since an interrupt says
   nothing of one: KFD may fire this event for the work of the process's other
   GPUs (kfd_events.c, kfd_signal_event_interrupt, which searches every slot
   when the event an interrupt names is unarmed). *)
let sleep d ~ms ~after =
  let g = d.gpu in
  raise_fault g;
  let age =
    match kfd_nap d.fd d.event ms after with
    | age -> age
    | exception Unix.Unix_error (e, _, _) ->
        arm d.gpu.kfd d.event;
        fault "waiting for a KFD event" e
    | exception e ->
        (* A signal's handler raised as the wait ended, after the wait took
           the event: the slot is armed again for the next sleep. *)
        arm d.gpu.kfd d.event;
        reraise e
  in
  arm d.gpu.kfd d.event;
  newer d.age age;
  check "reading KFD's exception events" (fun () -> read_fault g);
  raise_fault g

(* The stable power state

   A context that asks for a level holds it, and records the level it found
   as a profile, or as NONE for any other level (amdgpu_ctx.c,
   amdgpu_ctx_get_stable_pstate). Its free asks for that record again, NONE
   being auto, so the GPU comes back from manual, low, high or
   perf_determinism at auto. The kernel driver answers EBUSY while another
   context holds the level, and asking for the level already set changes
   nothing and holds nothing (amdgpu_ctx.c, __amdgpu_ctx_set_stable_pstate).
   A write to power_dpm_force_performance_level leaves its level held by no
   context (amdgpu_pm.c, amdgpu_set_power_dpm_force_performance_level).

   So the path asks for profile_standard only from a level outside the
   profiles. At a profile_standard no context holds, the ask would succeed
   and hold nothing: another process could change the level or count beside
   this one, and a runtime resume of the GPU keeps the level but restores
   only the perfmon clock behind it (amdgpu_drv.c,
   amdgpu_restore_umd_profile_pstate_after_runpm). At another profile, the
   ask would change a level the file set. From a profile, the path asks for
   that same profile, which changes nothing, to learn whether a context
   holds it, and refuses either way. A write to the file between the read
   and the ask still passes as held.

   A process that ends holding the state holds it until KFD releases the
   process, which closes the render node from a work queue (kfd_process.c,
   kfd_process_wq_release), shortly after the end. Before Linux
   1b5e413713c0 ("drm/amdgpu: Fix context pstate override handling"), a
   context that ends after the level changed forces the level saved when it
   was made, takes ownership if that is a profile, and is freed, so the state
   stays held until a write to the file. *)

let held =
  "another process holds the GPU's stable power state, or one that exited \
   holds it still: the kernel driver releases it shortly after the exit, or, \
   before its fix, keeps it until auto is written to the GPU's \
   power_dpm_force_performance_level, as root"

let refused e =
  strf "the amdgpu driver refused the GPU's stable power state: %s" (message e)

(* The profile's name, as power_dpm_force_performance_level shows it
   (amdgpu_pm.c, amdgpu_get_power_dpm_force_performance_level). *)
let profile_name = function
  | Standard -> "profile_standard"
  | Min_sclk -> "profile_min_sclk"
  | Min_mclk -> "profile_min_mclk"
  | Peak -> "profile_peak"

let unheld p =
  strf
    "the GPU's power level is %s and no process holds it, as a write to the \
     GPU's power_dpm_force_performance_level leaves it: writing auto to that \
     file, as root, lets a process hold the stable power state"
    (profile_name p)

(* [asked f] is the answer to the ask [f ()]. *)
let asked f =
  match f () with
  | () -> Ok ()
  | exception Unix.Unix_error (EBUSY, _, _) -> Error held
  | exception Unix.Unix_error (e, _, _) -> Error (refused e)

(* [take drm ctx] makes [ctx] hold the stable power state. *)
let take drm ctx =
  match get_pstate drm ctx with
  | exception Unix.Unix_error (e, _, _) -> Error (refused e)
  | None -> asked (fun () -> set_standard drm ctx)
  | Some p ->
      let* () = asked (fun () -> set_pstate drm ctx p) in
      Error (unheld p)

(* [stable_power g ()] holds the state for the device of [g] that measures. Only
   its open calls it, while no other device of the GPU is open in the process
   ([admit]), so no context of the process holds the state yet. The context is
   freed as the device leaves ([let_go]), after a refusal too. A level the ask
   set, as the level changed between the read and the ask, is then undone as far
   as the context recorded the level it found. *)
let stable_power g () =
  Amd.Lock.protect g.kfd.process.opening @@ fun () ->
  match g.stable <- new_ctx g.drm with
  | exception Unix.Unix_error (e, _, _) -> Error (refused e)
  | () -> take g.drm g.stable

(* Each queue destroyed, and the memory of those destroyed given back. A queue
   the kernel driver kept may still run and raise the device's interrupt, so its
   memory and the event stay. An exception that ends the stop leaves the device
   counted, as a queue may then still run. The kernel driver keeps nothing of a
   fault for later opens. *)
let stop d ~fault:_ =
  let gone, kept =
    List.partition
      (fun q ->
        match kfd_destroy_queue d.fd q.id with
        | () -> true
        | exception Unix.Unix_error _ -> false)
      d.queues
  in
  let give_back m = try free d.fd d.gpu m with Amd.Fault _ -> () in
  List.iter (free_queue give_back) gone;
  d.queues <- kept;
  if kept <> [] then `Unknown
  else begin
    leave d ();
    `Stopped
  end

(* The work-group processors that run work in each shader array, engines
   numbered across dies: on GFX10 on, the pairs of compute units both active; on
   GFX9, the compute units. [cus] is the render node's bitmap, which holds the
   first die's alone: AMDGPU_INFO_DEV_INFO copies [cu_info.bitmap[0]] of the
   kernel's per-die bitmaps (amdgpu_kms.c), and neither KFD's topology nor its
   debugger snapshot holds another. A later die's arrays therefore have every
   processor of their [per_array] compute units set; a counter of one that runs
   no work stays 0. *)
let wgps_of (gpu : Rig_amd_abi.Gpu.t) ~arrays ~per_array cus =
  let gfx9 = match gpu.target with 9, _, _ -> true | _ -> false in
  let pairs c =
    let m = ref 0 in
    for w = 0 to 15 do
      if (c lsr (2 * w)) land 3 = 3 then m := !m lor (1 lsl w)
    done;
    !m
  in
  let units = if gfx9 then per_array else per_array / 2 in
  let all = (1 lsl units) - 1 in
  let engines = gpu.shader_engines in
  Array.init (engines * gpu.xccs) (fun e ->
      Array.init arrays (fun a ->
          if e >= engines then all
          else
            let c = cus.((4 * (e mod 4)) + a + (e / 4 * arrays)) in
            if gfx9 then c else pairs c))

let key : mem Type.Id.t = Type.Id.make ()

let path d ~gpus ~index : mem Amd.path =
  let g = d.gpu and fd = d.fd in
  {
    key;
    index;
    gpu = g.node.gpu;
    waves = g.node.waves_per_cu;
    lds = g.node.lds;
    clock_hz = g.clock_khz * 1000;
    clock = Source g.clock;
    mec = g.node.mec;
    wgps =
      wgps_of g.node.gpu ~arrays:g.node.arrays ~per_array:g.node.cu_per_array
        g.cus;
    budget = g.node.budget;
    available =
      (if reports_free g.version then Some (fun () -> free_memory fd g)
       else None);
    (* [alloc] asks KFD for whole pages, which its buffer objects hold. *)
    granules = [ (0, page) ];
    cache_bytes = g.cache_bytes;
    alloc = alloc fd g;
    map_host = Some (map_host fd g);
    reaches =
      (let reached =
         Array.mapi
           (fun j (_, n) ->
             j = index || match n with Ok n -> linked g n | Error _ -> false)
           gpus
       in
       fun j -> j >= 0 && j < Array.length reached && reached.(j));
    map_peer = map_peer g;
    free = free fd g;
    bus = Some g.bus;
    dma = dma fd g;
    queue = queue d;
    retire = retire d;
    most_ring;
    hdp = g.hdp;
    (* KFD makes host-visible memory only where the BAR covers the GPU's
       memory, which it then states as one public heap (kfd_crat.c,
       kfd_dev_is_large_bar), and the kernel maps it write-combined, cached
       only where the GPU's memory is coherent with the processor's
       (amdgpu_vram_mgr.c). *)
    combines = g.node.visible > 0;
    interrupt = d.event;
    (* The kernel driver bounds no work on a user queue: it resets a queue
       only when the queue fails to stop, and a running kernel stops by
       saving its waves. *)
    hang_ms = None;
    interrupts = (fun () -> Atomic.get d.age);
    sleep = sleep d;
    stable_power = stable_power g;
    stop = stop d;
    (* The path does not tell whether a stop that raised left a queue
       writing memory. *)
    halted = (fun () -> false);
  }

(* Numbering *)

let buses_under ~root = Topology.gpus root
let buses () = buses_under ~root:"/"
let save_area_at root bus = Result.map save_bytes (Topology.node root bus)

let memory_at root bus =
  Result.map (fun (n : Topology.node) -> n.budget) (Topology.node root bus)

let count_under ~root = Result.map List.length (buses_under ~root)
let count () = count_under ~root:"/"

let device_name i =
  if i < 0 then invalid_argf "Rig_amd_amdgpu.gpu: GPU %d is negative" i;
  if i = 0 then "AMD" else strf "AMD:%d" i

let open_ ?measure ~root ~word i =
  Amd.Lock.guarded "Rig_amd_amdgpu.gpu" @@ fun () ->
  let* gpus =
    Result.map_error
      (fun why -> "reading the machine's GPUs: " ^ why)
      (topology root)
  in
  if i >= Array.length gpus then
    Error (strf "no GPU %d; the machine has %d AMD GPUs" i (Array.length gpus))
  else
    let* node = snd gpus.(i) in
    let process = here () in
    let* g =
      Amd.Lock.protect process.opening @@ fun () ->
      let* kfd = the_kfd process ~dev:(Filename.concat root "dev") in
      acquire kfd ~root ~gpus ~bus:(fst gpus.(i)) node
    in
    let d =
      {
        fd = g.kfd.fd;
        gpu = g;
        event = 0;
        age = Atomic.make first_age;
        counted = false;
        queues = [];
        measures = Option.is_some measure;
      }
    in
    let enter () =
      Amd.Lock.protect process.opening @@ fun () ->
      check "reading KFD's exception events" (fun () -> read_fault g);
      match Atomic.get g.faulted with
      | Some why ->
          Error
            (strf "GPU %d faulted in this process (%s); a new process opens it"
               i why)
      | None ->
          let* () = admit d in
          make_event d;
          Ok ()
    in
    let leave = leave d in
    (* The event stays while a queue the path could not stop may still raise the
       interrupt. *)
    let give_back () = if d.queues = [] then leave () in
    (* No [~trace] (the .mli's Tracing): after a fault KFD runs none of the
       process's queues again (kfd_int_process_v11.c, kfd_dqm_evict_pasid),
       the kernel never turns a thread trace off, and an eviction may move the
       trace's buffers and page directory while it writes (kfd_process.c,
       signal_eviction_fence; amdgpu_amdkfd_gpuvm.c). *)
    match
      let* () = enter () in
      Amd.make ?measure ~word (path d ~gpus ~index:i)
    with
    | Ok _ as r -> r
    | Error _ as e ->
        give_back ();
        e
    | exception Amd.Fault why ->
        give_back ();
        Error why
    | exception e ->
        give_back ();
        reraise e

(* Packed once: Rig_amd has items the signature lacks, so each pack copies
   it. *)
let driver = (module Rig_amd : Rig_edge.Driver with type t = Rig_amd.t)

let gpu_under ?measure ~root i : Rig_amd.t Rig_edge.opener =
  {
    name =
      (match measure with
      | None -> device_name i
      | Some m ->
          (* The request is in the name: [Rig.open_] answers the open device
             of a name without [make], so another request must name
             another device, which [admit] then refuses. *)
          let first = [ "SQ_WAVES"; "SQ_WAVES_SAVED" ] in
          let rest =
            List.filter (fun n -> not (List.mem n first)) m.Amd.counters
          in
          strf "%s measuring %s" (device_name i)
            (String.concat "," (first @ rest)));
    driver;
    make = (fun ~word -> open_ ?measure ~root ~word i);
  }

let gpu ?measure i = gpu_under ?measure ~root:"/" i

(* KFD keeps the age of signal events from ioctl 1.14 (kfd_ioctl.h, "Update
   kfd_event_data"). *)
let age_from = 1014

let event_age () =
  Amd.Lock.guarded "Rig_amd_amdgpu.event_age" @@ fun () ->
  let p = here () in
  Amd.Lock.protect p.opening @@ fun () ->
  match the_kfd p ~dev:"/dev" with
  | Error _ -> false
  | Ok { fd; _ } -> (
      match kfd_version fd with
      | v -> v >= age_from
      | exception Unix.Unix_error _ -> false)

let page_fault i =
  Amd.Lock.guarded "Rig_amd_amdgpu.page_fault" @@ fun () ->
  let* gpus = topology "/" in
  let* node = snd gpus.(i) in
  let acquired k = Ids.find_opt node.gpu_id k.acquired in
  match Option.bind (here ()).state acquired with
  | None -> Error "the process has not opened the GPU"
  | Some g -> Ok (Option.map fault_message (page_fault g.drm))
