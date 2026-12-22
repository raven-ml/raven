(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let ( let* ) = Result.bind

(* Sources: the Linux kernel's amdgpu driver for the PM4 and SDMA packet
   headers (nvd.h, soc15d.h, sdma_v*_0_pkt_open.h), its fences (gfx_v12_0.c,
   sdma_v7_0.c) and its flush of the host data path
   (amdgpu_hdp_generic_flush); ROCm's runtime for the AQL queue's descriptor
   (amd_queue.h) and its creation (amd_aql_queue.cpp). *)

module Abi = Rig_amd_abi
module Packet = Abi.Packet
module Aql = Abi.Aql
module Pm4 = Abi.Pm4
module Sdma = Abi.Sdma

exception Fault of string

external reraise : exn -> 'a = "%reraise"

(* Locks

   Each lock counts among the locks its thread holds (rig_hold in rig_edge.h),
   from before its take to after its give: a call of rig's or of this driver's
   from a signal handler, finaliser or Gc.Memprof callback inside it is refused
   as it starts, and never waits for the lock its own thread holds. Locks nest
   in this order: an image's, which [entry] holds while it grows the scratch; a
   device's growth lock, which [grow] holds; a device's guard; on the PCI path,
   rig.pci's driver lock and a hold's ([Rig_pci.Driver]), which an open, a
   reset and a stop hold; a path's; then rig.pci's memory locks. A device's
   HDP lock holds no other.

   An image's lock is held while the scratch grows, a device's guard while
   its scratch changes, and the PCI path's lock across register
   sequences that wait for the GPU to answer: each must see its state whole,
   and a sequence left half done leaves the GPU in an unknown state. A call
   of rig's from a callback during one raises. *)

module Lock = struct
  type t = Mutex.t

  let create = Mutex.create

  (* [take m] takes [m], counted from before the take, so that a signal handler
     that runs inside a contended take sees it held. An exception that ends the
     take gives the count back first, having taken nothing: one a handler
     raised, or the error-checking [Mutex]'s [Sys_error] for a take by the
     thread that holds [m], which only a call that skipped its check makes and
     which raises [Invalid_argument]. *)
  let take m =
    Rig_edge_primitive.hold ();
    match Mutex.lock m with
    | () -> ()
    | exception e -> (
        Rig_edge_primitive.unhold ();
        match e with
        | Sys_error why when String.starts_with ~prefix:"Mutex.lock:" why ->
            invalid_arg
              "Rig_amd: a lock taken again by the thread that holds it, from a \
               signal handler, finaliser or Gc.Memprof callback"
        | e -> reraise e)

  (* Gives [m] back, then its count, with nothing between that allocates or
     polls. *)
  let give m =
    Mutex.unlock m;
    Rig_edge_primitive.unhold ()

  (* [protect m f] is [f ()] holding [m], taken as the last step before the
     handler and given back as the first step of both exits, where native code
     neither allocates nor polls, so an exception anywhere in [f], an
     asynchronous one too, leaves [m] free and the count right. Bytecode polls
     as the take ends and as the give starts: an exception raised there, such as
     a finaliser's, leaves [m] held. *)
  let protect m f =
    take m;
    match f () with
    | x ->
        give m;
        x
    | exception e ->
        give m;
        reraise e

  (* Raises [Invalid_argument] naming [fn] while the thread holds a lock: the
     call comes from a signal handler, finaliser or Gc.Memprof callback inside
     that lock, and would wait for it or see its section half done. Otherwise
     runs [f] with the thread's signals blocked, which only the driver's
     waits unblock. *)
  let guarded fn f =
    if Rig_edge_primitive.holds () <> 0 then
      invalid_arg
        (fn
       ^ ": called from a signal handler, finaliser or Gc.Memprof callback \
          inside a lock of the calling thread's");
    Rig_edge_primitive.mask ();
    match f () with
    | x ->
        Rig_edge_primitive.unmask ();
        x
    | exception e ->
        Rig_edge_primitive.unmask ();
        reraise e
end

type 'm memory = { address : int; host : int option; data : 'm }
type place = Gpu | Bar | Host | Host_read
type clock = Source of int | Round_trip

type refusal = Lacking of string | Full of string | Refused of string

type 'm path = {
  key : 'm Type.Id.t;
  index : int;
  gpu : Abi.Gpu.t;
  waves : int;
  lds : int;
  clock_hz : int;
  clock : clock;
  mec : int;
  wgps : int array array;
  budget : int;
  available : (unit -> int) option;
  granules : (int * int) list;
  cache_bytes : int option;
  alloc : place -> int -> 'm memory option;
  map_host : (int -> int -> 'm memory option Rig_edge.mapping) option;
  reaches : int -> bool;
  map_peer : 'm memory -> 'm memory option Rig_edge.mapping;
  free : 'm memory -> unit;
  bus : string option;
  dma : 'm memory -> fn:string -> (Rig_edge.dma, string) result;
  queue :
    [ `Pm4 | `Aql | `Sdma ] ->
    ring:int ->
    bytes:int ->
    read:int ->
    write:int ->
    (int, refusal) result;
  retire : int -> unit;
  most_ring : [ `Pm4 | `Aql | `Sdma ] -> int;
  hdp : int option;
  combines : bool;
  interrupt : int;
  hang_ms : int option;
  interrupts : unit -> int;
  sleep : ms:int -> after:int -> unit;
  stable_power : unit -> (unit, string) result;
  stop : fault:string option -> [ `Stopped | `Unknown ];
  halted : unit -> bool;
}

(* Whose a path's memory is, by the path's key, and the path's [free]. Memory
   holds its owner, so that a free after stop needs nothing of the device. *)
type 'm owner = { key : 'm Type.Id.t; free : 'm memory -> unit }

(* A path's memory, with its owner: the path's answer to the call that made
   it, [None] until that call returns or if it made nothing. The record is
   made before the call ([ops]), and the driver hands out only memory the
   path made. *)
type 'm held = { owner : 'm owner; mutable memory : 'm memory option }

type mem = Mem : 'm held -> mem

let unmade () = invalid_arg "Rig_amd: memory its path did not make"

let mem_address (Mem c) =
  match c.memory with Some m -> m.address | None -> unmade ()

let mem_host (Mem c) = match c.memory with Some m -> m.host | None -> unmade ()

(* Gives back [m]'s memory once: the record lets go of it before the path's
   free, with nothing allocated between, so that a free an exception ends
   leaks it at worst and never frees it twice, which, as KFD reuses handles,
   could free other memory. A record may so sit on several lists, and any
   walker of them frees it. *)
let free_mem (Mem c) =
  match c.memory with
  | None -> ()
  | Some m ->
      c.memory <- None;
      c.owner.free m

(* Memory *)

type region = { bytes : int; mem : mem }

let region n m = { bytes = n; mem = m }

(* The path's functions over memory whose type the owner hides. Memory is made
   into a record [held] made, empty, before the path's call: [alloc m k n],
   [map_host m a n] and [map_peer m m'] store the path's answer in [m] as it
   is. [alloc] is whether the path made memory, and the maps are the path's
   answer without its memory. *)
type ops = {
  held : unit -> mem;
  capacity : unit -> Rig_edge.capacity option;
  alloc : mem -> place -> int -> bool;
  map_host : (mem -> int -> int -> unit Rig_edge.mapping) option;
  map_peer : mem -> mem -> unit Rig_edge.mapping;
  dma : mem -> fn:string -> (Rig_edge.dma, string) result;
  queue :
    [ `Pm4 | `Aql | `Sdma ] ->
    ring:int ->
    bytes:int ->
    read:int ->
    write:int ->
    (int, refusal) result;
  retire : int -> unit;
  most_ring : [ `Pm4 | `Aql | `Sdma ] -> int;
  interrupts : unit -> int;
  sleep : ms:int -> after:int -> unit;
  stable_power : unit -> (unit, string) result;
  stop : fault:string option -> [ `Stopped | `Unknown ];
  halted : unit -> bool;
}

(* What a device of [p] reports of the GPU's memory: the budget the path
   gave, and the free it reports. *)
let path_capacity (p : _ path) =
  Option.map (fun f -> { Rig_edge.total = p.budget; free = f () }) p.available

let ops (type m) (p : m path) =
  let owner = { key = p.key; free = p.free } in
  let own (Mem c) : m memory option =
    match Type.Id.provably_equal c.owner.key p.key with
    | Some Type.Equal -> c.memory
    | None -> None
  in
  let fill (Mem c) (make : unit -> m memory option) =
    match Type.Id.provably_equal c.owner.key p.key with
    | None -> invalid_arg "Rig_amd: a record of another path's memory"
    | Some Type.Equal ->
        c.memory <- make ();
        Option.is_some c.memory
  in
  let fill_map (Mem c) (make : unit -> m memory option Rig_edge.mapping) :
      unit Rig_edge.mapping =
    match Type.Id.provably_equal c.owner.key p.key with
    | None -> invalid_arg "Rig_amd: a record of another path's memory"
    | Some Type.Equal -> (
        match make () with
        | Maps (Some _ as m) ->
            c.memory <- m;
            Maps ()
        | Maps None | Never -> Never
        | No_room -> No_room)
  in
  {
    held = (fun () -> Mem { owner; memory = None });
    capacity = (fun () -> path_capacity p);
    alloc = (fun m k n -> fill m (fun () -> p.alloc k n));
    map_host =
      Option.map (fun f m a n -> fill_map m (fun () -> f a n)) p.map_host;
    map_peer =
      (fun m m' ->
        match own m' with
        | None -> Never
        | Some m' -> fill_map m (fun () -> p.map_peer m'));
    dma =
      (fun m ~fn ->
        match own m with
        | Some m -> p.dma m ~fn
        | None -> invalid_arg "Rig_amd.dma: another path's memory");
    queue = p.queue;
    retire = p.retire;
    most_ring = p.most_ring;
    interrupts = p.interrupts;
    sleep = p.sleep;
    stable_power = p.stable_power;
    stop = p.stop;
    halted = p.halted;
  }

(* What holds memory the path makes, such as a region, is made with the record
   before the path's call, and the call stores into the record without
   allocating, so that nothing allocates or polls from the path's change to the
   point where the memory is held: rig's store of a region the driver returns,
   in a record of rig's made before its call to the driver. An asynchronous
   exception between the two, such as a Gc.Memprof callback deferred from an
   allocation in the path's C, would leave the memory made and nothing holding
   it: on amdgpu a host mapping that every device of the GPU shares and KFD
   keeps for the process's life, refusing maps of pages that partly overlap
   it. *)

(* A region of [n] bytes over the memory [make m] makes in a new record [m], or
   [None] if it makes none. *)
let answer ops n make =
  let m = ops.held () in
  let r = Some (region n m) in
  if make m then r else None

(* [answer] for a mapping, the path's refusal as it gave it. *)
let mapped ops n make : region Rig_edge.mapping =
  let m = ops.held () in
  let r = Rig_edge.Maps (region n m) in
  match make m with
  | Rig_edge.Maps () -> r
  | Never -> Never
  | No_room -> No_room

(* [n] bytes of [k] for the driver's own use, or [None]. *)
let alloc_mem ops k n =
  let m = ops.held () in
  let made = Some m in
  if ops.alloc m k n then made else None

(* C state *)

external create : unit -> int = "caml_rig_amd_create"
external destroy : int -> unit = "caml_rig_amd_destroy" [@@noalloc]
external end_state : int -> unit = "caml_rig_amd_end" [@@noalloc]

external set_memory : int -> int -> int -> unit = "caml_rig_amd_memory"

external set_segment : int -> int -> int -> int -> unit = "caml_rig_amd_segment"
external set_plane : int -> int -> int -> unit = "caml_rig_amd_plane"

external set_ring :
  int -> int -> int -> int -> int -> int -> int -> int -> int -> unit
  = "caml_rig_amd_ring_byte" "caml_rig_amd_ring"

external set_descriptor : int -> int -> int -> unit = "caml_rig_amd_descriptor"

(* The code of a ring's kind in rig_amd_stubs.h. *)
external ring_pm4 : unit -> int = "caml_rig_amd_ring_pm4" [@@noalloc]
external ring_aql : unit -> int = "caml_rig_amd_ring_aql" [@@noalloc]
external ring_sdma : unit -> int = "caml_rig_amd_ring_sdma" [@@noalloc]

let ring_kind = function
  | `Pm4 -> ring_pm4 ()
  | `Aql -> ring_aql ()
  | `Sdma -> ring_sdma ()

external set_template : int -> int -> string -> string -> unit
  = "caml_rig_amd_template"

external set_copies : int -> int -> int -> unit = "caml_rig_amd_copies"
external set_window : int -> int array -> unit = "caml_rig_amd_window"

external set_stamps : int -> int -> int -> int -> int -> unit
  = "caml_rig_amd_stamps"

external set_clock : int -> int -> bool = "caml_rig_amd_clock"
external given : int -> int -> unit = "caml_rig_amd_given" [@@noalloc]

external set_hdp : int -> int -> unit = "caml_rig_amd_set_hdp" [@@noalloc]
external flush_hdp : int -> unit = "caml_rig_amd_flush" [@@noalloc]
external zero : int -> int -> unit = "caml_rig_amd_zero"
external poke32 : int -> int -> int -> unit = "caml_rig_amd_poke32"

external publish_scratch : int -> int -> int array -> int array -> int
  = "caml_rig_amd_scratch"

external scratch_taken : int -> int = "caml_rig_amd_scratch_taken" [@@noalloc]
external read_word : int -> int = "caml_rig_amd_read_word" [@@noalloc]
external renumber_device : int -> int -> unit = "caml_rig_amd_renumber"
external copy_word : int -> int -> unit = "caml_rig_amd_copy_word" [@@noalloc]

external c_launch_pm4 :
  string -> string -> int array -> int array -> int array -> int
  = "caml_rig_amd_launch_pm4"

external c_launch_aql :
  string -> string -> int array -> int array -> int array -> int
  = "caml_rig_amd_launch_aql"

external free_launch : int -> unit = "caml_rig_amd_launch_free" [@@noalloc]

external free_launches : int list -> unit = "caml_rig_amd_launches_free"
[@@noalloc]

external set_copy_launch : int -> int -> unit = "caml_rig_amd_copy_launch"
[@@noalloc]

external write_code : int -> string -> unit = "caml_rig_amd_write_code"
[@@noalloc]

external set_counting : int -> int -> string array -> int array -> unit
  = "caml_rig_amd_counting"

external set_stale_filter : int -> int -> unit = "caml_rig_amd_stale_filter"

external record_samples : unit -> int = "caml_rig_amd_record_samples"
[@@noalloc]

(* Device state *)

(* What growing the scratch answered: [Short bytes] if the GPU has no memory for
   the [bytes] of scratch it needs. *)
type grown = Served | Stopped | Short of int

(* A replaced scratch buffer, freed once the word reaches [until], the value
   that installed its successor. *)
type retired = { buffer : mem; mutable until : int }

(* The device's scratch, which every kernel the compute queue runs takes, one at
   a time: installed, published for the next submission to take, and replaced,
   each freed once the word reaches the value that installed its successor. An
   AQL queue's descriptor names it; a launch's dispatch does on a PM4 queue.
   Each change stores values made first, with nothing between its stores that
   allocates or polls, so an exception leaves no buffer both installed and
   retired, or held by neither. *)
type scratch = {
  mutable installed : (mem * int) option;
      (* the buffer and its bytes per lane *)
  mutable pending : (mem * int) option;
  mutable retired : retired list;
}

(* What a growth made, or the device's first of its kind: a segment with its
   plane, or a queue, by its doorbell, with its ring and positions. It is
   named by the GPU address of the segment or the ring, as the C state's
   growth names it (rig_amd_stubs.h). A queue's [doorbell] is its host
   address, stored with nothing between it and the path's answer that
   allocates or polls; [0] for a segment, or a queue not yet made. *)
type part = { id : int; mems : mem list; mutable doorbell : int }

(* What only a running device uses, under the device's guard but for
   [parts], under its growth lock. The handle outlives the device in its
   properties, so stop drops it. *)
type live = {
  ops : ops;
  own : mem list; (* the first queues' positions, private code *)
  compute : [ `Pm4 | `Aql ]; (* the kind of the compute queue *)
  mutable parts : part list;
      (* the segments and queues, until neither installed nor handed
         (rig_amd_ring.c's Growth) *)
  copy_launch : int; (* private launch until confirmed stop; 0 when absent *)
  scratch : scratch;
}

(* A device: its facts, what [peer] uses for the life of the process, and its
   live state. *)
type t = {
  self : int;
  path : int; (* the path's key, as an integer *)
  index : int; (* the GPU's number in bus order *)
  gpu : Abi.Gpu.t;
  aql : bool; (* the compute queue reads AQL packets *)
  lds : int;
  waves : int;
  hdp : int option;
  mapped : bool; (* whether it offers [Bar] memory as [Mapped] memory *)
  budget : int;
  granules : (int * int) list;
  cache_bytes : int option;
  hang_ms : int option;
  waits64 : bool; (* its queues run 64-bit waits *)
  maps_host : bool;
  word : region; (* rig frees a word of the device's own after stop *)
  reaches : int -> bool; (* the path's *)
  bus : string option; (* the path's *)
  capability : Abi.Capability.t;
  counters : (string * int) list; (* measured, with their values *)
  guard : Lock.t;
      (* held by [grow_scratch] and stop over [live] *)
  growth : Lock.t; (* held by [grow] *)
  mutable live : live option; (* [None] once stop began *)
}

(* The minimum version of a GC's compute firmware whose queues run 64-bit waits
   (Pm4.wait_64), by GC version: a version enters once a queue was seen
   comparing all 64 bits of a word the host moved across 2^32. GC 12.0.1: the
   R9700, MEC firmware 3010. *)
let wait64_from = [ ((12, 0, 1), 3010) ]

(* The bytes of the first compute ring, copy ring and argument segment of a
   device made from now on ([set_first_sizes]). *)
let first_sizes = Atomic.make (16 lsl 20, 16 lsl 20, 2 lsl 20)

(* The bytes of [p]'s first ring of a queue of kind [k], of [compute] or
   [copy] bytes where [p] makes rings that large. *)
let first_ring (p : _ path) ~compute ~copy k =
  Int.min (if k = `Sdma then copy else compute) (p.most_ring k)

(* A path's refusal, as an open's error. *)
let why = function Lacking why | Full why | Refused why -> why
let pointers_bytes = 4096

(* The stamp ring: RIG_AMD_STAMPS slots of four 8-byte words, then the record
   of a stamp of the measure at open. *)
let stamps_bytes = (4096 * 32) + 8

(* The queues, as rig_amd_ring.c's [runs] accepts their parts. *)
let device_queues =
  Rig_edge.
    [
      { name = "COMPUTE:0"; runs = [ Words; Launch ] };
      { name = "COPY:0"; runs = [ Words; Copy ] };
    ]

(* Whether [g]'s compute queue reads AQL packets, which every die runs: on a GPU
   of several dies, else PM4 packets, which one die runs. *)
let reads_aql (g : Abi.Gpu.t) = g.xccs > 1

(* The queues' positions in the pointers: the compute queue's at the start,
   where an AQL queue's descriptor (amd_hsa_queue.h, amd_queue_t) holds them,
   the copy queue's after the descriptor. *)
let descriptor_bytes = 256
let read_at ~aql = function 0 when aql -> 128 | 0 -> 0 | _ -> descriptor_bytes
let write_at ~aql = function 0 when aql -> 56 | q -> read_at ~aql q + 8

(* The descriptor's fields an AQL queue's creator writes (amd_hsa_queue.h). *)
let max_cu_id = 72
let max_wave_id = 76
let read_dispatch_id_field_base_byte_offset = 136
let queue_properties = 180
let is_ptr64 = 1 lsl 1
let enable_profiling = 1 lsl 3

(* The descriptor's scratch fields. *)
let compute_tmpring_size = 140
let scratch_resource_descriptor = 144
let scratch_backing_memory_location = 160
let scratch_wave64_lane_byte_size = 176

(* Zeroes the [pointers_bytes] at [host], where a device's queues' positions
   lie, and where the compute queue reads AQL packets, writes its descriptor's
   fields its creator writes. *)
let init_pointers (gpu : Abi.Gpu.t) ~aql ~waves host =
  zero host pointers_bytes;
  if aql then begin
    let cus = gpu.compute_units * gpu.xccs in
    poke32 host queue_properties (is_ptr64 lor enable_profiling);
    poke32 host read_dispatch_id_field_base_byte_offset (read_at ~aql 0);
    poke32 host max_cu_id (cus - 1);
    poke32 host max_wave_id (waves - 1)
  end

(* Templates *)

(* The index of each packet the writer places, rig_amd_stubs.h's T_WAIT to
   S_FILL, and their count. *)
external t_wait : unit -> int = "caml_rig_amd_t_wait" [@@noalloc]
external t_flush : unit -> int = "caml_rig_amd_t_flush" [@@noalloc]
external t_acquire : unit -> int = "caml_rig_amd_t_acquire" [@@noalloc]
external t_wait64 : unit -> int = "caml_rig_amd_t_wait64" [@@noalloc]
external t_signal : unit -> int = "caml_rig_amd_t_signal" [@@noalloc]
external t_release : unit -> int = "caml_rig_amd_t_release" [@@noalloc]
external t_write : unit -> int = "caml_rig_amd_t_write" [@@noalloc]
external s_poll : unit -> int = "caml_rig_amd_s_poll" [@@noalloc]
external s_fence : unit -> int = "caml_rig_amd_s_fence" [@@noalloc]
external s_trap : unit -> int = "caml_rig_amd_s_trap" [@@noalloc]
external s_copy : unit -> int = "caml_rig_amd_s_copy" [@@noalloc]
external a_ib : unit -> int = "caml_rig_amd_a_ib" [@@noalloc]
external t_invalidate : unit -> int = "caml_rig_amd_t_invalidate" [@@noalloc]
external t_stamp : unit -> int = "caml_rig_amd_t_stamp" [@@noalloc]
external s_stamp : unit -> int = "caml_rig_amd_s_stamp" [@@noalloc]
external s_fill : unit -> int = "caml_rig_amd_s_fill" [@@noalloc]
external template_count : unit -> int = "caml_rig_amd_templates" [@@noalloc]

(* What a device's packets depend on: its GPU, its release's interrupt
   context, whether its compute queue runs 64-bit waits and whether it reads
   AQL packets. *)
module Setting = struct
  type t = { gpu : Abi.Gpu.t; interrupt : int; waits64 : bool; aql : bool }
end

(* Each packet the writer places, at its index, its values the arguments 0, 1
   and 2 of a use. On an AQL queue, whose PM4 words every die runs, a release
   writes once: on die 0, after the barrier of its packet, every die's work is
   done. *)
let templates =
  let open Setting in
  let once s p = if s.aql then Pm4.pred_exec ~xcc_mask:1 p else p in
  [
    (t_wait (), fun s -> Pm4.wait s.gpu (Memory 0) Equal 1 ());
    (t_flush (), fun _ -> Pm4.event_write Cs_partial_flush);
    (t_acquire (), fun s -> Pm4.acquire_mem s.gpu System);
    ( t_wait64 (),
      fun s ->
        if s.waits64 then Pm4.wait_64 s.gpu 0 Greater_equal 1 () else [] );
    (t_signal (), fun s -> once s (Pm4.release_mem s.gpu System 0 (Low_32 1)));
    ( t_release (),
      fun s ->
        once s
          (Pm4.release_mem s.gpu System ~interrupt:s.interrupt 0 (Data_64 1))
    );
    (t_write (), fun _ -> Pm4.write_data (Memory 0) 1);
    (s_poll (), fun _ -> Sdma.poll 0 Equal 1 ());
    (s_fence (), fun s -> Sdma.fence s.gpu 0 1);
    (s_trap (), fun _ -> Sdma.trap);
    (s_copy (), fun _ -> Sdma.copy_linear ~dst:0 ~src:1 ~bytes:2);
    (a_ib (), fun _ -> Abi.Aql.indirect_buffer 0 ~dwords:1);
    (t_invalidate (), fun s -> Pm4.acquire_mem s.gpu Agent);
    ( t_stamp (),
      fun s ->
        Pm4.event_write Cs_partial_flush
        @ once s (Pm4.copy_data Confirmed Clock 0) );
    (s_stamp (), fun _ -> Sdma.timestamp 0);
    (s_fill (), fun _ -> Sdma.const_fill ~dst:0 ~word:1 ~bytes:2);
  ]

(* The writer reads a template at each index the header numbers. *)
let () =
  assert (
    List.sort compare (List.map fst templates)
    = List.init (template_count ()) Fun.id)

let set_templates self gpu ~interrupt ~waits64 ~aql =
  let s = { Setting.gpu; interrupt; waits64; aql } in
  let set (i, packet) =
    let words, holes =
      Template.flatten Packet (fun _ -> None) (fun i -> (i, 0L)) (packet s)
    in
    set_template self i words holes
  in
  List.iter set templates;
  set_copies self (Sdma.max_copy gpu) (Sdma.max_fill gpu);
  let w = Sdma.window gpu in
  set_window self
    [|
      w.header;
      w.element;
      w.src_x;
      w.src_pitch;
      w.dst_x;
      w.dst_pitch;
      w.width;
      w.rows;
      w.most_width;
      w.most_rows;
      w.most_pitch;
    |]

let supported (g : Abi.Gpu.t) =
  let major, _, _ = g.target in
  if not (major = 11 || major = 12 || List.mem g.target [ (9, 4, 2); (9, 5, 0) ])
  then Error (strf "the device drives no %s GPU" (Abi.Gpu.processor g))
  else if Abi.Register.registers g = [] then
    Error (strf "no registers are known for the GC of %s" (Abi.Gpu.processor g))
  else Ok ()

let waits64 (p : _ path) =
  match List.assoc_opt p.gpu.gc wait64_from with
  | Some from -> p.mec >= from
  | None -> false

(* AQL scratch *)

(* The writes that point an AQL queue's descriptor to scratch [m] for kernels
   of [n] bytes per lane: offsets in the descriptor, all between
   [compute_tmpring_size] and [scratch_wave64_lane_byte_size] (rig_amd_stubs.h's
   RIG_AMD_DESC_SCRATCH), and 32-bit values. *)
let scratch_writes (g : Abi.Gpu.t) m n bytes =
  let base = mem_address m in
  let d = Abi.Scratch.descriptor g ~base bytes in
  let word i = Int32.to_int (String.get_int32_le d (4 * i)) land 0xffff_ffff in
  [
    (scratch_backing_memory_location, base land 0xffff_ffff);
    (scratch_backing_memory_location + 4, base lsr 32);
    (scratch_wave64_lane_byte_size, n);
    (compute_tmpring_size, Abi.Scratch.tmpring g n);
  ]
  @ List.init 4 (fun i -> (scratch_resource_descriptor + (4 * i), word i))

(* What installing the pending scratch stores, allocated ahead: the installed
   scratch retired, its value to be set, and the retired list it heads. *)
let retiring st =
  match st.installed with
  | Some (m, _) ->
      let r = { buffer = m; until = 0 } in
      (Some r, r :: st.retired)
  | None -> (None, st.retired)

(* Makes [p], the pending scratch the submission of [v] placed, installed: the
   installed one is freed once the word reaches [v]. *)
let install st (r, retired) p v =
  (match r with Some r -> r.until <- v | None -> ());
  st.retired <- retired;
  st.installed <- p;
  st.pending <- None

(* Gives back [m]: a free the path refuses loses the memory, which no caller can
   act on. *)
let give_back m = try free_mem m with Fault _ -> ()

(* Frees the retired scratch the word passed, one at a time: each leaves the
   list before its free, so an exception leaves the rest for the next call. *)
let rec free_retired self st =
  let word = read_word self in
  match List.find_opt (fun r -> word >= r.until) st.retired with
  | None -> ()
  | Some r ->
      st.retired <- List.filter (fun r' -> r' != r) st.retired;
      give_back r.buffer;
      free_retired self st

(* Installs a published scratch the queue took, and frees the retired ones the
   word passed. *)
let settle_scratch self st =
  (match st.pending with
  | Some _ as p ->
      let taken = scratch_taken self in
      if taken > 0 then install st (retiring st) p taken
  | None -> ());
  free_retired self st

(* [grow_scratch] under the device's guard, on a device not stopped. *)
let grow_held self (ops : ops) (g : Abi.Gpu.t) ~aql st n =
  settle_scratch self st;
  let have =
    match (st.pending, st.installed) with
    | Some (_, h), _ | None, Some (_, h) -> h
    | None, None -> 0
  in
  if have >= n then Served
  else
    let bytes = Abi.Scratch.size g n in
    match alloc_mem ops Gpu bytes with
    | None -> Short bytes
    | Some m -> (
        (* [m] is this call's until it is published: it is freed if what the
           publication stores raises as it is made, as for more scratch per die
           than a descriptor holds. The publication hands [m] to the
           submissions, so everything the outcome stores is made before it. *)
        match
          let writes = if aql then scratch_writes g m n bytes else [] in
          let ats, values = List.split writes in
          ( mem_address m,
            Array.of_list ats,
            Array.of_list values,
            Some (m, n),
            retiring st )
        with
        | exception e ->
            let bt = Printexc.get_raw_backtrace () in
            (try free_mem m with _ -> ());
            Printexc.raise_with_backtrace e bt
        | base, ats, values, pending, ahead -> (
            let current = st.pending in
            let took = publish_scratch self base ats values in
            (* The publication this one replaces: placed by the submission of
               [took] since the settle above, or never placed and never in the
               queue's use, which is freed once [m] is recorded. *)
            match current with
            | Some _ when took > 0 ->
                install st ahead current took;
                st.pending <- pending;
                Served
            | Some (old, _) ->
                st.pending <- pending;
                give_back old;
                Served
            | None ->
                st.pending <- pending;
                Served))

let grow_scratch g n =
  Lock.protect g.guard @@ fun () ->
  match g.live with
  | None -> Stopped
  | Some l -> grow_held g.self l.ops g.gpu ~aql:g.aql l.scratch n

(* Gives back the replaced scratch no work reads, unless [g] stopped. *)
let settle g =
  Lock.protect g.guard @@ fun () ->
  match g.live with None -> () | Some l -> settle_scratch g.self l.scratch

(* The capability's [scratch]: [g]'s scratch grown for [n] bytes per lane.
   Compiled code calls it outside rig's calls, so it runs guarded. *)
let scratch g n =
  Lock.guarded "Rig_amd_abi.Capability.scratch" @@ fun () ->
  match grow_scratch g n with
  | Served -> Ok ()
  | Stopped -> Error "the device is stopped"
  | Short bytes -> Error (strf "no GPU memory for %d bytes of scratch" bytes)

let host_of what m =
  match mem_host m with
  | Some h -> Ok h
  | None -> Error (strf "the host does not address the %s" what)

let is_gpu ~vendor ~class_ =
  let base = class_ lsr 16 in
  vendor = 0x1002 && (base = 0x03 || base = 0x12)

(* Facts *)

let key = Type.Id.make ()

(* Both paths allocate whole pages of the GPU's 4 KiB, at addresses that start
   on one: KFD's at host addresses mmap reserves, the PCI path's in its GPU
   space ([Rig_pci.Memory.alloc]). *)
let region_alignment = 4096

(* The units that hold a whole work-group, on every die: the compute units
   before GC 10, and from GC 10 the work-group processors, between whose two
   compute units code in WGP mode may share a group's waves. From GC 10 both
   paths count the compute units two to each enabled processor: amdgpu's
   gfx_v1[012]_0_get_cu_active_bitmap_per_sh, "if there is one WGP enabled, it
   means 2 CUs will be enabled", under KFD's count, and [Boot.gpu]. An odd
   count, which neither path reads, still holds a group in its last
   processor. *)
let group_units (gpu : Abi.Gpu.t) =
  let cus = gpu.compute_units * gpu.xccs in
  if gpu.gc < (10, 0, 0) then cus else (cus + 1) / 2

let path_compute_units (p : _ path) = group_units p.gpu

let facts g =
  {
    Rig_edge.arch = Abi.Gpu.processor g.gpu;
    budget = g.budget;
    queues = device_queues;
    copy_engine = Some 1;
    completion = Store;
    waits = g.waits64;
    may_block = false;
    hang_ms = g.hang_ms;
    maps_host = g.maps_host;
    host_addresses = false;
    mapped = g.mapped;
    alignment = region_alignment;
    granules = g.granules;
    cache_bytes = g.cache_bytes;
    compute_units = Some (group_units g.gpu);
    capability = Abi.declare g.capability;
    counters = g.counters;
    word = g.word;
    bus = g.bus;
    edge = Nativeint.of_int g.self;
  }

let capability g = g.capability

(* [g]'s live state. rig calls nothing that uses it after stop. *)
let live g =
  match g.live with
  | Some l -> l
  | None -> invalid_arg "Rig_amd: the device was stopped"

let capacity g = (live g).ops.capacity ()

(* Memory *)

let alloc g (kind : Rig_edge.memory) n =
  let ops = (live g).ops in
  let place = match kind with Device -> Gpu | Pinned -> Host | Mapped -> Bar in
  if place = Bar && not g.mapped then None
  else
    let make m = ops.alloc m place n in
    match answer ops n make with
    | Some _ as r -> r
    | None ->
        (* Replaced scratch may hold the room. *)
        settle g;
        answer ops n make

(* Gives back each of [ms] after a failure, past an exception from a free, so
   that the cleanup goes on: the handler allocates nothing, and a free an
   exception ends leaks its memory at worst ([free_mem]). An exception at the
   walk's own poll between two frees ends it, leaving the rest. *)
let give_back_quietly ms = List.iter (fun m -> try free_mem m with _ -> ()) ms

let free _ r = give_back r.mem

(* The GPU names memory by address: the handle is the address. *)
let locate r =
  let a = mem_address r.mem in
  {
    Rig_edge.address = Some a;
    host = mem_host r.mem;
    handle = Nativeint.of_int a;
  }

let peer g g' = g.path = g'.path && g.reaches g'.index

let map_peer g _ r : region Rig_edge.mapping =
  let ops = (live g).ops in
  mapped ops r.bytes (fun m -> ops.map_peer m r.mem)

(* Another function's writes through the memory BAR pass the host data path
   (HDP) as the host's do, so every hand-over flushes it once a region is
   given: the region counts for the device's life, since the function may
   write it while the device runs. Its reads through the BAR may hit the
   HDP's read cache, which the kernel invalidates before its own reads
   (amdgpu_device.c, amdgpu_device_aper_access) on HDP 4.0 to 4.2, 5.0 and
   5.2.0 alone: hdp_v4_0.c's invalidate_hdp returns at once on 4.4.0, 4.4.2
   and 4.4.5, and hdp_v5_2.c, hdp_v6_0.c and hdp_v7_0.c have none
   (amdgpu_discovery.c pairs each version with its file). The GPUs this
   driver drives report HDP 4.4.2 (gfx942), 4.4.5 (gfx950), 6 (GFX 11) and
   7 (GFX 12) in their discovery tables, so their releases need no
   invalidation: a value's release writes the L2 back, and the function
   reads what the work wrote once the value is reached. *)
let dma g r ~fn =
  match g.hdp with
  | None ->
      Error
        "the host reaches no register that flushes the GPU's host data path, \
         through which another function's writes reach the GPU's memory"
  | Some _ -> (
      let ops = (live g).ops in
      given g.self 1;
      match ops.dma r.mem ~fn with
      | Ok _ as answer -> answer
      | Error _ as answer ->
          given g.self (-1);
          answer
      | exception e ->
          given g.self (-1);
          reraise e)

(* rig counts the call, so the device's C state and the path's HDP register
   outlive it. *)
let flush g = flush_hdp g.self

let map_host g a n =
  let ops = (live g).ops in
  match ops.map_host with
  | None -> Rig_edge.Never
  | Some map -> mapped ops n (fun m -> map m a n)

(* Images *)

module Code_object = Abi.Code_object
module Names = Map.Make (String)

(* An image keeps the C launches its entries made, by function and as a list
   for the unload, until it is unloaded. Both change by stores of values made
   first, with nothing between the stores that allocates or polls, so an
   exception leaves them whole and in step for the unload. *)
type image = {
  co : Code_object.t;
  base : int; (* the address of the region it was laid over *)
  dev : t;
  lock : Lock.t;
  mutable launches : int Names.t; (* by function: its C launch *)
  mutable made : int list; (* the launches *)
}

let too_large g co =
  let large name =
    match Code_object.kernel co name with
    | Some k when k.group_segment > g.lds -> Some (name, k.group_segment)
    | _ -> None
  in
  List.find_map large (Code_object.kernels co)

let image g bin =
  let* co = Code_object.of_string bin in
  if not (Code_object.runs_on co g.gpu) then
    Error
      (strf "a code object for %s; the GPU is %s" (Code_object.target co)
         (Abi.Gpu.processor g.gpu))
  else
    match too_large g co with
    | Some (name, n) ->
        Error
          (strf "kernel %s takes %d bytes of local data share; the GPU has %d"
             name n g.lds)
    | None ->
        let lay r =
          let base = mem_address r.mem in
          ( {
              co;
              base;
              dev = g;
              lock = Lock.create ();
              launches = Names.empty;
              made = [];
            },
            Code_object.image co )
        in
        Ok (Rig_edge.Place (Code_object.size co, lay))

(* A dispatch's values: known to its launch, or the hand-over's argument [i]. *)
type value = Known of int | Arg of int

(* The index of each of the hand-over's arguments, rig_amd_stubs.h's L_ARGS,
   L_SCRATCH, and the first along x of L_THREADS, L_GROUPS and L_GRID. *)
external l_args : unit -> int = "caml_rig_amd_l_args" [@@noalloc]
external l_scratch : unit -> int = "caml_rig_amd_l_scratch" [@@noalloc]
external l_threads : unit -> int = "caml_rig_amd_l_threads" [@@noalloc]
external l_groups : unit -> int = "caml_rig_amd_l_groups" [@@noalloc]
external l_grid : unit -> int = "caml_rig_amd_l_grid" [@@noalloc]

(* The hand-over's arguments from [first] along x, y and z. *)
let axes first = (Arg first, Arg (first + 1), Arg (first + 2))

let word s i = Int32.to_int (String.get_int32_le s (4 * i)) land 0xffff_ffff

(* The index among a launch's implicit argument offsets of the first of each
   kind, rig_amd_stubs.h's H_BLOCKS, H_GROUP, H_REMAINDER, H_OFFSET, H_DIMS and
   H_LDS, and their count, RIG_AMD_HIDDEN. *)
external h_blocks : unit -> int = "caml_rig_amd_h_blocks" [@@noalloc]
external h_group : unit -> int = "caml_rig_amd_h_group" [@@noalloc]
external h_remainder : unit -> int = "caml_rig_amd_h_remainder" [@@noalloc]
external h_offset : unit -> int = "caml_rig_amd_h_offset" [@@noalloc]
external h_dims : unit -> int = "caml_rig_amd_h_dims" [@@noalloc]
external h_lds : unit -> int = "caml_rig_amd_h_lds" [@@noalloc]
external hidden_count : unit -> int = "caml_rig_amd_hidden" [@@noalloc]

(* The offsets of the implicit arguments [k] reads, at their indices, or -1.
   [refusal] refuses a kernel that reads one of another kind. *)
let hidden (k : Code_object.kernel) =
  let at = Array.make (hidden_count ()) (-1) in
  let axis : Code_object.axis -> int = function X -> 0 | Y -> 1 | Z -> 2 in
  let set (h : Code_object.hidden) off =
    match h with
    | Block_count a -> at.(h_blocks () + axis a) <- off
    | Group_size a -> at.(h_group () + axis a) <- off
    | Remainder a -> at.(h_remainder () + axis a) <- off
    | Global_offset a -> at.(h_offset () + axis a) <- off
    | Grid_dims -> at.(h_dims ()) <- off
    | Dynamic_lds_size -> at.(h_lds ()) <- off
    | Other _ -> assert false
  in
  List.iter (fun (h, off) -> set h off) k.hidden;
  at

(* The values of [k]'s launch the C launch keeps beside its words: the LDS [k]
   takes itself, its most work-items and shared memory on a GPU whose groups
   take at most [lds] bytes, its arguments' bytes, and its explicit ones'. *)
let limits (k : Code_object.kernel) ~lds =
  [|
    k.group_segment;
    k.max_threads;
    lds - k.group_segment;
    k.kernarg_size;
    k.explicit_size;
    (if k.wave32 then 32 else 64);
  |]

let template p =
  Template.flatten Launch
    (function Known n -> Some (Int64.of_int n) | Arg _ -> None)
    (function
      | Arg i -> (i, 0L) | Known _ -> assert false (* known: no hole *))
    p

(* The C launch of kernel [k], named [f], of an image at [base], on [g], whose
   groups take at most [lds] bytes of LDS.

   On a PM4 queue, its dispatch, whose word that holds the LDS its groups take,
   COMPUTE_PGM_RSRC2, the hand-over sets from the launch's shared memory. It is
   the one word that a group segment one granule larger changes.

   On an AQL queue, its kernel dispatch packet, whose workgroup sizes and group
   segment size the hand-over sets at their offsets, and which names the
   kernel's descriptor: the queue hands it its scratch and the packet's
   address. *)
let c_launch_of g (k : Code_object.kernel) ~base ~lds f =
  if reads_aql g then
    let words, holes =
      template
        (Aql.dispatch
           { k with group_segment = 0 }
           ~descriptor:(Known (base + k.descriptor))
           ~args:(Arg (l_args ())) ~threads:(1, 1, 1) ~grid:(axes (l_grid ())))
    in
    c_launch_aql words holes
      Aql.
        [|
          offset (Workgroup_size X);
          offset (Workgroup_size Y);
          offset (Workgroup_size Z);
          offset Group_segment_size;
        |]
      (limits k ~lds) (hidden k)
  else
    let dispatch group =
      template
        (Pm4.dispatch g
           { k with group_segment = group }
           ~program:(Known (base + k.entry))
           ~scratch:(Arg (l_scratch ())) ~args:(Arg (l_args ()))
           ~packet:(Known 0) ~threads:(axes (l_threads ()))
           ~groups:(axes (l_groups ())) ())
    in
    let granule = Pm4.lds_granule g in
    let words, holes = dispatch 0 and more, _ = dispatch granule in
    let at =
      match
        List.filter
          (fun i -> word words i <> word more i)
          (List.init (String.length words / 4) Fun.id)
      with
      | [ at ] -> at
      | _ -> invalid_argf "Rig_amd.entry: kernel %s's LDS is not one word" f
    in
    c_launch_pm4 words holes
      [| at; word words at; word more at - word words at; granule |]
      (limits k ~lds) (hidden k)

(* Keeps [l], [m]'s launch of its kernel [k], named [f], once the scratch of the
   kernel's private segment serves it; or frees [l] and is the entry's answer,
   that the GPU has no memory for the scratch. An exception, such as an
   asynchronous one where the growth allocates, frees [l] too. *)
let keep_launch m f (k : Code_object.kernel) l =
  match
    let grown =
      if k.private_segment > 0 then grow_scratch m.dev k.private_segment
      else Served
    in
    match grown with
    | Served ->
        let made = Ok l in
        let launches = Names.add f l m.launches and kept = l :: m.made in
        m.launches <- launches;
        m.made <- kept;
        made
    | Short bytes -> Error (Rig_edge.No_memory bytes)
    | Stopped -> raise (Fault "the device is stopped")
  with
  | Ok _ as made -> made
  | Error _ as short ->
      free_launch l;
      short
  | exception e ->
      free_launch l;
      reraise e

(* Why a launch on [g] cannot run [k], if so. A PM4 dispatch hands a kernel no
   dispatch packet; an AQL queue's descriptor bounds the scratch. *)
let refusal g (k : Code_object.kernel) =
  let unwritten = function
    | Code_object.Other kind, _ -> Some kind
    | _ -> None
  in
  let share = Abi.Scratch.per_die g.gpu k.private_segment in
  match List.find_map unwritten k.hidden with
  | Some kind ->
      Some
        (strf "it reads the implicit argument %s, which a launch does not write"
           kind)
  | None when k.dispatch_ptr && not g.aql ->
      Some
        "it reads its dispatch packet, which a launch on a GPU of one die does \
         not write"
  | None when g.aql && share > Abi.Scratch.max_records ->
      Some
        (strf
           "it takes %d bytes of scratch per lane, %d for a die, expected at \
            most %d for a die"
           k.private_segment share Abi.Scratch.max_records)
  | None -> None

(* [m]'s launch of its kernel [k], named [f], or, with nothing made, the entry's
   answer. The scratch grows only for a kernel a launch takes. *)
let launch m f (k : Code_object.kernel) =
  let g = m.dev in
  match refusal g k with
  | Some why -> Error (Rig_edge.Refused why)
  | None -> keep_launch m f k (c_launch_of g.gpu k ~base:m.base ~lds:g.lds f)

let entry m f =
  match Code_object.kernel m.co f with
  | None -> Rig_edge.Absent
  | Some k -> (
      let made =
        Lock.protect m.lock @@ fun () ->
        match Names.find_opt f m.launches with
        | Some l -> Ok l
        | None -> launch m f k
      in
      match made with
      | Ok l ->
          Entry
            {
              code = m.base + k.descriptor;
              launch = Nativeint.of_int l;
              params = Some k.explicit_size;
              threads = Some k.max_threads;
            }
      | Error answer -> answer)

(* An entry makes its launch at once, with nothing to start ahead. *)
let prepare _ _ ~still_ms:_ = true

(* The image's code is in a region rig frees; the launches [entry] made go here.
   rig unloads an image once, so past its take the unload allocates nothing and,
   in native code, polls nowhere: an exception cannot end it with launches held.
   One that ends the take ends it before it changed anything. *)
let unload _ m =
  Lock.take m.lock;
  let made = m.made in
  m.launches <- Names.empty;
  m.made <- [];
  free_launches made;
  Lock.give m.lock

(* Opening *)

(* [m] from [at] bytes on, which lie at the host address [host]. *)
let within (Mem c) at host =
  match c.memory with
  | Some m ->
      let m = { m with address = m.address + at; host = Some host } in
      Mem { c with memory = Some m }
  | None -> unmade ()

(* Measures *)

type measure = { counters : string list }

(* What a drain counts: every VALU instruction, and every cycle of a
   resident wave, which counts a wave that issues none. *)
let drained = [ "SQ_INSTS_VALU"; "SQ_WAVE_CYCLES" ]

(* The SQ counters a device measures at most, SQ_WAVES and SQ_WAVES_SAVED
   two of them: those whose registers have run from a KFD user queue
   (SQ_PERFCOUNTER0-3_LO and their selects). GFX12's SQ counts 8 at once,
   through 16 select registers, but a register a user queue may not reach
   costs a reset of the GPU, so the others wait for a run. *)
let most_counters = 4

(* What a device counts around every launch, first: the waves the guard
   compares with the grid's, and the waves a preemption saved, which the
   guard requires to be none (rig_amd_ring.c's Counters). *)
let guarded = [ "SQ_WAVES"; "SQ_WAVES_SAVED" ]

(* The first name [names] lists twice, if any. *)
let rec twice = function
  | [] -> None
  | n :: rest -> if List.mem n rest then Some n else twice rest

(* The layouts of what a device that measures [m] counts on [gpu]: around a
   launch, [guarded] first, and around a drain. Each of [guarded]'s names
   leaves [m]'s list with its repeats, so a repeat is refused first. *)
let layouts (gpu : Abi.Gpu.t) m =
  let refuse fmt = Printf.ksprintf (fun s -> Error ("measuring: " ^ s)) fmt in
  match gpu.target with
  | 12, _, _ when gpu.xccs = 1 -> (
      let names =
        guarded @ List.filter (fun n -> not (List.mem n guarded)) m.counters
      in
      let sq (c : Abi.Counter.t) = c.block = "SQ" in
      match twice m.counters with
      | Some n -> refuse "%s is listed twice" n
      | None when List.length names > most_counters ->
          refuse
            "a device measures at most %d SQ counters, SQ_WAVES and \
             SQ_WAVES_SAVED two of them, of the 8 %s's SQ counts"
            most_counters (Abi.Gpu.processor gpu)
      | None -> (
          match Abi.Counter.layout gpu names with
          | Error why -> refuse "%s" why
          | Ok l -> (
              match List.find_opt (Fun.negate sq) l.counters with
              | Some c ->
                  refuse "%s is a %s counter; a device measures SQ counters"
                    c.name c.block
              | None -> (
                  match Abi.Counter.layout gpu drained with
                  | Ok d -> Ok (l, d)
                  | Error why -> refuse "%s" why))))
  | _ ->
      refuse "%s is not a GFX12 GPU of one die" (Abi.Gpu.processor gpu)

(* The values of each counter of [l]: one per place it is counted in. *)
let places (c : Abi.Counter.t) = c.instances * c.engines * c.arrays * c.wgps

let values (l : Abi.Counter.layout) = l.bytes / 8

(* A program's holes read the address of a record, at an offset. *)
type at = Record of int | Zero

let program p =
  Template.flatten Program
    (function Zero -> Some 0L | Record _ -> None)
    (function Record o -> (0, Int64.of_int o) | Zero -> (0, 0L))
    p

(* The words and holes of the start and stop programs around a launch,
   counting [l], then around a drain, counting [d]. *)
let programs gpu ~wgps l d =
  let samples = record_samples () in
  let around l =
    let start, start_holes =
      program (Abi.Counter.start_packets gpu l ~filter:(Record 0))
    and stop, stop_holes =
      program
        (Abi.Counter.stop_packets gpu ~wgps l
           ~at:(fun o -> Record (samples + o))
           ~zero:Zero)
    in
    [ start; start_holes; stop; stop_holes ]
  in
  Array.of_list (around l @ around d)

(* Traces *)

(* The runs a device's trace buffers hold, and the bytes each shader engine
   traces into over all of them. *)
let trace_slots = 32
let trace_bytes = 256 lsl 20

(* The trace buffers of a device made with [trace], and the memory under them:
   the windows in GPU memory the host reads through the BAR where the path has
   some with room, else in host memory, and the end words in host memory. The
   windows go in the GPU's memory first so that the trace unit's writes stay
   off the bus, which the traced work may be using; the cost is the host's
   uncached reads through the BAR, and BAR room [Mapped] memory may want. The
   host only reads the windows (Capability's [trace]), so they need neither
   the write-combining nor the HDP register that make [Bar] memory fit for
   [Mapped] memory. The trace unit writes only its windows
   ([Thread_trace.start] sets only registers), and only the [COPY_DATA] of a
   [Thread_trace.stop] the queue runs stores an end. Where that memory may
   lie, so that a trace whose stop never runs writes nothing else, is the
   path's to keep ([make]'s [trace]). The records go into [taken] before the
   path's call, so that an exception leaves them to [make]'s undo. *)
let trace_buffers ops (gpu : Abi.Gpu.t) taken =
  let engines = gpu.shader_engines * gpu.xccs in
  let window = trace_bytes / trace_slots in
  let n = window * trace_slots * engines in
  let b = ops.held () and e = ops.held () in
  taken := b :: e :: !taken;
  let made =
    (ops.alloc b Bar n || ops.alloc b Host n)
    && ops.alloc e Host (4 * trace_slots * engines)
  in
  let no_memory () =
    Error (strf "tracing: no memory for %d bytes of trace buffers" n)
  in
  (* A record the path did not fill has no host address to read. *)
  if not made then no_memory ()
  else
    match (mem_host b, mem_host e) with
    | Some buffers_host, Some ends_host ->
        let t =
          {
            Abi.Capability.buffers = mem_address b;
            buffers_host;
            window;
            slots = trace_slots;
            engines;
            ends = mem_address e;
            ends_host;
          }
        in
        Ok (Some (t, [ b; e ]))
    | _ -> no_memory ()

(* Makes the device's memory and queues, giving back what it took if one of them
   is refused. *)
let make (type m) ?measure ?(trace = false) ~word (p : m path) =
  if p.interrupt = 0 then
    invalid_arg "Rig_amd.make: the release's interrupt context is 0";
  if p.clock_hz < 1 then
    invalid_argf "Rig_amd.make: the clock's rate is %d Hz, expected at least 1"
      p.clock_hz;
  let count field n =
    if n < 1 then
      invalid_argf "Rig_amd.make: the GPU's %s is %d, expected at least 1"
        field n
  in
  count "xccs" p.gpu.xccs;
  count "shader_engines" p.gpu.shader_engines;
  count "compute_units" p.gpu.compute_units;
  count "scratch_slots" p.gpu.scratch_slots;
  let* () = supported p.gpu in
  let* measuring =
    match measure with
    | None -> Ok None
    | Some m -> Result.map Option.some (layouts p.gpu m)
  in
  let ops = ops p in
  let* () =
    if Option.is_some measuring then
      Result.map_error (fun why -> "measuring: " ^ why) (ops.stable_power ())
    else if trace then
      Result.map_error (fun why -> "tracing: " ^ why) (ops.stable_power ())
    else Ok ()
  in
  let taken = ref [] and queues = ref false and copy_launch = ref 0 in
  let state = ref 0 in
  (* Memory a queue the path could not stop may still read stays. The C
     state, which no queue reads, goes either way. *)
  let undo () =
    let stopped =
      (not !queues)
      ||
      match ops.stop ~fault:None with
      | `Stopped -> true
      | `Unknown -> false
      | exception Fault _ -> false
    in
    if !state <> 0 then destroy !state;
    if stopped then begin
      if !copy_launch <> 0 then free_launch !copy_launch;
      give_back_quietly !taken
    end
  in
  (* Memory goes into [taken] before the path's call, so that an exception
     leaves it to [undo]. *)
  let alloc_at place what n =
    let m = ops.held () in
    taken := m :: !taken;
    if ops.alloc m place n then Ok m
    else Error (strf "no memory for its %s" what)
  in
  let alloc = alloc_at Host in
  let waits64 = waits64 p and aql = reads_aql p.gpu in
  let open_device () =
    (* The word rig gave, in the device's mapping of rig's whole array of
       words: the path's first map of the array on the GPU makes it, and the
       others count against it. Where the path maps no host memory, or the
       word a caller gave lies outside the array, a word of the device's
       own, started at the given word's value, which rig frees once no
       queue waits on it. *)
    let word = Nativeint.to_int word in
    let start, bytes = Rig_edge_primitive.words () in
    let in_array = word >= start && word + 8 <= start + bytes in
    let mapped =
      match ops.map_host with
      | None -> None
      | Some _ when not in_array -> None
      | Some map ->
          let m = ops.held () in
          taken := m :: !taken;
          match map m start bytes with
          | Maps () -> Some m
          | Never | No_room -> None
    in
    let* word =
      match mapped with
      | Some m -> Ok (within m (word - start) word)
      | None ->
          let* own = alloc "timeline word" 8 in
          let* host = host_of "timeline word" own in
          copy_word host word;
          Ok own
    in
    let compute, copy, segment_bytes = Atomic.get first_sizes in
    let first_ring = first_ring p ~compute ~copy in
    let* segment = alloc "argument segment" segment_bytes in
    let* plane = alloc_at Host_read "argument plane" segment_bytes in
    let compute_kind = if aql then `Aql else `Pm4 in
    let* compute = alloc "compute ring" (first_ring compute_kind) in
    let* copy = alloc "copy ring" (first_ring `Sdma) in
    let* pointers = alloc "queue positions" pointers_bytes in
    let* stamps = alloc "stamp ring" stamps_bytes in
    let* stamps_host = host_of "stamp ring" stamps in
    zero stamps_host stamps_bytes;
    let* word_host = host_of "timeline word" word in
    let* segment_host = host_of "argument segment" segment in
    let* plane_host = host_of "argument plane" plane in
    let* pointers_host = host_of "queue positions" pointers in
    let* compute_host = host_of "compute ring" compute in
    let* copy_host = host_of "copy ring" copy in
    init_pointers p.gpu ~aql ~waves:p.waves pointers_host;
    (* A kernel of the driver's own, [find]'s object for the GPU's processor,
       written into memory of the device's: the memory and the kernel [name], or
       [None] where [find] holds none. *)
    let load what find name =
      let processor = Abi.Gpu.processor p.gpu in
      match find processor with
      | None -> Ok None
      | Some bin ->
          let refused why =
            strf "the %s kernel for %s does not load: %s" what processor why
          in
          let* co = Result.map_error refused (Code_object.of_string bin) in
          let k = Option.get (Code_object.kernel co name) in
          let* code = alloc (what ^ " code") (Code_object.size co) in
          let* host = host_of (what ^ " code") code in
          write_code host (Code_object.image co);
          Ok (Some (code, k))
    in
    (* The kernel the device copies with, where Copy_kernel holds one for the
       GPU's processor. rig_amd_ring.c runs a copy of 2 MiB or more within this
       device's Device memory with it, on the compute engine, and every other
       copy on SDMA, whose dispatch costs less. *)
    let* copy_code =
      let name = "copy_bytes" in
      let* loaded = load "copy" Copy_kernel.find name in
      let launch (code, k) =
        copy_launch :=
          c_launch_of p.gpu k ~base:(mem_address code) ~lds:p.lds name
      in
      Option.iter launch loaded;
      Ok (Option.map fst loaded)
    in
    let* traced = if trace then trace_buffers ops p.gpu taken else Ok None in
    (* The kernel whose wave stores the filter of its VMID, loaded where the
       device measures. *)
    let* filter_code =
      match measuring with
      | None -> Ok None
      | Some _ -> (
          match load "filter" Filter_kernel.find "filter" with
          | Ok None ->
              let processor = Abi.Gpu.processor p.gpu in
              Error (strf "measuring: no filter kernel for %s" processor)
          | loaded -> loaded)
    in
    let queue q kind ring =
      let at = mem_address pointers in
      (* A [queue] that raised may have made the queue. *)
      match
        p.queue kind ~ring:(mem_address ring) ~bytes:(first_ring kind)
          ~read:(at + read_at ~aql q)
          ~write:(at + write_at ~aql q)
      with
      | Ok doorbell ->
          queues := true;
          Ok doorbell
      | Error r -> Error (why r)
      | exception e ->
          queues := true;
          reraise e
    in
    let* compute_bell = queue 0 compute_kind compute in
    let* copy_bell = queue 1 `Sdma copy in
    (* The queues read none of the C state before a doorbell. *)
    let self = create () in
    state := self;
    set_memory self word_host (mem_address word);
    set_segment self segment_host (mem_address segment) segment_bytes;
    set_plane self plane_host (mem_address plane);
    (* The register a submission stores to once the device has given a
       region to another function ([dma]). *)
    Option.iter (set_hdp self) p.hdp;
    set_templates self p.gpu ~interrupt:p.interrupt ~waits64 ~aql;
    set_copy_launch self !copy_launch;
    (match (measuring, filter_code) with
    | Some (l, d), Some (code, k) ->
        let launch =
          c_launch_of p.gpu k ~base:(mem_address code) ~lds:p.lds "filter"
        in
        (* The samples start with SQ_WAVES's values, then SQ_WAVES_SAVED's
           ([guarded]). *)
        let waves = places (List.nth l.counters 0)
        and saved = places (List.nth l.counters 1) in
        Fun.protect
          ~finally:(fun () -> free_launch launch)
          (fun () ->
            set_counting self launch
              (programs p.gpu ~wgps:p.wgps l d)
              [| values l; values d; waves; saved |])
    | _ -> ());
    let ring q kind host bell id =
      set_ring self q host (first_ring kind) (p.most_ring kind)
        (pointers_host + write_at ~aql q)
        bell (ring_kind kind) id
    in
    ring 0 compute_kind compute_host compute_bell (mem_address compute);
    ring 1 `Sdma copy_host copy_bell (mem_address copy);
    if aql then set_descriptor self pointers_host (mem_address pointers);
    (* The values start after the word's: the device numbers on from it as
       an idle one would. *)
    renumber_device self (read_word self + 1);
    set_stamps self stamps_host (mem_address stamps) stamps_bytes p.clock_hz;
    let source = match p.clock with Source c -> c | Round_trip -> 0 in
    let* () =
      if set_clock self source then Ok ()
      else Error "the GPU's clock could not be read against the host's"
    in
    let rec g =
      {
        self;
        path = Type.Id.uid p.key;
        index = p.index;
        gpu = p.gpu;
        aql;
        lds = p.lds;
        waves = p.waves;
        hdp = p.hdp;
        mapped = p.combines && Option.is_some p.hdp;
        budget = p.budget;
        granules = p.granules;
        cache_bytes = p.cache_bytes;
        hang_ms = p.hang_ms;
        waits64;
        maps_host = Option.is_some ops.map_host;
        word = region 8 word;
        reaches = p.reaches;
        bus = p.bus;
        counters =
          (match measuring with
          | None -> []
          | Some (l, _) ->
              List.map (fun (c : Abi.Counter.t) -> (c.name, places c)) l.counters);
        capability =
          {
            gpu = p.gpu;
            clock_hz = p.clock_hz;
            compute =
              (if aql then Aql { scratch = (fun n -> scratch g n) } else Pm4);
            wgps = p.wgps;
            trace = Option.map fst traced;
          };
        guard = Lock.create ();
        growth = Lock.create ();
        live =
          Some
            {
              ops;
              own =
                Option.to_list copy_code
                @ Option.to_list (Option.map fst filter_code)
                @ [ pointers; stamps ] @ Option.to_list mapped
                @ Option.fold ~none:[] ~some:snd traced;
              compute = compute_kind;
              parts =
                [
                  {
                    id = mem_address segment;
                    mems = [ segment; plane ];
                    doorbell = 0;
                  };
                  {
                    id = mem_address compute;
                    mems = [ compute ];
                    doorbell = compute_bell;
                  };
                  {
                    id = mem_address copy;
                    mems = [ copy ];
                    doorbell = copy_bell;
                  };
                ];
              copy_launch = !copy_launch;
              scratch = { installed = None; pending = None; retired = [] };
            };
      }
    in
    Ok g
  in
  match open_device () with
  | Ok _ as g -> g
  | Error _ as e ->
      undo ();
      e
  | exception e ->
      (* The open's exception passes, whatever its cleanup raises. *)
      let bt = Printexc.get_raw_backtrace () in
      (try undo () with _ -> ());
      Printexc.raise_with_backtrace e bt

(* Work *)

external last : int -> int = "caml_rig_amd_last" [@@noalloc]

(* Timeline *)

external raise_word : int -> unit = "caml_rig_amd_raise"

(* What each sleep calls between its read of the word and the path's sleep,
   for the suites. *)
let before_sleep = Atomic.make ignore
let hold_sleeps f = Atomic.set before_sleep f

(* The path's count is read before the word, as an eventcount's: a release
   that moves the word after this read raises an interrupt, which either waits
   for the path's sleep or moves the count, as another domain's sleep took
   it. *)
let sleep g ~seen ~still_ms =
  let after = match g.live with Some l -> l.ops.interrupts () | None -> 0 in
  if read_word g.self = seen then begin
    (Atomic.get before_sleep) ();
    (live g).ops.sleep ~ms:still_ms ~after
  end

(* Growth

   A growth makes a larger argument segment and plane, or new queues of the
   path's on larger rings, each with positions of its own, and hands them to
   the C state, whose next room that needs them installs them at idle
   (rig_amd_ring.c's Growth). *)

external needed : int -> int * int * int = "caml_rig_amd_needed"

external hand : int -> int array -> int array -> int array -> bool
  = "caml_rig_amd_hand"

external growth_state : int -> int * int * int * int * int * int
  = "caml_rig_amd_growth"

external unhand : int -> int -> unit = "caml_rig_amd_unhand"

(* The bytes of memory a growth makes for [want] bytes: the first power of two
   from a page that holds twice them, so that growths come at doublings, and at
   most [most], a power of two of at least [want]. *)
let grown_bytes ?(most = max_int) want =
  let rec up n = if n >= 2 * want || n >= most then n else up (2 * n) in
  up 4096

(* The kinds of [l]'s queues, in the order of its rings. *)
let kinds l = [| (l.compute :> [ `Pm4 | `Aql | `Sdma ]); `Sdma |]

(* Destroys the queues and gives back the memory growths made, or the device
   opened with, that is neither installed nor handed: a replaced segment or
   queue, which no work reads as the device was idle when it was replaced and
   a queue read every packet up to its write position then, and what a growth
   handed that a later one replaced. Each stays in [l.parts] until its memory
   has gone, so that an exception leaves the rest for the next call or the
   stop, whose frees of memory gone already do nothing ([free_mem]). Its
   doorbell is cleared before its queue's retire, which none repeats. *)
let rec retire_parts ?(keep = []) g l =
  let s, c, k, s', c', k' = growth_state g.self in
  let held = keep @ [ s; c; k; s'; c'; k' ] in
  match List.find_opt (fun p -> not (List.mem p.id held)) l.parts with
  | None -> ()
  | Some p ->
      let bell = p.doorbell in
      p.doorbell <- 0;
      if bell <> 0 then l.ops.retire bell;
      List.iter give_back p.mems;
      l.parts <- List.filter (fun p' -> p' != p) l.parts;
      retire_parts ~keep g l

(* New memory for a growth, of each of [sizes]' bytes at its place, listed in
   [l.parts] as one part named by the first before anything else may raise,
   with its host addresses, or [Error n] for [n] bytes the path lacked, having
   given back what it took. Each memory goes into [taken] before the path's
   call, so that an exception before the part is listed gives back what the
   allocs took. *)
let spare l sizes =
  let taken = ref [] and listed = ref false in
  let rec take = function
    | [] -> Ok ()
    | (place, n) :: rest ->
        let m = l.ops.held () in
        taken := m :: !taken;
        if l.ops.alloc m place n then take rest else Error n
  in
  let list () =
    let* () = take sizes in
    let ms = List.rev !taken in
    let p = { id = mem_address (List.hd ms); mems = ms; doorbell = 0 } in
    l.parts <- p :: l.parts;
    listed := true;
    Ok (p, ms)
  in
  match list () with
  | Error n ->
      give_back_quietly !taken;
      Error n
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      if not !listed then (try give_back_quietly !taken with _ -> ());
      Printexc.raise_with_backtrace e bt
  | Ok (p, ms) ->
      let host m =
        match mem_host m with
        | Some h -> h
        | None ->
            raise (Fault "the host does not address the memory a growth made")
      in
      Ok (p, List.map host ms)

(* What a growth makes for queue [q] of kind [kind]: a ring of [bytes] bytes
   and positions of its own, at their host addresses, the positions' GPU
   address, and once [queue] made it, the queue's doorbell. *)
type made = {
  q : int;
  kind : [ `Pm4 | `Aql | `Sdma ];
  part : part;
  bytes : int;
  words : int;
  host : int;
  gpu : int;
}

(* The memory of a queue of kind [kind] on a ring of [bytes] bytes, its
   positions zeroed, or [Error bytes] for the bytes the path lacked. *)
let queue_memory (g : t) l q kind bytes =
  let* part, hosts = spare l [ (Host, bytes); (Host, pointers_bytes) ] in
  let words = List.nth hosts 0 and host = List.nth hosts 1 in
  let gpu = mem_address (List.nth part.mems 1) in
  init_pointers g.gpu ~aql:(kind = `Aql) ~waves:g.waves host;
  Ok { q; kind; part; bytes; words; host; gpu }

(* Makes the path's queue on [m], or is the path's refusal [Lacking] or
   [Full]. Raises [Fault] for another refusal. *)
let make_queue l m =
  let aql = m.kind = `Aql and at = if m.kind = `Sdma then 1 else 0 in
  match
    l.ops.queue m.kind ~ring:m.part.id ~bytes:m.bytes
      ~read:(m.gpu + read_at ~aql at)
      ~write:(m.gpu + write_at ~aql at)
  with
  | Ok bell ->
      m.part.doorbell <- bell;
      Ok ()
  | Error (Lacking _ | Full _) as e -> e
  | Error (Refused why) -> raise (Fault why)

(* A growth replaces what one handed and no room installed rather than add to
   it. Everything that can run short comes before the take-back, so that a
   growth short of anything leaves what one handed alone:
   1. its memory;
   2. its queues, but those the path answers [Full] for, as when the
      installed queue and a handed one hold the kind's slots;
   3. the take-back of the queues it replaces, which ran no work, and their
      destruction, as of a queue an install replaced;
   4. the queues answered [Full], in the slots step 3 freed, for which the
      path needs no memory ([queue] of [path]), so any refusal is a [Fault].
   A path that answers [Full] then holds at most two queues of a kind: the
   installed one and one other. *)
let grow g =
  Lock.protect g.growth @@ fun () ->
  let l = live g in
  retire_parts g l;
  let segment, compute, copy = needed g.self in
  if segment = 0 && compute = 0 && copy = 0 then Rig_edge.Grown
  else
    let memory =
      (* The segment's part, and the segment and its plane as [hand] takes
         them. *)
      let* s =
        if segment = 0 then Ok None
        else
          let n = grown_bytes segment in
          let* p, hosts = spare l [ (Host, n); (Host_read, n) ] in
          let host = List.nth hosts 0 and plane = List.nth hosts 1 in
          let plane_gpu = mem_address (List.nth p.mems 1) in
          Ok (Some (p, [| host; p.id; n; plane; plane_gpu |]))
      in
      let ring q want =
        if want = 0 then Ok None
        else
          let kind = (kinds l).(q) in
          let n = grown_bytes ~most:(l.ops.most_ring kind) want in
          Result.map Option.some (queue_memory g l q kind n)
      in
      let* c = ring 0 compute in
      let* k = ring 1 copy in
      Ok (s, List.filter_map Fun.id [ c; k ])
    in
    match memory with
    | Error n ->
        retire_parts g l;
        Short n
    | Ok (s, queues) -> (
        let rec make full = function
          | [] -> Ok full
          | m :: rest -> (
              match make_queue l m with
              | Ok () -> make full rest
              | Error (Full _) -> make (m :: full) rest
              | Error _ -> Error m.bytes)
        in
        match make [] queues with
        | Error n ->
            retire_parts g l;
            Short n
        | Ok full ->
            List.iter (fun m -> unhand g.self m.q) queues;
            let keep =
              List.map (fun m -> m.part.id) queues
              @ Option.to_list (Option.map (fun (p, _) -> p.id) s)
            in
            retire_parts ~keep g l;
            let again m =
              match make_queue l m with
              | Ok () -> ()
              | Error r -> raise (Fault (why r))
            in
            List.iter again full;
            let segment =
              match s with Some (_, a) -> a | None -> [| 0; 0; 0; 0; 0 |]
            in
            let ring q =
              match List.find_opt (fun m -> m.q = q) queues with
              | Some m ->
                  let at = if m.kind = `Sdma then 1 else 0 in
                  [|
                    m.words;
                    m.bytes;
                    m.host + write_at ~aql:(m.kind = `Aql) at;
                    m.part.doorbell;
                    m.part.id;
                  |]
              | None -> [| 0; 0; 0; 0; 0 |]
            in
            let desc =
              match List.find_opt (fun m -> m.kind = `Aql) queues with
              | Some m -> [| m.host; m.gpu |]
              | None -> [| 0; 0 |]
            in
            if not (hand g.self segment (Array.append (ring 0) (ring 1)) desc)
            then raise (Fault "no host memory for a growth's record");
            Grown)

let retire g =
  settle g;
  Lock.protect g.growth (fun () -> retire_parts g (live g))

(* Stop *)

(* A queue the path could not destroy may still run, so its memory stays and its
   own releases raise the word. A stop that raised, an asynchronous exception
   included, leaves the memory too, unless the path halted the GPU: no queue
   then writes memory outside it, so the word is raised and the memory goes
   back as at [`Stopped]. The exception then passes on, but for a [Fault]. *)
let halt g l ~fault =
  let stopped () =
    raise_word g.self;
    if l.copy_launch <> 0 then free_launch l.copy_launch;
    let st = l.scratch in
    let buffers = Option.to_list st.installed @ Option.to_list st.pending in
    List.iter give_back
      (List.map fst buffers
      @ List.map (fun r -> r.buffer) st.retired
      @ l.own
      @ List.concat_map (fun p -> p.mems) l.parts)
  in
  match l.ops.stop ~fault with
  | `Stopped -> stopped ()
  | `Unknown -> ()
  | exception Fault _ -> if l.ops.halted () then stopped ()
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      if l.ops.halted () then stopped ();
      Printexc.raise_with_backtrace e bt

(* The C state's run part goes whatever the path's stop answered, or if it
   raised: the queues read none of it. *)
let stop g ~fault =
  let l =
    Lock.protect g.guard @@ fun () ->
    let l = g.live in
    g.live <- None;
    l
  in
  match Option.iter (fun l -> halt g l ~fault) l with
  | () -> end_state g.self
  | exception e ->
      end_state g.self;
      reraise e

(* Tests *)

(* Runs the hook [what]'s [f]. The hooks read the run state, which the stop
   frees once it took [live] under the guard: they hold the guard over their
   read. *)
let hook g what f =
  Lock.guarded ("Rig_amd." ^ what) @@ fun () ->
  Lock.protect g.guard @@ fun () ->
  if Option.is_none g.live then
    invalid_argf "Rig_amd.%s: the device stopped" what;
  f ()

let renumber g v =
  hook g "renumber" @@ fun () ->
  let last = last g.self in
  if read_word g.self <> last then
    invalid_arg "Rig_amd.renumber: the device's work runs";
  if v - 1 < last then
    invalid_argf "Rig_amd.renumber: value %d, expected at least %d" v (last + 1);
  renumber_device g.self v

external placed : int -> int -> int * int = "caml_rig_amd_placed"

let ring g q =
  hook g "ring" @@ fun () ->
  let named (d : Rig_edge.queue) = d.name = q in
  match List.find_index named device_queues with
  | Some i -> placed g.self i
  | None -> invalid_argf "Rig_amd.ring: no queue %S" q

external segment_bytes : int -> int = "caml_rig_amd_segment_bytes"

let segment g = hook g "segment" @@ fun () -> segment_bytes g.self

let stale_filter g w =
  hook g "stale_filter" @@ fun () ->
  if g.counters = [] then
    invalid_arg "Rig_amd.stale_filter: the device measures no counters";
  set_stale_filter g.self w

let set_first_sizes ~compute ~copy ~segment =
  let sized n = n >= 4096 && n land (n - 1) = 0 in
  if not (sized compute && sized copy && sized segment) then
    invalid_argf
      "Rig_amd.set_first_sizes: %d, %d and %d bytes, expected powers of two \
       of at least 4096"
      compute copy segment;
  Atomic.exchange first_sizes (compute, copy, segment)
