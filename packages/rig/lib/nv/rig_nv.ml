(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Any domain may call any function, as the interface says. The C state is
   written by [make], then by [room] and [submit], which rig calls one at a
   time for each device, and by [grow]; [local] holds the device's lock while
   it grows the local memory, [grow] while it makes rings and channels, and
   [stop] while it drops the device's live state. The C state's own lock,
   [channels_mu] (rig_nv_stubs.h), is a leaf: no OCaml code runs while it is
   held, and no other lock is taken inside it.

   Every lock of the driver's and of its paths is a [Mutex] taken through
   [take_lock], which counts it among the locks its thread holds (rig_hold in
   rig_edge.h). Locks have ranks, in the order they nest: an image's, a
   device's local memory lock, a path's. A take of a lock whose rank is no
   higher than one its thread holds raises [Invalid_argument], having taken
   nothing, so no path lock is taken inside another, and no two threads
   wait for each other. Over PCI, an open holds rig.pci's lock of its GPUs
   around the path's locks, and the path holds a path lock around rig.pci's
   locks of memory. The capability's [local] and the paths' openers check
   the count as they start, as rig's calls do, so a call of theirs from a
   signal handler, finaliser or Gc.Memprof callback inside one of these
   locks raises before it changes anything.

   A path holds its lock across waits of the hardware's: the GSP's RPCs,
   the RM's opens of clients and GPUs, its range counts. A call of rig's from
   a callback during one raises, since those waits must see their state
   whole and cannot end early.

   References:
   - NVIDIA's open-gpu-kernel-modules, releases 570.144, 580, 610, 615 and 620:
     the RM's classes and controls in src/common/sdk/nvidia/inc (cl0080.h,
     cl2080.h, cla06c.h, clc36f.h, cl83de.h, ctrl2080gr.h, ctrl2080perf.h,
     ctrl83debug.h, ctrlc36f.h, nvos.h), and nvstatuscodes.h.
   - NVIDIA's open-gpu-doc: manuals/ampere/ga100/dev_pbdma.ref.txt (GPFIFO
     entries, semaphores, RELEASE_WFI) and dev_ram.ref.txt (USERD, the
     doorbell). *)

module D = Defs
module Abi = Rig_nv_abi
module Template = Abi.Template
module Method = Abi.Method
module Cubin = Abi.Cubin
module Launch = Abi.Launch

let strf = Printf.sprintf
let invalid_argf fmt = Printf.ksprintf invalid_arg fmt
let ( let* ) = Result.bind

exception Fault of string

(* Locks *)

external reraise : exn -> 'a = "%reraise"

(* The rank of the last lock of the driver's the calling thread took, [-1]
   for none, and its change. *)
external held_rank : unit -> (int[@untagged])
  = "caml_rig_nv_rank_byte" "caml_rig_nv_rank"
[@@noalloc]

external set_rank : (int[@untagged]) -> unit
  = "caml_rig_nv_set_rank_byte" "caml_rig_nv_set_rank"
[@@noalloc]

(* A lock, its rank, and the rank its holder held before it took it. *)
type lock = { mutex : Mutex.t; rank : int; mutable below : int }

let image_rank = 0
let local_rank = 1
let path_rank = 2
let ranked rank = { mutex = Mutex.create (); rank; below = -1 }

let refused () =
  invalid_arg
    "Rig_nv: a lock taken inside one of its rank or a later one: a call \
     from a signal handler, finaliser or Gc.Memprof callback skipped its \
     check, or a path took a lock inside one of its own"

(* [take_lock l] takes [l], counted from before the take, so that a signal
   handler that runs inside a contended take sees it held. A thread that
   holds a lock of [l]'s rank or a later one, [l] included, raises having
   taken nothing. An exception that ends the take, such as one a handler
   raised, gives the count back first. *)
let take_lock l =
  if held_rank () >= l.rank then refused ();
  Rig_edge_primitive.hold ();
  match Mutex.lock l.mutex with
  | () ->
      l.below <- held_rank ();
      set_rank l.rank
  | exception e ->
      Rig_edge_primitive.unhold ();
      reraise e

(* Gives [l] back, then its count, with nothing between that allocates or
   polls. *)
let give_lock l =
  set_rank l.below;
  Mutex.unlock l.mutex;
  Rig_edge_primitive.unhold ()

(* [l] is taken as the last step before the handler and given back as the
   first step of both exits, where nothing allocates or polls, so an
   exception anywhere in [f], an asynchronous one too, leaves it free and
   the count right. *)
let protect l f =
  take_lock l;
  match f () with
  | x ->
      give_lock l;
      x
  | exception e ->
      give_lock l;
      reraise e

(* [try_protect l f] takes [l] as [take_lock] does, but answers [false],
   having taken nothing, where the take would wait or raise. *)
let try_protect l f =
  if held_rank () >= l.rank then false
  else begin
    Rig_edge_primitive.hold ();
    match Mutex.try_lock l.mutex with
    | false ->
        Rig_edge_primitive.unhold ();
        false
    | exception e ->
        Rig_edge_primitive.unhold ();
        reraise e
    | true -> (
        l.below <- held_rank ();
        set_rank l.rank;
        match f () with
        | () ->
            give_lock l;
            true
        | exception e ->
            give_lock l;
            reraise e)
  end

(* A function a caller outside rig makes, and that may take a lock, runs as
   [guarded fn f]: inside a lock it raises having done nothing, and otherwise
   it runs [f] with the thread's signals blocked, which only the driver's
   waits unblock. *)
let guarded fn f =
  if Rig_edge_primitive.holds () <> 0 then
    invalid_arg
      (fn
     ^ ": called from a signal handler, finaliser or Gc.Memprof callback \
        inside a lock of the calling thread's");
  Rig_edge_primitive.mask ();
  match f () with
  | r ->
      Rig_edge_primitive.unmask ();
      r
  | exception e ->
      Rig_edge_primitive.unmask ();
      reraise e

module Lock = struct
  type t = lock

  let create () = ranked path_rank
  let protect = protect
  let try_protect = try_protect
  let guarded = guarded
end

(* Paths *)

type params =
  (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t

type refusal = Lacking of string | Timed_out of string | Refused of string

type rm = {
  release : int;
  client : int;
  alloc : parent:int -> int -> params option -> (int, refusal) result;
  token : int -> (int, refusal) result;
  schedule : int -> params -> (unit, refusal) result;
  promote : int -> params -> (unit, refusal) result;
  boost : int -> (unit, refusal) result;
  sm_errors : int -> params -> (unit, refusal) result;
  mmu_faults : int -> params -> (unit, refusal) result;
  preempt : int -> params -> (unit, refusal) result;
  disable : int -> params -> (unit, refusal) result;
  reset : int -> (unit, refusal) result;
  free : (parent:int -> int -> (unit, refusal) result) option;
}

type gpu = {
  channel_class : int;
  compute_class : int;
  copy_class : int;
  sm_version : int;
  gpcs : int;
  tpcs_per_gpc : int;
  sms_per_tpc : int;
  warps_per_sm : int;
}

type 'm memory = { address : int; host : int option; handle : int; data : 'm }
type place = Gpu | Bar | Host
type clock = Source of int | Registers of int

type 'm path = {
  key : 'm Type.Id.t;
  index : int;
  rm : rm;
  device : int;
  subdevice : int;
  vaspace : int;
  gpu : gpu;
  budget : int;
  available : unit -> int;
  granules : (int * int) list;
  cache_bytes : int option;
  compute_units : int option;
  doorbell : int;
  flush : int option;
  combines : bool;
  alloc : place -> int -> 'm memory option;
  map_host : (int -> int -> 'm memory option Rig_edge.mapping) option;
  reaches : int -> bool;
  map_peer : 'm memory -> 'm memory option Rig_edge.mapping;
  free : 'm memory -> unit;
  bus : string option;
  dma : 'm memory -> fn:string -> (Rig_edge.dma, string) result;
  register : int -> (unit, string) result;
  unregister : int -> (unit, string) result;
  check : unit -> unit;
  hang_ms : int option;
  out_engine : int option;
  clock : clock;
  stop : unit -> [ `Stopped | `Unknown ];
}

let is_gpu ~vendor ~class_ = vendor = 0x10de && class_ lsr 16 = 0x03

(* GPU addresses. Ring segments, launch descriptors and semaphores lie below
   2^40: a GPFIFO entry holds 40 bits of a segment's address (clc56f.h,
   GP_ENTRY1_GET_HI 7:0), and a semaphore method and a descriptor's release
   40 bits of theirs (SEM_ADDR_HI_OFFSET 7:0; clc9c0qmd.h,
   RELEASE0_ADDRESS_UPPER 807:800). Kernels see their local and shared memory
   through windows in two slots of [window_slot] bytes below 2^40, the local one
   first. Each starts on 4 GiB, as Hopper's shared window must, and spans less:
   Mesa's NVK places the two 16 MiB apart (nvk_cmd_dispatch.c). *)
let semaphore_limit = 1 lsl 40
let window_slot = 4 lsl 30
let windows = semaphore_limit - (2 * window_slot)
let local_window = windows
let shared_window = windows + window_slot

(* Where a path's memory must lie: memory the host addresses, where the device
   places its own words, rings and descriptors, below the windows; Device
   memory anywhere outside them. *)
type reach = Below_windows | Outside_windows

let reach_of = function
  | Gpu -> Outside_windows
  | Host | Bar -> Below_windows

(* The memory [m] of [n] bytes a path answered, where every path's interface
   promises it lies. *)
let placed reach n = function
  | Some (m : _ memory) as r ->
      let last = m.address + n in
      (match reach with
      | Below_windows -> assert (last <= windows)
      | Outside_windows ->
          assert (last <= windows || m.address >= semaphore_limit));
      r
  | None -> None

let path_alloc (p : _ path) kind n = placed (reach_of kind) n (p.alloc kind n)

(* Constants *)

let page = 4096

(* Both paths place each region on a page of at least 4 KiB: the RM path at
   addresses aligned to its page ([Rig_nv_nvidia]), the PCI path in its GPU
   space ([Rig_pci.Memory.alloc]). *)
let region_alignment = page

(* The device's own words: a timeline word, used where the path maps no host
   memory, then the channels' join words, as rig_nv_stubs.h's JOIN_GPU lays them
   out, then the word the copy out channel releases (OUT_GPU). *)
let words_bytes = 8 * 4
let out_word_at = 8 * 3

(* The bytes, from a 64 KiB boundary of rig's array of words, that the device
   maps to reach its word there: whole pages on every host. *)
let chunk = 1 lsl 16

(* Each channel's ring holds [entries] entries at open, and its segment ring
   [segment_bytes] bytes, both powers of two. A submission's launches and
   copies take ring entries only to close the driver's segments: at most a
   segment ring's bytes, which lie below the windows, so at most 2^39, the
   largest power of two there; and an entry for each [SEGMENT_BYTES_MAX / 2]
   of them, 2^22 - 2 bytes (rig_nv_ring.c's [segment_closes]), 2^17 entries,
   with 3 more each channel takes. [entries] holds them, so only Words make
   a device's channels anew. *)
let entries = 1 lsl 18
let segment_bytes = 1 lsl 20

(* The most values in flight, a power of two: each holds a slot of the stamp
   ring, one per value modulo their number (rig_nv_stubs.h's Times), and a
   mark of each channel it uses. A slot is three records of 16 bytes. *)
let slots = 1 lsl 15
let stamps_bytes = slots * 48

(* The compute channel's launch ring holds [launch_bytes] bytes of launches'
   descriptors and banks, a power of two: a launch takes about 1 KiB. *)
let launch_bytes = 1 lsl 20

(* The copy out channel's ring holds [out_entries] entries, and its segment ring
   [out_segment_bytes] bytes, both powers of two. A copy out takes an entry and
   its words, about 50 bytes a row of its parts' runs and a box's 2^32 - 1 rows;
   one that exceeds them releases what it wrote and waits for the channel to
   free room (rig_nv_ring.c's Copying out). *)
let out_entries = 1 lsl 10
let out_segment_bytes = 1 lsl 18

(* rig_nv_stubs.h's templates, by index. *)
let t_acquire = 0
let t_release = 1
let t_copy_release = 2
let t_copy = 3
let t_local = 4
let t_setup = 5
let t_setup_copy = 6
let t_invalidate = 7
let t_idle = 8
let t_schedule = 9
let t_stamp = 10
let t_copy_stamp = 11
let t_fill = 12
let t_fill_bytes = 13
let t_box = 14

(* rig_nv_stubs.h's launch values, by slot: the grid's sizes along X, Y and Z,
   the group's, bank 0's address, the next descriptor's, the dynamic shared
   memory, and the address and value of the release of a launch that ends a
   submission. *)
let v_grid_x = 0
let v_block_x = 3
let v_bank0 = 6
let v_next = 7
let v_shared = 8
let v_word = 9
let v_value = 10

(* The sizes in the order of rig_nv_stubs.h's launch limits. *)
let dims = Abi.Qmd.[ Grid X; Grid Y; Grid Z; Block X; Block Y; Block Z ]

(* A published local memory is one word: bit 0 clear, the number of its
   address's 4 KiB page in the [local_page_bits] bits above, which hold the 49
   bits of an address the local memory methods take (clc7c0.h,
   SET_SHADER_LOCAL_MEMORY_A_ADDRESS_UPPER 16:0), and its bytes per cluster in
   units of 32 KiB above them; 0 for none. The submission that takes it leaves 1
   in its place. *)
let local_page_shift = 12
let local_page_bits = 37
let local_unit_shift = 15

let local_word address ~per_tpc =
  assert (address land ((1 lsl local_page_shift) - 1) = 0);
  assert (address lsr local_page_shift < 1 lsl local_page_bits);
  assert (
    per_tpc lsr local_unit_shift < 1 lsl (Sys.int_size - 2 - local_page_bits));
  ((per_tpc lsr local_unit_shift) lsl (1 + local_page_bits))
  lor ((address lsr local_page_shift) lsl 1)

(* The multiprocessors whose errors the RM reports, at most. *)
let sm_errors =
  let _, _, n = D.Sm_error_states.sm_error_state_array in
  n

(* The C state *)

external create : int -> int -> int -> int -> int -> int = "caml_rig_nv_create"
[@@noalloc]

external destroy : int -> unit = "caml_rig_nv_destroy" [@@noalloc]

external set_channels : int -> int -> int array -> unit
  = "caml_rig_nv_channels"
[@@noalloc]

external set_rm_frees : int -> bool -> unit = "caml_rig_nv_rm_frees" [@@noalloc]

external channels_record : int -> int array -> int
  = "caml_rig_nv_channels_record"
[@@noalloc]

external hand_channels : int -> int -> unit = "caml_rig_nv_hand_channels"
[@@noalloc]

external set_joins : int -> int -> unit = "caml_rig_nv_joins" [@@noalloc]

external channels_state : int -> int * int = "caml_rig_nv_channels_state"

external free_channels : int -> unit = "caml_rig_nv_channels_free"
[@@noalloc]

external set_segments : int -> int -> int -> int -> int -> unit
  = "caml_rig_nv_segments"
[@@noalloc]

external set_doorbell : int -> int -> unit = "caml_rig_nv_doorbell" [@@noalloc]
external set_stamps : int -> int -> int -> int -> int -> bool
  = "caml_rig_nv_stamps"

external set_clock : int -> int -> int -> bool = "caml_rig_nv_clock"

external set_launches : int -> int -> int -> int -> bool -> unit
  = "caml_rig_nv_launches"
[@@noalloc]

external set_template : int -> int -> string -> string -> unit
  = "caml_rig_nv_template"

external set_entry : int -> int -> int -> unit = "caml_rig_nv_entry" [@@noalloc]
external set_flush : int -> int -> unit = "caml_rig_nv_bar" [@@noalloc]
external flush_bar : int -> unit = "caml_rig_nv_flush" [@@noalloc]
external zero : int -> int -> unit = "caml_rig_nv_zero" [@@noalloc]
external copy_word : int -> int -> unit = "caml_rig_nv_copy_word" [@@noalloc]

external exchange_local : int -> int -> int = "caml_rig_nv_exchange_local"
[@@noalloc]

external entered : int -> int = "caml_rig_nv_entered" [@@noalloc]
external owe_invalidate : int -> unit = "caml_rig_nv_owe_invalidate" [@@noalloc]
external read_word : int -> int = "caml_rig_nv_signaled" [@@noalloc]

external notification : int -> int -> int = "caml_rig_nv_notification"
[@@noalloc]

external new_launch : string array -> int array -> nativeint
  = "caml_rig_nv_launch"

external free_launch : nativeint -> unit = "caml_rig_nv_launch_free" [@@noalloc]

external free_launches : nativeint list -> unit = "caml_rig_nv_launches_free"
[@@noalloc]

external needed : int -> int array = "caml_rig_nv_needed"

external hand : int -> int -> int -> int -> int -> bool -> int
  = "caml_rig_nv_hand_bytecode" "caml_rig_nv_hand"
[@@noalloc]

external retired : int -> int -> int = "caml_rig_nv_retired" [@@noalloc]
external rings_retired : int -> bool = "caml_rig_nv_retiring" [@@noalloc]

external install_kernels : int -> nativeint -> nativeint -> int -> string -> unit
  = "caml_rig_nv_kernels"
[@@noalloc]

external set_out : int -> int array -> bool = "caml_rig_nv_out"
external raise_word : int -> unit = "caml_rig_nv_raise" [@@noalloc]
external ended : int -> bool = "caml_rig_nv_ended" [@@noalloc]
external end_state : int -> bool -> unit = "caml_rig_nv_end" [@@noalloc]

(* RM parameters *)

external get16 : params -> int -> int = "%caml_bigstring_get16"
external get32 : params -> int -> int32 = "%caml_bigstring_get32"
external get64 : params -> int -> int64 = "%caml_bigstring_get64"
external set16 : params -> int -> int -> unit = "%caml_bigstring_set16"
external set32 : params -> int -> int32 -> unit = "%caml_bigstring_set32"
external set64 : params -> int -> int64 -> unit = "%caml_bigstring_set64"

let params n =
  let p = Bigarray.Array1.create Bigarray.char Bigarray.c_layout n in
  Bigarray.Array1.fill p '\000';
  p

let get p (at, n) =
  match n with
  | 1 -> Char.code (Bigarray.Array1.get p at)
  | 2 -> get16 p at
  | 4 -> Int32.to_int (get32 p at) land 0xffff_ffff
  | 8 -> Int64.to_int (get64 p at)
  | n -> invalid_argf "Rig_nv.get: a field of %d bytes" n

let set p (at, n) v =
  match n with
  | 1 -> Bigarray.Array1.set p at (Char.unsafe_chr (v land 0xff))
  | 2 -> set16 p at (v land 0xffff)
  | 4 -> set32 p at (Int32.of_int v)
  | 8 -> set64 p at (Int64.of_int v)
  | n -> invalid_argf "Rig_nv.set: a field of %d bytes" n

(* Element [i] of the array field (offset, bytes of an element, elements), and
   the field [f] of that element. *)
let elt (at, n, _) i = (at + (i * n), n)
let elt_field (at, n, _) i (f, fn) = (at + (i * n) + f, fn)
let bits (lo, n) v = (v land ((1 lsl n) - 1)) lsl lo

(* Devices *)

(* A local memory the GPU's work no longer uses once the device reached [until],
   the value of the last submission that entered the compute channel before its
   replacement was published. *)
type 'm retired = { mem : 'm memory; mutable until : int }

(* A ring a growth makes, listed before the path's call so that its memory is
   reachable from what stop frees as the path returns it: [None] until
   then. *)
type 'm ring = { mutable ring : 'm memory option }

(* A set of the device's two channels: the GPU address of their rings, by
   which rig_nv_stubs.h's struct channels names them; each ring's entries;
   the Pinned memory of their rings and USERDs, and of their error
   notifiers; their group, whose context they share; the debugger, which
   reads the compute engine's errors; the channels, compute's first; and the
   C record of a set a growth handed, 0 until then and for the set made at
   open. The RM fixes a ring's entries when it allocates its channel, so a
   ring grows as a new set. *)
type 'm channels = {
  id : int;
  entries : int array;
  block : 'm memory;
  notifiers : 'm memory array;
  group : int;
  debugger : int;
  handles : int array;
  record : int;
}

(* The copy out channel: its channel group, of its own, on the path's
   [out_engine]; the channel; and the memory of its ring and USERD, its error
   notifier and its segment ring. A copy out that exceeds its rings waits for
   room, so it never grows. *)
type 'm out = {
  out_group : int;
  out_channel : int;
  out_memory : 'm memory list;
}

(* What only a running device uses. The handle outlives the device in its
   properties, so stop drops it. *)
type 'm live = {
  path : 'm path;
  error_names : (int * string) list;
  owned : 'm memory list;
  out : 'm out option; (* none where the device copies out on its queues *)
  mutable rings : 'm ring list;
      (* the rings growths made, under [local_lock], until the device retired
         them and its word passed their work (rig_nv_stubs.h) *)
  release : (module D.RELEASE);
  mutable sets : 'm channels list;
      (* the sets of channels, the newest first, under [local_lock]: the one
         installed, the one handed, and those not yet given back *)
  mutable per_thread : int; (* under [local_lock], as the fields below *)
  mutable local_published : 'm memory option;
  mutable local_retired : 'm retired list;
  mutable needs : int ref list;
      (* the cells of what the local memory serves, each a thread's bytes as
         [per_thread] counts them: an image's, which its unload zeroes without
         the lock, and the capability's *)
}

(* A device: its facts, what [peer] uses for the life of the process, and its
   live state. *)
type 'm dev = {
  self : int;
  arch : string;
  budget : int;
  granules : (int * int) list;
  cache_bytes : int option;
  compute_units : int option;
  hang_ms : int option;
  maps_host : bool;
  mapped : bool; (* whether it offers [Bar] memory as [Mapped] memory *)
  key : 'm Type.Id.t;
  index : int;
  reaches : int -> bool; (* the path's *)
  bus : string option; (* the path's *)
  capability : Abi.Gpu.t;
  word : 'm reg; (* kept, with the C state, for the process *)
  local_lock : lock;
      (* held by [grow_local], [shrink], [grow] and the retirement of rings, and
         by stop over [live] *)
  asked : int ref; (* the need of the capability's [local], never zeroed *)
  mutable live : 'm live option; (* [None] once stop began *)
}

(* A region holds what frees it, the path's [free], so that a free after stop
   needs nothing of the device. Its memory is the path's answer to the call
   that made it, [None] until that call returns or if it made nothing: the
   region is made before the call ([answer]), and the driver hands out only
   regions whose path made memory. *)
and 'm reg = {
  dev : 'm dev;
  mutable mem : 'm memory option;
  free : 'm memory -> unit;
  bytes : int;
}

type t = T : 'm dev -> t

type region = R : 'm reg -> region

let key : t Type.Id.t = Type.Id.make ()

(* Facts *)

(* The architecture of SM version [v]: its major and minor numbers, but for
   Blackwell's 0xa04, which is sm_120. *)
let arch_of v =
  if v = 0xa04 then "sm_120"
  else
    let minor = v land 0xff in
    strf "sm_%d%d"
      ((v lsr 8) land 0xff)
      (if minor > 0xf then minor lsr 4 else minor)

(* The SASS version of SM version [v], as cubins state it: major and minor in
   one byte each nibble. *)
let sass_of v = ((v land 0xf00) lsr 4) lor (v land 0xf)

(* The logical queues: the writer preserves each queue's order across its
   choices of hardware channel. *)
let queues =
  Rig_edge.
    [
      { name = "COMPUTE:0"; runs = [ Words; Launch ] };
      { name = "COPY:0"; runs = [ Words; Copy ] };
    ]

(* Its channels wait on any 64-bit word the device maps, whoever writes it. *)
let waits = { Rig_edge.stores = true; hosts = true }

let capability (T d) = d.capability

let facts (T d) =
  {
    Rig_edge.arch = d.arch;
    budget = d.budget;
    queues;
    copy_engine = Some 1;
    completion = Store;
    waits;
    may_block = false;
    hang_ms = d.hang_ms;
    maps_host = d.maps_host;
    host_addresses = false;
    mapped = d.mapped;
    alignment = region_alignment;
    granules = d.granules;
    cache_bytes = d.cache_bytes;
    compute_units = d.compute_units;
    counters = [];
    capability = Abi.declare d.capability;
    word = R d.word;
    bus = d.bus;
    edge = Nativeint.of_int d.self;
  }

(* [each f xs] is [f x] for each of [xs] in turn, whatever one raises: the
   first exception passes on once the last has run. A path that fails to take
   back memory keeps it, and its [Fault] so reaches rig, which loses the
   device for it. *)
let each f xs =
  let first = ref None in
  List.iter
    (fun x ->
      match f x with
      | () -> ()
      | exception e ->
          if Option.is_none !first then
            first := Some (e, Printexc.get_raw_backtrace ()))
    xs;
  Option.iter (fun (e, bt) -> Printexc.raise_with_backtrace e bt) !first

(* [d]'s live state. rig calls nothing that uses it after stop. *)
let live d =
  match d.live with
  | Some l -> l
  | None -> invalid_arg "Rig_nv: the device was stopped"

(* The path's report of the GPU's memory, out of the budget it gave. *)
let capacity (T d) =
  Some { Rig_edge.total = d.budget; free = (live d).path.available () }

(* Local memory *)

(* The published local memory's word [x] says a submission took it iff its bit 0
   is set. *)
let taken x = x land 1 = 1

(* Frees the retired local memories no work uses, those whose [until] is
   reached, one at a time: each leaves the list before its free, so an exception
   leaves the rest for the next call. *)
let rec retire_local d l =
  let seen = read_word d.self in
  match List.find_opt (fun r -> r.until <= seen) l.local_retired with
  | None -> ()
  | Some r ->
      l.local_retired <- List.filter (fun r' -> r' != r) l.local_retired;
      l.path.free r.mem;
      retire_local d l

(* What [publish] stores if a submission placed the memory it replaces: that
   memory retired, its [until] to be set, and the retired list it heads. The
   caller makes it before the path's allocation of the new memory. *)
let retiring l =
  match l.local_published with
  | Some p ->
      let r = { mem = p; until = max_int } in
      Some (r, r :: l.local_retired)
  | None -> None

(* Makes [m], whose word is [packed], the memory the next submission on the
   compute channel places, [None] for none, with [ahead] made by [retiring]: the
   memory it replaces, if no submission placed it, for the caller to free. One a
   submission placed goes once the device reaches [entered] read after the
   exchange. The callers allocate nothing between the path's answer [m] and the
   exchange, nor does [publish] before it, so no finaliser or Memprof callback
   raises there and leaves [m] in no list. *)
let publish d l m packed ahead =
  let replaced = l.local_published in
  let x = exchange_local d.self packed in
  let u = entered d.self in
  l.local_published <- m;
  match ahead with
  | Some (r, retired) when taken x ->
      r.until <- u;
      l.local_retired <- retired;
      None
  | Some _ | None -> replaced

(* The largest of the needs of [l]'s cells, 0 for none. *)
let live_need l = List.fold_left (fun n r -> Int.max n !r) 0 l.needs

(* [l]'s cells as they stand once the cell [need] rises: a cell is listed from
   its first rise, when the cells unloads zeroed leave the list. *)
let listing l need =
  if !need > 0 then l.needs else need :: List.filter (fun r -> !r > 0) l.needs

type served = Served | Stopped | Short of int | Failed of string

(* Makes the local memory serve kernels whose threads need [n] bytes each, and
   raises the cell [need] of what asks to their share: [Short bytes] if the GPU
   has no memory for the [bytes] that takes, [Failed why] if the path fails to
   allocate it, either raising nothing. A free's [Fault] passes on, once the
   local memory is whole. *)
let grow_local d need n =
  protect d.local_lock @@ fun () ->
  match d.live with
  | None -> Stopped
  | Some l -> (
      retire_local d l;
      let m = Abi.Local_memory.make d.capability n in
      if m.per_thread <= l.per_thread then begin
        if m.per_thread > !need then begin
          l.needs <- listing l need;
          need := m.per_thread
        end;
        Served
      end
      else
        let needs = listing l need and ahead = retiring l in
        match path_alloc l.path Gpu m.bytes with
        | exception Fault why -> Failed why
        | None -> Short m.bytes
        | Some mem as fresh ->
            let packed = local_word mem.address ~per_tpc:m.per_tpc in
            let replaced = publish d l fresh packed ahead in
            l.per_thread <- m.per_thread;
            l.needs <- needs;
            need := m.per_thread;
            Option.iter l.path.free replaced;
            Served)

(* Replaces the local memory with one that serves the largest need of [d]'s
   cells, or withdraws it for none, once the reached retired ones went. Where
   the GPU has no memory for the smaller one, the larger stays. *)
let shrink d =
  match d.live with
  | None -> ()
  | Some l ->
      retire_local d l;
      let n = live_need l in
      if n < l.per_thread then begin
        let ahead = retiring l in
        let replaced =
          if n = 0 then begin
            let replaced = publish d l None 0 ahead in
            l.per_thread <- 0;
            replaced
          end
          else
            let m = Abi.Local_memory.make d.capability n in
            match path_alloc l.path Gpu m.bytes with
            | None -> None
            | Some mem as fresh ->
                let packed = local_word mem.address ~per_tpc:m.per_tpc in
                let replaced = publish d l fresh packed ahead in
                l.per_thread <- m.per_thread;
                replaced
        in
        Option.iter l.path.free replaced
      end

(* Retired rings *)

(* Gives back the ring at the GPU address [a], which no work uses. It leaves
   [rings] just before its free, with nothing allocated between. *)
let drop_ring l a =
  let at r = match r.ring with Some m -> m.address = a | None -> false in
  match List.find_opt at l.rings with
  | Some ({ ring = Some m; _ } as r) ->
      l.rings <- List.filter (fun r' -> r' != r) l.rings;
      l.path.free m
  | Some { ring = None; _ } | None -> ()

(* Gives back the rings the device retired whose work its word passed. *)
let rec retire_rings d l =
  match retired d.self (read_word d.self) with
  | 0 -> ()
  | a ->
      drop_ring l a;
      retire_rings d l

(* Retired channels *)

let why = function Lacking why | Timed_out why | Refused why -> why

(* Whether the RM freed its object [h] under [parent]: [false] if it refused,
   or frees no object. The path's [Fault] passes on. *)
let freed (p : _ path) ~parent h =
  match p.rm.free with
  | None -> false
  | Some free -> Result.is_ok (free ~parent h)

(* Whether the path ended its registration of the channel [ch]. The path's
   [Fault] passes on. *)
let unregistered (p : _ path) ch = Result.is_ok (p.unregister ch)

(* A step that gives back something the device took: an RM object or a
   channel's registration, whose step answers whether it went back; memory,
   which an RM object or a registration kept may still name; or host state,
   which none names. *)
type undo =
  | Object of (unit -> bool)
  | Memory of (unit -> unit)
  | Host of (unit -> unit)

(* A step that gives back the memory [cell] holds once: the cell lets go of it
   before the path's free, as a region does ([free]). *)
let held_memory (p : _ path) cell =
  Memory
    (fun () ->
      match !cell with
      | None -> ()
      | Some m ->
          cell := None;
          p.free m)

(* Runs each step of [undo] in turn, whatever one raises, and the first
   exception passes on once the last has run ([each]). Memory goes back only
   if every object and registration before it went back: the GPU may still
   read memory one the RM kept names. Answers whether every step went
   back. *)
let give_back undo =
  let kept = ref false in
  let step = function
    | Object f -> (
        match f () with
        | true -> ()
        | false -> kept := true
        | exception e ->
            kept := true;
            reraise e)
    | Memory f -> if not !kept then f ()
    | Host f -> f ()
  in
  each step undo;
  not !kept

(* Gives back the set [s]: its channels, their C record, then their memory,
   which the GPU no longer reads once the RM freed them; a set the RM did not
   free keeps its memory. *)
let drop_channels l s =
  let p = l.path in
  let unregister ch = Object (fun () -> unregistered p ch) in
  let free h = Object (fun () -> freed p ~parent:p.device h) in
  let memory m = Memory (fun () -> p.free m) in
  let steps =
    List.map unregister (Array.to_list s.handles)
    @ [
        free s.debugger;
        free s.group;
        Host (fun () -> if s.record <> 0 then free_channels s.record);
      ]
    @ List.map memory (s.block :: Array.to_list s.notifiers)
  in
  ignore (give_back steps : bool)

(* Gives back the sets of channels neither installed nor handed. No work
   uses them: a room installs a set once the device reached every value
   submitted, and a set replaced before its install ran nothing. Where the
   path's RM frees no object, they stay until the device stops. *)
let retire_channels d l =
  match l.sets with
  | [] | [ _ ] -> ()
  | _ when Option.is_none l.path.rm.free -> ()
  | sets ->
      let installed, handed = channels_state d.self in
      let kept s = s.id = installed || s.id = handed in
      let left, dropped = List.partition kept sets in
      l.sets <- left;
      each (drop_channels l) dropped

(* Whether the device may hold retired rings, channels or local memories, read
   without the local lock. *)
let retirable d l =
  let channels =
    Option.is_some l.path.rm.free && List.compare_length_with l.sets 1 > 0
  in
  rings_retired d.self || channels || not (List.is_empty l.local_retired)

(* Gives back the rings, channels and local memories the device retired that no
   work uses, under the local lock. *)
let release d l =
  retire_rings d l;
  retire_channels d l;
  retire_local d l

(* An allocation's [release], where no growth holds the local lock. What it
   skips goes at a later allocation or retire, rings and channels at a ring's
   growth too, and local memories at an entry or a [local] call. The closure is
   made only when there is something to give back, so the call allocates nothing
   otherwise. *)
let retire_all d l =
  if retirable d l then
    ignore (try_protect d.local_lock (fun () -> release d l) : bool)

let local d n =
  guarded "Rig_nv_abi.Gpu.local" @@ fun () ->
  match grow_local d d.asked n with
  | Served -> Ok ()
  | Stopped -> Error "the device is stopped"
  | Short bytes ->
      Error (strf "no GPU memory for %d bytes of local memory" bytes)
  | Failed why -> Error why

(* Templates *)

(* [t]'s patches as rig_nv_stubs.c reads them: five little-endian 64-bit words
   each, its byte, bits, slot, addition and shift. *)
let patches (t : Template.t) =
  let b = Buffer.create 256 in
  let add n = Buffer.add_int64_le b (Int64.of_int n) in
  List.iter
    (fun (p : Template.patch) ->
      add p.at;
      add p.bits;
      add p.slot;
      Buffer.add_int64_le b p.add;
      add p.shift)
    t.patches;
  Buffer.contents b

let template self k (t : Template.t) = set_template self k t.bytes (patches t)

let templates self (g : gpu) =
  (* The writer's values, by slot: two addresses or an address and a value, then
     a size, then a box's rows and pitches. *)
  let a = Template.Slot 0 and b = Template.Slot 1 and n = Template.Slot 2 in
  let rows = Template.Slot 3
  and dst_pitch = Template.Slot 4
  and src_pitch = Template.Slot 5 in
  template self t_acquire (Method.acquire a b);
  template self t_release (Method.release a b);
  template self t_copy_release (Method.copy_release a b);
  template self t_copy (Method.copy ~dst:a ~src:b n);
  template self t_box
    (Method.box ~dst:a ~src:b ~dst_pitch ~src_pitch ~rows n);
  template self t_fill (Method.fill Four ~dst:a b n);
  template self t_fill_bytes (Method.fill One ~dst:a b n);
  template self t_local (Method.local_memory a ~per_tpc:b);
  template self t_setup
    (Template.concat
       [
         Method.set_object Method.Compute g.compute_class;
         Method.local_memory_window (Int local_window);
         Method.shared_memory_window (Int shared_window);
       ]);
  template self t_setup_copy (Method.set_object Method.Copy g.copy_class);
  template self t_invalidate Method.invalidate_caches;
  template self t_idle Method.wait_for_idle;
  template self t_schedule (Method.schedule a);
  template self t_stamp (Method.release_stamp a b);
  template self t_copy_stamp (Method.copy_release_stamp a b);
  (* An entry is its segment's address plus a constant plus its words times
     another: the address is its own field, and the words another. *)
  let entry words =
    let e = Abi.Gpfifo.entry (Int 0) ~offset:0 ~words in
    Int64.to_int (String.get_int64_le e.bytes 0)
  in
  set_entry self (entry 0) (entry 1 - entry 0)

(* The image of [c] for an upload at [base]: its object's image, zeros up to its
   size, and its relocations' patches. *)
let image_bytes c ~base =
  let o = Cubin.elf c in
  let b = Bytes.make (Cubin.size c) '\000' in
  let put (s : Rig_elf.section) =
    match s.offset with
    | Some off -> Bytes.blit_string o.file s.at b off s.length
    | None -> ()
  in
  Iarray.iter put o.sections;
  let patch (at, p) = Bytes.blit_string p 0 b at (String.length p) in
  List.iter patch (Cubin.patches c ~base);
  Bytes.unsafe_to_string b

(* [t] without its zero bytes past its last nonzero byte and its patches'
   words. Bank 0's template runs up to the kernel's parameters, which ptxas
   places at byte 0x1a80 of a kernel of more than 4 KiB of them on sm_89,
   past a structure's bytes. Below them bank 0 holds the driver's words, at
   the offsets of any kernel's, then zeros: the cubin's own .nv.constant0
   section is zeros there, such a kernel reads only the driver's words below
   its parameters (test/nv/fixtures/launch.cu's wide reads c[0x0][0x28] and
   c[0x0][0x118]), and tinygrad's NV runtime (NVProgramData in
   tinygrad/runtime/ops_nv.py) builds bank 0 as zeros up to the offset
   EIATTR_PARAM_CBANK gives, with the same words set. The driver's words end
   within a structure, and dispatch writes the zeros after them. *)
let trimmed (t : Template.t) =
  let width bits =
    if bits <= 8 then 1 else if bits <= 16 then 2 else if bits <= 32 then 4 else 8
  in
  let last =
    List.fold_left
      (fun n (p : Template.patch) -> Int.max n (p.at + width p.bits))
      0 t.patches
  in
  let rec length n =
    if n > last && t.bytes.[n - 1] = '\000' then length (n - 1) else n
  in
  { t with bytes = String.sub t.bytes 0 (length (String.length t.bytes)) }

(* Descriptors and bank 0 for a launch whose local memory is already backed. *)
let descriptors l base code per_thread (k : Cubin.kernel) =
  let open Template in
  let bank (b : Cubin.bank) =
    (b.index, if b.index = 0 then Slot v_bank0 else Int (base + b.offset))
  in
  let d =
    {
      Abi.Qmd.program = Int code;
      local = Int per_thread;
      banks = List.map bank (Launch.banks l);
      grid = (Slot v_grid_x, Slot (v_grid_x + 1), Slot (v_grid_x + 2));
      block = (Slot v_block_x, Slot (v_block_x + 1), Slot (v_block_x + 2));
      shared = None;
      chain = None;
      releases = [];
    }
  in
  let shared = { d with Abi.Qmd.shared = Some (Slot v_shared) } in
  let chain (d : Abi.Qmd.t) = { d with chain = Some (Slot v_next) } in
  let released (d : Abi.Qmd.t) =
    { d with releases = [ Abi.Qmd.Release (Slot v_word, Slot v_value) ] }
  in
  let qmds =
    List.map (Abi.Qmd.make l)
      [ d; chain d; shared; chain shared; released d; released shared ]
  in
  let bank0_bytes =
    List.fold_left
      (fun n (b : Cubin.bank) -> if b.index = 0 then b.bytes else n)
      0 (Launch.banks l)
  in
  let strings =
    List.concat_map
      (fun (t : Template.t) -> [ t.bytes; patches t ])
      (qmds @ [ trimmed (Abi.Qmd.parameters l d) ])
  in
  let ints =
    [ k.params_offset; k.params_bytes; bank0_bytes ]
    @ List.map Abi.Qmd.max_size dims
    @ [ Launch.max_threads l; Launch.dynamic_shared l ]
  in
  new_launch (Array.of_list strings) (Array.of_list ints)

(* Opening *)

let in_rm what = Result.map_error (fun e -> strf "%s: %s" what (why e))

(* [r], a path's result, in the RM's terms. *)
let of_path r = Result.map_error (fun why -> Refused why) r

let host what (m : _ memory) =
  match m.host with
  | Some h -> Ok h
  | None -> Error (strf "the %s is not mapped for the host" what)

(* The RM's object of class [cls] under [parent], its [size] bytes of
   parameters set by [fill], given back by [taken] if a later step fails. *)
let new_object (p : _ path) ~taken ~parent cls what fill size =
  let q = params size in
  fill q;
  let* h = in_rm what (p.rm.alloc ~parent cls (Some q)) in
  taken (Object (fun () -> freed p ~parent h));
  Ok h

(* Channels *)

(* A channel's place in the memory of its set: the two rings, of [entries]
   entries each, then the two USERDs, a page each. *)
let ring_at entries q = if q = 0 then 0 else 8 * entries.(0)
let userd_at entries q = (8 * (entries.(0) + entries.(1))) + (q * page)
let block_bytes entries = userd_at entries 2

(* The memory of a set of channels whose rings hold [entries], from [alloc]:
   their rings and USERDs, and a page for each one's error notifier,
   zeroed. *)
let channel_memory alloc entries =
  let* block = alloc (block_bytes entries) "channels' rings" in
  let notifier q =
    let* m = alloc page (strf "error notifier of channel %d" q) in
    let* h = host "error notifier" m in
    zero h page;
    Ok m
  in
  let* compute = notifier 0 in
  let* copy = notifier 1 in
  Ok (block, [| compute; copy |])

(* A channel group on the engine of type [engine], with a context share of the
   subcontext type [subcontext] in the path's address space, each RM object
   given back by [taken] if a later step fails: the group and the share. *)
let new_group (p : _ path) (module R : D.RELEASE) ~taken ~subcontext engine what
    =
  let new_object = new_object p ~taken in
  let* group =
    new_object ~parent:p.device D.kepler_channel_group_a what
      (fun q -> set q R.Channel_group_alloc.engine_type engine)
      R.Channel_group_alloc.sizeof
  in
  let* ctxshare =
    let module C = R.Ctxshare_alloc in
    new_object ~parent:group D.fermi_context_share_a "the context share"
      (fun q ->
        set q C.h_va_space p.vaspace;
        set q C.flags
          (bits D.nv_ctxshare_allocation_flags_subcontext subcontext))
      C.sizeof
  in
  Ok (group, ctxshare)

(* The channel [name] of [group] and [ctxshare], whose ring of [entries] entries
   lies at byte [ring] of [block] and its USERD at byte [userd], with the error
   notifier [notifier] and an engine object of class [engine] made with
   [engine_params], registered with the path, each given back by [taken] if a
   later step fails: the channel, its engine object, and the ints
   rig_nv_stubs.c's [channels_of] reads. *)
let new_channel (type m) (p : m path) (module R : D.RELEASE) ~taken ~group
    ~ctxshare ~(block : m memory) ~ring ~userd ~entries (notifier : m memory)
    name engine engine_params =
  let module G = R.Gpfifo_alloc in
  let* block_host = host "channels' rings" block in
  let* notifier_host = host "error notifier" notifier in
  let* ch =
    new_object p ~taken ~parent:group p.gpu.channel_class name
      (fun f ->
        set f G.gp_fifo_offset (block.address + ring);
        set f G.gp_fifo_entries entries;
        set f G.h_object_error notifier.handle;
        set f G.h_object_buffer block.handle;
        set f (elt G.h_userd_memory 0) block.handle;
        set f (elt G.userd_offset 0) userd;
        set f G.h_context_share ctxshare)
      G.sizeof
  in
  let* engine_object =
    in_rm "an engine" (p.rm.alloc ~parent:ch engine engine_params)
  in
  let* token = in_rm "the work submit token" (p.rm.token ch) in
  let* () = in_rm ("registering " ^ name) (of_path (p.register ch)) in
  taken (Object (fun () -> unregistered p ch));
  let ints =
    [
      block_host + ring;
      entries;
      block_host + userd + fst D.Userd.gp_put;
      token;
      notifier_host;
    ]
  in
  Ok (ch, engine_object, ints)

(* Makes the set of channels whose rings hold [entries] over [block] and
   [notifiers], each RM object given back by [taken] if a later step fails: the
   set, and the ints rig_nv_stubs.c's [channels_of] reads. *)
let make_channels (type m) (p : m path) (module R : D.RELEASE) ~taken entries
    ((block : m memory), notifiers) =
  let new_object = new_object p ~taken in
  let* group, ctxshare =
    new_group p
      (module R)
      ~taken ~subcontext:D.nv_ctxshare_allocation_flags_subcontext_async
      D.nv2080_engine_type_graphics "the channel group"
  in
  let channel q engine =
    new_channel p
      (module R)
      ~taken ~group ~ctxshare ~block ~ring:(ring_at entries q)
      ~userd:(userd_at entries q) ~entries:entries.(q) notifiers.(q)
      (strf "channel %d" q) engine None
  in
  let* compute, compute_engine, compute_ints =
    channel 0 p.gpu.compute_class
  in
  let* copy, _, copy_ints = channel 1 p.gpu.copy_class in
  let* debugger =
    let module A = D.Nv83de_alloc in
    new_object ~parent:p.device D.gt200_debugger "the debugger"
      (fun q ->
        set q A.h_app_client p.rm.client;
        set q A.h_class3d_object compute_engine)
      A.sizeof
  in
  let schedule = params R.Group_schedule.sizeof in
  set schedule R.Group_schedule.b_enable 1;
  let* () = in_rm "scheduling the channels" (p.rm.schedule group schedule) in
  (* A miss in the L2 fetches 128 bytes from video memory, where it fetches
     only the 32-byte sectors it names until set: CUDA's own setting for a
     context ([cuCtxSetLimit] of [CU_LIMIT_MAX_L2_FETCH_GRANULARITY], which
     rig.cuda sets to 128), which sends this command to the context's group
     with 128 bytes for both units. A hint, as CUDA's limit is: where the RM
     refuses it, the fetches stay at the 32-byte sectors and the channels
     work as before. *)
  let promote = params D.Vidmem_promote.sizeof in
  let bytes_128 = D.nv0090_ctrl_program_vidmem_promote_size_128b in
  set promote D.Vidmem_promote.l1_size bytes_128;
  set promote D.Vidmem_promote.t1_size bytes_128;
  ignore (p.rm.promote group promote : (unit, refusal) result);
  let set =
    {
      id = block.address;
      entries;
      block;
      notifiers;
      group;
      debugger;
      handles = [| compute; copy |];
      record = 0;
    }
  in
  Ok (set, Array.of_list (compute_ints @ copy_ints))

(* The channel's copies read every write of the work the timeline word shows:
   the compute channel releases a value once its work's writes are visible to
   the system, and "COPY:0" once its copies complete, and the channel's copy
   engine reads memory through the GPU's L2 cache, as "COPY:0"'s does. The
   suite's "returns while later work runs" tests read a kernel's writes this way
   on sm_89 while a later kernel runs. *)

(* The copy out channel on the engine of type [engine], its memory from [alloc],
   each RM object given back by [taken] if a later step fails: the channel, and
   the ints rig_nv_stubs.c's [caml_rig_nv_out] reads, the channel's, then its
   segment ring's, then the host and GPU addresses of the word it releases,
   [word]. *)
let make_out (type m) (p : m path) (module R : D.RELEASE) ~taken ~alloc engine
    ~word:(word_host, word_gpu) =
  let* block = alloc ((8 * out_entries) + page) "copy out channel's ring" in
  let* notifier = alloc page "copy out channel's error notifier" in
  let* notifier_host = host "error notifier" notifier in
  zero notifier_host page;
  let* segments = alloc out_segment_bytes "copy out channel's segment ring" in
  let* segments_host = host "copy out channel's segment ring" segments in
  let* group, ctxshare =
    (* The RM takes an asynchronous subcontext on the graphics engine and its
       copy engines only. *)
    new_group p
      (module R)
      ~taken ~subcontext:D.nv_ctxshare_allocation_flags_subcontext_sync engine
      "the copy out channel group"
  in
  (* The copy engine of a channel not on the graphics engine's runlist is named
     by its engine type (clb0b5sw.h). *)
  let copy = params D.Copy_alloc.sizeof in
  set copy D.Copy_alloc.version D.nvb0b5_allocation_parameters_version_1;
  set copy D.Copy_alloc.engine_type engine;
  let* channel, _, ints =
    new_channel p
      (module R)
      ~taken ~group ~ctxshare ~block ~ring:0 ~userd:(8 * out_entries)
      ~entries:out_entries notifier "the copy out channel" p.gpu.copy_class
      (Some copy)
  in
  let schedule = params R.Group_schedule.sizeof in
  set schedule R.Group_schedule.b_enable 1;
  let* () =
    in_rm "scheduling the copy out channel" (p.rm.schedule group schedule)
  in
  let out =
    {
      out_group = group;
      out_channel = channel;
      out_memory = [ block; notifier; segments ];
    }
  in
  let segment = [ segments_host; segments.address; out_segment_bytes ] in
  Ok (out, Array.of_list (ints @ segment @ [ word_host; word_gpu ]))

(* [once u] is [u], whose step runs at most once: a later run answers what the
   first did. *)
let once = function
  | Object f ->
      let r = ref None in
      Object
        (fun () ->
          match !r with
          | Some kept -> kept
          | None ->
              let b = f () in
              r := Some b;
              b)
  | Memory f ->
      let ran = ref false in
      Memory
        (fun () ->
          if not !ran then begin
            ran := true;
            f ()
          end)
  | Host f ->
      let ran = ref false in
      Host
        (fun () ->
          if not !ran then begin
            ran := true;
            f ()
          end)

(* The copy out channel of [make_out], set as [self]'s ([set_out]), each RM
   object and memory given back by [taken] if a later step fails: [Some] the
   channel, or [None] once what it made went back if the RM refused a step or
   the host has no memory for it, so that the device copies out on its queues.
   [Error] if something it made stayed. Each step goes into [taken] as it is
   made, so that an exception anywhere leaves it to the open's give back, and
   into a list of its own for the refusal's, each run once. *)
let side_out (p : _ path) (module R : D.RELEASE) ~taken self engine ~word =
  let undo = ref [] in
  let taken' f =
    let f = once f in
    taken f;
    undo := f :: !undo
  in
  let alloc bytes what =
    let cell = ref None in
    taken' (held_memory p cell);
    cell := path_alloc p Host bytes;
    match !cell with
    | None -> Error (strf "no memory for the %s" what)
    | Some m -> Ok m
  in
  let made =
    match make_out p (module R) ~taken:taken' ~alloc engine ~word with
    | Ok (out, ints) -> if set_out self ints then Some out else None
    | Error _ -> None
  in
  match made with
  | Some _ -> Ok made
  | None ->
      if give_back !undo then Ok None
      else Error "the copy out channel's objects stayed after a refusal"

(* The device's objects and memory, each given back by [taken] if a later step
   fails. *)
let start (type m) ~word (p : m path) (module R : D.RELEASE) ~taken =
  (* What [make ()] answers, listed in [taken] before the path's call, so
     that an exception once the path made the memory leaves it to the give
     back. *)
  let recorded make =
    let cell = ref None in
    taken (held_memory p cell);
    cell := make ();
    !cell
  in
  let alloc kind bytes what =
    match recorded (fun () -> path_alloc p kind bytes) with
    | None -> Error (strf "no memory for the %s" what)
    | Some m -> Ok m
  in
  let* words = alloc Host page "join words" in
  let* words_host = host "join words" words in
  zero words_host words_bytes;
  (* The word rig gave, mapped from its chunk of the array, or, where the
     path maps no host memory or the word lies outside the array, a word of
     the device's own, started at the given word's value. *)
  let word = Nativeint.to_int word in
  let at = word land lnot (chunk - 1) in
  let start, bytes = Rig_edge_primitive.words () in
  let mapped =
    match p.map_host with
    | None -> None
    | Some _ when word < start || word + 8 > start + bytes -> None
    | Some map ->
        recorded (fun () ->
            match map at chunk with
            | Maps m -> placed Below_windows chunk m
            | Never | No_room -> None)
  in
  let word_host, word_mem =
    match mapped with
    | Some m ->
        ( word,
          { m with address = m.address + (word - at); host = Some word } )
    | None ->
        copy_word words_host word;
        (words_host, words)
  in
  let opened = [| entries; entries |] in
  let* memory = channel_memory (alloc Host) opened in
  let* segments = alloc Host (2 * segment_bytes) "segment rings" in
  let* segments_host = host "segment rings" segments in
  let* stamps = alloc Host stamps_bytes "stamp ring" in
  let* stamps_host = host "stamp ring" stamps in
  zero stamps_host stamps_bytes;
  (* The GPU reads a launch's descriptor and bank as the launch before it
     completes: from its own memory, through the BAR, where the BAR has room
     and a flush word orders the host's writes through it. *)
  let in_bar =
    match p.flush with
    | None -> None
    | Some _ -> recorded (fun () -> path_alloc p Bar launch_bytes)
  in
  let* launches, launches_bar =
    match in_bar with
    | Some m -> Ok (m, true)
    | None ->
        let* m = alloc Host launch_bytes "launch ring" in
        Ok (m, false)
  in
  let* launches_host = host "launch ring" launches in
  let self =
    create word_host word_mem.address words.address
      (fst D.Notification.info32)
      (fst D.Notification.status)
  in
  if self = 0 then Error "no host memory for the device's state"
  else
    let () = taken (Host (fun () -> destroy self)) in
    set_joins self (words_host + 8);
    let* () =
      if set_stamps self stamps_host stamps.address stamps_bytes slots then
        Ok ()
      else Error "no host memory for the stamps' and the marks' state"
    in
    let* channels, ints =
      make_channels p (module R) ~taken opened memory
    in
    set_channels self channels.id ints;
    set_rm_frees self (Option.is_some p.rm.free);
    for q = 0 to 1 do
      let at = q * segment_bytes in
      set_segments self q (segments_host + at) (segments.address + at)
        segment_bytes
    done;
    (* A copy out runs on a channel of its own where the path names a copy
       engine the GPU schedules apart from its graphics engine, and bounds no
       progress: a wait past such a bound must stop the engine, which takes the
       RM, and the C functions that wait reach no RM. *)
    let* out =
      match (p.out_engine, p.hang_ms) with
      | Some engine, None ->
          let word = (words_host + out_word_at, words.address + out_word_at) in
          side_out p (module R) ~taken self engine ~word
      | Some _, Some _ | None, _ -> Ok None
    in
    let* () = in_rm "raising the GPU's clocks" (p.rm.boost p.subdevice) in
    set_doorbell self p.doorbell;
    set_launches self launches_host launches.address launch_bytes launches_bar;
    templates self p.gpu;
    Option.iter (set_flush self) p.flush;
    let source, bar =
      match p.clock with Source c -> (c, 0) | Registers a -> (0, a)
    in
    let* () =
      if set_clock self source bar then Ok ()
      else Error "the GPU's timer could not be read"
    in
    (* The private copy and fill kernels. On sm_80, sm_86, sm_87 and sm_89,
       a copy of one row of at least 256 KiB between two of the device's own
       [Device] allocations, and a fill of as many bytes of one, run as these
       kernels on the compute channel (rig_nv_ring.c's [kernel_copies] and
       [route]). Smaller copies and fills, boxes of more rows, copies and
       fills that touch host, [Pinned] or a peer's memory, and
       every copy and fill on other architectures, run on the copy channel.
       The kernels' image takes [Cubin.size] bytes of [Pinned] memory, and
       their descriptors lie in host memory until the channels end. *)
    let* copy_kernel =
      match Copy_kernel.find (arch_of p.gpu.sm_version) with
      | None -> Ok None
      | Some bin ->
          let* c = Cubin.of_string bin in
          let k = Option.get (Cubin.kernel c "copy_bytes") in
          let f = Option.get (Cubin.kernel c "fill_bytes") in
          let* code = alloc Host (Cubin.size c) "copy kernel" in
          let* code_host = host "copy kernel" code in
          Ok (Some (c, k, f, code, code_host))
    in
    (* rig's word goes back with the device's mapping of it; rig frees a
       word of the device's own, with its page, once no queue waits on it. *)
    let owned =
      [ segments; launches; stamps ]
      @ (match mapped with Some m -> [ m; words ] | None -> [])
      @ match out with Some o -> o.out_memory | None -> []
    in
    let owned =
      match copy_kernel with
      | Some (_, _, _, code, _) -> code :: owned
      | None -> owned
    in
    let g = p.gpu in
    let rec d =
      {
        self;
        arch = arch_of g.sm_version;
        budget = p.budget;
        granules = p.granules;
        cache_bytes = p.cache_bytes;
        compute_units = p.compute_units;
        hang_ms = p.hang_ms;
        maps_host = Option.is_some p.map_host;
        mapped = Option.is_some p.flush && p.combines;
        key = p.key;
        index = p.index;
        reaches = p.reaches;
        bus = p.bus;
        capability =
          {
            Abi.Gpu.compute_class = g.compute_class;
            sass_version = sass_of g.sm_version;
            gpcs = g.gpcs;
            tpcs_per_gpc = g.tpcs_per_gpc;
            sms_per_tpc = g.sms_per_tpc;
            warps_per_sm = g.warps_per_sm;
            shared_window;
            local_window;
            local = (fun n -> local d n);
          };
        word =
          {
            dev = d;
            mem = Some word_mem;
            free = p.free;
            bytes = 8;
          };
        local_lock = ranked local_rank;
        asked = ref 0;
        live =
          Some
            {
              path = p;
              error_names = R.robust_channel_errors;
              owned;
              out;
              rings = [];
              release = (module R);
              sets = [ channels ];
              per_thread = 0;
              local_published = None;
              local_retired = [];
              needs = [];
            };
      }
    in
    let* () =
      match copy_kernel with
      | None -> Ok ()
      | Some (c, k, f, code, code_host) ->
          let* lk = Launch.make d.capability k in
          let* lf = Launch.make d.capability f in
          let bytes = image_bytes c ~base:code.address in
          (* These kernels have no stack, calls or local instructions. Their
             descriptors need none of the public launch's local reserve. *)
          let launch l (k : Cubin.kernel) =
            descriptors l code.address (code.address + k.code) 0 k
          in
          install_kernels self (launch lk k) (launch lf f) code_host bytes;
          Ok ()
    in
    Ok (T d)

let make ~word p =
  match D.release p.rm.release with
  | None ->
      Error
        (strf "the RM's release %d is none of %s" p.rm.release
           (String.concat ", " (List.map string_of_int D.releases)))
  | Some release -> (
      let undo = ref [] in
      let taken f = undo := f :: !undo in
      (* A failure giving something back does not hide the open's, and the
         open's [Error] names the memory that stays. *)
      let failed why =
        match give_back !undo with
        | true -> Error why
        | false ->
            Error
              (why
             ^ "; an object or registration the open made stayed, and the \
                memory it names stays taken")
        | exception Fault why' ->
            Error (strf "%s; giving back what the open made: %s" why why')
      in
      match start ~word p release ~taken with
      | exception Fault why -> failed why
      | Error why -> failed why
      | exception exn ->
          let bt = Printexc.get_raw_backtrace () in
          (* The open's exception passes, whatever its cleanup raises. *)
          (try ignore (give_back !undo : bool) with _ -> ());
          Printexc.raise_with_backtrace exn bt
      | Ok _ as d -> d)

(* Memory *)

(* A region of [bytes] bytes, made with its [Some] before the path's call
   that makes its memory, which stores the path's answer in it as it is
   ([answered]): nothing allocates or polls from the path's change to the
   driver's return, where rig stores the region in a record made before its
   call, and no closure is made for the call. An asynchronous exception
   between the two would leave the path's memory made and no region over it,
   for the life of the process. *)
let region d (p : _ path) bytes = { dev = d; mem = None; free = p.free; bytes }

(* [r], the [Some] made with [c] before the path's call, if the path made
   memory into [c], else [None]. *)
let answered (c : _ reg) r = match c.mem with Some _ -> r | None -> None

(* Stores in [c] the memory a path's map answered, and answers [v], the [Maps]
   made with [c] before the call, as [answered] does. The [Some] comes from the
   path, so that nothing allocates once [c] holds memory. *)
let stored (c : _ reg) reach n v : _ Rig_edge.mapping -> _ Rig_edge.mapping =
  function
  | Maps (Some _ as m) ->
      c.mem <- placed reach n m;
      v
  | Maps None | Never -> Never
  | No_room -> No_room

let unmade () = invalid_arg "Rig_nv: memory its path did not make"
let made (r : _ reg) = match r.mem with Some m -> m | None -> unmade ()

let alloc (T d) (memory : Rig_edge.memory) n =
  if n < 1 then invalid_argf "Rig_nv.alloc: %d bytes, expected at least 1" n;
  let l = live d in
  let p = l.path in
  retire_all d l;
  let place =
    match memory with Device -> Gpu | Pinned -> Host | Mapped -> Bar
  in
  if place = Bar && not d.mapped then None
  else
    let c = region d p n in
    let r = Some (R c) in
    c.mem <- path_alloc p place n;
    answered c r

(* A region holds its device: rig frees it on that device. Its memory leaves
   the record before the path's free, so that a free an exception ends leaks
   the memory at worst and never frees it twice. *)
let free (T _) (R r) =
  match r.mem with
  | None -> ()
  | Some m ->
      r.mem <- None;
      r.free m

let address (R r) = (made r).address

let locate (R r as region) =
  {
    Rig_edge.address = Some (address region);
    host = (made r).host;
    handle = Nativeint.of_int (address region);
  }

let peer (T d) (T d') =
  match Type.Id.provably_equal d.key d'.key with
  | Some Type.Equal -> d.reaches d'.index
  | None -> false

(* [r] holds its device, the other one. *)
let map_peer (T d) (T _) (R r) : region Rig_edge.mapping =
  match Type.Id.provably_equal d.key r.dev.key with
  | None -> Never
  | Some Type.Equal ->
      let p = (live d).path in
      let c = region d p r.bytes in
      let v = Rig_edge.Maps (R c) in
      stored c Outside_windows r.bytes v (p.map_peer (made r))

let map_host (T d) a n : region Rig_edge.mapping =
  if n < 1 then invalid_argf "Rig_nv.map_host: %d bytes, expected at least 1" n;
  let p = (live d).path in
  match p.map_host with
  | None -> Never
  | Some map ->
      let c = region d p n in
      let v = Rig_edge.Maps (R c) in
      stored c Below_windows n v (map a n)

(* rig asks only of the device's own regions. *)
let dma (T d) (R r) ~fn =
  match Type.Id.provably_equal d.key r.dev.key with
  | None -> invalid_arg "Rig_nv.dma: another driver's region"
  | Some Type.Equal -> (live d).path.dma (made r) ~fn

(* rig counts the call, so the device's C state and the path's flush word
   outlive it. *)
let flush (T d) = flush_bar d.self

(* Rings *)

(* The rings [needed] numbers: each channel's segment ring, then the launch
   ring. *)
let launch_ring = 2

(* The bytes of a ring a growth makes for [want] bytes: the first power of two
   from a page that holds twice them, so that a submission of that size takes
   at most half of it, and growths come at doublings. *)
let grown_bytes want =
  let rec up n = if n >= 2 * want then n else up (2 * n) in
  up page

(* Makes [r] ring [i] of [n] bytes, and answers whether the host writes it
   through the BAR: as at open, the launch ring in the GPU's memory where the
   BAR has room and a flush word orders the host's writes, every other in
   [Pinned] memory. [r] stays [None] without memory. *)
let make_ring (p : _ path) i n r =
  if i = launch_ring && Option.is_some p.flush then
    r.ring <- path_alloc p Bar n;
  Option.is_some r.ring
  || begin
    r.ring <- path_alloc p Host n;
    false
  end

(* Hands [m], ring [i] of [n] bytes, to the next room that needs it, and gives
   back the ring the hand did not keep. *)
let hand_ring d l i n bar (m : _ memory) =
  match hand d.self i (Option.get m.host) m.address n bar with
  | -1 -> raise (Fault "no host memory for a ring's record")
  | 0 -> ()
  | a -> drop_ring l a

(* Hands the next room that needs it a set of channels whose rings have
   [want] entries, 0 for a channel whose ring holds what the room asked, and
   no fewer than the newest set's, so that it holds what every earlier
   growth made a set for. Answers [0], or the bytes of memory the set takes
   if the path lacked them, or the RM lacked memory or another resource for
   it; the device keeps its channels then. The set enters [sets] before its
   hand, and an exception before it enters gives back what the growth
   made ([give_back]). A short growth raises the [Fault] of a free, an RM
   object's free or an unregister in that give-back. *)
let grow_channels d l want =
  if Array.for_all (( = ) 0) want then 0
  else
    let p = l.path in
    let entries = Array.map2 max want (List.hd l.sets).entries in
    let undo = ref [] and lacked = ref false and recorded = ref false in
    let taken f = undo := f :: !undo in
    (* Where the growth failed, which loses the device, its failure passes on
       before a free's. *)
    let give_back_failed () =
      try ignore (give_back !undo : bool) with _ -> ()
    in
    (* Listed in [taken] before the path's call, as [start]'s. *)
    let alloc n what =
      let cell = ref None in
      taken (held_memory p cell);
      cell := path_alloc p Host n;
      match !cell with
      | Some m -> Ok m
      | None ->
          lacked := true;
          Error (strf "no memory for the %s" what)
    in
    let lacking r =
      (match r with Error (Lacking _) -> lacked := true | Ok _ | Error _ -> ());
      r
    in
    let rm =
      {
        p.rm with
        alloc = (fun ~parent cls q -> lacking (p.rm.alloc ~parent cls q));
        token = (fun ch -> lacking (p.rm.token ch));
        schedule = (fun group q -> lacking (p.rm.schedule group q));
      }
    in
    let record = ref 0 in
    taken (Host (fun () -> if !record <> 0 then free_channels !record));
    let made =
      try
        let* memory = channel_memory alloc entries in
        let* set, ints =
          make_channels { p with rm } l.release ~taken entries memory
        in
        record := channels_record set.id ints;
        if !record = 0 then Error "no host memory for the channels' record"
        else
          let set = { set with record = !record } in
          let sets = set :: l.sets in
          l.sets <- sets;
          recorded := true;
          Ok set
      with exn ->
        let bt = Printexc.get_raw_backtrace () in
        if not !recorded then give_back_failed ();
        Printexc.raise_with_backtrace exn bt
    in
    match made with
    | Error _ when !lacked ->
        ignore (give_back !undo : bool);
        block_bytes entries + (2 * page)
    | Error why ->
        give_back_failed ();
        raise (Fault why)
    | Ok set ->
        hand_channels d.self set.record;
        0

(* The rings and channels the submission whose room answered RIG_GROW on
   this thread needs, each listed before its allocation. A growth short of
   memory for one still hands those it made, and the submission's room asks
   for the rest anew after its round of reclamation. *)
let grow (T d) =
  protect d.local_lock @@ fun () ->
  let l = live d in
  retire_rings d l;
  retire_channels d l;
  let needs = needed d.self in
  let w = Array.sub needs 0 (launch_ring + 1) in
  let sizes = Array.map grown_bytes w in
  let rings = Array.map (fun _ -> { ring = None }) w in
  let bars = Array.make (Array.length w) false in
  l.rings <- Array.fold_right List.cons rings l.rings;
  let short = ref 0 in
  for i = 0 to Array.length w - 1 do
    if w.(i) > 0 then begin
      bars.(i) <- make_ring l.path i sizes.(i) rings.(i);
      if Option.is_none rings.(i).ring && !short = 0 then short := sizes.(i)
    end
  done;
  l.rings <- List.filter (fun r -> Option.is_some r.ring) l.rings;
  Array.iteri
    (fun i r -> Option.iter (hand_ring d l i sizes.(i) bars.(i)) r.ring)
    rings;
  let lacked = grow_channels d l (Array.sub needs (launch_ring + 1) 2) in
  if !short = 0 then short := lacked;
  if !short = 0 then Rig_edge.Grown else Short !short

(* Gives back the local memory beyond the live need, then what the device
   retired. The guard reads without the lock what the shrink and [release] read
   again under it; the closure is made only when there is something to give
   back. The take waits for a growth on another domain: rig masks signals around
   the call and refuses it on a thread that holds a driver's lock, so the wait
   ends only with the growth, which waits for nothing this thread holds. *)
let retire (T d) =
  let l = live d in
  if live_need l < l.per_thread || retirable d l then (
    protect d.local_lock @@ fun () ->
    shrink d;
    release d l)

(* Images *)

module Names = Map.Make (String)

(* An image is a cubin laid over a region of its device: the address of the
   region's first byte. It keeps the entries made of its functions, and their
   C launches, until it is unloaded. Both change by stores of values made
   first, with nothing between the stores that allocates or polls, so an
   exception leaves them whole and in step for the unload. *)
type image = {
  base : int;
  cubin : Cubin.t;
  gpu : Abi.Gpu.t;
  grow_local : int ref -> int -> served; (* its device's [grow_local] *)
  need : int ref; (* its cell of the device's needs, zeroed at its unload *)
  lock : lock;
  mutable entries : Rig_edge.entry Names.t;
  mutable launches : nativeint list; (* the entries' *)
}

(* The cubin [c] laid over the region [r] of [d]. A cubin may load where another
   one's code was, so the compute channel owes an instruction cache
   invalidation. *)
let lay d c r =
  let base = address r in
  owe_invalidate d.self;
  let i =
    {
      base;
      cubin = c;
      gpu = d.capability;
      grow_local = grow_local d;
      need = ref 0;
      lock = ranked image_rank;
      entries = Names.empty;
      launches = [];
    }
  in
  (i, image_bytes c ~base)

let image (T d) bin =
  let* c = Cubin.of_string bin in
  Ok (Rig_edge.Place (Cubin.size c, lay d c))

(* The entry of [c]'s function [k], named [name], once the local memory serves
   it; a function the GPU has no memory for makes nothing. The launch is
   [c]'s from [new_launch] on: an exception before [c] holds it, such as an
   asynchronous one where the entry allocates, frees it. *)
let set_up c name (k : Cubin.kernel) =
  let l =
    match Launch.make c.gpu k with
    | Ok l -> l
    | Error why -> invalid_arg ("Rig_nv.entry: " ^ why)
  in
  let bytes = Launch.local_bytes l in
  match c.grow_local c.need bytes with
  | Short n -> Rig_edge.No_memory n
  | Stopped -> raise (Fault "the device is stopped")
  | Failed why -> raise (Fault why)
  | Served -> (
      let code = c.base + k.code in
      let local = Abi.Local_memory.make c.gpu bytes in
      let launch = descriptors l c.base code local.per_thread k in
      match
        let e =
          {
            Rig_edge.code;
            launch;
            params = Some k.params_bytes;
            threads = Some (Launch.max_threads l);
          }
        in
        let entries = Names.add name e c.entries
        and launches = launch :: c.launches in
        c.entries <- entries;
        c.launches <- launches;
        e
      with
      | e -> Entry e
      | exception x ->
          free_launch launch;
          Printexc.raise_with_backtrace x (Printexc.get_raw_backtrace ()))

let entry c name =
  protect c.lock @@ fun () ->
  match Names.find_opt name c.entries with
  | Some e -> Rig_edge.Entry e
  | None -> (
      match Cubin.kernel c.cubin name with
      | None -> Absent
      | Some k -> set_up c name k)

(* An entry sets up its launch at once, with nothing to start ahead. *)
let prepare _ _ ~still_ms:_ = true

(* An image holds of its device its code region, which rig frees, and its
   functions' launches. rig unloads an image once, so past its take the
   unload allocates nothing and polls nowhere: an exception cannot end it
   with launches held. One that ends the take ends it before it changed
   anything. *)
let unload (T _) c =
  take_lock c.lock;
  let launches = c.launches in
  c.entries <- Names.empty;
  c.launches <- [];
  c.need := 0;
  free_launches launches;
  give_lock c.lock

(* Timeline *)

let signaled (T d) = read_word d.self

let fault_name table v =
  match List.assoc_opt v table with Some n -> n | None -> strf "0x%x" v

(* The faults of [d]'s work, one per line: each different error the RM wrote
   into the channels' notifiers when it stopped them (it writes an error of
   the channel group into each), then the faults the multiprocessors or the
   MMU reported to it. *)
let report d l =
  let module S = D.Sm_error_states in
  let module E = D.Sm_error_state in
  let module M = D.Mmu_fault_info in
  let module F = D.Mmu_fault_entry in
  let error q =
    let x = notification d.self q in
    if x = 0 then None
    else
      let code = x lsr 16 and status = x land 0xffff in
      Some
        (strf "channel error %d (%s), status 0x%x" code
           (fault_name l.error_names code)
           status)
  in
  let channels =
    match List.filter_map error [ 0; 1 ] with
    | [ a; b ] when a = b -> [ a ]
    | errors -> errors
  in
  let sm = params S.sizeof and mmu = params M.sizeof in
  set sm S.num_s_ms_to_read sm_errors;
  let sm_fault i =
    let f x = elt_field S.sm_error_state_array i x in
    let global = get sm (f E.hww_global_esr)
    and warp = get sm (f E.hww_warp_esr) in
    if global = 0 && warp = 0 then None
    else
      Some
        (strf "SM %d fault: esr=0x%x warp_esr=0x%x warp_pc=0x%x" i global warp
           (get sm (f E.hww_warp_esr_pc64)))
  in
  let mmu_fault i =
    let f x = elt_field M.mmu_fault_info_list i x in
    strf "MMU fault: 0x%X | %s | %s"
      (get mmu (f F.fault_address))
      (fault_name D.fault_types (get mmu (f F.fault_type)))
      (fault_name D.access_types (get mmu (f F.access_type)))
  in
  (* The installed set's debugger, under the lock a growth gives sets back
     under, so that the set stays while its debugger reads. *)
  let faults =
    protect d.local_lock @@ fun () ->
    let installed, _ = channels_state d.self in
    let c = List.find (fun s -> s.id = installed) l.sets in
    set sm S.h_target_channel c.handles.(0);
    match l.path.rm.sm_errors c.debugger sm with
    | Error e -> [ strf "reading the multiprocessors' errors: %s" (why e) ]
    | Ok () when get sm S.mmu_fault_valid = 0 ->
        List.filter_map sm_fault (List.init sm_errors Fun.id)
    | Ok () -> (
        match l.path.rm.mmu_faults c.debugger mmu with
        | Error e -> [ strf "reading the MMU's faults: %s" (why e) ]
        | Ok () -> List.init (get mmu M.count) mmu_fault)
  in
  channels @ faults

(* Whether a channel's notifier holds an error. *)
let notified d = notification d.self 0 <> 0 || notification d.self 1 <> 0

let check_faults d =
  let l = live d in
  l.path.check ();
  match report d l with
  | [] -> ()
  | report -> raise (Fault (String.concat "\n" report))

(* A sleep reads the word and the notifiers each [nap_s]: a fault is found
   within a nap of the RM's report, and the wake latency falls on waits rig has
   already spun on, which are long. *)
let nap_s = 0.001

(* A nap with the thread's signals unblocked, so that a signal's handler runs
   there. *)
let nap () =
  Rig_edge_primitive.unblock ();
  match Unix.sleepf nap_s with
  | () -> Rig_edge_primitive.block ()
  | exception e ->
      Rig_edge_primitive.block ();
      reraise e

(* The RM is asked only once a notifier holds an error: it answers under a
   lock that any process's call may hold, which would keep the sleep past
   [still_ms], and so past the hang bound rig checks between sleeps. *)
let sleep (T d) ~seen ~still_ms =
  if read_word d.self = seen then begin
    (live d).path.check ();
    let until = Rig_edge_primitive.now () + (still_ms * 1_000_000) in
    let more = ref true in
    while !more && read_word d.self = seen && not (notified d) do
      if Rig_edge_primitive.now () >= until then more := false else nap ()
    done;
    if notified d then check_faults d
  end

(* Loss *)

(* The longest a stop waits for a channel group to leave the GPU's engines. A
   group leaves the compute engine only once its kernel ends: rig sets no
   preemption mode, and its contexts' compute preemption waits for idle
   ([NV2080_CTRL_CMD_GR_GET_CTXSW_MODES] reads [COMPUTE_WFI] with driver
   615.71.09). So a group whose channels wait, or whose kernel ends within the
   wait, leaves; one still on the engine then holds it with a kernel that runs
   on. *)
let preempt_us = 1000

(* Keeps the channels of [s] from being scheduled again, leaving those the GPU
   runs to run on, or, [on], lets them be scheduled again: [params] zeroes
   [bDisable]. The RM gives a group back to the runlist after its preempt, so
   otherwise a group whose kernel ended within the preempt's wait runs its next
   kernel, and the channels' unregistration waits for that kernel to end, up to
   the RM's timeout. A refused or faulted command leaves that wait. *)
let scheduling l s ~on =
  let module P = D.Disable_channels in
  let p = params P.sizeof in
  if not on then set p P.b_disable D.nv2080_ctrl_fifo_disable_channel_true;
  set p P.num_channels (Array.length s.handles);
  set p P.b_only_disable_scheduling
    D.nv2080_ctrl_fifo_only_disable_scheduling_true;
  Array.iteri
    (fun i ch ->
      set p (elt P.h_client_list i) l.path.rm.client;
      set p (elt P.h_channel_list i) ch)
    s.handles;
  try ignore (l.path.rm.disable l.path.subdevice p : (unit, refusal) result)
  with Fault _ -> ()

(* Whether the channel group of [s] holds the compute engine: its preempt timed
   out. A preempt the RM refuses otherwise, or that faults, says nothing of the
   engine, and counts as no. *)
let holds l s =
  let module P = D.Group_preempt in
  let p = params P.sizeof in
  set p P.b_wait 1;
  set p P.b_manual_timeout 1;
  set p P.timeout_us preempt_us;
  match l.path.rm.preempt s.group p with
  | Error (Timed_out _) -> true
  | Ok () | Error (Lacking _ | Refused _) -> false
  | exception Fault _ -> false

(* Ends the kernels of [l]'s channel groups that hold the compute engine. The
   channels' unregistration and frees otherwise wait for such a kernel up to the
   RM's timeout, after which the RM ends it: UVM's unregistration stops a
   channel once it idles ([NVA06F_CTRL_CMD_STOP_CHANNEL]), and the RM cannot
   preempt the kernel before it ends. With driver 615.71.09 on an RTX 5000 Ada
   that wait took 4.0 s. Over PCI the GSP's free of a group still on the runlist
   waits as well: with GSP-RM 570.144 on that GPU it took 1 s for a group whose
   work waited and 5 s for one whose kernel ran. Each group is first kept off
   the runlist ([scheduling]) and added to [off], so that one the preempt takes
   off the engine stays off. A group whose preempt timed out holds the engine,
   so its reset ends that group's kernel alone, unless the group leaves the
   engine between the preempt's timeout and the reset. A refused reset leaves
   the wait. *)
let reset_held l off =
  let reset_set s =
    off := s :: !off;
    scheduling l s ~on:false;
    if holds l s then
      try ignore (l.path.rm.reset s.handles.(0) : (unit, refusal) result)
      with Fault _ -> ()
  in
  List.iter reset_set l.sets

(* Ends the kernels of [d]'s channel groups that hold the compute engine if its
   work runs ([reset_held]), then answers whether the path unregistered every
   channel of [l] and the RM freed every set. The first set the RM does not free
   ends the frees: a GPU that cannot free one frees none of the others either. A
   [Fault] counts as a refusal: the path's stop, which follows, decides what
   stays. Each set kept off the runlist that the RM did not free is scheduled
   again, and if the end raises, every set kept off, the RM refusing those it
   freed: the channels the RM did not stop then finish their work and release
   its values. *)
let end_channels d l =
  let off = ref [] in
  let ok f = try f () with Fault _ -> false in
  let unregister ch = ok (fun () -> unregistered l.path ch) in
  let device = l.path.device in
  let free_set s =
    ok (fun () -> freed l.path ~parent:device s.debugger)
    && ok (fun () -> freed l.path ~parent:device s.group)
  in
  let rec unfreed = function
    | [] -> []
    | s :: rest as sets -> if free_set s then unfreed rest else sets
  in
  (* The copy out channel runs nothing: rig waits for every copy out before the
     stop. *)
  let out_ended = function
    | None -> true
    | Some o ->
        unregister o.out_channel
        && ok (fun () -> freed l.path ~parent:device o.out_group)
  in
  let ends () =
    if not (ended d.self) then reset_held l off;
    let unregistered =
      List.for_all Fun.id
        (List.concat_map
           (fun s -> Array.to_list (Array.map unregister s.handles))
           l.sets)
    in
    let out = out_ended l.out in
    (unregistered && out, unfreed l.sets)
  in
  let reschedule sets =
    List.iter (fun s -> if List.memq s sets then scheduling l s ~on:true) !off
  in
  match ends () with
  | unregistered, kept ->
      reschedule kept;
      unregistered && List.is_empty kept
  | exception e ->
      reschedule l.sets;
      raise e

(* Gives back the memory [l]'s work used, all of it whatever a free raises. *)
let give_owned l =
  let sets =
    List.concat_map (fun s -> s.block :: Array.to_list s.notifiers) l.sets
  and rings = List.filter_map (fun r -> r.ring) l.rings
  and retired = List.map (fun (r : _ retired) -> r.mem) l.local_retired in
  each l.path.free
    (List.concat
       [ l.owned; sets; rings; Option.to_list l.local_published; retired ])

(* Never raised: [halt]'s mark that nothing raised. *)
exception Unraised

(* Stops [d], whose live state was [l]. Each step runs whatever the one before
   raised, and the first exception passes on at the end, a path's [Fault]
   from a free included: the path's stop, which lets the GPU open again, and
   the C state's end follow the channels' end with nothing allocated between,
   so an exception that lands in the channels' end, an asynchronous one too,
   leaves the device stopped as one whose channels the RM kept. *)
let halt d l =
  let first = ref Unraised in
  let ended =
    match end_channels d l with
    | ended -> ended
    | exception e ->
        first := e;
        false
  in
  let path =
    match l.path.stop () with
    | path -> path
    | exception Fault _ -> `Unknown
    | exception e ->
        if !first == Unraised then first := e;
        `Unknown
  in
  let stopped = ended || path = `Stopped in
  (* The RM stopped both channels, on a fault or a reset: nothing runs, though
     their objects stay. Otherwise the word rises with the channels' own
     releases as their work ends, which a channel the RM stopped alone never
     makes: after a reset that stopped only the compute channel, the word stays
     below the last value. A word raised here could be lowered by a late
     release: a channel the RM did not stop would find its waits on the word met
     and release its own values. *)
  if stopped || (notification d.self 0 <> 0 && notification d.self 1 <> 0) then
    raise_word d.self;
  end_state d.self stopped;
  List.iter (fun s -> if s.record <> 0 then free_channels s.record) l.sets;
  (* The work no longer runs: what it used goes back. *)
  (if stopped then
     match give_owned l with
     | () -> ()
     | exception e -> if !first == Unraised then first := e);
  if !first != Unraised then raise !first

(* The live state leaves [d] with nothing allocated between the take and the
   give, so that an exception after the take leaves the halt to run. One
   that ends a contended take, from a signal handler, leaves [d] unstopped
   and its GPU held. *)
let stop (T d) ~fault:_ =
  take_lock d.local_lock;
  let l = d.live in
  d.live <- None;
  give_lock d.local_lock;
  match l with Some l -> halt d l | None -> ()

let rm (T d) =
  let p = (live d).path in
  (p.rm, p.device, p.gpu)
