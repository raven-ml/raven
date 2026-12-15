(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The records rig's modules share: devices, allocations, buffers, claims,
    images, kept values and profile events.

    The types live here, apart from the modules that work on them, because
    they refer to each other, as a device holds its cache of entries and an
    entry its owner device. This module says what each field is. The module
    that writes a field states its invariants: {!Dev} for a device's state,
    {!Memory} for entries, caches and claim words, {!Claim} for claims.

    The C stubs read some fields by position, so their order is fixed.
    [rig_memory.c] reads, for the readers and claims [rig.h] declares, the
    fields of {!buffer} and {!memory}, those of {!alloc} up to [entry], those
    of {!entry} up to [pages], and those of {!device} up to [machine], and
    takes [Here] to be {!machine}'s first constant constructor.
    [rig.h]'s [enum rig_access] lists {!access}'s constructors in order. A
    change of either changes the C too. *)

(** The type for a driver's module with its types exposed. *)
type ('a, 'r, 'i) dm =
  (module Rig_edge.Driver
     with type t = 'a
      and type region = 'r
      and type image = 'i)

(** The type for an io library's module with its region type exposed. *)
type 'r im = (module Rig_edge.Io with type region = 'r)

(** The type for rig's record of a region of a driver: the module and the
    device that hold it, the witness of its type, which equates the regions
    of one device, and the region: an allocation's in [r], [None] until the
    driver's call that makes it returns into the record, and a mapping's in
    [mapped], which holds the driver's answer, [Never] until then. rig makes
    the record before that call,
    where the frees that give the region back find it, and the call stores
    the driver's answer as it is, allocating nothing, so that an exception
    once the call returned leaves the region recorded ({!Memory}). *)
type ('a, 'r, 'i) cell = {
  m : ('a, 'r, 'i) dm;
  h : 'a;
  rid : 'r Type.Id.t;
  mutable r : 'r option;
  mutable mapped : 'r Rig_edge.mapping;
}

(** The type for a region of a driver, of any driver. *)
type region = Region : ('a, 'r, 'i) cell -> region

(** The type for a region of an io library, of any library, with the
    library's module. *)
type io_region = Io_region : 'r im * 'r -> io_region

type token
(** The type for custom blocks whose collection puts a release record on a
    release list ({!Memory.token}). *)

(** The type for what a device is: the host, a driver's device with its
    module, handle and region witness, or an io device, whose regions carry
    their library's module. *)
type kind =
  | Host
  | Driver : { m : ('a, 'r, 'i) dm; h : 'a; rid : 'r Type.Id.t } -> kind
  | Io

(** {!Rig.Buffer.access}. *)
type access = Read | Read_write

(** {!Rig.Buffer.type-box}. C reads its fields in this order
    ([caml_rig_sub_box]). *)
type box = {
  src_offset : int;
  dst_offset : int;
  width : int;
  rows : int;
  src_pitch : int;
  dst_pitch : int;
}

(** The type for the host memory an allocation keeps reachable: none, a
    heap bigarray, whose collection returns its bytes to the host's budget,
    or the caller's bigarray. *)
type keep =
  | Nothing
  | Heap of
      (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  | Bigarray : ('a, 'b, Bigarray.c_layout) Bigarray.Array1.t -> keep

(** The type for what an allocation's bytes are: a driver's region of
    memory of some {!Rig.Buffer.kind}, with where the region lies as the
    driver's call that made it located it, once, before the entry leaves that
    call; an io region; or host memory that its keeper frees, held until the
    uses a borrow made are reached ([Kept Nothing] for none). *)
type backing =
  | Driver_memory of {
      memory : Rig_edge.memory;
      region : region;
      mutable location : Rig_edge.location;
    }
  | Io_memory of io_region
  | Kept of keep

(** The type for the word as a wait under a hang bound last saw it: its
    value, whether the device was idle then, and since when, in nanoseconds
    of [Rig_edge_primitive.now]'s clock. *)
type progress = { seen : int; idle : bool; since : int }

type c
(** The type for custom blocks that hold a device's C record
    ([struct rig_device] in [rig_stubs.h]), which goes with the block once
    the device's slot is freed. *)

(** The type for a device's value of a {!Rig.Local} key, under the key's
    id. *)
type local = Local : 'a Type.Id.t * 'a -> local

(** The type for devices: {!Rig.t}. A device is its facts, fixed at open,
    and its {!live} state. The table of devices holds it at its index until
    a later device takes its slot. C reads its first four fields by position
    ([rig_memory.c]'s [DEVICE_] constants), so they stay first and in this
    order. Polymorphic equality walks them first, as {!Rig.Buffer.t} states:
    [index] and [opened] tell any two devices apart, so it finds two devices
    unequal before it walks a [machine] that names another device, which it
    would refuse. [live] comes next: its first field is a custom block that
    polymorphic equality cannot compare, so [(=)] raises there on one device,
    before it walks a value the device keeps that leads back to the device, such
    as a submission among its [locals], round which it would run until its stack
    ran out. A new field goes anywhere after [live]. *)
type device = {
  index : int;
      (** Its slot, its index in the table of devices, [0] for the host. *)
  opened : int;
      (** The open that made it, unique for the process. The open takes it
          after its slot, so a later device of the slot has a larger one. *)
  name : string;
      (** The opener's name, followed by ["@machine"] on another machine. *)
  machine : machine;  (** The machine it belongs to. *)
  live : live;  (** Its state. *)
  kind : kind;  (** What it is, with the module and handle that run it. *)
  arch : string;  (** Its architecture, as its driver names it. *)
  bus : string option;  (** {!Rig.bus}. *)
  maps_host : bool;  (** Whether it maps host memory. *)
  alignment : int;  (** {!Rig.alignment}. *)
  granules : (int * int) list;  (** {!Rig.granules}. *)
  cache_bytes : int option;  (** {!Rig.cache_bytes}. *)
  compute_units : int option;
      (** {!Rig.compute_units}, but [None] for the host, whose count
          {!Dev.compute_units} asks of the pool. *)
  host_addresses : bool;  (** Whether the host addresses all its regions. *)
  mapped_memory : bool;  (** Whether its driver makes [Mapped] memory. *)
  key : int;
      (** The uid of its driver's key, of rig's io key for an io device, and
          [-1] for the host. *)
  software : bool;  (** Whether it is a software device. *)
  capability : Rig_edge.capability option;
      (** What compiled code needs of it. *)
  counters : (string * int) list;
      (** The counters its driver measures around a timed launch, with how
          many values each has ({!Rig_edge.type-facts}). *)
  mutable budget : int; [@atomic]  (** {!Rig.budget}. *)
  mutable budgets : int; [@atomic]
      (** The times [budget] changed, each under its lock. *)
  mutable closing : int; [@atomic]
      (** The closes of this machine's host under way: each adds one under
          the table's lock and takes it back with one atomic step. *)
  mutable locals : local list; [@atomic]
      (** Its values of {!Rig.Local} keys, replaced whole under {!Dev}'s
          lock of values and read without it. *)
  base : int;
      (** The value its timeline started after, which its slot's word held
          when it opened: its points' values lie above it, and those of the
          earlier devices of its slot at or below it. *)
}

(** The type for a device's state: its C record, its lock, its memory and
    the facts only its work needs. [c] stays first, where polymorphic equality
    raises before it reaches a later field ({!device}). *)
and live = {
  c : c;  (** Its C record. *)
  queues : Rig_edge.queue array;  (** Its queues, as its driver lists them. *)
  copy_engine : int option;
      (** Its copy engine's index in [queues], if it has one. *)
  completion : Rig_edge.completion;  (** How its word advances. *)
  waits : Rig_edge.waits;
      (** Whose words its queues wait on, and the most per submit. *)
  hang_ms : int option;  (** Its hang bound. *)
  mutable progress : progress; [@atomic]
      (** The word as the last wait under [hang_ms] saw it, written by that
          wait without the lock. *)
  mutable seen : int; [@atomic]
      (** The word as a wait or a look last read it: [2 w + 1] if work was
          committed above it then, [2 w] if not, [-1] before the first read.
          It only rises, written without the lock. *)
  mutable since : int; [@atomic]
      (** When [seen] last rose, in nanoseconds of [Rig_edge_primitive.now]'s
          clock, written without the lock. It only rises. It is stored after
          [seen], so for a moment it may still be the time of the rise
          before. *)
  word : int;
      (** Its word's host address, in rig's array, or [0] for a word of its
          driver's own, which rig reads through its driver. *)
  word_region : region option;  (** The region its word lies in. *)
  mutable word_unmaps : int; [@atomic]
      (** Other devices' mappings of its word not given back, plus one until
          its slot is freed. A word of its driver's own goes back to its
          driver at the first drain after [0] ({!Memory.section-words}).
          Raised only from a positive count. *)
  fault : Obj.Extension_constructor.t;
      (** The constructor of its driver's [Fault], and of one that nothing
          raises for the host and an io device. *)
  release : int;  (** Its C release list, in its C record. *)
  lock : Lock.t;
      (** Guards the mutable fields after it. The atomic ones among them are
          written under it and also read without it, as by a drain that
          finds nothing to do. *)
  mutable used : int; [@atomic]
      (** Its own bytes in live buffers, code and the cache. *)
  mutable cached : int; [@atomic]  (** The bytes in its cache. *)
  cache : cached Tbl.Make(Int).t;
      (** Its cache, by [bytes * 4 + kind]. A key stays bound once
          allocations took its entries, until a release of the cache. *)
  mutable retiring : entry array;
      (** Collected entries that wait for their points or their bigarrays:
          its first [nretiring], in no order. Grown by replacement. *)
  mutable nretiring : int; [@atomic]
  mutable judged : int;
      (** The retiring entry a drain's pass judges next, from [0] at each
          pass. *)
  mutable freeing : bool;
      (** Whether a drain found it lost and Stopped, from when its retiring
          memory is freed as its uses are reached. Never cleared. *)
  mutable pending : (int * pending) list * (int * pending) list; [@atomic]
      (** Releases, each with the value of it it waits for, by nondecreasing
          value, replaced whole under the lock: the front in order, the back
          reversed, and the front empty only when both are. A mapping of a
          word whose pair is not decided waits at [max_int], which only the
          device's stop reaches. *)
  mutable pairs : pair array;
      (** By producer index, how its queues wait for the values of the slot's
          device it was decided for. A cell holds an immutable pair, so a
          read without the lock sees its fields together. Grown by
          replacement, written under the lock, and read without it. Emptied,
          its mappings given back, once the device is Stopped. *)
  mutable words : int; [@atomic]
      (** How its queues read rig's array of words: [0] undecided, [-1] they
          do not, or the array's address as its work addresses it, through
          one mapping. Set once under the lock, and read without it. *)
  mutable word_maps : region list; [@atomic]
      (** Its mappings of rig's array, written under the lock: the one its
          [words] decided, and one an exception left, which rig records here
          before the driver's call that makes it. They go back to its
          driver once the device is Stopped. *)
  mapped : (entry * mapping) Tbl.Make(Int).t;
      (** Its mappings of entries, by their [id], each with the entry it
          maps, under the lock: a mapping goes back with the entry, or once
          it is Stopped, whichever comes first. Emptied, it goes back to its
          smallest size. *)
  mutable halves : half array;
      (** Its staging memory ({!Copy}): every half made, held or not, under
          the lock. The host's serves every device that maps host memory. *)
  mutable laps : int;
      (** The laps its halves started so far, under the lock. *)
}

(** The type for how a device's queues wait for the values of a producer
    slot's device [occupant] (its [opened]): [way] is [-1] on the host,
    otherwise the producer's word's address as the waiting device maps it;
    [word_map] is the waiting device's mapping of the producer's word, with
    that producer, whose [word_unmaps] counts it. *)
and pair = {
  occupant : int;
  way : int;
  word_map : (region * device) option;
}

(** The type for a device's machine: this process's, another one of which
    the device is the host, by the name {!Rig.open_host} gave it, or the
    other machine whose host is the device given. *)
and machine = Here | Hosts of string | On of device

(** The type for an allocation's entry: what its owner gives back once its
    memory record is collected and its points are reached. *)
and entry = {
  owner : device;  (** The device whose memory it is. *)
  backing : backing;  (** What its bytes are. *)
  bytes : int;  (** Its size. *)
  access : access;  (** What its memory admits. *)
  stamps : int;  (** Its C stamps ({!Memory.section-stamps}). *)
  mutable maps : mapping list;
      (** Other devices' mappings of it. Guarded by [owner]'s lock. *)
  mutable unmaps : int; [@atomic]
      (** Other devices' mappings of it not given back, plus one until it is
          freed: it goes back to its driver at [0]. *)
  mutable pages : pages;
      (** An io allocation's pages, asked at its first borrow. *)
  mutable proxy : int;
      (** The C proxy of the bigarrays over it, [0] before the first. *)
  id : int;  (** Unique for the life of the process. *)
  mutable reached : bool;
      (** Whether a PCI function other than its owner's reaches it by DMA
          ({!Rig.Buffer.dma}), so that it never returns to the cache. Set
          under [owner]'s lock. *)
  room : int;
      (** The bytes it counts in its budget, as {!Rig.allocation} counts
          them: its driver's units in a device's budget, whole words in the
          host's. *)
  mutable cached_at : int;
      (** The major cycles ended when it last entered its owner's cache
          ({!Memory.section-epochs}). Set under [owner]'s lock. *)
}

(** The type for the entries of one key of a device's cache, oldest first: the
    [n] cells of [entries] from [first] on, wrapping past its end, the latest
    cached last, and {!Memory.no_entry} in its other cells. Reuse takes the
    latest, and a release the oldest, so the entries are in the order of their
    [cached_at]. The array's length is a power of two; it grows by
    replacement and keeps its length until the key is unbound. Guarded by the
    device's lock. *)
and cached = {
  mutable entries : entry array;
  mutable first : int;
  mutable n : int;
}

(** The type for an io allocation's pages: not asked yet, a bigarray over
    them, or none. *)
and pages =
  | Unasked
  | Pages of
      (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
  | No_pages

(** The type for a device's mapping of an allocation: the device, its
    region, its key among the entries the device maps, the address and
    handle its work uses, and what keeps it. rig records it, its region not
    yet made, in the allocation's [maps] and the device's [mapped] before
    the driver's call that makes it, and sets [at] and [by] once the call
    has returned, then [located], under the allocation's owner's lock. Only
    a located mapping serves a borrow. *)
and mapping = {
  on : device;
  map : region;
  id : int;
  mutable at : int;
  mutable by : nativeint;
  mutable located : bool;
  mutable holds : int;
      (** The borrows that hold it, under the owner's lock: it goes once the
          last one's lease ends, unless [kept]. *)
  mutable kept : bool;
      (** Whether it stays until its memory returns: rig's staging, and
          memory the host does not page that a copy maps. Set under the
          owner's lock. *)
}

(** The type for releases that wait for a value of their device, which
    covers the work that may use them without naming them. *)
and pending =
  | Free of entry
  | Give of entry
      (** A freed entry whose last mapping went, given back to its driver. *)
  | Unmap of region * entry option
      (** A mapping, and the memory it maps, given back after its last
          unmap. *)
  | Unload of loaded
  | Unmap_word of (region * device)
      (** A mapping of the word of a slot's earlier device, which a pair of a
          later device replaced, given back after every submit that may wait
          through it ({!Dev.next_value}). *)
  | Let_go of held
      (** A value a collected submission kept: dropped, it is let go. *)
  | Unhold of entry Weak.t * mapping
      (** A borrow's hold of its device's mapping of the entry, whose lease
          ended: the mapping goes back once it is the last
          ({!Memory.section-leases}). The entry is weak: once collected, its
          free gave its mappings back, and its host bytes need not wait for
          the release. *)

(** The type for the value a submission keeps ({!Rig.Submission.make}). *)
and held = Held : 'a -> held

(** The type for an image: one a driver loaded, or code the host linked
    ({!Host_code}). *)
and loaded = Loaded : ('a, 'r, 'i) loading -> loaded | Linked of linked

(** The type for rig's record of an image a driver loads: its module and
    handle, the answer of {!Rig_edge.Driver.image} as the driver gave it,
    [Error ""] before, the image a [Place]'s function laid, and the memory
    its code lies in, {!Memory.no_entry} for none. rig makes the record
    before the driver's calls, as a {!cell}, and the image's unload gives
    back what it holds. The call of a [Place]'s function wraps the image in
    its option inside its count: an exception at that allocation is one
    inside the driver's call, which loses the device. *)
and ('a, 'r, 'i) loading = {
  m : ('a, 'r, 'i) dm;
  h : 'a;
  mutable answer : (('r, 'i) Rig_edge.code, string) result;
  mutable laid : 'i option;
  code : entry ref;
}

(** The type for code the host linked: the executable memory that holds it,
    which the collector unmaps, and the address of each function in it. *)
and linked = { code : code; functions : (string * int) list }

(** The type for executable memory, a custom block that unmaps it once
    collected. *)
and code

and alloc = {
  owner : device;  (** The device whose memory it is. *)
  host : int;
      (** [owner]'s host address, [-1] if the host does not address it. *)
  mutable count : int; [@atomic]
      (** The claim word ({!Memory.section-claims}). *)
  mutable generation : int; [@atomic]
      (** Raised by each take or free, which kills the buffers of older
          ones. Its low bit is set iff the buffers of the generation admit
          only reads ({!Memory.admits}). *)
  mutable why : string;  (** The last take's or free's reason. *)
  mutable entry : entry; [@atomic]
      (** The allocation's entry, {!Memory.no_entry} for host memory no
          device borrowed. Set under [owner]'s lock, and read without it: the
          read orders the reader's access to the entry's stamps, which C
          initialised. *)
  mutable token : token;
      (** Puts [entry] on [owner]'s release list once collected.
          {!Memory.no_token} for host memory until its first borrow, and for
          an image's code memory, whose entry the image releases. *)
  mutable keep : keep;
      (** The host memory it keeps reachable, until a free lets it go
          ({!Rig.Buffer.free}). *)
  size : int;
      (** Its bytes: its bigarray's for host memory, its entry's otherwise.
          A free that lets [keep] go leaves it. *)
}
(** The type for one lifetime of an allocation, which every memory record
    over it shares: its claim, and the token that releases its entry. A
    cache hit wraps a reused entry in a new one. *)

and memory = {
  dev : device;  (** The device that reaches the allocation through it. *)
  host : int;  (** Host address, [-1] if the host does not address it. *)
  address : int;  (** As [dev]'s work addresses it, [-1] if none. *)
  handle : nativeint;  (** The driver object that names it on [dev]. *)
  alloc : alloc;  (** The allocation. *)
  lease : lease;
      (** A borrow's own life, [Unleased] for every other reach. *)
}
(** The type for a device's reach of an allocation: the owner's, whose [dev]
    is [alloc]'s [owner], or a borrow's. *)

(** The type for a reach's life: [Unleased] for a reach that lives as its
    memory does, and a borrow's [Lease] ({!Rig.Buffer.borrow}), its own life
    within its memory's, ended by {!Rig.Buffer.unborrow} or, through
    [lease_token], its collection, with the range of the buffer the borrow
    made. Its token, {!Memory.no_token} for a borrow that holds no mapping,
    ends the borrow's hold of its mapping. C reads [lease_count] and
    [lease_why], fields 0 and 1 of the [Lease] block, in this order. *)
and lease =
  | Unleased
  | Lease of {
      mutable lease_count : int; [@atomic]
          (** The claims and holds through the borrow and its takes and
              frees under way, plus [lease_end] once an unborrow ended it,
              which then makes the borrow's buffers dead. An unborrow under
              way adds half [lease_end] while it stores [lease_why], which
              reads as live. *)
      mutable lease_why : string;
          (** The unborrow's reason, set before its end by the one unborrow
              under way. *)
      mutable lease_token : token;
      lease_offset : int;
      lease_length : int;
    }

and buffer = { mem : memory; offset : int; length : int; generation : int }
(** {!Rig.Buffer.t}: live while [generation] is its allocation's, whose low
    bit says what it admits ({!Memory.admits}). *)

(** The type for a half of a device's staging memory ({!Copy}), whose fields
    change under its device's lock, and its [buffer] and [cursor] also
    outside it while a copy holds it, which the give's lock publishes. *)
and half = {
  mutable buffer : buffer option;
      (** Its allocation of [bytes], made at the first copy that needs it, and
          dropped as a release returns it. *)
  mutable held : bool;  (** Whether a copy holds it. *)
  mutable names : buffer list;
      (** [buffer] as each device that ran legs through it names it, made at
          its first such leg and dropped with [buffer]. *)
  mutable bytes : int;
      (** The bytes of [buffer], or of the next one made where it has none,
          which the take that finds it so sets. *)
  mutable cursor : int;
      (** The byte from which no unfinished work uses [buffer]. *)
  mutable lap : int;
      (** Its device's [laps] when [cursor] was last set to [0]. *)
  mutable waits : bool;
      (** Whether its holder waits for its uses before it writes it: its
          last take restarted it with uses it did not see done. *)
  stage : device;  (** The device whose [live] holds it. *)
}

type holds = { allocs : alloc Weak.t; leases : lease Weak.t; taken : Bytes.t }
(** The type for the allocations a {!Rig.Buffer.val-keep} holds, by the index of
    its buffer, and whether each hold is taken, ['\001'], which the C steps
    that take and release a hold set. The allocations are weak, so a keep
    keeps no memory from its return: a collected allocation needs no
    release. [leases] holds the lease, also weakly, of each buffer that is
    a borrow's, whose count the hold's release ends. *)

type image = { idev : device; loaded : loaded; itoken : token }
(** {!Rig.Image.t}: its device, what the driver loaded, and the token that
    unloads it once collected. *)

type func = { fimage : image; fname : string; fentry : Rig_edge.entry }
(** {!Rig.Image.func}: its image, which it keeps loaded, its name, and the
    driver's entry for it, whose [launch] lives while the image is loaded. *)

(** {!Rig.Profile.event}. *)
type event =
  | Work of {
      point : int;
      device : device;
      lane : string;
      name : string;
      start : int;
      stop : int;
    }
  | Span of {
      device : device;
      lane : string;
      name : string;
      start : int;
      stop : int;
    }
  | Allocation of { device : device; time : int; allocated : int }
  | Load of { image : image; binary : string; time : int }
  | Counters of {
      device : device;
      name : string;
      start : int;
      stop : int;
      counters : (string * int array) list;
    }
  | Trace of {
      device : device;
      name : string;
      start : int;
      stop : int;
      part : int;
      data : string;
    }
  | Unmeasured of { device : device; time : int; runs : int }
  | Copy of {
      src : device;
      dst : device;
      bytes : int;
      point : int option;
      start : int;
      stop : int;
    }

(** The type for what a release list holds. *)
type released =
  | Memory of entry ref
      (** The entry of an allocation's lifetime, which the try that made the
          token takes into it, {!Memory.no_entry} before. *)
  | Image of loaded
  | Release of held
  | Stamps of int
      (** The stamps a freed allocation keeps a reference on
          ({!Memory.release_early}), dropped once it is collected. *)
  | Unborrow of entry Weak.t * mapping
      (** A borrow's hold of its device's mapping of the entry, put on the
          list once its lease is collected or ended. The entry is weak, as
          in [Unhold]: the record is a root from the borrow on. *)
