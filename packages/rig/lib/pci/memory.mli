(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The memory a GPU driven through its PCI function addresses.

    A GPU's work addresses memory through the GPU's page tables ({!Page_table}).
    It reaches four kinds of memory:
    - the GPU's own memory, which the process reaches through the memory BAR;
    - system memory of the GPU's machine, at the same address for the process
      and the GPU;
    - memory of that machine that the GPU borrows, at addresses its space gives
      it;
    - another GPU's memory, through that GPU's memory BAR or a link of their
      fabric.

    Every address is of the GPU's machine. A driver allocates and maps a GPU's
    memory here, whatever the GPU's vendor. Each allocation or mapping is a
    {!region}, and {!free} gives any region back.

    {b Holders.} The GPU's function holds what the GPU's regions take: system
    memory, pins and virtual addresses, from the step that takes each. An
    exception that ends a request, an asynchronous one too, leaves what the
    request took held. Each request that writes the tables is a use of the
    function ({!Function}), and one that a release overtakes may raise
    [Invalid_argument], leaving what it took to the give-back.

    {b After the GPU is given back.} Once the function is released ({!release}),
    its give-back gives back what the function holds, regions out included, once
    the function masters the bus no more, unless {!bus} reserved the GPU.
    {!val-alloc}, {!map_host} and {!map_peer} then raise [Invalid_argument],
    {!free} writes no table and gives back nothing the give-back gave back, and
    the windows on the GPU's memory ({!host}) are gone. Another open may then
    reset the GPU, which this {!t} never writes again. A stop ({!Driver.stop})
    keeps the system memory {!val-alloc} gave while regions are out, so that
    their windows still reach it, and once the bus mastering is off each {!free}
    gives back its region's memory and addresses. Memory no region holds goes
    back at the free of the last region out, or at the process's exit while one
    stays out.

    {b Unconfirmed flushes.} A {!free} whose flush the GPU does not confirm
    ({!Page_table.unmap}) keeps the region's memory and addresses, which the GPU
    may still reach, until the give-back after the release, or after a stop,
    until the memory the stop kept goes back.

    {b Peers.} Memory that another GPU maps ({!map_peer}) stays until no GPU
    reaches it, whichever frees first. Memory whose owner freed its last region
    over it first goes back, with its addresses, at the owner's first
    {!val-alloc}, {!map_host}, {!map_peer}, {!free} or {!release} after the
    other GPU's last free of it. A peer's free that its GPU does not confirm, or
    that follows its release while it may still master the bus, leaves the
    memory reached: none of what the owner holds goes back before the owner's
    release, and none of what the peer holds before its own. The owner's
    give-back ignores what other GPUs map, which their own holds keep: behind an
    IOMMU, the window on its system memory goes, and the memory stays pinned for
    them. The owner's release while another GPU maps its GPU memory, or may
    still write it, keeps the function taken with its bus mastering off, so that
    no open resets the GPU and gives that memory out ({!Function.take}); each
    {!free} meanwhile gives back its region's system memory and addresses. The
    take goes back at that GPU's last {!free} of it, or else at the next take of
    the bus or {!Function.finish_releases}.

    The GPU's owner makes one call at a time on one GPU's memory. Calls on two
    GPUs' memory may run at once and never wait for each other in a cycle. *)

type t
(** The type for the memory of one GPU. *)

type link = {
  fabric : int64;
      (** The fabric's identity: two GPUs' are equal iff one fabric joins them.
      *)
  node : int;  (** This GPU's number on it, as {!Page_table.Peer} names it. *)
}
(** The type for a GPU's place in a fabric of GPUs, which reach each other's
    memory over direct links. *)

val create : ?link:link -> Function.t -> Page_table.t -> bar:int -> t
(** [create f tables ~bar] is the memory of the GPU of [f], whose page tables
    are [tables] and whose memory BAR is [bar]. [link], if given, joins it to a
    fabric. System memory goes at addresses of [tables]' space
    ({!Page_table.space}), which the driver must first reserve on [f]'s machine
    ({!Machine.val-reserve}). [create] bounds [f]'s system memory to the
    addresses [tables]' entries hold ({!Function.set_dma_bits} with
    {!Page_table.val-pa_bits}). A function has one memory, whose regions a
    stop of [f] keeps ({b After the GPU is given back}).

    Raises [Invalid_argument] if [f] has no BAR [bar]. *)

val release : t -> unit
(** [release m] releases the function of [m]'s GPU ({!Function.release}), then
    drops the page tables {!create} was given and ends the GPU's mappings of
    other GPUs' memory, as their frees would, so that those GPUs' functions go
    back once released. A driver that keeps [m] past the GPU's stop
    ({!Driver.stop}) releases it there. With no region out, it gives back the
    memory a stop kept ({b After the GPU is given back}). While another GPU maps
    [m]'s GPU memory, the function stays taken ({b Peers}). A release again does
    only what an earlier one did not.

    An exception that ends the function's release passes ({!Function.release})
    and leaves the page tables to the next release of [m]. *)

type reach
(** The type for the facts that decide whose GPU memory a GPU maps
    ({!reaches}). They are facts of the GPU, its machine and its driver that
    are the same at every open of the GPU, so a driver may keep them past the
    GPU's stop. *)

val reach : t -> reach
(** [reach m] is the facts that decide whose GPU memory [m]'s GPU maps. *)

val reaches : reach -> reach -> bool
(** [reaches r o] is [true] iff {!map_peer} on a GPU of reach [r] maps the GPU
    memory of another GPU of reach [o], given room: both are on one machine,
    their page tables share a space, and either links of one fabric join them,
    or neither GPU is behind an IOMMU ({!Machine.Iommu}), [o]'s memory BAR
    reaches all of [o]'s memory and the bus carries [r]'s requests to it. The
    bus carries peer requests as Linux's p2pdma decides: through a bridge above
    both GPUs where no device on the way redirects them to the root complex by
    ACS, or else through the root complex where the CPU is AMD's from Zen on or
    Linux lists both GPUs' host bridges, some only for GPUs under one host
    bridge. A machine reached through a transport carries none. Two reaches of
    one GPU, [reaches r r] included, give [false]: a GPU maps its own memory
    already.

    It takes no lock, so a driver's peer check may call it at any time
    ({!Rig_edge.Driver.peer}). Its first answer for a GPU without a transport
    reads the machine's files under [/sys]. *)

(** {1:regions Regions} *)

(** The type for where new memory is and who reaches it. *)
type kind =
  | Gpu  (** The GPU's memory, which the process does not reach. *)
  | Bar
      (** The GPU's memory, one block the process reaches through the memory
          BAR, for structures the GPU requires in its own memory. Its window
          maps the BAR as the driver's own windows on it do: it combines if the
          driver mapped the memory BAR with [~combine:true] ({!Function.map}),
          and is uncached otherwise. *)
  | Host
      (** System memory of the GPU's machine, which the GPU reaches snooped and
          uncached. *)

type region
(** The type for ranges of memory a GPU addresses: what {!val-alloc},
    {!map_host} or {!map_peer} gave, until {!free}. *)

val address : region -> int
(** [address r] is the GPU address of [r]'s first byte. *)

val pages : region -> Page_table.target * (int * int) list
(** [pages r] is the memory [r]'s bytes are in and the physical ranges that hold
    them, as (address, bytes), in order from its first byte: addresses of the
    GPU's memory, of a peer's memory for {!Page_table.Peer}, and bus addresses
    for system memory. *)

val host : region -> Window.t option
(** [host r] is the process's window on [r]'s bytes, if it has one: the system
    memory {!val-alloc} gave, the BAR window on {!Bar} memory, the bytes
    {!map_host} borrowed, or the window of the region a {!map_peer} region
    maps. *)

(** {1:alloc Allocating and mapping}

    {!val-alloc}, {!map_host} and {!map_peer} each return [Ok None] if the
    machine's system memory ({!Function.alloc_dma}, {!Function.pin}), the GPU's
    memory, its space or a page table has no room, and freeing memory makes
    room. Each returns [Error why] if the machine refuses, naming what is
    missing as {!Function.alloc_dma} does, or if the GPU's entries cannot hold
    a peer's addresses ({!Page_table.val-pa_bits}). System memory lies within
    them ({!create}). Each gives back what it took before it returns [None] or
    [Error], and an exception that ends one leaves what it took to the
    function's give-back ({b Holders}), or, on a GPU kept for another
    function ({!bus}), to the process's exit. *)

val granules : (int * int) list
(** [granules] is the units in which {!val-alloc} rounds the GPU's memory, as
    {!Rig_edge.type-facts} states them: 4 KiB below 8 MiB and 2 MiB from
    there. *)

val alloc : ?uncached:bool -> t -> kind -> int -> (region option, string) result
(** [alloc m k n] is [n] new bytes of kind [k]. System memory is rounded up to
    the machine's page. The GPU's memory is rounded up to 4 KiB, or to 2 MiB
    from 8 MiB on, so that large allocations map with large pages. With
    [~uncached:true] (defaults to [false]) the GPU bypasses its caches for
    them; {!Host} memory is always uncached.

    [Ok None] also if the BAR reaches no free block that fits {!Bar} memory, or
    if the machine has no system memory free now ({!Function.alloc_dma}), as
    {!Page_table.alloc} bounds each request. [Error why] if the machine refuses
    system memory or a window on the BAR.

    Raises [Invalid_argument], having taken nothing, if [n <= 0], or if system
    memory goes at addresses {!Machine.val-reserve} did not reserve. *)

val map_host : t -> int -> int -> (region option, string) result
(** [map_host m a n] maps for the GPU the pages of its machine that hold the
    [n] bytes at [a]. It {!Function.pin}s them and maps them, snooped and
    uncached, at addresses it takes from the GPU's space ({!Page_table.space}),
    whatever [a] is. In the result, {!address} is where the GPU reaches byte
    [a], and {!host} is a window on the [n] bytes at [a]. Each call maps
    anew, so memory mapped already maps again at
    other addresses and is pinned once more.

    [Error why] if the pages cannot be pinned, with {!Function.pin}'s reason,
    such as pages of the process's own for a GPU taken physically.

    Raises [Invalid_argument] if [n <= 0]. *)

val map_peer : t -> region -> (region option, string) result
(** [map_peer m r] maps [r], a region of a GPU, [m]'s own included, for [m]'s
    GPU at the address [r] has there: GPU memory through its owner's memory BAR
    or their fabric's link, system memory at its pages, which {!Function.pin}
    keeps for [m]'s GPU. A region [map_peer] gave maps as the region it maps,
    which its owner gave.

    Where [m]'s GPU maps that memory already, as its own or through another
    region [map_peer] gave, the result is a new region over that mapping, and it
    writes no table and pins nothing. The mapping stays until every region over
    it is freed.

    Of a released GPU's memory, only the system memory a stop kept with the bus
    mastering off maps ({b After the GPU is given back}): what {!val-alloc}
    gave, and what {!map_host} borrowed, pinned anew. GPU memory is refused,
    since another open may have reset the GPU and given it out.

    [Error why] if the GPUs are on different machines, if their page tables take
    addresses from different spaces, naming both, if [r] is GPU memory that
    [m]'s GPU does not reach ({!reaches}), if [r] is memory of a released GPU
    that does not map, naming the GPU and why, or if the system memory cannot be
    pinned, with {!Function.pin}'s reason.

    What a [map_peer] that an exception other than its refusals ended wrote goes
    to the next [map_peer] of the same memory on [m], or to [m]'s {!release}.

    Raises [Invalid_argument] if [r], or the region it maps, was freed, or if
    [m]'s GPU maps other memory at [r]'s addresses. *)

val free : t -> region -> unit
(** [free m r] gives back what {!val-alloc}, {!map_host} or {!map_peer} gave.
    Once no other region of [m] over [r]'s mapping is out, it unmaps [r], then
    frees its memory or unpins it, and returns its addresses. The memory of a
    region {!map_peer} gave stays its owner's. After the function's release it
    writes no table, and gives back nothing the give-back gave back; after a
    stop, the free of the last region out gives back what the stop kept
    ({b After the GPU is given back}). A region
    whose memory {!bus} gave another function gives back nothing, nor does one
    whose memory another GPU may still reach, and memory another GPU maps goes
    back later ({b Peers}).

    Raises [Invalid_argument] if [r] is not [m]'s or was freed. *)

val capacity : t -> Rig_edge.capacity
(** [capacity m] is the GPU's memory as [m] hands it out: [total] is the main
    pool of [m]'s page tables ({!Page_table.main_pool}), and [free] what no
    block of that pool holds ({!Page_table.main_free}), read from the pool's
    own count with no call to the GPU. A driver that drives the GPU over its
    function is the GPU's only user, so [free] leaves no memory out; a
    request of that many bytes may still be refused, as the pool bounds each
    request ({!Page_table.palloc}). It allocates nothing.

    Raises [Invalid_argument] if the GPU's function is released. *)

(** {1:others Other functions}

    Another PCI function of the GPU's machine, such as a network adapter,
    reaches the GPU's memory through the GPU's memory BAR, and system memory
    at its physical addresses, with no page table of the GPU's on the way.
    Its writes land in the memory itself until it stops, which nothing tells
    this library. *)

val bus : t -> region -> client:string -> ((int * int) list, string) result
(** [bus m r ~client] is where the function at the bus address [client] of
    [m]'s machine reaches [r]'s memory by DMA: its bus addresses, as
    (address, bytes) pairs in order from [r]'s first byte, each a multiple
    of 4 KiB. GPU memory lies at its BAR's bus address plus its physical
    address, and system memory at its physical addresses.

    From then on, until the process exits, [r]'s memory and [m]'s GPU are
    reserved for [client]: {!free} of [r] gives back nothing, so no later
    allocation takes its memory, and {!release} keeps the GPU's function taken
    with its bus mastering off, so that no open of any process takes it
    ({!Function.take}). That release gives back nothing: what a request an
    exception ended took stays until the exit, and once the bus mastering is off
    each {!free} after it gives back its region's memory, pins and addresses,
    but for memory {!bus} gave. The process's exit turns every function's bus
    mastering off before it gives any back. Asking again reserves nothing more.

    [Error why], reserving nothing, where [client] cannot reach the memory:
    - [client] is not a bus address or names no function of the machine,
      [why] naming it;
    - the machine is reached through a transport;
    - the GPU or [client] is behind an IOMMU that translates its requests;
    - for GPU memory, the memory BAR is smaller than the GPU's memory, or the
      bus does not carry [client]'s requests to it, as {!reaches} states
      Linux's p2pdma decides.

    Raises [Invalid_argument] if [r] is not a region {!val-alloc} gave [m],
    or was freed, or if the GPU's function is released. *)

(**/**)

(* How a region came to its GPU: by {!val-alloc}, by {!map_host} at this
   address of the process, or by {!map_peer} from another GPU's region,
   allocated or borrowed there. *)
type source = Allocated | Borrowed of int | Peer of region

(* [source r] is how [r] came to its GPU. *)
val source : region -> source
