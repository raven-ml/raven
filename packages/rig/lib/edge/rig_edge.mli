(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The contract between rig and the drivers that run its devices.

    A {e driver} is the library that runs one kind of hardware for rig. It
    allocates a device's memory, loads code on it and places work on its
    queues. A vendor library implements {!Driver} and supplies an {!opener},
    which a program passes to [Rig.open_]. The driver, and its ABI library
    that declares the record its compiled code reads ({!type-capability}),
    link this library and never [rig]. Their OCaml reads the host's clock,
    its page size and the timeline words, counts its locks and blocks
    signals through [rig.edge.primitive]. A library of memory that the
    host reads and writes through calls, such as files, implements {!Io}
    instead.

    rig reads a device's {!type-facts} once, when the device opens. It then
    calls the driver's OCaml functions to allocate and map memory, to load code,
    to grow its queues and to give back what they no longer use, and eight C
    functions of the driver to run work, read its times, shrink its queues and
    copy out of the device ({!section-calls}). [room] returns whether a
    submission's parts fit the device's queues, [submit] places them on the
    queues as the work of the next value of the device's timeline, and [commit]
    lets that work run. [settle] writes the times of work that ran, [measures]
    its counters, [trim] gives back what the queues grew into, and [copy_out]
    starts a copy of the device's memory beside its queues, which
    [copy_out_wait] waits for. A driver may leave [settle], [measures] and
    [trim] [NULL], and [copy_out] and [copy_out_wait] together.

    A device reports progress in its {e timeline word}, eight bytes of memory
    that hold a value of the device's timeline. [Rig]'s preamble and Timelines
    section define values, reaching and committing. While the device is live,
    the word holds the last committed value [v] such that the work of every
    value up to [v] has completed, or the last value before [v]'s {e group}: a
    driver may write the word once for a run of consecutive values, its group,
    storing the group's last value once all of the group's work has completed.
    Such a driver's interface states the most values a group holds, and so how
    many later values a wait for a value may also wait for. Only the driver
    writes the word, and the word never moves backwards. rig reads it to learn which values the device has reached, and
    other devices' queues may wait on it. After a loss the word may go on to
    show dropped values ([Rig]'s Loss section).

    The life of a device, as its driver sees it, goes like this:
    {ol
    {- [Rig.open_] calls the opener's [make] with the address of the
       device's word ({!type-opener}) and reads the new device's facts.}
    {- rig allocates, maps and frees memory, loads and unloads code, and
       hands work to the device through the C functions.}
    {- rig loses the device for a {!Driver.Fault}, a failed [submit],
       [commit], [copy_out] or [copy_out_wait], a hang, a close, a failure
       of the process, a fork, or the loss of a device whose value its queue
       waits for.}
    {- rig calls {!Driver.stop} once no call of the driver is in flight on
       the device ({!Driver}). Once the word shows the device's last
       submitted value, the last value rig gave the driver's [submit], rig
       frees the device's remaining memory and unloads its images, and the
       word may pass to a device that opens later. rig frees a word of the
       driver's own once no other device's work reads it
       ({!type-facts}). rig keeps the device's handle while the program
       holds the device.}}

    Each function's doc says what it does, and a driver's implementation
    must do that. Further obligations say "must".

    While rig is 1.x, a minor release may change {!Driver}, {!Io}, the
    records they take and return, and [rig_edge.h]'s structures. The types
    [Rig] re-exports, [Rig.Buffer.kind] and [Rig.Buffer.dma], change only
    as [Rig] does. A driver outside rig must pin the exact rig version it
    builds against. *)

(** {1:facts Facts}

    A device's {e facts} are what rig reads of it once, when it opens
    ({!type-facts}). *)

(** The type for the kinds of a device's memory. *)
type memory =
  | Device  (** The device's own memory. *)
  | Pinned
      (** Page-locked host memory that the device's driver allocates for
          the device, which both the device's work and the host address.
          rig asks for none on a device that declares [host_addresses]. *)
  | Mapped
      (** The device's own memory, which the host also addresses through a
          write-combined window. rig asks for it only on a device that
          declares [mapped], and stores into the window only inside its own
          calls, each followed by {!Driver.flush}. *)

(** The type for a driver's answer to a request to map memory
    ({!Driver.val-map_host}, {!Driver.val-map_peer}). *)
type 'region mapping =
  | Maps of 'region  (** The region over the memory. *)
  | Never
      (** The device does not map this memory, now or later, such as pages
          mapped read-only. *)
  | No_room
      (** The device has no room for the mapping now, such as under a limit
          on locked memory or on mappings. rig may return memory and ask
          once more. *)

(** The type for the work of a part, as [rig_edge.h] tags it. *)
type kind =
  | Words  (** 32-bit words placed on the queue. *)
  | Fill  (** A C function called with the queue's context. *)
  | Copy
      (** A copy of rows of bytes between memory of the device, or a fill of
          its memory with a byte. *)
  | Launch  (** A function of an image run over a grid of groups of threads. *)

type queue = {
  name : string;
      (** The queue's name, such as ["COMPUTE:0"]: its lane in a profile. *)
  runs : kind list;  (** The kinds of work the queue runs. *)
}
(** The type for a device's queues. rig places each part of a submission on
    one of them, and orders it after the parts of other queues it follows
    ({!section-calls}):
    {ul
    {- A copy goes on the queue of the last earlier part of its submission
       that it follows, where that queue runs [Copy], and otherwise on the
       device's {e copy engine}, the queue its facts name in [copy_engine]
       ({!type-facts}), where rig's own copies go.}
    {- Words go on the first queue whose [runs] lists both [Launch] and
       [Words], and otherwise on the first that lists [Words].}
    {- A launch or a fill goes on the first queue whose [runs] lists its
       kind.}} *)

(** The type for how a device's word advances. *)
type completion =
  | Store  (** A store that the driver places on a queue writes the word. *)
  | Host
      (** The host writes the word, from the driver's handler or before the
          driver's [submit] or [commit] returns ({!section-calls}). Once
          committed work has completed, the word must move with no further
          call of rig's, since another device's queue may wait on it while
          rig blocks in that device's driver. *)

(** The type for the producers a device's queues wait for. A {e producer}
    is a device whose value another device's work waits for. rig waits on the
    host for the producers a device's queues do not wait for. *)
type waits = {
  stores : bool;  (** Its queues wait for a [Store] producer. *)
  hosts : bool;  (** Its queues wait for a [Host] producer. *)
}

(** The type for what compiled code needs from a device, a record that the
    driver's ABI library declares under its key. *)
type capability = Capability : 'a Type.Id.t * 'a -> capability

type 'region facts = {
  arch : string;  (** The device's architecture, such as ["gfx1100"]. *)
  budget : int;
      (** The bytes of own memory the device should hold at most: the
          [total] of {!Driver.val-capacity} where the driver reports one. *)
  queues : queue list;  (** The device's queues. *)
  copy_engine : int option;
      (** [Some i] if the device's copy engine is the queue at index [i] of
          [queues], and [None] if it has none. A copy engine other than the
          first queue lets copies run beside the first queue's work. *)
  completion : completion;  (** How the word advances. *)
  waits : waits;  (** The producers its queues wait for. *)
  may_block : bool;
      (** Whether [room], [submit] and [commit] ({!section-calls}) may block
          on the device's own earlier work, its own transfers or its
          library's back-pressure. Where they may, rig counts them
          ({!Driver}), so {!Driver.stop} never runs while one blocks. *)
  hang_ms : int option;
      (** [Some n] if rig loses the device once its own committed work has
          kept the word still for [n] milliseconds, and [None] if no time
          loses it. A driver declares one only where a wait has no other way
          to find a device that died, such as a GPU it drives without a
          kernel driver. [n] must be at least [1]. The clock starts at a
          wait, so the loss comes [n] ms or more after the work stalled.
          [Rig]'s Hangs section states when the clock starts and starts
          again. rig passes the loss's reason, ["no progress for n ms"], to
          {!Driver.stop}. *)
  maps_host : bool;
      (** Whether the device maps host memory of its machine that starts on a
          page ({!Driver.map_host}). *)
  host_addresses : bool;
      (** Whether the host addresses every region the device allocates, with
          a [host] address in each one's location ({!Driver.locate}). The
          host then reaches the device's memory and copies it, rig asks for
          none of the device's [Pinned] memory, and it asks for [Device]
          memory where its caller asks for [Mapped] memory. *)
  mapped : bool;
      (** Whether {!Driver.alloc} makes [Mapped] memory, whose location's
          [host] address is the window's ({!Driver.locate}). rig asks for
          [Mapped] memory only where it is [true] and [host_addresses] is
          [false]. *)
  alignment : int;
      (** The power of two that the address of every region {!Driver.alloc}
          makes is a multiple of, for every memory kind: its [address] and
          its [host] address ({!Driver.locate}). *)
  granules : (int * int) list;
      (** The units in which the driver takes the device's own memory, the
          memory that counts in its budget: pairs [(from, unit)] by
          increasing [from], the first's [0], each [unit] a power of two of at
          least [4] bytes, rig's word, and none below the one before. A
          region of [n] bytes takes a whole
          number of the [unit] of the last pair whose [from] is at most [n],
          and counts so in the budget ([Rig.allocation]). [[(0, 4)]] states
          no unit beyond the word. *)
  cache_bytes : int option;
      (** [Some n] with [n] the bytes of the device's last-level cache
          ([Rig.cache_bytes]), and [None] where the driver does not know it.
          [n] must be at least [1]. *)
  compute_units : int option;
      (** [Some n] with [n] the device's compute units ([Rig.compute_units]),
          and [None] where the driver does not know them. [n] must be at least
          [1]. *)
  counters : (string * int) list;
      (** The counters the device measures around each launch of a value
          that [submit] timed, each with how many values it has, at least
          [1], in the order [measures] writes them ({!section-calls}). It is
          [[]] iff the device measures none, whose [measures] is [NULL]. *)
  capability : capability;
      (** The ABI record, filled when the device opened. *)
  word : 'region;
      (** The timeline word: the word [make] was given ({!type-opener}),
          whose location's host address is that word's. Other devices' work
          may read it through rig's array. A device whose work cannot write
          that word, such as a device of another machine, has a {e word of
          the driver's own} instead. rig reads a word with another host
          address, or none, through {!Driver.signaled}, and raises the given
          word to each value it reads. A word whose host address is not the
          one rig gave counts as the driver's own, also one the opener's
          caller gave [make]. rig frees a word of the driver's own
          ({!Driver.val-free}) only after {!Driver.stop}, and never frees
          the word it gave. *)
  bus : string option;
      (** The bus address of the device's PCI function on its machine, such
          as ["0000:03:00.0"], or [None] for a device that has none, such as
          a Metal device or a device of another machine. *)
  edge : nativeint;
      (** The address of the device's C state, valid until its stop returns
          ({!Driver.stop}). The state's first member must point to the
          driver's [struct rig_driver] of [rig_edge.h] ({!section-calls}). *)
}
(** The type for the facts of a device. A {!Driver.Fault} while rig reads
    them makes the open return [Error]. The open raises [Invalid_argument]
    if [copy_engine] names no queue of [queues] or one whose [runs] lacks
    [Copy], [hang_ms], [cache_bytes] or [compute_units] is below [1],
    [alignment] is not a power of two, [granules] is empty, starts from
    other than [0], does not
    increase or has a unit that is not a power of two of at least [4] or is
    below the one before,
    [edge] is [0n], or the state's first member is [NULL]. rig
    checks nothing else of [edge]. A region {!Driver.alloc} makes that breaks
    [host_addresses] or [alignment], or [Mapped] memory without a [host]
    address, is a fault of the device: rig frees the region and loses the
    device, and the allocation raises [Rig.Lost]. *)

(** {1:calls The C functions}

    A driver's [struct rig_driver] holds eight C functions, which rig calls with
    the facts' [edge]. They return the constants of [rig_edge.h].
    {ul
    {- [room] is given the parts and the number of waits the [submit]
       after it is given. It returns [RIG_FITS] if the parts and the waits
       fit the device's queues now, and [RIG_LATER] if they fit once one of
       its values is reached. It returns [RIG_GROW] for parts and waits that
       exceed the device's queues as they are but fit once they grow
       ({!Driver.val-grow}), and [RIG_NEVER] for parts and waits that
       exceed the device's empty queues however they grow, for parts that
       name work it does not run or have kind [0], and for a launch whose
       grid or group is empty or exceeds the device's or the function's
       limits, or whose shared memory exceeds the function's.}
    {- [submit] encodes the parts on the device's queues as the work of the
       value it is given, after the waits it is given and the device's earlier
       work. Its calls are given the values [b + 1], [b + 2], … in order,
       where [b] is the value the word given to [make] holds when [make]
       returns. Each part
       names its queue, by its index in [queues], and the parts of other
       queues it starts after ([struct rig_part] in [rig_edge.h]). When it
       returns, all of the value's work is on the queues, though the device
       may hold it until it is committed. It returns [RIG_COMMITTED] if every
       value up to its own is committed, [RIG_OK] if its value is only
       encoded, and [RIG_FAILED] if it failed, which loses the device. For a
       value rig times, for a profile or for a run's times, it is given a
       pair of times, where it must write when the value's work started and
       ended on the device, on the host's clock ([rig_now_ns] in
       [rig_edge.h]), or leave both [0] for work it cannot time. It writes
       them before the word shows the value if [settle] is [NULL], and before
       [settle] of the value returns otherwise. rig gives the pair to no other
       value until then.}
    {- [commit] is given a value [v] no greater than the last value given to
       [submit], and lets the work up to [v] run. Once that work has
       completed, the device writes [v] or a later value into the word.
       Committing a committed value must do nothing. It returns [RIG_OK], or
       [RIG_FAILED], which loses the device.}
    {- [settle] is given a value [v] that [submit] timed, once the word
       shows [v], and must write [v]'s times if it has not. rig calls it
       before it reads them, or before it gives their pair to another value.
       It may call it more than once for a value, one call at a time, and a
       later call finds the times written and leaves them. A value of a
       device lost first may get no call. A driver whose device's work
       writes the word, with no host code between the work's end and the
       word, has the work stamp its start and end in the driver's own
       memory, and converts the stamps to the host's clock in [settle], or
       in a later [submit] once [v]'s work has completed. [settle] never
       waits for the device's work. It may read a clock of the device, with
       one call of the operating system or a read of the device's registers.
       It returns [RIG_OK], or [RIG_FAILED] if it could not write the times,
       such as for a stamp the work never wrote, which loses the device.
       [settle] may be [NULL] for a driver that writes the times itself
       before the word shows the value.

       The times are as exact as the driver's correlation of the device's
       clock with the host's, which its interface states. A driver converts
       in value order, and never puts a value's start before the end of the
       value converted before it, since a value's work starts once every
       earlier value's work has completed ({e device order}).}
    {- [measures] is given a value [v] that [submit] timed and that has at
       least one launch, and is [NULL] for a driver whose facts list no
       [counters]. rig names no value without a launch, so a driver keeps
       nothing for one. Given an [out] of zeroes, once the word shows [v],
       it writes the measures of [v]'s launches, in the order of its
       parts, one row of [3 + n] words each, with [n] the sum of
       [counters]' values: a status, [1] if measured and [0] if not, its
       start and its end on the host's clock, then each counter's values
       in the order of [counters]. It writes nothing for a launch it did
       not measure. Given [NULL], it frees what it kept of [v], at once or
       once the word shows [v], and later calls do not name [v]. rig calls
       it with an [out] at each read of [v]'s measures, and with [NULL]
       once, after the last. It returns [RIG_OK], or [RIG_FAILED], which
       loses the device.}
    {- [trim] gives back what the device's growths made ({!Driver.val-grow}),
       whether a [room] put it into the queues or not, so that the queues
       hold what they held at the open, and a later [room] answers
       [RIG_GROW] for parts that need a growth again. A driver may keep part
       of its growth past [trim]; its interface states which part and for how
       long. It may also give back other memory the driver keeps for the
       device's work, as its interface states. Memory that work on the
       queues still reads goes once that work completes, and [trim] never
       waits for it; a driver that gives memory back from OCaml does it at
       {!Driver.val-retire}, which rig calls after the [trim] of a
       {!Rig.free_cache}. rig calls [trim] at a {!Rig.free_cache} of the
       device, and from the second round of a reclamation for the device's
       budget ({!Rig.section-reclaim}), with no [retire] after it. It
       never calls it once the device is lost, nor while a submission is
       between a [room] that answered [RIG_GROW] and the end of its submit,
       so a growth that answered [Grown] stays for its [room]. [trim] may be
       [NULL]: rig then gives back none of the driver's growth at a
       {!Rig.free_cache}, and the driver's interface states how long its
       growth stays.}
    {- [copy_out] is given copy parts of kind [RIG_COPY], whose sources are
       the device's memory and whose destinations are memory the device
       maps, and starts copying their rows as [submit] would, part after
       part, outside the device's queues: on an engine of its own, waiting
       for none of the queues' work, and moving no word. The parts name no
       queue: [queue] is [-1] and [nafter] [0]. No destination byte is a
       source byte or lies in two parts, and the parts of one call copy at
       most 32 MiB in all. It sets [*ticket] to a value of its choice, which
       names the copy, and returns [RIG_OK], or [RIG_FAILED], which loses
       the device, and then starts nothing and sets no ticket. rig calls it
       only once the work that writes the sources and every use of the
       destinations have completed, as the word shows, and while no work it
       orders writes a source or uses a destination, so the copy runs
       beside the device's work. The driver makes every value the word
       shows visible to the copy: the copy reads every write of that
       value's work. rig never calls it on a lost device.}
    {- [copy_out_wait] is given a ticket that [copy_out] set, and returns
       once that copy writes no more: [RIG_OK] once every byte is there and
       visible to the host, or [RIG_FAILED], which loses the device, with
       the bytes unspecified. rig calls it once for each ticket, also once
       the device is lost, and before the device's stop, which never runs
       while a copy out is started and not waited for. A driver that
       declares [hang_ms] returns [RIG_FAILED] once a wait has run
       [hang_ms] milliseconds, and the copy then writes no more.}}

    rig calls the first six one at a time for each device, with [room] before
    each [submit]. It may call [copy_out] and [copy_out_wait] from several
    domains at once, at any time relative to the other six, holding none of
    its locks, and with several copies started; a driver that runs one copy
    at a time serialises the calls itself. [copy_out] and [copy_out_wait]
    may be [NULL], both: rig then copies out of the device on its queues.
    The eight must call no function of the OCaml runtime and read no OCaml
    value, since rig may call them with the runtime released. A [submit],
    [commit], [settle], [measures], [copy_out] or [copy_out_wait] that
    returns [RIG_FAILED] sets [*failure] to the driver's message, which must
    live as long as the device.

    Each submission holds [RIG_SCRATCH] bytes of {e scratch} for each of its
    parts, which rig hands to [room] and [submit] with the parts. Either may
    write the scratch and read it back during the call, such as to keep
    which of the device's engines runs each part, so that neither
    allocates. No other call uses the scratch meanwhile, and a call finds
    what an earlier call left there. A copy part's fields may differ from
    one call to the next, since a copy's ends may be a submit's buffers
    ([Rig.Submission.side]). A driver must decide again on each call
    what it derives from them.

    A driver whose [submit] always returns [RIG_COMMITTED] is never asked
    to commit. Every other driver must commit on its own at least once every
    [k] values it receives, so that the word shows each value at most [k]
    values late while work is submitted. [k] is the driver's own constant,
    which rig does not read, and the driver's interface states it.

    A driver must keep three properties:
    {ul
    {- {e Prefix order}: the work handed to each queue runs in the order it
       was handed.}
    {- {e Device order}: a value's work starts after the previous value's
       work has completed, on every queue. The driver's [submit] meets it by
       making its work wait for the queue that completed the previous
       value.}
    {- {e Observable completion}: the host learns, through the word, that a
       prefix of the values has completed, or learns that the device
       faulted.}} *)

(** {1:memory Memory} *)

type capacity = {
  total : int;
      (** The bytes of the device's own memory from which its driver
          allocates, for every process and for itself. It does not change
          while the device is open. *)
  free : int;
      (** Of [total], the bytes the driver reports it would still give, to
          any process, at the call. *)
}
(** The type for a device's memory as its driver reports it
    ([Rig.capacity]). [0 <= free <= total]. *)

type location = {
  address : int option;
      (** The region's address as the device's work addresses it, or [None]
          for memory named by its handle only. *)
  host : int option;
      (** The host address of the region's first byte, if the host addresses
          it. *)
  handle : nativeint;
      (** The driver's object for the region, such as a buffer object, a
          [CUdeviceptr] or an [MTLBuffer]. *)
}
(** The type for where a region lies. *)

type dma =
  | Bus of (int * int) list
      (** The memory's bus addresses on the device's machine, as (address,
          bytes) pairs in order, each a multiple of 4096. They hold until the
          process exits. *)
  | Dmabuf of { fd : int; offset : int }
      (** A new dma-buf file descriptor, close-on-exec, which the caller owns
          and closes, and the offset of the region's first byte in it. The
          dma-buf keeps the memory until its last reference goes, such as a
          NIC's registration of it. *)
(** The type for how another PCI function of a device's machine, such as a
    NIC, reaches a region's memory by DMA. *)

(** {1:code Code} *)

(** The type for a binary a driver took. *)
type ('region, 'image) code =
  | Loaded of 'image  (** The driver's library placed the code itself. *)
  | Place of int * ('region -> 'image * string)
      (** The code goes into [n] bytes of the device's [Device] memory. rig
          allocates a region of at least [n] bytes and calls the function
          with it, and the function returns the image and the bytes, at most
          [n], that rig places at the region's start. The driver must make
          nothing on the device before the function is called, so a [Place]
          whose function is never called leaves nothing to release. The
          function must call nothing that may block or fault. rig calls it
          as a counted call ({!section-drivers}). *)

type entry = {
  code : int;
      (** What compiled code names the function by, such as a kernel
          descriptor's address, a code address, a [CUfunction] or a
          pipeline. *)
  launch : nativeint;
      (** What the driver's [submit] reads to launch the function
          ([launch.launch] in [rig_edge.h]), such as its dispatch template and
          limits, valid while the image is loaded; [0n] for a driver whose
          queues run no [Launch]. *)
  params : int option;
      (** The number of parameter bytes, from byte [0], that the function
          reads, or [None] if the driver does not know it. rig refuses a
          launch that gives fewer, or that places a ref past them. *)
  threads : int option;
      (** The most threads a group of the function may have, or [None] if
          the driver does not know it. rig refuses a submit whose values
          set more ({!Rig.submit}). *)
}
(** The type for a function of an image, as a driver names it. *)

(** The type for a driver's answer when asked for a function of an image. *)
type entry_answer =
  | Entry of entry  (** The function. *)
  | Absent  (** The image has no function of that name. *)
  | No_memory of int
      (** The device has no memory for the bytes the function's launches
          need, such as its scratch. rig reclaims memory and asks again
          ({!Driver.val-entry}). *)

(** The type for a driver's answer when asked to grow a device's queues
    ({!Driver.val-grow}). *)
type grown =
  | Grown  (** The growth is made; the next [room] puts it into the queues. *)
  | Short of int
      (** The device has no memory for the bytes the growth takes. rig
          reclaims memory and asks again. *)

(** {1:drivers Drivers} *)

(** Drivers.

    rig counts the calls in flight on each device that is not lost, starts
    no counted call once the device is lost, and calls {!Driver.val-stop}
    once, when none is in flight. Every call of the driver's OCaml functions
    is {e counted} except {!Driver.val-facts}, {!Driver.locate},
    {!Driver.peer}, {!Driver.val-stop} and the calls after [stop]. rig calls
    [locate] and [peer] at any time, and they must call nothing that may
    block or fault. Calls of the C functions are counted where the device
    declares [may_block]. After [stop], rig calls only {!Driver.val-free},
    {!Driver.unload} and {!Driver.signaled}, and lets go of the values the
    device's submissions keep ([Rig.Submission.make]).

    A {!Driver.Fault} from a counted call, and a failed [submit] or [commit]
    of the driver, lose the device.

    rig calls a driver's functions but {!Driver.locate}, {!Driver.peer} and
    {!Driver.val-signaled} on a thread that holds no lock of rig's, of a
    driver's or of an io library's. A call of rig's made inside a lock
    raises [Invalid_argument] as it starts ([Rig]'s domains section). A
    driver must count each lock it holds while OCaml code runs, or while a
    stub runs pending signal handlers, among the locks its thread holds,
    from before the take to after the give ([rig_hold] in [rig_edge.h]).
    Its functions that may take a lock and that rig calls without its own
    check, those of its {!type-capability}, its opener's [make] and its own
    public functions, must start the same way: each must raise
    [Invalid_argument], having changed nothing, while [rig_holds ()] is not
    [0]. {!Driver.locate}, {!Driver.peer} and {!Driver.val-signaled} check
    nothing and must take no lock, since rig calls [signaled] while it
    holds a lock of its own and the other two at any time. A function that
    takes no lock may be called from a callback at any point.

    {b Warning.} Another caller must call the functions of this signature
    only as rig does, holding no lock. Nothing checks it before the call
    takes a lock. A take of a lock by a thread that holds that lock, or of
    one of rig's by a thread that holds any, raises [Invalid_argument],
    having taken nothing, but what the call did before stays done, and a
    take of another driver lock out of the driver's order can make two
    threads wait for each other for good.

    Another exception that escapes {!Driver.val-alloc}, {!Driver.val-free},
    {!Driver.val-map_peer}, {!Driver.val-map_host}, {!Driver.val-dma},
    {!Driver.flush}, {!Driver.val-image}, the function of a [Place],
    {!Driver.val-entry}, {!Driver.val-grow}, {!Driver.val-retire} or
    {!Driver.unload} on a device that is not lost also loses it, with the
    exception's text, since the call may have left the driver's state half
    changed. An [Invalid_argument] from [entry] loses nothing. Neither does any
    exception from {!Driver.val-facts}, {!Driver.locate} or {!Driver.peer}, or
    one other than [Fault] from {!Driver.val-capacity}, {!Driver.val-prepare},
    {!Driver.sleep} or {!Driver.val-signaled}.

    An asynchronous exception ([Rig]'s Errors section) can end any OCaml
    code of the driver, and rig calls {!Driver.val-stop},
    {!Driver.val-free} and {!Driver.unload} after it. A driver must
    therefore take each lock it holds while OCaml code runs immediately
    before the handler that gives it back, with no allocation or call in
    between, and must give it back first in both the return and the raise,
    as [Mutex.protect] does.

    rig calls the driver's functions but {!Driver.locate}, {!Driver.peer}
    and {!Driver.val-signaled} with the calling thread's signals blocked,
    all but those a fault raises ([rig_mask] in [rig_edge.h]), and gives the
    thread its mask back once it has recorded the call's outcome. A signal's
    handler therefore runs in a driver only where the driver unblocks
    signals: inside its waits, each of which calls [rig_unblock] right
    before its blocking step and [rig_block] right after it, whether the
    step returns or raises, and whose step releases the OCaml runtime while
    it blocks, as a blocking stub does. [rig_block] runs the handlers of the signals
    that came during the wait first, so an exception a handler raises ends
    the wait, and the call as an asynchronous one does. A signal that comes
    elsewhere in the call runs its handler at the call's next wait or once
    the call has returned. The driver's functions that start with the check
    of [rig_holds ()] above block signals the same way for their whole run.
    Its finalisers and exit handlers block them with [rig_shield], waits
    included, so that no signal's exception escapes them into the code they
    interrupt or skips the exit handlers after them. A thread the driver
    starts blocks them for its life, so that a signal sent to the process
    runs its handler on a thread of the program's. On Windows, where OCaml
    has no signal masks, none of these block a signal: its handler runs at
    any allocation or poll point of a driver's function, finaliser or exit
    handler. A driver's OCaml code counts its locks and blocks signals
    through [Rig_edge_primitive].

    rig guarantees these properties, so that a driver checks none of them:
    {ul
    {- it frees each region at most once, on its device, and never again
       after a [free] of it raised;}
    {- it frees a region only after every {!Driver.val-map_peer} region over
       it;}
    {- it calls {!Driver.peer} and {!Driver.val-map_peer} with two distinct
       devices of the driver;}
    {- it calls {!Driver.val-dma} only with a region {!Driver.val-alloc}
       made, on a device that is not lost;}
    {- it unloads each image once, never while a call of
       {!Driver.val-prepare} or {!Driver.val-entry} on it runs, and calls
       those only on a loaded image;}
    {- it stores into the window of [Mapped] memory only inside its own
       calls, and calls {!Driver.flush} at the end of each, on the thread
       that stored, and it calls {!Driver.val-stop} neither during the
       stores nor during the flush;}
    {- it bounds hangs itself ([hang_ms]), so {!Driver.sleep} never times out
       work.}} *)
module type Driver = sig
  type t
  (** The type for open devices of the driver. *)

  type region
  (** The type for memory of a device. *)

  type image
  (** The type for loaded code. *)

  exception Fault of string
  (** [Fault why] reports that the device faulted. Any counted call may raise
      it. *)

  val key : t Type.Id.t
  (** [key] identifies the driver. rig asks {!val-map_peer} only of two
      devices with the same key. *)

  val facts : t -> region facts
  (** [facts d] is [d]'s facts. *)

  (** {1:driver_memory Memory} *)

  val alloc : t -> memory -> int -> region option
  (** [alloc d m n] is [n] bytes of [d]'s memory [m], or [None] if [d] has
      none. [n] is positive and a multiple of 4, [Rig.word], so the region
      holds a buffer's bytes past its length up to a whole word. Counted. *)

  val free : t -> region -> unit
  (** [free d r] gives back [r], which is a region {!val-alloc} made, a
      mapping {!val-map_peer} or {!val-map_host} made, or [d]'s word of the
      driver's own ({!Rig_edge.type-facts}). rig frees [r] a single time,
      when no work of [d] that uses it can run, and may free it after
      {!val-stop}. *)

  val capacity : t -> capacity option
  (** [capacity d] is [d]'s memory as its driver reports it at the call, or
      [None] where the driver reports none. Its [total] is [d]'s [budget]
      fact ({!Rig_edge.type-facts}), and its [free] counts as held what rig
      holds of [d]'s memory, cache included. It allocates nothing on the
      device. The driver's interface states where both numbers come from
      and what [free] leaves out. Counted. *)

  val locate : region -> location
  (** [locate r] is where [r] lies. *)

  val peer : t -> t -> bool
  (** [peer d d'] is [true] iff {!val-map_peer}[ d d'] maps [Device] memory of
      [d']. It must return its result from what [d] and [d'] learned when they
      opened, also once either is lost. *)

  val map_peer : t -> t -> region -> region mapping
  (** [map_peer d d' r] maps for [d] the memory of [r], any memory of [d'].
      [d]'s GPU may already map [r]'s memory, through [r] or another region.
      Each region must keep the memory mapped until rig frees it. Counted. *)

  val map_host : t -> int -> int -> region mapping
  (** [map_host d p n] maps for [d] the [n] bytes of host memory at [p]. [p]
      starts a page and [n] is positive. rig calls it only where [d]
      declares [maps_host]. The region must map the whole pages that hold
      the [n] bytes, so that work reaches through it each word of the
      allocation's last bytes ([Rig]'s Words section), and they must stay
      mapped until the region is freed ({!val-free}). Counted. *)

  val dma : t -> region -> fn:string -> (dma, string) result
  (** [dma d r ~fn] is how the PCI function at the bus address [fn] of [d]'s
      machine, such as ["0000:41:00.0"], reaches all of [r]'s bytes by DMA,
      or [Error why] if it cannot, [why] naming the cause, such as a memory
      BAR smaller than the GPU's memory. It is [Error why], [why] naming
      [fn], if [fn] is not a bus address or names no function of the
      machine. rig calls it only with a region {!val-alloc} made. Counted.

      The driver decides whether [fn] reaches the memory where it lies, and
      must return [Error] rather than move the memory where [fn] reaches it.
      It must make the memory visible to [fn] after each value's work that
      wrote it, and visible to the device's later work after [fn] wrote it
      and a call of rig's submits that work.

      For [Bus], the driver must keep the memory where it is, out of any
      other allocation, and keep [d]'s function from any other open, until
      the process exits, whatever rig frees or stops meanwhile. *)

  val flush : t -> unit
  (** [flush d] makes the calling thread's earlier stores into the windows
      of [d]'s [Mapped] memory visible to the work of every submission that
      follows its return, on any device: it drains the thread's
      write-combining buffers and pushes their writes into the device's
      memory. On a device without [Mapped] memory it does nothing. rig calls
      it on the thread that stored, at the end of each of its calls that
      stored. Counted with the stores before it, so {!val-stop}, which may
      unmap the windows, runs neither during the stores nor during the
      flush. *)

  (** {1:driver_code Code} *)

  val image : t -> string -> ((region, image) code, string) result
  (** [image d b] takes the binary [b], or is [Error why] if [d] refuses it.
      Counted. *)

  val entry : image -> string -> entry_answer
  (** [entry i f] is [Entry e] with what the driver needs to launch [i]'s
      function [f], or [Absent] if [i] has no function [f]. It must make what
      a launch of [f] needs and {!val-prepare} did not, such as [f]'s scratch
      memory, so that the driver's [submit] allocates nothing to launch [f].
      A second call for [f] must make nothing new. rig calls it only after a
      [prepare i f] with a positive [still_ms] answered [true], and it must
      not wait for what [prepare] made. Counted.

      It is [No_memory n], having made nothing, if the device has no memory
      for the [n] bytes [f]'s launches need. rig then runs the rounds of
      reclamation an allocation does, asks again after each, and raises
      [Rig.Out_of_memory] after the last.

      Raises [Invalid_argument] with the driver's reason if [f] needs more
      than the device offers, where the driver finds that only after the
      load, here or in what [prepare] made. *)

  val prepare : image -> string -> still_ms:int -> bool
  (** [prepare i f ~still_ms] makes the part of what a launch of [i]'s
      function [f] needs that is slow to make, such as a compiled pipeline.
      It starts making it, unless [f] has an entry or a [prepare] started
      it, then waits for it at most [still_ms] milliseconds. The start
      returns without waiting, so that the device makes several functions
      concurrently when rig prepares each before asking for any. The wait
      unblocks signals as every wait does ({!Rig_edge.section-drivers}). rig
      calls it with [still_ms] [0] to start without waiting, and with a
      positive one before an {!val-entry}, until it answers [true].

      It is [true] once nothing started for [f] is being made, and [false]
      only while something is. What it started stays [i]'s until the
      unload, through an exception too, and every [entry i f] answers from
      it as if it made it itself, a refusal included. If the host has no
      memory for the start, it starts nothing and raises [Out_of_memory] at
      a positive [still_ms]; at [0] it reports nothing, and the next call
      with a positive [still_ms] starts again. Answering [true] at once is a
      valid [prepare], as on a device whose [entry] makes nothing slow.
      Counted. *)

  val unload : t -> image -> unit
  (** [unload d i] releases what {!val-image}, {!val-prepare} and
      {!val-entry} made for [i]. rig calls it once no work of [d] that runs
      [i] can run. The region of a [Place] is not [i]'s, and rig frees it
      after. Counted. *)

  (** {1:driver_queues Queues} *)

  val grow : t -> grown
  (** [grow d] makes what [d]'s queues need to hold the parts of the
      submission whose [room] last answered [RIG_GROW] on the calling thread
      ({!Rig_edge.section-calls}). It changes nothing the C functions read:
      a later [room] puts what it made into the queues. Once it has answered
      [Grown], [room] must not answer [RIG_GROW] for those parts again,
      whatever other submissions' growths answer, and rig calls no [trim]
      of [d] until that submission's submit ends.

      It is [Short n] if [d] has no memory for [n] bytes the growth takes.
      What it made stays for a later [room]. rig then runs a round of the
      reclamation an allocation runs, for [d]'s budget and the host's, and
      asks [room] again, which answers [RIG_GROW] anew for parts that still
      need a growth.

      rig calls it on the thread whose [room] answered [RIG_GROW], after
      that answer and before that thread calls [room] again, while the C
      functions may run on other threads for other submissions. A
      submission asks at most four times, as an allocation tries: after the
      last, a [Short n] raises [Rig.Out_of_memory] with [n]. A driver whose
      [room] never answers [RIG_GROW] is never asked. Counted. *)

  val retire : t -> unit
  (** [retire d] gives back the memory that [trim] or a [room] took out of [d]'s
      queues, or a growth made that no [room] put in them, and that no work of
      [d] still reads, as [d]'s word shows. It may also replace memory that the
      functions an image's {!val-entry} set up share, until its {!val-unload},
      with less that still serves them, as the driver's interface states. It
      never waits for [d]'s work: memory that work still reads stays for a later
      [retire], or for a time the driver's interface states. rig calls it at
      each {!Rig.free_cache} of [d], after [trim], while other threads may
      submit to [d], run its growths and call any of its functions, [retire]
      included, and never once [d] is lost. A driver with nothing to give back
      does nothing. Counted. *)

  (** {1:timeline Timeline} *)

  val signaled : t -> int
  (** [signaled d] is the value in [d]'s word, read with acquire order. rig
      calls it only for a word of the driver's own
      ({!Rig_edge.type-facts}), also after {!val-stop}, until it frees that
      word. Counted until {!val-stop}. After it, rig drops its faults. rig
      may call it while it holds a lock of its own, so it must not block or
      call rig. *)

  val sleep : t -> seen:int -> still_ms:int -> unit
  (** [sleep d ~seen ~still_ms] blocks on the device's events until the word
      differs from [seen], and must return, or raise {!Fault}, at the latest
      after [still_ms] milliseconds. It must return immediately if the word
      already differs. It may return earlier, on an event of other work or a
      timer of the driver's own, since rig reads the word again after every
      return and sleeps again while it is unmoved. rig may call it while the
      driver's [submit] or [commit] runs. Counted.

      rig also calls it with [still_ms] [0] on a device whose work another
      device's queue waits for, to raise a fault the driver recorded. It must
      then read that record and return.

      An exception other than {!Fault} that escapes [sleep] loses nothing
      ({!Rig_edge.section-drivers}). The driver must record each event it
      consumes, such as a fault's report, before it consumes it, so that the
      next call of [sleep] still raises {!Fault} for it.

      Raises {!Fault} once the device has faulted. *)

  (** {1:stopping Stopping} *)

  val stop : t -> fault:string option -> unit
  (** [stop d ~fault] stops the lost [d] and must not wait for its work.
      rig calls it only at [d]'s close or at an open of its name, with no
      counted call of [d] in flight.
      [fault] is [Some why] if rig lost [d] for a {!Fault} of a counted call
      or for its hang bound ([hang_ms]), and [None] otherwise.
      {ul
      {- The driver must write the last value given to its [submit] into
         the word, with release order, also when that [submit] failed, and
         only once no work of [d] runs, since rig then frees the memory that
         work uses. If no work runs when [stop] is called, the driver writes
         it before [stop] returns. Otherwise the queues' releases write it,
         or the driver does once that work runs no more.}
      {- The driver must drop the work [d] encoded that runs only once
         committed, such as an open command buffer.}
      {- [stop] must release nothing rig made. rig frees each region and
         unloads each image itself, also after [stop].}
      {- [stop] must release what the driver made to run work, such as its
         queues, and must not wait for that work. A word of the driver's
         own, and what {!val-signaled} needs to read it, must stay until rig
         frees the word.}
      {- Once the word shows the last value given to [submit] and [stop] has
         returned, no write of [d] or of its work to the word may land,
         since the word then passes to a later device.}}
      After [stop], rig calls {!val-free} and {!unload} only once the word
      reads that last value, also after a [stop] that raised, such as one an
      asynchronous exception ended before it ended the device's work. It
      calls them uncounted and drops their faults.
      They may come after an open of the same hardware has made a new device
      of this driver, and must touch nothing of the new device. *)
end

(** Memory that the host reads and writes through calls.

    An io library holds memory that the host does not address, such as a
    file, in {e regions} of its own making. It gives each to rig as a buffer
    of an io device ([Rig.open_io], [Rig.Buffer.of_io]), a device that runs
    no work and makes no memory. rig calls the library's functions on the
    region, synchronously, in the caller. It counts its calls of {!Io.read},
    {!Io.write} and {!Io.pages}, and of {!Io.free} on a device not lost, as
    a driver's ({!section-drivers}): a close of the io device waits for
    them. An exception they raise reaches the caller and loses nothing,
    since no work of the device can see a change it left half done. The
    library must leave each region readable, writable and freeable after an
    exception escapes any of its calls.

    The library must count its locks, check its own functions and give back
    its locks as a driver does ({!section-drivers}). *)
module type Io = sig
  type region
  (** The type for the library's memory. *)

  val free : region -> unit
  (** [free r] gives [r] back. rig calls it once [r]'s buffers are
      unreachable. *)

  val read : region -> at:int array -> dst:int array -> len:int array -> unit
  (** [read r ~at ~dst ~len] reads, for each [i], the [len.(i)] bytes at
      [at.(i)] in [r] into host memory at [dst.(i)], and returns once every
      byte is there. rig calls it with arrays of one length, at least one,
      every [len.(i)] positive, and no two runs' bytes in host memory in
      common, so the library may read the runs in any order and at once. A
      copy hands one call the rows of all its boxes where they share no
      byte of its destination ({!Rig.Buffer.submit_copy}).

      Raises [Sys_error] for a failure of the memory, such as a file
      truncated since it was opened, and only once no read it began still
      writes memory. The bytes of the runs are then unspecified. *)

  val write : region -> at:int -> src:int -> len:int -> unit
  (** [write r ~at ~src ~len] writes the [len] bytes of host memory at [src]
      at [at] in [r].

      Raises [Sys_error] for a failure of the memory, as {!read}. *)

  val pages :
    region ->
    (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
    option
  (** [pages r] is [r]'s bytes as host memory, or [None] if the library never
      maps them. The mapping is [r]'s memory, so {!read} and {!write} see
      writes through it, and it sees theirs. For [r] given for reading
      ([Rig.Buffer.access]), a write through the mapping must not reach [r].
      rig asks once per region, at its first borrow that gets a result, and
      keeps the result.

      A device other than the host maps the pages where its driver maps host
      memory ({!Driver.map_host}). Some drivers refuse pages mapped
      read-only, so a library maps a region given for reading as the
      process's own copy, as a private mapping of a file is. Some refuse a
      shared mapping of a file, and their devices then copy through staging
      memory.

      Raises [Sys_error] for a transient failure, such as too many open
      files. The borrow raises it, and the next borrow asks again. *)

  val prefetch : region -> at:int -> len:int -> unit
  (** [prefetch r ~at ~len] asks the library to read the [len] bytes at [at]
      in [r] ahead, before a device other than the host reaches them through
      {!pages}. It is a hint, and must raise nothing. *)
end

(** {1:opening Opening} *)

type 'a opener = {
  name : string;  (** The device's name, without a machine suffix. *)
  driver : (module Driver with type t = 'a);  (** The device's driver. *)
  make : word:nativeint -> ('a, string) result;
      (** Opens a new device handle, whose timeline word lies at the host
          address [word]. *)
}
(** The type for openers of named devices. Making an opener does no I/O and
    opens nothing. [make ~word] opens the device, and returns [Error] when
    the device cannot be opened, such as when the hardware is missing.
    [Rig.open_] calls [make] only when no device of [name] is open on its
    machine. It gives it the address of the device's word in rig's array
    of timeline words ([rig_words] in [rig_edge.h]), and the device's
    values start after the value the word holds. [make] may raise that
    value, never lower it, and an [Error] leaves no work that writes the
    word, which rig then gives to a later device. A success hands the handle
    to rig, which stops it ({!Driver.stop}) at the device's close, or at an
    open of its name once it is lost. A caller that calls
    [make] itself owns the handle and must stop it, and gives it 8 bytes of
    host memory, aligned to 8, that live as long as the handle. Each
    driver's opener states whether [make] opens another handle while an
    earlier one is not stopped. A [make] that may take a lock must raise
    [Invalid_argument], having opened nothing, while its thread holds one
    ({!section-drivers}). *)
