(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Dev keeps the table of open devices, and runs each device's timeline
    and loss.

    A device is four records. It takes a slot, its index, whose C line
    ([struct rig_line] in [rig_stubs.h]) holds its timeline and state, and
    whose word, in rig's array, lives for the process. The OCaml record
    ({!Def.device}) holds its facts, and its {!Def.live} its memory lists and
    what only its work needs. The C record ([struct rig_device]) holds its
    reason, its counted calls, its turn and the waits its queues hold on other
    devices. Its stop releases what the device needs only to run work. Once it
    has stopped and nothing of it remains to give back, its slot goes to a later
    device ({!section-owed}), whose timeline goes on from the slot's word
    ({!Def.device.base}), and an earlier device's points are answered from the
    slot's line. This module implements {!Rig}'s opening and closing
    ({!Rig.section-devices}), waits on a timeline ({!Rig.section-timeline}) and
    loss ({!Rig.section-loss}).

    Any domain may call any function. A device's lock ({!protect}) guards the
    mutable fields of its {!Def.live}. No driver call and no wait runs under
    it but a lost device's read of a word of its driver's own ({!stopped})
    and a read of its next value ({!next_value}), which waits for its C
    mutex alone, and it is not reentrant. The host is never lost. The life
    of a device from its loss to its stop, and what a fork does, are in
    {!section-loss}. {!Rig.section-timeline} and {!Rig.section-loss} state
    what timelines and a loss mean to a caller. *)

open Def

exception Lost of device * string
(** {!Rig.Lost}. *)

exception Out_of_memory of device * int
(** {!Rig.Out_of_memory}. *)

val word_bytes : int
(** [word_bytes] is {!Rig.word}, the least unit a driver takes memory in
    ({!Rig_edge.type-facts}'s [granules]). *)

val host : device
(** [host] is {!Rig.host}, of index [0]. *)

(** {1:locks Locks} *)

val protect : device -> ('a -> 'b) -> 'a -> 'b
(** [protect d f x] is {!Lock.protect} of [d]'s lock. *)

val check_held : string -> unit
(** [check_held fn] raises [Invalid_argument] naming [Rig.fn] if the calling
    thread holds a lock ([rig_holds] in [rig_edge.h]), as a call made inside
    a lock does ({!Rig.section-domains}). Every function of {!Rig} that may
    take a lock calls it first, before it changes anything, but {!Rig.fail},
    which reads [rig_holds] itself; [fn] is the function's name in {!Rig},
    such as ["Buffer.create"]. It allocates nothing unless it raises. *)

(** {1:table The table of devices} *)

val of_index : int -> device
(** [of_index i] is the last device that took the slot [i], {!host} for [0]
    or a slot no device took. *)

val owns : device -> int -> bool
(** [owns d p] is [true] iff [p] is a point of [d]: of [d]'s slot, and above
    the value [d]'s timeline started after. *)

val drain_all : (unit -> unit) ref
(** [drain_all] drains every device ({!Memory.drain_all}), which may free
    their slots. {!Memory} sets it. An open that finds every slot held
    collects and calls it once before it is [Error]. *)

val iter : (device -> unit) -> unit
(** [iter f] applies [f] to each published device other than the host, lost
    ones included, in index order. *)

val is_host : device -> bool
(** [is_host d] is [true] iff [d] is {!host}. *)

val is_io : device -> bool
(** [is_io d] is [true] iff [d] is an io device. *)

val compute_units : device -> int option
(** [compute_units d] is {!Rig.compute_units}[ d]. The host's is asked of the
    pool, so that rig's start does not take the pool's count; every other
    device's is the one it opened with. *)

val same_machine : device -> device -> bool
(** [same_machine d d'] is [true] iff [d] and [d'] are devices of one
    machine. *)

val host_of : device -> device
(** [host_of d] is {!Rig.host_of}[ d]. *)

val machine_of : device option -> machine
(** [machine_of d] is the machine of a device opened beside [d], this one for
    [None]: {!Rig.open_}'s [machine]. *)

val reaches : device -> device -> bool
(** [reaches d d'] is {!Rig.reaches}[ d d']. *)

val open_driver :
  ?software:bool ->
  (module Rig_edge.Driver with type t = 'a) ->
  machine:machine ->
  name:string ->
  (word:nativeint -> ('a, string) result) ->
  (device, string) result
(** [open_driver (module D) ~machine ~name make] is {!Rig.open_} on
    [machine], or {!Rig.open_host} for [Hosts]. [make] is given the device's
    slot's word ({!Rig_edge.type-opener}). Concurrent opens of one name
    wait for the first. It reads the device's facts before it puts the
    device in the table. A fault while reading them stops the handle and is
    [Error], and facts that break the driver's contract stop the handle and
    raise [Invalid_argument]. With [software] (defaults to [false]),
    {!Rig.runs_on_host} is [true] of the device, and misuse raises under
    {!Rig.software}'s name. *)

val open_io : machine:machine -> string -> (device, string) result
(** [open_io ~machine name] is {!Rig.open_io} on [machine]. Concurrent opens
    of one name wait for the first. *)

val open_timeouts : unit -> int
(** [open_timeouts ()] is {!Rig.open_timeouts}[ ()]: the waits on the
    table's lock that its 200 ms ended ({!Lock.timeouts}). *)

(** {1:local Values per device} *)

type 'a key
(** The type for {!Rig.Local} keys. *)

val new_key : (device -> 'a) -> 'a key
(** [new_key init] is {!Rig.Local.new_key}. *)

val local : 'a key -> device -> 'a
(** [local k d] is {!Rig.Local.get}. *)

val drop_values : device -> unit
(** [drop_values d] drops every key's value on [d]. A get on [d] from then on
    stores nothing. {!close} and an open of [d]'s name call it once [d]'s stop
    returned. *)

(** {1:loss Loss and stops}

    A counted call is a driver call on a live device that the device's stop
    never overlaps ({!counted}). Every driver call on a live device is
    counted except [locate] and [peer].

    Every call of a driver's or an io library's OCaml functions but
    [locate] and [peer] runs with the calling thread's signals blocked
    ({!masked}), so that a signal's handler runs in a driver only
    inside its waits (rig_edge.mli's Drivers section). Each of {!counted},
    {!give}, the stops and the opens gives the mask back once it has
    recorded the call's outcome.

    A device's state is one word of its C line:
    {v
    Live ─loss─> Losing ─spread─> Owed ─claimed─> Stopping ─returned─> Ended
    any state, in a forked child, for a device whose work is the parent's
      ─> Orphaned
    v}
    {!lose}, {!close}, {!fail}, a wait past a hang bound and a failure of the
    driver's [submit] or [commit] lose a device. The first loss records its
    reason and the value the word read at the loss, then spreads along queue
    waits as {!Rig.section-loss} states, with the reasons {!Rig.Lost} lists. The
    stop is then owed. Only {!close} and an open of the device's name run it,
    once no counted call on the device is in flight: never the call that lost
    the device, where the exception that lost it may land again. A fault of the
    stop is dropped, and another exception it raises is raised again once the
    state has moved on.

    Each close, and each open of the name until one finished, then ends the
    Ended or Orphaned device, whichever call ran the stop: it drops the device's
    values ({!drop_values}) unless it is Orphaned, calls {!answered}, and
    removes the device's names, last. A step that raises leaves the names, by
    which the next open of the name and the next close of the machine's host
    find the device and end it again.

    An Ended device is {e Stopped} once its word reads its last submitted value,
    the stopped of {!Rig.section-stops}. An io device is Stopped as soon as it
    is Ended, since its reads and writes run inside the calls that ask for them.
    Work a driver's device took before the loss may run until then, so only then
    are its memory and objects given back. Its word, records and line stay for
    the process.

    A forked child makes every lock anew ({!Lock}). A device whose work is the
    parent's is Orphaned: each driver's device the child inherited, lost with
    the reason ["forked"] unless it was lost already, and each io device whose
    stop had not returned at the fork ({!Rig.section-stops}). An Orphaned
    device's stop never runs, its word is never read, and its objects are
    forgotten without a call. Every other io device keeps its state. The child
    forgets the counted calls its thread was inside at the fork, on every
    device: their ends, as the thread returns from them, end nothing. An open
    that another thread of the parent was running at the fork has ended in the
    child, whose next open or close of a machine's host gives back what it held:
    its name and its slot, or its name alone if it had published its device. One
    that the forking thread was running goes on. *)

val is_lost : device -> bool
(** [is_lost d] is [true] iff [d] is lost. It is [false] for the host
    without reading a record. *)

val is_live : device -> bool
(** [is_live d] is [true] iff [d] is Live. Unlike {!is_lost}, it reads the
    host's record, which is Live. *)

val orphaned : device -> bool
(** [orphaned d] is [true] iff [d] is Orphaned: this process is a forked
    child and [d]'s work is the parent's ({!section-loss}). *)

val lost : device -> string option
(** [lost d] is {!Rig.lost}[ d]. *)

val raise_lost : device -> 'a
(** [raise_lost d] raises {!Lost} with the reason of [d]'s loss. [d] must be
    lost. *)

val stop_returned : device -> bool
(** [stop_returned d] is [true] iff [d] is Ended or Orphaned. *)

val stopped : device -> bool
(** [stopped d] is [true] iff [d] is Stopped: Ended, and its word reads its
    last submitted value, so no work of [d] runs and its objects may be
    given back. *)

(** {1:owed What a device owes}

    A device counts each object it owes its driver, from the object's making
    until the driver's call that gives it back returned or raised, and itself
    until it has stopped. Its slot is freed at zero, by the call that took the
    last one away, on whichever domain. The count rises only from a positive
    one, so zero is final: an object made then is refused ({!Memory}).

    An object counts once, wherever rig holds it. These count: a token from its
    making; what a drain routed it to, in the device's cache, among its retiring
    memory or its pending releases, or in a drain's hand between two of those;
    an image's code memory; and the device's mappings of other devices' memory
    and words. The release of one that a driver's call gave back ends its count
    ({!give}); of one that no driver holds, {!gave}. *)

val paid : device -> unit
(** [paid d] counts one object less. At zero it frees [d]'s slot: [d] answers
    from then on as it stood, a later open takes the slot, and [d] lets go of
    its word ({!word_unmapped}). It runs no OCaml code before the slot is free.
*)

val vacate : device -> unit
(** [vacate d] gives up [d]'s own count, once, if [d] is Stopped, as {!paid}
    does. The process's first {!failure} keeps it, and with it its slot. A [d]
    lost before it reached every value it was given leaves those values on the
    slot's line as a range that holds [d], so its dropped points raise its loss
    for good. The caller holds [d]'s lock, under which a [d] whose stop has not
    returned thus still counts itself. *)

val unmapped : device list Atomic.t
(** [unmapped] holds the devices whose words of their drivers' own lost their
    last mapping, which the next drain gives back ({!Memory.section-words}). *)

val word_unmapped : device -> unit
(** [word_unmapped p] takes one off the count of [p]'s word's mappings
    ([word_unmaps] of {!Def.live}), and at [0], if the word is its driver's own,
    leaves it to the next drain in {!unmapped}. *)

val answered : (device -> unit) ref
(** [answered] is called with each device whose stop returned, by every {!close}
    of it and every open that finds it under its name ({!section-loss}).
    {!Memory} sets it to {!Memory.drain}. *)

val lose : device -> string -> unit
(** [lose d why] is {!Rig.lose}[ d why]. *)

(** Which exceptions besides a fault lose a device when they escape a counted
    call: none, every one, or every one but a constructor's, which are the
    caller's. *)
type scope = Faults | Any | Any_but of Obj.Extension_constructor.t

val counted : device -> scope -> ('a -> 'b) -> 'a -> 'b
(** [counted d scope f x] is [f x] as a counted call on [d], so [d]'s stop
    runs only once no counted call is in flight. A fault that [f] raises
    loses [d] and raises {!Lost}. Another exception loses [d] with its text
    if [scope] names it, and passes through either way. The loss and the
    end of the count are one C call, the handler's first step. Raises
    {!Lost} without calling [f] if [d] is lost.

    A call that makes memory or code finds rig's record of it made, and [f]
    stores the driver's answer in it before it returns ({!Memory}): an
    exception that lands once [f] returned, such as a signal's as the thread
    gets its mask back, leaves what the driver made recorded. *)

val stores : device -> ('h -> unit) -> 'h -> ('a -> 'b) -> 'a -> 'b
(** [stores d flush h f x] is [f x], the host's stores into [d]'s window,
    then [flush h], as one counted call on [d], so [d]'s stop, which may
    unmap the window, waits for both. [flush] runs as {!counted}'s call
    does, with scope [Any], after [f] returns or raises. [f] runs with the
    thread's mask as it stands, and its exceptions lose nothing: one passes
    through after the flush, also where the flush raised. A signal pending
    as [f] ends lands after the count. In a child forked inside [f], [d] is
    Orphaned and [f]'s end calls no flush. Raises
    {!Lost} without calling [f] if [d] is lost. *)

val masked : (unit -> 'a) -> 'a
(** [masked f] is [f ()] with the calling thread's signals blocked, as
    [rig_mask] and [rig_unmask] of [rig_edge.h] block them. *)

val batch : ('a -> 'b) -> ('a -> 'b -> bool) -> 'a -> stop:'b -> unit
(** [batch take free x ~stop] runs [free x v] on each value [v] that [take x]
    takes, until a take is [stop] (physically) or a free is [false], with
    the calling thread's signals blocked as {!masked} blocks them from before
    each take to after its free, 64 frees at most under one mask. The calls
    below the core that they make nest inside it and block no signal again.
    After every 64 frees it gives the thread its mask back and runs what a
    poll point runs, holding no value, so a signal that came meanwhile runs
    its handler there, and the handler's exception ends the batch. A batch
    whose first take is [stop] blocks signals for that take alone. It
    allocates nothing. *)

(** The outcome of a {!give}: the object went back, or must go back after
    [d]'s stop. *)
type given = Given | Later

val give : device -> scope -> ('a -> 'b -> unit) -> 'a -> 'b -> given
(** [give d scope f x y] gives an object back to [d]'s driver through [f x y].
    It is [Later], without calling [f], if [d] is lost and not yet Stopped. On a
    live device it is a counted call under [scope], as for {!counted}, but a
    fault of [f] is not raised. On a Stopped device it is uncounted, and drops a
    fault or a [Sys_error] of [f]. An Orphaned device's objects are forgotten:
    [give] is [Given] without calling [f]. The object no longer counts among
    what [d] owes ({!section-owed}) once it is [Given] or [f]'s exception
    passed. [give] allocates nothing.

    On [Later] the caller puts the object back where the drain after [d]'s
    stop finds it, ahead of what waits behind it. *)

val give_uncounted : device -> scope -> ('a -> 'b -> unit) -> 'a -> 'b -> given
(** [give_uncounted] is {!give} for an object [d] does not count: its word. *)

val gave : device -> given
(** [gave d] is [Given], having counted one of [d]'s objects gone ({!paid}) that
    no driver's call gives back. *)

val check_close : device -> unit
(** [check_close d] raises the [Invalid_argument] that {!Rig.close}[ d]
    raises as it starts, having changed nothing, and returns otherwise. *)

val close : device -> unit
(** [close d] is {!Rig.close}[ d] once {!check_close}[ d] returned and the
    profiles' entries of [d] are read ({!Profile.read_closing}). *)

val fail : string -> unit
(** [fail why] is {!Rig.fail}[ why]. *)

val failure : unit -> string option
(** [failure ()] is {!Rig.failure}[ ()]. *)

(** {1:timeline Timelines}

    A point of a device is done once the device's word has read its value
    while the device was live. For a lost device the value read at the loss
    counts, so a point whose value the word shows only after the loss is
    dropped and not done, and a wait for it raises {!Lost}. A point is
    settled once no work up to it can touch memory: the device's word reads
    its value now, after a loss too, or the device is Orphaned, whose work
    is the parent's. Waits and
    checks ask whether a point is done ({!is_done}); the return of memory
    asks whether it is settled ({!settled}). A lost device's points are
    answered from its line: {!is_done}, {!settled}, {!check} and
    {!wait_point} on them allocate nothing unless they raise. *)

val still_ms : int
(** [still_ms] is the longest a blocking call of a wait lasts, in
    milliseconds: each returns to OCaml within it, where a pending signal's
    handler runs. *)

val submitted : device -> int
(** [submitted d] is {!Rig.submitted}[ d]. *)

val next_value : device -> int
(** [next_value d] is one past [d]'s last submitted value, read under [d]'s
    C mutex, under which every submit checks its waits: every submit whose
    check came before has a value at most this one. A device whose slot
    passed on answers one past its final value. *)

val committed : device -> int
(** [committed d] is the last value of [d] known committed, by {!commit} or
    by a driver's [submit] that returned [RIG_COMMITTED]; [0] before any. *)

val word : device -> int
(** [word d] is {!Rig.signaled}[ d]: the value [d]'s word shows, or the last
    one it showed once [d] gave its slot back. It is [d]'s base on an io
    device. A word of its driver's own is read under [d]'s C mutex, while
    [d] holds its slot, and the slot's word raised to it; on an Orphaned
    device it is not read. It calls no driver and never raises, also under a
    device's lock. *)

(** What [caml_rig_submit] and [caml_rig_commit] in [rig_device.c] return.
    The C enum also returns that the device is lost, before or after its
    driver's [submit], which {!Submission.submit} raises as {!Lost}. *)
module Answer : sig
  val ok : int
  (** The driver took the work, or committed it. *)

  val busy : int
  (** Another call is submitting or committing on the device; nothing was
      done. *)

  val no_room : int
  (** The device's queues have no room until a later value is reached. *)

  val never : int
  (** The parts never fit the device's queues. *)

  val producer_lost : int
  (** A device the work waits for in the queue is lost. *)

  val failed : int
  (** The driver's [submit] or [commit] failed, and this call lost the
      device. *)

  val no_memory : int
  (** The host has no memory to record the work's waits in the device's
      queues. *)

  val grow : int
  (** The driver's room answered that the parts fit once its queues grow
      ({!Rig_edge.Driver.grow}). *)
end

val commit : device -> int -> unit
(** [commit d v] commits [d]'s submitted work unless [v] is committed,
    waiting while another call is submitting or committing on [d]. A commit
    that fails loses [d]; on a lost device it does nothing. *)

val settle : device -> int -> bool
(** [settle d v] is [true] iff [d]'s driver wrote the times of [d]'s value
    [v], whose submit timed it. It has the driver write them, waiting while
    another call is submitting or committing on [d]. [v] must be reached. A
    settle that fails loses [d]; on a lost device it does nothing and is
    [false]. *)

val wait : device -> int -> unit
(** [wait d v] commits [d]'s work if [v] is not committed and blocks until
    [d] reached [v]. Raises [Invalid_argument] if [v] exceeds [submitted d],
    and {!Lost} if [d] is or becomes lost. *)

val wait_value : device -> int -> unit
(** [wait_value d v] is {!wait} for a value [d] assigned, such as a point's,
    which it does not check against [submitted d]. *)

val wait_point : int -> bool -> int -> unit
(** [wait_point st every p] is {!wait} on [p]'s device and value, committing
    as it does, except that a point that is done returns, also on a device
    lost since, and a point of a device that gave its slot to a later one
    raises {!Lost} only if its loss dropped it. [st] is [0] or the stamps
    that [p] is a point of, which the caller keeps reachable, an access
    following their uses' points if [every], their writes' otherwise. It
    raises {!Lost} if [p] is not done and its device is or becomes lost, or,
    before it blocks, if a lost device did not reach a point of [st] that
    the access depends on. It never raises [Invalid_argument]. *)

val wait_point_by : int -> bool -> int -> int -> bool
(** [wait_point_by st every p until] is {!wait_point}[ st every p], which
    stops once the clock passes [until], a time of {!Rig_clock}: its last
    round's answer, [true] if that round found [p] done, also once [until]
    passed, and [false] if it found [p] not done and [until] passed. Each
    round of its wait commits before it checks [until], and then sleeps or
    spins at most the time left. *)

val is_done : int -> bool
(** [is_done p] is [true] iff [p] is done. It reads the device's {!word}, so it
    calls no driver and never raises, and it commits nothing. A point of a
    device that gave its slot to a later one is done unless that device's loss
    dropped it ({!vacate}). It allocates nothing. *)

val reached_point : int -> bool
(** [reached_point p] is {!Rig.Point.reached}: {!is_done}[ p], after a commit
    of [p]'s value as {!wait_point} commits it, which waits for no work. It
    raises {!Lost} if [p] is not done and its device is lost. *)

val measures :
  device ->
  int ->
  (int64, Bigarray.int64_elt, Bigarray.c_layout) Bigarray.Array1.t ->
  bool
(** [measures d v out] is [true] iff [d]'s driver wrote into [out], zeroed,
    the measures of [d]'s value [v], whose submit timed it ([measures] of
    {!Rig_edge.section-calls}), or measures nothing. It waits as {!settle}
    does. [v] must be reached. A call that fails loses [d]; on a lost device
    it does nothing and is [false]. *)

val forget_measures : device -> int -> bool
(** [forget_measures d v] has [d]'s driver free its measures of [v], which no
    later {!measures} names. It waits and fails as {!measures} does. *)

val trim_queues : device -> unit
(** [trim_queues d] gives back what [d]'s queues grew into, unless a submit is
    growing them: the room of [d]'s record of queue waits past those of its
    unreached work, then its driver's growth and what else the driver's
    interface says its [trim] gives back ({!Rig_edge.section-calls}). It waits
    as {!settle} does. On a lost device it does nothing. *)

val trim : device -> unit
(** [trim d] is {!trim_queues}[ d], then the driver gives back what it took
    out of the queues and no work reads ({!Rig_edge.Driver.val-retire}). A
    fault of the driver's [retire] loses [d]. *)

val wait_room : device -> int
(** [wait_room d] is {!Rig.wait_room}[ d]. *)

val settled : int -> bool
(** [settled p] is [true] iff [p] is settled. A point of a device that gave
    its slot to a later one is settled: the slot's free required its device to
    have stopped. *)

val check : int -> unit
(** [check p] raises {!Lost} if [p]'s device is lost and [p] is not done. *)

val raise_point_lost : int -> 'a
(** [raise_point_lost p] raises {!Lost} for [p], which a lost device did not
    reach, with that device: the device of [p]'s slot, or the earlier one
    whose lost range of the slot holds [p]. *)

val release_list : unit -> int
(** [release_list ()] is a new, empty C release list, never freed. *)
