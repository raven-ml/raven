(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The library's locks.

    Each lock counts among the locks its thread holds, from before its take to
    after its give ([rig_hold] in [rig_edge.h]), so that a call from a
    callback inside one is refused as {{!Rig_pci.errors}errors} states.

    Locks nest in this order. A driver's lock ({!Driver}) is held over an open,
    a reset or a change, and a hold's lock over its stop. Under either come the
    driver's holds ({!Driver}) and the driver's own locks, then a function's
    release ({!Function}), then the give-back of the memory a release kept,
    which each {!Function.free_dma} after it takes too. Under those come VFIO's
    list of containers, then a container's lock ({!Vfio}), then the spaces'
    ({!Space}); and system memory's state ({!Sysmem}), then its reservations'
    lock. A function's lock ({!Function}) and a GPU memory's lock ({!Memory}),
    which other GPUs' requests take too, hold no other.

    A lock that guards a value of the whole process is part of a value of its
    own ({!Per_process}), so that a child of [fork] waits for none that a thread
    of its parent held.

    A vendor's lock is held across a whole open, a boot included, and a
    reset, which wait for the GPU: two of them on one GPU would interleave
    their writes. A container's and system memory's locks are held across
    the system calls that map memory for a device. *)

val check : string -> unit
(** [check fn] raises [Invalid_argument], naming [Rig_pci.fn], if the calling
    thread holds a lock ([rig_holds] in [rig_edge.h]), as a callback inside
    one does. An entry that waits for other threads starts with it. *)

type t
(** The type for locks. *)

val create : unit -> t
(** [create ()] is a new lock. *)

val protect : t -> (unit -> 'a) -> 'a
(** [protect l f] is [f ()] run holding [l], which it gives back as [f] returns
    or raises. An exception raised as it takes [l], such as by a signal handler
    that runs while it waits for [l], leaves the count as it was.

    Raises [Invalid_argument], having taken nothing, if the calling thread holds
    [l]. *)

val take : t -> unit
(** [take l] takes [l] as {!protect} does, for a caller whose first step under
    it must allocate nothing, such as a store marking what the section began. *)

val try_take : t -> bool
(** [try_take l] is [true] having taken [l] as {!take} does, or [false], having
    taken nothing, if a holder has it, the calling thread included. *)

val give : t -> unit
(** [give l] gives back [l], which {!take} took, with nothing that allocates or,
    in native code, polls. *)
