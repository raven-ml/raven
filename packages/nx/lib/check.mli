(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Pending checks: the failures of checks off the host that waits raise, as
    [Nx]'s waiting section states.

    A {e check} is a [Check] operation: boolean {e flags} [ok], {e data} of
    their shape, and [fail], which makes the exception of the first false flag
    in C order from its index and the data's elements there. {!Eval} issues each
    check off the host and hands it here: read at its issue where that waits for
    nothing ({!add_read}), and otherwise as a {e pending} check of one flag on
    one device, which a later read reads ({!add}).

    The pending checks and failures are the process's, by set: every domain and
    systhread reaches them, and a set with none has no entry. Each check has a
    {e stamp}, which rises in the order checks are added, across every set. Each
    set has a {e claim}, which one reader at a time holds while it reads the
    set's checks and takes them off; adding needs no claim. A check is read
    once: whether its flags hold, and for a failing one its position and
    elements, after which it holds nothing of a device's and its keep ends.
    A read that raises, such as {!Rig.Lost}, takes its check off before the
    exception passes on.

    A {!wait} on the set takes its claim, waiting for another reader to let it
    go, reads its checks oldest first, waiting for each, takes off the passing
    ones up to the first failure, and takes off that failure: one failure per
    wait, the oldest first, the later ones left for later waits. It lets the
    claim go, then [fail] builds the exception, on the waiting domain, and may
    read the values it receives, which waits on a set. A wait inside that build
    raises no failure, which would replace the one being built. {!wait_all}
    reads the checks of every set in stamp order.

    Adding a check to a set reads that set's earlier unread checks whose reading
    waits for nothing, oldest first, stopping at the first still running, where
    no other reader holds the claim, so that an issue never waits. A passing
    check goes, and a failing one stays as its failure until a wait raises it.

    This module lies above {!Exec} and below {!Eval}, [Rng] and [Nx]. *)

val written : own:bool -> Rig.Buffer.t list -> bool
(** [written ~own bs] is whether a host read of the buffers [bs] waits for
    nothing, [own] being whether the devices whose work writes them have
    done it, which the caller asks of their timelines without committing
    ({!Rig.signaled}). Where [own] holds it asks each buffer
    ({!Rig.Buffer.reached}), which commits only the work of another device
    that writes one; it asks nothing otherwise. *)

type pending = {
  holds : (bool, Nx_array.Dtype.bool_elt) Nx_array.t;
      (** Whether every flag holds, in memory the host addresses. *)
  on : Rig.t;  (** The device that wrote [holds]. *)
  mark : int;  (** [on]'s value once [holds] was written. *)
  kept : (Rig.Buffer.keep * Rig.Buffer.t list) option;
      (** The keep of the caller's buffers the check reads in place, and
          those buffers. *)
  found : unit -> unit -> exn;
      (** Reads the failure's position and elements on the host, and gives
          the builder of its exception, which calls [fail]. *)
}
(** The type for pending checks, as {!Eval} computes them. *)

val add : devices:Rig.t list -> int -> pending -> unit
(** [add ~devices n c] adds [c] to the pending checks of the set numbered [n]
    ({!Devices.number}), then reads that set's earlier checks as stated above,
    [devices] being those [c] computed on. An earlier check on one of [devices]
    reads once its device reports its [mark] ({!Rig.signaled}), which commits
    nothing; one on another device, which may get no more work, asks its buffer
    ({!Rig.Buffer.reached}), which commits that device's work. A check read in
    place also waits for its kept buffers ({!written}).

    Raises what reading an earlier check raises, such as {!Rig.Lost}, with
    [c] added. *)

val add_read : devices:Rig.t list -> int -> (unit -> exn) option -> unit
(** [add_read ~devices n f] is {!add} for a check read at its issue: it keeps
    the builder of its exception for a failing one, [Some], and nothing for a
    passing one. *)

val raise_oldest : ('v, 's, 'd) Value.t -> unit
(** [raise_oldest x] raises the oldest failure pending on [x]'s set as stated
    above, unless it runs inside the build of a failure's exception. It waits
    for the checks it reads, and not for [x]. A read of [x] on the host submits
    its copy first and calls it after: work that another domain submits during a
    wait made first would go ahead of the copy, which would then wait for it.

    Raises that failure: what its [fail] returns or raises, or what reading it
    raises, such as {!Rig.Lost}. *)

val wait : by:string -> ('v, 's, 'd) Value.t -> unit
(** [wait ~by x] waits for the work [x]'s arrays depend on, then is
    {!raise_oldest}[ x].

    Raises as {!raise_oldest}, and [Invalid_argument] naming [by] for a traced
    [x]. *)

val wait_all : unit -> unit
(** [wait_all ()] is {!wait} on every set, for the checks stamped before the
    call: it reads them in stamp order, taking each set's claim in turn, waiting
    for each check, and takes off the passing ones up to the first failure,
    which it takes off and raises, unless it runs inside the build of a
    failure's exception. It returns once each of them has passed or been taken
    off by another reader, which raises it if it fails. Checks added meanwhile
    are left, so it returns while other domains go on issuing and raising
    checks.

    Raises that failure: what its [fail] returns or raises, or what reading a
    check raises, such as {!Rig.Lost}. *)
