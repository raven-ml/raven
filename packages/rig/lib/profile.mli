(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Profiles: the implementation of {!Rig.Profile}, and the profiles being
    taken, which every module records into.

    A recorder reads the profiles to record into when an operation is asked
    ({!recording}). It adds the events the host sees to them ({!add}), and for
    work whose times its device writes later leaves each a {!pending} entry
    ({!pend}), which {!take} reads before it returns. Any domain records without
    a lock. *)

open Def

(** {!Rig.Profile.event}. *)
type event = Def.event =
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

type t
(** The type for profiles. *)

(** The type for the events of [device]'s work up to [value] that [read]
    adds to a profile once the device reached it, such as a submission's
    [Work]. Each profile that timed the work holds an entry of its own; [drop]
    ends the entry, read or not, and the last [drop] of the work's entries
    lets go of what they read. *)
and pending = {
  device : device;
  value : int;
  read : t -> unit;
  drop : unit -> unit;
}

val recording : unit -> t list
(** [recording ()] is the profiles an event recorded now goes into: [[]] if none
    is open, else the open profiles, oldest first, and stopped ones that remain
    in the list, which {!add} skips. *)

val pend : t list -> pending -> unit
(** [pend ps e] adds [e] to the pending entries of each profile of [ps], in
    order, or drops it for each one whose {!take}'s function has
    returned. *)

val add : t list -> event -> unit
(** [add ps e] records [e] under one number in each profile of [ps] still open.
    A recorder that read {!recording} earlier, as a submit does for the [Work]
    it records once its value is reached, adds to those profiles alone. *)

val take : (unit -> 'a) -> 'a * event list
(** [take f] is {!Rig.Profile.take}[ f]. *)

val read_closing : device -> unit
(** [read_closing d] reads into each profile its entries of [d], and for a
    machine's host of the machine's devices, before {!Rig.close}[ d] loses them,
    one entry at a time: it waits for the entry's value while the entry stays in
    the profile, then reads its events, which the profile's [take] waits for
    before it returns. An exception in a wait, such as [Sys.Break], leaves the
    entry and the rest in the profile. An entry whose device is lost meanwhile
    stays for its [take] to raise. An entry a [take] of another domain has begun
    to read is that [take]'s, which raises the close's [Lost]. Its caller checks
    the close first ({!Dev.check_close}), so a refused close reads nothing. *)

val waits : unit -> int
(** [waits ()] is {!Rig.profile_waits}[ ()]. *)

val enabled : unit -> bool
(** [enabled ()] is {!Rig.Profile.enabled}[ ()]: whether a profile is
    open. Recorders test it first, so a program that takes no profile builds
    no event. *)

val record : event -> unit
(** [record e] is {!Rig.Profile.record}[ e], [add (recording ()) e]. *)

val span : string -> (unit -> 'a) -> 'a
(** [span name f] is {!Rig.Profile.span}[ name f]. *)

val output_chrome_trace : out_channel -> event list -> unit
(** [output_chrome_trace oc events] is {!Rig.Profile.output_chrome_trace}[ oc
    events]. *)
