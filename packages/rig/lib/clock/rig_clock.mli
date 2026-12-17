(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** rig's time base: the clock of its events and of its deadlines.

    rig places the work of this machine's devices, and what the host does beside
    it, on one clock, {e the host's clock}. A profile ([Rig.Profile]) therefore
    shows them all on one line. The deadlines of rig's waits are on it too.

    A {e time} is a reading of this clock, an [int] of nanoseconds from an
    unspecified start. It means something only beside another time of the same
    machine, read since its system started.

    The clock is the system's monotonic clock, which no change of the date
    moves:
    - On macOS, mach time ([CLOCK_UPTIME_RAW]), because Metal gives the times of
      its command buffers on it. It stops while the system sleeps.
    - On Linux, [CLOCK_MONOTONIC], because a condition variable can wait until a
      time on it, so a wait and its deadline are on one clock. It stops while
      the system sleeps.
    - On FreeBSD and OpenBSD, [CLOCK_MONOTONIC], and on Windows,
      [QueryPerformanceCounter]. Both go on while the system sleeps, so a
      deadline may pass during a sleep.
    - On another system that has it, [CLOCK_MONOTONIC]. That system's
      documentation says whether it goes on during a sleep.
    - On a system without a monotonic clock, the time of day, which a change of
      the date moves, backwards included.

    A driver must give rig every time on this clock. Where its device or the
    vendor's kernel driver gives times on another clock, the driver measures
    that clock against this one and converts them, and its interface states how
    exact the result is. A program that adds events of its own to a profile
    ([Rig.Profile.record]) must take their times from {!now}.

    A {e deadline} is the time a wait ends by, named [until]. [0] has passed and
    [max_int] never comes. This polls [ready] for 50 ms:
    {[
    let until = Rig_clock.after 50_000_000 in
    let rec poll () =
      let late = Rig_clock.now () >= until in
      ready () || ((not late) && poll ())
    in
    poll ()
    ]}
    Each round reads the clock before the condition, so a condition that held by
    the deadline counts, however late the round reads it.

    C reads the clock through [rig_now_ns], which [rig_clock.h] declares. *)

external now : unit -> (int[@untagged])
  = "caml_rig_clock_now_byte" "caml_rig_clock_now"
[@@noalloc]
(** [now ()] is the time. It allocates nothing. *)

val after : int -> int
(** [after ns] is the time [ns] nanoseconds from now, or [max_int] if that is
    past the range of [int]. *)
