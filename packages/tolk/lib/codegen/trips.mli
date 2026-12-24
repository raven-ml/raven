(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Trips of a loop that run as one.

    A plan ({!Heuristic}) lays a kernel's work over threads and lanes. How a
    thread then runs a loop is decided here. A thread that waits for what it
    reads and meanwhile starts nothing else ({!Isa.pace}) waits a load's latency
    at every trip of a loop that reads one value a trip, where trips that run
    together wait once. A compiler of C sees to that by itself. *)

val run_together : (unit -> int) -> Renderer.t -> Ops.t -> Ops.t
(** [run_together slots ren sink] is the kernel [sink], whose loops each have
    ranges of their own ({!Own_ranges.give}) and whose reductions of lanes alone
    are lowered, with trips of its loops run as one. Of [n] trips of a range
    that is the innermost of those a reduce closes
    ({!Linearizer.closed_ranges}), [k] run as one: [n / k] trips of [k] copies
    are left, none where [k] is [n], and the [n mod k] trips after them are
    written out. Each copy combines in its turn, so that every bit is the
    loop's. Accumulators are numbered by [slots].

    [k] is the most for which

    - the copies load at most the values that a thread keeps in flight
      ({!Heuristic.loads_in_flight}), or {!Postrange.Scheduler.unroll_max}
      values in a loop that loads none from global memory, whose bandwidth that
      count is for;
    - the values the loop holds fit a thread's registers
      ({!Renderer.t.thread_registers}): the accumulators of the loops open in
      it, what it reads from outside, and [k] times what a trip holds.

    It is [1], which leaves the loop as it is, for a range whose size is not
    constant, for a loop that loads nothing or acts beyond its value
    ({!Op.Set.effectful}), itself or in an end of its range, and around a loop
    that is left or an accumulator, or memory that a workgroup's threads share.

    It is [sink] where [ren]'s threads are not known to wait
    ({!Isa.pace.Waits}). *)
