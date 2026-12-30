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

val run_together : Renderer.t -> Ops.t -> Ops.t
(** [run_together ren sink] is the kernel [sink], whose loops each have ranges
    of their own ({!Own_ranges.give}) and whose reductions are lowered to
    accumulators, with trips of its loops run as one. Of [n] trips of a range
    that is the innermost of those an {!Op.End} closes ({!Ops.closed_ranges}),
    [k] run as one: [n / k] trips of [k] copies are left, none where [k] is [n],
    and the [n mod k] trips after them are written out behind the loop.

    A copy reads and writes a storage after what the copy before it stored
    there, wherever in it, so that every bit is the loop's, one of a
    {!Ops.Axis_type.Weak} range too. Two parameters are taken to be two
    storages, as by {!Order.loads_first}.

    [k] is the most for which

    - the copies load at most {!Postrange.Scheduler.unroll_max} values: of
      memory that the loop doesn't store to, whose loads wait for no other trip,
      and of its registers, each at a place that the trip gives;
    - they store at most as often to one storage, a store that starts an
      accumulator aside. That bounds a nest as a whole: a loop inside that is
      written out stores to its accumulator once a trip;
    - the values the kernel holds there fit a thread's registers
      ({!Renderer.t.thread_registers}): its accumulators, what is computed
      before the loop and read in it or after it, and [k] times the most that a
      trip holds at once, or loads if that is more.

    It is [1], which leaves the loop as it is, for a range whose size is not
    constant, for a loop whose copies would load no such value, and so wait for
    nothing together, and for one that is around a loop that is left, stores to
    memory that a workgroup's threads share, reads volatile storage, acts
    otherwise ({!Op.Set.effectful}), or stores to memory and selects by what no
    trip changes, the gate of a place aside. {!Branches.split} may make such a
    store two, and each copy would then have branches of its own. In turn, one
    trip's work decides, and each trip waits for its loads, even if no store is
    made two. Copies may still have branches of their own by a store's gate, by
    an integer divisor that no trip changes and that may be 0, or by flags that
    differ between trips.

    It is [sink] where [ren]'s threads are not known to wait
    ({!Isa.pace.Waits}). *)
