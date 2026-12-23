(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Launches: the calls of a schedule that run in parallel.

    Each call of a kernel costs its device a launch. A {e launch}
    ({!Shape.launch}) is one call that runs several, its {e members}, their work
    laid end to end and run in parallel, so that they cost one. {!group} finds
    the launches of a schedule whose calls are in order.

    {b Members.} A member is a call of a kernel, not compiled on its own, whose
    ranges but its loops that run in order ({!Ops.Axis_type.Loop}) have constant
    sizes, and whose storage lies on one device other than a disk. Any other
    entry of the schedule, such as a copy or a loop, runs apart.

    {b Interference.} A launch keeps no order among its members. Two entries
    {e interfere} where one writes a byte that the other reads or writes, and a
    call joins a launch only if it starts after the last entry the call
    interferes with. So a call moves up only past entries whose bytes it does
    not touch. A view counts as the bytes of its run of storage, any other view
    as its whole storage, and a loop or a copy writes its storage whole. Two
    kernels of one write marked disjoint ({!Ops.after_disjoint}) do not
    interfere on the state they write, though no test of bytes shows their
    regions apart, as those of an assembly's columns.

    {b Storage.} A call that moves up makes its storage earlier. The storage
    weighed is what the entries hold of their own: storage that the schedule is
    given counts at no step, nor does storage that entries outside a loop's body
    take too, in the body, nor storage that one loop alone takes, which it
    places within a trip. A buffer of one element never keeps a call from
    moving, though it counts in the {e peak}, the most bytes ({!Memory.bytes}) a
    step holds on a device before any call moves. So on each device the peak
    bounds the bytes of their own storage of more than one element that the
    entries hold at any step.

    {b Joining.} A call in a loop's body joins the earliest launch of its device
    such that no step from the launch's start up to the call then holds more
    than the peak. At the top level, a call joins:
    - if it computes one element, the earliest launch that starts no earlier
      than the first use of each storage the call takes, but for storage that
      the schedule is given or of one element;
    - if it computes more, the earliest such launch that writes storage it
      writes, or else the launch of the entry just before it, where that launch
      is its device's latest and no step then holds more than the peak.

    So at the top level, a member of a write marked disjoint that computes more
    than one element and takes only storage the schedule is given joins the
    launch of the write's first, unless an entry from that launch up to the
    member interferes with it, or it can join an earlier launch that writes the
    same storage.

    Where the peak decides, a call joins no launch before a loop. *)

val group : held:Ops.t list -> Ops.t -> Ops.t
(** [group ~held linear] is the schedule [linear], which is given the storage
    [held], with its launches made, in its loops' bodies too: each call that can
    be a member, in order, joins a launch before it or starts one.

    A run of [k] calls that each join the launch of the one before checks about
    [k²/2] steps. What a target can run is no part of this:
    {!Compile.lower_and_compile} splits a launch that its target cannot run. *)
