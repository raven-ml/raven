(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Combining along a cut axis: operations whose route computes by partials
    ({!Route.Partials}). {!Nx.section-routing}, {!Nx.section-reductions} and
    {!Nx.section-contraction} state what they compute, their bounds and the
    memory they hold.

    A reduction, a scan without carry, a contraction, a gather, a scatter or an
    attention {e combines} terms, and its {e combined} axes are those it
    reduces, scans or contracts, [b]'s axis of [Rows]' groups
    ({!Nx_kernel.type-segments}), the axis a gather reads at positions, the axis
    of a scatter's positions and updates and an attention's keys' axis. Its
    route reads an operand cut along a combined axis, so no device holds every
    term of its window of the results. Each device computes a {e partial}, the
    operation over the terms its operands' windows hold, and the partials
    {e close}: they move between devices and combine into the results at the
    route's result, but a contraction's asked for its sum, which stays a sum.
    Every step is an operation on one device, one computed by windows
    ({!Partition.windows}) or one move ({!Partition.place}), each on the engine
    the caller gives, so the whole is a partition. A partial, a part or a window
    of the results that devices of several architectures hold is computed by
    those of one and copied to the others ({!Partition.section-replicas}). A
    partial computes on its device alone, by windows at that device's placement
    ({!Partition.windows}). This module lies above {!Partition}; {!Check} and
    {!Eval} route operations and give it those whose route computes by partials.
    A scatter into a target cut along its axis computes by partials too, and
    closes nothing.

    A device's windows of the operands along the combined axes are its {e tile}.
    The devices that hold one window of the results form a {e group}. The mesh
    axes that cut the combined axes number a group's [N] tiles in C order of
    their first indices. The group's other mesh axes hold copies of the
    operands, so devices that differ only along them share a tile. A tile is
    empty only where a combined axis has fewer elements than tiles, and the
    tiles that {e hold terms} come first along each cut axis. A group's partials
    are {e stacked} into one value of a new leading axis per cut combined axis,
    in the order of the first operand's axes, or one for [b]'s groups, each of
    as many elements as its combined axis has tiles holding terms. A device
    whose tile holds terms holds its partial, its {e slot}, at its tile's number
    along each cut combined axis: the stack's placement cuts each leading axis
    over the mesh axes that cut its combined axis and every other axis as the
    result is cut, so a device whose tile is empty holds no slot.

    A partial is in the {e carrier} of the result's terms
    ({!Nx_kernel.carrier}), a contraction's accumulator, an [Arg]'s term's dtype
    or a gather's bits, and the closing rounds once into the result's dtype, a
    gather's exactly. So a result depends on the terms, the placement and the
    devices' kernels alone, and is the same on every run.

    A value at a partial placement ({!Devices.partial}) is a {e sum}: each
    device holds a term, its window of a value of the whole's shape, and the
    value is the sum of its group's terms. *)

val place :
  Partition.engine ->
  by:string ->
  'e Devices.placement ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'e) Value.t
(** [place e ~by p x] is [x] placed at [p]: as {!Nx.place} states where [x]'s
    placement or [p] is a sum, else {!Partition.place}[ e p x].

    Raises what {!Partition.place} raises, and [Invalid_argument] naming
    [by] for a sum [p] of a dtype no sum has. *)

val run : Partition.engine -> by:string -> Route.t -> 'r Value.prim -> 'r
(** [run e ~by route op] is [op], its operands lying where [route], its route,
    reads them, computed by partials on [e], its results at [route]'s result.

    Raises what [e]'s steps raise, naming [by], and
    [Invalid_argument] as an internal fault for an operation other than a
    [Reduce], a [Scan] of no carry, a [Gather], a [Gather_ranges], a
    [Scatter], an [Attention] or a [Contract]
    of no segments or of [Rows], since no route computes another by partials,
    and where the result's cuts and the combined operand's are not of one mesh
    ({!Devices.union}). *)
