(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Partitions: an operation over several devices as operations on one
    device each and moves between them.

    A value over a placement of several devices has a {e piece} on each of
    them: its window there ({!Devices.window}), as a value on that device
    alone. An operation's {e partition} computes each device's pieces of
    its results from its operands' pieces by operations whose operands and
    results lie on one device, views of pieces, and moves of pieces from
    one device to another. Eager execution runs an operation over several
    devices as its partition, and a compiler that traces the partition
    records the same operations and moves, so the two compute alike.

    An {e engine} gives the partition those steps. Each field names the
    operation it stands for, and an engine computes or records it. The
    partition decides every window, every device that computes, and the
    pieces each window comes from; an engine decides how a step runs, such
    as which of the pieces that hold a window a move reads, and whether it
    borrows their memory or copies it. An engine reads the windows it is
    given and never writes them: one window may stand for several. A device
    computes where one of its windows of the results holds elements, but
    for a copy of a replica on a set of several architectures
    ({!section-replicas}). Where none does on any device, the first device
    computes, so that the kernels answer for the operation as on one
    device.

    This module lies above {!Prim} and {!Route}. {!Partial} partitions by it the
    operations that combine along a cut axis; [Exec] gives the engine of eager
    execution. *)

(** The type for engines. *)
type engine = {
  run :
    'r 'd.
    by:string ->
    ?into:'d Value.any ->
    origin:Prim.origin ->
    unit Devices.placement ->
    Nx_array.Layout.t array ->
    'r Value.prim ->
    'r;
      (** [run ~by ~into ~origin here layouts op] is
          {!Prim.offset}[ op origin] at the one-device placement [here],
          where every operand lies, its results laid out as [layouts]
          ({!Prim.val-layouts}). [origin] is where the window of its loop's
          shape that a loop computes lies ({!Prim.local}),
          {!Prim.no_origin} where [op] needs no offset: an engine may read
          its start as a value bound when the program runs, within its
          bounds, so that every window's loop is one program. [into] is
          memory the first result may take, a value there of its dtype and
          layout; an engine may ignore it. *)
  piece : 'v 's 'd. ('v, 's, 'd) Value.t -> int -> ('v, 's, 'd) Value.t;
      (** [piece x j] is [x]'s piece on its placement's device at [j], at
          {!Devices.nth}[ p j] for its placement [p]: [x] itself on one device.
          A piece of an empty window has no elements. *)
  view :
    'v 's 'd. Nx_array.Move.t -> ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t;
      (** [view mv x] is [Move (mv, x)] for [x] on one device, over [x]'s
          memory: a slice, a reshape of a contiguous value, or [x] itself for
          a slice of all of it. *)
  bring :
    'v 's 'd 'e.
    'e Devices.placement ->
    (('v, 's, 'd) Value.t * Nx_array.Move.range array) list ->
    ('v, 's, 'e) Value.t;
      (** [bring at ps] is [Place (at, v)] at the one-device placement [at]
          for the window [w] of a piece [x], [v] the view of [w] of [x], for
          the one [(x, w)] of [ps] the engine chooses. Each holds the same
          elements, on one device. *)
  gather :
    'v 's 'd 'e.
    'e Devices.placement ->
    ('v, 's) Value.dtype ->
    int iarray ->
    (Nx_array.Move.range array
    * ('v, 's, 'd) Value.t
    * Nx_array.Move.range array)
    list ->
    ('v, 's, 'e) Value.t;
      (** [gather at dt s boxes] is the value of shape [s] at the
          one-device placement [at] that holds, at each window [w] of
          [(w, x, b)] in [boxes], the window [b] of the piece [x], which
          lies on any device. The windows [w] tile [s]. *)
  assemble :
    'v 's 'd 'e.
    'e Devices.placement ->
    int array ->
    ('v, 's) Value.dtype ->
    ('v, 's, 'd) Value.t option array ->
    ('v, 's, 'e) Value.t;
      (** [assemble p s dt ps] is the value of shape [s] at [p] whose piece on
          the device at position [j] of [p] is [ps.(j)], or of no elements where
          [ps.(j)] is [None]. *)
}

val identity :
  engine ->
  by:string ->
  'd Devices.placement ->
  ('v, 's) Value.dtype ->
  int array ->
  ('v, 's, 'd) Value.t
(** [identity e ~by here dt s] is the value of [dt] and shape [s] at the
    one-device placement [here] whose every element is the additive identity,
    [-0] for a float and a complex number's parts, [0] for an integer, computed
    by {!engine}'s [run] of a map of no loads. A device that holds no group's
    first term of a sum holds it in place of a value that is none
    ({!Devices.partial}). *)

(** {1:replicas Replicas}

    On a set whose devices are of several architectures ({!Rig.arch}), the first
    device, in its placement's order, that holds a window of a result decides
    who computes it: the devices of its architecture compute it, and every other
    device that holds the window receives a copy of the first's, by {!engine}'s
    [bring]. Every device holding a window then holds its bits from devices of
    one architecture, so replicas are equal bit for bit. On a set of one
    architecture every device computes its windows. *)

val source : 'd Devices.placement -> int -> int
(** [source p j] is the position of the device of [p] whose result the one at
    [j] holds: [j] itself where it computes, else {!Devices.leader}[ p j]. *)

val copy :
  engine -> 'e Devices.placement -> ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t
(** [copy e here x] is {!engine}'s [bring] of all of [x], a value on one
    device, at the one-device placement [here]. *)

val read :
  engine ->
  ('v, 's, 'd) Value.t ->
  'd Devices.placement ->
  Nx_array.Move.range array ->
  ('v, 's, 'd) Value.t
(** [read e x here w] is the window [w] of [x]'s whole on the one device of
    [here], which is one of [x]'s: a view of [x]'s piece there, or {!engine}'s
    [assemble] of no piece for an empty [w].

    Raises [Invalid_argument] if no piece of [x] there holds a nonempty [w]. *)

val windows :
  engine ->
  by:string ->
  ?into:'d Value.any ->
  ?origin:Prim.origin ->
  unit Devices.placement ->
  Nx_array.Layout.t array ->
  'r Value.prim ->
  'r
(** [windows e ~by ~into ~origin p layouts op] is {!Prim.offset}[ op origin]
    ([origin] defaults to {!Prim.no_origin}) computed by windows at [p], its
    results laid out as [layouts] ({!Prim.val-layouts}), where each operand
    holds, on each device of [p], the windows that device reads. On one device
    it is {!engine}'s [run] of [op] at [origin] over each operand's piece there,
    its first result into [into] where it is given. Over several, each device
    computes its window [w] of the results by {!Prim.local}[ op w] over the
    windows of the operands it reads ({!Route.window}), at its own placement
    where [op] creates its values, its first result into its piece of [into], a
    value at [p], where it is given, or copies it as {!section-replicas} says.
    Where the results are a sum, a device that holds no group's first term
    computes {!Prim.off_first} of the operation, a contraction's [init] that is
    no sum is {!identity} there, and a contraction of an [init] that is a sum
    beside an [a] and a [b] that are none is a copy of [init]'s term there.

    Each device's operation is checked against its rule ({!Prim.val-layouts}),
    since nothing below checks that its call fits.

    Raises what [e]'s steps raise, and [Invalid_argument] as an internal fault
    where an operand does not hold a window a device reads ({!read}), or a
    device's operation has results of other shapes than its windows. *)

type ('v, 's, 'd) held
(** The type for a value's pieces with the windows they hold, from which
    {!take} takes windows. Each piece is made once, when a window first
    reads it. *)

val held : ('v, 's, 'd) Value.t -> ('v, 's, 'd) held
(** [held x] is [x]'s pieces and their windows. *)

val take :
  engine ->
  ('v, 's, 'd) held ->
  'e Devices.placement ->
  Nx_array.Move.range array ->
  ('v, 's, 'e) Value.t
(** [take e h here w] is the window [w] of the whole of [h]'s value at the
    one-device placement [here], as {!place} takes a device's window: from
    the pieces that hold all of it by {!engine}'s [bring], else gathered
    from the box each distinct window shares with [w], from a piece on that
    device where one holds the box's window. [w] holds elements. *)

val place :
  engine -> 'e Devices.placement -> ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t
(** [place e p x] is [x]'s elements at [p]: [x]'s pieces where [x] lies at [p].
    Otherwise each device of [p] whose window [w] holds elements takes it from
    the pieces of [x] that hold all of [w], by {!engine}'s [bring] of their
    views, or, where none does, gathers it by {!engine}'s [gather] from the box
    each distinct window of [x]'s shares with [w], viewed from a piece on that
    device where one holds the box's window.

    Raises [Invalid_argument] as an internal fault for a sum [x] placed at
    another placement than its own, which {!Partial.place} closes. *)
