(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Routes: where an operation reads its operands and where its results lie.

    A route is plain data from placements and shapes; it computes nothing. The
    engine takes placements from it alone, for traced results and eager ones, so
    a traced result lies where its eager twin does, and a route that raises
    raises at trace time as it would eagerly. This module lies above {!Devices};
    {!Prim} builds each operation's route by it.

    Each operand is read where it lies, and the results lie at the
    {e forward union} of the operands' cuts. A cut of an operand's axis that
    becomes a result axis, is scanned along it, is written at positions along
    it, or regroups into one in tiles that divide both extents, cuts that result
    axis over the same devices, each device holding the tile it holds of the
    operand. A cut of an axis read whole cuts nothing. A cut of an axis the
    operation reduces cuts nothing in the results, and the devices compute by
    partials ({!Partial}), where every operand that holds that axis is cut alike
    along it; an axis of its blocks is cut alike in tiles that divide both
    extents. Mesh axes that cut a reduced axis hold copies of the results, or,
    for a contraction that asks for its sum or has an operand that is one, sum
    them ({!type-terms}). A scatter along a cut axis computes by partials too.

    The cuts join in operand order. The first operand gives its cuts, and each
    next one adds its own where they join the union so far ({!Devices.union}),
    and none where they do not. Where that order refuses an operand, as below,
    the operands of positions join last, so that the values read at positions
    keep their cuts. Where that order refuses too, each operand of positions on
    the set joins as if it lay whole on every device of it, and the route is
    that order's or its refusal: such an operand is read where the union puts
    it, and moves there ({!gathers}). An operand alone on one device beside
    operands whole on every device of the set puts the results on that device. A
    cut of the union along an axis that an operand regroups into in tiles that
    do not divide both extents is undone.

    Each operand is read at the union moved back to its axes, but a sum the
    operation adds to its results ({!route}'s [addend]), which is read at the
    results' placement moved back to its axes. Where that is its own placement,
    it is read there. Where its own placement holds on each device the window it
    is read at, as a value whole on every device does, it is read by a view of
    that window.

    The route raises [Invalid_argument] where an operand is read neither way, so
    that a device of the results needs a window of it the device does not hold:
    an operand cut along an axis read whole, along an axis the union cuts over
    other devices or in tiles that do not hold the union's, or along two axes
    where the union cuts one over the same devices, and one alone on another
    device than the results. The message names the function, the operand, its
    placement, the placement it is read at, and the [Nx.place] to write, writing
    the set as [s] and the operand as [x], [y], [z], then [x3], [x4], …:

    {v
    Nx.matmul: operand 1 lies at split ~axis:1 [CUDA:0; CUDA:1] and is read
    at split ~axis:0 [CUDA:0; CUDA:1]; Nx.place (Placement.split ~axis:0 s) y
    v}

    The expression is [Placement.on s], [Placement.device s] with the device's
    name, [Placement.split ~axis s], or, over a [Mesh.v s] of the fewest axes
    that make the placement, named ["g0"], ["g1"], …, a [Placement.mesh], or a
    [Placement.partial] for a sum. *)

(** The type for what an operation makes of an operand's axis. *)
type axis =
  | Becomes of int
      (** The results' axis [a] of [Becomes a], of its extent: a window of the
          results reads the operand's axis at its range along [a]. *)
  | Whole
      (** Read whole on each device: an axis the operation acts along, as a
          [Moments] or [Logsumexp] scan's, a sort's, a transform's, an axis of a
          scatter's positions and updates that replaces its target's and that
          its partial results do not close, one a padded load pads, crops or
          windows, and one an assembly joins or pads along. *)
  | Reduced of int
      (** Gone from the results: a reduction's axes, a contraction's contracting
          pairs, a gather's source axis, each axis of a scatter's positions and
          updates that replaces its target's and that its partial results close:
          all of them under [Add], [Max] and [Min] and the first under [Set],
          below the greatest rank, and [b]'s axis of [Rows]' groups
          ({!Nx_kernel.type-segments}), but one a padded load of the reduction
          pads, crops or windows, which is [Whole] for every load. The axes of
          [Reduced f] for one factor [f] range over one index: a reduction's
          axis [a] is [Reduced a] in each load, a gather's [a] is [Reduced a], a
          contraction's pair [p] is [Reduced p] in both operands, and the axis
          of [b]'s groups, which no axis of [a] shares, is the factor after the
          pairs. Read whole on each device, or cut where the operand lies so,
          each factor alike in every operand ({!route}). *)
  | Blocks of { factor : int; extent : int }
      (** Gone from the results as [Reduced factor] is, its index the block
          of the factor's index it holds: a contraction's scale along a
          contracting pair of [extent] elements, a whole multiple of the
          axis's own, both above one, one value per block. A cut of it into
          [t] tiles routes as [Reduced factor] where [t] divides both
          extents: each device then holds the blocks of its tile of the
          factor. Otherwise it is read whole on each device. *)
  | Scanned of int
      (** The results' axis [a] of [Scanned a], along which a scan of a
          [Sum], [Prod], [Max], [Min] or [Arg] without a carry runs, every
          load reading it plain: cut as the operand is, as [Becomes a] routes
          it, but a window of the results depends on the terms before it, so
          the window law does not hold along it ({!Partial}). *)
  | Indexed of int
      (** The results' axis [a] of [Indexed a], which a scatter writes at
          the positions another operand holds: cut as the operand is, as
          [Becomes a] routes it, but a window of the results takes the
          updates whose positions fall in it, so the window law does not
          hold along it ({!Partial}). *)
  | Regroups of { axis : int; extent : int }
      (** The results' [axis], of [extent] elements, another extent than the
          operand's, both above one: a reshape that factors or merges the
          operand's axis keeps its elements in order, in rows of other
          lengths. A cut of it into [t] tiles routes as [Becomes axis] where
          [t] divides both extents: each window then holds whole rows on both
          sides. Otherwise the axis is read whole on each device, and the
          results whole along [axis]. *)

(** The type for how an operation's results depend on its operands: for each
    axis of each operand, what the operation makes of it. A window of the
    results reads each operand's axis that becomes one of theirs at that axis's
    range, one that regroups into one of theirs at that range scaled by the
    ratio of the extents, and every other axis whole. A result axis that no
    operand's axis becomes or regroups into is kept whole: every window the
    engine computes holds all of it.

    This is the sharding rule of Shardy
    ({{:https://openxla.org/shardy/sdy_dialect}OpShardingRuleAttr}): a
    result axis is a factor that the axes becoming it share, its reduction
    factors are the [Reduced] axes, which an operand may be read cut along,
    and its need-replication factors [Whole] ones, one per axis. *)
type rule =
  | Elementwise
      (** Operands and results of one shape, each axis becoming itself. *)
  | Axes of axis array array
      (** Axis [a] of operand [i] is [t.(i).(a)] of [Axes t]. No two axes of
          an operand become one. A loop of no load has one row and no operand
          behind it: the loop's space, which {!window} reads as an operand of
          the loop's shape. {!route}, which takes a row per operand, never
          receives it. *)

val moved : Nx_array.Move.t -> int array -> int -> axis
(** [moved m s a] is what [m] makes of axis [a] of a value of shape [s]:
    - [Becomes a'] where [m] keeps the axis's elements in order along [a']: an
      axis map's that lists it at [a'], a broadcast's that does not stretch it,
      a slice's that keeps all of it, and a reshape's pair. A reshape pairs the
      axes of one product of the extents before them in order, each with the
      result's next axis of that product and of its extent, so axes of one
      element pair front to back. A reshape cannot know which axis of one
      element is which: an operation that adds or drops them by position is a
      [Permute], which states it. After a product of [0], every axis pairs front
      to back: an operation that knows which is which states it by {!stated}.
    - [Regroups] for an axis a reshape leaves unpaired, of more than one element
      after a positive product, onto the result's axis of more than one element
      after the same product, where there is one: unit axes are skipped.
    - [Whole] for any other.

    A window of size [1] and step [1] ({!alone}) keeps its axis: it reads each
    position alone, so the windowed axis [Becomes] itself. *)

val stated : int array -> int array -> int array -> Nx_array.Move.t list
(** [stated s t keep] is the movements that reshape a value of shape [s] to [t],
    axis [keep.(j)] of [s] becoming axis [j] of [t] for each [j] where it is not
    [-1], and [s]'s others, in order, regrouping into [t]'s others, in order.
    Each kept axis has the extent of the axis it becomes. A reshape alone cannot
    tell axes of one element apart, nor those after an axis of no element, so
    they are a [Permute] that puts the kept axes first, in [t]'s order, and
    leaves out [s]'s others of one element, a [Reshape] that pairs the kept axes
    one to one, and a [Permute] into [t]'s order that adds [t]'s others of one
    element, each left out where it changes nothing. Where the others hold
    elements, the kept axes of no element come after them, so that the others
    regroup after a positive product. *)

val alone : Nx_array.Move.window -> bool
(** [alone w] is [true] iff [w] has size [1] and step [1]: it reads each
    position alone and appends an axis of one element, whatever its dilation, so
    the axis it windows keeps its cut. *)

val ambiguous : int array -> int array -> bool
(** [ambiguous s t] is [true] iff a reshape from shape [s] to [t] guesses which
    axis of one element is which: for some product [P] of the extents before an
    axis, both shapes hold axes of one element after [P], in different numbers.
    An internal reshape refuses such a change, and its caller states the axes
    that go and come by a [Permute]. *)

val window :
  rule ->
  operand:int ->
  int array ->
  Nx_array.Move.range array ->
  Nx_array.Move.range array
(** [window r ~operand:i s w] is the window of operand [i], of shape [s], that
    the window [w] of an operation's results reads by [r]: [w]'s range along an
    axis that becomes one of the results', that range scaled by [e / extent]
    along an axis of [e] elements that regroups into one, whole along any
    other. Where an operation has several results, [w] is a window of the
    first.

    The engine computes an operation one window at a time, each device over its
    operands' windows, under the {e window law}: for every window [w] of the
    results, the operation over each operand's [window r ~operand:i s w] equals
    the window [w] of the operation over the whole operands, bitwise. It
    computes every route that reads no operand cut along a [Reduced], a
    [Scanned] or an [Indexed] axis. A kernel library declines a window as it
    declines the whole ({!Nx_kernel.section-contract}). It meets the law
    where an element's association and its algorithm depend on the extents
    the element reads whole, the dtypes, the attributes, the library and the
    device model, never on the extents its window cuts, as nx.cpu's do
    ({!Nx_cpu}); on a library that does not state so, a float or complex
    window keeps its library's bounds alone. A float or complex contraction
    keeps the law but for its association, which its library chooses from
    the window's extents: each window is within the bound of
    {!Nx_kernel.S.contract} and the same on every run for a given placement
    and set of devices. *)

val full : int -> Nx_array.Move.range
(** [full d] is the range of all [d] elements of an axis: from [0], by step
    [1]. *)

val extents : Nx_array.Move.range array -> int iarray
(** [extents w] is the shape of the window [w]: each range's count. *)

val empty : Nx_array.Move.range array -> bool
(** [empty w] is [true] iff a range of [w] counts no element. It allocates
    nothing. *)

val contains : Nx_array.Move.range array -> Nx_array.Move.range array -> bool
(** [contains o w] is [true] iff each range of [w] lies within [o]'s along
    its axis, for windows of one rank whose ranges step by [1], as
    {!Devices.window}'s do. It allocates nothing.

    Raises [Invalid_argument] if [o] and [w] differ in rank. *)

(** The type for how the devices of a route compute its results. *)
type compute =
  | Windows
      (** Each device computes its window of the results over its operands'
          windows ({!window}), under the window law. *)
  | Partials
      (** An operand that holds elements is read cut along an axis the operation
          reduces, scans or writes at positions: the devices that hold one
          window of the results compute it from partial results over the terms
          each holds, or, for a scatter, each device its own window from the
          updates whose positions fall in it ({!Partial}). *)

(** The type for what an operation makes of operands that are sums
    ({!Devices.partial}). *)
type terms =
  | Closes
      (** It raises for a partial operand, naming the [Nx.place] that closes
          it where it lies. *)
  | Keeps
      (** It is linear in its partial operands, which are sums over the
          same groups: its results are sums over those groups, each device
          computing them from its terms. An operand that is no sum is read
          at the union without its sum. Where the devices would compute by
          partials, a partial operand raises as for [Closes]. *)
  | Sums
      (** A contraction that asks for its sum, or whose [a], [b] or [init] is
          one: as [Keeps], but the mesh axes that cut an axis it reduces leave
          the results a sum over them too, in place of copies, each device
          computing its term from its tiles ({!Partial}). *)

type 'd t = {
  operands : 'd Devices.placement array;
      (** Where each operand is read, in the operation's operand order: its
          own placement, one whose window on each device its own holds
          there, or, for an operand of positions that no order reads where
          it lies, one it moves to before the devices compute
          ({!gathers}). *)
  result : 'd Devices.placement;
  compute : compute;
}

type named = {
  by : string;
  name : string;
  place : string;
  at : unit Devices.placement;
  read : unit Devices.placement;
}
(** The type for the argument of a composite operation that an operand derives
    from, which a refusal names in its place: the composite [by], the argument's
    [name], the function that places it, as ["Nx.place"], its placement [at],
    and the placement [read] at which the operand would be read. *)

val route :
  by:string ->
  ?named:(int -> unit Devices.placement -> named option) ->
  ?positions:int list ->
  ?terms:terms ->
  ?addend:int ->
  rule ->
  'd Devices.placement array ->
  int array array ->
  'd t
(** [route ~by ~named ~positions ~terms ~addend r ps shapes] routes an operation
    of rule [r] over operands at [ps] of [shapes], as the module's preamble
    states, the operands numbered in [positions] (default none) holding
    positions the others are read at, and its partial operands as [terms]
    (default [Closes]) says. The operand numbered [addend] (default none) is one
    the operation adds to its results, as a contraction's [init]. Where it is a
    sum that [terms] keeps, its cuts join the union and its sum does not: it is
    read as the results' terms, each device adding its own, so it is a sum over
    the results' groups; results that are no sum without it are one over its
    groups, and join it on each group's first device. [ps] and [shapes] are of
    one positive length, and [r] names each axis of each operand. Operands all
    at one placement are read there and their results lie there, where it cuts
    no axis or [r] is [Elementwise]. A route reads an operand at a placement
    other than its own only through views of its arrays, or, for its positions,
    by moving them there ({!gathers}). A factor of no element is read whole by
    every operand, each of which holds all of it, unless [terms] is [Sums], which
    keeps its cut: the results are then a sum over the mesh axes that cut it,
    of terms that hold no product. Every other cut is kept.

    The placements [ps] are over one set, as their operation's brand has them,
    and each fits its shape ({!Devices.check_rank}).

    Raises [Invalid_argument] naming [by] with the preamble's message where an
    operand cannot be read where it lies, and naming the [Nx.place] that closes
    a partial operand where [terms] does not keep it, where two partial operands
    are sums over other groups, or where [addend] is a sum over other groups
    than the results'. Where [named i q] (default [None]) is [Some n] for the
    operand [i] a refusal names, and [q] the placement that puts it as the
    remedy needs, the message names [n] in its place: [n.by], then [n.name],
    [n.at], [n.place] and [n.read] where the preamble's message names the
    operand, its placement, [Nx.place] and its remedy. *)

val backward :
  rule -> int -> int array -> 'd Devices.placement -> 'd Devices.placement
(** [backward r i s q] is the placement of operand [i], of shape [s], that
    results at [q] read by [r]: [q]'s cut of a result axis that an axis of the
    operand becomes, scans, indexes or regroups into in tiles that divide both
    extents cuts that axis, and every other cut of [q] holds copies. *)

val holds : 'd Devices.placement -> int array -> 'e Devices.placement -> bool
(** [holds p s q] is [true] iff a value of shape [s] at [p] holds, on each
    device of [q], the window [q] gives that device, so that a view of the array
    there reads it. A device holds every empty window. *)

val gathers : 'd t -> int -> 'e Devices.placement -> int array -> bool
(** [gathers r i p s] is [true] iff [r] reads its operand [i], at [p] of shape
    [s], at a placement [p] does not hold on each device: the operand moves
    there first, each device receiving the part of its window it lacks. It
    allocates only where [p] is not the placement [r] reads it at. *)
