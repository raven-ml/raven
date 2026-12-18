(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Device sets and placements: the devices values live on, the kernels that
    compute on them, and how a value's shape lies over them.

    A set is minted once and never changes: its devices, its kernels, and a
    number unique in the process, so two mints of one list are two sets.

    A placement gives each device of a set, or one device alone, its share of a
    value: for each axis of the value, all of it or one of a number of
    {e tiles}, and for a value that is a sum, which of its {e terms}. The
    devices are laid in C order over a mesh, and the mesh axes that number a
    device's tiles of an axis {e cut} it. Mesh axes have no names or numbers
    here: two placements are equal where they give each device one share, so
    meshes of other extents can make one placement.

    {!Route} also places an operation's loops: the axes of its results, then one
    for each factor it reduces, numbered past every axis a value can have. Such
    a placement says which run of each loop a device computes. It stays in the
    route, which reads the operands' and the results' placements off it.

    A set holds the placement of each of its devices alone and of its whole,
    made at its mint, so on the eager path two values on one device have
    physically equal placements. Sets and placements are immutable once {!mint}
    returns; any domain reads them.

    Brands are phantom. Nothing at run time reads ['d], and a value's arrays
    lie on its placement's devices whatever its brand. A brand names one
    set, and a set's module unpacked twice gives it two brand names. A
    placement is a {!place} at every brand, so the engine holds placements
    at [unit] in routes and reads them at an operation's brand, without a
    conversion. {!set} then gives a placement's set at whatever brand its
    caller names. [Nx] keeps its placements' brand abstract, which ties a
    program's placement to its set's brand, and {!same}, nx's one brand cast,
    relates two brands only where they name one set.

    This module is nx's one site that names nx.cpu.

    Errors are [Invalid_argument] naming the [by] the caller passes. *)

type host
(** The brand of {!val-host}. *)

type +'d t
(** The type for sets of brand ['d]. *)

type place
(** The type for placements. *)

type 'd placement = place
(** The type for placements over a set of brand ['d], a {!place} whatever
    ['d] is. *)

type +'d mesh
(** The type for named axes over a set's devices. *)

(** {1:sets Sets} *)

val host : host t
(** [host] is set [0]: {!Rig.host} alone, computed by nx.cpu. *)

val mint : by:string -> ?kernels:(module Nx_kernel.S) -> Rig.t list -> 'd t
(** [mint ~by ~kernels ds] is a new set over [ds], in their order, numbered
    after every earlier mint. Without [kernels], it is nx.cpu's if every device
    of [ds] runs on the host ({!Rig.runs_on_host}), and has none otherwise.

    Raises [Invalid_argument] naming [by] if [ds] is empty or repeats a device,
    or if [kernels] does not compute on one of [ds]. *)

val number : 'd t -> int
val count : 'd t -> int

val same : 'd t -> 'e t -> ('d, 'e) Type.eq option
(** [same s s'] is [Some Equal] iff [s] and [s'] are one set. The cast holds
    only where each argument's brand is the public brand of the value its set
    came from: inside nx, {!set} gives a set at whatever brand its caller
    names. *)

val position : 'd t -> Rig.t -> int option

val kernels : 'd t -> (module Nx_kernel.S) option
(** [kernels s] is who computes on [s] eagerly. It reads a field. *)

val pp : Format.formatter -> 'd t -> unit
(** [pp] formats a set as its devices, [set [CUDA:0; CUDA:1]], {!val-host} as
    [host]. *)

(** {1:placements Placements} *)

val one : 'd t -> int -> 'd placement
(** [one s k] is [s]'s device [k] alone, made at [s]'s mint.

    Raises [Invalid_argument] if [k] is not below [count s]. *)

val on : 'd t -> 'd placement
(** [on s] is the whole value on every device of [s], made at [s]'s mint:
    [one s 0] for a set of one device. *)

val check_axis : string -> int -> unit
(** [check_axis by axis] raises [Invalid_argument] naming [by] if [axis] is
    negative or not below {!Nx_array.Layout.max_rank}, an axis no value has. *)

val split : by:string -> axis:int -> 'd t -> 'd placement
(** [split ~by ~axis s] cuts [axis] into one window per device of [s], in order,
    as {!window} balances them: [one s 0] for a set of one device. Raises
    [Invalid_argument] naming [by] if [axis] is negative or not below
    {!Nx_array.Layout.max_rank}. *)

val mesh :
  by:string ->
  ?sums:string list ->
  'd mesh ->
  (int * string list) list ->
  'd placement
(** [mesh ~by ~sums m cuts] cuts each axis [a] of [(a, names)] over the mesh
    axes [names], major first, into windows as {!window} balances them, the
    value a sum over the mesh axes [sums] (default none); a mesh axis neither
    names holds copies. Raises [Invalid_argument] naming [by] for a name [m]
    lacks, an axis or a name in two cuts or in a cut and [sums], or an axis that
    is negative or not below {!Nx_array.Layout.max_rank}. *)

val set : 'd placement -> 'd t

val bare : 'd placement -> bool
(** [bare p] is [true] iff [p]'s set has no kernels. *)

val on_host_set : 'd placement -> bool
(** [on_host_set p] is [true] iff [set p] is {!val-host}. *)

val equal : 'd placement -> 'e placement -> bool
(** [equal p q] is [true] iff [p] and [q] give the same devices of one set the
    same share of every value. It allocates nothing. *)

(** {2:devices Devices}

    A placement's devices are in its set's order, at positions [0] to
    [size p - 1]. A function given a position requires one of these and does not
    check it: past the last, one device of several would answer for the next. *)

val size : 'd placement -> int
(** [size p] is the number of devices of [p]: [1] or its set's. *)

val rig : 'd placement -> int -> Rig.t
(** [rig p j] is [p]'s device at position [j], below [size p]. *)

val nth : 'd placement -> int -> 'd placement
(** [nth p j] is the whole value on [rig p j] alone, made at the set's mint. [j]
    is below [size p]. *)

val index : 'd placement -> 'e placement -> int
(** [index p here] is the position in [p] of the one device of [here], or [-1]
    where it is not one of [p]'s. *)

(** {2:shares Shares} *)

val window : 'd placement -> int array -> int -> Nx_array.Move.range array
(** [window p shape j] is the window of a value of [shape] that [p]'s device at
    [j] holds: all of an axis that [p] does not cut. Along an axis of extent [n]
    cut into [t] tiles, numbered major first over the mesh axes that cut it,
    tile [i] holds the [n / t] elements after those of the tiles before it, one
    more where [i < n mod t]. The windows of one cut are disjoint, cover the
    axis in tile order and differ by one element at most; one is empty only
    where [n < t]. [j] is below [size p], and [shape] has each axis that [p]
    cuts ({!check_rank}). *)

val check_rank : by:string -> 'd placement -> int -> unit
(** [check_rank ~by p r] raises [Invalid_argument] naming [by] if [p] cuts an
    axis that a shape of rank [r] lacks. *)

val term : 'd placement -> int -> int
(** [term p j] is the number of the term that [p]'s device at [j] holds within
    its group: [0] where [p] is not {!partial}. *)

val leader : 'd placement -> int -> int
(** [leader p j] is the first position whose device holds the share of the one
    at [j]: [j] itself where no earlier one does. *)

val cuts : 'd placement -> (int * int) list
(** [cuts p] is each axis that [p] cuts with its number of tiles, two or more,
    by increasing axis. *)

val tiles : 'd placement -> int -> int
(** [tiles p axis] is the number of tiles that [p] cuts [axis] into: [1] where
    it does not. *)

val group : 'd placement -> int
(** [group p] is the number of terms a value at [p] is the sum of: [1] where [p]
    is not {!partial}. *)

val partial : 'd placement -> bool
(** [partial p] is [true] iff a value at [p] is a sum. *)

val whole : 'd placement -> bool
(** [whole p] is [true] iff each device of [p] holds all of the value: [p] cuts
    no axis and is not {!partial}. *)

(** {2:others Other shares}

    Each of these gives [p]'s devices other shares, and is [p] itself where they
    are its own. *)

val filter_map : (int -> int -> int option) -> 'd placement -> 'd placement
(** [filter_map f p] cuts axis [b] as [p] cuts axis [a] for each [(a, t)] of
    {!cuts} for which [f a t] is [Some b], and no other axis. A sum stays one.
    [f] gives no axis twice; nothing checks it. An axis may be one that no value
    has, {!Nx_array.Layout.max_rank} or above: {!Route} numbers an operation's
    factors there. *)

val uncut : ?axis:int -> 'd placement -> 'd placement
(** [uncut ~axis p] is [p] with [axis] whole on each device; without [axis],
    every axis. A sum stays one. *)

val closed : 'd placement -> 'd placement
(** [closed p] is [p] for the value itself where [p] is for its terms: no sum.
*)

val sum : 'd placement -> axis:int -> 'd placement
(** [sum p ~axis] is [p] with [axis] whole on each device and its tiles made
    terms, after any terms [p] has: where a contraction over [axis] leaves its
    results. *)

val unsum : 'd placement -> axis:int -> 'd placement
(** [unsum p ~axis] is [p] with its terms made the tiles of [axis], and no sum.

    Raises [Invalid_argument] if [p] cuts [axis]. *)

val union : 'd placement -> 'd placement -> 'd placement option
(** [union p q] gives each device that [p] and [q] share its tiles and terms in
    both. Where one of them is {!whole} on each device of the other, it is the
    other. It is [None] if they have other devices, if they cut one axis unlike
    or are sums of other terms, or if no one mesh has the mesh axes of both. *)

(** {2:printing Printing} *)

val pp_placement : Format.formatter -> 'd placement -> unit
(** [pp_placement] formats a placement on one device as the device's name, and
    others as [on [CUDA:0; CUDA:1]], [split ~axis:0 [CUDA:0; CUDA:1]],
    [partial [CUDA:0; CUDA:1]], or [mesh 2x2 [CUDA:0; …]] followed by
    [~partial:0] for the mesh axes it sums over and [~axis:1/0] for each axis it
    cuts and the mesh axes that cut it. *)

val pp_call : Format.formatter -> 'd placement -> unit
(** [pp_call] formats the [Nx.Placement] expression that makes the placement
    over a set named [s]. Where that is a mesh, it is over a [Mesh.v s] of the
    fewest axes that make the placement, named ["g0"], ["g1"], …. *)

(** {1:meshes Meshes} *)

val mesh_v : by:string -> 'd t -> (string * int) list -> 'd mesh
(** [mesh_v ~by s axes] lays [s]'s devices in row-major order over the named
    [axes]. Raises [Invalid_argument] naming [by] unless the extents are
    positive and multiply to [count s] and the names are distinct. *)
