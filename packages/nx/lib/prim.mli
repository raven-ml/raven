(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Operations as data, and values' facts: the functions over {!Value.prim} and
    {!Value.t} that the engine and [Nx.Prim] share.

    Every function is total over the constructors. {!val-route} states each
    operation's rule once: the shapes, dtypes, axes and attributes its
    operands must have, where it reads them, and each result's layout and
    placement, from {!Route}; {!results_at} makes the results' forms from what
    it decided. The eager engine routes, places and allocates destinations
    through them, and interpretations make traced results through {!results},
    so the two agree in dtype, layout and placement. A sharded value's shape
    is the whole's, which it holds; each shard is its device's window of it.
    This module lies above {!Value} and {!Route}. *)

open Value

(** {1:facts Values' facts}

    [placement] allocates nothing, and so do [dtype], [rank] and [dim] of a
    value on one device. *)

val form : ('v, 's, 'd) t -> ('v, 's, 'd) form
val dtype : ('v, 's, 'd) t -> ('v, 's) dtype

val placement : ('v, 's, 'd) t -> 'd Devices.placement
(** [placement x] is where [x]'s bytes are, or will be for a traced value: its
    form's. *)

val of_arrays :
  'd Devices.placement ->
  shape:int array ->
  ('v, 's) Nx_array.t iarray ->
  ('v, 's, 'd) t
(** [of_arrays p ~shape arrays] is the live value of [shape] over [arrays], one
    per device of [p], each its window of [shape]: [Array] for one, [Shards]
    otherwise. Nothing checks the windows. *)

val dead : ('v, 's, 'd) t -> string option
(** [dead x] is [Some why] once [x] has ended, [why] what it was, and [None]
    while it lives: [x]'s word, or for a handle, [Some why] once a consumer has
    taken or freed its memory, [why] the reason rig gives ({!Rig.Buffer.dead}).
    It allocates nothing for a live value. *)

val alive : by:string -> ('v, 's, 'd) t -> unit
(** [alive ~by x] raises [Invalid_argument] naming [by], [x] as {!pp_value}
    prints it and what [x] was, if [x] died, as
    [Nx.add: float32 [2; 2] was donated] for a donated value and
    [Nx.add: float32 [2; 2] was donated to Nx.mul] for a handle whose memory
    [Nx.mul] took. *)

val ended : by:string -> ('v, 's, 'd) t -> string option
(** [ended ~by x] is the message {!alive}[ ~by x] raises with, if [x] died. *)

(** Why a function refuses a traced value. *)
type refused =
  | Outside  (** An operation its interpretation is not around. *)
  | Eager  (** Eager execution has no meaning for it. *)
  | Elements  (** A read of its elements or a wait needs elements. *)
  | Bytes  (** Its arrays or their layouts are asked for. *)
  | Count  (** It is a slice's mask, whose count is data. *)
  | Keys  (** It is a scope's key, whose keys the host would compute. *)
  | Operand of int
      (** A consumer reads its operand at this position by its arrays. *)

val refusal : by:string -> ('v, 's, 'd) t -> refused -> string
(** [refusal ~by x why] is the message with which [by] refuses the traced value
    [x] for [why]. For a value of a representation it is {!ended}'s if [x] died,
    and otherwise [by], a colon and the representation's refusal, whatever
    [why]. For another it is [by] and what [why] says of [x]'s interpretation,
    running or returned, and for [Outside] of a running one, {!ended}'s if [x]
    died.

    Raises [Invalid_argument] if [x] is not traced. *)

val refuse : by:string -> ('v, 's, 'd) t -> refused -> 'a
(** [refuse ~by x why] raises [Invalid_argument] with {!refusal}[ ~by x why].
    Every function that refuses a traced value calls it, so that a
    representation words each refusal. *)

val arrays : ('v, 's, 'd) t -> ('v, 's) Nx_array.t iarray
(** [arrays x] is [x]'s arrays, one per device of its placement, whether [x]
    lives or not. Raises [Invalid_argument] for a traced value. *)

val any : ('v, 's) Nx_array.t iarray -> Nx_array.any array
(** [any xs] is [xs] untyped, in order. *)

val rank : ('v, 's, 'd) t -> int

val dim : ('v, 's, 'd) t -> int -> int
(** Raises [Invalid_argument] if the axis is not below {!rank}. *)

val same_shape : ('v, 's, 'd) t -> ('w, 'r, 'd) t -> bool
(** [same_shape x y] is [shape x = shape y]. It allocates nothing. *)

val shape : ('v, 's, 'd) t -> int array
(** [shape x] is a fresh array. *)

val layout_shape : ('v, 's, 'd) t -> int iarray
(** [layout_shape x] is [x]'s shape as layouts hold it: for a value on one
    device, or a traced one, its layout's, which it does not copy. *)

val has_shape : ('v, 's, 'd) t -> int array -> bool
(** [has_shape x s] is [shape x = s]. It allocates nothing. *)

val axis : by:string -> int -> int -> (Format.formatter -> unit) -> int
(** [axis ~by r a what] is [a] as an axis of a value of rank [r], counted from
    the end where [a] is negative. Raises [Invalid_argument] naming [by], [a]
    and the value as [what] prints it, if [a] is no axis of it. *)

val merge : int array -> int array -> (int array, int * int * int) result
(** [merge s s'] is the shape [s] and [s'] broadcast to, aligned at their last
    axes, each extent equal or [1]; [Error (a, e, e')] at the first axis [a] of
    that shape where [s] has [e] and [s'] has [e'], neither [1] nor the other.
*)

val pp_shape : Format.formatter -> int array -> unit
(** [pp_shape ppf s] prints [s] as nx's messages do: [[2; 3]]. *)

val pp_value : Format.formatter -> ('v, 's, 'd) t -> unit
(** [pp_value ppf x] prints [x]'s dtype and shape as nx's messages do:
    [float32 [2; 3]]. *)

val check_shape : by:string -> int iarray -> unit
(** [check_shape ~by s] raises [Invalid_argument] naming [by] and [s] unless
    [s] is a layout's shape ({!Nx_array.Layout.fits}): where an extent is
    negative, [s] has more than {!Nx_array.Layout.max_rank} axes, or its
    extents other than [0] multiply past {!Nx_array.Layout.max_numel}. *)

val check_value : by:string -> ('v, 's) dtype -> 'v -> unit
(** [check_value ~by dt v] raises [Invalid_argument] naming [by], [v] and
    [dt]'s range unless [dt] holds [v] ({!Nx_array.Dtype.holds}). *)

val broadcast_shape : by:string -> int array -> int array -> int array
(** [broadcast_shape ~by s s'] is [merge s s']'s shape. Raises
    [Invalid_argument] naming [by] and both shapes where they do not broadcast.
*)

val expect : ('v, 's) dtype -> 'd any -> ('v, 's, 'd) t
(** [expect dt (Any x)] is [x] at [dt]'s type. Raises [Invalid_argument] naming
    both dtypes if [x]'s dtype is another. *)

(** {1:operations Operations} *)

type operands =
  | Operands : 'd any list -> operands
      (** An operation's operands, all of one brand. *)

val name : 'r prim -> string
(** [name op] is [op]'s constructor, as ["Map"]. *)

val pp : Format.formatter -> 'r prim -> unit
(** [pp] formats an operation: its name, its programs as expressions over its
    operands [x0], [x1], …, and each operand's dtype, shape and placement. A
    program node read more than once prints once, as [nK = …] before the
    outputs, and as [nK] where it is read. *)

val kind : Nx_kernel.Prog.node -> string
(** [kind n] names [n] in messages by its innermost constructor, as ["Exp"]
    for [Op1 (Unary Exp, _, _)], ["Where"] or ["In"]. A [Coord] is named
    ["Iota"] and a [Const] ["Fill"]. *)

val operands : 'r prim -> operands
(** [operands op] is [op]'s operands in order: a map's or a reduction's loads;
    a scan's loads then its carry; a gather's [idx] then [x]; a scatter's
    [idx], [updates] then [into]; a contraction's [a], [b], then each it has of
    [init], [a_scale], [b_scale] and [segments]' ids; an assembly's pieces;
    a triangular solve's [a] then [b]; [Check]'s [ok] then its data; the one
    operand of the others. Every position below is one in this order. *)

val own_index :
  'r prim -> (int list * Nx_array.Layout.t * Nx_array.Dtype.any) option
(** [own_index op] is the positions in {!val-operands} of the operands [op]
    reads only at its first result's own index, each of which a kernel may
    take as that result's destination ({!Nx_kernel.S}), with that result's
    layout and dtype: a map's plain loads, a scatter's [into], a
    contraction's [init], an assembly's first piece where it covers the whole
    result. [None] for an operation with none. *)

val fold :
  ('v 's 'd. 'e -> 'a -> ('v, 's, 'd) t -> 'a) -> 'e -> 'a -> 'r prim -> 'a
(** [fold f e acc op] folds [f e] over [op]'s operands in {!val-operands}'
    order. [e] carries what [f] needs, so that [f] can be closed: it then
    allocates nothing for an operation other than a factorisation or a
    check. *)

val iteri : ('v 's 'd. int -> ('v, 's, 'd) t -> unit) -> 'r prim -> unit
(** [iteri f op] is [f i x] for each operand [x] of [op], at its position [i] in
    {!val-operands}. *)

val exists : ('v 's 'd. ('v, 's, 'd) t -> bool) -> 'r prim -> bool
(** [exists f op] is whether [f x] for some operand [x] of [op]. Neither it
    nor {!iteri} allocates for an operation other than a factorisation or a
    check. *)

val lies_at : 'd Devices.placement -> 'r prim -> bool
(** [lies_at p op] is whether every operand of [op] lies at [p], and a loop
    of no loads names [p], physically. It allocates nothing. *)

val home : 'r prim -> unit Devices.placement option
(** [home op] is the placement of [op]'s operands where each is a live [Array]
    and they lie at physically one: {!val-route} reads them there and puts the
    results there, computed by windows. [None] elsewhere, for a loop of no
    loads, a [Place] and a [Check]. *)

val map : ('v 's 'd. ('v, 's, 'd) t -> ('v, 's, 'd) t) -> 'r prim -> 'r prim
(** [map m op] is [op] with each operand [x] replaced by [m x]. *)

val lanes_named : int array -> string
(** See {!Nx.Prim.lanes_named}. *)

val failure : lanes:int -> (int array -> 'e -> exn) -> int array -> 'e -> exn
(** See {!Nx.Prim.failure}. *)

val mapi :
  ('v 's 'd. int -> ('v, 's, 'd) t -> ('v, 's, 'd) t) -> 'r prim -> 'r prim
(** [mapi m op] is [op] with each operand [x] at position [i] in {!val-operands}
    replaced by [m i x]: [op] itself where [m] returns each operand
    itself. *)

val rule : 'r prim -> Route.rule
(** [rule op] is how [op]'s results depend on its operands: its route and each
    device's windows of its operands ({!Route.window}) come from it alone. A
    loop of no load has the rule of one load of its shape: each device of its
    placement computes its window of the loop. A scan of no load from a carry
    has its carry's row alone. A contraction's scale is read
    at its operand's windows where a cut keeps its blocks whole, and whole
    elsewhere. [Rows]' ids follow [a]'s segmented axis, and [b]'s axis of
    its groups is reduced, a factor after the pairs that no axis of [a]
    shares, a tile's groups numbered from its first ({!Partial}). A gather's
    axis of [x] is reduced, each device gathering from its window of it,
    where [x] has fewer than {!Nx_array.Layout.max_rank} axes, a
    [complex128] one fewer, since its partials stack along a new axis; it is
    read whole otherwise. Its positions are read at the results' windows. A
    [Contracting] contraction is read whole along its contracting pairs, its
    ids along their segmented axis. An
    assembly's axis becomes the result's where every piece's region covers
    all of it in order, and is read whole elsewhere. *)

type origin = {
  start : int array;  (** The window's start along each axis. *)
  extents : int array;  (** The shape of the loop it is a window of. *)
}
(** The type for a loop's {e origin}: where the window of a loop's shape that
    it computes lies, in a loop of [extents]. A window's start along an axis
    lies in [\[0, e - n\]], [e] the axis's extent and [n] the window's. *)

val no_origin : origin
(** [no_origin] is the origin of an operation that needs no offset: [[||]]
    for both. *)

val local : 'r prim -> Nx_array.Move.range array -> 'r prim * origin
(** [local op w] is [op] computing the window [w] of its first result, over
    operands the caller gives at their windows ({!Route.window}), and its
    origin. It is a loop over its window [l] of its shape ({!within}),
    whose origin is [l]'s start in its shape, a fold of [w]'s shape, a
    movement by {!local_move}, and an assembly into [w]'s shape, each region
    covering all of [w]'s range in order along an axis [w] cuts. An
    operation other than a loop has the origin {!no_origin}. The window's
    elements are those of {!offset} of the operation by its origin.

    Raises [Invalid_argument] for a window of an assembly that cuts an axis a
    piece's region does not cover all of in order: its rule reads that axis
    whole. *)

val local_move :
  Nx_array.Move.t -> Nx_array.Move.range array -> Nx_array.Move.t
(** [local_move mv w] is the movement that gives the window [w] of [mv]'s
    result from the operand's window [w] reads: a reshape or a broadcast to
    [w]'s extents; a slice that takes all of the operand's window along each
    axis whose range starts at [0] by step [1], and keeps any other range; a
    permutation or a sliding window unchanged. [w] must be a window a route
    gives a device ({!Route.route}), which holds whole rows of both extents
    along an axis [mv] regroups ({!Route.Regroups}).

    [Exec] moves each device's array by it, since {!local}'s type does not
    say that it gives a movement back for a movement. *)

val within : 'r prim -> Nx_array.Move.range array -> 'r prim * origin
(** [within op l] is the loop [op], a map, a reduction or a scan, over the
    window [l] of its loop's shape, over loads the caller gives at their
    windows, and its origin, [l]'s start ({!starts}) in [op]'s loop's shape:
    a loop of [l]'s extents, whose programs read coordinates from [0], and
    which computes [l]'s elements once {!offset} by its origin. A reduction
    folds the terms [l] holds alone. {!local} of a loop is [within] the
    loop's window that its result's window reads.

    Raises [Invalid_argument] for an operation that is not a loop. *)

val starts : Nx_array.Move.range array -> int array
(** [starts l] is the start of each range of [l]. *)

val offset : 'r prim -> origin -> 'r prim
(** [offset op o] is the loop [op] with each [Coord c] of its programs read
    as [Coord c + o.start.(c)], for [o.start] of the loop's rank: [op] over
    the window of its loop's shape that starts at [o.start]. It is [op]
    where [o.start] is [[||]], and an operation other than a loop is
    itself. *)

val layouts : by:string -> 'r prim -> Nx_array.Layout.t array
(** [layouts ~by op] is the layouts of [op]'s results that eager execution
    gives them, after checking its operands against its rule: one per result
    of a [Linalg] or a [Unique], one that every result of any other operation
    shares, none for a [Check]. A [Place]'s is its result's at its own
    placement. Every layout but a [Move]'s, a [Bitcast]'s and a [Place]'s is
    C-contiguous from offset 0: a loop's own layout, which its rule requires
    so, or the contiguous layout of the result's shape.

    It leaves a loop's dtypes to {!check_dtypes}.

    Raises [Invalid_argument] naming [by] where [op]'s operands break its
    rule, a loop of no loads with no placement or one with loads that names
    one included, and where a loop of no loads names a placement that cuts
    an axis its shape lacks ({!Devices.window}), a reduction or a scan of
    no loads one that is a sum, or a scan of no loads one its carry does not
    lie at. *)

val check_dtypes : by:string -> 'r prim -> unit
(** [check_dtypes ~by op] raises [Invalid_argument] naming [by] where a loop
    [op]'s loads, results or coordinates do not fit its program
    ({!Nx_kernel.map_refusal}, {!Nx_kernel.reduce_refusal},
    {!Nx_kernel.scan_refusal}). {!val-route} and {!val-results} check so; every
    kernel library refuses such a loop too, so an operation that goes straight
    to its kernel asks this only to name what it refused. *)

val terms : 'r prim -> (int -> bool) -> Route.terms
(** [terms op summed] is what [op] makes of its operands that [summed] names by
    their position in {!val-operands}, as sums ({!Route.terms}): [Keeps] for a
    map, and a reduction of one [Sum], whose programs are linear in them, and
    whose padded loads read none; for a gather whose positions are no sum; for a
    copy and a movement. A program is linear in an operand where each node that
    reads it is [Add], [Sub], [Neg] or [Copy] of nodes that are, [Mul] of one by
    a node that is not, [Fdiv] of one by a node that is not, or [Where] of nodes
    that are by a condition that is not. [Sums] for a contraction whose [a] or
    [b] alone is a sum, with an [init] that is one or not, or neither where its
    [init] is one or it asks for its sum ([sum]). [Closes] for any other. *)

val summable : by:string -> ('v, 's) dtype -> unit
(** [summable ~by dt] raises [Invalid_argument] naming [by] unless a value
    of [dt] may be a sum: a float, a complex, or an integer that is its own
    carrier ({!Nx_kernel.carrier}), of 8 bits or more. Its terms are values
    of [dt] that add as its own additions do. *)

val off_first : 'r prim -> (int -> bool) -> 'r prim
(** [off_first op summed] is [op], whose {!terms} for [summed] is [Keeps], as
    a device that holds no group's first term computes it: each operand of
    an [Add] or a [Sub] of its programs that reads no sum beside one that
    does replaced by the additive identity, [-0] for an addend, [+0] for a
    subtrahend, [0] for an integer, and each case of a [Where] and each
    output that reads no sum replaced so as an addend. A whole operand so joins the sum once, on its
    group's first device. It is [op] for an operation other than a map or a
    reduction. *)

(** The type for what an operation's rule decides. *)
type routed = {
  route : unit Route.t option;
      (** Where it reads each operand, in {!val-operands}' order, where its
          results lie and how its devices compute them: [None] for [Place]
          and [Check], which are not routed. A reduction's or a scan's of no
          operands reads one load of its loop's shape at its placement. *)
  layouts : Nx_array.Layout.t array;  (** Its results' ({!val-layouts}). *)
}

val route : by:string -> 'r prim -> routed
(** [route ~by op] is what [op]'s rule decides, checked once. Operands that lie
    at one placement that cuts no axis are read there and their results lie
    there; otherwise {!Route.route} of {!rule} decides, given a gather's or a
    scatter's positions, operand 0, as its [positions], and a contraction's
    [init], operand 2, as its [addend]. A map of no loads lies where it names,
    each device of that placement computing its window of the results. A
    reduction or a scan of no operands is routed as over a load of its loop's
    shape at the placement it names, its rule's one operand; a scan of no loads
    from a carry by its carry, which lies there. Any other operation of no
    operands lies on the host.

    Raises as {!check_dtypes} and {!val-layouts} do, then as {!Route.route}
    does, and where a result at a sum, a map's, a creation's or a
    contraction's, is of a dtype not {!summable}. *)

val results_at :
  unit Devices.placement ->
  Nx_array.Layout.t array ->
  ('v 's 'd. int -> ('v, 's, 'd) form -> ('v, 's, 'd) t) ->
  'r prim ->
  'r
(** [results_at p layouts m op] is [op]'s result, its value at position [k]
    made by [m k f], [f] the form eager execution gives it at [p], laid out as
    [layouts], [op]'s {!val-layouts}; [()] for [Check]. A [Place]'s result lies
    at its own placement. It checks nothing. *)

val results :
  by:string ->
  ('v 's 'd. int -> ('v, 's, 'd) form -> ('v, 's, 'd) t) ->
  'r prim ->
  'r
(** [results ~by m op] is {!results_at} of what {!val-route} decides for [op]:
    its results' layouts, at the placement of its results.

    Raises [Invalid_argument] naming [by], before [m] is called, where [op]'s
    operands break its rule. *)

val reduction :
  ('d, 'a) reduction -> Nx_kernel.reduction * int * Nx_array.Dtype.any
(** [reduction r] is what [r] computes, the program output it reduces and the
    dtype of its first result, as [Nx.Prim.reduction] states. A kernel takes
    the first two ({!Nx_kernel.S.reduce}). *)

val reductions :
  ('d, 'r) reductions -> (Nx_kernel.reduction * int * Nx_array.Dtype.any) array
(** [reductions rs] is {!val-reduction} of each of [rs], in order. *)

val kernel_reductions :
  ('d, 'r) reductions -> (Nx_kernel.reduction * int) iarray
(** [kernel_reductions rs] is what each of [rs] computes and the output it
    reduces, in order, as {!Nx_kernel.S.reduce} takes them. *)

val kernel_reduction : ('d, 'a) reduction -> Nx_kernel.reduction * int
(** [kernel_reduction r] is what [r] computes and the output it reduces, as
    {!Nx_kernel.S.scan} takes it. *)

val reduction_name : Nx_kernel.reduction -> string
(** [reduction_name r] names [r] in messages, as ["Logsumexp"] or
    ["Arg Max"]. *)

val reduced : int array -> int iarray -> int array
(** [reduced s axes] is [s] without [axes]. *)

val node1 :
  Nx_kernel.Prog.op1 ->
  ('a, 'b) dtype ->
  ('v, 's) dtype ->
  Nx_kernel.Prog.t option

val node2 : Nx_kernel.Prog.op2 -> ('a, 'b) dtype -> Nx_kernel.Prog.t option

val node3 :
  Nx_kernel.Prog.op3 ->
  ('c, 'e) dtype ->
  ('a, 'b) dtype ->
  Nx_kernel.Prog.t option
(** [nodeN k x …] is [Some] the program {!Nx_kernel.Prog.of_node} makes of
    the one node [k] reading its operands in order, over an operand of [x]
    into [y] for [node1 k x y], two of [x] for [node2 k x], and one of [c]
    then two of [x] for [node3 k c x]. It is [None] where [k] does not take
    them ({!Nx_kernel.Prog.accepts1} and its siblings). A program is kept
    once made: a call that finds it allocates nothing. Domains may call it
    concurrently; two that find its slot empty at once each make an equal
    program. *)

val identity : ('v, 's) dtype -> Nx_kernel.Prog.t
(** [identity dt] is the program of one operand of [dt] that gives it back
    ({!Nx_kernel.Prog.is_identity}). It is kept once made, as {!node1}'s
    programs are. *)

val op1 :
  by:string ->
  Nx_kernel.Prog.op1 ->
  ('w, 'r) dtype ->
  ('v, 's, 'd) t ->
  (('w, 'r, 'd) t * unit) prim

val op2 :
  by:string ->
  Nx_kernel.Prog.op2 ->
  ('w, 'r) dtype ->
  ('v, 's, 'd) t ->
  ('v, 's, 'd) t ->
  (('w, 'r, 'd) t * unit) prim

val op3 :
  by:string ->
  Nx_kernel.Prog.op3 ->
  ('a, 'b, 'd) t ->
  ('v, 's, 'd) t ->
  ('v, 's, 'd) t ->
  (('v, 's, 'd) t * unit) prim
(** [opN ~by k dt x …] is the map of the one node [k] over [x …], of [x]'s
    shape, with result dtype [dt] ([op3]'s: its second operand's).

    Raises [Invalid_argument] naming [by] where [k] does not take the operands'
    dtypes ({!Nx_kernel.Prog.accepts2} and its siblings). *)

val literal2 :
  by:string ->
  swapped:bool ->
  Nx_kernel.Prog.op2 ->
  ('v, 's) dtype ->
  'v ->
  Nx_kernel.Prog.t
(** [literal2 ~by ~swapped k dt c] is the program of [k] over one operand of
    [dt] and the literal [c] of [dt], held in the program: [k x c], or [k c x]
    where [swapped]. Each call makes its program, and nothing is kept
    between calls.

    Raises [Invalid_argument] naming [by] and [c] where [dt] does not hold [c]
    ({!check_value}), and naming [by] where [k] does not take [dt]. *)

val contract_shape :
  by:string ->
  batch:(int * int) iarray ->
  contracting:(int * int) iarray ->
  segments:'d index Nx_kernel.segments option ->
  acc:Nx_array.Dtype.any ->
  ('a, 'b, 'd) t ->
  ('c, 'e, 'd) t ->
  ('v, 's, 'd) t option ->
  'd scale option ->
  'd scale option ->
  int array
(** [contract_shape ~by ~batch ~contracting ~segments ~acc a b init sa sb] is
    the shape of the contraction's result, [sa] and [sb] [a]'s and [b]'s
    scales, as {!Nx_kernel.Shape.contract} gives it: the contraction's rule,
    which {!results} applies to [Contract].

    Raises [Invalid_argument] naming [by] where the pairs, the scales or the
    segments do not fit [a] and [b], [init] has another shape, or [acc] is a
    boolean or a float narrower than float32. *)

val scale_shape : 'd scale -> int array
(** [scale_shape s] is the shape of [s]'s array. *)

(** {1:loads Loads} *)

val load_any : 'd load -> 'd any
(** [load_any l] is the operand [l] reads. *)

(** {1:families Transforms and factorisations} *)

val routine_name : ('d, 'r) linalg -> string
(** [routine_name l] names [l]'s routine in messages, as ["Cholesky"]. *)

(** {1:reading Reading results} *)

(** The outputs of a map whose dtypes are known at run time, and how to read
    its result as values. *)
type 'd outputs =
  | Outputs : ('d, 'r) outs * ('r -> 'd any list) -> 'd outputs

val outputs : Nx_array.Dtype.any list -> 'd outputs
(** [outputs dts] is the outputs of the dtypes [dts], in order. *)

val iter_outs :
  ('v 's. ('v, 's, 'd) t -> unit) -> ('d, 'r) outs -> 'r -> unit
(** [iter_outs f outs r] is [f y] for each value [y] of a map's result [r], in
    position order. *)

val iter_reduction :
  ('v 's. ('v, 's, 'd) t -> unit) -> ('d, 'r) reduction -> 'r -> unit

val iter_reductions :
  ('v 's. ('v, 's, 'd) t -> unit) -> ('d, 'r) reductions -> 'r -> unit
(** [iter_reduction] and [iter_reductions] are {!iter_outs} for a loop's
    results. *)

val iter_results : ('v 's 'd. ('v, 's, 'd) t -> unit) -> 'r prim -> 'r -> unit
(** [iter_results f op r] is [f y] for each value [y] of [op]'s result [r], in
    position order. *)

val result_arrays : 'r prim -> 'r -> Nx_array.any array array
(** [result_arrays op r] is, per result of [op] in position order, the arrays
    of [r]'s value there: one per device of its placement. Raises
    [Invalid_argument] if a result is traced. *)

val zip :
  'r prim ->
  'r option array ->
  ('v 's 'd. int -> ('v, 's, 'd) t option array -> ('v, 's, 'd) t) ->
  'r
(** [zip op rs f] is a result of [op] whose value at position [k] is
    [f k vs], [vs.(j)] the value at [k] of [rs.(j)], or [None] where
    [rs.(j)] is. Each of [rs] is a result of [op] or of an operation of its
    result type, as {!local}'s. *)
