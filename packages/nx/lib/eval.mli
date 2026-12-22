(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Dispatch: an operation's one entry, from nx's functions to its meaning.

    An operation's {e eager meaning} is {!run}'s. Its operands must be alive,
    and none may be traced. Its rule is checked and routed once
    ({!Prim.val-route}) before anything is allocated, claimed or computed. Each
    operand is read where the route reads it, by views of its arrays where it
    lies, and the operation computes by partials ({!Partial}) or by windows
    ({!Partition.windows}), as the route says, on {!Exec.eager}. An operation
    whose operands are live arrays at one placement ({!Prim.home}) computes
    there by {!Exec.windows}, as its route would have it: its shapes are checked
    first ({!Prim.val-layouts}), and its kernels refuse a loop's dtypes and
    coordinates. An operation of no operands computes where {!Prim.val-route}
    puts it, each device its window. The operation consumes the donated handles
    among its operands as {!Donate} states, after the route
    ({!Donate.with_consumer}): its first result takes the memory of a handle
    that may hold it and lies where the route puts the results
    ({!Donate.called}), and one that raises frees that memory when its claim
    ends. A movement of a handle claims nothing. It passes on a handle over the
    moved arrays. A [Place] onto the host from another set places the value
    ({!Exec.place}), waits for the copies that write its arrays
    ({!Rig.Buffer.wait}), then raises the oldest failure pending on that set
    ({!Check.raise_oldest}). A [Check] on the host raises at its issue.
    Elsewhere it is read at its issue where that waits for nothing
    ({!Check.written}), and is otherwise computed as its partition
    ({!partition}), whose check of one flag on one device {!Check} keeps pending
    ({!Check.add}).

    Each interpretation's extent runs under a handler of its own. An operation
    that a live [Extent] or a traced operand may send to an interpretation
    performs one effect, which the innermost handler whose interpretation
    reaches it answers: by running the rule in its clause, on the handler's
    parent fiber, outside the interpretation and every handler inside it, with
    the extent suspended until the rule returns. The receiver first refuses a
    traced operand of another interpretation that is not around it. An
    operation no handler answers is {!run}'s, and raises where an operand is
    traced.

    A second effect asks one interpretation's handler one of two questions
    about the caller. The first is whether the handler is around the
    caller. The second is whether it is around the caller with no [Extent]
    interpretation between them, and an [Extent] handler in between answers
    it [false]. Where that handler is absent, either answer is [false].

    Each donated handle reaches a rule as its arrays, lent ({!Donate.lent}),
    whose memory is shared from then on. Other operands reach the rule as
    they are.

    One atomic counts the live [Extent] interpretations of the process, on
    every domain: a continuation may resume on any domain, so no domain's own
    count could tell an extent is absent. With the count at zero, an operation
    without a traced operand reads it and nothing else. The count is a hint
    that is never low. While any [Extent] lives, on any domain, every operation
    of every domain performs the dispatch effect, which costs it a perform and
    changes no result; a continuation dropped inside an extent keeps the count
    high for the life of the process.

    This module lies above the rest of the engine: {!Exec}, {!Partial} and
    {!Check} compute what it dispatches, and nx's functions call it. *)

open Value

val interpret :
  name:string ->
  reach ->
  ('r. interpretation -> by:string -> 'r prim -> 'r) ->
  (interpretation -> 'a) ->
  'a
(** [interpret ~name reach rule f] is [f i] under [i]'s handler, [i] a new
    interpretation that gives the operations it reaches the meaning
    [rule i ~by op]. [i] is live, and counted if [reach] is [Extent], until [f]
    returns or raises. *)

type answer = { answer : 'r. by:string -> 'r prim -> 'r option }
(** A representation's answer: an operation's result, or [None] to refuse it. *)

val represent :
  name:string -> refusal:string -> ?walk:walker -> answer -> interpretation
(** [represent ~name ~refusal ?walk answer] is a new representation: never live
    and under no handler, so that it is around no operation and its rule
    receives none. {!eval} sends an operation to it, before any handler, where
    the first of the operation's traced operands whose interpretation is not
    live is a live value it owns: a placement is [walk] placing each part
    ({!Ptree.rewalk}) where it has a walk, and any other operation, a placement
    without a walk included, is [answer]'s result. An operation [answer] refuses
    goes on as one over a traced operand that no interpretation is around.
    {!Prim.refuse} words each refusal of a value it owns. Without [walk], a
    structure's walk passes its values as arrays. *)

val inert : name:string -> string -> interpretation
(** [inert ~name refusal] is {!represent} without a walk, whose answer refuses
    every operation. *)

val recast :
  by:string -> ('w, 'r) dtype -> ('v, 's, 'd) t -> ('w, 'r, 'd) t option
(** [recast ~by dt x] is [Some y] iff a representation with a walk owns [x],
    where [y] is its walk's [x] at [dt] over the parts [x] has
    ({!Ptree.rewalk}). Where it is [None], the cast is an operation, which goes
    to a walk-less representation's answer. It allocates nothing where it is
    [None].

    Raises [Invalid_argument] naming [by] if [x] is a dead value of a
    representation with a walk. *)

val recopy : by:string -> ('v, 's, 'd) t -> ('v, 's, 'd) t option
(** [recopy ~by x] is [Some y] iff a representation with a walk owns [x], where
    [y] is its walk's [x] over a copy of each part [x] has ({!Ptree.rewalk}),
    each copy an operation named [by]. Where it is [None], the copy is an
    operation, which goes to a representation's answer. It allocates nothing
    where it is [None].

    Raises [Invalid_argument] naming [by] if [x] is a dead value of a
    representation with a walk. *)

val live : interpretation -> bool
(** [live i] is [true] iff [i]'s extent has not ended. A representation is never
    live. *)

val traced :
  interpretation -> ('v, 's, 'd) form -> ('v, 's, 'd) payload -> ('v, 's, 'd) t
(** [traced i f p] is a value of form [f] that [i] owns, keeping [p]. *)

val twinned :
  interpretation -> ('v, 's, 'd) t -> ('v, 's, 'd) payload -> ('v, 's, 'd) t
(** [twinned i c p] is a value of [c]'s form that [i] owns, keeping [p], whose
    twin is [c].

    Raises [Invalid_argument] naming [Nx.Prim.twinned] if [i] is a
    representation. *)

val read_through : ('v, 's, 'd) t -> ('v, 's, 'd) t
(** [read_through x] is the twin of a traced [x] whose owner is live and
    around the caller with no [Extent] interpretation between them, read
    through in turn, and [x] otherwise. It asks each owner once
    ({!interpret}'s handler). *)

val payload : interpretation -> ('v, 's, 'd) t -> ('v, 's, 'd) payload option
(** [payload i x] is [Some p] iff [i] owns [x], [p] what it keeps. It
    allocates nothing. *)

val owner : ('v, 's, 'd) t -> interpretation option
(** [owner x] is the interpretation that owns [x], if [x] is traced. It
    allocates nothing. *)

val refusal : by:string -> ('v, 's, 'd) t -> string option
(** [refusal ~by x] is the message with which an operation named [by] refuses
    its operand [x] wherever it is applied, and [None] if some place takes [x]:
    {!Prim.refusal}'s for [Outside] if [x] is traced and its owner is not
    {!live}, and otherwise {!Prim.ended}'s. It performs no effect, and allocates
    nothing where it is [None]. *)

val quiet : unit -> bool
(** [quiet ()] is [true] iff the count of live [Extent] interpretations is
    zero: none is live, on any domain. *)

val run : by:string -> 'r prim -> 'r
(** [run ~by op] is [op]'s eager meaning, as stated above. No interpretation
    receives it.

    Raises [Invalid_argument] naming [by] for a dead or traced operand and
    where [op]'s operands break its rule, before any handle is claimed, and
    as {!Donate.with_consumer}, {!Exec} and {!Check} state. *)

val eval : by:string -> 'r prim -> 'r
(** [eval ~by op] is [op]'s meaning, as stated above: {!run}'s where no
    [Extent] is live and no operand is traced, and otherwise what the
    handlers around the caller make of it. Errors name [by]. *)

val partition : Partition.engine -> by:string -> 'r prim -> 'r
(** [partition e ~by op] is [op] computed as its partition on [e]: a [Place]
    by {!Partition.place}, a [Check] as the check of one flag on one device
    as [Nx.Prim.partition] states, and any other operation by partials
    ({!Partial}) or by windows ({!Partition.windows}), as its route
    ({!Prim.val-route}) says, a gather's or a scatter's positions first moved
    where the route reads them. {!run} computes an operation so on
    {!Exec.eager}.

    Raises [Invalid_argument] naming [by] where [op]'s operands break its
    rule, and what [e]'s steps raise. *)

(** The type for a composite's argument: a value and its name, or the parts
    of a structure, its name and the function that places it. *)
type 'd arg =
  | Arg : string * ('v, 's, 'd) t -> 'd arg
  | Parts : string * string * 'd Ptree.packed list -> 'd arg

val whole_at : 'd Devices.placement -> ('v, 's, 'd) t -> bool
(** [whole_at p x] is [true] iff [x] is no sum and lies at [p], whole on each of
    its devices: where every argument of a {!composite} does, [composite] is its
    body. It allocates nothing. *)

val composite : by:string -> 'd arg list -> (unit -> 'a) -> 'a
(** [composite ~by args f] is [f ()], the body of the composite operation [by]
    over the arguments [args], each with its name ({!Composite.call}). Each
    operation inside it notes how its results derive from its operands
    ({!Composite.note}), so that a refusal names the argument an operand derives
    from. Over arguments that all lie whole at one placement, none cut and none
    a sum, no operation over values derived from them alone refuses one: there
    it is [f ()], which notes nothing and allocates nothing more. *)

val all_whole : 'd any list -> bool
(** [all_whole xs] is [true] iff [xs] all lie whole at one placement, none a
    sum: where {!numbered} is its body. It allocates nothing. *)

val numbered : by:string -> 'd any list -> (unit -> 'a) -> 'a
(** [numbered ~by xs f] is {!composite} over the operands [xs] of one operation
    that [f] broadcasts or moves first: a refusal names them by number, as the
    operation's own does ({!Route.operand}). *)

val apply1 :
  by:string ->
  Nx_kernel.Prog.op1 ->
  ('w, 'r) dtype ->
  ('v, 's, 'd) t ->
  ('w, 'r, 'd) t

val apply2 :
  by:string ->
  Nx_kernel.Prog.op2 ->
  ('w, 'r) dtype ->
  ('v, 's, 'd) t ->
  ('v, 's, 'd) t ->
  ('w, 'r, 'd) t

val apply3 :
  by:string ->
  Nx_kernel.Prog.op3 ->
  ('a, 'b, 'd) t ->
  ('v, 's, 'd) t ->
  ('v, 's, 'd) t ->
  ('v, 's, 'd) t
(** [applyN ~by k dt x …] is {!eval} of the one-node map [k] ({!Prim.op1} to
    {!Prim.op3}), with result dtype [dt] ([apply3]'s: its second operand's).
    With no live [Extent] and no traced operand, live arrays of one shape at
    physically one placement whose set has kernels, where [k] takes their dtypes
    into [dt], compute by one {!Exec.map} of the program {!Prim.node1} to
    {!Prim.node3} keep, which builds no operation and may share the layout of
    [x] ([apply3]'s second operand). Other operands compute by {!run} of the
    operation, whose rule raises on operands it does not take. *)

val literal :
  by:string ->
  swapped:bool ->
  Nx_kernel.Prog.op2 ->
  ('w, 'r) dtype ->
  ('v, 's, 'd) t ->
  'v ->
  ('w, 'r, 'd) t
(** [literal ~by ~swapped k dt x c] is {!eval} of the map over [x] of
    {!Prim.literal2}'s program of [k] and the literal [c], read first where
    [swapped] and second otherwise, with result dtype [dt]. No value holds [c].
    With no live [Extent], a live array whose set has kernels computes by one
    {!Exec.map}, which builds no operation, as {!apply2} does.

    Raises [Invalid_argument] as {!Prim.literal2} does. *)

val contract :
  by:string ->
  ?sum:bool ->
  batch:(int * int) iarray ->
  contracting:(int * int) iarray ->
  acc:Nx_array.Dtype.any ->
  ('v, 's) dtype ->
  ('a, 'b, 'd) t ->
  ('c, 'e, 'd) t ->
  ('v, 's, 'd) t option ->
  ('v, 's, 'd) t
(** [contract ~by ~sum ~batch ~contracting ~acc dt a b init] is {!eval} of
    the contraction [Contract] of [a] and [b] from [init] into [dt], the sum
    of the devices' terms where [sum] (default [false]) and its contracting
    pairs are cut. With no live [Extent], it is {!Exec.contract} where that
    answers. *)

val place :
  by:string -> 'e Devices.placement -> ('v, 's, 'd) t -> ('v, 's, 'e) t
(** [place ~by p x] is {!eval} of [Place (p, x)]. With no live [Extent], a
    live value on one device already at [p] answers at once, over its array,
    whose memory it marks shared ({!Rig.Buffer.share}). *)

val move : by:string -> Nx_array.Move.t -> ('v, 's, 'd) t -> ('v, 's, 'd) t
(** [move ~by mv x] is {!eval} of [Move (mv, x)]. With no live [Extent], a
    live array whose layout expresses the movement answers at once, a view
    of its memory, which it marks shared ({!Exec.view_of}), as {!eval}
    would. *)

val bitcast :
  by:string -> ('w, 'r) Value.dtype -> ('v, 's, 'd) t -> ('w, 'r, 'd) t
(** [bitcast ~by dt x] is {!eval} of [Bitcast (dt, x)], with {!move}'s fast
    path. *)

val reshape : by:string -> int array -> ('v, 's, 'd) t -> ('v, 's, 'd) t
(** [reshape ~by s x] is [x] itself where [x] has shape [s], and {!move} of
    [Reshape s] otherwise. Returned as itself, [x] keeps its memory unshared,
    so an operation consuming a donation of [x] may write there.

    Raises [Invalid_argument] naming [by] if [x] is dead, if the reshape adds or
    drops an axis of one element beside another ({!Route.ambiguous}), which the
    caller states with an axis map ({!mapped}), and as {!move} does. *)

val mapped : by:string -> int iarray -> ('v, 's, 'd) t -> ('v, 's, 'd) t
(** [mapped ~by p x] is [x] itself where [p] is the identity of [x]'s axes,
    and {!move} of [Permute p] otherwise: the axis map that states which
    axes of one element go and come, so that each kept axis keeps its cut
    on the axis it becomes. Returned as itself, [x] keeps its memory
    unshared, as {!reshape}'s.

    Raises [Invalid_argument] naming [by] if [x] is dead, and as {!move}
    does. *)

val broadcast : by:string -> int array -> ('v, 's, 'd) t -> ('v, 's, 'd) t
(** [broadcast ~by s x] is [x] itself where [x] has shape [s], and {!move}
    of [Broadcast s] otherwise, as {!reshape} is. *)

val owned :
  by:string ->
  (('v, 's, 'd) t -> ('w, 'r, 'd) t) ->
  ('v, 's, 'd) t ->
  ('w, 'r, 'd) t
(** [owned ~by f y] is [f y], for [f] movements and bitcasts of [y], a value the
    caller computed and reads no more, holding [y]'s memory as [y] held it:
    where [f] makes a view, that memory stays unshared, so a donation of the
    result may write there, as into a fresh result. {!move} shares it for good,
    and {!bitcast} too, since neither can know that nothing else reads [y].

    [y] ends, donated to [f] ({!Donate.donate}), so [y] must be none of the
    caller's operands nor a view of one. A traced [y], which holds no memory,
    and a handle are moved as they are. A value cut across devices is moved on
    each device, each device's window a view of [y]'s window there, which stays
    unshared too. *)
