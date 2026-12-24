(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** Range and reduction simplification.

    Rewrites of a kernel's loops ({!Op.Range}) and of the reductions and ends
    that close them: listing the ranges a reduction or end closes, merging and
    splitting ranges when that simplifies their indices, shrinking ranges to the
    bound the stores inside them guard them with, and computing reductions whose
    value has a closed form. *)

(** {1:ranges Ranges} *)

val pm_flatten_range : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_flatten_range] replaces the sources of an {!Op.Reduce} or {!Op.End}
    after its value by the ranges they are or run inside, in order, each once.
*)

val data_ranges : Ops.t list -> Ops.t list
(** [data_ranges us] are the ranges that the values [us] are computed from,
    which leaves out those that only order them, through an {!Op.After}. A load
    of a register is computed from its place alone: a register holds what the
    same step stored. *)

val pm_simplify_ranges : (Ops.t Ops.Tbl.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_simplify_ranges] simplifies a kernel's ranges, with a context that
    starts empty:
    - at a {!Op.Sink}, two ranges [r0] and [r1] of one axis type, neither of
      whose sizes reads the other, merge into one range [n] of the product of
      their sizes, [r0] becoming [n / size r1] and [r1] [n mod size r1], when
      neither size can be negative nor is known to be [0], when the greatest
      product is a value of {!Dtype.Int64} and of the sizes' type, when that
      quotient and remainder fold away, when every node that closes either may
      merge them, and when every node that is not pure runs inside both or
      neither. The pure nodes are {!Op.Set.elementwise}, {!Op.Set.irreducible},
      {!Op.Index}, {!Op.Load} and {!Op.Stack}. A reduction ({!Op.Reduce}) whose
      value reads only pure nodes and reductions merges any two of its ranges;
      an {!Op.End}, and any other reduction, run their ranges as loops nested by
      axis type, then identity, so they merge only ranges next to each other in
      that order; no other node merges the ranges it closes. One pair merges per
      rewrite;
    - a range [r] that a store's index guards with [r < c] for a constant [c],
      inside which every effect is a {!Op.Store} whose index so guards it, and
      that no reduction or {!Op.Stage} closes, as a range or within an
      expression among the ranges it closes, nor reads in the size of a range it
      closes, is shrunk to the least of its size and the greatest such [c] when
      the kernel's {!Op.Sink} is reached. Reads take no part.

    Only a sink carrying kernel information is shrunk, and then simplified. That
    is a pass over a whole graph: it rewrites with {!Shape.val-symbolic}, the
    bounds of ranges included, since every reader changes with it, where
    {!Shape.simplify}, for an expression, leaves its ranges whole, since others
    read them. The context keeps the guards recorded until the rewrite ends. *)

val pm_split_ranges : (Ops.t Ops.Tbl.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_split_ranges] splits a range of constant size [n] whose remainder by a
    constant [c] dividing [n] is taken, and that is not a warp axis, into an
    outer range of size [n / c] and an inner one of size [c], with a context
    that starts empty. The first such [c] found splits the range. The split is
    applied, and the result simplified, when the kernel's {!Op.Sink} is reached;
    only a sink carrying kernel information is rewritten. *)

val pm_split_row_ranges : (Ops.t Ops.Tbl.t, Ops.t) Ops.Pattern_matcher.t
(** [pm_split_row_ranges] marks for {!pm_split_ranges}, which it runs before in
    the same rewrite, a range that a reduction does not close but reads as its
    quotient by a constant [c] equal to the size of a range the reduction
    closes, when [c] divides the range's size. The reduction then runs in the
    outer range alone and the inner range's points share it, as a row kernel's
    reductions read a flat range of rows and their elements
    ({!Ops.kernel_info}'s [row]). *)

(** {1:effects Effects} *)

(** An effect, a store or a call, runs once per step of the ranges
    ({!Ops.val-ranges}) it depends on, and a rewrite that keeps every value may
    drop a range from what it reads: [r / 8] over a range [r] of size [8] is [0]
    at every step. So effects are pinned to their ranges while values fold, the
    selection of instructions included, and bare where a pass reads what their
    places depend on. A rewrite that runs while they are bare must not drop a
    range that an effect depends on by its value alone. *)

val pin_effects : Ops.t -> Ops.t
(** [pin_effects sink] is the kernel [sink] with each effect pinned to the
    ranges it runs inside. Each {!Op.Index} or {!Op.Shrink} of storage that an
    effect may write ({!Ops.buf_uop}) reads it through an {!Op.After} of the
    ranges its offsets depend on. An effect that depends on other ranges too
    reads through an {!Op.After} of those the storage of the place it stores to
    ({!Ops.at_storage}). A {!Op.Call} reads so the first storage it takes, a
    place in it or the whole, or else its first value. Calls' bodies are left as
    they are. *)

val pm_unpin_effects : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_unpin_effects] undoes {!pin_effects} where it is redundant: what reads
    storage through an {!Op.After} of ranges alone reads it directly where it
    runs inside those ranges without it. The {!Op.After} stays only where a
    rewrite removed a range.

    A place loosens its own storage, and a store and a call what {!pin_effects}
    pins them by: a call reaches storage it takes, a register's element too,
    where it runs, as a store does its own. An instruction ({!Ops.ins}) loosens
    its operands, which it reads where it runs, and an {!Op.After} the
    instructions it orders after. The offset of a place and the value of a store
    keep theirs: a register they read is read by itself, inside the ranges its
    {!Op.After} names, while the store may run inside more. *)

val unpinned : Ops.t -> Ops.t
(** [unpinned s] is the storage [s] without its outer {!Op.After}s of ranges
    alone, those of {!pin_effects} among them. *)

val pinned : (Ops.t -> Ops.t) -> Ops.t -> Ops.t
(** [pinned f sink] is [f] of the kernel [sink] with its effects pinned
    ({!pin_effects}), and then bare wherever they kept their ranges
    ({!pm_unpin_effects}): each effect of [sink] that [f] keeps runs once per
    step of the ranges it ran inside, whatever [f] folds. *)

(** {1:reductions Reductions} *)

val pm_reduce_unparented : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_reduce_unparented] removes from a sum, product or maximum ({!Op.Reduce})
    the ranges its value does not run inside, and those in lanes that it is not
    computed from ({!data_ranges}): a sum over such ranges is multiplied by the
    number of steps they make, the product of their sizes with a negative one
    counted as [0], and a product raised to it; where they make none, the
    reduction is its operation's identity. Its type stays its own, whatever the
    sizes'. The sum of a [-0.] so computed is [-0.], where adding the terms to
    [0.] gives [0.] ({!Op.Reduce}). A float sum or product takes a number that
    is no constant rounded to its own type: past 2{^ 11} steps in float16 an odd
    number may round to an even one, and the power of a negative value lose its
    sign.

    Raises [Invalid_argument] if a source of the reduction after its value is
    not a range, or if the value is not computed from a range in lanes but
    waits, through an {!Op.After}, for a store of a register that is: the lanes
    share the register. *)

val pm_reduce_collapse : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_reduce_collapse] is the rewrites that compute a sum over a range in
    closed form: {!pm_reduce_unparented}; integer comparisons [x + y < c] and
    [x * y < c] solved for [x] when [y] and [c] do not depend on a range and no
    value wraps ({!Ops.exact}); the sum of a value over the part of a range
    where it is selected by bounds on the range, as the size of that part times
    the value, and [+0.] for a float over an empty part; sums distributed over
    additions; an integer product by a boolean cast as a selection; a sum over a
    selection whose condition has a conjunct free of the range, as that conjunct
    selecting the sum over the rest, [0] where it is false; and
    {!Shape.val-symbolic}. A float sum so computed is its terms added in another
    order, which rounds differently.

    Raises [Invalid_argument] as {!pm_reduce_unparented} does. A sum over a
    range of size [1] raises it, since {!Shape.val-symbolic} folds the range to
    [0]. *)

val pm_reduce_simplify : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_reduce_simplify] is {!pm_reduce_unparented}, and replaces a sum over
    ranges ({!Op.Reduce} of {!Op.Add}) that {!pm_reduce_collapse} computes
    without any range by its closed form. Each range is collapsed in turn, with
    the values its part of the graph reads from outside standing for variables
    bounded as those values are; a sum whose part holds an effect
    ({!Op.Set.effectful}) or another reduction is left as it is. A sum over a
    range of size [1] is its value where the range is [0].

    Raises [Invalid_argument] as {!pm_reduce_unparented} does. *)

val running_in : Ops.t list -> Ops.t -> Ops.t list
(** [running_in over x] is the nodes that computing [x] runs again at each point
    of the ranges [over], each after its sources: those that run in one of
    [over], or in a range that a reduction among them closes. *)

val hold_around : Ops.t -> Ops.t
(** [hold_around red] is the sum [red] over one range with each value that what
    runs in it reads from outside it held ({!Ops.hold}), the range's own size
    included. What runs in a range that a reduction inside [red] closes is
    inside too. Constants and parameters stay. *)

val load_collapse : Ops.t -> Ops.t option
(** [load_collapse red] is the sum [red] over one range ({!Op.Reduce} of
    {!Op.Add}) computed without the range, by {!pm_reduce_collapse}'s closed
    forms and by taking a value selected where an integer index that does not
    depend on the range equals the range, cast to a type that holds its values
    or not, at that index, as when indexing a tensor with another one: the value
    there where the index is within the range, and [0] elsewhere. It is [None]
    when no such form removes the range, and when [red] is no sum or sums over
    several ranges.

    Raises [Invalid_argument] as {!pm_reduce_unparented} does. *)

val pm_load_collapse : (unit, Ops.t) Ops.Pattern_matcher.t
(** [pm_load_collapse] replaces a sum by {!load_collapse}'s, where it is one;
    cuts a range of a reduction whose value does no more with its count than
    compare it with constants, into at most 4 ranges in each of which those
    comparisons are constant, where the value no longer reads the range, unless
    the reduction is a float product, whose cut would overflow where its factors
    in turn do not, or the value is {!Ops.invalid} in some trips; and solves
    [x + y < c] for [x] when [x] is a {!Dtype.Weak_int} that reads memory and
    [y] and [c] do not. *)

(** {1:optimised Optimised kernels} *)

val optimized : Ops.t -> Ops.t
(** [optimized sink] is the kernel [sink], whose optimisations are applied,
    simplified before its axes expand: {!Symbolic.sym}, gates moved onto the
    loads they select ({!Symbolic.pm_move_where_on_load}), {!pm_flatten_range},
    {!pm_reduce_unparented} and {!pm_unpin_effects}.

    Raises [Invalid_argument] as {!pm_reduce_unparented} does. *)
