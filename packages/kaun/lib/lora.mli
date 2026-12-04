(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Low-rank adapters of matrices (Hu et al., 2021).

    An {e adapter} of a matrix [w] of shape [[| m; n |]] is two {e factors}, [a]
    of shape [[| r; n |]] and [b] of shape [[| m; r |]], where [r] is the
    adapter's {e rank}. It stands for the update [s · b · a] of [w], where the
    number [s] is the adapter's {e multiplier}, which a {!type-scale} gives from
    [r]. The {e merged matrix} is [w + s · b · a]. Its product with an input [x]
    is the sum of two products of [x], [x @ wᵀ + (s · (x @ aᵀ)) @ bᵀ], whose
    second is the adapter's {e term} at [x]. Training the factors leaves [w] as
    it is, and the two products need no array of [w]'s shape.

    The {e adapters} of a model of structure [M] are the model itself at payload
    [t option], [Some] at each matrix that has an adapter and [None] at every
    other parameter. A rank lives in its factors' shapes, so each matrix may
    have its own. The adapters are a structure, which transformations,
    optimizers and files take as they take a model. Their description nests
    {!walk} at [M]'s positions ({!Nx.Ptree.nest}). It is made where it is used,
    as every description ({!Nx.Ptree}), so a function generic in the device set
    makes it in its body:

    {[
    let adapters =
      Nx.Ptree.(nest (module M) (option (instantiate (module Kaun.Lora))))
    ]}

    {!Nx.Ptree.place} and {!Nx.Ptree.cast} take a module, which for adapters has
    the walk [Nx.Ptree.Walk.(under M.walk (option Kaun.Lora.walk))].

    An {e adapted matrix} is a value that keeps a matrix, its adapter, its
    multiplier and its dropout, and has no elements. An {e adapted model}
    ({!adapted}) is a model with an adapted matrix in the place of each matrix
    that has an adapter. Two functions read an adapted matrix, and each adds the
    adapter's part to its read of the matrix ({!section-reads}):
    - {!Linear.apply}, as [x @ wᵀ], adds the adapter's term at [x].
      {!Attention}'s projections are this read, and so is a head tied to a token
      table, written [Linear.apply { w = table; b = None } h].
    - {!Embedding.apply}, as rows, adds the rows [(s · b.(ids)) @ a].

    An adapted matrix answers {!Nx.shape}, {!Nx.val-dtype} and {!Nx.placement}
    as [w] does. Every operation of nx on it, and every read of its elements,
    raises [Invalid_argument] ({!Nx.Prim.inert}) with a message that names the
    function, the matrix's path and what to do, as
    ["Nx.transpose: tok.table is a matrix adapted by Kaun.Lora.adapted, which
     only Kaun.Linear.apply and Kaun.Embedding.apply read; compute it with
     Kaun.Lora.merged, or give a transformation the adapters and call
     Kaun.Lora.adapted in its function"]. A function of nx that applies no
    operation to it answers, as {!Nx.cast} to its own dtype, which is the value
    itself, and {!Nx.zeros_like}, which is an array. A function over a model, as
    {!Nx.Ptree.place}, raises at its first adapted matrix, and may have computed
    on the parameters before it. A forward that reads a matrix in another way
    writes that read as one of the two layers, or gives the matrix no adapter.

    Adapters are used like this:
    + {!init} makes the adapters of a model, every [b] zero.
    + A training objective takes the adapters, makes the adapted model from the
      model it captures ({!adapted}) and applies the model's forward to it.
      [Rune.grad] of the objective over the adapters trains them. The model
      receives no gradient, since the objective captures it.
    + {!adapted} serves inference the same way, from the trained adapters.
    + {!merged} computes the merged matrices, for a model that drops its
      adapters.

    Unless a function's doc says otherwise, a function of this module raises
    [Invalid_argument] with a message that starts with its name, as
    ["Lora.adapted"], then the path of the parameter concerned where there is
    one. *)

(** {1:types Types} *)

type ('a, _) t = { a : 'a; b : 'a }
(** The type for adapters over payload ['a]. At tensor payloads, for a matrix of
    shape [[| m; n |]], [a] has shape [[| r; n |]] and [b] shape [[| m; r |]],
    both of one float dtype, the {e adapter's dtype}.

    An adapter {e fits} a matrix [w] of shape [[| m; n |]] if its factors have
    these shapes with [r >= 1], devices cut neither factor along its rank axis,
    and [w]'s dtype is exact into the adapter's ({!Nx.Dtype.exact}). *)

(** The type for scales, which give an adapter's multiplier [s] from its rank
    [r]. *)
type scale =
  | Alpha of float  (** [s] is [alpha / r] (Hu et al., 2021). *)
  | Rs_alpha of float  (** [s] is [alpha / sqrt r] (Kalajdzievski, 2023). *)

(** {1:constructors Constructors}

    The adapters of a model start with every [b] zero, so the adapted model
    computes what the model computes ({!section-agreement}). Each [a] is drawn
    uniformly from [Nx.Rng.fold_in key i], where [i] is the index of its
    parameter among the model's parameters in walk order, so a change of ranks
    at one parameter leaves the other draws as they were. *)

val make :
  (module M : Nx.Ptree.S) ->
  key:'d Nx.Rng.key ->
  ranks:(Nx.Ptree.Path.t -> int option) ->
  (float, 'c) Nx.dtype ->
  ((float, 'b, 'd) Nx.t, 'd) M.t ->
  (((float, 'c, 'd) Nx.t, 'd) t option, 'd) M.t
(** [make (module M) ~key ~ranks dtype model] is the adapters of [model] at
    [dtype], with an adapter of rank [r] at each parameter of path [p] where
    [ranks p] is [Some r], and [None] elsewhere. Each element of [a] lies in
    \[[-l];[l]), where [l] is [1/√n] stored in [dtype] and [n] is the matrix's
    second extent, a token table's as a linear layer's. A factor lies as its
    matrix does along the axis they share, and whole along its rank axis.

    Raises [Invalid_argument] if [ranks p] is [Some r] at a parameter that is
    not a matrix, whose dtype is not exact into [dtype] ({!Nx.Dtype.exact}) or
    that devices cut along both of its axes, or with [r < 1]. *)

val init :
  (module M : Nx.Ptree.S) ->
  key:'d Nx.Rng.key ->
  ranks:(Nx.Ptree.Path.t -> int option) ->
  ((float, 'b, 'd) Nx.t, 'd) M.t ->
  (('d Nx.float32_t, 'd) t option, 'd) M.t
(** [init (module M) ~key ~ranks model] is
    [make (module M) ~key ~ranks Nx.float32 model]. *)

(** {1:models Adapted models}

    With [~dropout:(rate, key)], the term of each {!Linear.apply} reads its
    input through [Dropout.apply ~rate ~training:true ~key:k], where [k] is
    [Nx.Rng.fold_in key i] and [i] is the index of the matrix among the model's
    parameters in walk order. The matrix's product reads the input itself, and
    {!Embedding.apply} drops nothing. An adapted model keeps one mask for each
    matrix and input shape, at every read and in every step. A training step
    must make the adapted model at each step from a key of that step, which a
    compiled step takes as an argument ({!Dropout.apply}). Inference makes it
    without [dropout]. *)

val adapted :
  (module M : Nx.Ptree.S) ->
  scale:scale ->
  ?dropout:float * 'd Nx.Rng.key ->
  ((float, 'b, 'd) Nx.t, 'd) M.t ->
  (((float, 'c, 'd) Nx.t, 'd) t option, 'd) M.t ->
  ((float, 'b, 'd) Nx.t, 'd) M.t
(** [adapted (module M) ~scale model adapters] is [model] with, in the place of
    each parameter that has an adapter, its adapted matrix, at the multiplier
    [scale] gives the adapter's rank. Every other parameter is [model]'s. It
    computes nothing and allocates no array. Factors that lie otherwise than
    {!make} lays them are read as nx's products read operands that lie so, and
    the first read raises where they refuse.

    Raises [Invalid_argument] naming the first path at which an adapter sits at
    a parameter that is not a matrix, does not fit it ({!type-t}), or has a
    multiplier that is not finite as the adapter's dtype stores it. Raises it
    too if [scale]'s number is not finite, [rate] is outside \[[0];[1]) or [key]
    is a batch of keys, and as {!Nx.Ptree.Payload.map2} does if [model] and
    [adapters] differ in structure. *)

val merged :
  (module M : Nx.Ptree.S) ->
  ((float, 'b, 'd) Nx.t, 'd) M.t -> ((float, 'b, 'd) Nx.t, 'd) M.t
(** [merged (module M) p] is [p] with each adapted matrix replaced by its merged
    matrix, an array, computed as {!merge} computes it with the multiplier
    {!adapted} gave it. A matrix adapted twice is merged from its first adapter
    on. Every other parameter is [p]'s. It reads no dropout.

    Raises [Invalid_argument] naming the path of an adapted matrix that was
    donated. *)

(** {1:lifetime Lifetime}

    An adapted model reads the model and the adapters it was made from, for as
    long as it is used. Its other parameters are the model's own, so donating it
    ({!Nx.Ptree.donate}) ends them in the model, and ends each adapted matrix
    without ending what the matrix keeps. A read raises once the model's matrix
    or an adapter has ended. *)

(** {1:transformations Under transformations}

    A function that rune traces, as a [Rune.jit]'s, a [Rune.remat]'s or a loop's
    step, may capture an adapted model where it may capture its adapters. A
    transformation tracks its function's arguments, so:
    - A training objective must call {!adapted} on the argument of the function
      [Rune.grad] differentiates. An adapted model made outside it reads
      adapters the differentiation does not track, whose gradient is zero, with
      no raise.
    - Every entry point of rune takes the adapters as its argument, and its
      function calls {!adapted}. Given an adapted model, it raises at the call
      under its own name, as [Rune] states for an argument that every operation
      refuses ({!Nx.Prim.refusal}), and so does a [Rune.jit] whose function
      returns one. *)

(** {1:reads Reads}

    Let [p] hold the adapted matrix of [w] and [l], made with [scale] and no
    dropout, let [p0] hold [w] in its place, [dt] be [w]'s dtype and [s] the
    multiplier. Then, bit for bit and at every placement:
    - [Linear.apply ?sum p x] is
      [Nx.add (Linear.apply ?sum p0 x) (Nx.cast dt (apply ~scale l x))]. Where
      [~sum:true] leaves the matrix's product a partial sum
      ({!Nx.Placement.partial}), the term is whole and {!Nx.add} joins the two.
    - [Embedding.apply p ids] is
      [Nx.add (Embedding.apply p0 ids) (Nx.cast dt (Nx.matmul (Nx.mul_s (Nx.take
       ~axis:0 ids l.b) s) l.a))].

    An adapted [w] is read in turn, and the two adapters' parts add. A handle
    ({!Nx.donate}) given as [x] or [ids] is consumed, as without an adapter. *)

(** {1:agreement Agreement}

    In exact arithmetic each read ({!section-reads}) is the read of the merged
    matrix, so a function [f] that reads each matrix of a model through the two
    layers has [f p] equal to [f (merged (module M) p)]. In floats the two sides
    round differently. Each read differs from the exact one by the rounding of
    the functions that compose it, which their docs bound ({!Nx.contract},
    {!Nx.matmul}, {!Nx.cast}, {!Nx.add}).

    Where [b] is zero, the term is [+0.] wherever [s · (x @ aᵀ)] as {!apply}
    computes it is finite, and the rows are [+0.] wherever [a] is finite. There
    a read is the read of [w], a [-0.] read as [+0.]. *)

(** {1:one One matrix}

    A matrix with no position among a model's parameters takes its adapter by
    these functions. A packed matrix takes its term with {!apply}, and an entry
    of a file its merged matrix with {!merge}, each at a [scale] of its own. *)

val place :
  matrix:(float, 'b, 'd) Nx.t ->
  ((float, 'c, 'e) Nx.t, 'e) t ->
  ((float, 'c, 'd) Nx.t, 'd) t
(** [place ~matrix:w l] is [l] with its factors placed where {!make} lays an
    adapter of [w] ({!Nx.place}). [a] lies as [w] does along its inputs and [b]
    as [w] does along its outputs, each whole along its rank axis. Factors read
    from a file enter a model on devices this way.

    Raises [Invalid_argument] if [w] is not a matrix, [l]'s factors are not
    [[| r; n |]] and [[| m; r |]] for [w]'s [[| m; n |]] with [r >= 1], [w]'s
    dtype is not exact into [l]'s ({!Nx.Dtype.exact}), or devices cut [w] along
    both of its axes. *)

val apply :
  scale:scale ->
  ((float, 'c, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t
(** [apply ~scale l x] is [l]'s term at [x], [(s · (x @ aᵀ)) @ bᵀ], at the
    adapter's dtype [dt]. It has [x]'s shape with the last axis, of [n]
    elements, replaced by one of [m]. It is
    [Nx.matmul (Nx.mul_s (Nx.matmul (Nx.cast dt x) (Nx.transpose l.a)) s)
     (Nx.transpose l.b)], so [x @ aᵀ] closes over the devices that cut [a] along
    its inputs, and [s] multiplies as [dt] stores it.

    Raises [Invalid_argument] if [l]'s factors are not [[| r; n |]] and
    [[| m; r |]] with [r >= 1], devices cut one along its rank axis, [scale]'s
    number is not finite, [s] is not finite as [dt] stores it, [x] is 0-d or its
    dtype is not exact into [dt], and as {!Nx.matmul} does if [x]'s last axis
    does not have [n] elements. *)

val merge :
  scale:scale ->
  ((float, 'c, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [merge ~scale l w] is the merged matrix [w + s · b · a], an array of [w]'s
    dtype and placement. It is
    [Nx.cast (Nx.dtype w) (Nx.contract dt ~init:(Nx.cast dt w) p (Nx.mul_s l.b
     s) l.a)], where [dt] is the adapter's dtype and [p] the pattern
    ["o r, r i -> o i | r"], so the products sum onto [w] at the adapter's
    dtype.

    Raises [Invalid_argument] if [w] is not a matrix, [l] does not fit it
    ({!type-t}), [scale]'s number is not finite or [s] is not finite as [dt]
    stores it, and as nx does if [w] is an adapted matrix ({!merged} merges
    those). *)

(** {1:structure Structure} *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
(** [walk c l] walks [l]'s factors, [a] at ["a"], then [b] at ["b"]. With it
    adapters are a structure ({!Nx.Ptree.S}). *)
