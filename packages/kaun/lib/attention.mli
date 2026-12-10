(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Multi-head self-attention layers (Vaswani et al., 2017).

    An attention layer is a plain record of four {!Linear} projections: query,
    key, value and output. Construct one with {!init} or {!make}. {!apply} is
    attention of a sequence over itself; {!cached} is attention of new tokens
    over a key-value cache, for decoding. Both split the projections into heads,
    run {!scaled_dot_product_attention} and merge through the output projection.
    Like the other layers, an attention layer composes into models through
    record nesting, and {!walk} makes it a structure.

    Head counts are not parameters. [head_dim], the one integer shared by the
    queries, the keys, the cache and the rotary embedding, is an argument of
    {!apply} and {!cached}, and both head counts are read from the projection
    widths: [heads] is the query width over [head_dim] and [kv_heads] the key
    width over [head_dim]. When [kv_heads] is smaller, each key-value head
    serves [heads / kv_heads] query heads (grouped-query attention), which read
    it where it lies, so none is repeated.

    {!scaled_dot_product_attention} is the pure core, with no parameters and no
    head bookkeeping. Use it directly for cross-attention, externally projected
    queries and keys, or custom masking. *)

(** {1:types Types} *)

type ('a, 'd) t = {
  q : ('a, 'd) Linear.t;
  k : ('a, 'd) Linear.t;
  v : ('a, 'd) Linear.t;
  out : ('a, 'd) Linear.t;
}
(** The type for attention parameters over payload ['a]: the query, key, value
    and output projections. *)

(** {1:constructors Constructors} *)

val make :
  ?w_init:('b, 'd) Init.t ->
  ?bias_init:('b, 'd) Init.t ->
  ?bias:bool ->
  ?q_dim:int ->
  ?kv_dim:int ->
  key:'d Nx.Rng.key ->
  embed_dim:int ->
  (float, 'b) Nx.dtype ->
  ((float, 'b, 'd) Nx.t, 'd) t
(** [make ~key ~embed_dim dtype] is a fresh layer attending over [embed_dim]
    features, drawn from [key] and lying where it lies: [q] maps [embed_dim] to
    [q_dim], [k] and [v] map [embed_dim] to [kv_dim], and [out] maps [q_dim]
    back to [embed_dim]. [q_dim] and [kv_dim] default to [embed_dim]; a smaller
    [kv_dim] is grouped-query attention. [w_init], [bias_init] and [bias] are
    passed to every projection and have the defaults of {!Linear.make}.

    The four projections are drawn from four keys {!Nx.Rng.split} makes of
    [key].

    Raises [Invalid_argument] if a dimension is not positive. *)

val init : key:'d Nx.Rng.key -> embed_dim:int -> ('d Nx.float32_t, 'd) t
(** [init ~key ~embed_dim] is [make ~key ~embed_dim Nx.float32]: Glorot-uniform
    weights, zero biases. *)

(** {1:applying Attention of a sequence over itself} *)

val apply :
  head_dim:int ->
  ?mask:('d Nx.pair -> 'd Nx.bool_t) ->
  ?lengths:'d Nx.int64_t ->
  ?rope:'d Rope.t ->
  ?sum:bool ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply ~head_dim p x] is multi-head self-attention over [x], with:

    - [head_dim], the feature width of one head. It must divide the projection
      widths.
    - [mask], which keys each query may see: the mask of {!Nx.val-attention}
      over [[| batch; heads; seq; seq |]], [batch] the product of [x]'s batch
      axes. Under {!Nx.causal} token [i] sees tokens [j <= i]. A boolean
      array [b] shared by the lanes, of shape [[| seq; seq |]], is the mask
      [fun _ -> b]; one per lane, [[| batch; seq; seq |]], takes a heads axis,
      [fun _ -> Nx.reshape [| batch; 1; seq; seq |] b], since a mask's arrays
      align on the right. A query that sees no key yields the output
      projection of zero. Without a mask every token sees every token.
    - [lengths], of the shape of [x]'s batch axes: each lane's number of
      real tokens, which come first, the rest of the lane padding. A token
      sees no key at or past its lane's length, and no value there is read,
      so a NaN in the padding reaches no real token, compiled or not, and a
      compiled call need not compute the padded keys. A padded token's
      output is computed all the same, for the caller to ignore. The pair's
      [len] is the lane's length, and {!Nx.causal} aligns the last query
      with the last real key, as decoding over a cache needs: over a lane
      padded after its real tokens, token [i] sees only the keys up to
      [i - (seq - len)], so the first [seq - len] tokens see none and every
      later real token too few. Causal attention over such lanes is
      [fun p -> Nx.less_equal p.k p.q]. Without [lengths] every token is
      real.
    - [rope], a rotary schedule: the query and key heads are rotated at
      positions [0] to [seq - 1] before the scores.
    - [sum], for the output projection as {!Linear.apply} takes it: a
      tensor-parallel layer whose output projection is cut along its inputs
      keeps the devices' terms and closes them once, after its residual
      add.

    [x]'s last axis must have size [embed_dim] and its second-to-last axis is
    the sequence; earlier axes are batch axes, folded into one for [mask]. The
    result has [x]'s shape and is computed as {!attend} computes it.
    Differentiable through Rune.

    Raises [Invalid_argument] if [x]'s dtype is a float8 or float4 format, [x]
    has fewer than 2 axes, [x]'s last axis does not have size [embed_dim],
    [head_dim] is not positive or does not divide the projection widths, the key
    and value projections differ in width, [kv_heads] does not divide [heads],
    [lengths] does not have the shape of [x]'s batch axes, or [mask]'s results
    or captures do not broadcast to [[| batch; heads; seq; seq |]]. *)

(** {1:cache Decoding with a key-value cache}

    Autoregressive decoding runs the same causal self-attention on a few new
    tokens at a time: the keys and values of earlier positions never change, so
    they are computed once and cached. A {!Cache.t} is two pools of one
    [Positions] store ({!Cache_index.section-declaring}), keys and values, each
    slot holding one token's key or value, with no batch axis; a
    {!Cache_index.t} says where the call's tokens sit in them. The store says
    which keys a token sees: those within its [reach], and its [context] bounds
    the columns a lane may read.

    Everything is functional: {!cached} returns the written cache and never
    mutates its argument. Thread the cache through the decode loop like any
    other state; a cache donated to a compiled call ({!Nx.Ptree.donate}) is dead
    from the donation, and is written in its own storage where [Rune.jit] lends
    the call its memory, as rune.mli's donation rules state.

    The addressing laws are {!Cache_index}'s. The layer adds five:

    + {b Chunking is invariant.} A prompt fed whole, in chunks, token by token,
      or as one-token lanes of one sequence gives the same outputs and the same
      written slots, up to floating-point reassociation.
    + {b A draft is its paths.} Over a {!Cache_index.draft} whose [sees] names
      each token's ancestors, a token's output is the one it has when its path
      from the cache is fed alone, token by token, up to floating-point
      reassociation; a path kept by naming its slots in the table continues as
      if it had been fed so.
    + {b Packing is invariant.} Over {!Cache_index.packed}, each sequence of a
      lane gives the outputs it gives alone over {!Cache_index.whole}, up to
      floating-point reassociation.
    + {b The whole-sequence pass is the cached pass.} Over {!Cache_index.whole},
      {!cached} is causal attention of the tokens over themselves and returns
      its cache as given, at the cost of {!apply}; over {!Cache_index.rows} and
      a fresh cache it gives the same outputs. Kaun owes that agreement for this
      layer. A model defines its training forward pass as {!cached} over
      {!Cache_index.whole}, so it has one implementation and none to keep equal.
    + {b One tensor per cache leaf.} Two sequences share a prefix by naming the
      same slots in an index's table, never by two leaves holding one tensor,
      which a call reads as two values: each leaf's writes are its own, and the
      prefix is stored twice. *)

(** Key-value caches. *)
module Cache : sig
  type ('a, _) t = {
    store : [ `Positions ] Cache_index.store;
    keys : 'a;
    values : 'a;
  }
  (** The type for key-value caches over payload ['a]: at tensors, two pools of
      one store, [[| slots; kv_heads; head_dim |]]. Slot [s] holds the key and
      value of whatever token a cache index stored there. *)

  val make :
    ?cut:'r ->
    kv_heads:int ->
    head_dim:int ->
    ('r, 'd) Cache_index.room ->
    (float, 'b) Nx.dtype ->
    [ `Positions ] Cache_index.store ->
    ((float, 'b, 'd) Nx.t, 'd) t
  (** [make ~cut ~kv_heads ~head_dim room dt store] is a cache of zeros of [dt]
      made by {!Cache_index.pool}, cut by role [cut] along its heads, axis 1. In
      a room of no slots it is the state a {!Cache_index.whole} call is given.

      Raises what {!Cache_index.pool} raises, and [Invalid_argument] if
      [kv_heads] or [head_dim] is not positive. *)

  val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
  (** [walk c cache] reports as {!Cache_index.walk_pool} does, then walks [keys]
      and [values] at ["keys"] and ["values"]: the cache's {!Nx.Ptree.S}
      instance. A decoder's caches, one per block in block order, are
      [Nx.Ptree.list (Nx.Ptree.instantiate (module Attention.Cache))], whose
      leaf paths are ["0.keys"], ["0.values"], ["1.keys"], ... A store is part
      of the structure, so a compiled step takes one program per store. *)

  val attend :
    ?scale:float ->
    ?sinks:(float, 'b, 'd) Nx.t ->
    ?only:'d Nx.int64_t ->
    ((float, 'b, 'd) Nx.t, 'd) t ->
    'd Cache_index.t ->
    (float, 'b, 'd) Nx.t ->
    (float, 'b, 'd) Nx.t ->
    (float, 'b, 'd) Nx.t ->
    (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) t
  (** [attend cache index q k v] is [(y, cache')]: [k] and [v],
      [[| batch; kv_heads; seq; head_dim |]], written, then the attention of
      [q], [[| batch; heads; seq; head_dim |]], over the keys each token sees:
      its sequence's, at or before its position, within the store's reach, and
      under a {!Cache_index.draft} those [sees] names. [y] has [q]'s shape; a
      token that sees no key gives zeros. [scale] and [sinks] are
      {!val-attend}'s. Each lane's read ends at its length. With [only],
      [[| batch; seq; n |]], token [i] of lane [b] reads only the positions
      [only.(b).(i)] it sees, [-1] for none, a position named twice read twice.
      Differentiable through Rune.

      Raises [Invalid_argument] if a shape differs, [kv_heads] does not divide
      [heads], the store's fields are not positive, the lane's width passes the
      store's context, the index lacks the store or has a {!Cache_index.window},
      or [only] is given in a tree or on a packed index. *)
end

val cached :
  head_dim:int ->
  ?rope:'d Rope.t ->
  ?sum:bool ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) Cache.t ->
  'd Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) Cache.t
(** [cached ~head_dim p cache index x] is causal self-attention of the tokens
    [x], of shape [[| batch; seq; embed_dim |]], over their sequences, and
    [cache] with their keys and values written. The result has [x]'s shape.

    A token sees the positions of its sequence at or before its own, those of
    this call included, within the reach of the cache's store; under a
    {!Cache_index.draft}, the sequence before the call and the draft tokens it
    sees: a prompt fed whole, in chunks, or token by token gives the same
    outputs up to floating-point reassociation. A hole
    ({!Cache_index.section-laws}) takes no weight, and neither does a draft
    token that stores nothing. With [rope], queries and keys are rotated at the
    index's positions before the keys are stored. A padded token's output is the
    output projection of zero. [sum] is as {!apply} takes it.

    The layer writes and attends through {!Cache.attend}. On a whole index the
    tokens attend over themselves and [cache] is returned as it is, at the cost
    of {!apply}: a model's whole-sequence forward pass is this function over
    {!Cache_index.whole}. Over a table without a selection each leaf costs one
    scatter of the call's tokens, and the attention reads the pools through a
    table of [context] slots per lane ({!Cache_index.pages}), in place unless
    the pools are cut along their slots, and outside a draft reads no key past
    each lane's {!Cache_index.lengths}; under a selection, one gather of each
    token's chosen columns, and each token attends over its own. Both trace once
    under [Rune.jit] per store whatever the index holds. Consumed by a compiled
    step that lends it the pools' memory, the step's cost does not depend on the
    size of the cache. Steps of their own tokens, caches and indices, stacked
    along a new axis 0, map under [Rune.vmap]. Differentiable through Rune.

    Raises [Invalid_argument] if [x]'s dtype is a float8 or float4 format, [x]
    does not have shape [[| batch; seq; embed_dim |]] with the index's batch and
    seq, [head_dim] is not positive or does not divide the projection widths,
    the key and value projections differ in width, [kv_heads] does not divide
    [heads], the cache does not have shape [[| _; kv_heads; head_dim |]], or as
    {!Cache.attend} does: so if the index lacks the cache's store or has a
    {!Cache_index.window}, or a lane's width passes the store's context. *)

(** {1:pieces The pieces of a layer}

    {!apply} and {!cached} are compositions of three functions with
    {!Rope.apply} and {!Cache.attend}. A model whose attention differs (sinks,
    another score scale, a normalisation of queries and keys, its own cache
    record) composes them itself. This is {!cached}:

    {[
    let cached ~head_dim ~rope p cache index x =
      let pos = Cache_index.positions index in
      let q = Rope.apply rope ~pos (Attention.split ~head_dim p.q x) in
      let k = Rope.apply rope ~pos (Attention.split ~head_dim p.k x) in
      let v = Attention.split ~head_dim p.v x in
      let y, cache = Attention.Cache.attend cache index q k v in
      (Attention.merge p.out y, cache)
    ]}

    Between the pieces a tensor has shape [[| batch; heads; seq; head_dim |]],
    which is what {!Rope.apply} takes. *)

val split :
  head_dim:int ->
  ((float, 'b, 'd) Nx.t, 'd) Linear.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [split ~head_dim l x] projects [x], of shape [[| batch; seq; embed |]],
    through [l] and splits the result into heads: shape
    [[| batch; heads; seq; head_dim |]], where [heads] is [l]'s output width
    divided by [head_dim]. A query projection and a key-value projection of
    different widths give different head counts, which {!attend} pairs.

    Raises [Invalid_argument] if [x] does not have three axes or [head_dim] is
    not positive or does not divide [l]'s output width. *)

val attend :
  ?mask:('d Nx.pair -> 'd Nx.bool_t) ->
  ?lengths:'d Nx.int64_t ->
  ?scale:float ->
  ?bias:(float, 'c, 'd) Nx.t ->
  ?sinks:(float, 'b, 'd) Nx.t ->
  ?dropout:float ->
  ?key:'d Nx.Rng.key ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.kv ->
  (float, 'b, 'd) Nx.t
(** [attend q kv] is grouped-query attention of [q], of shape
    [[| batch; heads; n; d |]], over the keys and values [kv]: [Dense] ones of
    shape [[| rows; kv_heads; m; d |]] and [[| rows; kv_heads; m; dv |]], or
    [Paged] pools of shape [[| pages; kv_heads; page; d |]] and
    [[| pages; kv_heads; page; dv |]] read through a table of shape
    [[| batch; max_pages |]], where [m] is [max_pages * page]. The result has
    shape [[| batch; heads; n; dv |]]. [kv_heads] divides [heads], and
    key-value head [h] serves query heads [h * groups] to
    [h * groups + groups - 1], where [groups] is [heads / kv_heads]. Likewise
    a dense row serves the queries of some lanes, by [rows]:

    - [batch]: row [b] serves lane [b].
    - A positive divisor of [batch]: row [r] serves lanes [r * lanes] to
      [r * lanes + lanes - 1], where [lanes] is [batch / rows]. The beams or
      samples of one input share its keys, and each lane's result is the one
      it has over a copy of its row. No key is repeated: a row's lanes attend
      as one lane holding all their queries, so each key is read once for all
      of them, and neither [mask], [lengths], [bias] nor a positive [dropout]
      may be given.
    - [batch * n]: row [b * n + i] serves query [i] of lane [b] alone, as a
      token that reads its own columns ({!Cache_index.select}). Each query's
      result is the one it has as a lane of one query over its row, with
      [mask], [bias], [dropout] and [lengths] read at its own pairs and
      lane. [mask] is applied once, before the attention, to arrays of the
      coordinates it has over [batch] rows: [q] of shape [[| n; 1 |]], [k]
      of [[| 1; m |]], and [len] of [[| batch; 1; 1; 1 |]], each lane's
      length within \[[0];[m]\], or [m] without [lengths]. A mask of
      elementwise functions and implicit broadcasts, as {!Nx.val-attention}
      takes, gives each pair its value; another operation is not refused
      here, and an explicit broadcast of a coordinate may raise.

    With:

    - [mask], the mask of {!Nx.val-attention} over [[| batch; heads; n; m |]],
      such as {!Nx.causal} or {!Cache_index.visible}. A boolean array [b] of
      shape [[| n; m |]] is [fun _ -> b]; one of [[| batch; n; m |]], such
      as {!Cache_index.mask}, takes a heads axis,
      [fun _ -> Nx.reshape [| batch; 1; n; m |] b], since a mask's arrays
      align on the right.
    - [lengths], of shape [[| batch |]]: each lane's number of keys, as
      {!apply} takes it. A query sees no key at or past its lane's length,
      and no value there is read.
    - [scale], as for {!scaled_dot_product_attention}.
    - [bias], added to the scaled scores in the accumulator, whatever its
      dtype, broadcast to the weights' shape [[| batch; heads; n; m |]], such
      as a per-key bias of shape [[| batch; 1; 1; m |]].
    - [sinks], of shape [[| heads |]]: one attention-sink logit per query head,
      as for {!scaled_dot_product_attention}.
    - [dropout], a rate in \[[0];[1]): each row's result is
      [Σ_j z_j w_j v_j / (1 - dropout)], [w] the row's weights, sinks counted in
      their normalisation, and [z] {!Dropout.mask}[ ~rate:dropout ?key] of the
      weights' shape. [key]'s batch aligns with the weights on the right, so
      keys of batch shape [[| batch; 1; n; m |]] give each query-key pair a key,
      whose draws its heads take in order. It computes {!Nx.val-attention} once,
      keeping the pairs [z] keeps ([keep]), and scales its result by
      [1 / (1 - dropout)]: it makes the mask but no array of weights, and the
      result rounds to [q]'s dtype twice.

    It is {!Nx.val-attention} of [q] over [kv], with sinks as
    {!scaled_dot_product_attention} adds them, and shares that function's
    dtypes, precision and totality.

    Raises [Invalid_argument] if [q]'s dtype is a float8 or float4 format, a
    shape is not as above, [rows] is neither [batch], a positive divisor of
    it nor [batch * n], [rows] is a divisor other than [batch] and [mask],
    [lengths], [bias] or a positive [dropout] is given, [kv_heads] does not divide [heads], [d] is [0] without
    [scale], [lengths] does not have shape [[| batch |]], [mask]'s results
    or captures or [bias] do not broadcast to [[| batch; heads; n; m |]],
    [dropout] is outside \[[0];[1]), or [key]'s batch shape does not
    broadcast to [[| batch; heads; n; m |]]. *)

val merge :
  ?sum:bool ->
  ((float, 'b, 'd) Nx.t, 'd) Linear.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [merge l y] concatenates the heads of [y], of shape
    [[| batch; heads; seq; d |]], and projects them through [l], with [sum]
    as {!Linear.apply} takes it: shape [[| batch; seq; embed |]]. It undoes
    {!split}.

    Raises [Invalid_argument] if [y] does not have four axes or [heads * d] is
    not [l]'s input width. *)

(** {1:core The attention core} *)

val scaled_dot_product_attention :
  ?mask:('d Nx.pair -> 'd Nx.bool_t) ->
  ?lengths:'d Nx.int64_t ->
  ?scale:float ->
  ?sinks:(float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [scaled_dot_product_attention q k v] is [softmax (q @ kᵀ * scale) @ v]: each
    of the [n] query rows takes a weighted average of the [m] value rows,
    weighted by the softmax of its scaled dot products with the key rows.
    [scale] defaults to [1 / sqrt d]; a model whose scores have another
    temperature passes its own (see {!Rope.yarn}).

    [q] has shape [[| ...; n; d |]], [k] shape [[| ...; m; d |]] and [v] shape
    [[| ...; m; dv |]]; the result has shape [[| ...; n; dv |]]. Leading axes
    are batch axes and broadcast, so stacked attention heads are just a batch
    axis. It is {!Nx.val-attention} over the broadcast batch axes, the last of
    them its heads: the result's precision, its error bound and what a value
    at a hidden key does are that function's. Differentiable through Rune.

    [q], [k] and [v] are float16, bfloat16, float32 or float64; cast a
    narrower float first. The scores, their softmax and the sinks compute in
    {!Nx.val-attention}'s accumulator, float64 for float64 inputs and float32
    otherwise, and the result rounds to [q]'s dtype: once, and with [sinks]
    once more.

    [mask], when given, says which keys each query sees, as
    {!Nx.val-attention}'s [mask]: Nx code over the coordinates of one
    query-key pair, whose results and captured arrays broadcast to
    [[| ...; n; m |]]. A boolean array [b] of that shape is the mask
    [fun _ -> b]; a mask computed from the coordinates, such as {!Nx.causal},
    stores no array of that shape. Weights are exactly [0] at hidden keys.
    The function is total: a query row whose mask hides every key has zero
    weights, so its output is zero, and its gradients are zero.

    [lengths], when given, is the number of keys each row sees, as
    {!Nx.val-attention}'s [lengths]: a row sees no key at or past its length,
    and no value there is read. It has the shape of the batch axes without
    their last, one length for all the heads of a batch index, and is 0-d for
    fewer than two batch axes. {!apply} states what it means for padding.

    [sinks], when given, are attention sinks (Xiao et al., 2023, as gpt-oss uses
    them): learned logits that take part of a query's weight and carry no value.
    [sinks] must broadcast to [[| ...; n |]], the scores without their last
    axis, so each query row has one: for [q] of shape
    [[| batch; heads; n; d |]], one sink per head is a tensor of shape
    [[| heads; 1 |]]. A query's sink joins its softmax as one more key whose
    value is zero: the scores and the sink are normalised together, the sink is
    a raw logit that [scale] does not multiply, and it has no column in the
    weights, which then sum to less than [1]. So the result is the attention
    without sinks times [sigmoid (lse - sink)], [lse] the row's log-sum-exp of
    its visible scores, multiplied in the accumulator. A query whose mask hides
    every key puts all its weight on its sink: its output and its gradients are
    zero. Differentiable through Rune in [sinks].

    Raises [Invalid_argument] if [q]'s dtype is a float8 or float4 format,
    [q], [k] or [v] has fewer than 2 axes, [q] and [k] differ in their last
    axis, [k] and [v] differ in their second-to-last axis, the batch axes
    do not broadcast, [d] is [0] without [scale], [sinks] does not broadcast to
    the scores without their last axis, [lengths] does not have the shape of
    the batch axes without their last, or [mask]'s results or captures do not
    broadcast to [[| ...; n; m |]]. *)

(** {1:structure Structure} *)

val walk : ('a, 'b, 'd, 'e) Nx.Ptree.Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
(** [walk c p] walks the projections [q], [k], [v] then [out], each by
    {!Linear.walk}, at those paths: the layer's {!Nx.Ptree.S} instance. Leaf
    paths are ["q.w"], ["q.b"], ..., ["out.b"].
    [Nx.Ptree.cast (module Attention) dtype p] converts the layer's precision.
*)
