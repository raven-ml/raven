(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's attention, over the tokens an indexer selects.

    A layer reads its tokens, [[| batch; seq; dim |]], and attends each over
    earlier tokens of its sequence, whose keys and values it keeps between calls
    (sizes from {!Config.t}).

    [attention.q] projects each token to [heads] heads of [2 * head_dim]
    features: a query, then a gate. [attention.k] and [attention.v] project it
    to [kv_heads] keys and values, each serving [heads / kv_heads] query heads.
    Each query and key head is divided by its root mean square and scaled by
    [q_norm] or [k_norm], then its first [rotary] features are turned by the
    rotary schedule at the token's position ({!Kaun.Rope.apply}, pairs [i] and
    [i + rotary / 2]); the rest pass unchanged. A query head attends over the
    keys it reads with scores scaled by [1 / sqrt head_dim], its output is
    multiplied by the sigmoid of its gate, and [attention.out] projects the
    heads back to [dim].

    {b The indexer.} The tokens of a sequence fall into {e groups} of [group]
    consecutive positions, [group * j] to [group * j + group - 1]; a group is
    {e closed} for a token at or past its last position. [ix] projects each
    token to [ix_heads] indexer queries and one indexer key, [ix_dim] features
    each. A closed group's key is the mean of its tokens' indexer keys, divided
    by its root mean square, scaled by [ix_k_norm] and turned at the group's
    first position; an indexer query is divided by its root mean square, scaled
    by [ix_q_norm] and turned at its token's position. A token scores each
    closed group by the sum over its indexer queries of [max 0 (q · key)],
    divided by [sqrt ix_dim], and reads the tokens of the [budget / group]
    groups of greatest score, the lowest group first among equal scores, and the
    tokens of its own group up to itself. A token that sees no more closed
    groups than that reads every token up to itself.

    {b Precision.} The norms compute in float32 and round to the model's dtype,
    and the rotations and gates compute at it. An indexer key's group mean is
    computed in float32 and rounded to the model's dtype, and the scores and
    their choice are computed in float32. The attention computes its scores and
    their softmax in float32 and rounds its output to the model's dtype
    ({!Kaun.Attention.Cache.attend}).

    {b Positions.} A token's position is the cache index's
    ({!Kaun.Cache_index.positions}). A token at a negative position is padding:
    it changes neither the state nor another token's output. The {e state} holds
    each position's key and value ({!Kaun.Attention.Cache}), each closed group's
    key in a pool in blocks of [group] positions, and each sequence's last
    [group - 1] indexer keys ({!Kaun.Cache_index.recent}), so a lane's tokens
    must follow its padding at consecutive positions. Where the state's context
    holds no more closed groups than [budget / group], no token ever chooses and
    the indexer does not run. *)

type ('a, 'd) t = {
  attention : ('a, 'd) Kaun.Attention.t;
      (** The projections [q], [dim] to [heads * 2 * head_dim]; [k] and [v],
          [dim] to [kv_heads * head_dim]; [out], [heads * head_dim] to [dim].
          Without biases. *)
  q_norm : 'd Nx.float32_t;  (** [[| head_dim |]]. *)
  k_norm : 'd Nx.float32_t;  (** [[| head_dim |]]. *)
  ix : ('a, 'd) Kaun.Linear.t;
      (** [dim] to the indexer's queries, then its key:
          [(ix_heads + 1) * ix_dim]. *)
  ix_q_norm : 'd Nx.float32_t;  (** [[| ix_dim |]]. *)
  ix_k_norm : 'd Nx.float32_t;  (** [[| ix_dim |]]. *)
}
[@@deriving ptree]
(** The type for a layer's parameters over payload ['a]. The norms are fixed
    arrays, at float32 whatever ['a]. *)

type ('a, 'd) state = {
  kv : ('a, 'd) Kaun.Attention.Cache.t;
      (** Each position's key and value, [[| slots; kv_heads; head_dim |]]. *)
  groups : ('a, [ `Positions ]) Kaun.Cache_index.pool;
      (** Each closed group's key, [[| slots; ix_dim |]], a block of [group]
          positions an entry. *)
  tail : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
      (** Each sequence's last [group - 1] indexer keys,
          [[| slots; group - 1; ix_dim |]]. *)
}
[@@deriving ptree]
(** The type for a layer's state over payload ['a]. *)

val state :
  Config.t ->
  context:int ->
  (float, 'b) Nx.dtype ->
  ('r, 'd) Kaun.Cache_index.room ->
  ((float, 'b, 'd) Nx.t, 'd) state
(** [state cfg ~context dt room] is a state of zeros of [dt] made through
    [room], whose stores hold positions below [context].

    Raises what {!Kaun.Cache_index.pool} raises. *)

val selects : Config.t -> Nx.host Kaun.Cache_index.t -> bool
(** [selects cfg index] is whether a token [index] places sees more closed
    groups than the indexer keeps, [budget / group]: whether {!apply} must
    choose. It reads [index]'s positions. *)

val apply :
  Config.t ->
  rope:'d Kaun.Rope.t ->
  select:bool ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) state ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) state
(** [apply cfg ~rope ~select p st index x] is [(y, st')]: the layer's output for
    the tokens [x], [[| batch; seq; dim |]], which [index] places, read through
    [st], and the state after them. [rope] turns [rotary] features
    ({!Kaun.Rope.make} [~head_dim:rotary]), over a context past every position
    of the call.

    With [select] each token reads the tokens the indexer chooses; without it,
    every token up to itself, which is what the indexer gives a token that sees
    no more closed groups than it keeps. {!selects} says which a call needs. A
    call without [select] in which a token sees more raises [Invalid_argument]
    at a wait ({!Nx.check}).

    Raises [Invalid_argument] with [select] where the state's context holds no
    more closed groups than the indexer keeps; as {!Kaun.Attention.Cache.attend}
    does; and as {!Kaun.Cache_index.recent} does, on an index whose lanes are
    not each one run of consecutive positions. *)

(**/**)

val chosen :
  Config.t ->
  rope:'d Kaun.Rope.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) state ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  'd Nx.float32_t * 'd Nx.int64_t
(** [chosen cfg ~rope p st index x] is what [apply ~select:true] computes of the
    indexer for the tests: each token's score of each column of the group pool,
    [[| batch; seq; columns |]], [neg_infinity] where the column is not a group
    the token sees closed; and the positions each token reads,
    [[| batch; seq; k * group + group - 1 |]], [-1] for none, [k] the groups the
    indexer keeps or the columns if fewer, which may include positions past the
    token's own that it does not read. *)

val magnitudes :
  Config.t ->
  rope:'d Kaun.Rope.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) state ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  'd Nx.float32_t
(** [magnitudes cfg ~rope p st index x] is, for each score {!chosen} gives, the
    sum over the indexer's queries [q] and the column's key [k] of
    [|q_j * k_j|], divided by [sqrt ix_dim], [[| batch; seq; columns |]]: what
    bounds how far another order of addition moves the score. *)
