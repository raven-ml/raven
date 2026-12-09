(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Gated DeltaNet, Qwen4's recurrent mixer.

    A layer reads its tokens, [[| batch; seq; dim |]], through a {e state} it
    keeps for each sequence between calls, whatever the sequence's length: the
    gated delta rule's matrix for each value head ({!Kaun.Delta_rule}), and its
    convolution's last [conv - 1] inputs (sizes from {!Config.t}).

    [qkvz] projects each token to queries and keys, [k_heads] heads of [k_dim]
    each, values, [v_heads] heads of [v_dim], and a gate [z] for each value
    feature. The queries, keys and values go through a causal depthwise
    convolution of [conv] taps, then SiLU. Each query and key head is divided by
    its L2 norm, [sqrt (Σ q² + 1e-6)], and the queries by [sqrt k_dim]. [ba]
    projects each token to one logit [b] and one input [a] a value head: the
    head writes the share [sigmoid b] of what it reads, and decays its matrix by
    [exp g], [g = decay * softplus (a + dt_bias)], where [decay] is negative.
    The rule's output for each value head is divided by its root mean square,
    scaled by [norm] and multiplied by [sigmoid z], and [out] projects the heads
    back to [dim].

    {b Heads.} Value head [j] reads query and key head [j mod k_heads]: the
    [v_heads / k_heads] value heads of a key head are [k_heads] apart. The state
    holds value head [r * k_heads + h] at index [r; h] of its axes 1 and 2.

    {b Precision.} The rule runs in float32 whatever the model's dtype: the
    convolution's queries, keys and values are cast to float32 before they are
    normalised, the decay is computed in float32 from float32 parameters,
    [beta]'s sigmoid is computed at the model's dtype and cast to float32, and
    the state's matrices are float32. The rule's outputs are rounded to the
    model's dtype, divided by their root mean square in float32, rounded again
    and scaled by [norm] at the model's dtype, then gated in float32 and
    rounded.

    {b Positions.} A token's position is the cache index's
    ({!Kaun.Cache_index.positions}). A token at position [0] starts its
    sequence: it and the tokens after it read nothing of the state. A token at a
    negative position is padding: it changes neither the state nor another
    token's output, and a lane of padding keeps its state bit for bit. The state
    is one entry per sequence ({!Kaun.Cache_index.Sequence}): the rule's
    matrices ({!Kaun.Cache_index.read}, {!Kaun.Cache_index.write}) and the
    convolution's last inputs ({!Kaun.Cache_index.recent}), so a lane's tokens
    must follow its padding at consecutive positions. *)

type ('a, 'd) t = {
  qkvz : ('a, 'd) Kaun.Linear.t;
      (** [dim] to the queries, the keys and the values, then [z]. *)
  ba : ('a, 'd) Kaun.Linear.t;  (** [dim] to [b], then [a]: [v_heads] each. *)
  conv : ('a, 'd) Kaun.Conv.t;
      (** The queries', keys' and values' filters, [[| channels; conv; 1 |]],
          without bias, [channels] being
          [2 * k_heads * k_dim + v_heads * v_dim]. *)
  decay : 'd Nx.float32_t;  (** [[| v_heads |]], negative. *)
  dt_bias : 'd Nx.float32_t;  (** [[| v_heads |]]. *)
  norm : 'a;  (** [[| v_dim |]]. *)
  out : ('a, 'd) Kaun.Linear.t;  (** [v_heads * v_dim] to [dim]. *)
}
[@@deriving ptree]
(** The type for a layer's parameters over payload ['a]. [decay] and [dt_bias]
    are fixed arrays, at float32 whatever ['a]. *)

type ('a, 'd) state = {
  s : ('d Nx.float32_t, [ `Sequence ]) Kaun.Cache_index.pool;
      (** The rule's matrices,
          [[| slots; v_heads / k_heads; k_heads; k_dim; v_dim |]]. *)
  tail : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
      (** The convolution's last [conv - 1] inputs,
          [[| slots; conv - 1; channels |]]. *)
}
[@@deriving ptree]
(** The type for a layer's state over payload ['a]. [s] is at float32 whatever
    ['a]. *)

val state :
  Config.t ->
  (float, 'b) Nx.dtype ->
  ('r, 'd) Kaun.Cache_index.room ->
  ((float, 'b, 'd) Nx.t, 'd) state
(** [state cfg dt room] is a state of zeros made through [room], its [tail] at
    [dt]. *)

val apply :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) state ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) state
(** [apply cfg p st index x] is [(y, st')]: the layer's output for the tokens
    [x], [[| batch; seq; dim |]], which [index] places, read through [st], and
    the state after them.

    Raises [Invalid_argument] as {!Kaun.Cache_index.recent} does, on an index
    whose lanes are not each one run of consecutive positions. *)
