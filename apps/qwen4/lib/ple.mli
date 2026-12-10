(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's n-gram layer, which adds features of the n-grams that end at each
    token to its residual streams.

    The layer reads a token's n-gram rows ({!Ngram.rows}), [ple_dim] values, and
    its streams, [[| batch; seq; streams * dim |]] ({!Config.t}). [key] projects
    the rows to one key a stream, and [value] to one value of [dim] features.
    Each key and each stream is divided by its root mean square and scaled by
    its row of [norm_key] and [norm_query]. A stream's gate is
    [g = (key · stream) / sqrt dim], taken to [sign g * sqrt (max |g| 1e-6)],
    and its {e gated value} is [sigmoid g * value]. The gated values, normalised
    so by [norm_conv], go through a causal depthwise convolution of [ple_conv]
    taps [ngram] tokens apart, then SiLU. The layer's output for a stream is its
    gated value plus the convolution's output; the model adds it to the stream.

    {b Precision.} The norms compute in float32 and round to the model's dtype;
    everything else computes at the model's dtype.

    {b Positions.} A token's position is the cache index's
    ({!Kaun.Cache_index.positions}). A token at position [0] starts its
    sequence: the convolution reads nothing before it. A token at a negative
    position is padding: it changes neither the state nor another token's
    output. The {e state} is each sequence's last [(ple_conv - 1) * ngram]
    normalised gated values ({!Kaun.Cache_index.recent}), so a lane's tokens
    must follow its padding at consecutive positions. *)

type ('a, 'd) t = {
  key : ('a, 'd) Kaun.Linear.t;  (** [ple_dim] to [streams * dim]. *)
  value : ('a, 'd) Kaun.Linear.t;  (** [ple_dim] to [dim]. *)
  norm_key : 'd Nx.float32_t;  (** [[| streams; dim |]]: each key's scale. *)
  norm_query : 'd Nx.float32_t;  (** [[| streams; dim |]]: each stream's. *)
  norm_conv : 'd Nx.float32_t;  (** [[| streams; dim |]]: each gated value's. *)
  conv : ('a, 'd) Kaun.Conv.t;
      (** The filters, [[| streams * dim; ple_conv; 1 |]], without bias. *)
}
[@@deriving ptree]
(** The type for the layer's parameters over payload ['a]. The norms are fixed
    arrays, at float32 whatever ['a]. *)

val state :
  Config.t ->
  (float, 'b) Nx.dtype ->
  ('r, 'd) Kaun.Cache_index.room ->
  ((float, 'b, 'd) Nx.t, [ `Sequence ]) Kaun.Cache_index.pool
(** [state cfg dt room] is a state of zeros of [dt] made through [room],
    [[| slots; (ple_conv - 1) * ngram; streams * dim |]]. *)

val apply :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, [ `Sequence ]) Kaun.Cache_index.pool ->
  'd Kaun.Cache_index.t ->
  rows:(float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
  * ((float, 'b, 'd) Nx.t, [ `Sequence ]) Kaun.Cache_index.pool
(** [apply cfg p st index ~rows x] is [(y, st')]: the layer's output for the
    tokens of streams [x], [[| batch; seq; streams * dim |]], and n-gram rows
    [rows], [[| batch; seq; ple_dim |]], which [index] places, read through
    [st], of [x]'s shape; and the state after them.

    Raises [Invalid_argument] as {!Kaun.Cache_index.recent} does. *)
