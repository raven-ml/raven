(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4-35B-A3B's text model (Qwen, 2026).

    A token starts as [streams] copies of its embedding, side by side,
    [[| batch; seq; streams * dim |]] ({!Config.t}). Each layer is two blocks,
    each read and added back through a gated residual ({!Residual}): a
    {e mixer}, which reads the tokens before each token in its sequence, then a
    mixture of experts ({!Experts}), which reads each token alone. A layer's
    mixer is Gated DeltaNet ({!Delta_net}) or attention over the tokens an
    indexer selects ({!Sparse_attention}), as {!Config.kinds} says. Before layer
    [ple_layer], the n-gram layer ({!Ple}) adds to the streams features of the
    n-grams that end at each token, read from rows of a table on the host
    ({!Ngram}). After the last layer a gated residual without injection reads
    the streams into one vector a token, which [head] projects to the next
    token's logits.

    A mixer and the n-gram layer keep a {e state} for each sequence between
    calls, so the model takes a sequence's tokens in one call or in several, in
    order, under a cache index ({!Kaun.Cache_index}) that places each call's
    tokens. {!cached} runs the model through its state; {!Layer_loop} runs it
    compiled, a layer at a time. *)

(** {1:params Parameters} *)

(** The type for a layer's mixer over payload ['a]. *)
type ('a, 'd) mixer =
  | Delta of ('a, 'd) Delta_net.t
  | Sparse of ('a, 'd) Sparse_attention.t
[@@deriving ptree]

type ('a, 'd) layer = {
  mix_in : ('a, 'd) Residual.t;  (** The gated residual around the mixer. *)
  mixer : ('a, 'd) mixer;
  mix_ffn : ('a, 'd) Residual.t;  (** The one around the experts. *)
  experts : ('a, 'd) Experts.t;
}
[@@deriving ptree]
(** The type for a layer's parameters over payload ['a]. *)

type ('a, 'd) t = {
  embed : ('a, 'd) Kaun.Embedding.t;  (** [vocab] rows of [dim]. *)
  ple : ('a, 'd) Ple.t;  (** The n-gram layer. *)
  layers : ('a, 'd) layer list;
  mix_out : ('a, 'd) Residual.t;
      (** The gated residual after the last layer, without injection. *)
  head : ('a, 'd) Kaun.Linear.t;  (** [dim] to [vocab], untied. *)
  ngram : Ngram.t; [@ptree.skip]
      (** Its n-gram table, on the host, which no structure walks. *)
}
[@@deriving ptree]
(** The type for the model's parameters over payload ['a]. *)

module Layer : Nx.Ptree.S with type ('a, 'd) t = ('a, 'd) layer
(** A layer's structure. Its mixer reports its constructor as a case, so a
    compiled layer program serves one kind of layer. *)

(** {1:state Decode state} *)

module State : sig
  (** The type for a layer's state over payload ['a], of its mixer's kind. *)
  type ('a, 'd) layer =
    | Delta of ('a, 'd) Delta_net.state
    | Sparse of ('a, 'd) Sparse_attention.state
  [@@deriving ptree]

  type ('a, 'd) t = {
    ple : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
        (** The n-gram layer's ({!Ple.state}). *)
    layers : ('a, 'd) layer list;  (** Each layer's, in order. *)
  }
  [@@deriving ptree]
  (** The type for the model's state over payload ['a]: what it keeps between
      calls on its devices. The n-gram ids' state ({!Ngram.state}) is kept on
      the host, beside it. *)

  module Layer : Nx.Ptree.S with type ('a, 'd) t = ('a, 'd) layer
  (** A layer's state's structure. *)

  module Ple :
    Nx.Ptree.S with type ('a, 'd) t = ('a, [ `Sequence ]) Kaun.Cache_index.pool
  (** The n-gram layer's state's structure. *)
end

val state :
  Config.t ->
  context:int ->
  (float, 'b) Nx.dtype ->
  ('r, 'd) Kaun.Cache_index.room ->
  ((float, 'b, 'd) Nx.t, 'd) State.t
(** [state cfg ~context dt room] is a state of zeros of [dt] made through
    [room], its layers' of the kinds [cfg] says, whose attention stores hold
    positions below [context] ({!Sparse_attention.state}).

    Raises what {!Kaun.Cache_index.pool} raises. *)

(** {1:forward Forward} *)

val streams :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  'd Nx.int64_t ->
  (float, 'b, 'd) Nx.t
(** [streams cfg p ids] is the streams of the tokens [ids], [[| batch; seq |]]:
    [streams] copies of each token's embedding,
    [[| batch; seq; streams * dim |]]. *)

val layer :
  Config.t ->
  rope:'d Kaun.Rope.t ->
  select:bool ->
  ((float, 'b, 'd) Nx.t, 'd) layer ->
  ((float, 'b, 'd) Nx.t, 'd) State.layer ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) State.layer
(** [layer cfg ~rope ~select p st index x] is [(x', st')]: the streams [x] after
    the layer [p], for the tokens [index] places, read through the state [st],
    and the state after them. An attention layer reads [rope] and [select] as
    {!Sparse_attention.apply} does; Gated DeltaNet ignores them.

    Raises [Invalid_argument] if [p] and [st] are of different kinds, and as the
    layer's mixer does. *)

val cached :
  Config.t ->
  rope:'d Kaun.Rope.t ->
  select:bool ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  ((float, 'b, 'd) Nx.t, 'd) State.t ->
  'd Kaun.Cache_index.t ->
  rows:(float, 'b, 'd) Nx.t ->
  'd Nx.int64_t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) State.t
(** [cached cfg ~rope ~select p st index ~rows ids] is [(x, st')]: the streams
    after the last layer of the tokens [ids], [[| batch; seq |]], which [index]
    places, read through [st], and the state after them. [rows] are the tokens'
    n-gram rows ({!Ngram.rows}), [[| batch; seq; ple_dim |]], which the n-gram
    layer adds to the streams before layer [ple_layer]; each layer reads [rope]
    and [select] as {!layer} does. A prompt in one call, a piece of one and a
    step are each a call of [cached].

    Raises [Invalid_argument] if [st] holds other layers than [p], and as
    {!layer} and {!Ple.apply} do. *)

val logits :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [logits cfg p x] is the next token's logits after each token of the streams
    [x], [[| batch; seq; streams * dim |]], after the last layer:
    [[| batch; seq; vocab |]], [head] of [mix_out]'s input ({!Residual.input}).
*)
