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
    indexer selects, as {!Config.kinds} says. Before layer [ple_layer], the
    n-gram layer ({!Ple}) adds to the streams features of the n-grams that end
    at each token, read from rows of a table on the host ({!Ngram}).

    A mixer and the n-gram layer keep a {e state} for each sequence between
    calls, so the model takes a sequence's tokens in one call or in several, in
    order, under a cache index ({!Kaun.Cache_index}) that places each call's
    tokens.

    This version computes Gated DeltaNet layers and the n-gram layer. *)

(** {1:params Parameters} *)

(** The type for a layer's mixer over payload ['a]. *)
type ('a, 'd) mixer = Delta of ('a, 'd) Delta_net.t [@@deriving ptree]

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
  type ('a, 'd) layer = Delta of ('a, 'd) Delta_net.state [@@deriving ptree]

  module Layer : Nx.Ptree.S with type ('a, 'd) t = ('a, 'd) layer
  (** A layer's state's structure. *)
end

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
  ((float, 'b, 'd) Nx.t, 'd) layer ->
  ((float, 'b, 'd) Nx.t, 'd) State.layer ->
  'd Kaun.Cache_index.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * ((float, 'b, 'd) Nx.t, 'd) State.layer
(** [layer cfg p st index x] is [(x', st')]: the streams [x] after the layer
    [p], for the tokens [index] places, read through the state [st], and the
    state after them. *)
