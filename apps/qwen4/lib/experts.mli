(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Qwen4's mixture of experts.

    An {e expert} is a gated feed-forward over a token [x],
    [down (silu (gate x) * up x)], with [hidden] features inside ({!Config.t}).
    A layer holds [experts] of them and a {e shared expert} of the same form, of
    [shared_hidden] features, which every token goes through.

    The {e router} gives each token one logit an expert and one more, the shared
    expert's gate. A token goes to the [routed] experts with the greatest
    logits, the lowest expert first among equal logits, as {!Nx.top_k} orders
    them, and weighs each by the softmax of the logits kept. The block's output
    is the weighted sum of those experts' outputs, plus the shared expert's
    output times the sigmoid of its gate. The logits, the choice and the weights
    are computed in float32 whatever the model's dtype, and the weights are
    rounded to it where they multiply the outputs.

    Every function acts on each token alone. *)

type ('a, 'd) t = {
  router : ('a, 'd) Kaun.Linear.t;
      (** [dim] to [experts + 1]: the experts' logits, then the shared expert's
          gate. *)
  gate : 'a;  (** [[| experts; hidden; dim |]]. *)
  up : 'a;  (** [[| experts; hidden; dim |]]. *)
  down : 'a;  (** [[| experts; dim; hidden |]]. *)
  shared_gate : ('a, 'd) Kaun.Linear.t;
  shared_up : ('a, 'd) Kaun.Linear.t;
  shared_down : ('a, 'd) Kaun.Linear.t;
}
[@@deriving ptree]
(** The type for a layer's experts over payload ['a]. *)

val route :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  'd Nx.int64_t * 'd Nx.float32_t
(** [route cfg p x] is [(ids, weights)] for the tokens [x],
    [[| batch; seq; dim |]]: the experts each token goes to, greatest weight
    first, and their weights, both [[| batch; seq; routed |]]. *)

val apply :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [apply cfg p x] is the block's output for the tokens [x], of [x]'s shape,
    routed as {!route} routes them. Each projection of the routed experts is one
    {!Nx.matmul_segments} over the tokens. *)
