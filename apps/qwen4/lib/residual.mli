(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The gated residual around each of Qwen4's blocks.

    A token carries [streams] copies of the residual stream side by side in its
    last axis, [[| batch; seq; streams * dim |]] ({!Config.t}). A gated residual
    reads them into a block's input and adds the block's output back to each
    copy, with a weight of the copy's own.

    {!mix} normalises each copy, of [dim] features, by its root mean square and
    scales it by [norm]'s row for that copy. [down] projects the normalised
    copies, together, to [rank] values and [streams] logits. The [rank] values,
    divided by [streams] and through SiLU, go [up] to one gate a feature of each
    copy, through a sigmoid. The block's input is the mean over the copies of
    gate times normalised copy. Logit [i], divided by [streams], gives copy [i]
    the {e injection weight} [2 sigmoid l]. {!add} adds the block's output,
    times its weight, to each copy. The copies are carried unnormalised from
    block to block. After the last block a gated residual without injection,
    whose [down] gives the [rank] values alone, reads the copies into the
    model's output ({!input}).

    Each acts on each token alone. *)

type ('a, 'd) t = {
  norm : 'd Nx.float32_t;  (** [[| streams; dim |]]: each copy's scale. *)
  down : ('a, 'd) Kaun.Linear.t;
      (** [streams * dim] to [rank + streams]: the gates' [rank] values, then
          the injection logits; or to [rank] alone without injection. *)
  up : ('a, 'd) Kaun.Linear.t;  (** [rank] to [streams * dim]. *)
}
[@@deriving ptree]
(** The type for a gated residual's parameters over payload ['a]. [norm] is a
    fixed array, at float32 whatever ['a]. *)

val mix :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t * (float, 'b, 'd) Nx.t
(** [mix cfg p x] is [(input, inject)] for the streams [x],
    [[| batch; seq; streams * dim |]]: the block's input,
    [[| batch; seq; dim |]], and each copy's injection weight,
    [[| batch; seq; streams |]]. The copies are normalised and scaled in
    float32, then rounded to [x]'s dtype. *)

val input :
  Config.t ->
  ((float, 'b, 'd) Nx.t, 'd) t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [input cfg p x] is {!mix}'s [input] alone, for [p] with or without
    injection. *)

val add :
  (float, 'b, 'd) Nx.t ->
  inject:(float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [add x ~inject y] is the streams [x] with the block's output [y],
    [[| batch; seq; dim |]], added to copy [i] times [inject]'s weight [i]. *)
