(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) mixer =
  | Delta of ('a, 'd) Delta_net.t
  | Sparse of ('a, 'd) Sparse_attention.t
[@@deriving ptree]

type ('a, 'd) layer = {
  mix_in : ('a, 'd) Residual.t;
  mixer : ('a, 'd) mixer;
  mix_ffn : ('a, 'd) Residual.t;
  experts : ('a, 'd) Experts.t;
}
[@@deriving ptree]

type ('a, 'd) t = {
  embed : ('a, 'd) Kaun.Embedding.t;
  ple : ('a, 'd) Ple.t;
  layers : ('a, 'd) layer list;
  mix_out : ('a, 'd) Residual.t;
  head : ('a, 'd) Kaun.Linear.t;
  ngram : Ngram.t; [@ptree.skip]
}
[@@deriving ptree]

module Layer = struct
  type nonrec ('a, 'd) t = ('a, 'd) layer

  let walk = walk_layer
end

module State = struct
  type ('a, 'd) layer =
    | Delta of ('a, 'd) Delta_net.state
    | Sparse of ('a, 'd) Sparse_attention.state
  [@@deriving ptree]

  module Layer = struct
    type nonrec ('a, 'd) t = ('a, 'd) layer

    let walk = walk_layer
  end
end

(* The embedding repeated [streams] times along the last axis. *)
let streams (cfg : Config.t) p ids =
  let e = Kaun.Embedding.apply p.embed ids in
  let b = Nx.dim 0 e and s = Nx.dim 1 e in
  Nx.reshape
    [| b; s; cfg.streams * cfg.dim |]
    (Nx.broadcast_to
       [| b; s; cfg.streams; cfg.dim |]
       (Nx.unsqueeze ~axes:[ 2 ] e))

let layer cfg ~rope ~select p st index x =
  let input, inject = Residual.mix cfg p.mix_in x in
  let y, st =
    match (p.mixer, st) with
    | Delta d, State.Delta st ->
        let y, st = Delta_net.apply cfg d st index input in
        (y, State.Delta st)
    | Sparse a, State.Sparse st ->
        let y, st = Sparse_attention.apply cfg ~rope ~select a st index input in
        (y, State.Sparse st)
    | Delta _, State.Sparse _ | Sparse _, State.Delta _ ->
        invalid_arg "Qwen4.layer: the layer and its state differ in kind"
  in
  let x = Residual.add x ~inject y in
  let input, inject = Residual.mix cfg p.mix_ffn x in
  (Residual.add x ~inject (Experts.apply cfg p.experts input), st)

let logits cfg p x = Kaun.Linear.apply p.head (Residual.input cfg p.mix_out x)
