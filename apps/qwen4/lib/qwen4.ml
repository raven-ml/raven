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

  type ('a, 'd) t = {
    ple : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
    layers : ('a, 'd) layer list;
  }
  [@@deriving ptree]

  module Layer = struct
    type nonrec ('a, 'd) t = ('a, 'd) layer

    let walk = walk_layer
  end

  module Ple = struct
    type ('a, 'd) t = ('a, [ `Sequence ]) Kaun.Cache_index.pool

    let walk = Kaun.Cache_index.walk_pool
  end
end

let state (cfg : Config.t) ~context dt room =
  let layer : Config.kind -> _ State.layer = function
    | Delta -> Delta (Delta_net.state cfg dt room)
    | Sparse -> Sparse (Sparse_attention.state cfg ~context dt room)
  in
  {
    State.ple = Ple.state cfg dt room;
    layers = List.map layer (Array.to_list cfg.kinds);
  }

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

let cached (cfg : Config.t) ~rope ~select p (st : _ State.t) index ~rows ids =
  if List.compare_lengths p.layers st.layers <> 0 then
    invalid_arg "Qwen4.cached: the state holds another number of layers";
  let step (i, x, ple, sts) l s =
    let x, ple =
      if i <> cfg.ple_layer then (x, ple)
      else
        let y, ple = Ple.apply cfg p.ple ple index ~rows x in
        (Nx.add x y, ple)
    in
    let x, s = layer cfg ~rope ~select l s index x in
    (i + 1, x, ple, s :: sts)
  in
  let _, x, ple, sts =
    List.fold_left2 step (0, streams cfg p ids, st.ple, []) p.layers st.layers
  in
  (x, { State.ple; layers = List.rev sts })

let logits cfg p x = Kaun.Linear.apply p.head (Residual.input cfg p.mix_out x)
