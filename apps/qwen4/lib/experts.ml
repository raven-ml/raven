(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  router : ('a, 'd) Kaun.Linear.t;
  gate : 'a;
  up : 'a;
  down : 'a;
  shared_gate : ('a, 'd) Kaun.Linear.t;
  shared_up : ('a, 'd) Kaun.Linear.t;
  shared_down : ('a, 'd) Kaun.Linear.t;
}
[@@deriving ptree]

open Kaun

(* The router's logits in float32, the experts' and the shared expert's gate,
   and the experts each token goes to with their weights. *)
let logits p x = Nx.cast Nx.float32 (Linear.apply p.router x)

let select (cfg : Config.t) logits =
  let top, ids =
    Nx.top_k ~k:cfg.routed (Nx.slice [ A; A; R (0, cfg.experts) ] logits)
  in
  (ids, Nx.softmax top)

let route cfg p x = select cfg (logits p x)

let apply (cfg : Config.t) p x =
  let dt = Nx.dtype x and logits = logits p x in
  let ids, weights = select cfg logits in
  let product w h = Nx.matmul_segments ids h (Nx.swapaxes 1 2 w) in
  let rows = Nx.unsqueeze ~axes:[ -2 ] x in
  let h = Nx.mul (Fn.silu (product p.gate rows)) (product p.up rows) in
  let weights = Nx.unsqueeze ~axes:[ -1 ] (Nx.cast dt weights) in
  let routed = Nx.sum ~axes:[ -2 ] (Nx.mul (product p.down h) weights) in
  let shared =
    Linear.apply p.shared_down
      (Nx.mul
         (Fn.silu (Linear.apply p.shared_gate x))
         (Linear.apply p.shared_up x))
  in
  let gate =
    Nx.sigmoid (Nx.slice [ A; A; R (cfg.experts, cfg.experts + 1) ] logits)
  in
  Nx.add routed (Nx.mul (Nx.cast dt gate) shared)
