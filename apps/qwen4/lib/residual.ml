(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  norm : 'd Nx.float32_t;
  down : ('a, 'd) Kaun.Linear.t;
  up : ('a, 'd) Kaun.Linear.t;
}
[@@deriving ptree]

open Kaun

(* The copies normalised, [[| batch; seq; streams; dim |]], and [down]'s
   outputs. *)
let normed (cfg : Config.t) p x =
  let b = Nx.dim 0 x and s = Nx.dim 1 x in
  let copies = Nx.reshape [| b; s; cfg.streams; cfg.dim |] x in
  let n =
    Nx.cast (Nx.dtype x)
      (Nx.rms_norm ~eps:cfg.eps ~scale:p.norm (Nx.cast Nx.float32 copies))
  in
  (n, Linear.apply p.down (Nx.reshape [| b; s; cfg.streams * cfg.dim |] n))

let mix (cfg : Config.t) p x =
  let n, d = normed cfg p x in
  let share t = Nx.div_s t (float cfg.streams) in
  let low = Nx.slice [ A; A; R (0, cfg.rank) ] d
  and logits = Nx.slice [ A; A; R (cfg.rank, cfg.rank + cfg.streams) ] d in
  let gates = Nx.sigmoid (Linear.apply p.up (Fn.silu (share low))) in
  let input = Nx.mean ~axes:[ 2 ] (Nx.mul (Nx.reshape (Nx.shape n) gates) n) in
  (input, Nx.mul_s (Nx.sigmoid (share logits)) 2.)

let add x ~inject y =
  let injected =
    Nx.mul (Nx.unsqueeze ~axes:[ 2 ] y) (Nx.unsqueeze ~axes:[ 3 ] inject)
  in
  Nx.add x (Nx.reshape (Nx.shape x) injected)
