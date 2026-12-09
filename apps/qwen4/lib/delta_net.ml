(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  qkvz : ('a, 'd) Kaun.Linear.t;
  ba : ('a, 'd) Kaun.Linear.t;
  conv : ('a, 'd) Kaun.Conv.t;
  decay : 'd Nx.float32_t;
  dt_bias : 'd Nx.float32_t;
  norm : 'a;
  out : ('a, 'd) Kaun.Linear.t;
}
[@@deriving ptree]

type ('a, 'd) state = {
  s : ('d Nx.float32_t, [ `Sequence ]) Kaun.Cache_index.pool;
  tail : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
}
[@@deriving ptree]

open Kaun

(* The L2 norm's [eps] (transformers' l2norm, after the FLA library's). *)
let l2_eps = 1e-6

let channels (cfg : Config.t) =
  (2 * cfg.k_heads * cfg.k_dim) + (cfg.v_heads * cfg.v_dim)

let state (cfg : Config.t) dt room =
  let per = cfg.v_heads / cfg.k_heads in
  let pool dt entry = Cache_index.pool room dt Cache_index.Sequence entry in
  {
    s = pool Nx.float32 [| per; cfg.k_heads; cfg.k_dim; cfg.v_dim |];
    tail = pool dt [| cfg.conv - 1; channels cfg |];
  }

(* [x] over its L2 norm along the last axis. *)
let l2 x =
  let norm2 = Nx.sum ~axes:[ -1 ] ~keepdims:true (Nx.square x) in
  Nx.mul x (Nx.rsqrt (Nx.add_s norm2 l2_eps))

let apply (cfg : Config.t) p st index x =
  let b = Nx.dim 0 x and s = Nx.dim 1 x and dt = Nx.dtype x in
  let kh = cfg.k_heads and vh = cfg.v_heads and dk = cfg.k_dim in
  let dv = cfg.v_dim and keys = cfg.k_heads * cfg.k_dim in
  let per = vh / kh and channels = channels cfg in
  let f32 = Nx.cast Nx.float32 in
  let cut t lo hi = Nx.slice [ A; A; R (lo, hi) ] t in
  let qkvz = Linear.apply p.qkvz x in
  let seen, tail = Cache_index.recent index st.tail (cut qkvz 0 channels) in
  let c = Fn.silu (Conv.apply ~groups:channels p.conv seen) in
  (* Queries and keys as [[| b; 1; kh; s; dk |]], which the rule broadcasts over
     the [per] value heads of each key head; values, decays and betas with those
     heads on axis 1, value head [r * kh + h] at [r; h]. *)
  let qk = l2 (Nx.reshape [| b; s; 2 * kh; dk |] (f32 (cut c 0 (2 * keys)))) in
  let by_key t = Nx.unsqueeze ~axes:[ 1 ] (Nx.swapaxes 1 2 t) in
  let q = by_key (Nx.mul_s (cut qk 0 kh) (1. /. sqrt (float dk)))
  and k = by_key (cut qk kh (2 * kh)) in
  let by_value t =
    let rest = Array.sub (Nx.shape t) 3 (Nx.ndim t - 3) in
    Nx.reshape (Array.append [| b; per; kh; s |] rest) (Nx.swapaxes 1 2 t)
  in
  let v =
    by_value (Nx.reshape [| b; s; vh; dv |] (f32 (cut c (2 * keys) channels)))
  in
  let ba = Linear.apply p.ba x in
  let g =
    Nx.mul p.decay (Nx.softplus (Nx.add (f32 (cut ba vh (2 * vh))) p.dt_bias))
  in
  let beta = f32 (Nx.sigmoid (cut ba 0 vh)) in
  let pos = Nx.reshape [| b; 1; 1; s |] (Cache_index.positions index) in
  let o, s' =
    Delta_rule.apply ~pos ~g:(by_value g) ~beta:(by_value beta) q k v
      (Cache_index.read index st.s)
  in
  (* Back to [[| b; s; vh; dv |]]: [r; h] becomes value head [r * kh + h]. *)
  let o = Nx.swapaxes 1 2 (Nx.reshape [| b; vh; s; dv |] o) in
  let z =
    Nx.reshape [| b; s; vh; dv |] (cut qkvz channels (channels + (vh * dv)))
  in
  (* Normalised in float32, rounded and scaled at [dt], gated in float32. *)
  let normed = Nx.rms_norm ~eps:cfg.eps (f32 (Nx.cast dt o)) in
  let scaled = f32 (Nx.mul p.norm (Nx.cast dt normed)) in
  let y = Nx.cast dt (Nx.mul scaled (Nx.sigmoid (f32 z))) in
  ( Linear.apply p.out (Nx.reshape [| b; s; vh * dv |] y),
    { s = Cache_index.write index st.s s'; tail } )
