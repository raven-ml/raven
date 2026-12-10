(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  key : ('a, 'd) Kaun.Linear.t;
  value : ('a, 'd) Kaun.Linear.t;
  norm_key : 'd Nx.float32_t;
  norm_query : 'd Nx.float32_t;
  norm_conv : 'd Nx.float32_t;
  conv : ('a, 'd) Kaun.Conv.t;
}
[@@deriving ptree]

open Kaun

(* The least magnitude of a gate under its square root. *)
let gate_floor = 1e-6

let state (cfg : Config.t) dt room =
  Cache_index.pool room dt Cache_index.Sequence
    [| (cfg.ple_conv - 1) * cfg.ngram; cfg.streams * cfg.dim |]

let apply (cfg : Config.t) p st index ~rows x =
  let b = Nx.dim 0 x and s = Nx.dim 1 x and dt = Nx.dtype x in
  let wide = cfg.streams * cfg.dim in
  (* [t] by stream, [[| b; s; streams; dim |]], normalised in float32, scaled
     and rounded to [dt]. *)
  let norm scale t =
    let t = Nx.reshape [| b; s; cfg.streams; cfg.dim |] t in
    Nx.cast dt (Nx.rms_norm ~eps:cfg.eps ~scale (Nx.cast Nx.float32 t))
  in
  let key = norm p.norm_key (Linear.apply p.key rows) in
  let g =
    Nx.div_s
      (Nx.sum ~axes:[ -1 ] ~keepdims:true (Nx.mul key (norm p.norm_query x)))
      (sqrt (float cfg.dim))
  in
  let g = Nx.mul (Nx.sqrt (Nx.maximum_s (Nx.abs g) gate_floor)) (Nx.sign g) in
  let gated =
    Nx.mul (Nx.sigmoid g) (Nx.unsqueeze ~axes:[ 2 ] (Linear.apply p.value rows))
  in
  let flat t = Nx.reshape [| b; s; wide |] t in
  let seen, st = Cache_index.recent index st (flat (norm p.norm_conv gated)) in
  let conv =
    Fn.silu (Conv.apply ~dilation:[| cfg.ngram |] ~groups:wide p.conv seen)
  in
  (Nx.add (flat gated) conv, st)
