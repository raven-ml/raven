(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, 'd) t = {
  attention : ('a, 'd) Kaun.Attention.t;
  q_norm : 'd Nx.float32_t;
  k_norm : 'd Nx.float32_t;
  ix : ('a, 'd) Kaun.Linear.t;
  ix_q_norm : 'd Nx.float32_t;
  ix_k_norm : 'd Nx.float32_t;
}
[@@deriving ptree]

type ('a, 'd) state = {
  kv : ('a, 'd) Kaun.Attention.Cache.t;
  groups : ('a, [ `Positions ]) Kaun.Cache_index.pool;
  tail : ('a, [ `Sequence ]) Kaun.Cache_index.pool;
}
[@@deriving ptree]

open Kaun

let state (cfg : Config.t) ~context dt room =
  let positions every =
    Cache_index.Positions { reach = None; every; context }
  in
  {
    kv =
      Attention.Cache.make ~kv_heads:cfg.kv_heads ~head_dim:cfg.head_dim room dt
        (positions 1);
    groups = Cache_index.pool room dt (positions cfg.group) [| cfg.ix_dim |];
    tail =
      Cache_index.pool room dt Cache_index.Sequence
        [| cfg.group - 1; cfg.ix_dim |];
  }

(* The groups the indexer keeps a token. A token at position [p] sees [(p + 1) /
   group] closed groups. *)
let kept (cfg : Config.t) = cfg.budget / cfg.group

let selects (cfg : Config.t) index =
  let last = Nx.item [] (Nx.max (Cache_index.positions index)) in
  Int64.(to_int (div (add last 1L) (of_int cfg.group))) > kept cfg

(* Whether the store's context holds more closed groups than the indexer keeps:
   else no token ever chooses. *)
let chooses (cfg : Config.t) st =
  match st.groups.store with
  | Cache_index.Positions { context; _ } -> context / cfg.group > kept cfg

(* [x], [[| …; d |]], divided by its root mean square in float32, scaled by
   [scale] and rounded to its dtype. *)
let norm (cfg : Config.t) scale x =
  Nx.cast (Nx.dtype x) (Nx.rms_norm ~eps:cfg.eps ~scale (Nx.cast Nx.float32 x))

(* The first [rotary] features of each head of [x], [[| b; heads; s; d |]],
   turned at [pos], joined with the rest. *)
let rotate (cfg : Config.t) rope ~pos x =
  let d = Nx.dim 3 x in
  Nx.concatenate ~axis:3
    [
      Rope.apply rope ~pos (Nx.slice [ A; A; A; R (0, cfg.rotary) ] x);
      Nx.slice [ A; A; A; R (cfg.rotary, d) ] x;
    ]

(* The indexer's keys of the call's tokens, written as group keys, and its
   queries. A token's key is the mean of its own indexer key and the [group - 1]
   before it, so a group's closing token holds its group's key, the one
   {!Cache_index.extend} stores in blocks; it is turned at the group's first
   position, [group - 1] before. *)
let indexer (cfg : Config.t) rope p st index x =
  let b = Nx.dim 0 x and s = Nx.dim 1 x and dt = Nx.dtype x in
  let g = cfg.group and d = cfg.ix_dim in
  let pos = Cache_index.positions index in
  let qk = Linear.apply p.ix x in
  let raw =
    Nx.slice [ A; A; R (cfg.ix_heads * d, (cfg.ix_heads + 1) * d) ] qk
  in
  let seen, tail = Cache_index.recent index st.tail raw in
  let window i = Nx.cast Nx.float32 (Nx.slice [ A; R (i, i + s) ] seen) in
  let sum =
    List.fold_left Nx.add (window 0)
      (List.init (g - 1) (fun i -> window (i + 1)))
  in
  let mean = Nx.cast dt (Nx.div_s sum (float g)) in
  let first = Nx.reshape [| b; 1; s; d |] (norm cfg p.ix_k_norm mean) in
  let key = rotate cfg rope ~pos:(Nx.sub_s pos (Int64.of_int (g - 1))) first in
  let keys, sees, groups =
    Cache_index.extend index st.groups (Nx.reshape [| b; s; d |] key)
  in
  let q = Nx.slice [ A; A; R (0, cfg.ix_heads * d) ] qk in
  let q = norm cfg p.ix_q_norm (Nx.reshape [| b; s; cfg.ix_heads; d |] q) in
  (rotate cfg rope ~pos (Nx.swapaxes 1 2 q), keys, sees, groups, tail)

(* Each token's score of each column of the group pool, and the positions it
   reads: those of its [kept] best groups, or of every column if fewer, then
   those of its own group. *)
let choose (cfg : Config.t) q keys sees pos =
  let f32 = Nx.cast Nx.float32 in
  let keys = Nx.matrix_transpose (Nx.unsqueeze ~axes:[ 1 ] (f32 keys)) in
  let scores = Nx.sum ~axes:[ 1 ] (Fn.relu (Nx.matmul (f32 q) keys)) in
  let scores = Nx.div_s scores (sqrt (float cfg.ix_dim)) in
  let scores = Nx.where sees scores (Nx.full_like scores Float.neg_infinity) in
  let k = min (kept cfg) (Nx.dim 2 scores) in
  let top, best = Nx.top_k ~k scores in
  let g = Int64.of_int cfg.group in
  let offsets n = Nx.arange_at (Nx.beside pos) Nx.int64 0 n 1 in
  let tokens first n =
    Nx.add (Nx.unsqueeze ~axes:[ -1 ] (Nx.mul_s first g)) (offsets n)
  in
  (* A group of score [neg_infinity] is one the token does not see closed. *)
  let groups = tokens best cfg.group in
  let unseen = Nx.unsqueeze ~axes:[ -1 ] (Nx.equal_s top Float.neg_infinity) in
  let groups = Nx.where unseen (Nx.full_like groups (-1L)) groups in
  let b = Nx.dim 0 pos and s = Nx.dim 1 pos in
  let own = tokens (Nx.div_s (Nx.add_s pos 1L) g) (cfg.group - 1) in
  ( scores,
    Nx.concatenate ~axis:2 [ Nx.reshape [| b; s; k * cfg.group |] groups; own ]
  )

let chosen cfg ~rope p st index x =
  let q, keys, sees, _, _ = indexer cfg rope p st index x in
  choose cfg q keys sees (Cache_index.positions index)

let magnitudes (cfg : Config.t) ~rope p st index x =
  let q, keys, _, _, _ = indexer cfg rope p st index x in
  let abs32 t = Nx.abs (Nx.cast Nx.float32 t) in
  let keys = Nx.matrix_transpose (Nx.unsqueeze ~axes:[ 1 ] (abs32 keys)) in
  let sums = Nx.sum ~axes:[ 1 ] (Nx.matmul (abs32 q) keys) in
  Nx.div_s sums (sqrt (float cfg.ix_dim))

(* No token of the call sees more closed groups than the indexer keeps. *)
let check_unchosen (cfg : Config.t) pos =
  let seen = Nx.div_s (Nx.add_s pos 1L) (Int64.of_int cfg.group) in
  Nx.check Nx.Ptree.tensor
    (Nx.less_equal_s seen (Int64.of_int (kept cfg)))
    pos
    (fun at p ->
      Invalid_argument
        (Printf.sprintf
           "Sparse_attention.apply: token %d of lane %d is at position %Ld, \
            past the %d groups the indexer keeps, without select"
           at.(1) at.(0) (Nx.item [] p) (kept cfg)))

let apply (cfg : Config.t) ~rope ~select p st index x =
  let pos = Cache_index.positions index in
  let hd = cfg.head_dim and a = p.attention in
  let heads l x = Attention.split ~head_dim:hd l x in
  let qg = Attention.split ~head_dim:(2 * hd) a.q x in
  let q = Nx.slice [ A; A; A; R (0, hd) ] qg in
  let gate = Nx.slice [ A; A; A; R (hd, 2 * hd) ] qg in
  let q = rotate cfg rope ~pos (norm cfg p.q_norm q) in
  let k = rotate cfg rope ~pos (norm cfg p.k_norm (heads a.k x)) in
  let v = heads a.v x in
  let only, groups, tail =
    if not (chooses cfg st) then begin
      if select then
        invalid_arg
          "Sparse_attention.apply: select where the state's context holds no \
           more closed groups than the indexer keeps";
      (None, st.groups, st.tail)
    end
    else
      let q, keys, sees, groups, tail = indexer cfg rope p st index x in
      if select then (Some (snd (choose cfg q keys sees pos)), groups, tail)
      else begin
        check_unchosen cfg pos;
        (None, groups, tail)
      end
  in
  let y, kv = Attention.Cache.attend ?only st.kv index q k v in
  (Attention.merge a.out (Nx.mul y (Nx.sigmoid gate)), { kv; groups; tail })
