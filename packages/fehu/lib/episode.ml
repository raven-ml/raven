(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Each lane keeps its key across episodes. The counters and compensated score
   describe the episode just before the next step. *)
type 'd t = {
  key : 'd Nx.Rng.key;
  episode : 'd Nx.int64_t;
  length : 'd Nx.int64_t;
  score : 'd Nx.float32_t;
  compensation : 'd Nx.float32_t;
}

let walk c t =
  let open Nx.Ptree.Walk in
  let key = field c "key" Nx.Rng.walk t.key in
  let episode = field c "episode" tensor t.episode in
  let length = field c "length" tensor t.length in
  let score = field c "score" tensor t.score in
  let compensation = field c "compensation" tensor t.compensation in
  { key; episode; length; score; compensation }

let start key =
  let p = Nx.Rng.placement key in
  let shape =
    let s = Nx.shape (Nx.Rng.to_tensor key) in
    Array.sub s 0 (Array.length s - 1)
  in
  let zero_i = Nx.zeros_at p Nx.int64 shape in
  let zero_f = Nx.zeros_at p Nx.float32 shape in
  { key; episode = zero_i; length = zero_i; score = zero_f; compensation = zero_f }

(* k_n of episode [e] is [fold_in_tensor (fold_in_tensor ℓ e) n]. A reset
   folds the integer [0] for k_0, which nx makes equal to [fold_in_tensor]
   of an array holding [0]. *)
let draw key e n = Nx.Rng.fold_in_tensor (Nx.Rng.fold_in_tensor key e) n
let reset_at key e = Nx.Rng.fold_in (Nx.Rng.fold_in (Nx.Rng.fold_in_tensor key e) 0) 1
let reset_key t = reset_at t.key t.episode
let next_reset_key t = reset_at t.key (Nx.add_s t.episode 1L)
let next_draw t = draw t.key t.episode (Nx.add_s t.length 1L)
let policy_key t = Nx.Rng.fold_in (next_draw t) 0
let env_key t = Nx.Rng.fold_in (next_draw t) 1

let advance ~limit t ~observation ~action ~reward ~terminated ~truncated
    ~next_observation =
  let length = Nx.add_s t.length 1L in
  (* Kahan: y = r - c, s' = s + y, c' = (s' - s) - y. *)
  let y = Nx.sub reward t.compensation in
  let score = Nx.add t.score y in
  let compensation = Nx.sub (Nx.sub score t.score) y in
  let cut =
    match limit with
    | None -> truncated
    | Some n ->
        Nx.logical_or truncated (Nx.greater_equal_s length (Int64.of_int n))
  in
  let row =
    Transition.v ~observation ~action ~reward ~terminated ~truncated:cut
      ~next_observation ~score ~length
  in
  let select a b = Nx.where row.last a b in
  let next =
    {
      key = t.key;
      episode = select (Nx.add_s t.episode 1L) t.episode;
      length = select (Nx.zeros_like length) length;
      score = select (Nx.zeros_like score) score;
      compensation = select (Nx.zeros_like compensation) compensation;
    }
  in
  (next, row)
