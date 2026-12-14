(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('o, 'a, 'd) t = {
  observation : 'o;
  action : 'a;
  reward : 'd Nx.float32_t;
  discount : 'd Nx.float32_t;
  last : 'd Nx.bool_t;
  next_observation : 'o;
  score : 'd Nx.float32_t;
  length : 'd Nx.int64_t;
}

let v ~observation ~action ~reward ~terminated ~truncated ~next_observation
    ~score ~length =
  let discount = Nx.cast Nx.float32 (Nx.logical_not terminated) in
  let last = Nx.logical_or terminated truncated in
  { observation; action; reward; discount; last; next_observation; score; length }

let walk wo wa c t =
  let open Nx.Ptree.Walk in
  let observation = field c "observation" wo t.observation in
  let action = field c "action" wa t.action in
  let reward = field c "reward" tensor t.reward in
  let discount = field c "discount" tensor t.discount in
  let last = field c "last" tensor t.last in
  let next_observation = field c "next_observation" wo t.next_observation in
  let score = field c "score" tensor t.score in
  let length = field c "length" tensor t.length in
  { observation; action; reward; discount; last; next_observation; score; length }

let ptree o a =
  Nx.Ptree.v (fun c t ->
      walk (Nx.Ptree.Walk.structure o) (Nx.Ptree.Walk.structure a) c t)
