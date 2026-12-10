(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun

let greedy ~placement room cfg (p : ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params) =
  let block = Nx.Ptree.instantiate (module Gpt_oss.Block)
  and cache = Nx.Ptree.instantiate (module Attention.Cache)
  and index = Nx.Ptree.v Cache_index.walk in
  let f =
    Rune.jit
      Nx.Ptree.(
        block @-> cache @-> index @-> tensor @-> returns (pair tensor cache))
      (Gpt_oss.block cfg)
  in
  (* The ids embedded and the index of the room's lanes made, once a call: the
     index crosses the block programs as a structure, and each block computes
     its own slots. *)
  let embed =
    Rune.jit
      Nx.Ptree.(tensor @-> tensor @-> returns (pair tensor index))
      (fun pos ids -> (Embedding.apply p.tok ids, Cache_index.lanes room pos))
  in
  let head =
    Rune.jit' (fun h ->
        let last = Nx.slice [ A; I (Nx.dim 1 h - 1) ] h in
        Nx.argmax ~axis:1 (Gpt_oss.logits cfg p last))
  in
  fun caches pos ids ->
    let x, index = embed (Nx.place placement pos) (Nx.place placement ids) in
    let go (x, rev) b c =
      let x, c = f b (Nx.Ptree.donate cache c) index (Nx.donate x) in
      (x, c :: rev)
    in
    let x, rev = List.fold_left2 go (x, []) p.blocks caches in
    (head x, List.rev rev)
