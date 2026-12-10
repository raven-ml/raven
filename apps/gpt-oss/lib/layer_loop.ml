(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Kaun

let cached ~placement cfg (p : ((float, 'b, 'd) Nx.t, 'd) Gpt_oss.params) =
  let block = Nx.Ptree.instantiate (module Gpt_oss.Block)
  and cache = Nx.Ptree.instantiate (module Attention.Cache)
  and index = Nx.Ptree.v Cache_index.walk in
  let f =
    Rune.jit
      Nx.Ptree.(
        block @-> cache @-> index @-> tensor @-> returns (pair tensor cache))
      (Gpt_oss.block cfg)
  in
  let block b c index x = f b (Nx.Ptree.donate cache c) index (Nx.donate x) in
  (* The ids embedded and the index resolved, once a call: a full layer's block
     reads the index's addressing and computes none of it; a sliding one's
     computes it within its reach. *)
  let embed =
    Rune.jit
      Nx.Ptree.(index @-> tensor @-> returns (pair tensor index))
      (fun index ids -> (Embedding.apply p.tok ids, Cache_index.resolve index))
  in
  fun caches index ids ->
    let x, index =
      embed (Cache_index.place placement index) (Nx.place placement ids)
    in
    let x, rev =
      List.fold_left2
        (fun (x, rev) b cache ->
          let x, cache = block b cache index x in
          (x, cache :: rev))
        (x, []) p.blocks caches
    in
    (x, List.rev rev)

let greedy ~placement cfg p =
  let head h =
    let last = Nx.slice [ A; I (Nx.dim 1 h - 1) ] h in
    Nx.argmax ~axis:1 (Gpt_oss.logits cfg p last)
  in
  let cached = cached ~placement cfg p and head = Rune.jit' head in
  fun caches index ids ->
    let h, caches = cached caches index ids in
    (head h, caches)
