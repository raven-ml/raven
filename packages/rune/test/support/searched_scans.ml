(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module T = Nx.Ptree

let rows = 5
let f32 = Nx.float32

(* The scan of the rows [xs] from a zero carry, step [i] in a scope at
   [fold_in_tensor k i]. *)
let scan k xs =
  let step c (i, x) =
    Nx.Rng.with_key (Nx.Rng.fold_in_tensor k i) (fun () ->
        let u = Nx.Rng.uniform_at (Nx.placement x) f32 [| 2 |] in
        let c = Nx.mul (Nx.add c x) u in
        (c, c))
  in
  let indices = Nx.place (Nx.placement xs) (Nx.arange Nx.int64 0 rows 1) in
  Rune.scan T.tensor
    T.(pair tensor tensor)
    T.tensor step
    ~init:(Nx.zeros_like (Nx.get [ 0 ] xs))
    (indices, xs)

let draws dir (module S : Nx.Devices) =
  let k = Nx.Rng.place S.on (Nx.Rng.key 7) in
  let storage =
    Nx.place S.on (Nx.Rng.normal ~key:(Nx.Rng.key 3) f32 [| rows + 2; 2 |])
  in
  let xs = Nx.slice [ R (1, rows + 1) ] storage in
  let host x = Witness.bits (Nx.place Nx.Host.on x) in
  let compiled ?beam () =
    match dir with
    | `Forward ->
        let f =
          Rune.jit ?beam ~parallel:2
            T.(Nx.Rng.ptree @-> tensor @-> returns (pair tensor tensor))
            scan
        in
        let c, ys = f k xs in
        [ host c; host ys ]
    | `Reverse ->
        let f =
          Rune.jit ?beam ~parallel:2
            T.(Nx.Rng.ptree @-> tensor @-> returns tensor)
            (fun k xs -> Rune.grad' (fun xs -> Nx.sum (fst (scan k xs))) xs)
        in
        [ host (f k xs) ]
  in
  let unsearched = compiled () in
  let searched =
    Tolk.Setting.context
      [ B (Tolk.Setting.ignore_beam_cache, true) ]
      (compiled ~beam:2)
  in
  equal (list Witness.bits_t) unsearched searched
