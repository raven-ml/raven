(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('u, 'f, 'd) density = 'u -> (float, 'f, 'd) Nx.t

(* [dot u lp g dx] is the inner product of [g] and [dx] over every float
   tensor of one point, at [lp]'s dtype, a 0-d tensor. It is linear in [dx]. *)
let dot (type f) u (lp : (float, f, 'd) Nx.t) g dx =
  let dt = Nx.dtype lp in
  (* The sum starts at the first float tensor's term: a tangent map adds no
     value to a tangent, zero included. *)
  let sum =
    Nx.Ptree.fold u
      (fun _ x acc ->
        if not (Nx.Dtype.is Float (Nx.dtype x)) then acc
        else
          let term = Nx.cast dt (Nx.sum x) in
          match acc with
          | None -> Some term
          | Some acc -> Some (Nx.add acc term))
      (Nx.Ptree.map2 u
         (fun _ g dx ->
           if Nx.Dtype.is Float (Nx.dtype g) then Nx.mul g dx else g)
         g dx)
      None
  in
  match sum with Some s -> s | None -> Nx.zeros_like lp

let with_gradient u f =
  Rune.custom_jvp u Nx.Ptree.tensor (fun x ->
      let lp, g = f x in
      Rows.check_point "Norn.with_gradient" lp;
      (lp, fun dx -> dot u lp g dx))

module Support = Support
module Bij = Bij
module Stats = Stats
module Draws = Draws
module Weighted = Weighted
module Diag = Diag
module Summary = Summary
module Dist = Dist
module Gaussian = struct
  include Gaussian

  let pathfinder = Pathfinder.pathfinder
  let vi = Vi.vi
end
module Nuts = Nuts
module Hmc = Hmc
module Ensemble = Ensemble
module Evidence = Evidence
module Nested = Nested
module Smc = Smc
module Float_print = Float_print
