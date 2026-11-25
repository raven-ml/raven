(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module Dist = Norn.Dist
module Bij = Norn.Bij

let f64 v = Nx.scalar Nx.float64 v
let vec vs = Nx.create Nx.float64 [| Array.length vs |] vs
let ended x = ignore (Nx.neg (Nx.donate x) : (float, _, _) Nx.t)

let uses =
  test "uses leave a distribution and a bijector as observed" @@ fun () ->
  let b = Bij.affine ~loc:(f64 1.) ~scale:(f64 2.) in
  let d = Dist.transform b (Dist.normal ~loc:(f64 0.) ~scale:(f64 1.)) in
  let before = (Norn_top.observe d, Norn_top.observe_bij b) in
  ignore (Dist.log_density d (f64 0.5) : (float, _, _) Nx.t);
  ignore (Dist.sample (Nx.Rng.key 0) d : (float, _, _) Nx.t);
  ignore (Dist.valid d : _ Nx.bool_t);
  ignore (Format.asprintf "%a %a" Dist.pp d Bij.pp b : string);
  equal (pair int int) before (Norn_top.observe d, Norn_top.observe_bij b)

(* Each row makes a distribution over one tensor of its caller's, given as [x],
   which the row then ends. *)
type row = {
  holds : string;
  make :
    (float, Nx.float64_elt, Nx.host) Nx.t ->
    (Nx.host Nx.float64_t, Nx.float64_elt, Nx.host) Dist.t;
  x : unit -> (float, Nx.float64_elt, Nx.host) Nx.t;
}

let normal = Dist.normal ~loc:(f64 0.) ~scale:(f64 1.)

let rows =
  [
    {
      holds = "a parameter";
      make = (fun x -> Dist.normal ~loc:x ~scale:(f64 1.));
      x = (fun () -> f64 0.);
    };
    {
      holds = "a bound of truncated";
      make = (fun x -> Dist.truncated ~low:x normal);
      x = (fun () -> f64 (-1.));
    };
    {
      holds = "a bijector's parameter";
      make =
        (fun x -> Dist.transform (Bij.affine ~loc:x ~scale:(f64 2.)) normal);
      x = (fun () -> f64 1.);
    };
    {
      holds = "mixture's logits";
      make =
        (fun x ->
          Dist.mixture ~logits:x
            (Dist.normal ~loc:(vec [| 0.; 1. |]) ~scale:(vec [| 1.; 1. |])));
      x = (fun () -> vec [| 0.; 0. |]);
    };
  ]

let donations =
  cases "a tensor of the caller's that ends changes a distribution once"
    ~id:(fun r -> r.holds)
    rows
  @@ fun r ->
  let x = r.x () in
  let d = r.make x in
  let before = Norn_top.observe d in
  ended x;
  let after = Norn_top.observe d in
  raises_match
    (function Invalid_argument _ -> true | _ -> false)
    (fun () -> Dist.log_density d (f64 0.5));
  equal (pair int int) (0, 1) (before, after)

let bijector =
  test "a bijector's tensor that ends changes the bijector" @@ fun () ->
  let loc = f64 1. in
  let b = Bij.compose Bij.exp (Bij.affine ~loc ~scale:(f64 2.)) in
  let before = Norn_top.observe_bij b in
  ended loc;
  equal (pair int int) (0, 1) (before, Norn_top.observe_bij b)

let () = exit @@ run "norn_top" [ uses; donations; bijector ]
