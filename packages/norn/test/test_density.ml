(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

type 'a pos = { a : 'a; b : 'a }

module Pos = struct
  type ('a, _) t = 'a pos

  let walk c { a; b } =
    let open Nx.Ptree.Walk in
    let a = field c "a" leaf a in
    let b = field c "b" leaf b in
    { a; b }
end

let pos : (Nx.host Nx.float64_t pos, Nx.host) Nx.Ptree.t =
  Nx.Ptree.instantiate (module Pos)

let floats x = Nx.to_array x

(* A point: [a] of shape [], [b] of shape [2]. *)
let x0 =
  {
    a = Nx.scalar Nx.float64 0.5;
    b = Nx.create Nx.float64 [| 2 |] [| 1.; 2. |];
  }

(* Three points, the rows of a position. *)
let xs =
  {
    a = Nx.create Nx.float64 [| 3 |] [| 0.5; -1.; 2. |];
    b = Nx.create Nx.float64 [| 3; 2 |] [| 1.; 2.; -0.5; 0.25; 3.; -2. |];
  }

(* A quadratic whose gradient the test states by hand. *)
let value x = Nx.add (Nx.square x.a) (Nx.sum (Nx.mul_s (Nx.square x.b) 0.5))
let gradient x = { a = Nx.mul_s x.a 2.; b = x.b }

(* The stated gradient is deliberately not the true one, so the test sees which
   the derivative follows. *)
let stated x = { a = Nx.mul_s x.a 3.; b = Nx.neg x.b }
let density = Norn.with_gradient pos (fun x -> (value x, stated x))

(* A density whose function reads its argument's value. *)
let reads =
  Norn.with_gradient pos (fun x ->
      (Nx.add_s (value x) (Nx.item [] x.a), gradient x))

let with_gradient =
  group "with_gradient"
    [
      test "the density's value is the function's" (fun () ->
          equal (array float_exact) (floats (value x0)) (floats (density x0)));
      test "the density's gradient is the stated gradient" (fun () ->
          let g = Rune.grad pos density x0 in
          let s = stated x0 in
          equal (array float_exact) (floats s.a) (floats g.a);
          equal (array float_exact) (floats s.b) (floats g.b));
      (* Three products summed: within [2 ε] of their magnitudes. *)
      test "a tangent moves the density by the gradient's inner product"
        (fun () ->
          let dx =
            {
              a = Nx.scalar Nx.float64 (-1.);
              b = Nx.ones Nx.float64 [| 2 |];
            }
          in
          let _, dy = Rune.jvp pos Nx.Ptree.tensor density x0 dx in
          let s = stated x0 in
          let product i = Nx.item [ i ] s.b *. Nx.item [ i ] dx.b in
          let terms =
            [ Nx.item [] s.a *. Nx.item [] dx.a; product 0; product 1 ]
          in
          let scale = List.fold_left (fun a t -> a +. Float.abs t) 0. terms in
          equal
            (float (2. *. epsilon_float *. scale))
            (List.fold_left ( +. ) 0. terms)
            (Nx.item [] dy));
      test "under a map each point's gradient is its own" (fun () ->
          let g =
            Rune.vmap Nx.Ptree.(pos @-> returns pos) (Rune.grad pos density) xs
          in
          let s = stated xs in
          equal (array float_exact) (floats s.a) (floats g.a);
          equal (array float_exact) (floats s.b) (floats g.b));
      (* The samplers differentiate the sum of the mapped densities. *)
      test "the gradient of the mapped densities' sum is each point's"
        (fun () ->
          let total xs =
            Nx.sum (Rune.vmap Nx.Ptree.(pos @-> returns tensor) density xs)
          in
          let g = Rune.grad pos total xs and s = stated xs in
          equal (array float_exact) (floats s.a) (floats g.a);
          equal (array float_exact) (floats s.b) (floats g.b));
      test "a function of another shape is refused" (fun () ->
          let wide =
            Norn.with_gradient pos (fun x ->
                (Nx.reshape [| 1 |] (value x), stated x))
          in
          raises_match
            (Exn.invalid_arg
               ~sub:
                 "Norn.with_gradient: the density returned shape [1] at a \
                  point")
            (fun () -> Norn.Nuts.init pos wide xs));
      test "a compiled gradient is the eager one" (fun () ->
          Compiled.here ();
          let grad = Rune.grad pos density in
          let compiled = Rune.jit Nx.Ptree.(pos @-> returns pos) grad x0 in
          let eager = grad x0 in
          equal (array float_exact) (floats eager.a) (floats compiled.a);
          equal (array float_exact) (floats eager.b) (floats compiled.b));
      test "a read of a value raises under the algorithms' map" (fun () ->
          raises_match
            (fun e -> Exn.invalid_arg e)
            (fun () ->
              Rune.vmap Nx.Ptree.(pos @-> returns tensor) reads xs));
    ]

let () = exit (run "Norn.with_gradient" [ with_gradient ])
