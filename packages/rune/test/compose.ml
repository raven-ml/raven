(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Operands for the transformation laws, including zero-size and one-element
   shapes, views, NaN, -0 and infinities. *)

open Windtrap
open Rune_support.Operand

let pool =
  [|
    0.;
    -0.;
    1.;
    -1.;
    0.5;
    -2.5;
    3.;
    1e-3;
    1e30;
    -1e30;
    Float.infinity;
    Float.neg_infinity;
    Float.nan;
    7.25;
    -0.125;
  |]

type operand = { view : view; values : float array }

let any_value =
  Gen.(
    frequency
      [
        (3, map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)));
        (2, float_range (-4.) 4.);
      ])

let elements ?(values = any_value) n = Gen.(array ~size:(constant n) values)

let operand ?values s =
  let open Gen in
  let* view = of_list [ Plain; Flipped; Strided; Broadcast ] in
  let+ values = elements ?values (storage view s) in
  { view; values }

let make (type s) (dt : (float, s) Nx.dtype) s o : (float, s, Nx.host) Nx.t =
  viewed o.view s (Nx.create dt (base o.view s) o.values)

(* Cast the storage before applying the view. *)
let make_any (type v s) (dt : (v, s) Nx.dtype) s o : (v, s, Nx.host) Nx.t =
  let x = Nx.create Nx.float64 (base o.view s) o.values in
  viewed o.view s (Nx.cast dt x)
