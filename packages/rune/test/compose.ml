(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Operands for the transformation laws, including zero-size and one-element
   shapes, views, NaN, -0 and infinities. *)

open Windtrap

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

type view = Plain | Flipped | Strided | Broadcast

let pp_view ppf v =
  Format.pp_print_string ppf
    (match v with
    | Plain -> "plain"
    | Flipped -> "flipped"
    | Strided -> "strided"
    | Broadcast -> "broadcast")

let shape =
  let open Gen in
  let* r = int_range 0 3 in
  array ~size:(constant r)
    (frequency [ (1, constant 0); (2, constant 1); (4, int_range 2 4) ])

let numel s = Array.fold_left ( * ) 1 s

let pp_shape ppf s =
  Format.fprintf ppf "[%s]"
    (String.concat "; " (Array.to_list (Array.map string_of_int s)))

type operand = { view : view; values : float array }

let storage view s =
  match view with
  | Plain | Flipped -> numel s
  | Strided -> numel s * 2
  | Broadcast -> if Array.length s = 0 then 1 else numel s / Int.max 1 s.(0)

let operand s =
  let open Gen in
  let* view = of_list [ Plain; Flipped; Strided; Broadcast ] in
  let n = storage view s in
  let+ values =
    array ~size:(constant n)
      (frequency
         [
           (3, map (fun i -> pool.(i)) (int_range 0 (Array.length pool - 1)));
           (2, float_range (-4.) 4.);
         ])
  in
  { view; values }

(* The operand of shape [s] at [dt], as a view of the kind drawn. *)
let make (type s) (dt : (float, s) Nx.dtype) s o : (float, s, Nx.host) Nx.t =
  let r = Array.length s in
  match o.view with
  | Plain -> Nx.create dt s o.values
  | Flipped -> Nx.flip (Nx.create dt s o.values)
  | Strided when r = 0 -> Nx.create dt s (Array.sub o.values 0 1)
  | Strided ->
      let s' = Array.copy s in
      s'.(r - 1) <- 2 * s.(r - 1);
      Nx.slice
        (List.init r (fun i -> if i = r - 1 then Nx.Rs (0, s'.(i), 2) else Nx.A))
        (Nx.create dt s' o.values)
  | Broadcast when r = 0 -> Nx.create dt s o.values
  | Broadcast ->
      let s1 = Array.copy s in
      s1.(0) <- 1;
      if s.(0) = 0 then Nx.create dt s [||]
      else Nx.broadcast_to s (Nx.create dt s1 o.values)

(* The operand of shape [s] at [dt], its values stored from float64. *)
let make_any (type v s) (dt : (v, s) Nx.dtype) s o : (v, s, Nx.host) Nx.t =
  let r = Array.length s in
  let create s vs = Nx.cast dt (Nx.create Nx.float64 s vs) in
  match o.view with
  | Plain -> create s o.values
  | Flipped -> Nx.flip (create s o.values)
  | Strided when r = 0 -> create s (Array.sub o.values 0 1)
  | Strided ->
      let s' = Array.copy s in
      s'.(r - 1) <- 2 * s.(r - 1);
      Nx.slice
        (List.init r (fun i -> if i = r - 1 then Nx.Rs (0, s'.(i), 2) else Nx.A))
        (create s' o.values)
  | Broadcast when r = 0 -> create s o.values
  | Broadcast ->
      let s1 = Array.copy s in
      s1.(0) <- 1;
      if s.(0) = 0 then create s [||]
      else Nx.broadcast_to s (create s1 o.values)
