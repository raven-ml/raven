(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
module D = Nx.Dtype

let dtypes =
  List.filter_map
    (fun (D.Any dt) ->
      match D.kind dt with Float -> Some (D.Any_float dt) | _ -> None)
    D.all

let wide, narrow =
  List.partition (fun (D.Any_float dt) -> D.bits dt >= 32) dtypes

let dtype_name (D.Any_float dt) = D.name dt
let each_dtype ds f = List.iter (fun dt -> f (dtype_name dt) dt) ds
let value = pair (array int) (array float_exact)
let value_of (t : (float, _, _) Nx.t) = (Nx.shape t, Nx.to_array t)
let leaves_t = list (pair string value)

(* Each floating leaf's path, shape and elements in walk order. *)
let leaves s x =
  List.rev
    (Nx.Ptree.fold s
       (fun (type v r) path (t : (v, r, _) Nx.t) acc ->
         let path = Nx.Ptree.Path.to_string path in
         let dt = Nx.dtype t in
         match D.kind dt with
         | Float -> (path, value_of t) :: acc
         | _ -> failf "%s has dtype %s, expected a float" path (D.name dt))
       x [])

(* Each set of devices has its own placement type. *)
let placement () = Testable.make ~pp:Nx.Placement.pp ~equal:Nx.Placement.equal
