(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type ('a, _) t = { w : 'a; b : 'a option }

let walk c { w; b } =
  let open Nx.Ptree.Walk in
  let w = field c "w" leaf w in
  let b = field c "b" (option leaf) b in
  { w; b }

let make ?(w_init = Init.glorot_uniform) ?(bias_init = Init.zeros)
    ?(bias = true) ~key ~inputs ~outputs dtype =
  if inputs <= 0 || outputs <= 0 then
    Printf.ksprintf invalid_arg
      "Linear.make: inputs and outputs must be positive, got inputs=%d \
       outputs=%d"
      inputs outputs;
  let keys = Nx.Rng.split key in
  let w =
    w_init keys.(0) ~fan_in:inputs ~fan_out:outputs dtype [| outputs; inputs |]
  in
  let b =
    if bias then
      Some
        (bias_init keys.(1) ~fan_in:inputs ~fan_out:outputs dtype [| outputs |])
    else None
  in
  { w; b }

let init ~key ~inputs ~outputs = make ~key ~inputs ~outputs Nx.float32

(* The product of an [x] of [lead + 1] axes by [w], [x]'s leading axes
   named [x0], [x1], …: "x0 i, o i -> x0 o | i" for one. *)
let product_of lead =
  let names = List.init lead (Printf.sprintf "x%d") in
  let side last = String.concat " " (names @ [ last ]) in
  Nx.Pattern.v (Printf.sprintf "%s, o i -> %s | i" (side "i") (side "o"))

(* The products of the ranks layers take most, parsed once. *)
let products = Array.init 4 product_of
let product lead = if lead < 4 then products.(lead) else product_of lead

let rec apply ?sum p x =
  if Nx.ndim x = 0 then
    invalid_arg "Linear.apply: x is 0-d, without an axis of inputs";
  match Adapted.find ~by:"Linear.apply" p.w with
  | None ->
      Nx.contract (Nx.dtype p.w) ?sum ?init:p.b (product (Nx.ndim x - 1)) x p.w
  | Some h ->
      (* The matrix's read comes first, so that an [x] it refuses raises as it
         does without an adapter. *)
      let x = Adapted.input ~by:"Linear.apply" x in
      let y = apply ?sum { p with w = Adapted.matrix h } x in
      Nx.add y (Adapted.term h x)
