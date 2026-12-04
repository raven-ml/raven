(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

(* The rows divided by their norms, so a score is a dot product. *)
type 'd t = { rows : 'd Nx.float32_t }

let pp_shape s = String.concat "; " (Array.to_list (Array.map string_of_int s))

(* Each vector along the last axis divided by its norm, or by 1e-12 where the
   norm is smaller. *)
let unit x =
  let axis = Nx.ndim x - 1 in
  let norm = Nx.sqrt (Nx.sum ~axes:[ axis ] ~keepdims:true (Nx.square x)) in
  Nx.div x (Nx.maximum_s norm 1e-12)

let of_rows x =
  if Nx.ndim x <> 2 then
    invalid_argf "Minilm_unikernel.Index.of_rows: shape [%s], not 2-d"
      (pp_shape (Nx.shape x));
  { rows = unit x }

let dim i = Nx.dim 1 i.rows
let length i = Nx.dim 0 i.rows

let add i x =
  if Nx.ndim x <> 2 || Nx.dim 1 x <> dim i then
    invalid_argf "Minilm_unikernel.Index.add: shape [%s], [n; %d] expected"
      (pp_shape (Nx.shape x))
      (dim i);
  { rows = Nx.concatenate ~axis:0 [ i.rows; unit x ] }

let search i ~k q =
  if k < 0 then
    invalid_argf "Minilm_unikernel.Index.search: k = %d is negative" k;
  if Nx.shape q <> [| dim i |] then
    invalid_argf
      "Minilm_unikernel.Index.search: query of shape [%s], [%d] expected"
      (pp_shape (Nx.shape q))
      (dim i);
  let k = min k (length i) in
  if k = 0 then []
  else
    let q = Nx.reshape [| dim i; 1 |] (unit q) in
    let scores = Nx.reshape [| length i |] (Nx.matmul i.rows q) in
    let scores, ids = Nx.top_k ~k scores in
    let scores = Nx.to_array scores and ids = Nx.to_array ids in
    List.init k (fun j -> (~id:(Int64.to_int ids.(j)), ~score:scores.(j)))
