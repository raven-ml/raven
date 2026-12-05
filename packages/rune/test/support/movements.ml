(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t = Transpose | Reshape | Slice | Flip | Broadcast | Chained | Bitcast

let all = [ Transpose; Reshape; Slice; Flip; Broadcast; Chained; Bitcast ]

let pp ppf mv =
  Format.pp_print_string ppf
    (match mv with
    | Transpose -> "transpose"
    | Reshape -> "reshape"
    | Slice -> "slice"
    | Flip -> "flip"
    | Broadcast -> "broadcast"
    | Chained -> "reshape, broadcast and transpose"
    | Bitcast -> "bitcast there and back")

let source m = function
  | Transpose | Flip | Bitcast -> [| m; m |]
  | Reshape -> [| m * m |]
  | Slice -> [| m + 1; m + 2 |]
  | Broadcast | Chained -> [| m |]

(* [v] bitcast to the integers of its width and back. *)
let there_and_back (type s d) (v : (float, s, d) Nx.t) : (float, s, d) Nx.t =
  match Nx.dtype v with
  | Nx.Dtype.Float32 -> Nx.bitcast Nx.float32 (Nx.bitcast Nx.int32 v)
  | Nx.Dtype.Float64 -> Nx.bitcast Nx.float64 (Nx.bitcast Nx.int64 v)
  | _ ->
      invalid_arg
        "Movements.apply: a bitcast of a float other than float32 or float64"

let apply m mv v =
  match mv with
  | Transpose -> Nx.transpose v
  | Reshape -> Nx.reshape [| m; m |] v
  | Slice -> Nx.slice [ Nx.R (1, m + 1); Nx.R (2, m + 2) ] v
  | Flip -> Nx.flip ~axes:[ 0 ] v
  | Broadcast -> Nx.broadcast_to [| m; m |] v
  | Chained ->
      Nx.transpose (Nx.broadcast_to [| m; m |] (Nx.reshape [| m; 1 |] v))
  | Bitcast -> there_and_back v

let elements =
  [
    -2.;
    -1.;
    -0.5;
    -0.;
    0.;
    0.5;
    1.;
    2.;
    Float.infinity;
    Float.neg_infinity;
    Float.nan;
  ]
