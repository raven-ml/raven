(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Float_tensor

(* Multiples of 1/4 scaled by 2^-4 to 2^4, which the narrow dtypes round; with
   [specials], one element in eight NaN, an infinity or -0. *)
let element rng ~specials =
  if specials && Random.State.int rng 8 = 0 then
    [| Float.nan; Float.infinity; Float.neg_infinity; -0. |].(Random.State.int
                                                                rng 4)
  else
    Float.ldexp
      (Float.of_int (Random.State.int rng 9 - 4) /. 4.)
      (Random.State.int rng 9 - 4)

let draw dt ~seed ~specials =
  let rng = Random.State.make [| seed |] in
  fun shape -> Nx.init dt shape (fun _ -> element rng ~specials)

(* A comparison of NaNs and zeros alone could miss a wrong sum. *)
let cover_finite dt values =
  let nonzero v = Float.is_finite v && v <> 0. in
  List.iter
    (fun (D.Any_float d) ->
      cover
        (D.name d ^ ": a finite non-zero element")
        (D.equal d dt && Array.exists nonzero values))
    dtypes

(* At 2^p for a p-bit significand, [big + 1] rounds to [big]. Adding [-big]
   before rounding gives 1 instead of 0. *)
let rounding_boundary dt = Float.ldexp 1. ((D.float_format dt).fraction_bits + 1)

(* The PyTorch fixtures use multiples of 1/4 so every sum is exact in float64.
   Moving axis 1 last takes [out; in/groups; k…] for Conv and [in; out; k…] for
   Conv_transpose to the layer's layout. *)
let golden =
  lazy
    (Nx_io_unix.load "golden/conv.npz" Nx_io.Npz.decode
    |> Result.error_to_failure)

let entry name =
  match Nx_io.Archive.find name (Lazy.force golden) with
  | Some (Nx.P x) -> Nx.cast Nx.float64 x
  | None -> failwith ("golden/conv.npz has no " ^ name)

let moved name = Nx.moveaxis 1 (-1) (entry name)
