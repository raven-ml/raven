(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Evidence_models
open Nested_runs

(* ln Z and its error, on models whose evidence is known. Both claims are on
   multiples of the errors, which grow as the live points fall, so their odds of
   a false failure hold at any count whose errors stay calibrated. The conjugate
   model shares its runs with the expectation law in that suite. The mixture
   takes 100 live points: over 40 runs its [ln Z] lay 0.00 errors from the truth
   on average and spread 1.10 of the mean error (-0.03 and 1.03 at 200). The
   ten-dimensional Gaussian keeps 200 live points: at 100 its [ln Z] lay 0.32 ±
   0.25 errors above the truth. *)

let calibration ~live m n =
  test m.name (fun () -> check_evidence m (runs ~live m n))

let () =
  exit
    (run "Norn.Nested ln Z"
       [ calibration ~live:200 gaussian 16; calibration ~live:100 mixture 20 ])
