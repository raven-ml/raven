(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The witness for what [Fits.verify] covers. *)

open Ymir_fits

let coverage =
  Windtrap.Testable.structural ~pp:(fun ppf (c : Fits.coverage) ->
      Format.pp_print_string ppf
        (match c with
        | Unchecked -> "Unchecked"
        | Data -> "Data"
        | Hdu -> "Hdu"))
