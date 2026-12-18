(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A curl that serves its first argument. On Windows only an executable can
   stand in for curl.exe. *)

let () = print_string Sys.argv.(1)
