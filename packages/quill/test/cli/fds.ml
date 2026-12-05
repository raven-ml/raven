(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Prints the descriptors above 2 this process holds, one per line: those it
   inherited when it started. *)

external descriptors : unit -> int list = "quill_test_descriptors"

let () = List.iter (Printf.printf "%d\n") (List.sort compare (descriptors ()))
