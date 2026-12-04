(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A save is Rig_disk.replace, its failures named as Nx_io states them. A
   refused rename keeps the new file, so that the bytes written are not lost,
   and names it. *)
let write path f =
  Fail.file path @@ fun () ->
  try Rig_disk.replace path f
  with Unix.Unix_error (e, "rename", file) ->
    Fail.failf "cannot be replaced (%s); the new file is %s"
      (Unix.error_message e) file

let string fd s = ignore (Unix.write_substring fd s 0 (String.length s))
let bytes fd b = ignore (Unix.write_bigarray fd b 0 (Bigarray.Array1.dim b))
