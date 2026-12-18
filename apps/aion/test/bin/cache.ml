(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* cache.exe MODEL DIR plants the narrow transformer and its scalar codecs. *)
let () =
  let model =
    Nx_io_unix.load Sys.argv.(1) Nx_io.Safetensors.decode
    |> Result.error_to_failure
  in
  Hub_cache.narrow Sys.argv.(2) model
