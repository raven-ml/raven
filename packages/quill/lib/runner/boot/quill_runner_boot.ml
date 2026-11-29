(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external data : unit -> string = "quill_runner_boot_data"

let () =
  let interfaces, libraries =
    (Marshal.from_string (data ()) 0 : string * string list)
  in
  Quill_runner.init ~interfaces ~libraries ~printers:[]
