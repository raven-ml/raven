(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let () =
  let out = Sys.argv.(1) in
  List.iter
    (fun (name, Peft_records.Record t) ->
      Kaun_hf.Peft.save (Filename.concat out name) t)
    Peft_records.all
