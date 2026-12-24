(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

let compiles name machine_code =
  let set = [ Setting.B (Setting.machine_code, machine_code) ] in
  match Setting.context set (fun () -> Tolk_engine.compiles Rig.host) with
  | Ok () ->
      Printf.printf "%s compiles for %s\n" name
        (Tolk_engine.target Rig.host).arch;
      true
  | Error why ->
      Printf.eprintf "%s compiles nothing for the host: %s\n" name why;
      false

let () =
  let by_default = compiles "The default renderer" None in
  let by_clang = compiles (Setting.value Setting.cc) (Some false) in
  if not (by_default && by_clang) then exit 1
