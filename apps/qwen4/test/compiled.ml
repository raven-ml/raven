(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let here () =
  match Tolk_engine.compiles Rig.host with
  | Error reason -> Windtrap.skip ~reason ()
  | Ok () -> ()
