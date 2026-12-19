(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Whether [d] runs a host's programs, which this machine may be unable to
   compile: a host, of this machine or another, or a software device. *)
let runs_host_code d =
  Rig.runs_on_host d
  ||
  match Tolk_engine.target d with
  | t -> t.Tolk.Helpers.Target.device = "CPU"
  | exception (Tolk.Device.Uncomputable _ | Invalid_argument _) -> false

let here ?(on = Rig.host) () =
  match Tolk_engine.compiles on with
  | Error reason when runs_host_code on -> Windtrap.skip ~reason ()
  | Ok () | Error _ -> ()
