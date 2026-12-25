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
  | exception (Tolk.Renderer.Uncomputable _ | Invalid_argument _) -> false

let here ?(on = Rig.host) () =
  match Tolk_engine.compiles on with
  | Error reason when runs_host_code on -> Windtrap.skip ~reason ()
  | Ok () | Error _ -> ()

let set s = List.iter (fun on -> here ~on ()) (Nx.Devices.to_list s)

let jit s f =
  let g = Rune.jit s f in
  fun x ->
    let calls = Rune.evaluations () in
    let y = g x in
    Windtrap.equal ~msg:"compiled" Windtrap.Testable.int calls
      (Rune.evaluations ());
    y

let evaluated f =
  let calls = Rune.evaluations () in
  let y =
    match Tolk.Setting.context [ B (Rune.evaluating, true) ] f with
    | y -> Ok y
    | exception e -> Error (e, Printexc.get_raw_backtrace ())
  in
  Windtrap.greater ~msg:"evaluated" Windtrap.Testable.int ~than:calls
    (Rune.evaluations ());
  match y with Ok y -> y | Error (e, bt) -> Printexc.raise_with_backtrace e bt
