(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

(* Whether the host's programs are written in C. *)
let is_the_host's () =
  match Tolk_engine.renderer Rig.host with
  | r -> not (Renderer.selects r)
  | exception Renderer.Uncomputable _ -> false

let here arch =
  if is_the_host's () then
    match Tolk_engine.compiles Rig.host with
    | Ok () -> ()
    | Error reason -> Windtrap.skip ~reason ()
  else
    match Renderer.Compiler.compile (Compiler_cpu.clang arch) "" with
    | (_ : string) -> ()
    | exception Renderer.Compiler.Compile_error reason ->
        Windtrap.skip ~reason ()
