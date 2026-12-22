(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* Renderers *)

(* A device's renderers, the one of a target that names none first. *)
let renderers_of = function
  | "CPU" ->
      [
        ("CLANG", Cstyle.clang);
        ("X86", X86.renderer);
        ("ARM64", Arm64.renderer);
        ("RISCV64", Riscv64.renderer);
      ]
  | "METAL" -> [ ("METAL", Cstyle.metal) ]
  | "CUDA" | "NV" -> [ ("CUDA", Cstyle.cuda); ("NVIDIA", Nvidia.renderer) ]
  | "AMD" -> [ ("HIP", Cstyle.hip) ]
  | device -> invalid_arg (strf "no device named '%s'" device)

(* The name of the renderer of a target that names none. *)
let own_name (t : Helpers.Target.t) =
  if t.device = "CPU" && Setting.value Setting.machine_code then
    match (Cpu_arch.of_string t.arch).machine with
    | "x86_64" -> "X86"
    | "arm64" -> "ARM64"
    | _ -> "RISCV64"
  else fst (List.hd (renderers_of t.device))

(* A renderer is a function of its name and target, which also key the programs
   it compiles, so each pair makes one. Domains compile concurrently. *)
let cache = Hashtbl.create 8
let lock = Mutex.create ()

let cached name make target =
  Mutex.protect lock @@ fun () ->
  match Hashtbl.find_opt cache (name, target) with
  | Some r -> r
  | None ->
      let r = make target in
      Hashtbl.add cache (name, target) r;
      r

let renderer (t : Helpers.Target.t) =
  let name = if t.renderer = "" then own_name t else t.renderer in
  match List.assoc_opt name (renderers_of t.device) with
  | Some make -> cached name make t
  | None -> invalid_arg (strf "%s has no renderer '%s'" t.device t.renderer)
