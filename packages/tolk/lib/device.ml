(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

exception Uncomputable of { device : string; reason : string }

let () =
  Printexc.register_printer (function
    | Uncomputable { reason; _ } -> Some ("Tolk.Device.Uncomputable: " ^ reason)
    | _ -> None)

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
  | "CUDA" | "NV" -> [ ("CUDA", Cstyle.cuda) ]
  | "AMD" -> [ ("HIP", Cstyle.hip) ]
  | device -> invalid_arg (strf "no device named '%s'" device)

(* A renderer is a function of its name and target, which also key the programs
   it compiles, so each pair makes one. Domains compile concurrently. *)
let cache = Hashtbl.create 8
let lock = Mutex.create ()

let cached name make target =
  Mutex.protect lock @@ fun () ->
  match Hashtbl.find_opt cache (name, target) with
  | Some r -> Ok r
  | None -> (
      match make target with
      | r ->
          Hashtbl.add cache (name, target) r;
          Ok r
      | exception Invalid_argument e -> Error e)

let renderer (t : Helpers.Target.t) =
  let renderers = renderers_of t.device in
  let name = if t.renderer = "" then fst (List.hd renderers) else t.renderer in
  match List.assoc_opt name renderers with
  | Some make -> cached name make t
  | None -> Error (strf "%s has no renderer '%s'" t.device t.renderer)
