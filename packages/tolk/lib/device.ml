(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

(* Renderers *)

(* A device's renderers. A GPU's target that names none has the first, unless
   the setting names another. *)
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
  | "AMD" -> [ ("HIP", Cstyle.hip); ("AMD", Amd.renderer) ]
  | device -> invalid_arg (strf "no device named '%s'" device)

let gpus = [ "METAL"; "CUDA"; "NV"; "AMD" ]

(* The first that the setting names of a GPU's renderers [own], if any. *)
let preferred own =
  let named = Setting.value Setting.gpu_renderers in
  let is_known n =
    List.exists (fun d -> List.mem_assoc n (renderers_of d)) gpus
  in
  let refuse n =
    invalid_arg (strf "GPU_RENDERERS: no GPU has a renderer '%s'" n)
  in
  Option.iter refuse (List.find_opt (Fun.negate is_known) named);
  List.find_opt (fun n -> List.mem_assoc n own) named

(* The renderer of a host's target that names none: its machine's, by default on
   x86-64 alone, or else Clang. *)
let host_name arch =
  let name, default =
    match (Cpu_arch.of_string arch).machine with
    | "x86_64" -> ("X86", true)
    | "arm64" -> ("ARM64", false)
    | _ -> ("RISCV64", false)
  in
  let by_tolk = Option.value (Setting.value Setting.machine_code) ~default in
  if by_tolk then name else "CLANG"

(* The name of the renderer of a target that names none. *)
let own_name (t : Helpers.Target.t) =
  let own = renderers_of t.device in
  if t.device = "CPU" then host_name t.arch
  else Option.value (preferred own) ~default:(fst (List.hd own))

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
