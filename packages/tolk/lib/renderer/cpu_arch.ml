(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

type t = {
  machine : string;
  system : string;
  cpu : string;
  features : string list;
  tune : string list;
}

let machines = [ "x86_64"; "arm64"; "riscv64" ]

let of_string arch =
  match String.split_on_char ',' arch with
  | first :: cpu :: fields ->
      let machine, system =
        match String.index_opt first '-' with
        | None -> (first, "")
        | Some i ->
            let n = String.length first in
            (String.sub first 0 i, String.sub first (i + 1) (n - i - 1))
      in
      if not (List.mem machine machines) then
        invalid_arg (strf "unsupported arch: '%s'" machine);
      let tune, features =
        List.partition_map
          (fun f ->
            match String.split_on_char '=' f with
            | [ "tune"; t ] -> Left t
            | _ -> Right f)
          fields
      in
      { machine; system; cpu; features; tune }
  | _ ->
      invalid_arg
        (strf
           "invalid arch string: '%s', expected '<arch>,<cpu>,[<feats>]' (eg. \
            'x86_64,znver2')"
           arch)

let has_feature a f =
  List.fold_left
    (fun on g -> if g = f then true else if g = "-" ^ f then false else on)
    false a.features

let win64 a = a.machine = "x86_64" && a.system = "windows"

(* AVX's features: each implies AVX, and disabling AVX disables them. *)
let avx = [ "avx"; "avx2"; "avx512f" ]

let registers a : Renderer.registers option =
  match a.machine with
  | "x86_64" ->
      let step on f = if f = "-avx" then false else on || List.mem f avx in
      let on = List.mem a.cpu [ "x86-64-v3"; "x86-64-v4" ] in
      let on = List.fold_left step on a.features in
      Some { count = 16; bytes = (if on then 32 else 16) }
  | "arm64" -> Some { count = 32; bytes = 16 }
  | "riscv64" when has_feature a "v" ->
      let widest bits =
        if has_feature a (strf "zvl%db" bits) then Some (bits / 8) else None
      in
      let bytes =
        Option.value (List.find_map widest [ 512; 256 ]) ~default:16
      in
      Some { count = 32; bytes }
  | _ -> None
