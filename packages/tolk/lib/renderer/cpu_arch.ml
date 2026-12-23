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

(* Whether [a] reaches what level v3 of x86-64 brought: by its level, by one of
   the features [on], each of which implies it, and unless one of [off], which
   disable it, comes later. *)
let reaches a ~on ~off =
  let step reached f =
    if List.mem f off then false else reached || List.mem f on
  in
  let level = List.mem a.cpu [ "x86-64-v3"; "x86-64-v4" ] in
  List.fold_left step level a.features

(* [chains] is stated where it was timed: on x86_64, where a multiply-add takes
   4 cycles on each of 2 pipes, as on Intel's cores since Skylake. {!X86}'s
   table of latencies states those 4 cycles too. Without the instruction a
   function is called for each. LLVM's model of Neoverse V2 would give 16 on
   arm64 and its model of Apple's Cyclone 8; no core is chosen for riscv64. *)
let registers a : Renderer.registers option =
  match a.machine with
  | "x86_64" ->
      let avx =
        reaches a ~on:[ "avx"; "avx2"; "fma"; "avx512f" ] ~off:[ "-avx" ]
      and fma = reaches a ~on:[ "fma"; "avx512f" ] ~off:[ "-avx"; "-fma" ] in
      let bytes = if avx then 32 else 16 in
      Some { count = 16; bytes; chains = (if fma then Some (4 * 2) else None) }
  | "arm64" -> Some { count = 32; bytes = 16; chains = None }
  | "riscv64" when has_feature a "v" ->
      let widest bits =
        if has_feature a (strf "zvl%db" bits) then Some (bits / 8) else None
      in
      let bytes =
        Option.value (List.find_map widest [ 512; 256 ]) ~default:16
      in
      Some { count = 32; bytes; chains = None }
  | _ -> None
