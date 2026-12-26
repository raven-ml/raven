(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let strf = Printf.sprintf

type t = {
  machine : string;
  system : string;
  cpu : string;
  named : string list;
  features : string list;
  tune : string list;
}

let machines = [ "x86_64"; "arm64"; "riscv64" ]

(* The extensions that a letter of an instruction set's name stands for (the
   RISC-V ISA manual, "ISA Extension Naming Conventions"). [g] has Zicsr and
   Zifencei too, which no kernel uses. *)
let of_letter = function
  | 'g' -> Some [ "i"; "m"; "a"; "f"; "d" ]
  | 'b' -> Some [ "zba"; "zbb"; "zbs" ]
  | ('i' | 'm' | 'a' | 'f' | 'd' | 'q' | 'c' | 'v' | 'h') as c ->
      Some [ String.make 1 c ]
  | _ -> None

(* The extensions that a part of such a name spells, between underscores: one of
   a longer name, or one or more letters. *)
let of_part part =
  match List.of_seq (String.to_seq part) with
  | [] | [ ('z' | 's' | 'x') ] -> None
  | ('z' | 's' | 'x') :: _ -> Some [ part ]
  | letters ->
      let extensions = List.map of_letter letters in
      if List.for_all Option.is_some extensions then
        Some (List.concat_map Option.get extensions)
      else None

(* The extensions that [name] spells: [rv64], then parts, the first with [i] or
   [g] first. [None] if it is no such name. *)
let of_isa name =
  let is_isa =
    List.exists
      (fun prefix -> String.starts_with ~prefix name)
      [ "rv64i"; "rv64g" ]
  in
  if not is_isa then None
  else
    let parts = String.split_on_char '_' (String.drop_first 4 name) in
    let extensions = List.map of_part parts in
    if List.for_all Option.is_some extensions then
      Some (List.concat_map Option.get extensions)
    else None

(* Each profile as an instruction set's name, of the extensions past RV64GC that
   it requires and kernels use ("RISC-V Profiles", "RVA23 Profiles"). *)
let profiles =
  [
    ("rva20u64", "rv64gc");
    ("rva22u64", "rv64gcb_zfhmin");
    ("rva23u64", "rv64gcbv_zfhmin_zvfhmin");
  ]

(* What the processor's name [cpu] says of a riscv64 one's extensions. *)
let named_extensions arch cpu =
  let name =
    if cpu = "native" then "rv64g"
    else Option.value (List.assoc_opt cpu profiles) ~default:cpu
  in
  match of_isa name with
  | Some extensions -> extensions
  | None ->
      invalid_arg
        (strf
           "invalid arch string: '%s', expected after 'riscv64,' native, a \
            profile (%s) or an instruction set: rv64g or rv64i, letters, and \
            longer names after underscores, in lower case and without versions \
            (eg. 'rv64gcv_zba')"
           arch
           (String.concat ", " (List.map fst profiles)))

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
      let named =
        if machine = "riscv64" then named_extensions arch cpu else []
      in
      { machine; system; cpu; named; features; tune }
  | _ ->
      invalid_arg
        (strf
           "invalid arch string: '%s', expected '<arch>,<cpu>,[<feats>]' (eg. \
            'x86_64,znver2')"
           arch)

let has_feature a f =
  List.fold_left
    (fun on g -> if g = f then true else if g = "-" ^ f then false else on)
    (List.mem f a.named) a.features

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
      let has = has_feature a in
      let bytes =
        if has "zvl1024b" || has "zvl512b" then 64
        else if has "zvl256b" then 32
        else 16
      in
      Some { count = 32; bytes; chains = None }
  | _ -> None
