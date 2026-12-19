(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The host's processor

   An x86-64 host's arch is the highest level of the x86-64 psABI (§3.1.1,
   table "Micro-Architecture Levels") whose features its processor reports,
   each level's and those of the levels below it, which it includes. "Levels
   x86-64-v3 and x86-64-v4 are only available if the corresponding features
   have been fully enabled", so theirs count the registers' state the system
   saves, as XCR0 states it: XMM and YMM for v3 (Intel SDM vol. 1, §14.3),
   with opmask and ZMM for v4 (§15.2). "Any program can expect that an x86-64
   processor implements the baseline features", so a host is at least
   x86-64. A processor of a level the table lacks states the highest it
   has. CPUID's bits are those the SDM's detection procedures name (vol. 1,
   chapters 5 and 12 to 15; vol. 2A, CMPXCHG8B/CMPXCHG16B).

   The level is followed by each feature of [extensions] the processor has past
   it, as an arm64 arch is by its own: "x86-64-v3+avxvnni". A feature takes the
   registers of a level, and is stated from that level up.

   An arm64 host's arch is "arm64" followed by each optional feature the
   system states, after a "+" and in lexicographic order, with the names of
   ACLE's "Function Multi Versioning" ("Mapping"), whose mangling says
   "feature names are appended in lexicographic order": "arm64+fp16" on an
   M1.

   A riscv64 host's arch is "riscv64", the base RV64GC that Linux's programs
   take, followed likewise by each extension the system states and kernels use,
   under the name the ISA manual gives it. An extension that another includes is
   stated with it, so that a processor's features contain those of any code it
   runs: zfh includes zfhmin, zvfh includes zvfhmin and zfhmin, and v, whose
   registers hold 128 bits or more, has zvl256b, zvl512b and so on up to what
   they hold.

   Another host's arch is its instruction set's name (rig_processor.c), as
   "ppc64le". *)

external instruction_set_here : unit -> string = "caml_rig_instruction_set"
external arm64_fp16 : unit -> bool = "caml_rig_arm64_fp16"

type words = {
  ecx1 : int;
  ebx7 : int;
  ecx7 : int;
  eax7_1 : int;
  ecx81 : int;
  xcr0 : int;
}

external x86_words : unit -> words = "caml_rig_x86_words"
external riscv64_words : unit -> int * int = "caml_rig_riscv64_words"

(* A feature, by the word and bit that state it. *)
type feature =
  | Ecx1 of int
  | Ebx7 of int
  | Ecx7 of int
  | Eax7_1 of int
  | Ecx81 of int
  | Xcr0 of int

let has w = function
  | Ecx1 b -> (w.ecx1 lsr b) land 1 = 1
  | Ebx7 b -> (w.ebx7 lsr b) land 1 = 1
  | Ecx7 b -> (w.ecx7 lsr b) land 1 = 1
  | Eax7_1 b -> (w.eax7_1 lsr b) land 1 = 1
  | Ecx81 b -> (w.ecx81 lsr b) land 1 = 1
  | Xcr0 b -> (w.xcr0 lsr b) land 1 = 1

let baseline = "x86-64"

(* The levels above the baseline, in order, with the features each adds. *)
let table =
  [
    ( "x86-64-v2",
      [
        Ecx1 13 (* CMPXCHG16B *);
        Ecx81 0 (* LAHF-SAHF *);
        Ecx1 23 (* POPCNT *);
        Ecx1 0 (* SSE3 *);
        Ecx1 19 (* SSE4_1 *);
        Ecx1 20 (* SSE4_2 *);
        Ecx1 9 (* SSSE3 *);
      ] );
    ( "x86-64-v3",
      [
        Ecx1 28 (* AVX *);
        Ebx7 5 (* AVX2 *);
        Ebx7 3 (* BMI1 *);
        Ebx7 8 (* BMI2 *);
        Ecx1 29 (* F16C *);
        Ecx1 12 (* FMA *);
        Ecx81 5 (* LZCNT *);
        Ecx1 22 (* MOVBE *);
        Ecx1 27 (* OSXSAVE *);
        Xcr0 1 (* XMM state *);
        Xcr0 2 (* YMM state *);
      ] );
    ( "x86-64-v4",
      [
        Ebx7 16 (* AVX512F *);
        Ebx7 30 (* AVX512BW *);
        Ebx7 28 (* AVX512CD *);
        Ebx7 17 (* AVX512DQ *);
        Ebx7 31 (* AVX512VL *);
        Xcr0 5 (* opmask state *);
        Xcr0 6 (* upper halves of ZMM0-15 *);
        Xcr0 7 (* ZMM16-31 *);
      ] );
  ]

let x86_levels = baseline :: List.map fst table

(* The features past the levels, in lexicographic order, each with the level
   whose registers it takes (Intel SDM vol. 1, §14.3.2 and §15.4) and its
   bit. *)
let extensions =
  [ ("avx512vnni", "x86-64-v4", Ecx7 11); ("avxvnni", "x86-64-v3", Eax7_1 4) ]

let x86_arch w =
  let rec highest levels = function
    | (next, features) :: above when List.for_all (has w) features ->
        highest (next :: levels) above
    | _ -> levels
  in
  let levels = highest [ baseline ] table in
  let stated (name, level, feature) =
    if List.mem level levels && has w feature then Some name else None
  in
  String.concat "+" (List.hd levels :: List.filter_map stated extensions)

(* Each extension past RV64GC and V, the bit of RISCV_HWPROBE_KEY_IMA_EXT_0 that
   states it (Linux, Documentation/arch/riscv/hwprobe.rst) and those it
   includes. *)
let riscv64_extensions =
  [
    ("zba", 3, []);
    ("zbb", 4, []);
    ("zfh", 27, [ "zfhmin" ]);
    ("zfhmin", 28, []);
    ("zvfh", 30, [ "zfhmin"; "zvfhmin" ]);
    ("zvfhmin", 31, []);
  ]

let riscv64_arch ~extensions ~vector_bytes =
  let v = if vector_bytes > 0 then [ "v" ] else [] in
  let stated (name, bit, included) =
    let of_v = String.starts_with ~prefix:"zv" name in
    let has = (extensions lsr bit) land 1 = 1 in
    if has && ((not of_v) || v <> []) then name :: included else []
  in
  let rec lengths bits =
    if bits > 8 * vector_bytes then []
    else Printf.sprintf "zvl%db" bits :: lengths (2 * bits)
  in
  let features = v @ List.concat_map stated riscv64_extensions @ lengths 256 in
  String.concat "+" ("riscv64" :: List.sort_uniq String.compare features)

let parts arch =
  let named = String.split_on_char '+' arch in
  let name = List.hd named and features = List.tl named in
  match List.find_index (String.equal name) x86_levels with
  | Some level -> Some ("x86_64", level, features)
  | None when name = "arm64" || name = "riscv64" -> Some (name, 0, features)
  | None -> None

let instruction_set arch =
  match parts arch with Some (isa, _, _) -> isa | None -> arch

(* "The levels are cumulative" (x86-64 psABI, §3.1.1), and code runs where its
   "dependent features are all available" (ACLE, "Function Multi Versioning",
   "Selection"). *)
let runs ~arch code =
  match (parts arch, parts code) with
  | Some (isa, level, has), Some (isa', level', needs) ->
      isa = isa' && level' <= level
      && List.for_all (fun f -> List.mem f has) needs
  | _ -> arch = code

let host_arch =
  match instruction_set_here () with
  | "x86_64" -> x86_arch (x86_words ())
  | "arm64" when arm64_fp16 () -> "arm64+fp16"
  | "riscv64" ->
      let extensions, vector_bytes = riscv64_words () in
      riscv64_arch ~extensions ~vector_bytes
  | isa -> isa
