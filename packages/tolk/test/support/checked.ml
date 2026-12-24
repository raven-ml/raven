(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

(* Whether an instruction has one of these mnemonics. *)
let is_one_of mnemonics u =
  let is_one code =
    List.mem (List.hd (String.split_on_char ' ' code)) mnemonics
  in
  Option.fold (Isa.code u) ~none:false ~some:is_one

(* A shift by a register with an [x], a move and a conditional one set none.
   What a call leaves in them is the function's to say. *)
let x86_flags =
  let sums = [ "add"; "sub"; "neg"; "imul"; "div"; "idiv" ] in
  let bits = [ "and"; "or"; "xor"; "shl"; "shr"; "sar" ] in
  let compares = [ "cmp"; "test"; "vucomiss"; "vucomisd" ] in
  is_one_of (("call" :: sums) @ bits @ compares)

let arm64_flags = is_one_of [ "cmp"; "fcmp" ]

let starts_with_one_of prefixes u =
  let starts code prefix = String.starts_with ~prefix code in
  Option.fold (Isa.code u) ~none:false ~some:(fun code ->
      List.exists (starts code) prefixes)

(* The instructions that write [scc], by AMD's manual. *)
let amd_flags = is_one_of (String.split_on_char '\n' Amd_manual.writes_scc)
let amd_together = starts_with_one_of [ "s_barrier_"; "v_wmma_" ]
let nvidia_together = starts_with_one_of [ "bar.sync"; "hmma." ]
let none = Fun.const false

let isa (r : Renderer.t) =
  match r.output with
  | Instructions isa -> isa
  | Source _ -> invalid_arg (r.name ^ " has no instruction set")

(* The instructions that set flags, and those that all threads run together. *)
let renderer (r : Renderer.t) =
  let sets_flags, together =
    match r.name with
    | "X86" -> (x86_flags, none)
    | "ARM64" -> (arm64_flags, none)
    (* It has no flags. *)
    | "RISCV64" -> (none, none)
    (* A compare writes a predicate, a register like others. *)
    | "NVIDIA" -> (none, nvidia_together)
    | "AMD" -> (amd_flags, amd_together)
    | name -> invalid_arg ("what sets the flags of " ^ name ^ " is not stated")
  in
  Renderer.variant ~name:"checked"
    ~isa:(Allocation.checked ~together ~sets_flags (isa r))
    r

let holding_few (r : Renderer.t) =
  let pace = Isa.Holds { latency = Fun.const 4; held = 8; starts = 2 } in
  Renderer.variant ~name:"holding few" ~isa:{ (isa r) with pace = Some pace } r
