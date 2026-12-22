(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

type ('operand, 'code) calls = {
  arguments : int list;
  call : ('operand, 'code) Listing.row;
  address : int;
  written : int list;
}

(* The call [u] of a function at an address, if a kernel makes such a call. *)
let called c ~general ~pointer u =
  let fixed n = Isa.one_of [ Isa.reg n ] in
  let in_place n x =
    let x = if Selection.in_memory x then pointer x else cast x Dtype.Int64 in
    Isa.copy ~reg:(fixed n) (general x)
  in
  let is_held x =
    Selection.(in_memory x || is_bool x) || Dtype.is_int (dtype x)
  in
  match (arg (body u), src_without_body u) with
  | Native { code = Address; _ }, f :: args
    when dtype u = Dtype.Void
         && List.for_all is_held args
         && List.compare_lengths args c.arguments <= 0 ->
      let places = List.take (List.length args) c.arguments in
      let regs = List.map fixed (c.address :: c.written) in
      let srcs = in_place c.address f :: List.map2 in_place places args in
      Some (group [ Lines.ins ~regs Dtype.Int64 c.call srcs ])
  | _ -> None

let own c ~general ~pointer u =
  match op u with
  | Op.Param ->
      let n = List.nth c.arguments (param_arg_of u).slot in
      Some (Isa.copy (Isa.reg n))
  (* An address reads it by its label. *)
  | Op.Binary -> Some u
  (* A workgroup of the host is one thread, which waits for no other. *)
  | Op.Barrier -> Some (group (src u))
  | Op.Call -> called c ~general ~pointer u
  | _ -> None

let asm ~machine assemble _ lines =
  Rig_elf.of_code ~machine ~symbol:Compiled_text.symbol (assemble lines)

let renderer ~name ~registers ~extra_matcher ~fma ~isa ~print target =
  let computes_vectors = Option.is_some registers in
  Renderer.v ~name ?registers
    ~private_max:(Renderer.host_stack * 3 / 4)
    ~supports_float4:computes_vectors
    ~vector_lanes:(if computes_vectors then max_int else 1)
    ~has_local:false ~local_threads_max:1 ~simd_threads:1
    ~global_max:[ 1; 0; 0 ] ~launch_members:1 ~packed_args:true ~extra_matcher
    ~code_for_op:Lines.code_for_op
    ~native:(fun dt -> not (Dtype.mem dt Dtype.fp8s))
    ~fma
    ~compiler:(Renderer.Compiler.none name)
    ~isa ~render:print target
