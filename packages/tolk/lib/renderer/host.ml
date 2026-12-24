(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Ops

type ('operand, 'code) calls = {
  arguments : int list;
  call : ('operand, 'code) Listing.row;
  call_code : ('operand, 'code) Listing.row;
  address : int;
  written : int list;
}

(* The call [u] of a function at an address or of a program, if a kernel makes
   such a call. *)
let called c ~general ~pointer u =
  let fixed n = Isa.one_of [ Isa.reg n ] in
  let in_place n x =
    let x = if Selection.in_memory x then pointer x else cast x Dtype.Int64 in
    Isa.copy ~reg:(fixed n) (general x)
  in
  let is_held x =
    Selection.(in_memory x || is_bool x) || Dtype.is_int (dtype x)
  in
  let call row f args =
    if
      dtype u = Dtype.Void
      && List.for_all is_held args
      && List.compare_lengths args c.arguments <= 0
    then
      let places = List.take (List.length args) c.arguments in
      let regs = List.map fixed (c.address :: c.written) in
      let srcs = f :: List.map2 in_place places args in
      Some (group [ Lines.ins ~regs Dtype.Int64 row srcs ])
    else None
  in
  match (arg (body u), src_without_body u) with
  | Native { code = Address; _ }, f :: args ->
      call c.call (in_place c.address f) args
  | Program _, [] -> Some u
  | Program _, args -> call c.call_code (Lines.code_of u) args
  | _ -> None

let as_c = "MACHINE_CODE=0"

let own c ~general ~pointer u =
  match op u with
  | Op.Param ->
      let n = List.nth c.arguments (param_arg_of u).slot in
      Some (Isa.copy (Isa.reg n))
  (* An address reads it by its label. *)
  | Op.Binary -> Some u
  (* A workgroup of the host is one thread, which waits for no other and whose
     shared memory is its own: no two buffers have one slot. *)
  | Op.Barrier -> Some (group (src u))
  | Op.Buffer ->
      let p = { (param_arg_of u) with addrspace = Private } in
      Some (replace u ~arg:(Param p))
  | Op.Call -> called c ~general ~pointer u
  | _ -> None

let asm ~machine assemble _ lines =
  Rig_elf.of_code ~machine ~symbol:Renderer.symbol (assemble lines)

let extra_matcher ~emulated ~own ~shifts ~split =
  let is_native dt = not (Dtype.mem dt emulated) in
  let native =
    List.filter is_native Dtype.[ Float16; Bfloat16; Float32; Float64 ]
  in
  let on u f = Pattern_matcher.rule u (fun m -> f (m "u")) in
  let negation = Upat.op ~dtype:emulated ~name:"u" Op.Neg in
  let bits = Upat.op ~dtype:native ~name:"u" Op.Bitcast in
  let operation = Upat.v ~op:Op.Set.elementwise ~name:"u" () in
  Pattern_matcher.concat
    [
      Pattern_matcher.v (fun () ->
          [
            on negation (fun u -> Some (Selection.negate_bits u));
            on bits Selection.negation_of_bits;
          ]);
      own;
      shifts;
      Decomp_dtype.create_non_native_float_pats emulated;
      Decomp_dtype.pm_manual_bf16_cast;
      Pattern_matcher.v (fun () -> [ on operation split ]);
      Selection.pm_stacked_lanes;
    ]

let renderer ~name ~registers ~extra_matcher ~fma ~isa ~print target =
  let computes_vectors = Option.is_some registers in
  Renderer.v ~name ?registers
    ~private_max:(Renderer.host_stack * 3 / 4)
    ~supports_float4:computes_vectors
    ~vector_lanes:(if computes_vectors then max_int else 1)
    ~has_local:false ~local_threads_max:1 ~simd_threads:1
    ~global_max:[ 1; 0; 0 ] ~packed_args:true ~extra_matcher
    ~operations:Lines.operations
    ~native:(fun dt -> not (Dtype.mem dt Dtype.fp8s))
    ~fma ~render:print ~output:(Instructions isa) target
