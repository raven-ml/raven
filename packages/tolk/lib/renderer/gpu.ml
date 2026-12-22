(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type index = Thread of int | Block of int

let index u =
  match Ops.arg u with
  | Ops.String "lidx0" -> Thread 0
  | String "lidx1" -> Thread 1
  | String "lidx2" -> Thread 2
  | String "gidx0" -> Block 0
  | String "gidx1" -> Block 1
  | String "gidx2" -> Block 2
  | _ -> invalid_arg "an index of no axis of a launch"

let layout = Renderer.Tiny_elf.layout

let places sink =
  let params = (Shape.program_info_of_sink sink).params in
  let slot p = (Ops.param_arg_of p).slot in
  let place p (at, _) = (slot p, at) in
  let placed = List.map2 place params (layout params) in
  fun p -> List.assoc (slot p) placed

let argument_sizes prg =
  List.map (fun (_, dt) -> Dtype.itemsize dt) (layout (Shape.kernel_params prg))

let reserve (ctx : Isa.linear_ctx) bytes =
  let at = Helpers.round_up ctx.stack_size (min 16 (Isa.block bytes)) in
  ctx.stack_size <- at + bytes;
  at

(* Operations *)

let code_for_op =
  let is_made (o, _) = Op.(List.mem o [ Truncdiv; Truncmod; Fdiv; Sqrt ]) in
  List.filter (Fun.negate is_made) Lines.code_for_op

(* Seeds *)

type seed = Reciprocal | Reciprocal_sqrt

let reciprocal = "reciprocal"
let reciprocal_sqrt = "reciprocal sqrt"

let seeds =
  let named name x = Ops.ins ~dtype:(Ops.dtype x) x name [] in
  {
    Renderer.reciprocal = named reciprocal;
    reciprocal_sqrt = named reciprocal_sqrt;
  }

let seed u =
  match (Isa.code u, Ops.src_without_body u) with
  | Some name, [ x ] when name = reciprocal -> Some (Reciprocal, x)
  | Some name, [ x ] when name = reciprocal_sqrt -> Some (Reciprocal_sqrt, x)
  | _ -> None
