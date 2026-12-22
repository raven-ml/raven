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
