(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

open Ops
open Shape

let get_call_arg_uops call =
  List.filter (fun s -> addrspace s <> Some Dtype.Alu) (src_without_body call)

let call_value call v =
  let args = src_without_body call in
  match arg v with
  | Param { name = None; slot; _ } -> List.nth args slot
  | Param p -> (
      let binds s = is_bound_var s && expr s = expr v in
      match List.find_opt binds args with
      | Some b -> b
      | None -> replace v ~arg:(Param { p with slot = -1 }))
  | _ -> v

let call_values call = function
  | Int n -> Int n
  | Sym u ->
      let scalar v = op v = Op.Param && addrspace v = Some Dtype.Alu in
      let scalars = List.filter scalar (toposort ~calls:Skip u) in
      Sym
        (substitute ~calls:Skip ~pass:Once u
           (List.map (fun v -> (v, call_value call v)) scalars))

let get_call_kernel_args call prg =
  let args = src_without_body call in
  let value =
    match arg (nth prg 0) with
    | Kernel { split = Some s; _ } -> (
        (* A split program a queue launches runs one block, the whole loop. *)
        let iterations =
          match call_values call s.iterations with
          | Int n -> const (`Int (Bigint.of_int n))
          | Sym u -> u
        in
        fun v ->
          match arg v with
          | Param { slot; _ } when slot = s.lo -> const (`Int Bigint.zero)
          | Param { slot; _ } when slot = s.hi -> iterations
          | _ -> call_value call v)
    | _ -> call_value call
  in
  List.map
    (fun p ->
      match arg p with
      | Param { addrspace = Dtype.Alu; _ } -> value p
      | Param { slot; _ } -> List.nth args slot
      | _ -> invalid_arg "get_call_kernel_args: a parameter is no Param")
    (kernel_params prg)

let get_call_outs_ins call =
  let ast = body call in
  match (op ast, arg ast) with
  | Op.Program, Program p -> (p.outs, p.ins)
  | Op.Store, _ -> ([ 0 ], [ 1 ])
  | _ -> ([], [])

let bytes_of u = Sint.(numel u * Int (Dtype.itemsize (dtype u)))

let get_call_name ?(var_vals = []) call =
  let size u = Helpers.size_to_str (sym_infer (bytes_of u) var_vals) in
  let dev_str u =
    match device u with
    | Some d -> String.sub d 0 (min 7 (String.length d))
    | None -> ""
  in
  let args = get_call_arg_uops call in
  let ast = body call in
  match (op ast, arg (nth ast 0)) with
  | Op.Program, Kernel k -> k.name
  | Op.Store, _ ->
      Helpers.colored Helpers.Yellow
        (Printf.sprintf "copy %10s, %7s <- %-7s"
           (size (List.nth args 0))
           (dev_str (List.nth args 0))
           (dev_str (List.nth args 1)))
  | _ -> invalid_arg "get_call_name names programs and copies"

let estimate_uop call =
  let call = without_after call in
  let ast = body call in
  match op ast with
  | Op.Program -> (
      match arg (nth ast 0) with
      | Kernel { estimates = Some e; _ } ->
          let passed = call_values call in
          { ops = passed e.ops; lds = passed e.lds; mem = passed e.mem }
      | _ -> Renderer.Estimates.zero)
  | Op.Store ->
      let nbytes = bytes_of (nth call 1) in
      { Renderer.Estimates.zero with lds = nbytes; mem = nbytes }
  | _ -> Renderer.Estimates.zero
