(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

(* Targets *)

let target ?(arch = "x86_64,x86-64") device renderer =
  { Helpers.Target.empty with device; renderer; arch }

let target_of_string s =
  let no_target () = invalid_arg (Printf.sprintf "%S is no target" s) in
  let place, rest =
    match String.split_on_char '+' s with
    | [ rest ] -> ("", rest)
    | [ place; rest ] -> (place, rest)
    | _ -> no_target ()
  in
  let fields n s =
    let fields = String.split_on_char ':' s in
    if List.compare_length_with fields n > 0 then no_target ()
    else fun i -> Option.value (List.nth_opt fields i) ~default:""
  in
  let place = fields 2 place and field = fields 3 rest in
  {
    Helpers.Target.empty with
    interface = place 0;
    indices = place 1;
    device = field 0;
    renderer = field 1;
    arch = field 2;
  }

let clang = target "CPU" "CLANG"

let uncompiled =
  Renderer.with_compiler (Renderer.Compiler.v Fun.id) (Cstyle.clang clang)

(* Kernels *)

let buffer ?(dtype = Dtype.Float32) slot n =
  Shape.param ~shape:[ Int n ] slot dtype

let map_kernel ?(name = "map") ?(beam = 0) ?(n = 4) ?(src = 1) f =
  let out = buffer 0 n and inp = buffer src n in
  let i = Ops.range ~axis_type:Weak (Int n) [ 0 ] in
  let store = Ops.store (Ops.index out [ i ]) (f (Ops.index inp [ i ])) in
  Ops.sink ~kernel:(Ops.kernel_info ~name ~beam ()) [ Ops.end_ store [ i ] ]

let plus_one = map_kernel (fun x -> Ops.add x (Ops.float ~dtype:Float32 1.))
let program kernel = Codegen.to_program kernel uncompiled

let copy_call dst src =
  let body = Shape.store (Shape.param_like dst 0) (Shape.param_like src 1) in
  Ops.call body [ dst; src ]

(* Storage *)

let storage ?(device = "CPU") ?(dtype = Dtype.Float32) n =
  Ops.new_buffer device n dtype

(* Settings *)

let plain f = Setting.context [ B (Setting.no_color, true) ] f
