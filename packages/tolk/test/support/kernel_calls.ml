(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Tolk

(* Targets *)

let target ?(arch = "x86_64,x86-64") device renderer =
  { Helpers.Target.empty with device; renderer; arch }

let clang = target "CPU" ""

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

(* Storage *)

let storage ?(device = "CPU") ?(dtype = Dtype.Float32) n =
  Ops.new_buffer device n dtype

(* Settings *)

let plain f = Setting.context [ B (Setting.no_color, true) ] f
