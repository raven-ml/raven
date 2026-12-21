(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let invalid_argf fmt = Printf.ksprintf invalid_arg fmt

exception Missing of string

let register g name =
  match Register.find g ("reg" ^ name) with
  | Some r -> r
  | None -> raise (Missing name)

let address g name = Register.address g (register g name)

let set g name fields =
  let r = register g name in
  Pm4.set_reg (Register.address g r) [ Packet.Dword (Register.encode r fields) ]

let write g name ws = Pm4.set_reg (address g name) ws

(* GFX9 names a shader array SH, and GFX10 on SA. *)
let grbm (g : Gpu.t) ?se ?sa ?instance () =
  let major, _, _ = g.gc in
  let array = if major = 9 then "sh" else "sa" in
  let index name = function
    | Some i -> [ (name ^ "_index", i) ]
    | None -> [ (name ^ "_broadcast_writes", 1) ]
  in
  set g "GRBM_GFX_INDEX"
    (index "instance" instance @ index "se" se @ index array sa)

let guard fn (g : Gpu.t) f =
  try f ()
  with Missing r ->
    let a, b, c = g.gc in
    invalid_argf "%s: GC %d.%d.%d has no reg%s" fn a b c r
