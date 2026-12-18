(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What a driver and a compiler do with AMD's code objects, on one kernel of a
   code object of 128 kernels. *)

open Rig_amd_abi

(* The suite's fixture, made by test/amd/abi/fixtures/gen.sh. *)

let code_object =
  In_channel.with_open_bin "../../../test/amd/abi/fixtures/many_gfx1201.hsaco"
    In_channel.input_all

let of_string obj () =
  match Code_object.of_string obj with Ok co -> co | Error e -> failwith e

(* The last kernel, behind every other one. *)
let co = of_string code_object ()
let name = List.nth (Code_object.kernels co) 127

let code =
  Thumper.group "code-object"
    [
      Thumper.bench "of-string/amd-128-kernels" (of_string code_object);
      Thumper.bench "kernel/last-of-128" (fun () ->
          Code_object.kernel (Thumper.black_box co) name);
    ]

let () = exit (Thumper.run "rig_amd_abi" [ code ])
