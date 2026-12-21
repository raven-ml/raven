(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The path in a bytecode program, whose stubs are linked in: on every system
   each external of the path has its stub, or the program does not link. *)

open Windtrap

let no_pci =
  test "a machine without /sys/bus/pci has no AMD GPU" @@ fun () ->
  let root = temp_dir ~prefix:"rig-amdgpu-byte" () in
  equal (result int string) (Ok 0) (Rig_amd_amdgpu.count_under ~root)

let () = exit @@ run "rig_amd_amdgpu bytecode" [ no_pci ]
