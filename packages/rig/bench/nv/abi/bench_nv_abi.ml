(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What a driver and a compiler do with NVIDIA's cubins, on the last kernel of a
   cubin of 128 kernels. [cubin/elf-of-string] reads the ELF object alone: the
   floor of [cubin/of-string]. *)

module Abi = Rig_nv_abi

(* The suite's fixture, made by test/nv/abi/fixtures/gen.sh. *)

let cubin_bytes =
  In_channel.with_open_bin "../../../test/nv/abi/fixtures/many_sm89.cubin"
    In_channel.input_all

let of_string obj () =
  match Abi.Cubin.of_string obj with Ok c -> c | Error e -> failwith e

let cubin = of_string cubin_bytes ()

(* The last kernel, behind every other one. *)
let name = List.nth (Abi.Cubin.kernels cubin) 127

let cubin_group =
  let base = 0x10_0000_0000 in
  Thumper.group "cubin"
    [
      Thumper.bench "of-string/nv-128-kernels" (of_string cubin_bytes);
      Thumper.bench "elf-of-string/nv-128-kernels" (fun () ->
          Rig_elf.of_string ~align:128 cubin_bytes);
      Thumper.bench "kernel/last-of-128" (fun () ->
          Abi.Cubin.kernel (Thumper.black_box cubin) name);
      Thumper.bench "patches/128-relocations" (fun () ->
          Abi.Cubin.patches (Thumper.black_box cubin) ~base);
    ]

let () = exit (Thumper.run "rig_nv_abi" [ cubin_group ])
