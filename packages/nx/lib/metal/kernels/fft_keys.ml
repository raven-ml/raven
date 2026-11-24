(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* fft_keys prints the specialised steps' keys a plan may launch
   (Nx_metal.Fft.keys), a line each: the kernel's function, then its constants'
   values by index, separated by spaces. gen.py --sizes times a build of each,
   and fft_keys.txt is the list as committed. *)

let () =
  List.iter
    (fun (k, cs) ->
      print_string (Nx_metal.Kernels.name k);
      Array.iter (fun v -> Printf.printf " %d" v) cs;
      print_newline ())
    (Nx_metal.Fft.keys ())
