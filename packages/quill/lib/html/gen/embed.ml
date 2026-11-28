(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Prints an OCaml module whose [files] are the files named on the command line:
   each path, without the [./] that dune writes before a file of the current
   directory, and the file's bytes. *)

let read file = In_channel.with_open_bin file In_channel.input_all

let () =
  print_string "let files =\n  [\n";
  for i = 1 to Array.length Sys.argv - 1 do
    let file = Sys.argv.(i) in
    let name =
      if String.starts_with ~prefix:"./" file then
        String.sub file 2 (String.length file - 2)
      else file
    in
    Printf.printf "    (%S, %S);\n" name (read file)
  done;
  print_string "  ]\n"
