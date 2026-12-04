(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* For test_unix's saves in a child whose files may not grow. [save_full PATH]
   saves an npy file of 64 KiB to PATH. [save_full PATH INNER] saves it to PATH
   and, from inside that save, to INNER, each write of the encoder going to
   PATH's sink, then INNER's. It prints the error the save of PATH returns, and
   exits with 1 if that save succeeds. *)

let () =
  let x = Nx.zeros Nx.uint8 [| 1 lsl 16 |] in
  let encode = Nx_io.Npy.encode x in
  let path = Sys.argv.(1) in
  let save =
    if Array.length Sys.argv = 2 then Nx_io_unix.save path encode
    else
      Nx_io_unix.save path @@ fun outer ->
      Nx_io_unix.save Sys.argv.(2) (fun inner ->
          encode (fun b ->
              outer b;
              inner b))
      |> Result.error_to_failure
  in
  match save with Ok () -> exit 1 | Error m -> print_string m
