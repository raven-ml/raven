(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external no_huge_pages : unit -> unit = "rig_bench_no_huge_pages"

let write path n =
  let chunk =
    String.init (min n (1 lsl 20)) (fun i -> Char.chr (1 + (i mod 255)))
  in
  let tmp, oc =
    Filename.open_temp_file ~temp_dir:(Filename.dirname path)
      ~mode:[ Open_binary ] "data-" ".part"
  in
  try
    let left = ref n in
    while !left > 0 do
      let k = min !left (String.length chunk) in
      Out_channel.output_substring oc chunk 0 k;
      left := !left - k
    done;
    Out_channel.close oc;
    Sys.rename tmp path
  with exn ->
    Out_channel.close_noerr oc;
    Sys.remove tmp;
    raise exn

(* Thumper forks its workers after the suite is built. They leave without
   running [at_exit], so the parent owns the directory across all rows. *)
let files () =
  let dir = Filename.temp_dir ~temp_dir:Filename.current_dir_name "rig-" "" in
  let path = Filename.concat dir in
  at_exit (fun () ->
      Array.iter (fun f -> Sys.remove (path f)) (Sys.readdir dir);
      Sys.rmdir dir);
  let data name n =
    let p = path name in
    if not (Sys.file_exists p) then write p n;
    p
  in
  let fresh name =
    let p = path name in
    if Sys.file_exists p then Sys.remove p;
    p
  in
  (data, fresh)
