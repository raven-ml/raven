open Windtrap

let stand_in lines =
  if Sys.win32 then skip ~reason:"a POSIX shell stands in for ldd" ();
  let dir = temp_dir () in
  Out_channel.with_open_gen [ Open_wronly; Open_creat ] 0o755
    (Filename.concat dir "ldd") (fun oc ->
      List.iter (fun l -> output_string oc (l ^ "\n")) ("#!/bin/sh" :: lines));
  setenv "PATH" (Some (dir ^ ":" ^ Sys.getenv "PATH"))

let states files =
  let line file =
    Printf.sprintf "echo '\t%s => %s (0x00007f0000000000)'"
      (Filename.basename file) file
  in
  stand_in (List.map line files)

let fails why = stand_in [ "echo " ^ Filename.quote why ^ " >&2"; "exit 1" ]
