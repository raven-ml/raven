(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external set_file_size : int -> int = "rig_disk_test_set_file_size"
external drop_pages : string -> int = "rig_disk_test_drop_pages"
external identified : string -> bool = "rig_disk_test_identified"
external fault_runs : bool -> float -> unit = "rig_disk_test_fault_reads"

let fault_reads ~wait = fault_runs true wait
let restore_reads () = fault_runs false 0.

external hold_pool : unit -> unit = "rig_disk_test_hold_pool"
external pool_held : unit -> bool = "rig_disk_test_pool_held"
external release_pool : unit -> unit = "rig_disk_test_release_pool"

let max_descriptors = 64

let exe =
  let e = Sys.executable_name in
  if Filename.is_relative e then Filename.concat (Sys.getcwd ()) e else e

let root = Filename.dirname exe
let owner = Unix.getpid ()
let dir = Filename.concat root (Printf.sprintf "files-%d" owner)

let clear d =
  Array.iter (fun f -> Sys.remove (Filename.concat d f)) (Sys.readdir d)

(* Only ESRCH proves that a directory's owner is gone. *)
let gone pid =
  match Unix.kill pid 0 with
  | () -> false
  | exception Unix.Unix_error (ESRCH, _, _) -> true
  | exception _ -> false

(* A signal or timeout can leave a worker's files behind. Two workers can try to
   remove the same directory at once. *)
let sweep name =
  match Scanf.sscanf_opt name "files-%d%!" Fun.id with
  | Some pid when gone pid -> (
      let d = Filename.concat root name in
      try
        clear d;
        Sys.rmdir d
      with Sys_error _ -> ())
  | _ -> ()

let own_dir () =
  Array.iter sweep (Sys.readdir root);
  if Sys.file_exists dir then clear dir else Sys.mkdir dir 0o755;
  at_exit (fun () ->
      if Unix.getpid () = owner then begin
        clear dir;
        Sys.rmdir dir
      end)
