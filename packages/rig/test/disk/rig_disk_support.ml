(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

external set_file_size : int -> int = "rig_disk_test_set_file_size"
external drop_pages : string -> int = "rig_disk_test_drop_pages"
external identified : string -> bool = "rig_disk_test_identified"
external hold_pool : unit -> unit = "rig_disk_test_hold_pool"
external pool_held : unit -> bool = "rig_disk_test_pool_held"
external release_pool : unit -> unit = "rig_disk_test_release_pool"

let max_descriptors = 64

(* A worker can die while testing a directory without read permission. *)
let rec remove path =
  match Unix.lstat path with
  | { st_kind = S_DIR; st_perm; _ } ->
      if st_perm land 0o700 <> 0o700 then Unix.chmod path 0o700;
      Array.iter (fun f -> remove (Filename.concat path f)) (Sys.readdir path);
      Unix.rmdir path
  | _ -> Unix.unlink path
  | exception Unix.Unix_error (ENOENT, _, _) -> ()

(* Windtrap starts workers by running the executable again. Nest their files
   under the runner's so it can remove them even if a worker is killed. *)
let dir =
  let key = "RIG_DISK_TEST_DIR" in
  let temp_dir =
    match Sys.getenv_opt key with
    | Some parent -> parent
    | None -> Filename.dirname Sys.executable_name
  in
  let temp_dir = Unix.realpath temp_dir in
  let d = Filename.temp_dir ~temp_dir "rig-disk-" "" in
  let owner = Unix.getpid () in
  at_exit (fun () -> if Unix.getpid () = owner then remove d);
  Unix.putenv key d;
  d
