(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let file = Filename.concat Tolk.Helpers.cache_dir "on_card.txt"

(* A bad address ends the work of the process that used it, and the GPU goes on.
   Any other loss may be a reset, which the next kernel would meet too. AMD's
   driver, CUDA and NVIDIA's driver each name it in what rig reports. *)
let bad_address =
  [ "memory fault"; "CUDA_ERROR_ILLEGAL_ADDRESS"; "FIFO_ERROR_MMU_ERR_FLT" ]

let is_bad_address why =
  let is_named name = Option.is_some (String.split_first ~sep:name why) in
  List.exists is_named bad_address

let rec make_dir dir =
  if not (Sys.file_exists dir) then begin
    make_dir (Filename.dirname dir);
    try Sys.mkdir dir 0o755 with Sys_error _ when Sys.file_exists dir -> ()
  end

(* Whether a test of this process has failed for a listing left behind. *)
let is_told = ref false

let refuse () =
  let why =
    Printf.sprintf
      "the kernel in %s never ended: its run was killed, or it stopped the \
       GPU. Delete the file once the GPU works"
      file
  in
  if !is_told then Windtrap.skip ~reason:why ();
  is_told := true;
  Windtrap.fail why

(* [f ()], or the end of the process once it has said why and done [act]. *)
let or_exit ~act f =
  try f ()
  with Rig.Lost (d, why) ->
    Printf.printf "%s was lost: %s\n%!" (Rig.name d) why;
    act why;
    Unix._exit 1

let between f =
  let act _ = print_endline "The suspect is the kernel launched before." in
  or_exit ~act f

let run ~listing f =
  make_dir (Filename.dirname file);
  let fd = Unix.openfile file [ O_RDWR; O_CREAT; O_CLOEXEC ] 0o600 in
  Fun.protect ~finally:(fun () -> Unix.close fd) @@ fun () ->
  (* Another process's kernel may be running. The lock ends with its process, so
     what the file still holds then is a kernel that did not end. *)
  Unix.lockf fd F_LOCK 0;
  if (Unix.fstat fd).st_size > 0 then refuse ();
  ignore (Unix.write_substring fd listing 0 (String.length listing) : int);
  let forget () = Unix.ftruncate fd 0 in
  match or_exit ~act:(fun why -> if is_bad_address why then forget ()) f with
  | x ->
      forget ();
      x
  (* These refuse a kernel before it is launched. Any other end keeps the
     listing, a time limit's too: the kernel may still run. *)
  | exception ((Invalid_argument _ | Failure _) as e) ->
      forget ();
      raise e
