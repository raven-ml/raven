(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let children_of pid =
  let pid = string_of_int pid in
  match Unix.open_process_args_in "pgrep" [| "pgrep"; "-P"; pid |] with
  | exception Unix.Unix_error _ -> Windtrap.skip ~reason:"pgrep does not run" ()
  | ic -> (
      let listed = In_channel.input_all ic in
      match Unix.close_process_in ic with
      | WEXITED (0 | 1) ->
          List.sort compare
            (List.filter_map int_of_string_opt
               (String.split_on_char '\n' listed))
      | _ -> Windtrap.skip ~reason:"pgrep failed" ())

let children () = children_of (Unix.getpid ())

let idle_workers () =
  let workers = children () in
  Windtrap.(not_equal (list int) ~msg:"workers" [] workers);
  workers

let kill_children () =
  List.iter
    (fun pid ->
      Unix.kill pid Sys.sigkill;
      ignore (Unix.waitpid [] pid))
    (children ())

external forbid : unit -> unit = "tolk_test_forbid_spawn"

(* A worker whose parent dies *)

external openat_number : unit -> int option = "tolk_test_openat_number"

(* The temporary directory of worker [pid], its program's second argument, as
   Linux's /proc/PID/cmdline lists them. *)
let temp_of pid =
  let cmdline = Printf.sprintf "/proc/%d/cmdline" pid in
  match In_channel.with_open_bin cmdline In_channel.input_all with
  | s -> (
      match String.split_on_char '\000' s with
      | _ :: _ :: temp :: _ -> Some temp
      | _ -> None)
  | exception Sys_error _ -> None

(* Whether process [pid] has ended: there is none, or it waits for its parent to
   collect it (Linux's /proc says so). *)
let ended pid =
  match Unix.kill pid 0 with
  | exception Unix.Unix_error (ESRCH, _, _) -> true
  | () -> (
      let stat = Printf.sprintf "/proc/%d/stat" pid in
      match In_channel.with_open_bin stat In_channel.input_all with
      | exception Sys_error _ -> true
      | s -> (
          match String.rindex_opt s ')' with
          | Some i -> i + 2 < String.length s && s.[i + 2] = 'Z'
          | None -> false))

(* Returns once process [pid] has ended, asking every millisecond: no clock
   decides, and WINDTRAP_TIMEOUT ends a wait for an end that never comes. *)
let rec until_ended pid =
  if not (ended pid) then begin
    Unix.sleepf 0.001;
    until_ended pid
  end

(* The holder inherits the parent's end of the worker's input. Tell the test its
   pid and hold that input open until the test closes its socket. *)
let hold peer =
  let line = Printf.sprintf "%d\n" (Unix.getpid ()) in
  if Unix.write_substring peer line 0 (String.length line) <> String.length line
  then Unix._exit 1;
  let byte = Bytes.create 1 in
  let rec wait () =
    match Unix.read peer byte 0 1 with
    | exception Unix.Unix_error (EINTR, _, _) -> wait ()
    | _ -> Unix._exit 0
  in
  wait ()

let run_parent peer start compile =
  (try
     start ();
     if Unix.fork () = 0 then hold peer;
     Unix.close peer;
     compile ()
   with _ -> ());
  Unix._exit 0

(* A failed compile may already have ended the parent. Check that it is still
   our child before signalling it, even on a skip during discovery. *)
let stop parent =
  let rec wait flags =
    try Unix.waitpid flags parent
    with Unix.Unix_error (EINTR, _, _) -> wait flags
  in
  match wait [ WNOHANG ] with
  | 0, _ ->
      Unix.kill parent Sys.sigkill;
      Some (snd (wait []))
  | _, status -> Some status
  | exception Unix.Unix_error (ECHILD, _, _) -> None

let parent_death ~start ~compile during =
  let open Windtrap in
  flush_all ();
  let socket, peer = Unix.socketpair ~cloexec:true PF_UNIX SOCK_STREAM 0 in
  let parent =
    match Unix.fork () with
    | exception e -> (
        Unix.close socket;
        Unix.close peer;
        match e with
        | Invalid_argument _ -> skip ~reason:"no fork here" ()
        | _ -> raise e)
    | 0 ->
        Unix.close socket;
        run_parent peer start compile
    | pid -> pid
  in
  let input = Unix.in_channel_of_descr socket in
  Fun.protect ~finally:(fun () ->
      In_channel.close_noerr input;
      ignore (stop parent))
  @@ fun () ->
  Unix.close peer;
  let holder =
    require_some ~msg:"the forked process"
      (Option.bind (In_channel.input_line input) int_of_string_opt)
  in
  let workers = List.filter (fun pid -> pid <> holder) (children_of parent) in
  not_equal (list int) ~msg:"the parent's workers" [] workers;
  let temps = List.filter_map temp_of workers in
  during ~parent ~workers ~temps @@ fun () ->
  (match stop parent with
  | Some (Unix.WSIGNALED signal) -> equal int Sys.sigkill signal
  | _ -> fail "the compile returned instead of waiting on the FIFO");
  List.iter until_ended workers;
  equal ~msg:"the forked process has ended" bool false (ended holder);
  not_equal (list string) ~msg:"their temporary directories" [] temps;
  equal (list string) ~msg:"their temporary directories" []
    (List.filter Sys.file_exists temps)
