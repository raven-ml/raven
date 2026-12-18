(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Running the quill command and checking that it stops its child. *)

open Windtrap

let beside name =
  Filename.concat (Unix.realpath (Filename.dirname Sys.executable_name)) name

let exe = beside "../../bin/quill/main.bc.exe"

let start ?runner command file stdout stderr =
  let args =
    match runner with
    | None -> [ file ]
    | Some path -> [ "--runner"; path; file ]
  in
  Unix.create_process exe
    (Array.of_list (exe :: command :: args))
    Unix.stdin stdout stderr

(* Stand in for a runner before its first reply or for dune building it.
   Removing the marker lets the child exit even if quill left it running. With
   [AGAIN] set, the child, told to stop, stops quill again and takes a second to
   exit. *)
let waiting dir name =
  let exe = Filename.concat dir name in
  Out_channel.with_open_bin exe (fun oc ->
      output_string oc
        {|#!/bin/sh
case "${0##*/}:$1" in
dune:installed-libraries) echo "known (version: 1.0)" ;;
dune:build|runner:*)
  [ -z "$AGAIN" ] || trap 'kill -TERM $PPID; /bin/sleep 1; exit' TERM
  echo $$ > "$MARKER"; while [ -e "$MARKER" ]; do :; done ;;
esac
|});
  Unix.chmod exe 0o755;
  setenv "MARKER" (Some (Filename.concat dir "pid"));
  exe

let waiting_build dir =
  let cache = Filename.concat dir "cache" in
  ignore (waiting dir "dune");
  setenv "PATH" (Some dir);
  setenv "XDG_CACHE_HOME" (Some cache);
  cache

(* A bare cell has no Unix module. Its shell sees the runner as its parent.
   Publish the pid atomically. If the test fails, Windtrap removes the notebook
   directory and releases the loop without signalling a pid quill may already
   have reaped. *)
let loop =
  if Sys.win32 then "while true do () done"
  else
    {|if Sys.command "echo $PPID > pid.tmp" <> 0 then failwith "runner pid";
      Sys.rename "pid.tmp" "pid";
      while Sys.file_exists "pid" do () done|}

let read file = In_channel.with_open_bin file In_channel.input_all
let child dir = int_of_string (String.trim (read (Filename.concat dir "pid")))

let gone pid =
  match Unix.kill pid 0 with
  | () -> false
  | exception Unix.Unix_error (ESRCH, _, _) -> true

let status =
  Testable.make
    ~pp:(fun ppf -> function
      | Unix.WEXITED n -> Format.fprintf ppf "exited %d" n
      | WSIGNALED s -> Format.fprintf ppf "killed by signal %d" s
      | WSTOPPED s -> Format.fprintf ppf "stopped by signal %d" s)
    ~equal:( = )

(* A failed test can leave quill waiting for a runner that loops forever. *)
let terminate pid =
  match Unix.waitpid [ WNOHANG ] pid with
  | 0, _ ->
      Unix.kill pid Sys.sigterm;
      ignore (Unix.waitpid [] pid)
  | _ -> ()
  | exception Unix.Unix_error (ECHILD, _, _) -> ()

(* The exit code of quill when told to stop. *)
let interrupted = 130

(* Wait for the child to publish its pid. When quill is another process, check
   it is still running while we wait. *)
let wait_child ?log ?pid dir =
  let marker = Filename.concat dir "pid" in
  let check pid =
    match Unix.waitpid [ WNOHANG ] pid with
    | 0, _ -> ()
    | _ ->
        failf "quill stopped before its child wrote its pid%s"
          (match log with None -> "" | Some path -> "\n" ^ read path)
  in
  let rec wait () =
    if Sys.file_exists marker && (Unix.stat marker).st_size > 0 then child dir
    else begin
      Option.iter check pid;
      Unix.sleepf 0.01;
      wait ()
    end
  in
  wait ()

(* Wait for the child, signal quill, then check the exit of both processes.
   Return the seconds from the signal to quill's exit. *)
let interrupt ?log dir pid target =
  let marker = Filename.concat dir "pid" in
  let r = wait_child ?log ~pid dir in
  Fun.protect ~finally:(fun () -> Sys.remove marker) @@ fun () ->
  equal ~msg:"the child is running" bool false (gone r);
  let signal =
    match target with
    | `Quill s -> s
    | `Terminal ->
        (* A terminal's Ctrl-C reaches both. Signal the runner first, while
           quill cannot yet have killed it. *)
        Unix.kill r Sys.sigint;
        Sys.sigint
  in
  let signalled = Unix.gettimeofday () in
  Unix.kill pid signal;
  let _, ended = Unix.waitpid [] pid in
  let took = Unix.gettimeofday () -. signalled in
  equal status (WEXITED interrupted) ended;
  equal ~msg:"the child is gone" bool true (gone r);
  took
