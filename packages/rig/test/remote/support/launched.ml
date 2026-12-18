(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A launched program for the suites: [launched.exe MODE] calls
   Rig_remote.launched, with the variables its launcher set, and prints what it
   sees on its standard output, which carries no report. It prints "none" and
   exits 0 without the variables, and "error: WHY" and exits 1 if launched
   answers an error. Otherwise it prints "connected" and its hosts' names, then:

   - "close" closes the job and exits 0; - "exit" exits 0 without closing it; -
   "watch" waits until its job failed, then exits 0 without closing it; - "fork"
   forks a child that exits 0, then prints "going on" if its job did not fail,
   and closes it; - "exec" probes what a shell inherits before and after
   launched, then closes the job; - "reenter" closes its hosts, then closes the
   job with another close from a Gc.Memprof callback at its allocation N, its
   second argument, which may raise Invalid_argument, and prints "reached" if
   the close reached it and "past" otherwise; - "exit-in-close" closes its
   hosts, then closes the job with an [exit 0] from a Gc.Memprof callback at its
   allocation N, and prints "past" if the close did not reach it; -
   "raise-in-close" closes its hosts, then closes the job with [Exit] raised at
   its allocation N and each one after it, prints "reached" or "past" likewise,
   and exits 0, which closes the job again.

   In mode "open", its second argument a PORT, it first connects to the agent
   at the loopback's PORT with the launcher's key, then calls launched with
   that job open and prints "raised" if it raised Invalid_argument, closes the
   job and exits 0. *)

let patience = 60.

let rec failed j t0 =
  match Rig_remote.failed j with
  | Some _ -> ()
  | None when Float.of_int (Rig_clock.now () - t0) /. 1e9 > patience -> exit 3
  | None ->
      Unix.sleepf 0.01;
      failed j t0

(* Closes [j] once its hosts are closed, with [landing] at its [n]-th
   allocation, and prints whether it reached it. *)
let close_under landing j n =
  List.iter Rig.close (Rig_remote.hosts j);
  print_endline
    (if Rig_support.interrupted ~landing n (fun () -> Rig_remote.close j) then
       "reached"
     else "past")

(* The callback's close raises Invalid_argument where it closes a host inside
   a lock of rig's. *)
let reenter j n =
  let call () =
    match Rig_remote.close j with
    | () -> ()
    | exception Invalid_argument _ -> ()
  in
  close_under (Call call) j n

(* Try the report before and after launched sets close-on-exec. Only the second
   write should fail. Print the names of the variables still present. *)
let probe () =
  let script =
    {|echo probe 2>/dev/null >&0
echo "inherited${RIG_REMOTE_REPORT+ report}${RIG_REMOTE_AGENTS+ agents}${RIG_REMOTE_KEY+ key}${RIG_REMOTE_SILENCE+ silence}"|}
  in
  if Sys.command script <> 0 then failwith "could not probe the launcher"

let run mode j =
  match mode with
  | "close" -> Rig_remote.close j
  | "exit" -> ()
  | "watch" -> failed j (Rig_clock.now ())
  | "fork" -> (
      match Unix.fork () with
      | 0 -> exit 0
      | child ->
          ignore (Unix.waitpid [] child);
          if Rig_remote.failed j = None then print_endline "going on";
          Rig_remote.close j)
  | "exec" ->
      probe ();
      Rig_remote.close j
  | "reenter" -> reenter j (int_of_string Sys.argv.(2))
  | "exit-in-close" ->
      close_under (Call (fun () -> exit 0)) j (int_of_string Sys.argv.(2))
  | "raise-in-close" -> close_under Raise j (int_of_string Sys.argv.(2))
  | m -> failwith ("no mode " ^ m)

let open_first port =
  let key = Result.get_ok (Rig_remote.key (Sys.getenv "RIG_REMOTE_KEY")) in
  match Rig_remote.connect ~key [ ("127.0.0.1", int_of_string port) ] with
  | Error why ->
      Printf.printf "error: %s\n%!" why;
      exit 1
  | Ok j ->
      (match Rig_remote.launched () with
      | _ -> print_endline "returned"
      | exception Invalid_argument _ -> print_endline "raised");
      Rig_remote.close j;
      exit 0

let () =
  if Sys.argv.(1) = "open" then open_first Sys.argv.(2);
  if Sys.argv.(1) = "exec" then probe ();
  match Rig_remote.launched () with
  | None ->
      print_endline "none";
      exit 0
  | Some (Error why) ->
      Printf.printf "error: %s\n%!" why;
      exit 1
  | Some (Ok j) ->
      print_endline "connected";
      List.iter (fun h -> print_endline (Rig.name h)) (Rig_remote.hosts j);
      run Sys.argv.(1) j;
      exit 0
