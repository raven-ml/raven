(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type t = {
  pid : int;
  requests : out_channel;
  replies : in_channel;
  libraries : string list;
}

let libraries t = t.libraries

let environment () =
  Unix.environment () |> Array.to_list
  |> List.filter (fun v -> not (String.starts_with ~prefix:"OCAMLRUNPARAM=" v))
  |> Array.of_list

let describe = function
  | Unix.WEXITED n -> Printf.sprintf "exited with code %d" n
  | WSIGNALED s -> Printf.sprintf "was killed by signal %d" s
  | WSTOPPED s -> Printf.sprintf "was stopped by signal %d" s

(* [died pid] waits for [pid], whose channel ended, and says how it died. *)
let died pid =
  let _, status = Unix.waitpid [] pid in
  describe status

let kill_pid pid =
  (try Unix.kill pid Sys.sigkill with Unix.Unix_error _ -> ());
  try ignore (Unix.waitpid [] pid) with Unix.Unix_error _ -> ()

let kill t =
  close_out_noerr t.requests;
  close_in_noerr t.replies;
  kill_pid t.pid

(* [ready ~exe pid replies] reads the version line and the ready reply. *)
let ready ~exe pid replies =
  let fail e =
    kill_pid pid;
    Error (Printf.sprintf "the runner %s %s" exe e)
  in
  match Quill_protocol.read_version replies with
  | exception End_of_file ->
      Error
        (Printf.sprintf "the runner %s %s before it was ready" exe (died pid))
  | Error e -> fail e
  | Ok () -> (
      match Quill_protocol.read_reply replies with
      | exception End_of_file ->
          Error
            (Printf.sprintf "the runner %s %s before it was ready" exe
               (died pid))
      | Ready (Ok libraries) -> Ok libraries
      | Ready (Error e) -> fail ("cannot run cells: " ^ e)
      | Ran _ | Restored _ | Replace _ | Forgot ->
          fail "answered before it was ready")

let spawn ~exe ~dir =
  let request_out, request_in = Unix.pipe ~cloexec:true () in
  let reply_out, reply_in = Unix.pipe ~cloexec:true () in
  match
    Unix.create_process_env exe
      [| exe; Quill_protocol.child_argument; dir |]
      (environment ()) request_out reply_in Unix.stderr
  with
  | exception Unix.Unix_error (e, _, _) ->
      List.iter Unix.close [ request_out; request_in; reply_out; reply_in ];
      Error (Printf.sprintf "the runner %s: %s" exe (Unix.error_message e))
  | pid -> (
      Unix.close request_out;
      Unix.close reply_in;
      let requests = Unix.out_channel_of_descr request_in in
      let replies = Unix.in_channel_of_descr reply_out in
      match ready ~exe pid replies with
      | Ok libraries -> Ok { pid; requests; replies; libraries }
      | Error _ as e ->
          close_out_noerr requests;
          close_in_noerr replies;
          e)

let run t cell =
  Quill_protocol.write_request t.requests (Run cell);
  match Quill_protocol.read_reply t.replies with
  | Ran outcome -> Ok outcome
  | Ready _ | Restored _ | Replace _ | Forgot ->
      Error "the cell's process answered out of turn"
  | exception End_of_file -> Error ("the cell's process " ^ died t.pid)
