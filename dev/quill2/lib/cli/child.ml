(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The parent and the child exchange marshalled values over the child's
   standard input and output. Both sides are the same executable, so the
   values' types agree. The child moves the channel off its standard
   descriptors before any cell runs: cells read an empty input, and what
   they write is captured. *)

type request = Run of Quill_doc.cell
type reply = Ready of (unit, string) result | Ran of Eval.outcome
type t = { pid : int; requests : out_channel; replies : in_channel }

let child_argument = "--quill-child"

(* Parent *)

let environment () =
  Unix.environment ()
  |> Array.to_list
  |> List.filter (fun v -> not (String.starts_with ~prefix:"OCAMLRUNPARAM=" v))
  |> Array.of_list

let send oc (v : request) =
  Marshal.to_channel oc v [];
  flush oc

let describe = function
  | Unix.WEXITED n -> Printf.sprintf "the cell's process exited with code %d" n
  | WSIGNALED s -> Printf.sprintf "the cell's process was killed by signal %d" s
  | WSTOPPED s -> Printf.sprintf "the cell's process was stopped by signal %d" s

(* [receive t] is the child's next reply, or how it died. *)
let receive t : (reply, string) result =
  match input_value t.replies with
  | reply -> Ok reply
  | exception End_of_file ->
      let _, status = Unix.waitpid [] t.pid in
      Error (describe status)

let kill t =
  close_out_noerr t.requests;
  close_in_noerr t.replies;
  (try Unix.kill t.pid Sys.sigkill with Unix.Unix_error _ -> ());
  try ignore (Unix.waitpid [] t.pid) with Unix.Unix_error _ -> ()

let spawn ~dir =
  let request_out, request_in = Unix.pipe ~cloexec:true () in
  let reply_out, reply_in = Unix.pipe ~cloexec:true () in
  let exe = Sys.executable_name in
  let pid =
    Unix.create_process_env exe [| exe; child_argument; dir |] (environment ())
      request_out reply_in Unix.stderr
  in
  Unix.close request_out;
  Unix.close reply_in;
  let t =
    { pid;
      requests = Unix.out_channel_of_descr request_in;
      replies = Unix.in_channel_of_descr reply_out }
  in
  match receive t with
  | Ok (Ready (Ok ())) -> Ok t
  | Ok (Ready (Error e)) -> kill t; Error e
  | Ok (Ran _) -> kill t; Error "the cell's process answered before it was ready"
  | Error e -> Error e

let run t cell =
  send t.requests (Run cell);
  match receive t with
  | Ok (Ran outcome) -> Ok outcome
  | Ok (Ready _) -> Error "the cell's process answered out of turn"
  | Error e -> Error e

(* Child *)

(* [capture ()] captures into an unlinked file, which descriptors 1 and 2
   both point at while a cell runs, so that writes keep the order in which
   they reached the descriptors. *)
let capture () : Eval.capture =
  let path = Filename.temp_file "quill" ".out" in
  let fd = Unix.openfile path [ O_RDWR; O_TRUNC; O_CLOEXEC ] 0o600 in
  Sys.remove path;
  let saved_out = Unix.dup ~cloexec:true Unix.stdout in
  let saved_err = Unix.dup ~cloexec:true Unix.stderr in
  let start () =
    Unix.ftruncate fd 0;
    ignore (Unix.lseek fd 0 SEEK_SET);
    Unix.dup2 ~cloexec:false fd Unix.stdout;
    Unix.dup2 ~cloexec:false fd Unix.stderr
  in
  let length () = (Unix.fstat fd).st_size in
  let stop () =
    Unix.dup2 ~cloexec:false saved_out Unix.stdout;
    Unix.dup2 ~cloexec:false saved_err Unix.stderr;
    let n = length () in
    let bytes = Bytes.create n in
    ignore (Unix.lseek fd 0 SEEK_SET);
    let rec read off = if off < n then read (off + Unix.read fd bytes off (n - off)) in
    read 0;
    Bytes.unsafe_to_string bytes
  in
  { start; length; stop }

let serve ~dir ~interfaces ~printers () =
  Sys.chdir dir;
  let requests = Unix.in_channel_of_descr (Unix.dup ~cloexec:true Unix.stdin) in
  let replies = Unix.out_channel_of_descr (Unix.dup ~cloexec:true Unix.stdout) in
  let null = Unix.openfile Filename.null [ O_RDONLY ] 0 in
  Unix.dup2 ~cloexec:false null Unix.stdin;
  Unix.close null;
  Unix.dup2 ~cloexec:false Unix.stderr Unix.stdout;
  Out_channel.set_buffered stdout false;
  Out_channel.set_buffered stderr false;
  let reply (r : reply) =
    Marshal.to_channel replies r [];
    flush replies
  in
  reply (Ready (Eval.init ~interfaces ~printers));
  let capture = capture () in
  let rec loop () =
    match (input_value requests : request) with
    | Run cell ->
        reply (Ran (Eval.cell capture cell));
        loop ()
    | exception End_of_file -> exit 0
  in
  loop ()
