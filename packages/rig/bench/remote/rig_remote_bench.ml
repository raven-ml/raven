(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

module Wire = Rig_remote_proxy.Wire

external tune : Unix.file_descr -> unit = "rig_remote_bench_tune"

external ask : Unix.file_descr -> Rig_remote_abi.area -> int -> int -> int
  = "rig_remote_bench_ask"

external echo : Unix.file_descr -> Rig_remote_abi.area -> int -> int -> int
  = "rig_remote_bench_echo"

external rail_run_c :
  nativeint -> Rig_remote_abi.area -> Rig_remote_abi.area -> int -> int
  = "rig_remote_bench_rail_run"

let rail_run (s : Rig_remote_abi.end_) (r : Rig_remote_abi.end_) c =
  rail_run_c s.ready_fn s.counts r.counts c

(* Requests *)

let alloc = Wire.Alloc { id = 1; device = 0; memory = Rig_edge.Device; bytes = 4096 }

(* A header of 9 bytes, the kind, id, device, memory and bytes; the answer's:
   the header, 0 and the [bool]. *)
let request_bytes = 9 + 1 + 8 + 8 + 1 + 8
let answer_bytes = 9 + 1 + 1

(* Loopback agents *)

let loopback = "127.0.0.1"
let key = String.make 32 'k'
let job_key = Result.get_ok (Rig_remote.key key)
let stop child = ignore (Unix.close_process child)

(* Each agent locks a file in its temporary directory before it listens. Give it
   a directory of its own so it can run alongside another agent. Set TMPDIR in
   the bench worker so the timed connect never copies the shell's environment.
   The lock stays on the open descriptor. *)
let start agent =
  let exe name = Filename.concat (Filename.dirname Sys.executable_name) name in
  let args =
    match agent with
    | None -> [| exe "../../bin/main.exe"; "agent"; "127.0.0.1:0" |]
    | Some name -> [| exe name |]
  in
  let dir = Filename.temp_dir "rig-bench-agent" "" in
  let cleanup () =
    Unix.putenv "TMPDIR" (Filename.get_temp_dir_name ());
    Array.iter (fun f -> Sys.remove (Filename.concat dir f)) (Sys.readdir dir);
    Sys.rmdir dir
  in
  let spawn () =
    Unix.putenv "TMPDIR" dir;
    Unix.open_process_args args.(0) args
  in
  let ((ic, oc) as child) =
    match spawn () with
    | child -> child
    | exception e ->
        cleanup ();
        raise e
  in
  let rec port () =
    match In_channel.input_line ic with
    | None -> failwith "rig agent: no port"
    | Some line when String.starts_with ~prefix:"listening " line ->
        int_of_string (String.drop_first (String.rindex line ':' + 1) line)
    | Some line when String.starts_with ~prefix:"failed " line -> failwith line
    | Some _ -> port ()
  in
  let listen () =
    output_string oc key;
    output_char oc '\n';
    flush oc;
    port ()
  in
  match Fun.protect ~finally:cleanup listen with
  | port -> (child, (loopback, port))
  | exception e ->
      stop child;
      raise e

let connect addresses =
  match Rig_remote.connect ~key:job_key addresses with
  | Ok job -> job
  | Error why -> failwith why

let on_host ?agent setup () =
  let child, address = start agent in
  match connect [ address ] with
  | exception e ->
      stop child;
      raise e
  | job -> (
      let close () =
        Fun.protect
          ~finally:(fun () -> stop child)
          (fun () -> Rig_remote.close job)
      in
      match setup (List.hd (Rig_remote.hosts job)) with
      | state -> (state, close)
      | exception e ->
          close ();
          raise e)

let finish (_, close) = close ()

let connect_two () =
  let a, first = start None in
  Fun.protect ~finally:(fun () -> stop a) @@ fun () ->
  let b, second = start None in
  Fun.protect ~finally:(fun () -> stop b) @@ fun () ->
  Rig_remote.close (connect [ first; second ])
