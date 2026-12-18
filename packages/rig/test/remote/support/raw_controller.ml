(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A raw controller for exchanges the public client never starts. *)
open Windtrap
open Rig_proxy_support

let with_socket f =
  let fd = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Fun.protect ~finally:(fun () -> Unix.close fd) (fun () -> f fd)

(* Connect [fd] to agent [i] on loopback and prove the job's key. *)
let dial ?(self = Rig_remote_proxy.Wire.Controller) fd port i =
  Unix.connect fd (Unix.ADDR_INET (Unix.inet_addr_loopback, port));
  Rig_remote_proxy.Wire.dial fd ~key:Remote_job.key ~self
    ~peer:(Rig_remote_proxy.Wire.Agent i)

(* A job's agents by name and loopback port. The default silence bound is
   link.mli's 10 seconds, in nanoseconds. *)
let join_request ?(silence_ns = 10_000_000_000) agents =
  let entry (name, port) = str name ^ str "127.0.0.1" ^ u32 port in
  u8 1
  ^ u32 (List.length agents)
  ^ String.concat "" (List.map entry agents)
  ^ u64 silence_ns

let join_one port = join_request [ (Printf.sprintf "127.0.0.1:%d" port, port) ]

(* The replies and copies in these jobs all fit in one MiB. *)
let limit = 1 lsl 20
let read_frame fd = next_frame ~limit fd

let read_answer fd =
  match read_frame fd with
  | Some (k, p) when k = k_answer -> (
      let n = String.length p in
      match if n = 0 then -1 else Char.code p.[0] with
      | 0 -> Ok (String.sub p 1 (n - 1))
      | 1 when n >= 5 && String.get_int32_le p 1 = Int32.of_int (n - 5) ->
          Error (String.sub p 5 (n - 5))
      | _ -> fail "a malformed answer")
  | Some (k, _) -> failf "a frame of kind %d in place of an answer" k
  | None -> fail "the agent ended the connection in place of an answer"

(* Keep the stream open for the peer's close or abort, then drain it. *)
let close_job fd =
  write fd (frame k_close "");
  let rec closed () =
    match read_frame fd with
    | Some (k, _) when k <> k_close && k <> k_abort -> closed ()
    | _ -> ()
  in
  closed ();
  (try Unix.shutdown fd Unix.SHUTDOWN_SEND with Unix.Unix_error _ -> ());
  while Option.is_some (read_frame fd) do
    ()
  done
