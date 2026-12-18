(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

let small_buffer = 4096

(* The accepted socket inherits the listener's receive buffer. Set it before the
   handshake when a test needs backpressure: Windows loopback otherwise buffers
   megabytes the peer has not read. *)
let with_listener ?receive f =
  Rig_support.needs_loopback ();
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Fun.protect ~finally:(fun () -> Unix.close l) @@ fun () ->
  Option.iter (Unix.setsockopt_int l Unix.SO_RCVBUF) receive;
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 1;
  f l

(* The dialling and accepting ends of a loopback TCP connection. *)
let tcp_pair ?send ?receive () =
  with_listener ?receive @@ fun l ->
  let d = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  try
    Option.iter (Unix.setsockopt_int d Unix.SO_SNDBUF) send;
    Unix.connect d (Unix.getsockname l);
    let a, _ = Unix.accept ~cloexec:true l in
    (d, a)
  with e ->
    Unix.close d;
    raise e

(* [watch f] starts [f] on a thread. The first function reports whether [f] has
   returned or raised. The second joins the thread and gives its result. *)
let watch f =
  let result = Atomic.make None in
  let run () =
    let r =
      match f () with
      | v -> Ok v
      | exception e -> Error (e, Printexc.get_raw_backtrace ())
    in
    Atomic.set result (Some r)
  in
  let t = Thread.create run () in
  let join () =
    Thread.join t;
    match Option.get (Atomic.get result) with
    | Ok v -> v
    | Error (e, bt) -> Printexc.raise_with_backtrace e bt
  in
  ((fun () -> Option.is_some (Atomic.get result)), join)

let spawn f = snd (watch f)
