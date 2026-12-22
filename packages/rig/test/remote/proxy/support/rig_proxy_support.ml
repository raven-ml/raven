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

(* A peer may close while a link writes. Winsock can report an aborted
   connection where POSIX reports a reset. *)
let closed_by_peer = function
  | Unix.Unix_error ((EPIPE | ECONNRESET | ECONNABORTED), _, _) -> true
  | _ -> false

let chunk = 65536

let rec receive fd b off n =
  try Unix.read fd b off (min n chunk) with
  | Unix.Unix_error (EINTR, _, _) -> receive fd b off n
  | e when closed_by_peer e -> 0

(* A TCP read can split even a frame header. Only the end of the stream makes
   [read_n] return fewer than [n] bytes. *)
let read_n fd n =
  let b = Bytes.create n in
  let rec loop off =
    if off = n then Bytes.unsafe_to_string b
    else
      match receive fd b off (n - off) with
      | 0 -> Bytes.sub_string b 0 off
      | got -> loop (off + got)
  in
  loop 0

let read_all fd =
  let buf = Buffer.create 64 in
  let b = Bytes.create chunk in
  let rec loop () =
    match receive fd b 0 chunk with
    | 0 -> Buffer.contents buf
    | n ->
        Buffer.add_subbytes buf b 0 n;
        loop ()
  in
  loop ()

(* A single write that fails with EINTR sent no bytes, so retrying it cannot
   repeat part of a frame. *)
let write fd s =
  let rec loop off =
    if off < String.length s then
      match Unix.single_write_substring fd s off (String.length s - off) with
      | 0 -> failwith "the peer accepted no byte"
      | n -> loop (off + n)
      | exception Unix.Unix_error (EINTR, _, _) -> loop off
  in
  loop 0

(* Raw peers encode and read the bytes wire.mli specifies, independently of the
   link. *)
let k_request = 1
let k_answer = 2
let k_handover = 3
let k_drop = 4
let k_word = 5
let k_bytes = 6
let k_rail = 7
let k_beat = 8
let k_abort = 9
let k_close = 10

let u8 n = String.make 1 (Char.chr n)

let u32 n =
  let b = Bytes.create 4 in
  Bytes.set_int32_le b 0 (Int32.of_int n);
  Bytes.unsafe_to_string b

let u64_bits n =
  let b = Bytes.create 8 in
  Bytes.set_int64_le b 0 n;
  Bytes.unsafe_to_string b

let u64 n = u64_bits (Int64.of_int n)
let str s = u32 (String.length s) ^ s
let frame kind payload = u64 (String.length payload) ^ u8 kind ^ payload

(* Some peers stop partway through a payload to hold a writer. *)
let rec read_header ?(beats = false) fd =
  let h = read_n fd 9 in
  if h = "" then None
  else if String.length h < 9 then failwith "a frame header was cut short"
  else
    let size = String.get_int64_le h 0 and kind = Char.code h.[8] in
    if Int64.unsigned_compare size (Int64.of_int Sys.max_string_length) > 0 then
      failwith (Printf.sprintf "a frame of %Lu bytes" size);
    if (not beats) && kind = k_beat && size = 0L then read_header fd
    else Some (kind, Int64.to_int size)

(* Bound the allocation if the peer sends a bad length. *)
let payload ?(limit = 1 lsl 24) fd n =
  if n > limit then failwith (Printf.sprintf "a frame of %d bytes" n);
  let p = read_n fd n in
  if String.length p < n then
    failwith
      (Printf.sprintf "the stream ended after %d of %d bytes" (String.length p)
         n);
  p

let next_frame ?beats ?limit fd =
  match read_header ?beats fd with
  | None -> None
  | Some (kind, n) -> Some (kind, payload ?limit fd n)

let require_frame fd =
  match next_frame fd with
  | Some f -> f
  | None -> failwith "the stream ended before the next frame"

let frames ?limit fd =
  let rec loop acc =
    match next_frame ?limit fd with
    | None -> List.rev acc
    | Some f -> loop (f :: acc)
  in
  loop []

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

(* The bytes the process maps, on Linux. *)
let mapped () =
  let field l = Scanf.sscanf_opt l "VmSize: %d kB" (fun k -> k * 1024) in
  let ic = open_in "/proc/self/status" in
  let rec find () =
    match In_channel.input_line ic with
    | Some l -> ( match field l with Some n -> n | None -> find ())
    | None -> failwith "no VmSize in /proc/self/status"
  in
  Fun.protect ~finally:(fun () -> close_in ic) find
