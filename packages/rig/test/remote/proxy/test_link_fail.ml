(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* A link's faults at each point link.mli's failure section names: before a
   frame, mid-frame, during a rail transfer and during the abort, each with a
   stalled peer and a severed one. A job holds the faulted link, named "peer",
   and a well one, named "other", whose peers are raw sockets of this process.
   Each test states who learns the root cause, which aborts go out, and that
   every waiter wakes. *)

open Windtrap
module Wire = Rig_remote_proxy.Wire
module Link = Rig_remote_proxy.Link
module Probe = Rig_remote_proxy.Probe

(* wire.mli's frame kinds *)
let k_request = 1
let k_bytes = 6
let k_rail = 7
let k_beat = 8
let k_abort = 9

(* The seconds this suite's links bear a silent peer or one that reads nothing,
   their job's silence bound, shortened from link.mli's 10. The test's peers
   beat every tenth of it, so their silence fails a job before the fault a scene
   makes only if the test stalls for 1.1 s, past the few tenths of a second a
   loaded host stalls a process for. *)
let bound = 1.25

(* The silence bound of a scene whose fault is a severed connection: an hour,
   past any scene's end. Its faulted link's peer sends nothing, so a process
   stalled past a shorter bound before the fault, as a loaded runner stalls it
   for more than link.mli's 10 seconds, would fail the job of that peer's
   silence first, and a point the test waits for would never be reached. Its
   peers' ends close before the job's, which ends its links' reads. *)
let severed_bound = 3600.

(* The seconds this suite's clock may run apart from the link's. *)
let skew = 0.01

(* The seconds without a byte that end a read of what the link sent, which
   comes at once on loopback. *)
let quiet = 1.

(* The bytes of a frame or transfer no connection holds whole: its send waits
   for its peer to read. *)
let large = 32 lsl 20

let reset_cause = "peer: closed its connection"
let silent_cause = Printf.sprintf "peer: silent for %g s" bound
let stalled_cause = Printf.sprintf "peer: read nothing for %g s" bound
let why = "the test fails the job"

(* Sockets *)

(* A connected pair of loopback TCP sockets: the link's end, whose send buffer
   is small, and its peer's, whose receive buffer is small and whose reads give
   up after [quiet]. The accepted socket takes the listener's receive buffer,
   which Windows' loopback otherwise grows to megabytes its peer has not
   read. *)
let connected () =
  Rig_support.needs_loopback ();
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.setsockopt_int l Unix.SO_RCVBUF 4096;
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 1;
  Fun.protect ~finally:(fun () -> Unix.close l) @@ fun () ->
  let d = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.setsockopt_int d Unix.SO_SNDBUF 4096;
  Unix.connect d (Unix.getsockname l);
  let p, _ = Unix.accept ~cloexec:true l in
  Rig_support.recv_timeout p quiet;
  (d, p)

(* The next [n] bytes of [fd], fewer if its stream ends or no byte comes
   within [quiet] first. A link that closed while its peer writes resets the
   connection: ECONNRESET, ECONNABORTED on Windows. *)
let read_n fd n =
  let b = Bytes.create n in
  let rec go off =
    if off = n then off
    else
      match Unix.read fd b off (min (n - off) 65536) with
      | 0 -> off
      | k -> go (off + k)
      | exception
          Unix.Unix_error ((Unix.ECONNRESET | Unix.ECONNABORTED), _, _) ->
          off
      | exception
          Unix.Unix_error
            ((Unix.EAGAIN | Unix.EWOULDBLOCK | Unix.ETIMEDOUT), _, _) ->
          off
  in
  Bytes.sub_string b 0 (go 0)

(* The bytes of [fd] until its stream ends, or no byte comes within [quiet]. *)
let read_all fd =
  let buf = Buffer.create 65536 in
  let rec go () =
    let s = read_n fd 65536 in
    Buffer.add_string buf s;
    if String.length s = 65536 then go ()
  in
  go ();
  Buffer.contents buf

let write fd s = ignore (Unix.write_substring fd s 0 (String.length s))

(* Writes [chunk] to the non-blocking [fd] until it takes none: whether it took
   any. *)
let takes fd chunk =
  let rec go took =
    match write fd chunk with
    | () -> go true
    | exception Unix.Unix_error ((Unix.EAGAIN | Unix.EWOULDBLOCK), _, _) -> took
  in
  go false

(* Writes to the non-blocking [fd] until its connection takes no byte for half
   a second: its peer's window is closed, which on loopback acknowledgements
   take microseconds to open. A socket that reports itself unwritable may still
   take bytes, so it writes rather than waits on select. Winsock takes a whole
   write while it holds fewer bytes than the socket's buffer, and Windows'
   loopback goes on taking a few hundred bytes a second from a peer that reads
   nothing: writes of 64 KiB leave held far more than that drains within the
   bound, where writes of 4 KiB left a later small send room. *)
let fill fd =
  let rec go since =
    let took = takes fd (String.make 65536 '\000') || takes fd "\000" in
    let now = Unix.gettimeofday () in
    if took || now -. since < 0.5 then begin
      Thread.delay 0.05;
      go (if took then now else since)
    end
  in
  go (Unix.gettimeofday ())

(* Ends [fd]'s stream, as a peer does once it has read its link's abort. The
   link reads its peer for the bound after the abort, then closes, and the
   peer's next beat resets the connection: a peer that ends its stream later,
   as a loaded host may make this one, finds no connection, which link.mli's
   failure section allows. *)
let end_stream fd =
  try Unix.shutdown fd Unix.SHUTDOWN_SEND
  with
  | Unix.Unix_error ((Unix.ENOTCONN | Unix.ECONNRESET | Unix.ECONNABORTED), _, _)
  ->
    ()

(* Reads what [fd] holds, waiting for no byte. *)
let drain fd =
  let b = Bytes.create 65536 in
  while
    Unix.select [ fd ] [] [] 0. <> ([], [], []) && Unix.read fd b 0 65536 > 0
  do
    ()
  done

(* Frames *)

let str s =
  let n = Bytes.create 4 in
  Bytes.set_int32_le n 0 (Int32.of_int (String.length s));
  Bytes.to_string n ^ s

let beat =
  let b = Bytes.make 9 '\000' in
  Bytes.set b 8 (Char.chr k_beat);
  Bytes.to_string b

(* The kind and payload length of the next frame of [fd] other than a beat, or
   [None] once its stream ends. With [wait], its first byte may take any time,
   since a thread of the test may send it late under load; without, [quiet] at
   most. *)
let rec header ?(wait = true) fd =
  if wait then ignore (Unix.select [ fd ] [] [] (-1.));
  let h = read_n fd 9 in
  if String.length h < 9 then None
  else
    let n = Int64.to_int (String.get_int64_le h 0) and k = Char.code h.[8] in
    if k = k_beat then header ~wait fd else Some (k, n)

(* The frames of [fd] other than beats, until its stream ends or no byte comes
   within [quiet]. With [wait], the first frame's first byte may take any
   time. *)
let frames ?(wait = false) fd =
  let rec go wait acc =
    match header ~wait fd with
    | None -> List.rev acc
    | Some (k, n) ->
        let p = read_n fd n in
        if String.length p < n then failf "a frame of kind %d cut" k;
        go false ((k, p) :: acc)
  in
  go wait []

(* The seconds between a peer's beats, a tenth of the bound, as a link's own
   come, and between its thread's looks at whether to stop. *)
let beat_every = bound /. 10.
let look_every = 0.02

(* Writes a beat to [fd] every [beat_every] until the result is called: a peer
   alive whatever it reads. The call returns once the thread has looked. *)
let beating fd =
  let on = Atomic.make true in
  let t =
    Thread.create
      (fun () ->
        while Atomic.get on do
          (try write fd beat with Unix.Unix_error _ -> ());
          let next = Unix.gettimeofday () +. beat_every in
          while Atomic.get on && Unix.gettimeofday () < next do
            Thread.delay look_every
          done
        done)
      ()
  in
  fun () ->
    Atomic.set on false;
    Thread.join t

(* Threads *)

(* Runs [f] on a thread: [join] is its result, or the exception it raised. *)
let spawn f =
  let r = ref None in
  let t =
    Thread.create
      (fun () -> r := Some (match f () with v -> Ok v | exception e -> Error e))
      ()
  in
  fun () ->
    Thread.join t;
    match Option.get !r with Ok v -> v | Error e -> raise e

(* The seconds from [t0] until a write of a beat to [fd], one every 50 ms, is
   refused: its link has closed. *)
let refused_after t0 fd =
  let rec go () =
    match write fd beat with
    | () ->
        Thread.delay 0.05;
        go ()
    | exception Unix.Unix_error _ -> Unix.gettimeofday () -. t0
  in
  go ()

(* Checks that the bound passed since [t0]. *)
let after_bound t0 =
  at_least ~msg:"the seconds it took" float_exact
    ~than:(bound -. skew)
    (Unix.gettimeofday () -. t0)

(* Witnesses *)

let state =
  Testable.structural ~pp:(fun ppf -> function
    | Link.Open -> Format.pp_print_string ppf "open"
    | Link.Closed -> Format.pp_print_string ppf "closed"
    | Link.Failed why -> Format.fprintf ppf "failed: %S" why)

let pp_frame ppf (k, p) =
  if String.length p <= 64 then Format.fprintf ppf "kind %d, %S" k p
  else Format.fprintf ppf "kind %d, %d bytes" k (String.length p)

let frame = Testable.structural ~pp:pp_frame

let refused =
  Testable.structural ~pp:(fun ppf -> function
    | `Refused w -> Format.fprintf ppf "refused %S" w
    | `Failed w -> Format.fprintf ppf "failed %S" w)

(* Counts *)

let t5 = { Rig_remote_abi.src = 0; dst = 0; length = 5 }

let failed_counts ~msg (e : Rig_remote_abi.end_) =
  let count at =
    String.get_int64_le (String.init 8 (fun i -> e.counts.{at + i})) 0
  in
  equal ~msg (list int64)
    [ Int64.max_int; Int64.max_int; Int64.max_int ]
    (List.map count [ 0; 128; 256 ])

(* Scenes *)

type scene = {
  job : Link.job;
  l : Link.t;  (** The faulted link, named "peer". *)
  d : Unix.file_descr;  (** [l]'s socket. *)
  p : Unix.file_descr;  (** [l]'s peer. *)
  h : Link.t;  (** The well link, named "other". *)
  q : Unix.file_descr;  (** [h]'s peer, which beats and answers nothing. *)
  mutable severed : bool;  (** [p] is closed. *)
}

(* Ends the faulted link's connection with a reset: the link's next send or
   receive fails. *)
let sever s =
  Unix.setsockopt_optint s.p Unix.SO_LINGER (Some 0);
  Unix.close s.p;
  s.severed <- true

(* Runs [f] on a new job of the two links, [l] the end of a [role] process's
   peer, whose silence bound is [silence], [bound] by default. The job is closed
   once its peers' ends are: [close] returns once each link has settled its
   abort, so no thread of the job reaches a probe's point during a later test,
   where the probe would hold it. *)
let with_scene ?(role = Wire.Agent 1) ?(silence = bound) f =
  let d, p = connected () and e, q = connected () in
  let stop = beating q in
  let job = Link.job ~silence () in
  let h = Link.make job e ~name:"other" ~peer:(Wire.Agent 2) in
  let l = Link.make job d ~name:"peer" ~peer:role in
  let s = { job; l; d; p; h; q; severed = false } in
  Fun.protect
    ~finally:(fun () ->
      Probe.resume ();
      stop ();
      if Link.wait job ~ms:0 = Link.Open then Link.fail job "the test ended";
      if not s.severed then Unix.close p;
      Unix.close q;
      Link.close job)
    (fun () -> f s)

(* Starts the waiters of [s]'s failure: a wait on the job, a request to [h]'s
   peer, which reads it and never answers, and a rail of each link. The result
   checks, once given the root cause, that each woke with it, that each rail's
   counts read [Int64.max_int], and that [h]'s peer was sent the abort:
   [received], the frames that peer read, or those it reads then. *)
let waiters s =
  let el = Link.rail s.l ~id:1 ~send:[| t5 |] ~receive:[| t5 |] in
  let eh = Link.rail s.h ~id:1 ~send:[| t5 |] ~receive:[| t5 |] in
  let waited = spawn (fun () -> Proxy_machine.outcome s.job) in
  let requested = spawn (fun () -> Link.request s.h (Wire.Open "MEM")) in
  (match header s.q with
  | Some (k, n) when k = k_request -> ignore (read_n s.q n)
  | _ -> fail "the other link's peer was sent no request");
  fun ?received cause ->
    equal ~msg:"the job" state (Link.Failed cause) (waited ());
    equal ~msg:"the request" (result pass refused)
      (Error (`Failed cause))
      (requested ());
    failed_counts ~msg:"the faulted link's rail" el;
    failed_counts ~msg:"the other link's rail" eh;
    let received = match received with Some r -> r | None -> frames s.q in
    equal ~msg:"what the other link's peer received" (list frame)
      [ (k_abort, str cause) ]
      received

(* Before a frame: an idle link. A severed one fails the job. A stalled peer,
   which sends nothing, fails it after the bound, and is sent the abort: the
   link's sends did not fail. *)

let severed_idle () =
  with_scene ~silence:severed_bound @@ fun s ->
  let woke = waiters s in
  sever s;
  woke reset_cause

let stalled_idle () =
  let t0 = Unix.gettimeofday () in
  with_scene @@ fun s ->
  let woke = waiters s in
  woke silent_cause;
  after_bound t0;
  equal ~msg:"what the stalled peer received" (list frame)
    [ (k_abort, str silent_cause) ]
    (frames s.p)

(* A next's wait for a command holds no lock. A signal arrives while it
   waits, and the next thread to return to OCaml is the waiting one, as the
   job fails after the bound: its handler runs between the link's locks, and
   a call of rig's from it runs. *)
let handled_in_next () =
  if not Rig_support.sees_waits then
    skip ~reason:"needs the system's view of a thread's wait" ();
  let d, p = connected () in
  let job = Link.job ~silence:bound () in
  let l = Link.make job d ~name:"peer" ~peer:Wire.Controller in
  let call = ref "no handler ran" in
  let handle _ =
    call :=
      match Rig.Buffer.create Rig.host 8 with
      | _ -> "ran"
      | exception Invalid_argument why -> why
  in
  let previous = Sys.signal Sys.sigint (Sys.Signal_handle handle) in
  Fun.protect
    ~finally:(fun () ->
      Sys.set_signal Sys.sigint previous;
      Unix.close p;
      Link.close job)
  @@ fun () ->
  let r, raised = Rig_support.interrupt_in_wait (fun () -> Link.next l) in
  equal ~msg:"the signal raised in the wait" bool true raised;
  (match r with
  | Error why -> equal ~msg:"the next" string silent_cause why
  | Ok _ -> fail "a command from a silent peer");
  equal ~msg:"the handler's call of rig" string "ran" !call

(* A link's thread may see the failure before the thread that began it
   reaches the link. That thread is held once it set the root cause, before
   it sends any abort: the well link's sending thread, which wakes for its
   beat within a tenth of the bound, sees the failure first and sends the
   abort itself, which its peer reads while the failing thread is held. *)
let seen_first () =
  with_scene @@ fun s ->
  Probe.arm Failing;
  let failed = spawn (fun () -> Link.fail s.job why) in
  Rig_support.naming "the failing thread is held" Probe.held;
  let first =
    match header s.q with
    | Some (k, n) -> Some (k, read_n s.q n)
    | None -> None
  in
  Probe.resume ();
  failed ();
  equal ~msg:"the other link's peer's first frame" (option frame)
    (Some (k_abort, str why))
    first;
  equal ~msg:"what it received after" (list frame) [] (frames s.q)

(* The bytes of [s] from its first that is not [c], if any. *)
let stray c s =
  match String.to_seq s |> Seq.find_index (fun x -> x <> c) with
  | None -> None
  | Some i -> Some (String.sub s i (min 32 (String.length s - i)))

(* Mid-frame: an agent's end sends the bytes of a copy too large for the
   connection, and its peer has read the frame's first bytes. A second message
   given meanwhile and the agent's wait for a command return once the job
   failed. *)

let mid_frame s =
  let a = Bigarray.(Array1.create char c_layout large) in
  Bigarray.Array1.fill a 'x';
  let sent = spawn (fun () -> Link.bytes s.l ~device:0 ~value:1 a) in
  (match header s.p with
  | Some (k, n) when k = k_bytes -> equal ~msg:"the frame" int (16 + large) n
  | Some (k, n) ->
      failf "the peer was sent %a, no bytes frame" pp_frame (k, read_n s.p n)
  | None -> fail "the peer's stream ended before a bytes frame");
  ignore (read_n s.p (16 + 4096));
  let next = spawn (fun () -> Link.next s.l) in
  let word = spawn (fun () -> Link.word s.l ~device:0 1) in
  fun cause ->
    sent ();
    word ();
    equal ~msg:"next" (result pass string) (Error cause) (next ())

let severed_mid_frame () =
  with_scene ~role:Wire.Controller ~silence:severed_bound @@ fun s ->
  let woke = waiters s in
  let returned = mid_frame s in
  sever s;
  woke reset_cause;
  returned reset_cause

(* The second message waits behind the frame. Once the failed sender released
   the link, and while it is held there, its peer reads the stream to its end:
   the frame's bytes, cut, and no message or abort after them. The other link's
   peer reads its abort meanwhile, within the bound, as in [stalled_rail]. *)
let stalled_mid_frame () =
  with_scene ~role:Wire.Controller @@ fun s ->
  let stop = beating s.p in
  Fun.protect ~finally:stop @@ fun () ->
  let woke = waiters s in
  let t0 = Unix.gettimeofday () in
  Probe.arm Cut;
  let returned = mid_frame s in
  Rig_support.naming "the failed sender is held" Probe.held;
  let received = spawn (fun () -> frames ~wait:true s.q) in
  let rest = read_all s.p in
  Probe.resume ();
  equal ~msg:"the bytes after the copy's" (option string) None (stray 'x' rest);
  less ~msg:"the frame's bytes the peer read" int ~than:(large - 4096)
    (String.length rest);
  woke ~received:(received ()) stalled_cause;
  after_bound t0;
  returned stalled_cause

(* During a rail transfer: the sending thread sends a transfer too large for
   the connection. *)

let rail s =
  let t = { Rig_remote_abi.src = 0; dst = 0; length = large } in
  let e = Link.rail s.l ~id:2 ~send:[| t |] ~receive:[||] in
  Bigarray.Array1.fill e.outbound 'r';
  e

let severed_rail () =
  with_scene ~silence:severed_bound @@ fun s ->
  let woke = waiters s in
  let e = rail s in
  Probe.arm Sending;
  e.ready 1;
  Rig_support.naming "the sending thread holds the transfer" Probe.held;
  sever s;
  Probe.resume ();
  woke reset_cause;
  failed_counts ~msg:"the transfer's rail" e

(* A drop waits behind the transfer. While the failed sender is held once it
   released the link, its peer reads what the stream holds, and the rest once
   the job has failed: the transfer's bytes, cut, and no message or abort after
   them. The job failed before the hold, so the other link's peer reads its
   abort meanwhile, within the bound: a peer that reads nothing for the bound
   may miss it ([Rig_remote]'s failure section), since a connection closed over
   the peer's beats resets, and Windows then drops what the peer had not
   read. *)
let stalled_rail () =
  with_scene @@ fun s ->
  let stop = beating s.p in
  Fun.protect ~finally:stop @@ fun () ->
  let woke = waiters s in
  let e = rail s in
  let t0 = Unix.gettimeofday () in
  Probe.arm Cut;
  e.ready 1;
  let dropped = spawn (fun () -> Link.drop s.l 7) in
  Rig_support.naming "the failed sender is held" Probe.held;
  let received = spawn (fun () -> frames ~wait:true s.q) in
  let n, held =
    match header s.p with
    | Some (k, n) when k = k_rail -> (n, read_all s.p)
    | _ -> fail "the peer was sent no rail frame"
  in
  Probe.resume ();
  woke ~received:(received ()) stalled_cause;
  after_bound t0;
  let rest = held ^ read_all s.p in
  equal ~msg:"the bytes after the transfer's" (option string) None
    (stray 'r' (String.sub rest 16 (String.length rest - 16)));
  less ~msg:"the frame's bytes the peer read" int ~than:n (String.length rest);
  dropped ();
  failed_counts ~msg:"the transfer's rail" e

(* A release of the cut rail waits for its transfer alone. The thread whose
   send was cut is held as it fails the job, before it sends the other links'
   aborts: two releases of the rail then find no transfer to wait for. *)
let stalled_release () =
  with_scene @@ fun s ->
  let stop = beating s.p in
  Fun.protect ~finally:stop @@ fun () ->
  let e = rail s in
  Probe.arm Failing;
  e.ready 1;
  Rig_support.naming "the cut sender is held" Probe.held;
  let released =
    List.init 2 (fun _ -> spawn (fun () -> Link.release_rail s.l 2))
  in
  equal ~msg:"the releases, and those that waited" (pair int int) (2, 0)
    (Probe.releases ());
  Probe.resume ();
  List.iter (fun join -> join ()) released;
  equal ~msg:"the job" state (Link.Failed stalled_cause)
    (Proxy_machine.outcome s.job)

(* During the abort: the job fails, and the faulted link's abort is held as it
   starts. A fault then leaves the root cause as it was, and [fail] returns,
   after the bound if the peer reads nothing. *)

let severed_abort () =
  with_scene ~silence:severed_bound @@ fun s ->
  let woke = waiters s in
  Probe.arm Aborting;
  let failed = spawn (fun () -> Link.fail s.job why) in
  Rig_support.naming "the abort is held" Probe.held;
  sever s;
  Probe.resume ();
  failed ();
  woke why

(* The peer has read nothing the link sent: while the abort is held, the test
   reads what the link sent before, then fills the link's socket, as frames its
   peer left unread would. The abort waits for the bound from the hold's end
   and gives up: the peer receives the test's zeros and none of the abort.
   [fail] sends the abort and waits for it, unless the link's own thread saw
   the failure first and sends it, so the job's close is what waits for the
   bound. The other link's peer reads its abort as the hold ends, within the
   bound, then ends its stream, as a peer does, so the close waits for that
   link no longer: a peer that reads nothing for the bound may miss it
   ([Rig_remote]'s failure section), since a connection closed over the
   peer's beats resets, and Windows then drops what the peer had not read. A
   test slowed past the bound ends that stream after the link closed
   ([end_stream]). *)
let stalled_abort () =
  with_scene @@ fun s ->
  let woke = waiters s in
  Probe.arm Aborting;
  let failed = spawn (fun () -> Link.fail s.job why) in
  Rig_support.naming "the abort is held" Probe.held;
  drain s.p;
  fill s.d;
  let t0 = Unix.gettimeofday () in
  Probe.resume ();
  let received = frames ~wait:true s.q in
  end_stream s.q;
  failed ();
  woke ~received why;
  Link.close s.job;
  after_bound t0;
  equal ~msg:"the bytes after the test's" (option string) None
    (stray '\000' (read_all s.p))

(* After the abort the link reads and discards what its peer sends until the
   peer ends its stream or the bound passes. A peer that has read the abort
   and writes on keeps the connection until the bound, and its writes are
   refused after. *)
let drained_until_bound () =
  with_scene @@ fun s ->
  let t0 = Unix.gettimeofday () in
  Link.fail s.job why;
  equal ~msg:"what the peer received" (list frame)
    [ (k_abort, str why) ]
    (frames s.p);
  at_least ~msg:"the seconds until a write was refused" float_exact
    ~than:(bound -. skew)
    (refused_after t0 s.p)

(* The silence bound of the scenes whose peer sends nothing for half of it
   before the job fails: a process stalled for that half, as a loaded host
   stalls it, would fail the job of that silence first, or end the read of a
   silent peer at the bound after the failure. [bound]'s half is within such a
   stall. *)
let silent_bound = 2.

(* After the abort the link reads a peer that sends nothing, as a stopped
   process does, only until the bound from its last byte: the job fails of
   another cause half the bound in, and its close returns at the bound. *)
let drained_until_silent () =
  let d, p = connected () in
  let job = Link.job ~silence:silent_bound () in
  let t0 = Unix.gettimeofday () in
  ignore (Link.make job d ~name:"peer" ~peer:(Wire.Agent 1));
  Thread.delay (silent_bound /. 2.);
  let t_fail = Unix.gettimeofday () in
  Link.fail job why;
  Link.close job;
  let t = Unix.gettimeofday () -. t0 in
  equal ~msg:"the job" state (Link.Failed why) (Link.wait job ~ms:0);
  equal ~msg:"what the peer received" (list frame)
    [ (k_abort, str why) ]
    (frames p);
  Unix.close p;
  at_least ~msg:"the seconds until the close returned" float_exact
    ~than:(silent_bound -. skew)
    t;
  less ~msg:"the seconds until the close returned" float_exact
    ~than:(t_fail -. t0 +. silent_bound -. skew)
    t

(* A peer quiet until the job fails, then beating a while, as a peer that has
   not read the abort yet does: each byte it sends restarts its silence, so the
   link reads it for the bound after the failure, the most a read after an
   abort lasts. *)
let drained_while_beating () =
  let d, p = connected () in
  let job = Link.job ~silence:silent_bound () in
  ignore (Link.make job d ~name:"peer" ~peer:(Wire.Agent 1));
  Thread.delay (silent_bound /. 2.);
  let t_fail = Unix.gettimeofday () in
  Link.fail job why;
  let stop = beating p in
  let closed =
    spawn (fun () ->
        Link.close job;
        Unix.gettimeofday ())
  in
  Thread.delay (silent_bound /. 2.);
  stop ();
  let t = closed () -. t_fail in
  Unix.close p;
  equal ~msg:"the job" state (Link.Failed why) (Link.wait job ~ms:0);
  at_least ~msg:"the seconds from the failure until the close returned"
    float_exact ~than:(silent_bound -. skew) t

(* An abort that leaves after the bound since the failure, as one behind a
   long frame does: the link reads its peer for the bound after the abort, so
   its socket does not close over the bytes of a peer yet to read the abort,
   which would reset the connection under the abort. The abort is held past
   the bound while the peer beats. *)
let drained_after_late_abort () =
  let d, p = connected () in
  let job = Link.job ~silence:bound () in
  ignore (Link.make job d ~name:"peer" ~peer:(Wire.Agent 1));
  Fun.protect ~finally:(fun () ->
      Probe.resume ();
      Unix.close p;
      Link.close job)
  @@ fun () ->
  Probe.arm Aborting;
  let failed = spawn (fun () -> Link.fail job why) in
  Rig_support.naming "the abort is held" Probe.held;
  let t_held = Unix.gettimeofday () in
  while Unix.gettimeofday () -. t_held < 2. *. bound do
    write p beat;
    Thread.delay beat_every
  done;
  Probe.resume ();
  let t_sent = Unix.gettimeofday () in
  failed ();
  equal ~msg:"what the peer received" (list frame)
    [ (k_abort, str why) ]
    (frames p);
  at_least ~msg:"the seconds from the abort until a write was refused"
    float_exact
    ~than:(bound -. skew)
    (refused_after t_sent p)

let () =
  (* A failed link closes its socket once its peer has ended its stream or
     the bound has passed, and a peer's write after that fails with EPIPE.
     Windows has no SIGPIPE. *)
  if not Sys.win32 then Sys.set_signal Sys.sigpipe Sys.Signal_ignore;
  exit
    (run "rig_remote_proxy.link_fail"
       [
         group "before a frame"
           [
             test "a severed link fails the job, and the others abort"
               severed_idle;
             slow
             @@ test "a silent peer fails the job, and is sent the abort"
                  stalled_idle;
             slow
             @@ test
                  "a link's thread that sees the failure first sends its abort"
                  seen_first;
             slow
             @@ test
                  "a signal handler that runs as a next's wait ends calls rig \
                   outside every lock"
                  handled_in_next;
           ];
         group "mid-frame"
           [
             test "a severed link fails the job, and every writer returns"
               severed_mid_frame;
             slow
             @@ test "a peer that reads nothing fails the job, cut"
                  stalled_mid_frame;
           ];
         group "rail transfer"
           [
             test "a severed link fails the job, and every waiter wakes"
               severed_rail;
             slow
             @@ test "a peer that reads nothing fails the job, cut" stalled_rail;
             slow
             @@ test "a release of the cut rail waits for its transfer alone"
                  stalled_release;
           ];
         group "abort"
           [
             test "a severed link keeps the root cause, and fail returns"
               severed_abort;
             slow
             @@ test "a peer that reads nothing keeps the cause; fail returns"
                  stalled_abort;
             slow
             @@ test
                  "a link reads its peer's bytes until the bound, then closes"
                  drained_until_bound;
             slow
             @@ test "a link reads a silent peer's bytes until its silence"
                  drained_until_silent;
             slow
             @@ test "a link reads a peer that beats after the failure"
                  drained_while_beating;
             slow
             @@ test "a link reads its peer for the bound after a late abort"
                  drained_after_late_abort;
           ];
       ])
