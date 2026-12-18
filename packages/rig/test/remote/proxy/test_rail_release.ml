(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap
open Rig_proxy_support
module Probe = Rig_remote_proxy.Probe
module Link = Rig_remote_proxy.Link
module Wire = Rig_remote_proxy.Wire

(* test/fixtures' [ready] on the host. [call_ready image ~out ~counts ~fn v
   c] stores [v] at [out], then calls the function at [fn] with [counts] and
   [c], as compiled code calls a rail's ready function. *)
let ready_image () =
  require_ok ~pp:Format.pp_print_string
    (Rig.Image.load Rig.host
       (Rig_host_support.fixture ~dir:"../../fixtures" "ready"))

let call_ready image ~out ~counts ~fn v c =
  let module Sub = Rig.Submission in
  let refs = Sub.[| write 0 ~at:0; write 1 ~at:8 |] in
  let ready = require_some (Rig.Image.resolve image "ready") in
  let s = Sub.make Rig.host [| Sub.launch ~refs ready ~params:40 |] in
  let params = Bytes.make 40 '\000' in
  Bytes.set_int64_le params 16 (Int64.of_nativeint fn);
  Bytes.set_int64_le params 24 (Int64.of_int v);
  Bytes.set_int64_le params 32 (Int64.of_int c);
  let args =
    Sub.{ groups = (1, 1, 1); threads = (1, 1, 1); shared = 0; params }
  in
  ignore (Rig.submit s ~buffers:[| out; counts |] ~args:[| args |])

let connected = tcp_pair ~send:small_buffer

(* The silence bound of every scene's job: an hour, past any scene's end. The
   test's peers send nothing, so a runner stalled past a shorter bound would
   fail the job of their silence before the test fails it, and no thread would
   reach the point [Probe.held] waits for. A link also beats, taking the send
   claim, a tenth of the bound after its last send, where a ready function must
   find the claim free. *)
let unbeaten = 3600.

let joined_release () =
  let fd, peer = connected () in
  let job = Link.job ~silence:unbeaten () in
  Fun.protect ~finally:(fun () ->
      Probe.resume ();
      Link.fail job "test ended";
      Unix.close peer)
  @@ fun () ->
  let link = Link.make job fd ~name:"peer" ~peer:(Wire.Agent 1) in
  let size = 1 lsl 20 in
  let transfer = { Rig_remote_abi.src = 0; dst = 0; length = size } in
  let e = Link.rail link ~id:4 ~send:[| transfer |] ~receive:[||] in
  Bigarray.Array1.fill e.outbound 'r';
  Probe.arm Sending;
  e.ready 1;
  Rig_support.naming "the sender holds the partial transfer" Probe.held;
  let release () = watch (fun () -> Link.release_rail link 4) in
  let first_done, first = release () and second_done, second = release () in
  let entered, waiting = Probe.releases () in
  let early = (first_done (), second_done ()) in
  (* The ended callback may store a later count; the handed-over batch is still
     the one whose transfer the sender holds. *)
  call_ready (ready_image ())
    ~out:(Rig.Buffer.create Rig.host 8)
    ~counts:(Rig.Buffer.of_bigarray e.counts)
    ~fn:e.ready_fn 0 2;
  Probe.resume ();
  let dropping = spawn (fun () -> Link.drop link 99) in
  let kind, payload = require_frame peer in
  let rec after acc =
    match require_frame peer with 7, _ -> after (acc + 1) | k, p -> (acc, k, p)
  in
  let extra, next, dropped = after 0 in
  first ();
  second ();
  dropping ();
  equal ~msg:"release entrants" int 2 entered;
  equal ~msg:"waiting releases and extra transfers" (pair int int) (2, 0)
    (waiting, extra);
  equal ~msg:"releases returned before the transfer" (pair bool bool)
    (false, false) early;
  equal ~msg:"rail frame" int 7 kind;
  equal ~msg:"transfer id" int64 4L (String.get_int64_le payload 0);
  equal ~msg:"transfer count" int64 1L (String.get_int64_le payload 8);
  equal ~msg:"transfer bytes" string (String.make size 'r')
    (String.sub payload 16 size);
  equal ~msg:"ended callback queued no transfer" int 4 next;
  equal ~msg:"drop id" int64 99L (String.get_int64_le dropped 0)

let with_rail ~send ~receive f =
  let fd, peer = connected () in
  let job = Link.job ~silence:unbeaten () in
  Fun.protect ~finally:(fun () ->
      Probe.resume ();
      Link.fail job "test ended";
      Unix.close peer)
  @@ fun () ->
  let link = Link.make job fd ~name:"peer" ~peer:(Wire.Agent 1) in
  let e = Link.rail link ~id:4 ~send ~receive in
  Fun.protect
    ~finally:(fun () ->
      Probe.resume ();
      Link.release_rail link 4)
    (fun () -> f job link peer e)

let failed_counts (e : Rig_remote_abi.end_) =
  let counts =
    List.map
      (fun at ->
        String.get_int64_le (String.init 8 (fun i -> e.counts.{at + i})) 0)
      [ 0; 128; 256 ]
  in
  equal ~msg:"ready, sent, arrived" (list int64)
    [ Int64.max_int; Int64.max_int; Int64.max_int ]
    counts

let transfer = { Rig_remote_abi.src = 0; dst = 0; length = 5 }

(* Failure lands between completed I/O and its count publication. [fail]
   leaves the link's abort to the held sender, and the job's other link
   aborts once the job failed. Releasing joins that held use before the
   assertions read the counts. *)
let sent_after_failure () =
  with_rail ~send:[| transfer |] ~receive:[||] @@ fun job link _ e ->
  let fd, peer = connected () in
  Fun.protect ~finally:(fun () -> Unix.close peer) @@ fun () ->
  ignore (Link.make job fd ~name:"other" ~peer:(Wire.Agent 2));
  Probe.arm Sent;
  let sender = spawn (fun () -> e.ready 1) in
  Fun.protect ~finally:(fun () ->
      Probe.resume ();
      sender ())
  @@ fun () ->
  Rig_support.naming "sent publication is held" Probe.held;
  let failing =
    spawn (fun () -> Link.fail job "failed before publishing sent")
  in
  equal ~msg:"the other link" int 9 (fst (require_frame peer));
  Probe.resume ();
  failing ();
  Link.release_rail link 4;
  failed_counts e

let arrived_after_failure () =
  with_rail ~send:[||] ~receive:[| transfer |] @@ fun job link peer e ->
  Probe.arm Arrived;
  write peer (frame k_rail (u64 4 ^ u64 1 ^ "hello"));
  Rig_support.naming "arrived publication is held" Probe.held;
  Link.fail job "failed before publishing arrived";
  Probe.resume ();
  Link.release_rail link 4;
  failed_counts e

(* The job fails while the sending thread holds the rest of a transfer its ready
   function began, whose header the peer has read. The rest goes before the
   abort: the peer reads the whole frame, then the abort. The job's other link
   aborts once the failure began, which the test awaits before it lets the
   transfer go on. *)
let partial_before_abort () =
  let fd, peer = connected () in
  let fd2, peer2 = connected () in
  let job = Link.job ~silence:unbeaten () in
  Fun.protect ~finally:(fun () ->
      Probe.resume ();
      Link.fail job "test ended";
      Unix.close peer;
      Unix.close peer2)
  @@ fun () ->
  let link = Link.make job fd ~name:"peer" ~peer:(Wire.Agent 1) in
  ignore (Link.make job fd2 ~name:"other" ~peer:(Wire.Agent 2));
  let size = 1 lsl 20 in
  let transfer = { Rig_remote_abi.src = 0; dst = 0; length = size } in
  let e = Link.rail link ~id:4 ~send:[| transfer |] ~receive:[||] in
  Bigarray.Array1.fill e.outbound 'r';
  Probe.arm Sending;
  e.ready 1;
  Rig_support.naming "the sender holds the partial transfer" Probe.held;
  equal ~msg:"the begun frame's kind and length"
    (option (pair int int))
    (Some (k_rail, 16 + size))
    (read_header peer);
  let why = "failed mid-transfer" in
  let failing = spawn (fun () -> Link.fail job why) in
  let other = require_frame peer2 in
  Probe.resume ();
  let rail = payload peer (16 + size) in
  let last = require_frame peer in
  failing ();
  let abort = (9, str why) in
  equal ~msg:"the other link" (pair int string) abort other;
  equal ~msg:"transfer bytes" string (String.make size 'r')
    (String.sub rail 16 size);
  equal ~msg:"after the frame" (pair int string) abort last

let ready_after_failure () =
  with_rail ~send:[||] ~receive:[| transfer |] @@ fun job _ _ e ->
  Link.fail job "failed before ready";
  e.ready 7;
  failed_counts e

let () =
  exit
    (run "remote rail release"
       [
         test "joining releases drain one held transfer" joined_release;
         test "a sent publication preserves failed counts" sent_after_failure;
         test "an arrived publication preserves failed counts"
           arrived_after_failure;
         test "a ready callback preserves failed counts" ready_after_failure;
         test "a transfer begun before a failure goes whole before the abort"
           partial_before_abort;
       ])
