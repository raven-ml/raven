(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Links over loopback: requests to an agent in another process, rails between
   two ends of a link in this process, copies with an agent in another process,
   and connects to two agents. *)

open Rig_remote_bench
module Wire = Rig_remote_proxy.Wire
module Link = Rig_remote_proxy.Link
module B = Rig.Buffer

let strf = Printf.sprintf
let kib = 1024
let mib = 1024 * kib
let size n = if n >= mib then strf "%dM" (n / mib) else strf "%dK" (n / kib)

let ok what = function
  | Ok v -> v
  | Error why -> failwith (strf "%s: %s" what why)

let reason = function `Refused why | `Failed why -> why
let check what r = if r <> 0 then failwith (strf "%s: %d" what r)

(* The two ends of a new loopback TCP connection, tuned as a link tunes its
   socket. *)
let connected () =
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 1;
  let port =
    match Unix.getsockname l with
    | Unix.ADDR_INET (_, p) -> p
    | Unix.ADDR_UNIX _ -> assert false
  in
  let d = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.connect d (Unix.ADDR_INET (Unix.inet_addr_loopback, port));
  let a, _ = Unix.accept ~cloexec:true l in
  Unix.close l;
  tune d;
  tune a;
  (d, a)

(* [forked f] runs [f] in a child process given the accepting end of a new
   connection, and is the dialing end and the child's pid. Thumper measures each
   row in a worker of its own, so the child is the worker's: it ends when the
   worker's end closes, also when the worker is killed. *)
let forked f =
  let d, a = connected () in
  match Unix.fork () with
  | 0 ->
      Unix.close d;
      Unix._exit (match f a with () -> 0 | exception _ -> 1)
  | pid ->
      Unix.close a;
      (d, pid)

let reap pid = ignore (Unix.waitpid [] pid)

(* Requests: a round trip of a request to an agent in another process over
   loopback. *)

let key = String.make 32 'k'

(* The agent's end of a job with this process: it answers every allocation,
   allocating nothing, until the job fails. *)
let far fd =
  let j = Link.job () in
  ignore (ok "accept" (Wire.accept fd ~key ~admit:(fun _ -> Ok ())));
  let l = Link.make j fd ~name:"controller" ~peer:Wire.Controller in
  let reply : type r. r Wire.request -> (r, string) result = function
    | Wire.Alloc _ -> Ok true
    | _ -> Error "the bench asks only for allocations"
  in
  let rec serve () =
    match Link.next l with
    | Ok (Wire.Request r) ->
        Link.answer l r (reply r);
        serve ()
    | Ok _ -> serve ()
    | Error _ -> ()
  in
  serve ()

(* The controller's end of a job with one agent. The bench ends the job by
   failing it: the agent sees the failure and leaves. *)
let controller () =
  let fd, pid = forked far in
  let j = Link.job () in
  ok "dial" (Wire.dial fd ~key ~self:Wire.Controller ~peer:(Wire.Agent 1));
  (j, Link.make j fd ~name:"agent" ~peer:(Wire.Agent 1), pid)

let ended (j, _, pid) =
  Link.fail j "the bench ended";
  reap pid

let request_rows =
  Thumper.group "request"
    [
      Thumper.bench_with_setup "alloc" ~setup:controller ~teardown:ended
        (fun (_, l, _) ->
          if not (ok "request" (Result.map_error reason (Link.request l alloc)))
          then failwith "request: refused");
    ]

(* Rails: one transfer of [n] bytes each run, from the controller's end of a
   link to the agent's end, both in this process over loopback: the sending
   machine's work stores [ready] and the receiving machine's waits for
   [arrived]. *)

let sizes = [ 4 * kib; 64 * mib ]

type rail = {
  job : Link.job;
  sender : Rig_remote_abi.end_;
  receiver : Rig_remote_abi.end_;
  mutable count : int;
}

let rail n () =
  let d, a = connected () in
  let job = Link.job () in
  let c = Link.make job d ~name:"agent" ~peer:(Wire.Agent 1) in
  let a = Link.make job a ~name:"controller" ~peer:Wire.Controller in
  let t : Rig_remote_abi.transfer = { src = 0; dst = 0; length = n } in
  let sender = Link.rail c ~id:1 ~send:[| t |] ~receive:[||] in
  let receiver = Link.rail a ~id:1 ~send:[||] ~receive:[| t |] in
  { job; sender; receiver; count = 0 }

let run r =
  r.count <- r.count + 1;
  check "rail" (rail_run r.sender r.receiver r.count)

let rail_rows =
  Thumper.group "rail"
    (List.map
       (fun n ->
         Thumper.bench_with_setup (size n) ~setup:(rail n)
           ~teardown:(fun r -> Link.fail r.job "the bench ended")
           run)
       sizes)

(* Copies: [n] bytes between this process's memory and memory of another
   machine's host, each way, the job's agent [rig agent] in another process over
   loopback. *)

let copy n host = (B.create Rig.host n, B.create host n)

(* Copies to and from an agent's host. A copy waits for the agent's process,
   and the few words its wait takes move with that process's progress, which
   on fudge took copy/to-64M from 7 words to 31 in one check of five on one
   tree: no relative budget holds a count that small. Their words are held
   under a cap instead, which a copy that allocated for each page of 64 MiB,
   16,384 words, would pass. *)
let copy_cap = 1024.

let copy_rows =
  let row name n f =
    Thumper.bench_with_setup
      (strf "%s-%s" name (size n))
      ~setup:(on_host (copy n))
      ~teardown:finish f
  in
  let to_ ((near, far), _) = B.copy ~src:near ~dst:far
  and from ((near, far), _) = B.copy ~src:far ~dst:near in
  Thumper.group
    ~budgets:[ Thumper.Budget.at_most ~metric:Thumper.Metric.alloc_words copy_cap ]
    "copy"
    [
      row "from" (4 * kib) from;
      row "to" (64 * mib) to_;
      row "from" (64 * mib) from;
    ]

(* Connects: a connect to two agents [rig agent] in other processes over
   loopback, with its close. Each run starts its own agents, since an agent
   serves one job. *)

let connect_rows =
  Thumper.group "connect" [ Thumper.bench "two-agents" connect_two ]

let () =
  exit
  @@ Thumper.run "rig_remote"
       [ request_rows; copy_rows; rail_rows; connect_rows ]
