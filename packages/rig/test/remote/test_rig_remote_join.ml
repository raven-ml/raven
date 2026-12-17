(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Joins: agents that hold the dials they take, and two agents that cannot
   reach each other, in a process of its own, since what a failed join leaves
   of the process is no other test's state. *)

open Windtrap
open Remote_job

(* connect waits at most 10 s for each answer. *)
let answer_bound = 10.

(* How long connect waits for a join's answers: the agents' own bound on
   joining, and a second. *)
let join_answer_s = answer_bound +. 1.

(* Three agents after the first hold every agent's dial until told to let
   them through, so each dial that starts stays in flight: the [k]-th agent
   takes one from each agent before it. All six come before any passes, so
   each agent dials every later one at once; dialled one after another, an
   agent's second dial would wait for its first. *)
let held () =
  with_key_file @@ fun file ->
  let gates = List.init 3 (fun _ -> Unix.pipe ~cloexec:true ()) in
  let holding =
    List.map (fun (r, _) -> start ~mode:"held" ~input:r file) gates
  in
  List.iter (fun (r, _) -> Unix.close r) gates;
  let agents = start file :: holding in
  Fun.protect ~finally:(fun () -> List.iter kill agents) @@ fun () ->
  let r = ref None in
  let t =
    Thread.create
      (fun () ->
        r :=
          Some (Rig_remote.connect ~key:(as_key key) (List.map address agents)))
      ()
  in
  List.iteri
    (fun i a ->
      for k = 1 to i + 1 do
        let msg = Printf.sprintf "%s's dial %d" (machine a) k in
        equal ~msg string "dialled" (input_line a.out)
      done)
    holding;
  List.iter
    (fun (_, w) ->
      ignore (Unix.write_substring w "go\n" 0 3);
      Unix.close w)
    gates;
  Thread.join t;
  match Option.get !r with
  | Error why -> failf "connect: %s" why
  | Ok j ->
      Rig_remote.close j;
      List.iter
        (fun a -> equal ~msg:(machine a) exit_w (0, [ "closed" ]) (finish a))
        agents

(* The second agent stops listening once the controller reached it, and answers
   nothing, so the first cannot join it. If connect has not returned within the
   bound and a second, the test ends the second agent to end the wait. *)
let unjoined () =
  with_key_file @@ fun file ->
  let a1 = start file and a2 = start ~mode:"deaf" file in
  Fun.protect
    ~finally:(fun () -> List.iter kill [ a1; a2 ])
    (fun () ->
      let r = ref None in
      let t0 = Unix.gettimeofday () in
      let t =
        Thread.create
          (fun () ->
            r :=
              Some
                (Rig_remote.connect ~key:(as_key key)
                   [ address a1; address a2 ]))
          ()
      in
      while !r = None && Unix.gettimeofday () -. t0 < answer_bound +. 1. do
        Thread.delay 0.05
      done;
      let took = Unix.gettimeofday () -. t0 in
      if !r = None then kill a2;
      Thread.join t;
      less ~msg:"seconds connect took" float_exact ~than:(answer_bound +. 1.)
        took;
      match Option.get !r with
      | Ok j ->
          Rig_remote.close j;
          fail "a job whose agents cannot join"
      | Error why ->
          starts_with ~prefix:"127.0.0.1:" why;
          contains ~msg:"names the first agent" ~sub:(machine a1) why;
          contains ~msg:"names the second agent" ~sub:(machine a2) why;
          equal ~msg:"the first agent, told the job failed" int 2
            (fst (finish a1)))

(* Relays

   A relay stands at a port of the loopback before an agent and copies each
   connection it takes both ways, so a test can hold an agent's bytes. *)

(* The handshake's messages, in bytes (wire.mli): the accepting end's greeting,
   the dialing end's proof and the accepting end's answer. *)
let greeting_size = 8 + 4 + 1 + 32
let proof_size = 32 + 4 + 4 + 32
let answer_size = 1 + 32

(* A gate that holds a relay's bytes until the test opens it. *)
type gate = { m : Mutex.t; c : Condition.t; mutable opened : bool }

let gate () = { m = Mutex.create (); c = Condition.create (); opened = false }

let open_gate g =
  Mutex.protect g.m @@ fun () ->
  g.opened <- true;
  Condition.broadcast g.c

let pass g =
  Mutex.protect g.m @@ fun () ->
  while not g.opened do
    Condition.wait g.c g.m
  done

(* Copies [src]'s bytes to [dst] until [src] ends, then ends [dst]'s; once [at]
   bytes have passed, it runs [f] before it copies more. *)
let copy ?(at = -1) ?(f = ignore) src dst =
  let b = Bytes.create 65536 in
  let rec put off n =
    if off < n then put (off + Unix.write dst b off (n - off)) n
  in
  let rec go seen =
    let most = if seen < at then at - seen else Bytes.length b in
    match Unix.read src b 0 most with
    | 0 | (exception Unix.Unix_error _) -> (
        try Unix.shutdown dst Unix.SHUTDOWN_SEND with Unix.Unix_error _ -> ())
    | n -> (
        match put 0 n with
        | () ->
            if seen + n = at then f ();
            go (seen + n)
        | exception Unix.Unix_error _ -> ())
  in
  go 0

(* A relay before the agent at [port] that takes one connection for each of
   [plans], the [k]-th through the [k]-th plan: the copy towards the agent and
   the copy from it. Its port. A copy to an end that closed fails it instead of
   ending the test's process with SIGPIPE. *)
let relay port plans =
  if not Sys.win32 then Sys.set_signal Sys.sigpipe Sys.Signal_ignore;
  let l = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.bind l (Unix.ADDR_INET (Unix.inet_addr_loopback, 0));
  Unix.listen l 8;
  let take (towards, from) =
    let fd, _ = Unix.accept ~cloexec:true l in
    let up = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
    Unix.connect up (Unix.ADDR_INET (Unix.inet_addr_loopback, port));
    ignore (Thread.create (fun () -> towards fd up) ());
    ignore (Thread.create (fun () -> from up fd) ())
  in
  ignore
    (Thread.create
       (fun () ->
         Fun.protect ~finally:(fun () -> Unix.close l) @@ fun () ->
         List.iter take plans)
       ());
  match Unix.getsockname l with
  | Unix.ADDR_INET (_, p) -> p
  | Unix.ADDR_UNIX _ -> assert false

(* A plan that holds nothing. *)
let free = ((fun src dst -> copy src dst), fun src dst -> copy src dst)

(* A deadline passed

   A process that stalls past a deadline still takes an answer that came by it.
   Each case holds an end until its deadline has passed while the answer it
   waits for comes, through a relay that holds the answer until then. *)

(* The controller is held in its wait for the join's answers, at the cell of its
   list of unanswered agents, until past its deadline; the relay holds the
   agent's first bytes after the handshake, its answer, until the hold starts.
   The answer came in time, and the job joins. *)
let controller_held () =
  with_key_file @@ fun file ->
  let a = start file in
  Fun.protect ~finally:(fun () -> kill a) @@ fun () ->
  let held = Atomic.make false and answer = gate () in
  let hold_answer src dst =
    let f () =
      ignore (Unix.select [ src ] [] [] (-1.));
      Atomic.set held true;
      pass answer
    in
    copy ~at:(greeting_size + answer_size) ~f src dst
  in
  let port = relay a.port [ (fst free, hold_answer) ] in
  let r = ref None in
  let landing () =
    open_gate answer;
    Thread.delay (join_answer_s +. 0.5)
  in
  let reached =
    Rig_support.interrupted ~stacks:false
      ~from:(fun (c : Gc.Memprof.allocation) -> Atomic.get held && c.size = 2)
      ~landing:(Call landing) 1
      (fun () ->
        r :=
          Some
            (Rig_remote.connect ~silence:(4. *. answer_bound) ~key:(as_key key)
               [ ("127.0.0.1", port) ]))
  in
  equal ~msg:"the controller was held" bool true reached;
  match Option.get !r with
  | Error why -> failf "connect: %s" why
  | Ok j ->
      Rig_remote.close j;
      equal exit_w (0, [ "closed" ]) (finish a)

module Wire = Rig_remote_proxy.Wire

(* A connection to the agent at [port] of the loopback, and the handshake's
   answer to [self] dialing it as [peer]. *)
let dial port self peer =
  let fd = Unix.socket ~cloexec:true Unix.PF_INET Unix.SOCK_STREAM 0 in
  Unix.connect fd (Unix.ADDR_INET (Unix.inet_addr_loopback, port));
  (fd, Wire.dial fd ~key ~self ~peer)

(* Closes the job of the controller's [fd]: sends its close, and reads [fd]
   to its end once the agent's close or abort came. *)
let close_job fd =
  send fd (frame k_close "");
  let rec closed () =
    match next_frame fd with
    | Some (k, _) when k = k_close || k = k_abort -> ()
    | Some _ -> closed ()
    | None -> ()
  in
  closed ();
  (try Unix.shutdown fd Unix.SHUTDOWN_SEND with Unix.Unix_error _ -> ());
  let rec drain () = match next_frame fd with Some _ -> drain () | None -> () in
  drain ();
  Unix.close fd

(* An agent replies to its controller before it serves the job, and the
   controller then joins the job's agents, which dial each other. A dial that
   comes in between is admitted once the agent serves: here the job's second
   agent is held after its reply while the first dials it, in a child, since
   a job this process serves is no other test's state. *)
let dialled_while_replying () =
  in_child "" @@ fun () ->
  child_start ();
  let a =
    match Rig_remote.listen ~key:(as_key key) "127.0.0.1" 0 with
    | Ok a -> a
    | Error why -> failf "listen: %s" why
  in
  let port = Rig_remote.port a in
  let served = ref None in
  let serving =
    Thread.create (fun () -> served := Some (Rig_remote.serve a [])) ()
  in
  let answer = ref None in
  Rig_remote.Probe.arm ();
  let controller, dialling =
    Fun.protect ~finally:Rig_remote.Probe.resume @@ fun () ->
    let controller, replied = dial port Wire.Controller (Wire.Agent 2) in
    equal ~msg:"the controller's handshake" (result unit string) (Ok ())
      replied;
    waiting ~what:"the hold after the reply" Rig_remote.Probe.held;
    let dialling =
      Thread.create
        (fun () -> answer := Some (dial port (Wire.Agent 1) (Wire.Agent 2)))
        ()
    in
    waiting ~what:"the dial's admission to start" Rig_remote.Probe.dialled;
    (controller, dialling)
  in
  Thread.join dialling;
  let peer, admitted = Option.get !answer in
  equal ~msg:"the dial" (result unit string) (Ok ()) admitted;
  close_job controller;
  Thread.join serving;
  Unix.close peer;
  equal ~msg:"serve" (option (result unit string)) (Some (Ok ())) !served

let () =
  exit
    (run "rig_remote.join"
       [
         group "rig_remote"
           [
             test "a join dials its later agents at once" held;
             test "an agent's dial during the controller's reply is admitted"
               dialled_while_replying;
             test "two agents that cannot reach each other fail the join"
               unjoined;
             test "a controller held past its join takes an answer that came"
               controller_held;
           ];
       ])
