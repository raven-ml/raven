(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The suite of rig_pool.h's threads, through the probes of
   rig_pool_thread_probe_stubs.c: what a body sees on a worker, and the workers'
   life. *)

open Windtrap
module P = Rig_pool_probe
module T = Rig_pool_thread_probe

let cores = P.cores ()
let kinds = [ P.Compute; P.Blocking ]
let kind_name = function P.Compute -> "compute" | P.Blocking -> "blocking"

(* Bodies *)

let test_worker_mask kind =
  P.needs_two_cores ();
  let worked, mask = T.worker_mask kind in
  satisfies ~claim:"a worker ran a chunk" bool Fun.id worked;
  equal ~msg:"(signal, blocked)"
    (list (pair string bool))
    (List.map (fun (s, _) -> (s, not (List.mem s T.faults))) mask)
    mask

(* [in_child kind s] is the values of scenario [s] with jobs of [kind], once its
   child answered. *)
let in_child ?(kind = P.Compute) scenario =
  P.needs_fork ();
  let status, values = T.in_child kind scenario in
  equal ~msg:"how the child ended" string "exit 0" status;
  values

let test_stack kind =
  P.needs_two_cores ();
  let v = in_child ~kind T.Stack in
  equal ~msg:"a worker ran the chunk" int 1 v.(0)

let test_faults kind =
  P.needs_two_cores ();
  let v = in_child ~kind T.Faults in
  equal ~msg:"a worker ran the chunk" int 1 v.(0);
  equal ~msg:"(signal, its handler ran on the worker)"
    (list (pair string bool))
    (List.map (fun s -> (s, true)) T.faults)
    (List.mapi (fun k s -> (s, v.(1) land (1 lsl k) <> 0)) T.faults)

let worker_tests =
  group "bodies"
    [
      cases
        "a body on a compute worker has 8 MiB of stack, on a blocking worker \
         256 KiB"
        ~id:kind_name kinds test_stack;
      cases "workers block every signal but those a body raises itself"
        ~id:kind_name kinds test_worker_mask;
      cases "a fault signal a body raises on a worker runs its handler there"
        ~id:kind_name kinds test_faults;
    ]

(* The life of the pool *)

let needs_thread_states () =
  if T.running_threads () < 0 then
    skip ~reason:"the system does not report its threads' states" ()

(* [settle why n] waits until at most [n] threads other than this one run; a
   pool whose threads never settle there fails at the test's limit, naming
   [why]. *)
let settle why n = P.await why (fun () -> T.running_threads () <= n)

(* A compute job makes the workers it asks for that the pool lacks, up to the
   cores, and no others. *)
let test_made_once () =
  P.needs_two_cores ();
  let v = in_child T.Threads in
  if v.(0) < 0 then skip ~reason:"the system does not count its threads" ();
  equal ~msg:"threads after jobs of 1, 2 and every core, over those before"
    (list int)
    [ 0; 1; cores - 1 ]
    (List.map (fun n -> n - v.(0)) [ v.(1); v.(2); v.(3) ])

(* A blocking job makes the workers it asks for that the pool lacks, past the
   cores too, and no others. *)
let test_grown () =
  let v = in_child ~kind:P.Blocking T.Grown in
  if v.(0) < 0 then skip ~reason:"the system does not count its threads" ();
  equal
    ~msg:
      "threads after jobs of 2, 2, 3 and the cores + 4 threads, over those \
       before"
    (list int)
    [ 1; 1; 2; cores + 3 ]
    (List.map (fun n -> n - v.(0)) [ v.(1); v.(2); v.(3); v.(4) ])

(* The child limits its own threads to none, so a blocking job of eight threads
   makes no worker and runs every chunk on the calling thread. Once the limit is
   lifted, the next such job makes its workers. *)
let test_limited_blocking () =
  if not (T.limits_threads ()) then
    skip ~reason:"the system cannot limit a process's own threads" ();
  let v = in_child ~kind:P.Blocking T.Limited_eight in
  if v.(0) = 0 then skip ~reason:"the thread limit does not bind this user" ();
  equal ~msg:"units not run once by each job" int 0 v.(1);
  equal ~msg:"calls on a worker under the limit" int 0 v.(2);
  equal ~msg:"a worker ran a chunk once it was lifted" int 1 v.(3);
  equal ~msg:"threads after both jobs" int 8 v.(4)

(* An idle pool's threads park. A job then wakes a parked worker, and a caller
   whose job a worker holds parks until the job ends. *)
let test_parks kind =
  needs_thread_states ();
  P.needs_two_cores ();
  ignore (P.record ~kind ~threads:cores ~total:64L ~chunks:8L ());
  settle "the idle pool's threads did not park" 0;
  P.reset ();
  let finished = Atomic.make false in
  let caller =
    Domain.spawn (fun () ->
        Fun.protect
          ~finally:(fun () -> Atomic.set finished true)
          (fun () -> P.hold ~kind ~only_worker:true ()))
  in
  P.await "a parked worker was not woken for the job" (fun () ->
      P.hold_arrived () = 2);
  settle "the caller did not park while a worker held its job" 1;
  P.hold_release ();
  P.await "the parked caller was not woken at the job's end" (fun () ->
      Atomic.get finished);
  satisfies ~claim:"the job was released" bool Fun.id (Domain.join caller)

(* The child answers after a job of the parent's on every core; the parent's
   pool then runs a job that needs a worker. *)
let test_fork_child kind =
  P.needs_two_cores ();
  let v = in_child ~kind T.Job in
  equal ~msg:"(a worker ran a chunk, units not run once)" (pair int int) (1, 0)
    (v.(0), v.(1));
  satisfies ~claim:"in the parent, a job's two chunks ran at once" bool Fun.id
    (P.finishes "the parent's job after the fork" (fun () -> P.meet kind))

(* fork returns while another thread's blocking job of more threads than cores
   runs, and the child runs such a blocking job of its own on its own
   workers. *)
let test_fork_beside_blocking () =
  P.needs_fork ();
  let during, status = T.fork_beside_blocking (cores + 2) in
  equal ~msg:"how the child ended" string "exit 0" status;
  satisfies ~claim:"fork returned while the blocking job ran" bool Fun.id during

(* The child limits its own threads to none, so the pool makes no worker and its
   job runs on the calling thread. Once the limit is lifted, the next job makes
   its workers. *)
let test_unmade () =
  if not (T.limits_threads ()) then
    skip ~reason:"the system cannot limit a process's own threads" ();
  P.needs_two_cores ();
  let v = in_child T.Limited in
  if v.(0) = 0 then skip ~reason:"the thread limit does not bind this user" ();
  equal ~msg:"units not run once by each job" int 0 v.(1);
  equal ~msg:"calls on a worker under the limit" int 0 v.(2);
  equal ~msg:"threads after both jobs" int cores v.(3)

let thread_tests =
  group "life of the pool"
    [
      test
        "a compute job makes the compute workers it asks for that the pool \
         lacks, up to the cores, and they live until the process exits"
        test_made_once;
      test
        "a blocking job makes the blocking workers it asks for that the pool \
         lacks, past the cores too, and they live until the process exits"
        test_grown;
      cases "the pool's threads park when idle, and a job wakes them"
        ~id:kind_name kinds test_parks;
      cases
        "a child made by fork runs its jobs on workers of its own, and the \
         parent on its own"
        ~id:kind_name kinds test_fork_child;
      test
        "fork returns while another thread's blocking job of more threads than \
         cores runs, and the child runs such a job on workers of its own"
        test_fork_beside_blocking;
      test
        "a compute job whose workers the system refuses runs on the calling \
         thread, and a later one makes them once it allows"
        test_unmade;
      test
        "a blocking job whose workers the system refuses runs on those made, \
         and a later one makes them once it allows"
        test_limited_blocking;
    ]

let () = exit (run "rig_pool.h threads" [ worker_tests; thread_tests ])
