(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Windtrap

(* Each test opens a software device of its own name: a lost device stays
   lost. *)
let with_device name f =
  let d = Result.get_ok (Rig.software name) in
  Fun.protect ~finally:(fun () -> Rig.close d) (fun () -> f d)

let work_and_reads =
  test "work and reads leave a device as observed" @@ fun () ->
  with_device "rig-top-reads" @@ fun d ->
  let before = Rig_top.observe d in
  let b = Rig.Buffer.create d 64 in
  Rig.Buffer.fill b 'x';
  let bytes = Bytes.create 64 in
  Rig.Buffer.blit_to_bytes b 0 bytes 0 64;
  ignore (Rig.Buffer.free b : bool);
  Rig.free_cache d;
  ignore (Rig.name d, Rig.allocated d, Rig.submitted d, Rig.capacity d);
  equal int before (Rig_top.observe d)

let budgets =
  cases "a budget set is observed" ~id:string_of_int [ 0; 1; 4096; max_int ]
  @@ fun n ->
  with_device (Printf.sprintf "rig-top-budget-%d" n) @@ fun d ->
  Rig.set_budget d n;
  equal int n (Rig_top.observe d)

let loss =
  test "a lost device is observed as lost, whatever its budget" @@ fun () ->
  with_device "rig-top-lost" @@ fun d ->
  Rig.set_budget d 0;
  Rig.lose d "lost on purpose";
  equal int (-1) (Rig_top.observe d)

let host =
  test "the host is observed by its budget, max_int at the start" @@ fun () ->
  equal int max_int (Rig_top.observe Rig.host)

let () = exit @@ run "rig_top" [ work_and_reads; budgets; loss; host ]
