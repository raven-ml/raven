(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* What a child of fork makes of its own while its parent holds GPUs. *)

open Windtrap
open Rig_pci
open Rig_pci_support

let buses = [ "0000:03:00.0"; "0000:43:00.0" ]

(* The root of a machine of two GPUs. *)
let two () =
  if not flocks then skip ~reason:"locking a function's file needs flock" ();
  Rig_support.needs_fork ();
  Tree.make (List.map Tree.gpu buses)

let ok r = require_ok ~pp:Format.pp_print_string r

(* Memory *)

(* The memory of a GPU taken physically at [va], in the 8 MiB from
   [free_base]. *)
let memory f va =
  let page = Machine.page Machine.this in
  Result.bind
    (Machine.reserve (Function.machine f) ~base:free_base (8 * mib))
    (fun () -> Function.alloc_dma ~va f page)

(* A child places memory at an address its parent's memory lies at. The parent's
   GPU goes on writing the parent's, and the child's GPU the child's. *)
let test_memory () =
  let root = two () in
  let m = Machine.at root and va = free_base + (4 * mib) in
  ignore (frames root va (Machine.page Machine.this));
  let f = ok (Function.take m (List.nth buses 0)) in
  Fun.protect ~finally:(fun () -> Function.release f) @@ fun () ->
  let w =
    match memory f va with
    | Ok (Some (w, _)) -> w
    | Ok None -> skip ~reason:"the machine has no free memory" ()
    | Error why -> skip ~reason:why ()
  in
  Window.set32 w 0 42;
  let files = memory_files root in
  let child () =
    let g = ok (Function.take m (List.nth buses 1)) in
    let w, _ = require_some (ok (memory g va)) in
    let first = Window.get32 w 0 in
    Window.set32 w 0 7;
    let held = List.length (memory_files root) in
    Function.release g;
    [ string_of_int first; string_of_int held ]
  in
  equal ~msg:"the child's memory, zeroed, in a file of its own" (list string)
    [ "0"; "2" ]
    (Rig_support.in_child child);
  equal ~msg:"the parent's memory" int 42 (Window.get32 w 0);
  equal ~msg:"the child's file gone with its release" (list string) files
    (memory_files root)

let () =
  exit
  @@ run "rig_pci.fork"
       [
         group "a child of fork"
           [
             test
               "has memory of its own at an address its parent's memory lies at"
               test_memory;
           ];
       ]
