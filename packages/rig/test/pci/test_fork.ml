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

(* Opens *)

let kept stop h =
  Driver.set_stop h (fun () -> stop);
  Ok h

let stop h = ignore (Driver.stop h : [ `Stopped | `Unknown ])

(* A thread of the parent is inside its open of GPU 0, which holds the driver's
   lock, from before the fork until the child has ended. *)
let test_open () =
  let m = Machine.at (two ()) and g = fixture_gpus () in
  let started, start = Unix.pipe ~cloexec:true () in
  let finished, finish = Unix.pipe ~cloexec:true () in
  let wait fd = ignore (Unix.read fd (Bytes.create 1) 0 1 : int) in
  let refused = ref None in
  let opening () =
    let hold h _ =
      Unix.close start;
      wait finished;
      kept `Clean h
    in
    match Driver.open_ g m 0 hold with
    | Ok h -> stop h
    | Error why ->
        refused := Some why;
        Unix.close start
  in
  let thread = Thread.create opening () in
  Fun.protect ~finally:(fun () ->
      Unix.close finish;
      Thread.join thread;
      Unix.close started;
      Unix.close finished)
  @@ fun () ->
  wait started;
  equal ~msg:"the parent's open refused" (option string) None !refused;
  equal ~msg:"the child" (list string) [ "opened GPU 1" ]
    (Rig_support.in_child (fun () ->
         stop (ok (Driver.open_ g m 1 (fun h _ -> kept `Clean h)));
         [ "opened GPU 1" ]))

(* The GPU a parent lost, and gave back, is as lost to its child. *)
let test_lost () =
  let m = Machine.at (two ()) and resets = Atomic.make 0 in
  let reset _ =
    Atomic.incr resets;
    Ok ()
  in
  let g = fixture_gpus ~reset () in
  stop (ok (Driver.open_ g m 0 (fun h _ -> kept `Lost h)));
  equal ~msg:"resets before the fork" int 0 (Atomic.get resets);
  equal ~msg:"resets in the child" (list string) [ "1" ]
    (Rig_support.in_child (fun () ->
         stop (ok (Driver.open_ g m 0 (fun h _ -> kept `Clean h)));
         [ string_of_int (Atomic.get resets) ]))

(* Address spaces *)

let test_space () =
  Rig_support.needs_fork ();
  let n = 3 * mib in
  let s = Space.create ~base:(1 lsl 40) (1 lsl 30) in
  let alloc () = require_some (Space.alloc s (Space.holder ()) n) in
  let x = alloc () in
  let child () =
    let y = Space.address (alloc ()) in
    [ (if y >= Space.address x + n then "above" else Printf.sprintf "0x%x" y) ]
  in
  equal ~msg:"the child's range, to its parent's" (list string) [ "above" ]
    (Rig_support.in_child child)

let () =
  exit
  @@ run "rig_pci.fork"
       [
         group "a child of fork"
           [
             test
               "has memory of its own at an address its parent's memory lies at"
               test_memory;
             test "opens a GPU while a thread of its parent opens another"
               test_open;
             test "renews a GPU its parent lost before it opens it" test_lost;
             test "is given addresses above its parent's" test_space;
           ];
       ]
