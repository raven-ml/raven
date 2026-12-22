(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* rig_edge.h's host facts, as Rig_edge_primitive and C callers reach them: the
   page size, the timeline words, the timed wait and the signal mask. *)

open Windtrap
module P = Rig_edge_primitive

(* [wait ns ~broadcast] waits on a condition for its flag until [ns] nanoseconds
   from now, as rig's callers do, with another thread setting the flag and
   broadcasting once the wait waits if [broadcast]: whether the flag was set,
   and the clock as the wait ended minus its deadline. *)
external wait : int -> bool -> bool * int = "edge_test_wait"

(* Page size *)

let page_is_a_power_of_two =
  test "the page size is a power of two" (fun () ->
      let n = P.page_bytes () in
      greater ~msg:"the page size" int ~than:0 n;
      equal ~msg:"its bits below the top one" int 0 (n land (n - 1)))

(* Timeline words *)

(* The array's place in rig_edge.h: a driver locks its pages, and a fork on
   Linux copies the huge pages they are part of early. *)
let words_fill_huge_pages =
  test "the timeline words start on 2 MiB and fill whole ones" (fun () ->
      let huge = 2 * 1024 * 1024 in
      let at, n = P.words () in
      equal ~msg:"past a multiple of 2 MiB" (pair int int) (0, 0)
        (at mod huge, n mod huge))

(* Timed wait *)

let unsignalled_wait_ends_at_its_deadline =
  prop "a wait nothing signals ends once its deadline passed"
    ~examples:[ 0; -1; 1; -1_000_000 ] (Gen.int_range (-1_000_000) 2_000_000)
    (fun ns ->
      let woken, late = wait ns false in
      equal ~msg:"the flag" bool false woken;
      at_least ~msg:"ns past the deadline" int ~than:0 late)

let broadcast_ends_wait =
  test "a broadcast ends a wait before its deadline" (fun () ->
      let woken, late = wait 60_000_000_000 true in
      equal ~msg:"the flag" bool true woken;
      less ~msg:"ns past the deadline" int ~than:0 late)

(* Signals *)

let blocked () = Thread.sigmask SIG_BLOCK []
let faults = Sys.[ sigsegv; sigbus; sigfpe; sigill; sigtrap; sigabrt; sigsys ]

let others =
  Sys.
    [
      sighup;
      sigint;
      sigquit;
      sigpipe;
      sigalrm;
      sigterm;
      sigusr1;
      sigusr2;
      sigchld;
      sigcont;
      sigtstp;
      sigttin;
      sigttou;
      sigvtalrm;
      sigprof;
      sigurg;
      sigxcpu;
      sigxfsz;
    ]

let mask_blocks_all_but_faults =
  test "a mask blocks every signal but those a fault raises" (fun () ->
      if Sys.win32 then skip ~reason:"Windows has no signal masks" ();
      let before = blocked () in
      P.mask ();
      let inside = blocked () in
      P.unmask ();
      let after = blocked () in
      let name s = Sys.signal_to_string s in
      let blocked_of l = List.filter (fun s -> List.mem s inside) l in
      equal ~msg:"blocked fault signals" (list string) []
        (List.map name (blocked_of faults));
      equal ~msg:"blocked other signals" (list string) (List.map name others)
        (List.map name (blocked_of others));
      equal ~msg:"the mask after the pair" (list int) (List.sort compare before)
        (List.sort compare after))

let () =
  exit
    (run "rig.edge"
       [
         group "page" [ page_is_a_power_of_two ];
         group "timeline words" [ words_fill_huge_pages ];
         group "wait"
           [ unsignalled_wait_ends_at_its_deadline; broadcast_ends_wait ];
         group "signals" [ mask_blocks_all_but_faults ];
       ])
