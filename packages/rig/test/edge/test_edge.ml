(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* rig_edge.h's host facts, as Rig_edge_primitive and C callers reach them: the
   clock, the page size and the timed wait. *)

open Windtrap
module P = Rig_edge_primitive

(* [wait ns ~broadcast] waits on a condition for its flag until [ns] nanoseconds
   from now, as rig's callers do, with another thread setting the flag and
   broadcasting once the wait waits if [broadcast]: whether the flag was set,
   and the clock as the wait ended minus its deadline. *)
external wait : int -> bool -> bool * int = "edge_test_wait"

(* Clock *)

let reads_in_order =
  prop "reads in sequence never decrease" (Gen.int_range 2 1000) (fun n ->
      let last = ref (P.now ()) in
      for i = 2 to n do
        let t = P.now () in
        at_least ~msg:(Printf.sprintf "read %d" i) int ~than:!last t;
        last := t
      done)

let reads_across_domains =
  test "a read after another domain's read is not below it" (fun () ->
      let before = P.now () in
      let there = Domain.join (Domain.spawn P.now) in
      let after = P.now () in
      at_least ~msg:"the domain's read" int ~than:before there;
      at_least ~msg:"the read after the join" int ~than:there after)

(* Page size *)

let page_is_a_power_of_two =
  test "the page size is a power of two" (fun () ->
      let n = P.page_bytes () in
      greater ~msg:"the page size" int ~than:0 n;
      equal ~msg:"its bits below the top one" int 0 (n land (n - 1)))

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

let () =
  exit
    (run "rig.edge"
       [
         group "clock" [ reads_in_order; reads_across_domains ];
         group "page" [ page_is_a_power_of_two ];
         group "wait"
           [ unsignalled_wait_ends_at_its_deadline; broadcast_ends_wait ];
       ])
