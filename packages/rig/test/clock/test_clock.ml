(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* rig's time base, as OCaml and C read it, and its deadlines. *)

open Windtrap

external c_now : unit -> int = "clock_test_now"

(* now *)

let reads_in_order =
  prop "reads in sequence never decrease" (Gen.int_range 2 1000) (fun n ->
      let last = ref (Rig_clock.now ()) in
      for i = 2 to n do
        let t = Rig_clock.now () in
        at_least ~msg:(Printf.sprintf "read %d" i) int ~than:!last t;
        last := t
      done)

(* [read] between two of [Rig_clock.now]'s. *)
let between read () =
  let before = Rig_clock.now () in
  let t = read () in
  let after = Rig_clock.now () in
  at_least ~msg:"the read after the first" int ~than:before t;
  at_least ~msg:"the last read" int ~than:t after

let reads_across_domains =
  test "another domain reads the same clock"
    (between (fun () -> Domain.join (Domain.spawn Rig_clock.now)))

let reads_from_c = test "C reads the same clock" (between c_now)

let allocates_nothing =
  test "a read allocates nothing" (fun () ->
      let before = Gc.minor_words () in
      for _ = 1 to 1000 do
        ignore (Sys.opaque_identity (Rig_clock.now ()))
      done;
      equal ~msg:"words" int 0 (int_of_float (Gc.minor_words () -. before)))

(* after *)

(* [t + ns], or [max_int] past the range of [int]. A time is at least [0], so
   the sum wraps only for a positive [ns], to below [t]. *)
let plus t ns = if ns > 0 && t + ns < t then max_int else t + ns

(* [after ns] counts from a reading between these two. *)
let counts_from_now ns =
  let before = Rig_clock.now () in
  let until = Rig_clock.after ns in
  let later = Rig_clock.now () in
  at_least ~msg:"from the reading before" int ~than:(plus before ns) until;
  at_most ~msg:"from the reading after" int ~than:(plus later ns) until

let after_any_duration =
  prop "after ns is ns from now"
    ~examples:[ 0; 1; -1; min_int; max_int - 1; max_int ]
    Gen.int counts_from_now

(* The sum passes [max_int] by [past], at most the time itself, past which [ns]
   would be no [int]: a system that just started reads a small time. *)
let after_near_the_end =
  prop "after ns is max_int once the sum passes it"
    (Gen.int_range (-3_600_000_000_000) 3_600_000_000_000) (fun drawn ->
      let t = Rig_clock.now () in
      let past = Int.min drawn t in
      cover "past the range of int" (past > 0);
      cover "within it" (past < 0);
      let ns = max_int - t + past in
      counts_from_now ns;
      if past >= 0 then equal ~msg:"the time" int max_int (Rig_clock.after ns))

let () =
  exit
    (run "rig.clock"
       [
         group "now"
           [
             reads_in_order;
             reads_across_domains;
             reads_from_c;
             allocates_nothing;
           ];
         group "after" [ after_any_duration; after_near_the_end ];
       ])
