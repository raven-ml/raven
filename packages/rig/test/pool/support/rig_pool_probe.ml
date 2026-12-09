(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

type kind = Compute | Blocking

let blocking = function Compute -> false | Blocking -> true

(* Recorded jobs *)

type call = { lo : int64; hi : int64; worker : int; thread : int }
type job = { calls : call list; count : int; overlaps : int }

external record_raw :
  bool -> int -> int64 -> int64 -> (int64 * int64 * int * int) array * int * int
  = "rig_pool_test_record"

let record ?(kind = Compute) ~threads ~total ~chunks () =
  let calls, count, overlaps = record_raw (blocking kind) threads total chunks in
  let call (lo, hi, worker, thread) = { lo; hi; worker; thread } in
  { calls = List.map call (Array.to_list calls); count; overlaps }

external visibility_raw : bool -> jobs:int -> threads:int -> int * int
  = "rig_pool_test_visibility"

let visibility ?(kind = Compute) ~jobs ~threads () =
  visibility_raw (blocking kind) ~jobs ~threads

external nested_raw :
  bool -> bool -> threads:int -> outer:int -> inner:int -> int * int * int * int
  = "rig_pool_test_nested"

let nested ?(kinds = (Compute, Compute)) ~threads ~outer ~inner () =
  nested_raw (blocking (fst kinds)) (blocking (snd kinds)) ~threads ~outer
    ~inner

external balance : int -> bool = "rig_pool_test_balance"

external first_calls_raw : bool -> int -> int64 -> int64 -> int64 array
  = "rig_pool_test_first_calls"

let first_calls ?(kind = Compute) ~threads ~total ~chunks () =
  first_calls_raw (blocking kind) threads total chunks

(* Jobs observed from another domain *)

external reset : unit -> unit = "rig_pool_test_reset"
external hold_raw : bool -> only_worker:bool -> bool = "rig_pool_test_hold"

let hold ?(kind = Compute) ~only_worker () = hold_raw (blocking kind) ~only_worker

external hold_arrived : unit -> int = "rig_pool_test_hold_arrived"
external hold_release : unit -> unit = "rig_pool_test_hold_release"

external counted_raw : bool -> threads:int -> total:int64 -> chunks:int64 -> unit
  = "rig_pool_test_counted"

let counted ?(kind = Compute) ~threads ~total ~chunks () =
  counted_raw (blocking kind) ~threads ~total ~chunks

external meet_raw : bool -> bool = "rig_pool_test_meet"

let meet kind = meet_raw (blocking kind)

external counted_calls : unit -> int = "rig_pool_test_counted_calls"

(* Waits within a job *)

external chain : threads:int -> steps:int -> slow_every:int -> int * int
  = "rig_pool_test_chain"

(* Thread ends *)

external at_thread_exit : drops:int -> depth:int -> int * int array
  = "rig_pool_test_at_thread_exit"

external thread_cores : unit -> int = "rig_pool_test_thread_cores"

external threads_in_body : int -> int * int = "rig_pool_test_threads_in_body"

(* The host *)

let cores = Rig_pool.cores
let performance_cores = Rig_pool.performance_cores

external cgroup_cpus : string -> int = "rig_pool_test_cgroup_cpus"

external performance_cpus : string -> int array -> int
  = "rig_pool_test_performance_cpus"

external sysctl : string -> int = "rig_pool_test_sysctl"
external active_processors : unit -> int = "rig_pool_test_active_processors"
external pin : int -> bool = "rig_pool_test_pin"
external unpin : unit -> bool = "rig_pool_test_unpin"
external narrow : int -> int -> bool = "rig_pool_test_narrow"
external forbid_affinity : unit -> bool = "rig_pool_test_forbid_affinity"
external mask : unit -> int array = "rig_pool_test_mask"
external lower_rating : int -> string -> bool = "rig_pool_test_lower_rating"
external renice : int -> bool = "rig_pool_test_renice"
external filter : unit -> bool = "rig_pool_test_filter"
external sandbox : unit -> bool = "rig_pool_test_sandbox"

type trait = Cpus | Nice | Filtered | Sandboxed

external worker_traits_raw : bool -> int -> trait -> string -> int array
  = "rig_pool_test_worker_traits"

let worker_traits ?(kind = Compute) n trait =
  worker_traits_raw (blocking kind) n trait Sys.executable_name

external gcc_asan : unit -> bool = "rig_pool_test_gcc_asan" [@@noalloc]

let needs_two_cores () =
  if cores () < 2 then Windtrap.skip ~reason:"the host has one core" ()

let needs_fork () =
  if gcc_asan () then
    Windtrap.skip
      ~reason:"GCC's AddressSanitizer holds no allocator lock across fork" ()

(* Waiting *)

let settle read ok =
  let rec poll () =
    let v = read () in
    if ok v then v
    else (
      Unix.sleepf 0.001;
      poll ())
  in
  poll ()

let await why ready =
  match settle ready Fun.id with
  | (_ : bool) -> ()
  | exception e ->
      let bt = Printexc.get_raw_backtrace () in
      prerr_endline why;
      Printexc.raise_with_backtrace e bt

let finishes what f =
  let result = Atomic.make None in
  let d =
    Domain.spawn (fun () ->
        Atomic.set result
          (Some (match f () with v -> Ok v | exception e -> Error e)))
  in
  await (what ^ " had not returned") (fun () ->
      Option.is_some (Atomic.get result));
  Domain.join d;
  match Option.get (Atomic.get result) with Ok v -> v | Error e -> raise e

let while_held ?kind f =
  reset ();
  let held = Domain.spawn (fun () -> hold ?kind ~only_worker:false ()) in
  match
    await "the held job did not begin" (fun () -> hold_arrived () >= 1);
    f ()
  with
  | v ->
      hold_release ();
      Windtrap.equal ~msg:"the held job ran until released" Windtrap.bool true
        (Domain.join held);
      v
  | exception e ->
      hold_release ();
      ignore (Domain.join held);
      raise e
