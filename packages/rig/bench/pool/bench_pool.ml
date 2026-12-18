(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* The host pool's jobs, as a kernel runs them.

   Launches are empty jobs: what the pool costs a caller, on 2 threads and on
   every core. A job of 2 threads runs while the other workers are parked, and
   pays no wake for them. A job of one 2 us chunk per core needs every thread to
   start within a chunk's time, or another thread runs its chunk after its own.
   Thumper calls a case back to back, so workers that a job's predecessor ran
   still spin; the row 150 us apart keeps the caller busy that long before each
   job, past the spin window, where the job wakes parked workers.

   Claims are a job of 65,536 empty chunks, which the threads claim in runs:
   what the claims cost beyond launch/empty-all-cores. An empty job ends sooner
   the fewer threads take part, so a pool that wakes its workers late reads
   lower here.

   Compute jobs are 65,536 units of 64 dependent multiply-adds, 8 chunks a
   thread: on every core, and on the performance cores with the cost skewed (the
   costliest units first, the threads balanced by claiming). Again in chunks of
   one unit, claimed in runs, skewed on the performance cores, where a run must
   not hold the costliest units on one thread; it runs as fast as 8 chunks a
   thread. Uneven chunks are 12 units of about 2 us a thread in 8 chunks a
   thread, of 2 units and of 1: each thread's strip must hold its share of the
   units, not of the chunks, or some threads end late.

   Memory jobs fill 4 MiB of floats on every core, 8 chunks a thread, which the
   cores' caches hold from one job to the next only if each core stores the same
   part of it every time. *)

(* Jobs *)

external empty : int -> int -> int -> unit = "rig_pool_bench_empty" [@@noalloc]
external busy : int -> unit = "rig_pool_bench_busy" [@@noalloc]

external compute : int -> int -> int -> int -> bool -> unit
  = "rig_pool_bench_compute"
[@@noalloc]

external fill : int -> int -> unit = "rig_pool_bench_fill" [@@noalloc]

let cores = Rig_pool_probe.cores ()
let fast = Rig_pool_probe.performance_cores ()
let us = 1_000
let units = 1 lsl 16
let chunks_per_thread = 8

(* The multiply-adds of a unit, about 80 ns on a performance core. *)
let unit_steps = 64

(* 24 units, about 2 us on a performance core. *)
let chunk_units = 24

let launch =
  let job threads () = empty threads threads threads in
  let chunks () = compute cores (chunk_units * cores) cores unit_steps false in
  let after gap () =
    busy gap;
    chunks ()
  in
  Thumper.group "launch"
    [
      Thumper.bench "empty-2-threads" (job 2);
      Thumper.bench "empty-all-cores" (job cores);
      Thumper.bench "2us-chunks-all-cores" chunks;
      Thumper.bench "2us-chunks-all-cores-150us-apart" (after (150 * us));
    ]

let claim =
  let chunks = 65_536 in
  Thumper.group "claim"
    [
      Thumper.bench "65536-empty-chunks-all-cores" (fun () ->
          empty cores chunks chunks);
    ]

let compute =
  let job ?(skewed = false) threads () =
    compute threads units (chunks_per_thread * threads) unit_steps skewed
  in
  (* 1.5 units a chunk: chunks of 2 units, then of 1, as an nx kernel of 8
     chunks a thread cuts a job of few, costly units. *)
  let uneven () =
    let chunks = chunks_per_thread * cores in
    compute cores (chunks * 3 / 2) chunks (chunk_units * unit_steps) false
  in
  Thumper.group "compute"
    [
      Thumper.bench "balanced-all-cores" (job cores);
      Thumper.bench "skewed-performance-cores" (job ~skewed:true fast);
      Thumper.bench "uneven-chunks-all-cores" uneven;
      Thumper.bench "skewed-performance-cores-65536-chunks" (fun () ->
          compute fast units units unit_steps true);
    ]

let memory =
  let chunks = chunks_per_thread * cores in
  Thumper.group "memory"
    [
      Thumper.bench "fill-4MiB-all-cores" (fun () -> fill cores chunks);
    ]

(* The process's CPU time counts what spinning workers spend. A batch of at
   least 50 ms spans several of the scheduler's time slices. *)
let config =
  Thumper.Config.(
    default |> batch_floor 0.05
    |> metrics Thumper.Metric.[ wall_time; cpu_time; alloc_words ])

let () = exit (Thumper.run ~config "rig_pool" [ launch; claim; compute; memory ])
