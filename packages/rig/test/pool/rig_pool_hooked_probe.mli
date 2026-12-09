(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Interleavings of [rig_pool.h]'s protocol, held
    (rig_pool_hooked_probe_stubs.c).

    A hook on the pool's hook points ([rig_pool.h]), set as this library
    loads, stops the caller and chosen workers at named points until the others
    reach theirs, so each scenario runs one timeline, given in its stub's
    comment. POSIX only.

    Each scenario is [(timed_out, values)]: [timed_out] names the event a hold
    waited for in vain, [""] when the timeline held, and [values] are what the
    scenario observed, in the order its doc lists them. *)

type answer = string * int array
(** The type for a scenario's answer. *)

(** {1:entering Entering and closing} *)

val stale_add : unit -> answer
(** [stale_add ()] holds a worker's add on a closed job until the next job
    opened and closed. Its values: the next job's count at its close, whether
    closed was set then (1), whether the undo began before that job returned
    (1), whether the count was closed after, the chunks of either job not run
    once, the chunks of the next job off worker 0, whether the held worker
    entered a job. *)

val late_entry : int -> answer
(** [late_entry w] holds worker [w], which saw a job of three threads open,
    until the next job of two threads opened unpublished; [w] enters that job.
    Its values: whether [w] entered, the chunks of either job not run once, the
    chunks of the second off workers 0 and 1, those it ran on [w]. *)

(** {1:waiting Waiting and waking} *)

val caller_sleeps : held:bool -> answer
(** [caller_sleeps ~held] runs a job whose worker's chunk outlasts the caller's
    spin, so the caller sleeps until the worker leaves. With [held], the caller
    holds between setting waiting and reading the count until the worker left.
    Its values: whether the caller set waiting, with [held] whether the worker
    left while it held, the chunks not run once. *)

(** The order of worker 1's parking and a job's publication. *)
type wake_order =
  | Bit_first  (** It sets its parked bit, then the job is published. *)
  | Decision_first
      (** It decides to park, the job is published, then it sets its bit. *)
  | Asleep  (** It sleeps, then the job is published. *)

val wake : wake_order -> answer
(** [wake order] parks worker 1 against a job's publication in [order]. Its
    values: whether worker 1 ran a chunk, the chunks not run once. *)

val narrow_burst : unit -> answer
(** [narrow_burst ()] runs jobs of two threads until worker 2 parks, then a job
    of three. Its values: whether worker 2 parked, whether it ran a chunk of the
    job of three, the chunks of the narrow jobs and of that job not run once. *)

val narrow_wake : unit -> answer
(** [narrow_wake ()] runs a job of two threads while workers 1 and 2 sleep,
    and watches worker 2 for 20 ms after it. Its values: whether worker 1 ran a
    chunk, whether worker 2 parked again, the chunks not run once. *)

val caller_closes : blocking:bool -> answer
(** [caller_closes ~blocking] runs a job of two threads, a blocking one where
    [blocking], whose caller holds once it closed the job until its worker,
    inside until then, left. Its values: whether the caller set waiting, the
    chunks not run once. *)

val worker_parks : unit -> answer
(** [worker_parks ()] runs 7 blocking jobs of two threads, each of which its
    worker runs a chunk of. Its value: the least nanoseconds, over the jobs,
    from the worker's leave to its decision to park. *)

val take_waits : unit -> answer
(** [take_waits ()] runs a compute job of two threads whose chunks hold, and
    once one began, another thread's compute job of two threads, until that
    thread finds the pool taken or runs a chunk; then the first job's chunks go
    on. Its values: whether the second job's thread found the pool taken, its
    chunks run by then, the chunks of the first and second jobs not run once. *)

(** {1:lot Waits within a job} *)

val lot_wake : counted_first:bool -> answer
(** [lot_wake ~counted_first] runs a job of two threads whose caller waits with
    [rig_pool_wait] for a word its worker 1 stores, then wakes with
    [rig_pool_wake]. With [counted_first], the caller counts itself a sleeper
    and holds, under the sleepers' mutex, until the worker stored and read it
    among the sleepers; else the caller holds as its spin ends, before that
    mutex, until the worker stored and its wake returned. Its values: with
    [counted_first] whether the worker read a sleeper, else whether its wake
    returned before the caller counted itself; the chunks not run once. *)

(** {1:fork Fork} *)

val fork_parked : unit -> answer
(** [fork_parked ()] forks while worker 1 holds the parking mutex; the child
    runs a job on every core. Its value: the child's exit status, the number of
    its chunks not run once. *)

val fork_running : unit -> answer
(** [fork_running ()] forks while another thread's job runs a body of 50 ms; the
    child runs a job on every core. Its values: whether fork returned after the
    body ended, the child's exit status. *)

val unmade : unit -> answer
(** [unmade ()] forks a child whose pool is not made yet; it runs a job on every
    core with each of the pool's three callocs refused in turn, then
    one with none refused. Its value: the child's exit status, [0] when every
    job ran each chunk once on the caller alone while the pool could not be
    made, and on a worker once it could. *)

val first_cores : unit -> answer
(** [first_cores ()] runs in a process that has not read the performance cores.
    A thread makes the first call of [rig_pool_performance_cores] and holds once
    it rated the CPUs, while another forks; the child reads the performance
    cores and runs a job on every core. Its value: the child's exit status, the
    number of its chunks not run once. *)

val fork_lot : unit -> answer
(** [fork_lot ()] forks while a thread outside any job holds the mutex of
    [rig_pool_wait]'s sleepers in [rig_pool_wake], after another thread's job
    whose waiter slept there ended. The child runs a job of two threads whose
    worker 1 stores once the caller, waiting for it, counted itself a sleeper.
    Its value: the child's exit status: the number of its chunks not run once,
    plus 4 if the caller did not count itself. *)
