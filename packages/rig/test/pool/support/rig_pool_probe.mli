(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the pool's suites and bench share: probes of [rig_pool.h], whose bodies
    record what the pool did (rig_pool_probe_stubs.c), and the suites' waits.

    A probe that waits for another call of its job, which [rig_pool.h] forbids a
    body, gives up after its patience, half the test's limit of
    [WINDTRAP_TIMEOUT] seconds, or 300 s where that is unset. A pool that breaks
    a promise then fails the test with the probe's answer, before the limit. *)

(** {1:kinds Kinds of job} *)

(** The kind of a job ([rig_pool.h]): a compute job runs through
    [rig_pool_run], a blocking job through [rig_pool_run_blocking]. A probe's
    [?kind] defaults to [Compute]. *)
type kind = Compute | Blocking

(** {1:recorded Recorded jobs} *)

type call = { lo : int64; hi : int64; worker : int; thread : int }
(** A body's call: its range [\[lo, hi)], its worker index, and its thread,
    numbered in the order of the threads' first calls, the caller's 0. *)

type job = { calls : call list; count : int; overlaps : int }
(** A job's calls in the order they began, the number of calls, and the calls
    that began while another call of their worker ran. *)

val record :
  ?kind:kind -> threads:int -> total:int64 -> chunks:int64 -> unit -> job
(** [record ~kind ~threads ~total ~chunks ()] runs that job and is its calls.
    Each call lasts 1 us, so that several threads take part and an overlap
    shows. *)

val visibility : ?kind:kind -> jobs:int -> threads:int -> unit -> int * int
(** [visibility ~kind ~jobs ~threads ()] runs [jobs] jobs of [threads] threads, each
    reading what the caller wrote before it and writing what the caller reads
    after it, and is (values the bodies read stale, values the caller read
    stale). *)

val nested :
  ?kinds:kind * kind ->
  threads:int ->
  outer:int ->
  inner:int ->
  unit ->
  int * int * int * int
(** [nested ~kinds ~threads ~outer ~inner ()] runs a job of [outer] units whose
    every call runs a job of [inner] units, of the kinds [kinds] names in that
    order, and is (outer units run, inner jobs not run in
    one call, inner calls off their body's thread or not worker 0, inner units
    not run once). *)

val balance : int -> bool
(** [balance chunks] is whether, in a job of [chunks] chunks of one unit on two
    threads, the units after the call that runs unit 0 ran while it lasted. *)

val first_calls :
  ?kind:kind ->
  threads:int ->
  total:int64 ->
  chunks:int64 ->
  unit ->
  int64 array
(** [first_calls ~kind ~threads ~total ~chunks ()] runs that job, whose threads'
    first calls wait until each of [threads] workers began one, and is each
    worker's first call's [lo], [-1L] for a worker that made none within the
    probe's patience. Every thread thus claims once before any claims again. *)

(** {1:observed Jobs observed from another domain} *)

val reset : unit -> unit
(** [reset ()] clears what {!hold} and {!counted} recorded. *)

val hold : ?kind:kind -> only_worker:bool -> unit -> bool
(** [hold ~kind ~only_worker ()] runs a job of two chunks on two threads whose
    chunks, or with [only_worker] the worker's once both began, wait for
    {!hold_release}. It is whether they were released within the probe's
    patience. *)

val hold_arrived : unit -> int
(** [hold_arrived ()] is the chunks of {!hold}'s job that began. *)

val hold_release : unit -> unit
(** [hold_release ()] releases {!hold}'s chunks. *)

val counted :
  ?kind:kind -> threads:int -> total:int64 -> chunks:int64 -> unit -> unit
(** [counted ~kind ~threads ~total ~chunks ()] runs that job, counting its
    calls. *)

val meet : kind -> bool
(** [meet kind] runs a job of [kind] of two chunks on two threads whose chunks
    wait for each other, and is whether they met: whether two threads ran them
    at once. A chunk gives up waiting after the probe's patience. *)

val counted_calls : unit -> int
(** [counted_calls ()] is the calls {!counted} made since {!reset}. *)

(** {1:waits Waits within a job} *)

val chain : threads:int -> steps:int -> slow_every:int -> int * int
(** [chain ~threads ~steps ~slow_every] runs a compute job of [threads] chunks
    on [threads] threads whose calls claim [steps] steps in order from a shared
    counter. Step [s] waits with [rig_pool_wait] until a progress word is [s],
    then adds 1 to it and calls [rig_pool_wake]; where [slow_every > 0], every
    [slow_every]-th step first takes 2 ms, long enough that its waiter sleeps.
    It is (the word at the end, the steps whose add did not answer [s + 1]). *)

(** {1:ends Thread ends} *)

val at_thread_exit : drops:int -> depth:int -> int * int array
(** [at_thread_exit ~drops ~depth] runs a thread that registers [drops] drops
    with [rig_pool_at_thread_exit], the [i]-th recording [i], then, where
    [depth > 0], a chained drop [depth], and waits for the thread's end. Chained
    drop [d] records [1000 + d] and registers chained drop [d - 1], down to [1].
    It is (the registrations that answered 1, the records in the order the drops
    ran), or [-1] registrations where the thread could not be made. A chained
    drop that could not register the next records [-1]. *)

(** {1:host The host}

    The probes of a host fact are [-1] where the host lacks it. *)

val cores : unit -> int
(** [cores ()] is [rig_pool_cores ()]. *)

val performance_cores : unit -> int
(** [performance_cores ()] is [rig_pool_performance_cores ()]. *)

val cgroup_cpus : string -> int
(** [cgroup_cpus root] is the cgroup bound of [rig_pool_cores ()], ceil q, read
    from the tree of files under the directory [root] as the pool reads the
    host's under [/]: [-1] without a quota (rig_pool.h). *)

val performance_cpus : string -> int array -> int
(** [performance_cpus root cpus] is the number of [cpus] that are performance
    cores, read from the tree of files under the directory [root] as the pool
    reads the host's under [/]: [-1] if one of them has neither a capacity nor
    a CPPC highest performance (rig_pool.h). *)

val sysctl : string -> int
(** [sysctl name] is the integer the sysctl [name] reads (macOS). *)

val active_processors : unit -> int
(** [active_processors ()] is the processors active in every group (Windows). *)

val pinned_cores : unit -> int * int
(** [pinned_cores ()] pins the calling thread to one CPU of its affinity, reads
    the cores, restores the affinity and reads them again (Linux). *)

val needs_two_cores : unit -> unit
(** [needs_two_cores ()] skips the running test on a host of one core. It calls
    [rig_pool_cores] only when run: test_pool's affinity child must call nothing
    of the pool before it pins itself. *)

val needs_fork : unit -> unit
(** [needs_fork ()] skips the running test where GCC compiled the C with
    AddressSanitizer. GCC's runtime holds no allocator lock across fork, so a
    child forked beside the pool's workers can inherit one that a worker held,
    and hang. A test calls it before it forks. *)

(** {1:waits Waits} *)

val settle : (unit -> 'a) -> ('a -> bool) -> 'a
(** [settle read ok] reads [read ()] every millisecond until [ok] holds of the
    value, and is that value. *)

val await : string -> (unit -> bool) -> unit
(** [await why ready] polls [ready] every millisecond until it holds. A wait
    that the test's timeout ends writes [why] on a line of standard error, which
    a failing test's report shows, and raises the exception again with its
    backtrace. *)

val finishes : string -> (unit -> 'a) -> 'a
(** [finishes what f] is [f ()], run on a domain of its own, so that the test's
    timeout ends a wait for a job that never returns. Such a wait writes
    [what had not returned] as {!await} does. *)

val while_held : ?kind:kind -> (unit -> 'a) -> 'a
(** [while_held ~kind f] is [f ()], run while another domain's job of [kind]
    of two threads runs: every chunk of it waits until [f] has returned. *)
