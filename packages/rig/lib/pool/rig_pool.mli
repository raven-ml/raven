(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The host's cores and the threads of its pool.

    The host computes on the threads of one {e pool}: the thread that hands it a
    job, and {e workers} that the pool keeps for the life of the process. The C
    of any library that includes [rig_pool.h] shares the pool, whose interface
    is that header. A {e compute job} is one handed to [rig_pool_run], such as a
    CPU kernel of nx or a launch on the host, and its threads compute. A
    {e blocking job} is one handed to [rig_pool_run_blocking], such as a read of
    rig.disk, and its threads wait on the system. Blocking jobs run on workers
    of their own. This module readies the pool as the program starts, and gives
    its two counts to OCaml.

    The host's {e cores} are the most threads a compute job runs on. A blocking
    job may run on more, since its caller sizes it by the waits it wants in
    flight. The cores are counted once, as this module is initialised. That
    happens when the program starts, before its own code runs, or when a
    toplevel or [Dynlink] loads the library later. The cores are the fewest of
    these numbers, and at least [1]:
    - The value of the environment variable [RIG_CORES], where it is set.
    - On Linux, the CPUs that the thread initialising the module may run on, its
      affinity mask, as [taskset], a cpuset or a batch scheduler leaves it. In a
      program that links the library, that thread is the program's first.
    - On Linux, the CPUs that the CPU quota of the process's cgroup v2 and its
      ancestors pays for, rounded up, as a container's CPU limit or systemd's
      [CPUQuota] sets it ([rig_pool_cgroup_cpus] in [rig_pool.h]).

    [RIG_CORES] lowers the cores and never raises them. A value of it that is
    not a positive integer, written in decimal digits alone, makes {!cores} and
    {!performance_cores} raise [Invalid_argument] naming the variable. C may run
    where no exception can be raised, so C that asks the pool for a count, or
    for a job on several threads, stops the process with that message.
    [rig_pool.h] states the count other systems take in place of the last two.

    The {e performance cores} are the number of the CPUs that run compute-bound
    work at more than half the speed of the fastest, at most the cores. A caller
    sizes a job of equal compute-bound chunks by them, since a chunk on a slower
    CPU would end the job late. [rig_pool.h] states how each system rates its
    CPUs.

    A later change of an affinity, a quota or [RIG_CORES] is not seen. On Linux
    a child of [fork] counts the cores and the performance cores again, from the
    affinity of the thread that forked, never more cores than its parent nor
    more performance cores than its parent had counted, so that what the parent
    sized by them stays large enough.

    On Linux a compute job also runs on at most as many threads as the thread
    that begins it has CPUs in its affinity. The pool reads that affinity at the
    thread's first compute job on several threads, and again in a child of
    [fork]; a later change of it is not seen.

    A job that needs more workers than its pool has makes them on the thread
    that begins it, and they live until the process exits. On Linux a worker
    starts with the settings the system copies from that thread, such as its
    affinity, nice value, seccomp filters and Landlock domain, and the pool
    changes only the signals it blocks ([rig_pool.h]). A setting made after a
    worker started does not reach it, unless the system makes it on every thread
    of the process, as [taskset -a] or a cpuset does. A program restricts its
    workers by restricting, before their first jobs, the threads that begin
    them.

    Only one compute job runs on several threads at a time, so [n] threads that
    begin compute jobs in parallel compute on at most [cores () + n - 1]
    threads. *)

val cores : unit -> int
(** [cores ()] is the number of the host's cores, [rig_pool_cores ()], at least
    [1].

    Raises [Invalid_argument] if [RIG_CORES] holds a value that is not a
    positive integer. *)

val performance_cores : unit -> int
(** [performance_cores ()] is the number of the host's performance cores,
    [rig_pool_performance_cores ()], at least [1] and at most {!cores}[ ()].

    Raises [Invalid_argument] if [RIG_CORES] holds a value that is not a
    positive integer. *)
