/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The host's worker threads.

   The pool is the set of threads that run work on the host for one
   process. It holds two sets of workers: compute workers, which nx's CPU
   kernels and the host's launches in rig share, and blocking workers, for
   jobs whose bodies wait on the system, such as rig.disk's reads. A
   caller hands the pool a job with rig_pool_run, or rig_pool_run_blocking
   for a blocking job, which runs it on the calling thread and on the
   workers of its kind.

   A job is a range of units [0, total) cut into contiguous chunks, run on
   at most a given number of threads, which call the job's body on the
   chunks they claim. The calling thread is worker 0, and the pool's
   workers take the other indices. Threads claim chunks as they go, so a
   thread that finishes early runs chunks another would have run. A job
   returns once every chunk has run. Only one job of each kind runs on
   several threads at a time (see Jobs and Blocking jobs).

   Workers block every signal except those a body raises itself (SIGSEGV,
   SIGBUS, SIGFPE, SIGILL, SIGTRAP, SIGABRT, SIGSYS). A signal sent to the
   process therefore reaches one of the program's own threads, and a fault
   in a body is delivered on the thread that runs it. A profiler that
   samples threads by SIGPROF never samples a worker.

   The life of the pool goes like this:

     1. A job makes the workers of its kind it asks for that the pool
        lacks, before it opens, on the thread that begins it: a compute job
        up to rig_pool_cores () - 1, a blocking job past the cores too (see
        Blocking jobs). The workers of a kind therefore number the most any
        job of that kind ran on, less one. rig_pool.mli states what a
        worker takes from the thread that makes it.
     2. Each job calls on the workers it needs. A compute worker that waits
        for a job spins for a moment before it sleeps (see Jobs), and a
        blocking worker sleeps at once.
     3. The workers live until the process exits. fork waits for a running
        compute job on several threads to end, but not for a blocking job
        (see Blocking jobs), and the child makes workers of its own at its
        first job of each kind on several threads.

   No job fails. A pool that cannot make every worker runs its jobs on
   those it made, down to the calling thread alone. On a system without
   threads, neither POSIX's nor Windows', it makes none: every job runs on
   the calling thread, in one call as worker 0. Each worker is a thread
   of the process, which counts against the threads the system lets its
   user run (RLIMIT_NPROC on Linux) and those of its cgroup (pids.max)
   while the process lives. Where the system refuses one, a blocking job
   runs on the workers made, so it has fewer of its bodies in flight, and a
   later blocking job that asks for more tries again; a thread the program
   starts itself is refused instead once the workers hold the budget. Every
   function may be called from any thread, concurrently with others.

   References. The counts of cores come from sched_getaffinity(2), the
   cpu.max files of the Linux kernel's cgroup v2
   (Documentation/admin-guide/cgroup-v2.rst), the cpu_capacity and
   acpi_cppc/highest_perf files of its CPUs
   (Documentation/ABI/testing/sysfs-devices-system-cpu, and
   Documentation/admin-guide/acpi/cppc_sysfs.rst), from sysctl(3) on macOS,
   and from GetActiveProcessorCount on Windows. */

#ifndef RIG_POOL_H
#define RIG_POOL_H

#include <stddef.h>
#include <stdint.h>

/* On Windows each library's stubs are a DLL, which flexdll links when a
   bytecode program or a toplevel loads it. A direct call reaches 2 GiB, and
   another DLL may lie farther. Outside rig.pool these functions are dllimport,
   so each call goes through a pointer, which reaches any address. rig.pool's
   dune defines RIG_POOL_EXTERN as extern for its own C. */
#ifndef RIG_POOL_EXTERN
#ifdef _WIN32
#define RIG_POOL_EXTERN __declspec(dllimport) extern
#else
#define RIG_POOL_EXTERN extern
#endif
#endif

/* A cache line on Apple silicon, and the pair of lines x86 fetches
   together: memory that threads write apart is split on multiples of it. */
#define RIG_LINE_BYTES 128

/* Cores

   A caller sizes a job by two counts of the host's cores: the cores, which
   bound the threads of a compute job, and the performance cores, those that
   run compute-bound work at more than half the speed of the fastest. A job
   of compute-bound chunks of equal size is sized by the performance cores,
   since a chunk that a slower core claims takes longer and delays the end
   of the job. Rig_pool's interface, rig_pool.mli, states when and from
   what the cores are counted, and when a child of fork counts them again.
   A call of either function before Rig_pool's initialiser, or where the
   environment variable RIG_CORES holds a value that rig_pool.mli refuses,
   stops the process with a message. */

/* rig_pool_cores () is the number of the host's cores, the most threads a
   compute job runs on. 1 <= rig_pool_cores ().

   It is min (h, e), where e is the value of RIG_CORES, unbounded where it
   is unset. On Linux h is min (a, ceil q), where a is the number of CPUs
   of the affinity mask that rig_pool.mli names, or of the online CPUs if
   that mask cannot be read, and ceil q is rig_pool_cgroup_cpus (""), a
   alone where that is -1. On macOS h is the physical cores, on Windows the
   active processors of every group, elsewhere the online CPUs. On a system
   without threads rig_pool_cores () is 1. */
RIG_POOL_EXTERN int rig_pool_cores(void);

/* rig_pool_performance_cores () is the number of the host's performance
   cores. 1 <= rig_pool_performance_cores () <= rig_pool_cores ().

   On macOS it is the performance cores (hw.perflevel0.physicalcpu) where the
   host reports them. On Linux it is at most rig_pool_cores (), and counts
   the CPUs of the affinity mask that rig_pool.mli names whose rating is
   more than half the largest of theirs: the cpu_capacity the kernel reports
   for each of them, or else the highest performance ACPI CPPC reports for
   each (acpi_cppc/highest_perf). Elsewhere, and on a host that reports
   neither, it is rig_pool_cores (). */
RIG_POOL_EXTERN int rig_pool_performance_cores(void);

/* rig_pool_thread_cores () is the most threads a compute job of the
   calling thread runs on: min (rig_pool_cores (), a), where a is, on
   Linux, the number of CPUs of the calling thread's affinity mask as its
   compute jobs see it (rig_pool.mli), read anew at each call before its
   first one, and is unbounded elsewhere. A job that waits on
   the system yet is bounded as a compute job is, such as rig.disk's read
   of a long run, sizes a blocking job by it. */
RIG_POOL_EXTERN int rig_pool_thread_cores(void);

/* Jobs

   A job of total >= 1 units has c chunks and runs on at most t threads,
   the arguments of rig_pool_run bounded:

     c = min (max (chunks, 1), total)
     t = min (max (threads, 1), rig_pool_thread_cores (), c)

   With total = q c + r, 0 <= r < c, chunk i, for 0 <= i < c, is exactly

     [lo, hi) = [i q + min (i, r), (i + 1) q + min (i + 1, r))

   for every total and c. The chunks partition [0, total) in order: the
   first r hold q + 1 units, the others q, and none is empty.

   A job on n > 1 threads cuts its chunks into n strips, strip w worker
   w's, by the same rule over units. With total = Q n + R, 0 <= R < n,
   strip k, for 0 <= k < n, is the chunks [s k, s (k + 1)), where s k is
   the chunk that holds unit k Q + min (k, R), and s n = c. No strip is
   empty, and each holds between Q - q and Q + q + 1 units, within a chunk
   of total / n. A strip is the same in every job of the same total, chunks
   and threads.

   A thread claims a run of consecutive chunks of one strip at a time, its
   own strip's before the others', each strip's in index order, and runs it
   in one call. A run is a fraction of the strip's chunks left, and one
   chunk where they are few or the job has fewer than 16 chunks a thread,
   so a job of many short chunks costs few claims, and a job of fewer than
   16 t chunks makes one call a chunk: a costly chunk holds up only the
   thread that claimed it. A thread that finishes early runs chunks another
   would have run, so a thread slowed or taken off its core delays the end
   of the job by about the call it is in. Beyond this, which thread runs
   which chunks, and in which order, is unspecified.

   Only one compute job runs on several threads at a time. A job of t = 1,
   or a job of either kind begun from a body of a job on several threads,
   runs immediately on the calling thread alone, in one call as worker 0.
   Any other compute job first waits for another thread's compute job to
   end.

   A thread of a compute job that waits, for a job or for the end of its
   own, spins for a moment before it sleeps, and keeps its core while it
   spins. Jobs that follow each other closely therefore start without a
   system call, an idle pool takes no core, and other programs get the
   spinning cores only when the system preempts a spinning thread. A thread
   that the system takes off its core inside a job, while every core is
   busy, can end the job late by up to a spin's length, once the job's
   other threads stop spinning. */

/* The type for the function a job calls on each of its ranges. [lo, hi)
   are the range's units, [worker] the index of the thread that runs it, and
   [ctx] the job's context.

   0 <= worker < t <= max (threads, 1), and the calling thread's worker is
   0. A thread keeps its index for the whole job and claims chunks only
   after its last call has returned, so two calls with the same worker never
   overlap and scratch indexed by worker is never shared. An index may run
   no chunk, so per-worker partials start at their identity.

   Calls run in parallel, or one after another on one thread, in any
   interleaving, so a body must not wait for another call, but as Waits
   within a job states. A body must not
   call the OCaml runtime, since a worker is not an OCaml thread, and must
   not fork. A body may begin a job of its own (see Jobs). A body on a
   compute worker has 8 MiB of stack, and on a blocking worker 256 KiB
   (see Blocking jobs), backed by memory as it is touched. On the calling
   thread it has the caller's stack. */
typedef void (*rig_pool_body)(int64_t lo, int64_t hi, int worker, void *ctx);

/* rig_pool_run (threads, total, chunks, body, ctx) runs the job [0, total)
   cut into [chunks] chunks on at most [threads] threads (see Jobs). It
   calls body (lo, hi, worker, ctx) on disjoint ranges [lo, hi) that cover
   [0, total), each made of whole consecutive chunks, and returns once every
   call has returned. A job of total <= 0 calls nothing, and a job that runs
   on one thread makes one call, over [0, total).

   Writes the caller made before the call are visible to every body, and the
   bodies' writes are visible to the caller once it returns.

   A caller should release the OCaml runtime around a job of t > 1. Holding
   it keeps every domain of the program from collecting until the job ends,
   including the time the job waits for another thread's job. */
RIG_POOL_EXTERN void rig_pool_run(int threads, int64_t total, int64_t chunks,
                                  rig_pool_body body, void *ctx);

/* Blocking jobs

   A blocking job is one whose bodies spend their time waiting on the
   system, such as reads of a file that storage serves. Its length is the
   system's, not the cores': a compute job that waited for it, or that had
   to do without the workers it holds, would wait on the system too. So
   blocking jobs run on workers of their own, apart from the compute
   workers, and a blocking job and a compute job never wait for each other.
   Their threads share the cores: a blocking job whose bodies copy memory,
   such as reads of a file the system holds in memory, slows a compute job
   that runs at the same time, as a program's other threads do.

   A blocking job follows the rules of Jobs, with four differences:

   - It runs on at most t = min (max (threads, 1), c) threads, which may
     outnumber the cores: a thread that waits on the system takes no core,
     so its caller sizes the job by the waits it wants at once, such as
     the reads storage serves together.
   - A body on a blocking worker has 256 KiB of stack, since a job may make
     many workers and each reserves its stack's address space. A body that
     waits on the system needs little.
   - Its threads never spin: a worker sleeps as soon as it finds no chunk,
     and the caller as soon as its claims find none, since the next job or
     the job's end comes after a wait on the system, longer than a spin.
   - A blocking job begun while another thread's blocking job runs on
     several threads runs immediately on the calling thread alone, in one
     call as worker 0, since waiting for a job whose end the system decides
     could take any time. For the same reason fork does not wait for a
     running blocking job. */

/* rig_pool_run_blocking (threads, total, chunks, body, ctx) is
   rig_pool_run (threads, total, chunks, body, ctx) for a blocking job (see
   Blocking jobs). */
RIG_POOL_EXTERN void rig_pool_run_blocking(int threads, int64_t total,
                                           int64_t chunks, rig_pool_body body,
                                           void *ctx);

/* Waits within a job

   A body of a compute job may wait for work that a call of the same job
   has claimed and finishes without waiting for the waiter, such as the
   steps of a sweep that a call claimed before the waiter's own: the call
   that claimed it runs it, on a thread of its own or earlier on the
   waiter's. The work's progress is a word that only grows, which the
   waiter reads and the work's call stores with GCC's __atomic functions.
   Only a job on several threads puts a waiter to sleep, and its sleepers
   belong to the compute pool, which a child made by fork abandons as it
   abandons the workers (see the life of the pool above): a wake that held
   the pool's sleepers as the process forked binds nothing in the child. */

/* rig_pool_wait (word, v) returns once [*word] >= v, read with acquire
   ordering. In a body of a compute job on several threads, it spins as a
   waiting thread of the compute pool does (see Jobs), then sleeps until a
   rig_pool_wake that follows a store bringing [*word] to [v]. Anywhere
   else one thread runs the job's calls in order, the claimed work before
   the wait, so the wait is met as it begins: one that is not stops the
   process, since no other thread could meet it. So does every unmet wait
   on a system without threads, where a job is one call on its caller. */
RIG_POOL_EXTERN void rig_pool_wait(const int64_t *word, int64_t v);

/* rig_pool_wake () wakes every thread rig_pool_wait put to sleep, to read
   its word again. A call that moves a word calls it after its store, which
   is sequentially consistent (__ATOMIC_SEQ_CST): a waiter going to sleep
   then either reads the new value or is woken. It costs a load where no
   thread sleeps. */
RIG_POOL_EXTERN void rig_pool_wake(void);

/* Thread ends

   rig_pool_at_thread_exit (drop, v) has drop (v) called when the calling
   thread ends, and answers whether it could register it, 0 if memory ran
   out. A caller answered 0 keeps nothing for the thread past its use,
   such as scratch it meant to reuse, since nothing would free it: it
   frees each use's memory as the use ends. Rig_pool's initialiser stops
   the process if the system refuses the pool the thread-specific key the
   drops need.

   A thread's drops run in reverse order of their registration. A drop may
   register another, which runs after every drop registered before the
   thread ended. A drop runs while the system takes the thread's storage
   apart: a _Thread_local it reads may already be gone, as on macOS, so it
   reaches its data through [v]. Drops do not run on the thread that ends
   the process, nor on a system without threads, whose one thread ends
   with the process. */
RIG_POOL_EXTERN int rig_pool_at_thread_exit(void (*drop)(void *), void *v);

/* For the pool's suite: the Linux counts behind rig_pool_cores () and
   rig_pool_performance_cores (), read from any tree of files. Each function
   reads the files of a Linux host under the directory root, and a root of
   "" reads the host's own. The pool calls them on the host's files, and the
   suite on trees it writes. They read wherever the C library is hosted,
   and are -1 on a freestanding one, which reads no files. */

/* rig_pool_cgroup_cpus (root) is the bound of rig_pool_cores () that the
   process's CPU quota sets, ceil q, read under root from cgroup v2. The
   process's cgroup is the path of the line "0::PATH" in
   root/proc/self/cgroup, found below the cgroup2 mount of
   root/proc/self/mountinfo that holds it. q is the smallest quota / period
   of the cpu.max files of that cgroup and its ancestors up to the mount.
   It is -1 without a quota on those paths, or without cgroup v2. */
RIG_POOL_EXTERN long rig_pool_cgroup_cpus(const char *root);

/* rig_pool_performance_cpus (root, cpus, n) is the number of the [n] CPUs
   [cpus] that are performance cores, read under root. Where each of them
   has a root/sys/devices/system/cpu/cpuN/cpu_capacity, they are those of
   capacity more than half the largest of theirs. Otherwise, where each has
   a root/sys/devices/system/cpu/cpuN/acpi_cppc/highest_perf, they are
   those of highest performance more than half the largest of theirs.
   Otherwise it is -1. */
RIG_POOL_EXTERN long rig_pool_performance_cpus(const char *root,
                                               const int *cpus, long n);

/* For the pool's suite: hook points and reads of the compute pool's state,
   with which the suite holds an interleaving of the protocol of rig_pool.c.

   A hook point is a named place in that protocol. The thread that reaches
   it calls the hook set with rig_pool_set_hook, with its point, on any job
   of either kind, holding whatever the pool holds there. Without a hook,
   the default, a point costs a load and a branch.

   rig_pool_set_hook and rig_pool_set_calloc store a pointer that the
   pool's threads read without ordering. Set each before the pool is made,
   by the first job on several threads or the first rig_pool_threads (),
   and never change it after: a thread in a job may run a point with the
   pointer it read before. */

/* The bit of rig_pool_inside () set while the job is closed. */
#define RIG_POOL_CLOSED ((uint64_t)1 << 63)

/* The hook points of rig_pool.c. A worker is a thread of the pool, never
   the caller. */
typedef enum {
  RIG_POOL_AT_ENTER_OPEN,    /* a worker read the job open, before it adds
                                itself to the threads inside */
  RIG_POOL_AT_ENTER_REFUSED, /* that add found the job closed, before its
                                undo */
  RIG_POOL_AT_LEFT,          /* a worker's leave, or that undo, landed */
  RIG_POOL_AT_ENTERED,       /* a worker entered a job, before it claims */
  RIG_POOL_AT_CHUNK,         /* a thread claimed a run of chunks, before it
                                calls the body on it */
  RIG_POOL_AT_PARK,          /* a worker decided to park, before it takes
                                the parking mutex */
  RIG_POOL_AT_PARKING,       /* a worker set its parked bit, holding the
                                parking mutex, before it reads the job's
                                generation and waits */
  RIG_POOL_AT_TAKING,        /* the caller of a compute job found the pool
                                taken, before it waits for the other
                                thread's job to end */
  RIG_POOL_AT_OPENED,        /* the caller opened a job, before it stores
                                the job's generation */
  RIG_POOL_AT_PUBLISHED,     /* the caller stored the generation, before it
                                wakes the parked workers */
  RIG_POOL_AT_CLAIMED,       /* the caller's claims found no chunk left,
                                before it closes the job */
  RIG_POOL_AT_CLOSED,        /* the caller closed the job, before it waits
                                for the workers inside */
  RIG_POOL_AT_WAITING,       /* the caller set waiting, holding the parking
                                mutex, before it reads the workers inside
                                and sleeps */
  RIG_POOL_AT_COUNTING,      /* a first call of rig_pool_performance_cores
                                rated the host's CPUs, before it publishes
                                the count */
  RIG_POOL_AT_LOT_PARK,      /* rig_pool_wait's spin ended unmet, before
                                it takes the sleepers' mutex */
  RIG_POOL_AT_LOT_COUNTED,   /* rig_pool_wait counted itself a sleeper,
                                holding that mutex, before it reads its
                                word again */
  RIG_POOL_AT_LOT_WAKE,      /* rig_pool_wake read a sleeper, before it
                                takes that mutex */
  RIG_POOL_AT_LOT_WAKING,    /* rig_pool_wake holds that mutex, before its
                                broadcast */
} rig_pool_point;

typedef void (*rig_pool_hook)(rig_pool_point at);

/* rig_pool_set_hook (hook) makes every hook point call hook (at); NULL, the
   default, calls nothing. */
RIG_POOL_EXTERN void rig_pool_set_hook(rig_pool_hook hook);

/* rig_pool_set_calloc (f) makes the pool take the memory of each pool it
   makes or grows from f (n, size) in place of calloc (n, size), one call
   at a time, on the thread whose job, or whose rig_pool_threads (), makes
   or grows it. f may answer NULL, as calloc does on a host out of memory:
   that pool is then not made, or a growth makes no more workers, and the
   job runs on the threads made. NULL, the default, restores calloc. */
RIG_POOL_EXTERN void rig_pool_set_calloc(void *(*f)(size_t n, size_t size));

/* rig_pool_threads () is the number of threads of the compute pool, its
   workers and the caller. Called outside a body, it first makes the pool,
   if it was not, and the workers that a compute job of the calling thread
   on every core would make. It is 1 if the pool cannot be made. */
RIG_POOL_EXTERN int rig_pool_threads(void);

/* rig_pool_inside () is the number of the compute pool's workers inside its
   job, plus RIG_POOL_CLOSED while the job is closed; 0 without a pool. */
RIG_POOL_EXTERN uint64_t rig_pool_inside(void);

/* rig_pool_parked () has bit w set, 1 <= w < 64, while the compute pool's
   worker w has its parked bit, read under the parking mutex: a worker
   whose bit it reads waits for a job, or was woken and has not run since;
   0 without a pool. */
RIG_POOL_EXTERN uint64_t rig_pool_parked(void);

#endif
