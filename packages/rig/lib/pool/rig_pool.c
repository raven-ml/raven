/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The host's cores and worker threads (rig_pool.h).

   A system has threads where it has POSIX threads or Windows': there the
   pools below run a job of t > 1 threads. Elsewhere the host has one core
   and every job is one call on its caller, as on a system whose pool can
   make no worker.

   One pool per process and kind of job, compute or blocking, each of
   persistent workers made as its jobs ask for them (see grow), the compute
   pool's up to rig_pool_cores () - 1. The two share only the lock that makes
   them and the fork handlers (see Fork); everything else below holds of
   each alone. A job is published behind a
   generation counter; its threads claim runs of chunk indices from a
   counter per strip, their own first (see claim). A worker enters the job
   before it claims, while the caller has not closed it. The caller closes the job
   once its own claims find no chunk left and waits only for the workers
   inside, so a worker late to see the job, or kept off its core by the
   system, delays nothing.

   On t > 1 threads, worker w's strip is the chunks rig_pool.h states,
   about total / t units, none empty, where t counts only the workers
   made. A strip is the same in
   every job of the same total, chunks and threads, so a job run again over
   the same memory finds each strip in the caches of the core that ran it.
   A thread claims its own strip's chunks in index order, then those left in
   each other strip in turn, from worker w + 1's on, in index order within
   each. A thread that never comes to the job leaves its whole strip to the
   others. A run holds at most max (1, floor (s / claim_split)) chunks of a
   strip of s left, and one in a job of fewer than 16 t chunks, whatever
   its strips hold, so such a job makes one call a chunk.

   Compute jobs come in bursts, such as the kernels of a compiled program a
   few microseconds apart. A waiting thread of the compute pool spins for
   spin_ns before it parks on a condition variable, and a job wakes the
   parked workers only if one of its own threads is among them, so a job's
   publication costs no system call. A blocking job lasts as long as the
   system's waits, so the blocking pool's threads park at once. */

#define _GNU_SOURCE

#include "rig_pool.h"

#include "rig_clock.h"

#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

/* Hook points (rig_pool.h): the suite sets a hook that stops threads at the
   named points, to hold an interleaving of the protocol below. Without one,
   a point is a load and a branch, predicted not taken. The pointers are
   read relaxed: rig_pool.h has them set before any worker runs. */
static _Atomic(rig_pool_hook) g_hook;
static _Atomic(void *(*)(size_t, size_t)) g_calloc;

#define RIG_POOL_HOOK(point)                                                   \
  do {                                                                         \
    rig_pool_hook hook_ = atomic_load_explicit(&g_hook, memory_order_relaxed); \
    if (__builtin_expect(hook_ != NULL, 0)) hook_(RIG_POOL_AT_##point);        \
  } while (0)

void rig_pool_set_hook(rig_pool_hook hook) {
  atomic_store_explicit(&g_hook, hook, memory_order_relaxed);
}

void rig_pool_set_calloc(void *(*f)(size_t n, size_t size)) {
  atomic_store_explicit(&g_calloc, f, memory_order_relaxed);
}

/* Linux's files

   The cgroup quotas and the CPUs' ratings are plain reading of files,
   compiled wherever the C library is hosted, and so reads files, so that
   the suite runs them on every system it runs on: only Linux reads them
   for the cores. */

#if __STDC_HOSTED__

/* The file [name] under [root], opened for reading, or NULL. */
static FILE *open_under(const char *root, const char *name) {
  char file[4096];
  if (snprintf(file, sizeof file, "%s%s", root, name) >= (int)sizeof file)
    return NULL;
  return fopen(file, "r");
}

/* Whether the file [name] under [root] opens and [format] reads its [n]
   values. */
__attribute__((format(scanf, 4, 5))) static int
scan_under(const char *root, const char *name, int n, const char *format,
           ...) {
  FILE *f = open_under(root, name);
  if (f == NULL) return 0;
  va_list args;
  va_start(args, format);
  int read = vfscanf(f, format, args);
  va_end(args);
  fclose(f);
  return read == n;
}

/* The process's cgroup path, written to [path], from its cgroup v2 line
   "0::PATH" of proc/self/cgroup. */
static int cgroup_line(const char *line, char *path) {
  return strncmp(line, "0::", 3) == 0 &&
         sscanf(line + 3, "%4095[^\n]", path) == 1;
}

/* mountinfo quotes spaces, tabs, newlines and backslashes as octal bytes.
   Decode once, in place, before comparing or opening either path field. */
static void mount_path(char *path) {
  char *out = path;
  while (*path) {
    if (path[0] == '\\' && path[1] >= '0' && path[1] <= '3' &&
        path[2] >= '0' && path[2] <= '7' &&
        path[3] >= '0' && path[3] <= '7') {
      *out++ = (char)((path[1] - '0') * 64 + (path[2] - '0') * 8 +
                      path[3] - '0');
      path += 4;
    } else {
      *out++ = *path++;
    }
  }
  *out = '\0';
}

/* Whether a line of proc/self/mountinfo mounts cgroup v2, with its root,
   the cgroup it shows, written to [mount] and its mount point to [point].
   The filesystem type follows " - ". */
static int cgroup_mount(const char *line, char *mount, char *point) {
  char type[64];
  const char *fields = strstr(line, " - ");
  if (fields == NULL || sscanf(fields + 3, "%63s", type) != 1 ||
      strcmp(type, "cgroup2") != 0 ||
      sscanf(line, "%*s %*s %*s %4095s %4095s", mount, point) != 2)
    return 0;
  mount_path(mount);
  mount_path(point);
  return 1;
}

/* The process's cgroup directory under [root], written to [dir]: the
   cgroup v2 mount that holds the path of proc/self/cgroup's line. A
   mount's root is the cgroup it shows, so the directory is the mount
   point joined with the path below that root. Returns the length of
   [root] and the mount point, where the walk to the ancestors stops, or 0
   if there is none. */
static size_t cgroup_dir(const char *root, char *dir, size_t size) {
  char line[4096], path[4096], mount[4096], point[4096];
  FILE *f = open_under(root, "/proc/self/cgroup");
  if (f == NULL) return 0;
  int found = 0;
  while (!found && fgets(line, sizeof line, f))
    found = cgroup_line(line, path);
  fclose(f);
  if (!found || path[0] != '/') return 0;

  size_t stop = 0;
  f = open_under(root, "/proc/self/mountinfo");
  if (f == NULL) return 0;
  while (stop == 0 && fgets(line, sizeof line, f)) {
    if (!cgroup_mount(line, mount, point)) continue;
    size_t n = strcmp(mount, "/") == 0 ? 0 : strlen(mount);
    if (strncmp(path, mount, n) != 0 || (path[n] != '/' && path[n] != '\0'))
      continue;
    if (snprintf(dir, size, "%s%s%s", root, point, path + n) < (int)size)
      stop = strlen(root) + strlen(point);
  }
  fclose(f);
  return stop;
}

/* The tighter of two bounds, -1 being none. */
static long tighter(long a, long b) {
  return a < 0 || (b >= 0 && b < a) ? b : a;
}

/* The quota of the cgroup [dir] in CPUs, ceil (quota / period), or -1
   without one. Rounded up: n threads spend at most n CPUs a period, so
   rounding a quota of 1.5 down would leave a third of it idle. cpu.max
   reads "max PERIOD" without a quota and "QUOTA PERIOD" with one. */
static long quota_cpus(const char *dir) {
  long quota = -1, period = -1;
  scan_under(dir, "/cpu.max", 2, "%ld %ld", &quota, &period);
  return quota > 0 && period > 0 ? (quota + period - 1) / period : -1;
}

/* The tightest quota of the process's cgroup and its ancestors, since
   limits nest. */
long rig_pool_cgroup_cpus(const char *root) {
  char dir[4096];
  size_t stop = cgroup_dir(root, dir, sizeof dir);
  if (stop == 0) return -1;
  long least = -1;
  for (;;) {
    least = tighter(least, quota_cpus(dir));
    char *slash = strrchr(dir, '/');
    if (strlen(dir) <= stop || slash == NULL) return least;
    *slash = '\0';
  }
}

/* The rating [file] of CPU [cpu] under [root], or -1 without one. */
static long rating(const char *root, const char *file, int cpu) {
  char name[128];
  long r = -1;
  snprintf(name, sizeof name, "/sys/devices/system/cpu/cpu%d/%s", cpu, file);
  return scan_under(root, name, 1, "%ld", &r) ? r : -1;
}

/* The number of [cpus] whose rating [file] is more than half the largest of
   theirs, or -1 if one of them has none. Two passes over the files, so that
   nothing is allocated. A core rated at half the largest or less takes
   twice as long or more for a chunk. */
static long rated_cpus(const char *root, const char *file, const int *cpus,
                       long n) {
  long largest = -1;
  for (long i = 0; i < n; i++) {
    long r = rating(root, file, cpus[i]);
    if (r < 0) return -1;
    if (r > largest) largest = r;
  }
  long count = 0;
  for (long i = 0; i < n; i++)
    count += 2 * rating(root, file, cpus[i]) > largest;
  return count;
}

/* The kernel writes cpu_capacity on hosts whose firmware or device tree
   rates its CPUs, and on arm64 derives it from ACPI CPPC's highest_perf,
   scaled so that the largest is 1024 (drivers/base/arch_topology.c,
   topology_init_cpu_capacity_cppc). Elsewhere, Intel's hybrid CPUs among
   them, it writes none, and highest_perf is read the same way. The Core
   Ultra 5 235 rates its efficiency cores 62 against 80. They run a matrix
   product at 0.9 of the performance cores' speed and a chain of sines in
   16 lanes at 0.56, more than half either way, so all of them count. */
long rig_pool_performance_cpus(const char *root, const int *cpus, long n) {
  long fast = rated_cpus(root, "cpu_capacity", cpus, n);
  if (fast >= 0) return fast;
  return rated_cpus(root, "acpi_cppc/highest_perf", cpus, n);
}

#else

long rig_pool_cgroup_cpus(const char *root) {
  (void)root;
  return -1;
}

long rig_pool_performance_cpus(const char *root, const int *cpus, long n) {
  (void)root;
  (void)cpus;
  (void)n;
  return -1;
}

#endif

/* The kinds of job, each with a pool of its own. */
typedef enum { COMPUTE, BLOCKING, KINDS } kind;

#if defined(_WIN32) || (defined(_POSIX_THREADS) && _POSIX_THREADS >= 0)

#include <pthread.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <errno.h>
#include <sched.h>
#endif

#if !defined(_WIN32)
#include <signal.h>
#endif

/* How long a waiting thread of the compute pool spins before it parks.
   Waking a parked thread takes a system call and tens of microseconds
   before it runs; a spin longer than the gaps within a burst keeps the
   workers running for the next job.

   A spinning thread keeps its core. Yielding it between reads hands it to
   whatever else is runnable: another pool's thread gives it back within
   microseconds, but a compute-bound program keeps it for its time slice
   (4 ms at Linux's 250 Hz), and the caller notices its job's end, or a
   worker its next job, that late. Kept, the core is a cost to whatever
   else needs it within the window: another pool's threads, and a thread
   of the same job that the system preempted while every core was busy,
   which runs again only once the others' windows end. A job of 65,536
   empty chunks on every core of the M1 Max ran past 100 us in 1.2-2.7% of
   jobs without the yield and 0.1-0.4% with it, with the host near idle.
   Beside one busy process per core, jobs on every core took 2.4-2.8 ms
   with the yield and 1.8 without on 6 x86 cores (fair share 1.75), 3.4-4.9
   and 2.5-2.8 on the M1 Max; beside other pools the yield was 6-10% faster
   on x86 and even on the M1. */
static const uint64_t spin_ns = 100000;

/* A compute worker's stack, the size of a main thread's on Linux and macOS,
   so that a body's safe depth does not depend on which thread claims its
   chunk. A blocking worker's is smaller, since a blocking job may make
   many: rig.disk's 127 take 32 MiB of address space where 8 MiB each would
   take 1 GiB, which strict overcommit or RLIMIT_AS counts. */
static const size_t stack_bytes = 8 << 20;
static const size_t blocking_stack_bytes = 256 << 10;

/* A claim takes 1 / claim_split of the chunks left in its strip, and at
   least one: one claim a chunk costs a fetch-add, more than a short chunk's
   work once threads contend for the counter. A thread up to about
   claim_split times slower than the others leaves most of its strip to them.
   A strip of fewer than 2 * claim_split chunks left is claimed one at a
   time, and so is every strip of a job of fewer than 2 * claim_split
   chunks a thread: strips are cut by units, so a strip of chunks shorter
   than the others' holds more of them than its share. */
enum { claim_split = 8 };

/* Cores

   The cores are counted once, by Rig_pool's initialiser, and the
   performance cores at their first use, since reading the CPUs' ratings
   takes milliseconds where the cores take a tenth of one. On Linux the
   initialiser also records its thread's affinity mask, from which the
   performance cores are rated. The pool sets no thread's mask: a worker
   starts with the mask of the thread that makes it (see grow). */

#if defined(__linux__)

/* The mask the initialiser recorded, of g_mask_bytes, and a spare of the
   same size into which a child of fork reads its own (see Fork): a fork
   handler may not allocate. NULL where the mask could not be read. Written
   before the cores are published and by a child's one thread alone. */
static cpu_set_t *g_mask, *g_spare;
static size_t g_mask_bytes;

/* The calling thread's affinity mask, a new one of [*bytes] that the
   caller frees, or NULL if it cannot be read. The kernel refuses a mask
   smaller than its own, which can exceed the configured CPUs, so the mask
   doubles until it fits, up to 2^20 CPUs, far past any kernel's limit. */
static cpu_set_t *read_mask(size_t *bytes) {
  long conf = sysconf(_SC_NPROCESSORS_CONF);
  for (long n = conf > 0 ? conf : 1; n <= (1 << 20); n *= 2) {
    cpu_set_t *set = CPU_ALLOC(n);
    if (set == NULL) return NULL;
    *bytes = CPU_ALLOC_SIZE(n);
    if (sched_getaffinity(0, *bytes, set) == 0) return set;
    CPU_FREE(set);
    if (errno != EINVAL) return NULL;
  }
  return NULL;
}

/* The performance cores among the recorded mask's CPUs, or -1. */
static long rated_mask(void) {
  if (g_mask == NULL) return -1;
  long n = CPU_COUNT_S(g_mask_bytes, g_mask);
  /* Zeroed: the loop writes every entry, which a compiler that inlines the
     list's readers cannot see. */
  int *cpus = calloc((size_t)n, sizeof *cpus);
  if (cpus == NULL) return -1;
  for (long cpu = 0, k = 0; k < n; cpu++)
    if (CPU_ISSET_S((size_t)cpu, g_mask_bytes, g_mask)) cpus[k++] = (int)cpu;
  long fast = rig_pool_performance_cpus("", cpus, n);
  free(cpus);
  return fast;
}

#elif defined(__APPLE__)

static long sysctl_int(const char *name) {
  int v = 0;
  size_t size = sizeof v;
  return sysctlbyname(name, &v, &size, NULL, 0) == 0 ? v : -1;
}

#endif

/* The cores, and the performance cores, 0 until counted: a contraction asks
   for them a dozen times, and this makes each a load. */
static _Atomic int g_cores, g_fast;

/* The most performance cores a child of fork counts, its parent's, 0 in a
   process that no fork made or whose parent had not counted them. Written
   by a child's one thread alone (see recount). */
static int g_fast_cap;

/* The variable of the environment that lowers the cores, and, where its
   value is not a positive integer, the message that names it: empty
   otherwise. Written before the cores are published. */
static const char cores_variable[] = "RIG_CORES";
static char g_refused[128];

/* The bound RIG_CORES sets: LONG_MAX where it is unset or past LONG_MAX,
   and 0, with the message written, where its value is not a positive
   integer of decimal digits. */
static long env_cores(void) {
  const char *s = getenv(cores_variable);
  if (s == NULL) return LONG_MAX;
  long n = 0;
  for (const char *c = s; *c >= '0' && *c <= '9'; c++) {
    n = n >= LONG_MAX / 10 ? LONG_MAX : n * 10 + (*c - '0');
    if (c[1] == '\0' && n >= 1) return n;
  }
  snprintf(g_refused, sizeof g_refused, "%s=%.64s is not a positive integer",
           cores_variable, s);
  return 0;
}

/* The cores, or 0 where RIG_CORES is refused. */
static int count_cores(void) {
  long cores;
#if defined(__APPLE__)
  cores = sysctl_int("hw.physicalcpu");
#elif defined(_WIN32)
  cores = (long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#elif defined(__linux__)
  g_mask = read_mask(&g_mask_bytes);
  if (g_mask != NULL) g_spare = malloc(g_mask_bytes);
  cores = g_mask != NULL ? CPU_COUNT_S(g_mask_bytes, g_mask)
                         : sysconf(_SC_NPROCESSORS_ONLN);
  cores = tighter(cores, rig_pool_cgroup_cpus(""));
#else
  cores = sysconf(_SC_NPROCESSORS_ONLN);
#endif
  if (cores < 1) cores = 1;
  long env = env_cores();
  if (env == 0) return 0;
  return (int)(env < cores ? env : cores);
}

/* Counts the cores, once: a toplevel that loads the library twice runs
   Rig_pool's initialiser twice, and the second counts nothing. */
static void count(void) {
  static _Atomic int begun;
  int unset = 0;
  if (!atomic_compare_exchange_strong(&begun, &unset, 1)) return;
  atomic_store_explicit(&g_cores, count_cores(), memory_order_release);
}

/* C cannot raise where it may run without the OCaml runtime, so a count
   asked for under a refused RIG_CORES stops the process, naming it, where
   Rig_pool's functions raise. */
int rig_pool_cores(void) {
  int cores = atomic_load_explicit(&g_cores, memory_order_acquire);
  if (__builtin_expect(cores == 0, 0))
    caml_fatal_error("rig.pool: %s",
                     g_refused[0] ? g_refused
                                  : "rig_pool_cores ran before Rig_pool's "
                                    "initialiser");
  return cores;
}

/* The cores the calling thread's affinity mask holds, read at its first
   compute job on several threads (see run), INT_MAX where they cannot be
   read or the system has no such mask. A later change of the mask is not
   seen, except by a child of fork: t_cpus holds while t_forks is g_forks,
   which the child's handler raises without touching the thread's own
   storage, whose first use in a library that a program loads allocates. */
static _Thread_local int t_cpus;
static _Thread_local unsigned t_forks;
static unsigned g_forks;

/* Whether the calling thread read its CPUs since the last fork. */
static int cpus_read(void) { return t_cpus != 0 && t_forks == g_forks; }

/* The CPUs of the calling thread's affinity mask, read now. */
static int read_cpus(void) {
  int n = INT_MAX;
#if defined(__linux__)
  size_t bytes;
  cpu_set_t *own = read_mask(&bytes);
  if (own != NULL) {
    int k = CPU_COUNT_S(bytes, own);
    if (k >= 1) n = k;
    CPU_FREE(own);
  }
#endif
  return n;
}

static int thread_cpus(void) {
  if (__builtin_expect(cpus_read(), 1)) return t_cpus;
  t_cpus = read_cpus();
  t_forks = g_forks;
  return t_cpus;
}

/* Reading the performance cores twice gives the same count, so first calls
   that race each read the host, without a lock that a fork could leave
   held, and the first to finish publishes its count for every caller. Out
   of line, so that a call after the first saves no registers. */
__attribute__((noinline)) static int count_fast(void) {
  int cores = rig_pool_cores();
  long rated = -1;
#if defined(__APPLE__)
  rated = sysctl_int("hw.perflevel0.physicalcpu");
#elif defined(__linux__)
  rated = rated_mask();
#endif
  int fast = rated < 1 || rated > cores ? cores : (int)rated;
  if (g_fast_cap > 0 && fast > g_fast_cap) fast = g_fast_cap;
  RIG_POOL_HOOK(COUNTING);
  int unset = 0;
  if (atomic_compare_exchange_strong_explicit(&g_fast, &unset, fast,
                                              memory_order_relaxed,
                                              memory_order_relaxed))
    return fast;
  return unset;
}

int rig_pool_performance_cores(void) {
  int fast = atomic_load_explicit(&g_fast, memory_order_relaxed);
  return fast ? fast : count_fast();
}

/* Jobs */

/* A job: its caller's body and context, its threads, its total cut into
   its c chunks as q c + r, and the chunks a strip must have left for a
   claim to take a run of them, none if fewer than 2 * claim_split a thread
   (see claim_split). */
typedef struct {
  rig_pool_body body;
  void *ctx;
  int64_t q, r;
  uint64_t runs_from;
  int threads;
} job;

/* The start of chunk [i], i q + min (i, r), for i <= c. It is at most the
   total, so it cannot overflow, and it takes no division. */
static inline int64_t bound(const job *j, int64_t i) {
  return i * j->q + (i < j->r ? i : j->r);
}

/* A strip: its claim counter, the next unclaimed chunk index, beside its
   end, and a gap that keeps the next strip's a line away. Each counter is
   written by its own thread at every claim, and by others only at a job's
   tail. The caller writes both at the job's opening. */
typedef struct {
  _Atomic uint64_t next;
  uint64_t end;
  char gap[RIG_LINE_BYTES - 2 * sizeof(uint64_t)];
} strip;

typedef struct pool pool;

typedef struct {
  pool *pool;
  int id;
  pthread_cond_t wake; /* parked, it waits here for a job it is one of */
} worker;

struct pool {
  kind k;                /* the kind of its jobs */
  int threads;           /* the workers made, plus the caller */
  int slots;             /* the threads the arrays below have room for */
  uint64_t spin_ns;      /* how long a waiting thread spins, 0 for none */
  size_t stack_bytes;    /* each worker's stack */
  worker **workers;      /* [1, threads); slot 0 is the caller */
  strip *strips;         /* [0, threads), strip k claimed first by worker k */
  pthread_mutex_t drive; /* one published job at a time, and growth */
  pthread_mutex_t mtx;   /* guards parking */
  pthread_cond_t done;   /* a parked caller waits here for the job's end */
  pthread_mutex_t lot_mtx; /* guards rig_pool_wait's sleep */
  pthread_cond_t lot;      /* rig_pool_wait's sleepers wait here */
  _Atomic int sleepers;    /* their number */
  /* The job's number in the high 32 bits and its threads in the low 32,
     so that one load tells a worker that a job began and whether it is one
     of its threads. */
  _Atomic uint64_t generation;
  /* The job, written while no worker is inside and read only inside. */
  job job;
  /* The gap keeps the workers' entries a line away from the job and the
     generation, which every entry would otherwise take from the threads
     that spin on it, whatever the pool's address. */
  char gap[RIG_LINE_BYTES];
  _Atomic uint64_t inside; /* the workers inside the job, | closed */
  _Atomic int waiting;     /* whether the caller parked on [done] */
  /* Bit [id % 64] of word [id / 64] is set while worker [id] is parked.
     Read and replaced under [mtx], and read by the caller of a job. */
  _Atomic uint64_t *parked;
};

/* Whether the thread runs a body of a job of more than one thread, 0 if
   not, else the job's kind plus 1: a job it begins then runs alone on it,
   since the pool runs one such job at a time and the outer job holds it. A
   job on one thread holds nothing. */
static _Thread_local int in_body;

static void relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#endif
}

/* What a spin waits for: [*word] to leave [value], or to reach it. */
typedef enum { LEAVE, REACH } spin_until;

/* Spins until [*word] leaves or reaches [value], up to the clock's
   [deadline], and returns the last value read. The clock is read every 64
   loads. */
static uint64_t spin(_Atomic uint64_t *word, uint64_t value, spin_until until,
                     uint64_t deadline) {
  int reach = until == REACH;
  uint64_t v = atomic_load_explicit(word, memory_order_acquire);
  if ((v == value) == reach) return v;
  for (;;) {
    for (int i = 0; i < 64; i++) {
      relax();
      v = atomic_load_explicit(word, memory_order_acquire);
      if ((v == value) == reach) return v;
    }
    if (rig_now_ns() >= deadline) return v;
  }
}

/* Claims runs of chunks of strip [k] of [j] until none remains, one call a
   run, [past] being at most its counter. A thread's last run ends below the
   counter, so at most the chunks past it are left: none once it reaches the
   strip's end, where the thread stops without touching the counter again,
   which spares the lines that other threads' passes read. While those
   chunks are fewer than the job's runs_from, the thread claims one without
   reading the counter first, as a short strip's threads, and a job's of few
   chunks a thread, always do. Else the run's length comes from a load of the counter, which other claims may pass before the
   fetch-add lands: the run is then longer than its share by their few
   chunks at most. The counter is unsigned: past the strip's last chunk it
   grows by at most a run a thread, below 2^64 for any job. A relaxed
   fetch-add makes every index unique; ordering rides the opening and
   closing of the job. */
static void claim_strip(pool *p, const job *j, int k, int id, uint64_t past) {
  _Atomic uint64_t *next = &p->strips[k].next;
  uint64_t end = p->strips[k].end;
  while (past < end) {
    uint64_t run = 1;
    if (end - past >= j->runs_from) {
      uint64_t at = atomic_load_explicit(next, memory_order_relaxed);
      if (at < end && end - at >= j->runs_from)
        run = (end - at) / claim_split;
    }
    uint64_t i = atomic_fetch_add_explicit(next, run, memory_order_relaxed);
    if (i >= end) return;
    past = end - i > run ? i + run : end;
    RIG_POOL_HOOK(CHUNK);
    j->body(bound(j, (int64_t)i), bound(j, (int64_t)past), id, j->ctx);
  }
}

/* Claims thread [id]'s own strip, then what is left of the others, from the
   next one on. A strip's counter only grows, so one pass over them leaves
   no chunk unclaimed. */
static void claim(pool *p, const job *j, int id) {
  int t = j->threads;
  claim_strip(p, j, id, id, id == 0 ? 0 : p->strips[id - 1].end);
  for (int k = id + 1 == t ? 0 : id + 1; k != id; k = k + 1 == t ? 0 : k + 1) {
    uint64_t at = atomic_load_explicit(&p->strips[k].next, memory_order_relaxed);
    if (at < p->strips[k].end) claim_strip(p, j, k, id, at);
  }
}

/* Entering. A worker claims only inside, so the caller never rewrites a job
   a worker reads, and a worker that arrives after the close turns back
   without a claim.

   A worker that sees the job closed turns back after one load. Else it
   enters with a fetch-add, which always lands: a compare-and-swap fails and
   retries while other workers enter, and with 15 at once on x86 an empty
   job took 1.4 times as long. An add that finds the job closed after all is
   undone at once, so the caller, which waits for the count to fall to zero,
   waits for that undo too. Such an add can even land after the caller's
   wait has ended; the next job therefore opens by clearing [closed] alone,
   and counts the add until its undo. */
static const uint64_t closed = RIG_POOL_CLOSED;

static void leave(pool *p) {
  uint64_t was = atomic_fetch_sub(&p->inside, 1);
  RIG_POOL_HOOK(LEFT);
  if (was == (closed | 1) && atomic_load(&p->waiting)) {
    pthread_mutex_lock(&p->mtx);
    pthread_cond_signal(&p->done);
    pthread_mutex_unlock(&p->mtx);
  }
}

static int enter(pool *p) {
  if (atomic_load_explicit(&p->inside, memory_order_relaxed) & closed)
    return 0;
  RIG_POOL_HOOK(ENTER_OPEN);
  if (!(atomic_fetch_add_explicit(&p->inside, 1, memory_order_acquire) &
        closed))
    return 1;
  RIG_POOL_HOOK(ENTER_REFUSED);
  leave(p);
  return 0;
}

/* Parking: a thread sets its bit in [parked] (or sets [waiting]) and reads
   the word it waits on again before it waits, and the thread that changes the
   word reads the flag after the change, both sequentially consistent: one of
   them sees the other, so no wakeup is lost. A parked worker's signal
   follows the publisher's taking the mutex it waits with (see wake_parked),
   and a parked caller's comes under it. Each worker waits on a condition of
   its own, and a job signals only its own parked workers, so a worker that
   narrow jobs leave out sleeps through their burst. */

static uint64_t park_worker(worker *w, uint64_t seen) {
  pool *p = w->pool;
  uint64_t bit = (uint64_t)1 << (w->id % 64);
  pthread_mutex_lock(&p->mtx);
  atomic_fetch_or(&p->parked[w->id / 64], bit);
  RIG_POOL_HOOK(PARKING);
  uint64_t g;
  while ((g = atomic_load(&p->generation)) == seen)
    pthread_cond_wait(&w->wake, &p->mtx);
  atomic_fetch_and(&p->parked[w->id / 64], ~bit);
  pthread_mutex_unlock(&p->mtx);
  return g;
}

/* Wakes the parked ones of a job's workers, 1 to [threads] - 1: one load
   for jobs of up to 64 threads, and the mutex only if one is parked. A
   worker holds the mutex from setting its bit until it waits, so taking
   and releasing it once puts every worker whose bit was seen in its wait.
   The signals then go out without the mutex: a woken worker takes it at
   once, where it would wait for the caller to signal every other one. */
static void wake_parked(pool *p, int threads) {
  int synced = 0;
  for (int w = 0; w * 64 < threads; w++) {
    int below = threads - w * 64;
    uint64_t mask = below >= 64 ? ~(uint64_t)0 : ((uint64_t)1 << below) - 1;
    if (w == 0) mask &= ~(uint64_t)1;
    uint64_t bits = atomic_load(&p->parked[w]) & mask;
    if (bits && !synced) {
      pthread_mutex_lock(&p->mtx);
      pthread_mutex_unlock(&p->mtx);
      synced = 1;
    }
    for (; bits; bits &= bits - 1)
      pthread_cond_signal(&p->workers[w * 64 + __builtin_ctzll(bits)]->wake);
  }
}

/* The generation of the next job after [g] that worker [w] is one of the
   threads of: spun for until [deadline], parked for after, at once in a
   pool that does not spin. A job without the worker is passed over, and
   after [deadline] slept through: jobs may follow each other faster than a
   spin reads the clock. */
static uint64_t next_job(worker *w, uint64_t g, uint64_t deadline) {
  pool *p = w->pool;
  int id = w->id;
  for (;;) {
    uint64_t v = p->spin_ns ? spin(&p->generation, g, LEAVE, deadline)
                            : atomic_load(&p->generation);
    if (v == g || (id >= (int)(uint32_t)v && rig_now_ns() >= deadline)) {
      RIG_POOL_HOOK(PARK);
      v = park_worker(w, v);
    }
    if (id < (int)(uint32_t)v) return v;
    g = v;
  }
}

static void *work(void *arg) {
  worker *w = arg;
  pool *p = w->pool;
  in_body = (int)p->k + 1;
  /* A worker starts at generation 0. One made after earlier jobs finds the
     last of them closed, so the first it enters is the job its maker opens
     next. */
  uint64_t seen = 0;
  /* The spin window runs from the worker's last part in a job, and a job it
     takes no part in leaves the window as it was: a worker that narrow jobs
     leave out parks once the window ends, for the rest of their burst. */
  uint64_t deadline = rig_now_ns() + p->spin_ns;
  for (;;) {
    seen = next_job(w, seen, deadline);
    /* The job open by now may be a later one than [seen], whose threads
       the worker learns inside. */
    if (enter(p)) {
      RIG_POOL_HOOK(ENTERED);
      if (w->id < p->job.threads) claim(p, &p->job, w->id);
      leave(p);
    }
    deadline = rig_now_ns() + p->spin_ns;
  }
  return NULL;
}

/* Memory of a pool, from the suite's calloc where it set one
   (rig_pool_set_calloc). calloc's zeros are each atomic field's initial
   value. */
static void *pool_calloc(size_t n, size_t size) {
  void *(*f)(size_t, size_t) =
      atomic_load_explicit(&g_calloc, memory_order_relaxed);
  return f ? f(n, size) : calloc(n, size);
}

/* Gives [p] room for [t] threads, whether it could. The caller holds
   [drive] with no job open, so no other thread reads [workers] or [strips];
   a worker reads [parked] under [mtx], which the swap takes. A worker's
   own record never moves. */
static int widen(pool *p, int t) {
  size_t words = ((size_t)t + 63) / 64, had = ((size_t)p->slots + 63) / 64;
  worker **workers = pool_calloc((size_t)t, sizeof *workers);
  strip *strips = workers ? pool_calloc((size_t)t, sizeof *strips) : NULL;
  _Atomic uint64_t *parked =
      strips ? pool_calloc(words, sizeof *parked) : NULL;
  if (parked == NULL) {
    free(strips);
    free(workers);
    return 0;
  }
  for (int id = 1; id < p->threads; id++) workers[id] = p->workers[id];
  pthread_mutex_lock(&p->mtx);
  for (size_t w = 0; w < had; w++)
    atomic_store(&parked[w], atomic_load(&p->parked[w]));
  _Atomic uint64_t *old = p->parked;
  p->parked = parked;
  pthread_mutex_unlock(&p->mtx);
  free((void *)old);
  free(p->workers);
  free(p->strips);
  p->workers = workers;
  p->strips = strips;
  p->slots = t;
  return 1;
}

/* Starts workers of [p] until it has [t] threads, with its stack_bytes of
   stack and the signals sent to the process blocked, keeping those a body
   raises itself. A worker that cannot be made, its memory or its thread,
   ends the list: the job runs with those made. The workers are never
   joined.

   A worker keeps every other setting it starts with from the calling
   thread (pthread_create(3)): on Linux its affinity mask, nice value,
   seccomp filters and Landlock domain. The pool sets none of them. A
   filter such as systemd's SystemCallFilter=~@resources kills the process
   at sched_setaffinity; a thread that set its mask keeps that request where
   one that never did follows its cpuset (Linux commit da019032819a,
   "sched: Enforce user requested affinity"); and a program can restrict
   only its own thread with seccomp without TSYNC, or with Landlock, so it
   restricts the workers by restricting the thread that makes them. */
static void grow(pool *p, int t) {
  if (t > p->slots && !widen(p, t)) return;
  pthread_attr_t attr;
  if (pthread_attr_init(&attr) != 0) return;
  int sized = pthread_attr_setstacksize(&attr, p->stack_bytes) == 0;
#if !defined(_WIN32)
  sigset_t blocked, saved;
  sigfillset(&blocked);
  static const int faults[] = {SIGSEGV, SIGBUS,  SIGFPE, SIGILL,
                               SIGTRAP, SIGABRT, SIGSYS};
  for (size_t i = 0; i < sizeof faults / sizeof *faults; i++)
    sigdelset(&blocked, faults[i]);
  pthread_sigmask(SIG_SETMASK, &blocked, &saved);
#endif
  for (int id = p->threads; sized && id < t; id++) {
    worker *w = pool_calloc(1, sizeof *w);
    if (w == NULL) break;
    w->pool = p;
    w->id = id;
    if (pthread_cond_init(&w->wake, NULL) != 0) {
      free(w);
      break;
    }
    pthread_t thread;
    if (pthread_create(&thread, &attr, work, w) != 0) {
      pthread_cond_destroy(&w->wake);
      free(w);
      break;
    }
    p->workers[id] = w;
    p->threads = id + 1;
  }
#if !defined(_WIN32)
  pthread_sigmask(SIG_SETMASK, &saved, NULL);
#endif
  pthread_attr_destroy(&attr);
}

/* A new pool of kind [k], without workers, or NULL if its memory or locks
   cannot be had, or, for the compute pool, its room for a thread on every
   core. Each pool makes its workers as its jobs ask (run). */
static pool *create(kind k) {
  pool *p = pool_calloc(1, sizeof *p);
  if (p == NULL) return NULL;
  p->k = k;
  p->threads = 1;
  p->spin_ns = k == BLOCKING ? 0 : spin_ns;
  p->stack_bytes = k == BLOCKING ? blocking_stack_bytes : stack_bytes;
  if (pthread_mutex_init(&p->drive, NULL) != 0) goto fail_pool;
  if (pthread_mutex_init(&p->mtx, NULL) != 0) goto fail_drive;
  if (pthread_cond_init(&p->done, NULL) != 0) goto fail_mtx;
  if (pthread_mutex_init(&p->lot_mtx, NULL) != 0) goto fail_done;
  if (pthread_cond_init(&p->lot, NULL) != 0) goto fail_lot_mtx;
  if (k == COMPUTE && !widen(p, rig_pool_cores())) goto fail_lot;
  return p;

fail_lot:
  pthread_cond_destroy(&p->lot);
fail_lot_mtx:
  pthread_mutex_destroy(&p->lot_mtx);
fail_done:
  pthread_cond_destroy(&p->done);
fail_mtx:
  pthread_mutex_destroy(&p->mtx);
fail_drive:
  pthread_mutex_destroy(&p->drive);
fail_pool:
  free(p);
  return NULL;
}

/* Thread ends (rig_pool.h): a thread's drops are a list, the value of
   [enders], a key made by prepare while the program has one thread, the
   last registered first. The system calls run_enders with the list as the
   thread ends, the key's value then cleared, so a drop that registers
   another starts a new list. run_enders runs each new list in turn
   itself: the system runs a key's destructor again only a few times
   (PTHREAD_DESTRUCTOR_ITERATIONS, 4 on glibc and macOS), and would leave
   a deeper chain unrun. */

typedef struct ender {
  void (*drop)(void *);
  void *v;
  struct ender *next;
} ender;

static pthread_key_t enders;

/* Whether prepare made [enders]. */
static _Atomic int enders_made;

static void run_enders(void *list) {
  while (list != NULL) {
    for (ender *e = list, *next; e != NULL; e = next) {
      next = e->next;
      e->drop(e->v);
      free(e);
    }
    list = pthread_getspecific(enders);
    if (list != NULL) pthread_setspecific(enders, NULL);
  }
}

/* A toplevel that loads the library twice runs Rig_pool's initialiser
   twice; the second makes no key. */
static void make_enders(void) {
  int unset = 0;
  if (!atomic_compare_exchange_strong(&enders_made, &unset, 1)) return;
  int e = pthread_key_create(&enders, run_enders);
  if (e != 0)
    caml_fatal_error("rig.pool: pthread_key_create failed with error %d", e);
}

int rig_pool_at_thread_exit(void (*drop)(void *), void *v) {
  if (!atomic_load(&enders_made))
    caml_fatal_error("rig.pool: rig_pool_at_thread_exit ran before Rig_pool's "
                     "initialiser");
  ender *e = malloc(sizeof *e);
  if (e == NULL) return 0;
  *e = (ender){drop, v, pthread_getspecific(enders)};
  if (pthread_setspecific(enders, e) == 0) return 1;
  free(e);
  return 0;
}

/* Fork

   The pools are heap-owned so that a fork child can abandon the inherited
   ones and lazily build its own: only the forking thread survives in the
   child, so the copied workers, mutexes and condition waiters are unusable,
   and reinitialising live pthread objects in place is undefined.

   init_mtx serialises lazy creation. The prepare handler holds it and the
   compute pool's drive mutex, so fork waits for a running compute job of
   more than one thread; the parent releases both, and the child clears the
   pointers, counts its cores again (see recount) and releases only the
   still-valid init_mtx. fork does not wait for a blocking job, whose end
   the system decides: the child abandons its pool as it abandons the
   other.

   Rig_pool's initialiser registers the handlers while the program has one
   thread, before init_mtx can be taken: a once or a lock taken at the
   pool's first use would be left held, in a child forked meanwhile, by a
   thread the child lacks. */

static _Atomic(pool *) g_pools[KINDS];
static pthread_mutex_t init_mtx = PTHREAD_MUTEX_INITIALIZER;

/* 1 once the handlers are registered, -1 if they could not be, 0 before
   prepare. */
static _Atomic int prepared;

#if defined(_WIN32)
static void prepare(void) {
  make_enders();
  count();
  atomic_store(&prepared, 1);
}
#else
/* A child of fork counts the mask of its one thread, the one that forked,
   and no more cores or performance cores than its parent: what the parent
   sized by either count stays large enough. The child stays in its
   parent's cgroup, so the quota bounds it as it bounded the parent. A
   changed mask is rated again at the performance cores' next use. */
static void recount(void) {
#if defined(__linux__)
  if (g_spare == NULL || sched_getaffinity(0, g_mask_bytes, g_spare) != 0 ||
      CPU_EQUAL_S(g_mask_bytes, g_spare, g_mask))
    return;
  cpu_set_t *mask = g_spare;
  g_spare = g_mask;
  g_mask = mask;
  int n = CPU_COUNT_S(g_mask_bytes, g_mask);
  if (n >= 1 && n < atomic_load(&g_cores)) atomic_store(&g_cores, n);
  int fast = atomic_load(&g_fast);
  if (fast > 0) g_fast_cap = fast;
  atomic_store(&g_fast, 0);
#endif
}

static void atfork_prepare(void) {
  pthread_mutex_lock(&init_mtx);
  pool *p = atomic_load_explicit(&g_pools[COMPUTE], memory_order_acquire);
  if (p) pthread_mutex_lock(&p->drive);
}

static void atfork_parent(void) {
  pool *p = atomic_load_explicit(&g_pools[COMPUTE], memory_order_acquire);
  if (p) pthread_mutex_unlock(&p->drive);
  pthread_mutex_unlock(&init_mtx);
}

static void atfork_child(void) {
  for (int k = 0; k < KINDS; k++)
    atomic_store_explicit(&g_pools[k], NULL, memory_order_release);
  recount();
  /* The child's one thread may have another affinity than the thread that
     forked had at its first job, as when a child pins itself. */
  g_forks++;
  pthread_mutex_unlock(&init_mtx);
}

/* A toplevel that loads the library twice runs Rig_pool's initialiser
   twice; the second registers nothing, since handlers registered twice
   would take init_mtx twice before a fork. */
static void prepare(void) {
  make_enders();
  count();
  int unset = 0;
  if (!atomic_compare_exchange_strong(&prepared, &unset, -1)) return;
  if (pthread_atfork(atfork_prepare, atfork_parent, atfork_child) == 0)
    atomic_store(&prepared, 1);
}
#endif

/* The pool of kind [k], made at first use; NULL if it cannot be made, or if
   a later fork could not be made safe, which leaves the caller computing
   alone. Before prepare, a fork could not be made safe either, and the
   program aborts. Rig_pool is linked whole wherever this C is, so its
   initialiser runs before any OCaml or C that can call here, and no test
   can reach the abort: it guards against a link that breaks that. */
static pool *get(kind k) {
  pool *p = atomic_load_explicit(&g_pools[k], memory_order_acquire);
  if (p) return p;
  int ready = atomic_load(&prepared);
  if (ready == 0) {
    fputs("rig.pool: a job ran before Rig_pool's initialiser\n", stderr);
    abort();
  }
  if (ready < 0) return NULL;
  /* Stops the process under a refused RIG_CORES. */
  rig_pool_cores();
  pthread_mutex_lock(&init_mtx);
  p = atomic_load_explicit(&g_pools[k], memory_order_relaxed);
  if (!p) {
    p = create(k);
    atomic_store_explicit(&g_pools[k], p, memory_order_release);
  }
  pthread_mutex_unlock(&init_mtx);
  return p;
}

/* Waits within a job (rig_pool.h)

   A waiter in a body of a job on several threads, which only the compute
   pool runs, sleeps on the pool's lot. It counts itself in [sleepers] and
   reads its word again under [lot_mtx] before it sleeps, and a waker reads
   the count after its store, both sequentially consistent: one of the two
   sees the other, so no wake is lost. A waker that sees a sleeper takes
   [lot_mtx], so a sleeper it saw is in its wait when the broadcast comes.
   A thread outside such a body runs its job's calls in order, so its wait
   is met or never will be. */

void rig_pool_wait(const int64_t *word, int64_t v) {
  if (__atomic_load_n(word, __ATOMIC_ACQUIRE) >= v) return;
  pool *p = in_body ? atomic_load_explicit(&g_pools[COMPUTE],
                                           memory_order_acquire)
                    : NULL;
  if (p == NULL) caml_fatal_error("rig.pool: a wait that no thread could meet");
  uint64_t deadline = rig_now_ns() + p->spin_ns;
  do {
    for (int i = 0; i < 64; i++) {
      relax();
      if (__atomic_load_n(word, __ATOMIC_ACQUIRE) >= v) return;
    }
  } while (rig_now_ns() < deadline);
  RIG_POOL_HOOK(LOT_PARK);
  pthread_mutex_lock(&p->lot_mtx);
  atomic_fetch_add(&p->sleepers, 1);
  RIG_POOL_HOOK(LOT_COUNTED);
  while (__atomic_load_n(word, __ATOMIC_SEQ_CST) < v)
    pthread_cond_wait(&p->lot, &p->lot_mtx);
  atomic_fetch_sub(&p->sleepers, 1);
  pthread_mutex_unlock(&p->lot_mtx);
}

void rig_pool_wake(void) {
  pool *p = atomic_load_explicit(&g_pools[COMPUTE], memory_order_acquire);
  if (p == NULL || atomic_load(&p->sleepers) == 0) return;
  RIG_POOL_HOOK(LOT_WAKE);
  pthread_mutex_lock(&p->lot_mtx);
  RIG_POOL_HOOK(LOT_WAKING);
  pthread_cond_broadcast(&p->lot);
  pthread_mutex_unlock(&p->lot_mtx);
}

/* The chunk of [j] that holds unit [u] <= total, c for the total itself:
   the first r chunks hold q + 1 units each, the others q. As c >= t > 1,
   q + 1 and r (q + 1) are at most the total. */
static uint64_t holding(const job *j, int64_t u) {
  int64_t long_units = j->r * (j->q + 1);
  if (u < long_units) return (uint64_t)(u / (j->q + 1));
  return (uint64_t)(j->r + (u - long_units) / j->q);
}

/* Cuts the chunks of [j] into the strips of [t] threads by units: with
   total = share t + extra, strip k begins at the chunk holding unit
   k share + min (k, extra), the rule of chunks one level up. One division a
   strip, at the job's opening. */
static void open_strips(pool *p, const job *j, int64_t total, int t) {
  int64_t share = total / t, extra = total % t;
  uint64_t lo = 0;
  for (int k = 1; k <= t; k++) {
    atomic_store_explicit(&p->strips[k - 1].next, lo, memory_order_relaxed);
    lo = holding(j, k * share + (k < extra ? k : extra));
    p->strips[k - 1].end = lo;
  }
}

/* Takes [p] for a job of kind [k], whether it did. A compute job waits for
   another thread's to end. A blocking job does not: the system decides
   when that one ends. */
static int take(pool *p, kind k) {
  if (pthread_mutex_trylock(&p->drive) == 0) return 1;
  if (k == BLOCKING) return 0;
  RIG_POOL_HOOK(TAKING);
  pthread_mutex_lock(&p->drive);
  return 1;
}

/* The cores, and the cores of the calling thread's own affinity mask. A
   thread confined to fewer CPUs than the cores would otherwise make
   workers that share them, as each starts with its mask (see grow), and a
   job on them runs slower than on the thread alone. */
static int bounded(int own) {
  int cores = rig_pool_cores();
  return own < cores ? own : cores;
}

/* Reads the mask without keeping it before the thread's first compute job,
   so that the job reads the mask it then has. */
int rig_pool_thread_cores(void) {
  return bounded(cpus_read() ? t_cpus : read_cpus());
}

/* Runs a job of kind [k] on [t] > 1 threads and [c] chunks: alone if begun
   from a body, without a pool, or without taking it, else on at most
   p->threads, which the job first raises towards [t], making workers on
   the calling thread. Once it returns, no thread touches the job or the
   claim counter until the next job opens. Out of line, so a serial
   rig_pool_run saves no registers. */
__attribute__((noinline)) static void run(kind k, int t, int64_t total,
                                          int64_t c, rig_pool_body body,
                                          void *ctx) {
  if (k == COMPUTE && !in_body) {
    int most = bounded(thread_cpus());
    if (t > most) t = most;
  }
  pool *p = in_body || t == 1 ? NULL : get(k);
  if (p == NULL || !take(p, k)) {
    body(0, total, 0, ctx);
    return;
  }
  if (t > p->threads) grow(p, t);
  if (t > p->threads) t = p->threads;
  if (t == 1) {
    pthread_mutex_unlock(&p->drive);
    body(0, total, 0, ctx);
    return;
  }
  uint64_t runs_from =
      c < 2 * claim_split * (int64_t)t ? UINT64_MAX : 2 * claim_split;
  job j = {body, ctx, total / c, total % c, runs_from, t};

  p->job = j;
  open_strips(p, &j, total, t);
  atomic_fetch_and_explicit(&p->inside, ~closed, memory_order_release);
  RIG_POOL_HOOK(OPENED);
  uint64_t g = atomic_load_explicit(&p->generation, memory_order_relaxed);
  atomic_store(&p->generation, ((g >> 32) + 1) << 32 | (uint32_t)t);
  RIG_POOL_HOOK(PUBLISHED);
  wake_parked(p, t);

  in_body = (int)k + 1;
  claim(p, &j, 0);
  in_body = 0;

  RIG_POOL_HOOK(CLAIMED);
  uint64_t was = atomic_fetch_or(&p->inside, closed);
  RIG_POOL_HOOK(CLOSED);
  if (was != 0 && (p->spin_ns == 0 ||
                   spin(&p->inside, closed, REACH, rig_now_ns() + p->spin_ns) !=
                       closed)) {
    pthread_mutex_lock(&p->mtx);
    atomic_store(&p->waiting, 1);
    RIG_POOL_HOOK(WAITING);
    while (atomic_load(&p->inside) != closed)
      pthread_cond_wait(&p->done, &p->mtx);
    atomic_store(&p->waiting, 0);
    pthread_mutex_unlock(&p->mtx);
  }
  pthread_mutex_unlock(&p->drive);
}

/* The suite's reads (rig_pool.h) */

int rig_pool_threads(void) {
  pool *p = get(COMPUTE);
  if (p == NULL) return 1;
  /* A compute body runs while its job holds drive. */
  if (in_body == COMPUTE + 1) return p->threads;
  pthread_mutex_lock(&p->drive);
  int t = bounded(thread_cpus());
  if (t > p->threads) grow(p, t);
  t = p->threads;
  pthread_mutex_unlock(&p->drive);
  return t;
}

uint64_t rig_pool_inside(void) {
  pool *p = atomic_load_explicit(&g_pools[COMPUTE], memory_order_acquire);
  return p ? atomic_load(&p->inside) : 0;
}

uint64_t rig_pool_parked(void) {
  pool *p = atomic_load_explicit(&g_pools[COMPUTE], memory_order_acquire);
  if (p == NULL) return 0;
  pthread_mutex_lock(&p->mtx);
  uint64_t bits = atomic_load(&p->parked[0]);
  pthread_mutex_unlock(&p->mtx);
  return bits;
}

#else

/* No threads: one core, and every job one call on its caller. */

static const char g_refused[1] = "";

int rig_pool_cores(void) { return 1; }

int rig_pool_thread_cores(void) { return 1; }

int rig_pool_performance_cores(void) { return 1; }

static void prepare(void) {}

/* A job is one call, which meets every wait before it begins. */
void rig_pool_wait(const int64_t *word, int64_t v) {
  if (__atomic_load_n(word, __ATOMIC_ACQUIRE) < v)
    caml_fatal_error("rig.pool: a wait that no thread could meet");
}

void rig_pool_wake(void) {}

/* The one thread ends with the process. */
int rig_pool_at_thread_exit(void (*drop)(void *), void *v) {
  (void)drop;
  (void)v;
  return 1;
}

static void run(kind k, int t, int64_t total, int64_t c, rig_pool_body body,
                void *ctx) {
  (void)k;
  (void)t;
  (void)c;
  body(0, total, 0, ctx);
}

int rig_pool_threads(void) { return 1; }

uint64_t rig_pool_inside(void) { return 0; }

uint64_t rig_pool_parked(void) { return 0; }

#endif

/* Jobs */

static int64_t clamp(int64_t x, int64_t lo, int64_t hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/* A serial job is one call, before any thread-local read or division. */
static inline void start(kind k, int threads, int64_t total, int64_t chunks,
                         rig_pool_body body, void *ctx) {
  if (total <= 0) return;
  int64_t c = clamp(chunks, 1, total);
  int t = (int)clamp(threads, 1, c);
  if (t == 1)
    body(0, total, 0, ctx);
  else
    run(k, t, total, c, body, ctx);
}

void rig_pool_run(int threads, int64_t total, int64_t chunks, rig_pool_body body,
                 void *ctx) {
  start(COMPUTE, threads, total, chunks, body, ctx);
}

void rig_pool_run_blocking(int threads, int64_t total, int64_t chunks,
                           rig_pool_body body, void *ctx) {
  start(BLOCKING, threads, total, chunks, body, ctx);
}

/* Rig_pool */

value rig_pool_caml_prepare(value unit) {
  (void)unit;
  prepare();
  return Val_unit;
}

value rig_pool_caml_cores(value unit) {
  (void)unit;
  return Val_int(rig_pool_cores());
}

value rig_pool_caml_performance_cores(value unit) {
  (void)unit;
  return Val_int(rig_pool_performance_cores());
}

value rig_pool_caml_refused(value unit) {
  CAMLparam1(unit);
  CAMLlocal1(message);
  if (g_refused[0] == '\0') CAMLreturn(Val_none);
  message = caml_copy_string(g_refused);
  CAMLreturn(caml_alloc_some(message));
}
