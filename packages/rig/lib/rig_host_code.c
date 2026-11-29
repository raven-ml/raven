/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The host's code: its memory, the process's symbols, and the two drivers
   that run linked code, the host's and the software device's. A failing
   system call returns its error as a negative integer, -errno or
   -GetLastError (), which error_message renders. Every stub holds the
   runtime: none of them blocks. */

#define _GNU_SOURCE

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#if defined(_WIN32)
#include <windows.h>
/* After windows.h, which it needs. */
#include <tlhelp32.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__APPLE__) && defined(__aarch64__)
#include <pthread.h>
#endif

#include "rig.h"
#include "rig_pool.h"
#include "rig_stubs.h"

/* The host */

value caml_rig_host_error_message(value v_error) {
#if defined(_WIN32)
  char msg[256];
  DWORD n =
      FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                     NULL, (DWORD)Long_val(v_error), 0, msg, sizeof msg, NULL);
  while (n > 0 && (msg[n - 1] == '\n' || msg[n - 1] == '\r')) n--;
  msg[n] = '\0';
  return caml_copy_string(msg);
#else
  return caml_copy_string(strerror((int)Long_val(v_error)));
#endif
}

/* Instruction streams

   A core that runs code another core wrote must synchronize its instruction
   stream with it: the writer's cache maintenance reaches every core, but
   only a context synchronization (isb) makes a core refetch, and a pool
   worker takes none between jobs. [installed] counts the installs of code;
   before each call of linked code a thread synchronizes if code was
   installed since it last did, which costs a load when none was. The
   writer's cache maintenance completes before its count is published. x86
   keeps its instruction stream coherent with stores. */

#if defined(__aarch64__)
static _Atomic uint64_t installed;
static _Thread_local uint64_t synchronized;
#endif

/* Stacks

   Linked code is compiled for ELF, which probes no stack: a function whose
   frame is larger than a page writes first below the page under the stack
   pointer. Windows commits a thread's stack a page at a time, as the guard
   page below its committed pages is touched, so such a write lands in
   reserved memory and faults. Before a thread first runs linked code, the
   rest of its stack is committed, but for its last STACK_TAIL bytes, which
   stay reserved so that an overflow still faults. A commit charges the
   system's commit limit; a page takes memory only once written. If the
   system refuses the commit, a large frame faults as it would without it.

   The tail is the only fault left below the committed stack, so it must
   exceed the largest frame linked code takes: tolk's host kernels hold a
   panel of up to Stage's panel_bytes, 64 KiB, and a frame of at most about
   1 KiB around it (768 bytes measured). A tail of 64 KiB let such a frame,
   entered near the bottom, write below the stack's reservation. Linked code
   probing its stack (__chkstk, which rig would then supply) would remove
   the bound; the tail, reserved and never committed, costs no time. This
   holds on x86_64 and arm64 alike. */

#if defined(_WIN32)
#define STACK_TAIL (256 * 1024)

static _Thread_local int stack_committed;

static void commit_stack(void) {
  if (stack_committed) return;
  stack_committed = 1;
  volatile char here = 0;
  MEMORY_BASIC_INFORMATION used, below;
  if (VirtualQuery((LPCVOID)&here, &used, sizeof used) == 0) return;
  char *top = used.BaseAddress;
  if (VirtualQuery(top - 1, &below, sizeof below) == 0) return;
  /* The guard page, if any, stays as it is: the system moves it down. */
  if (below.State == MEM_COMMIT) top = below.BaseAddress;
  char *bottom = (char *)used.AllocationBase + STACK_TAIL;
  if (top > bottom)
    VirtualAlloc(bottom, (SIZE_T)(top - bottom), MEM_COMMIT, PAGE_READWRITE);
}
#endif

static inline void synchronize(void) {
#if defined(_WIN32)
  commit_stack();
#endif
#if defined(__aarch64__)
  uint64_t n = atomic_load_explicit(&installed, memory_order_acquire);
  if (n == synchronized) return;
  __asm__ volatile("isb" ::: "memory");
  synchronized = n;
#endif
}

void rig_code_sync(void) { synchronize(); }

/* Code memory

   A program's code lives in a mapping of its own, which a custom block owns
   and unmaps when the collector frees it. The mapping is never writable and
   executable at once. On arm64 macOS it is MAP_JIT memory, mapped
   read-write-execute, whose write protection each thread lifts for itself;
   elsewhere it is mapped read-write, written once, then made read-execute. A
   block whose mapping failed holds no memory and the error.

   The system maps at a multiple of its page (Windows: of its allocation
   granularity). For a larger alignment the mapping takes that much more,
   and the code starts at the first multiple of the alignment in it: a POSIX
   system unmaps the bytes around it, Windows commits only the code's and
   releases the whole reservation, from [start], at the end. */

typedef struct {
  char *start; /* Windows' reservation; NULL elsewhere */
  char *base;
  size_t size;
  intnat error;
} mapping;

#define Mapping_val(v) ((mapping *)Data_custom_val(v))

static void finalize_mapping(value v) {
  mapping *m = Mapping_val(v);
  if (m->base == NULL) return;
#if defined(_WIN32)
  VirtualFree(m->start, 0, MEM_RELEASE);
#else
  munmap(m->base, m->size);
#endif
}

static struct custom_operations mapping_ops = {
    "rig.code",      finalize_mapping,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default,
};

/* The first multiple of [align], a power of two, at or after [p]. */
static char *align_up(char *p, size_t align) {
  return (char *)(((uintptr_t)p + align - 1) & ~(uintptr_t)(align - 1));
}

#if defined(__APPLE__) && defined(__aarch64__)
/* On arm64 macOS the system lifts this thread's write protection around
   write_code alone. Under the jit-write-allowlist entitlement it runs only
   the callbacks an image listed when the process started, and ends the
   process for any other. The system reads an image's list up to its first
   NULL, so this is the one list of the image that links this file. */
typedef struct {
  char *to;
  const char *from;
  size_t n;
} code_write;

static int write_code(void *ctx) {
  code_write *w = ctx;
  memcpy(w->to, w->from, w->n);
  return 0;
}

PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP(write_code);

/* A child of fork that its parent made shortly after writing code can
   start with its thread's write protection lifted, and its first call of
   that code then faults: one such fork in a few hundred under load. The
   child sets the protection again before it runs anything, by a write of
   nothing. [watching] is the error of registering that. */
static void protect_child(void) {
  static char none;
  code_write w = {&none, &none, 0};
  pthread_jit_write_with_callback_np(write_code, &w);
}

static pthread_once_t watch_once = PTHREAD_ONCE_INIT;
static int watching;
static void watch_forks(void) {
  watching = pthread_atfork(NULL, NULL, protect_child);
}
#endif

/* A mapping of [size] bytes at a multiple of [align], a power of two,
   writable until installed. Both fit an OCaml int, so their sum fits a
   size_t. The block comes first, so that the mapping is never left without
   an owner. */
value caml_rig_host_map(value v_size, value v_align) {
  CAMLparam2(v_size, v_align);
  CAMLlocal1(v);
  size_t size = (size_t)Long_val(v_size), align = (size_t)Long_val(v_align);
  v = caml_alloc_custom_mem(&mapping_ops, sizeof(mapping), size);
  mapping *m = Mapping_val(v);
  *m = (mapping){NULL, NULL, size, 0};
#if defined(_WIN32)
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  size_t unit = si.dwAllocationGranularity;
  size_t slop = align > unit ? align - unit : 0;
  char *start = VirtualAlloc(NULL, size + slop, MEM_RESERVE, PAGE_NOACCESS);
  if (start == NULL) {
    m->error = -(intnat)GetLastError();
    CAMLreturn(v);
  }
  char *base = align_up(start, align);
  if (VirtualAlloc(base, size, MEM_COMMIT, PAGE_READWRITE) == NULL) {
    m->error = -(intnat)GetLastError();
    VirtualFree(start, 0, MEM_RELEASE);
    CAMLreturn(v);
  }
  m->start = start;
  m->base = base;
#else
  size_t page = (size_t)sysconf(_SC_PAGESIZE);
  size_t span = (size + page - 1) & ~(page - 1);
  size_t slop = align > page ? align - page : 0;
  int prot = PROT_READ | PROT_WRITE, flags = MAP_PRIVATE | MAP_ANON;
#if defined(__APPLE__) && defined(__aarch64__)
  prot |= PROT_EXEC;
  flags |= MAP_JIT;
  pthread_once(&watch_once, watch_forks);
  if (watching != 0) {
    m->error = -watching;
    CAMLreturn(v);
  }
#endif
  char *start = mmap(NULL, span + slop, prot, flags, -1, 0);
  if (start == MAP_FAILED) {
    m->error = -errno;
    CAMLreturn(v);
  }
  char *base = align_up(start, align), *end = start + span + slop;
  if (base > start) munmap(start, (size_t)(base - start));
  if (end > base + span) munmap(base + span, (size_t)(end - (base + span)));
  m->base = base;
#endif
  CAMLreturn(v);
}

/* The address of [mapping], or its error. */
value caml_rig_host_base(value v_mapping) {
  mapping *m = Mapping_val(v_mapping);
  return Val_long(m->base ? (intnat)m->base : m->error);
}

/* Writes [bytes] at the start of [mapping], makes it executable and
   synchronizes the instruction caches with it: 0, or the error. It is the
   only writer of code memory. */
value caml_rig_host_install(value v_mapping, value v_bytes) {
  mapping *m = Mapping_val(v_mapping);
  size_t n = caml_string_length(v_bytes);
#if defined(_WIN32)
  DWORD old;
  memcpy(m->base, Bytes_val(v_bytes), n);
  if (!VirtualProtect(m->base, m->size, PAGE_EXECUTE_READ, &old))
    return Val_long(-(intnat)GetLastError());
  FlushInstructionCache(GetCurrentProcess(), m->base, n);
#else
#if defined(__APPLE__) && defined(__aarch64__)
  code_write w = {m->base, (const char *)Bytes_val(v_bytes), n};
  pthread_jit_write_with_callback_np(write_code, &w);
#else
  memcpy(m->base, Bytes_val(v_bytes), n);
  if (mprotect(m->base, m->size, PROT_READ | PROT_EXEC) != 0)
    return Val_long(-errno);
#endif
  __builtin___clear_cache(m->base, m->base + n);
#endif
#if defined(__aarch64__)
  atomic_fetch_add_explicit(&installed, 1, memory_order_release);
#endif
  return Val_long(0);
}

/* Launches

   Linked code follows System V on x86_64, Windows included, whose own
   convention differs: a function pointer to it carries the attribute
   there. A compiler without GNU attributes would call it with the wrong
   convention. */

#if defined(_WIN64) && (defined(__x86_64__) || defined(_M_X64))
#if !defined(__GNUC__)
#error "calling linked code on x86_64 Windows needs __attribute__((sysv_abi))"
#endif
#define SYSV __attribute__((sysv_abi))
#else
#define SYSV
#endif

typedef void(SYSV *entry)(const void *, int64_t, int64_t);

/* Loaded code need not have Clang function-type metadata before its entry.
   That probe can read outside the mapping; other sanitizer checks apply. */
#if defined(__clang__)
__attribute__((no_sanitize("function")))
#endif
static inline void invoke(entry f, const void *params, int64_t first,
                          int64_t end) {
  synchronize();
  f(params, first, end);
}

/* A launch's entry and its parameters, which every range shares. */
typedef struct {
  entry f;
  const void *params;
} job;

static void body(int64_t first, int64_t end, int worker, void *ctx) {
  (void)worker;
  job *j = ctx;
  invoke(j->f, j->params, first, end);
}

/* The most threads a launch has: past it, a thread's index and the end of a
   range would not fit an int64_t. */
#define MOST_THREADS (UINT64_C(1) << 62)

/* The threads of [b]'s grid, or 0 for a grid with an empty axis or more
   than MOST_THREADS threads. [*groups] is its groups, or 0 where the threads
   are 0. */
static uint64_t threads_of(const struct rig_block *b, uint64_t *groups) {
  uint64_t g = 1, t = 1, n;
  *groups = 0;
  for (int i = 0; i < 3; i++) {
    if (__builtin_mul_overflow(g, (uint64_t)b->groups[i], &g) ||
        __builtin_mul_overflow(t, (uint64_t)b->threads[i], &t))
      return 0;
  }
  if (__builtin_mul_overflow(g, t, &n) || n == 0 || n > MOST_THREADS)
    return 0;
  *groups = g;
  return n;
}

static const struct rig_block *block_of(const struct rig_part *p,
                                        const uint8_t *args) {
  return (const struct rig_block *)(const void *)(args + p->launch.args.block);
}

/* Whether the launch [p] runs: it has no shared memory, over a grid of
   threads that fits threads_of. */
static int runs(const struct rig_part *p, const uint8_t *args) {
  const struct rig_block *b = block_of(p, args);
  uint64_t groups;
  return b->shared == 0 && threads_of(b, &groups) != 0;
}

/* The host runs launches alone. */
static int host_room(void *self, int nwaits, const struct rig_part *parts,
                     int n, void *scratch, const uint8_t *args) {
  (void)self;
  (void)nwaits;
  (void)scratch;
  for (int i = 0; i < n; i++)
    if (parts[i].kind != RIG_LAUNCH || !runs(&parts[i], args))
      return RIG_NEVER;
  return RIG_FITS;
}

/* Runs launch [p] over its grid: the pool cuts its threads into one chunk
   per group and runs them on at most a thread per performance core. Every
   range shares one copy of the parameters, refs placed, in its block's
   place. */
static void launch(const struct rig_part *p, uint8_t *args,
                   const uint64_t *slots) {
  uint8_t *params = rig_place(&p->launch.args, args);
  rig_params(params, &p->launch.args, args, slots);
  uint64_t groups, n = threads_of(block_of(p, args), &groups);
  job j = {(entry)(uintptr_t)p->launch.code, params};
  int64_t threads = rig_pool_performance_cores();
  if ((uint64_t)threads > groups) threads = (int64_t)groups;
  rig_pool_run((int)threads, (int64_t)n, (int64_t)groups, body, &j);
}

/* The most threads a launch runs on, the host's compute units. */
value caml_rig_host_compute_units(value v_unit) {
  (void)v_unit;
  return Val_int(rig_pool_performance_cores());
}

/* The host's state: its driver. Its word is slot 0's. The submitting thread
   runs the launches in order, then makes [v] observable, so every value is
   reached when its submit returns. */
static struct {
  const struct rig_driver *driver;
} host;

static int host_submit(void *self, uint64_t v, const struct rig_wait *waits,
                       int nwaits, const struct rig_part *parts, int nparts,
                       void *scratch, uint8_t *args,
                       const uint64_t *slots, int nslots, uint64_t *times,
                       const char **failure) {
  (void)self;
  (void)scratch;
  (void)waits;
  (void)nwaits;
  (void)nslots;
  (void)failure;
  if (times != NULL) times[0] = rig_now_ns();
  for (int i = 0; i < nparts; i++) launch(&parts[i], args, slots);
  if (times != NULL) times[1] = rig_now_ns();
  atomic_store_explicit(rig_words(), v, memory_order_release);
  return RIG_COMMITTED;
}

/* The work ran at its hand-over, on the host as on a software device:
   nothing is left to commit. */
static int ran_commit(void *self, uint64_t v, const char **failure) {
  (void)self;
  (void)v;
  (void)failure;
  return RIG_OK;
}

static const struct rig_driver host_driver = {host_room, host_submit,
                                              ran_commit, NULL, NULL, NULL};

void *rig_host_state(void) {
  host.driver = &host_driver;
  return &host;
}

/* The software device

   A software device's memory is host memory from the C library's aligned
   allocator, and the submitting thread runs its work: its fills, its
   copies over host addresses and its launches, as the host runs them. Its
   state is its driver and the address of its word, the word rig gave its
   open. */

struct software {
  const struct rig_driver *driver;
  _Atomic uint64_t *word;
};

static void *aligned(size_t align, size_t n) {
#ifdef _WIN32
  return _aligned_malloc(n, align);
#else
  void *p = NULL;
  return posix_memalign(&p, align, n) == 0 ? p : NULL;
#endif
}

static void aligned_free(void *p) {
#ifdef _WIN32
  _aligned_free(p);
#else
  free(p);
#endif
}

/* [v_n] bytes of host memory, on a page from 64 KiB on, or 0. */
value caml_rig_software_alloc(value v_n) {
  size_t n = (size_t)Long_val(v_n);
  void *p = aligned(n >= (1 << 16) ? rig_page_bytes() : 64, n);
  return Val_long((intnat)p);
}

value caml_rig_software_free(value v_p) {
  aligned_free((void *)Long_val(v_p));
  return Val_unit;
}

/* A software device runs fills, copies, and the launches the host runs. */
static int software_room(void *self, int nwaits, const struct rig_part *parts,
                         int n, void *scratch, const uint8_t *args) {
  (void)self;
  (void)nwaits;
  (void)scratch;
  for (int i = 0; i < n; i++) {
    const struct rig_part *p = &parts[i];
    if (p->kind == RIG_LAUNCH ? !runs(p, args)
                              : p->kind != RIG_FILL && p->kind != RIG_COPY)
      return RIG_NEVER;
  }
  return RIG_FITS;
}

/* Runs the copy part [p] over host addresses: a fill sets its row, and a
   box moves its rows, in one move where both sides' rows are contiguous. */
static void copy(const struct rig_part *p) {
  size_t width = (size_t)p->copy.width, rows = (size_t)p->copy.rows;
  if (width == 0 || rows == 0) return;
  char *dst = (char *)(uintptr_t)p->copy.dst + p->copy.dst_offset;
  if (p->copy.fill) {
    memset(dst, p->copy.byte, width);
    return;
  }
  const char *src = (const char *)(uintptr_t)p->copy.src + p->copy.src_offset;
  if (p->copy.src_pitch == width && p->copy.dst_pitch == width) {
    memmove(dst, src, width * rows);
    return;
  }
  for (size_t i = 0; i < rows; i++)
    memmove(dst + i * p->copy.dst_pitch, src + i * p->copy.src_pitch, width);
}

/* Runs the parts in order, the fills with no queue context, then makes [v]
   observable. Its handles are host addresses. A failed fill fails [v]. */
static int software_submit(void *self, uint64_t v,
                           const struct rig_wait *waits, int nwaits,
                           const struct rig_part *parts, int nparts,
                           void *scratch, uint8_t *args, const uint64_t *slots,
                           int nslots, uint64_t *times, const char **failure) {
  (void)waits;
  (void)nwaits;
  (void)scratch;
  (void)nslots;
  struct software *s = self;
  int failed = 0;
  if (times != NULL) times[0] = rig_now_ns();
  for (int i = 0; i < nparts && !failed; i++) {
    const struct rig_part *p = &parts[i];
    if (p->kind == RIG_FILL) failed = rig_fill(NULL, p, args, slots, v) != 0;
    else if (p->kind == RIG_COPY) copy(p);
    else launch(p, args, slots);
  }
  if (times != NULL) times[1] = rig_now_ns();
  if (failed) {
    *failure = "a fill failed";
    return RIG_FAILED;
  }
  atomic_store_explicit(s->word, v, memory_order_release);
  return RIG_COMMITTED;
}

static const struct rig_driver software_driver = {software_room,
                                                  software_submit, ran_commit,
                                                  NULL, NULL, NULL};

/* A new software device's state, whose word lies at [v_word]. */
value caml_rig_software_new(value v_word) {
  struct software *s = malloc(sizeof *s);
  if (s == NULL) caml_raise_out_of_memory();
  s->driver = &software_driver;
  s->word = (_Atomic uint64_t *)Nativeint_val(v_word);
  return caml_copy_nativeint((intnat)s);
}

/* Frees the state [v_s] at its device's stop, after which rig calls none of
   its functions. */
value caml_rig_software_drop(value v_s) {
  free((void *)Nativeint_val(v_s));
  return Val_unit;
}

/* Symbols */

/* The address of the symbol [name] that linked code refers to and does not
   define: its definition in the libraries the process loaded into its global
   scope; 0 if none defines it. */
value caml_rig_host_symbol(value v_name) {
  const char *name = String_val(v_name);
#if defined(_WIN32)
  void *a = NULL;
  HANDLE modules = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
  if (modules == INVALID_HANDLE_VALUE) return Val_long(0);
  MODULEENTRY32 m;
  m.dwSize = sizeof m;
  for (BOOL more = Module32First(modules, &m); more && a == NULL;
       more = Module32Next(modules, &m))
    a = (void *)GetProcAddress(m.hModule, name);
  CloseHandle(modules);
  return Val_long((intnat)a);
#else
  return Val_long((intnat)dlsym(RTLD_DEFAULT, name));
#endif
}
