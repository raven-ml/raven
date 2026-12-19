/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Code memory.

   A program's code lives in a mapping of its own, which a custom block owns
   and unmaps when the collector frees it. The mapping is never writable and
   executable at once. On arm64 macOS it is MAP_JIT memory, mapped
   read-write-execute, whose write protection each thread lifts for itself;
   elsewhere it is mapped read-write, written once, then made read-execute. A
   block whose mapping failed holds no memory and the error: -errno, or
   -GetLastError () on Windows, which caml_rig_host_error_message renders. A
   system without executable memory fails every mapping with ENOSYS.

   The system maps at a multiple of its page (Windows: of its allocation
   granularity). For a larger alignment the mapping takes that much more,
   and the code starts at the first multiple of the alignment in it: a POSIX
   system unmaps the bytes around it, Windows commits only the code's and
   releases the whole reservation, from [start], at the end. Every stub
   holds the runtime: none of them blocks. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__) ||                                                 \
    (defined(_POSIX_MAPPED_FILES) && _POSIX_MAPPED_FILES >= 0 &&            \
     defined(_POSIX_MEMORY_PROTECTION) && _POSIX_MEMORY_PROTECTION >= 0)
#include <sys/mman.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <pthread.h>
#endif
#endif

#include "rig_edge.h"

typedef struct {
  char *start; /* Windows' reservation; NULL elsewhere */
  char *base;
  size_t size;
  intnat error;
} mapping;

/* Each system gives [reserve], which maps [m]'s [size] bytes at the first
   multiple of [align], a power of two, in its mapping and answers 0 or the
   error, [release], which unmaps them, [protect], which writes [n] bytes
   there, makes them executable and synchronizes the instruction caches,
   answering 0 or the error, and [message], the text of an error. */

#if defined(_WIN32)

static intnat reserve(mapping *m, size_t align) {
  SYSTEM_INFO si;
  GetSystemInfo(&si);
  size_t unit = si.dwAllocationGranularity;
  size_t slop = align > unit ? align - unit : 0;
  char *start = VirtualAlloc(NULL, m->size + slop, MEM_RESERVE, PAGE_NOACCESS);
  if (start == NULL) return -(intnat)GetLastError();
  char *base =
      (char *)(((uintptr_t)start + align - 1) & ~(uintptr_t)(align - 1));
  if (VirtualAlloc(base, m->size, MEM_COMMIT, PAGE_READWRITE) == NULL) {
    intnat e = -(intnat)GetLastError();
    VirtualFree(start, 0, MEM_RELEASE);
    return e;
  }
  m->start = start;
  m->base = base;
  return 0;
}

static void release(mapping *m) { VirtualFree(m->start, 0, MEM_RELEASE); }

static intnat protect(mapping *m, const char *bytes, size_t n) {
  DWORD old;
  memcpy(m->base, bytes, n);
  if (!VirtualProtect(m->base, m->size, PAGE_EXECUTE_READ, &old))
    return -(intnat)GetLastError();
  FlushInstructionCache(GetCurrentProcess(), m->base, n);
  return 0;
}

static value message(intnat e) {
  char msg[256];
  DWORD n =
      FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                     NULL, (DWORD)e, 0, msg, sizeof msg, NULL);
  while (n > 0 && (msg[n - 1] == '\n' || msg[n - 1] == '\r')) n--;
  msg[n] = '\0';
  return caml_copy_string(msg);
}

#elif defined(__APPLE__) ||                                                 \
    (defined(_POSIX_MAPPED_FILES) && _POSIX_MAPPED_FILES >= 0 &&            \
     defined(_POSIX_MEMORY_PROTECTION) && _POSIX_MEMORY_PROTECTION >= 0)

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

/* Whether the process asked for code memory. */
static atomic_int mapped;

/* A child of fork that its parent made shortly after writing code can
   start with its thread's write protection lifted, and its first call of
   that code then faults: one such fork in a few hundred under load. The
   child of a process that asked for code memory sets the protection again
   before it runs anything, by a write of nothing. */
static void protect_child(void) {
  static char none;
  if (!atomic_load_explicit(&mapped, memory_order_relaxed)) return;
  code_write w = {&none, &none, 0};
  pthread_jit_write_with_callback_np(write_code, &w);
}
#endif

static intnat reserve(mapping *m, size_t align) {
  size_t page = rig_page_bytes();
  size_t span = (m->size + page - 1) & ~(page - 1);
  size_t slop = align > page ? align - page : 0;
  int prot = PROT_READ | PROT_WRITE, flags = MAP_PRIVATE | MAP_ANON;
#if defined(__APPLE__) && defined(__aarch64__)
  prot |= PROT_EXEC;
  flags |= MAP_JIT;
  atomic_store_explicit(&mapped, 1, memory_order_relaxed);
#endif
  char *start = mmap(NULL, span + slop, prot, flags, -1, 0);
  if (start == MAP_FAILED) return -errno;
  char *base =
      (char *)(((uintptr_t)start + align - 1) & ~(uintptr_t)(align - 1));
  char *end = start + span + slop;
  if (base > start) munmap(start, (size_t)(base - start));
  if (end > base + span) munmap(base + span, (size_t)(end - (base + span)));
  m->base = base;
  return 0;
}

static void release(mapping *m) { munmap(m->base, m->size); }

static intnat protect(mapping *m, const char *bytes, size_t n) {
#if defined(__APPLE__) && defined(__aarch64__)
  code_write w = {m->base, bytes, n};
  pthread_jit_write_with_callback_np(write_code, &w);
#else
  memcpy(m->base, bytes, n);
  if (mprotect(m->base, m->size, PROT_READ | PROT_EXEC) != 0) return -errno;
#endif
  /* On riscv64 Linux this is __riscv_flush_icache for every thread of the
     process: a fence.i alone would reach the processor this thread is on. */
  __builtin___clear_cache(m->base, m->base + n);
  return 0;
}

static value message(intnat e) { return caml_copy_string(strerror((int)e)); }

#else

static intnat reserve(mapping *m, size_t align) {
  (void)m;
  (void)align;
  return -ENOSYS;
}

static void release(mapping *m) { (void)m; }

static intnat protect(mapping *m, const char *bytes, size_t n) {
  (void)m;
  (void)bytes;
  (void)n;
  return -ENOSYS;
}

static value message(intnat e) {
  (void)e;
  return caml_copy_string("the system gives no executable memory");
}

#endif

/* Registers the child's handler of a fork on arm64 macOS (protect_child), as
   rig starts, once however many times a toplevel loads rig's modules;
   nothing elsewhere. */
value caml_rig_host_watch_forks(value v_unit) {
  (void)v_unit;
#if defined(__APPLE__) && defined(__aarch64__)
  static atomic_int watching;
  if (atomic_exchange(&watching, 1)) return Val_unit;
  int e = pthread_atfork(NULL, NULL, protect_child);
  if (e != 0) caml_fatal_error("rig: pthread_atfork failed with error %d", e);
#endif
  return Val_unit;
}

/* Whether a riscv64 host's threads see the code that [protect] writes: on
   riscv64, under Linux alone, whose system call reaches every thread. The
   builtin is another function elsewhere, which on FreeBSD ends the process. A
   host of another instruction set only reaches riscv64 hosts of rig's agent,
   which run Linux. */
value caml_rig_host_syncs_riscv64(value v_unit) {
  (void)v_unit;
#if defined(__riscv) && !defined(__linux__)
  return Val_false;
#else
  return Val_true;
#endif
}

value caml_rig_host_error_message(value v_error) {
  return message(Long_val(v_error));
}

#define Mapping_val(v) ((mapping *)Data_custom_val(v))

static void finalize_mapping(value v) {
  mapping *m = Mapping_val(v);
  if (m->base != NULL) release(m);
}

static struct custom_operations mapping_ops = {
    "rig.code",      finalize_mapping,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default,
};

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
  m->error = reserve(m, align);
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
  intnat e =
      protect(m, (const char *)Bytes_val(v_bytes), caml_string_length(v_bytes));
  if (e != 0) return Val_long(e);
  rig_code_installed();
  return Val_long(0);
}
