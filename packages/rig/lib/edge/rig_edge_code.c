/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Running code rig linked on the host: rig_code_installed and
   rig_code_sync. */

#include <stdatomic.h>
#include <stdint.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "rig_edge.h"

/* Instruction streams

   A core that runs code another core wrote must synchronize its instruction
   stream with it: the writer's cache maintenance reaches every core, but
   only a context synchronization (isb) makes a core refetch, and a pool
   worker takes none between jobs. [installed] counts the installs of code;
   before each call of linked code a thread synchronizes if code was
   installed since it last did, which costs a load when none was. The
   writer's cache maintenance completes before its count is published. x86
   keeps its instruction stream coherent with stores, and on riscv64 the
   system call that makes a writer's code visible does so to every thread of
   the process, whichever processor runs it next. */

#if defined(__aarch64__)
static _Atomic uint64_t installed;
static _Thread_local uint64_t synchronized;
#endif

void rig_code_installed(void) {
#if defined(__aarch64__)
  atomic_fetch_add_explicit(&installed, 1, memory_order_release);
#endif
}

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
   exceed the largest frame linked code takes: tolk's host kernels hold
   panels of up to Stage's panels_bytes, 96 KiB together, and a frame of at
   most about 1 KiB around them (768 bytes measured). A tail of 64 KiB let a
   frame of one 64 KiB panel, entered near the bottom, write below the
   stack's reservation. Linked code probing its stack (__chkstk, which rig
   would then supply) would remove the bound; the tail, reserved and never
   committed, costs no time. This holds on x86_64 and arm64 alike. */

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

void rig_code_sync(void) {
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
