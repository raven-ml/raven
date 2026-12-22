/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Aligned allocation, rig_aligned_alloc and rig_aligned_free. Windows has no
   posix_memalign, and the memory of its _aligned_malloc only _aligned_free
   releases.

   On Linux, memory aligned to a page is mapped, apart from the C library's
   heap, since a driver may lock its pages for a device. A fork shares a page
   with the child until either writes to it, but copies one that a driver
   locked at once, with the whole huge page around it (__folio_try_dup_anon_rmap
   in Linux's rmap.h), while the parent's other threads run on. glibc's free
   writes a small chunk's link in the chunk, then names the chunk in the
   arena, without the lock that a fork takes. With the chunk's page copied
   before the free and the arena's shared after it, the child's arena names a
   chunk without its link, and the child aborts as it follows it. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

#define CAML_NAME_SPACE
#include <caml/mlvalues.h>

#include "rig.h"
#include "rig_edge.h"
#include "rig_stubs.h"

/* The bytes mapped here, for rig's tests. */
static _Atomic size_t mapped;

size_t rig_mapped_bytes(void) {
  return atomic_load_explicit(&mapped, memory_order_relaxed);
}

void *rig_aligned_alloc(size_t align, size_t n) {
#if defined(_WIN32)
  return _aligned_malloc(n, align);
#else
#if defined(__linux__)
  if (align >= rig_page_bytes()) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                   -1, 0);
    if (p == MAP_FAILED) return NULL;
    atomic_fetch_add_explicit(&mapped, n, memory_order_relaxed);
    return p;
  }
#endif
  void *p = NULL;
  return posix_memalign(&p, align, n) == 0 ? p : NULL;
#endif
}

void rig_aligned_free(void *p, size_t align, size_t n) {
#if defined(_WIN32)
  (void)align;
  (void)n;
  _aligned_free(p);
#elif defined(__linux__)
  if (align >= rig_page_bytes()) {
    /* Unmapping the middle of a mapping makes two, which fails at the
       process's limit of them (vm.max_map_count). The bytes then stay mapped,
       and counted. */
    if (munmap(p, n) == 0)
      atomic_fetch_sub_explicit(&mapped, n, memory_order_relaxed);
  } else {
    free(p);
  }
#else
  (void)align;
  (void)n;
  free(p);
#endif
}
