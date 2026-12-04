/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Aligned allocation, rig_aligned_alloc and rig_aligned_free. Windows has no
   posix_memalign, and the memory of its _aligned_malloc only _aligned_free
   releases. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stddef.h>
#include <stdlib.h>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "rig_stubs.h"

void *rig_aligned_alloc(size_t align, size_t n) {
#if defined(_WIN32)
  return _aligned_malloc(n, align);
#else
  void *p = NULL;
  return posix_memalign(&p, align, n) == 0 ? p : NULL;
#endif
}

void rig_aligned_free(void *p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  free(p);
#endif
}
