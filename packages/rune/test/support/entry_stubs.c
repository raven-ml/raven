/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

#include <caml/mlvalues.h>

#include "linalg_entry.h"

/* nx.cpu's entry where memory runs out. */
static int out_of_memory(int routine, int attributes, long long matrices,
                         long long m, long long n, long long r,
                         void *const *arrays) {
  (void)routine, (void)attributes, (void)matrices, (void)m, (void)n;
  (void)r, (void)arrays;
  return 0;
}

value rune_test_out_of_memory(value unit) {
  (void)unit;
  return Val_long((intnat)out_of_memory);
}
