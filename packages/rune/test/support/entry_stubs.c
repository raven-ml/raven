/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

#include <caml/mlvalues.h>

#include "linalg_entry.h"

/* nx.cpu's entry where memory runs out. */
static NX_LINALG_ENTRY void out_of_memory(const void *call, int64_t *done,
                                          void *a, void *b, void *c, void *d) {
  (void)call, (void)a, (void)b, (void)c, (void)d;
  *done = 0;
}

value rune_test_out_of_memory(value unit) {
  (void)unit;
  return Val_long((intnat)out_of_memory);
}
