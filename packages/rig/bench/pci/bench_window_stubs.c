/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Process memory for the window bench. */

#define _GNU_SOURCE

#include <stdlib.h>

#define CAML_NAME_SPACE
#include <caml/fail.h>
#include <caml/mlvalues.h>

/* [n] new zeroed bytes of the process, which live as long as it does. They
   come from here, not the test support library: support links the test
   framework, which makes each major collection dearer. */
value rig_pci_bench_memory(value n) {
  void *p = calloc(1, (size_t)Long_val(n));
  if (p == NULL) caml_raise_out_of_memory();
  return Val_long((intnat)p);
}
