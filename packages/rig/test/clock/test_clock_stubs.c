/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A C caller of rig_clock.h. */

#define CAML_NAME_SPACE
#include <caml/mlvalues.h>

#include "rig_clock.h"

/* rig_now_ns (). */
value clock_test_now(value unit) {
  (void)unit;
  return Val_long((intnat)rig_now_ns());
}
