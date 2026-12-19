/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The matrix routines' entry for code compiled while a program runs, which
   calls it at its address. Such code holds this file's digest
   (Nx_cpu.linalg_entry), so that code kept on disk is compiled again where
   the entry is another. */

#ifndef NX_CPU_LINALG_ENTRY_H
#define NX_CPU_LINALG_ENTRY_H

#include <stdint.h>

/* The routines. */
enum { LU, CHOLESKY, QR, SOLVE_TRIANGULAR, EIGH, SVD, EIG };

/* The attributes, a set of bits: the operand's dtype, float64 without
   either of the first two; then a call's of linalg.c. */
enum {
  ENTRY_SINGLE = 1,
  ENTRY_COMPLEX = 2,
  ENTRY_UPPER = 4,
  ENTRY_ADJOINT = 8,
  ENTRY_UNIT = 16,
  ENTRY_COMPLETE = 32,
  ENTRY_VECTORS = 64
};

/* What a call computes: [routine] on each of [matrices] matrices of [m] rows
   and [n] columns; a solve's right-hand sides have [r] columns. */
typedef struct {
  int64_t routine, attributes, matrices, m, n, r;
} nx_linalg_call;

/* Compiled code calls the entry as rig calls that code: by System V on x86-64,
   on Windows too. */
#if defined(_WIN32) && defined(__x86_64__)
#define NX_LINALG_ENTRY __attribute__((sysv_abi))
#else
#define NX_LINALG_ENTRY
#endif

/* Computes the nx_linalg_call that starts at [call], of any alignment, as
   Nx_kernel.S's function of its name does. [a] to [d] are each operand, then
   each result, in that function's order (linalg.c, The entries), each
   C-contiguous; those past the routine's own are not read. [done] becomes 1,
   or 0 where memory ran out, the results then unspecified. It reads no OCaml
   value. */
NX_LINALG_ENTRY void nx_cpu_linalg(const void *call, int64_t *done, void *a,
                                   void *b, void *c, void *d);

#endif
