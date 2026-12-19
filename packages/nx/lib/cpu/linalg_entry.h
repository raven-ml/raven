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

/* Computes [routine] on each of [matrices] matrices of [m] rows and [n]
   columns, as Nx_kernel.S's function of its name does. [arrays] holds the
   address of each operand, then of each result, in that function's order
   (linalg.c, The entries), each C-contiguous; a solve's right-hand sides
   have [r] columns. Answers 1, or 0 where memory ran out, the results then
   unspecified. It reads no OCaml value. */
int nx_cpu_linalg(int routine, int attributes, long long matrices,
                  long long m, long long n, long long r,
                  void *const *arrays);

#endif
