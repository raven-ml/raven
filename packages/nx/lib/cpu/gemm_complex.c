/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* A complex contraction is one in its parts' dtype, of twice the columns
   and twice the products (the 1m method, Van Zee, "Implementing
   high-performance complex matrix multiplication via the 1m method", SIAM
   J. Sci. Comput. 2020, its variant for row-stored c). a's K complex
   numbers along the contraction are 2K reals, real and imaginary parts in
   turn, read in place where its numbers lie adjacent along k, or along
   each run of k where it is several; b's element (k, j) = x + iy is
   packed as the block

     row 2k:      … x   y …
     row 2k + 1:  … −y  x …

   so that column 2j sums re·x then im·(−y) for each k, output j's real
   part, and column 2j + 1 re·y then im·x, its imaginary part: b is the
   real product's expansion (gemm.h), which packs it from its numbers
   wherever it lies, its parts negated as the contraction asks. Each part
   is a float contraction of 2K terms, whose bits the real contraction
   keeps at any layout and thread count. Where dst's or init's numbers lie
   apart along the columns, each part is a contraction of its own over b's
   columns of that part. */

#include "gemm.h"

/* [x]'s numbers read as their parts, of the dtype [r]. */
static nx_array as_parts(const nx_array *x, int r) {
  nx_array y = *x;
  y.dtype = r;
  y.bits = x->bits / 2;
  return y;
}

/* A copy of operand [o] into [d] (parts_of), on the threads its bytes
   pay for: a unit is PART_ROWS of one element's rows along [x1]. On
   mochi, a Core Ultra 5 235, on 10 threads the product of a 1024 × 1024
   column-major complex128 matrix by a vector takes 167 us so, 1768 in a
   copy on the calling thread. */
#define PART_ROWS 16

typedef struct {
  const problem *p;
  int o, x0, x1;
  int64_t blocks;
  uint8_t *d;
} parts_copy;

static void parts_rows(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const parts_copy *g = ctx;
  int64_t n0 = g->p->ext[g->x0], n1 = g->p->ext[g->x1];
  for (int64_t u = lo; u < hi; u++) {
    int64_t e = u / g->blocks, i = u % g->blocks * PART_ROWS, c[4] = {e};
    c[g->x1] = i;
    nx_gemm_pack_at(g->p, NULL, g->o, c, g->x0, g->x1, n0,
                    min64(PART_ROWS, n1 - i),
                    g->d + (e * n1 + i) * n0 * g->p->w, n0);
  }
}

/* Operand [o] of the complex problem [p], rows along the axis [x1] of
   numbers along [x0], as [u]'s operand [y] of parts: in place, each step
   doubled, or under [copy] copied into acc in scratch (nx_cpu_take) as
   nx_gemm_pack_at reads it, each batch element's rows C-contiguous, one element
   where [o] steps 0 along the batch. Answers the copy, NULL in place or
   if allocation fails. */
static uint8_t *parts_of(const problem *p, int o, int x0, int x1, int copy,
                         nx_contract_view *u, nx_array *y) {
  const operand *q = &p->op[o];
  int r = part_of(p->acc), w = nx_cpu_width(r);
  int64_t n0 = p->ext[x0], n1 = p->ext[x1];
  if (!copy) {
    *y = as_parts(q->x, r);
    u->offset[o] = 2 * q->first;
    for (int x = BATCH; x <= CON; x++) u->stride[o][x] = 2 * q->st[x];
    return NULL;
  }
  int64_t ne = q->st[BATCH] == 0 ? 1 : p->ext[BATCH];
  uint8_t *d = nx_cpu_take(ne * n1 * n0 * 2 * w);
  if (d == NULL) return NULL;
  parts_copy g = {.p = p, .o = o, .x0 = x0, .x1 = x1,
                  .blocks = ceil_div(n1, PART_ROWS), .d = d};
  nx_cpu_job(ne * g.blocks, 2 * ne * n1 * n0 * p->w,
             nx_gemm_part_cost(ne, n1, n0, p->w), parts_rows, &g);
  *y = (nx_array){.base = d, .dtype = r, .bits = 8 * w};
  u->offset[o] = 0;
  u->stride[o][BATCH] = q->st[BATCH] == 0 ? 0 : 2 * n1 * n0;
  u->stride[o][x1] = 2 * n0;
  u->stride[o][x0] = 2;
  return d;
}

/* The spans [s] of operand [q], read in place, as parts: each step
   doubled, and, where [reals], along k, where its last run steps one
   number, that run twice as long and stepping one part. */
static void parts_spans(const operand *q, int reals, spans *s) {
  for (int x = ROW; x <= CON; x++) {
    if (q->sp[x] == NULL) continue;
    s[x] = *q->sp[x];
    for (int t = 0; t < s[x].n; t++) s[x].stride[t] *= 2;
  }
  if (!reals || q->sp[CON] == NULL) return;
  s[CON].extent[s[CON].n - 1] *= 2;
  s[CON].stride[s[CON].n - 1] = 1;
}

/* The real product of [u] over [ops], b its expansion [ex], a and b read
   along [ps]. */
static int real_on(int r, int order, const nx_contract_view *u,
                   const nx_array *const *ops, const reads *ps,
                   const expansion *ex) {
  problem p = {.acc = r, .w = nx_cpu_width(r), .g = &nx_cpu_table->gemm[r]};
  nx_gemm_lay_out(&p, u, ops, ps);
  p.op[B].ex = ex;
  return nx_gemm_run(&p, order);
}

/* The complex contraction of [v] over [op] in [acc], a and b read along
   their spans [sp] where it is not NULL, b's parts times [re] and [im]. */
int nx_gemm_complex_on(int acc, int order, const nx_contract_view *v,
                       const nx_array *const *op, const reads *sp, int re,
                       int im) {
  int r = part_of(acc);
  int64_t batch = v->extent[BATCH], m = v->extent[ROW], n = v->extent[COL];
  int64_t k = v->extent[CON];
  if (batch == 0 || m == 0 || n == 0) return 1;
  problem p = {.acc = acc, .w = nx_cpu_width(acc)};
  nx_gemm_lay_out(&p, v, op, sp);
  nx_contract_view u = {.extent = {batch, m, 2 * n, 2 * k}};
  reads ps = {0};
  nx_array x[4];
  const nx_array *ops[4] = {&x[A], &x[B], op[INIT] ? &x[INIT] : NULL, &x[DST]};
  int copy_a = op[A]->dtype != acc || (step_of(&p.op[A], CON) != 1 && k > 1);
  int copy_b = op[B]->dtype != acc;
  int copy_i = op[INIT] && op[INIT]->dtype != acc;
  uint8_t *ab = parts_of(&p, A, CON, ROW, copy_a, &u, &x[A]), *ib = NULL;
  uint8_t *bb = parts_of(&p, B, COL, CON, copy_b, &u, &x[B]);
  if (!copy_a) parts_spans(&p.op[A], 1, ps.of[A]);
  if (!copy_b) parts_spans(&p.op[B], 0, ps.of[B]);
  /* An init of another dtype than acc, a result's of another dtype, is
     copied into acc's parts. */
  if (op[INIT])
    ib = parts_of(&p, INIT, COL, ROW, copy_i, &u, &x[INIT]);
  parts_of(&p, DST, COL, ROW, 0, &u, &x[DST]);
  int done = 0;
  if ((copy_a && ab == NULL) || (copy_b && bb == NULL) ||
      (copy_i && ib == NULL))
    goto out;
  u.stride[A][CON] = 1;
  expansion ex = {.re = re, .im = im, .part = -1};
  /* Each part's columns, in turn where dst's or init's numbers lie apart. */
  int apart = n > 1 && (u.stride[DST][COL] != 2 ||
                        (op[INIT] && u.stride[INIT][COL] != 2));
  if (!apart) {
    u.stride[DST][COL] = 1;
    if (op[INIT]) u.stride[INIT][COL] = 1;
    done = real_on(r, order, &u, ops, &ps, &ex);
    goto out;
  }
  u.extent[COL] = n;
  done = 1;
  for (int part = 0; part < 2 && done; part++) {
    nx_contract_view up = u;
    for (int o = INIT; o <= DST; o++) up.offset[o] += part;
    ex.part = part;
    done = real_on(r, order, &up, ops, &ps, &ex);
  }
out:
  nx_cpu_give(ab);
  nx_cpu_give(ib);
  nx_cpu_give(bb);
  return done;
}
