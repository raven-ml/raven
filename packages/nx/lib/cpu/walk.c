/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Walks: how an elementwise loop is cut into blocks.

   Each element is computed from the operands' elements at its index alone,
   so the walk's order decides no bit, only how memory is read. Its rules,
   in order:

   0. A loop of one axis that one block holds and one thread runs, as a
      small operation's is, runs as that block on the calling thread: the
      rules below and a job would decide the same at a cost that rivals
      the block's. A copy's block of 64 Ki elements can cost more than a
      thread's share, and goes to the rules below. This rule is cpu.h's
      nx_cpu_walk, inline, so that a kernel calls its block function
      directly; the others are nx_cpu_cut.
   1. An innermost axis of fewer than SHORT elements, as a small window's,
      would make a block of a few elements per row: the nearest outer axis
      of at least SHORT becomes the innermost. Byte-wide operands only: a
      sub-byte operand would lose its runs of whole bytes.
   2. Where operand 0 steps by one element along the innermost axis and an
      input steps less along an outer axis than along the innermost, as a
      transposed one does, that axis becomes the rows and blocks are tiles
      a few cache lines of the input wide, so that a tile reads each of the
      input's lines whole, and whole lines of operand 0 long, so that no
      two blocks write one line.
   3. Otherwise a block is a piece of a row, or whole rows of the innermost
      axis along the next. Rows that interleave in operand 0's memory, as
      rule 1's do, go whole into each block, with as much of a row as fits:
      a block then writes whole lines of operand 0, which no block another
      thread runs at the same time writes too.

   The units of the job are planes (indices of the axes outside the rows) ×
   blocks of rows × pieces of a row, and unit u's block is computed from u
   alone, so any thread runs any unit. A job of several threads has at
   least NX_CPU_CHUNKS blocks a thread, so that its threads' strips end
   together: in 64 Ki-element blocks a 1024x1024 float32 copy left 14
   threads one or two blocks each, 12.7 us on fudge against 9.4 in blocks
   of 9 Ki. Where a block is a whole plane of fewer than PLANES elements,
   a unit's block takes the planes that follow it along the next axis out
   too, up to PLANES elements and no more than a block holds: the kernel
   gets them in one call. */

#include "cpu.h"

#define SHORT 8

/* A tile is TILE_WIDE bytes of its widest operand wide along the rows: one
   128-byte line on the M1, eight 64-byte lines on x86-64. Along a row it
   reads across at most TILE_SPAN bytes of the input's address range. On
   kimchi a transposed float32 copy of 512x512 takes 12.4 us in tiles 512
   bytes wide and 13.5 in tiles 128 wide, of 4096x4096 3.21 ms and 3.41;
   on the M1 the 512x512 takes 11.7 us in tiles 512 bytes wide and 9.8 in
   tiles 128 wide. Of 4096x4096 on kimchi, 3.3 ms in tiles spanning 1 MiB
   and 4.0 in tiles spanning 2 MiB. */
#if defined(__x86_64__)
#define TILE_WIDE 512
#else
#define TILE_WIDE 128
#endif
#define TILE_SPAN (1 << 20)

/* The elements of a unit of small planes. A unit's first block costs
   divisions, which a unit per plane of 2x2 windows, 52 elements, pays for
   every 52: kimchi copies the 2x2 windows of 32x16x26x26 float32 in 19.7
   us a plane to a unit, 15.5 at most 4096 elements to one. */
#define PLANES 4096

typedef struct {
  int n;
  nx_loop l;
  int64_t n0, n1;    /* a block's elements per row and rows, at most */
  int64_t pieces;    /* blocks along a row */
  int64_t rowblocks; /* blocks along the rows of a plane */
  int64_t n2;          /* planes a unit runs, along the innermost outer axis */
  int64_t planeblocks; /* units along that axis */
  nx_cpu_block_fn f;
  void *ctx;
} walk;

static void swap_axes(nx_loop *l, int n, int i, int j) {
  int64_t x = l->extent[i];
  l->extent[i] = l->extent[j];
  l->extent[j] = x;
  for (int k = 0; k < n; k++) {
    x = l->step[k][i];
    l->step[k][i] = l->step[k][j];
    l->step[k][j] = x;
  }
}

static int64_t magnitude(int64_t x) { return x < 0 ? -x : x; }

/* The outer axis along which an input of [l] steps least, if it steps less
   there than along the innermost axis, where operand 0 steps by one
   element; -1 otherwise. An axis the input is broadcast along, of step 0,
   is not a transposed one. */
static int tile_axis(int n, const nx_loop *l) {
  int r = l->rank, t = -1;
  if (r < 2 || l->step[0][r - 1] != 1) return -1;
  for (int k = 1; k < n && t < 0; k++) {
    int64_t least = magnitude(l->step[k][r - 1]);
    for (int i = 0; i < r - 1; i++)
      if (l->step[k][i] != 0 && magnitude(l->step[k][i]) < least) {
        least = magnitude(l->step[k][i]);
        t = i;
      }
  }
  return t;
}

/* Rules 1 and 2 on the loop [wl] over the [n] operands [a]: answers
   whether its blocks are tiles. */
static int order(int n, const nx_array *a, nx_loop *wl) {
  int r = wl->rank;
  for (int k = 0; k < n; k++)
    if (a[k].bits < 8) return 0;
  if (r < 2) return 0;
  if (wl->extent[r - 1] < SHORT)
    for (int i = r - 2; i >= 0; i--)
      if (wl->extent[i] >= SHORT) {
        swap_axes(wl, n, i, r - 1);
        break;
      }
  int t = tile_axis(n, wl);
  if (t < 0) return 0;
  swap_axes(wl, n, t, r - 2);
  return 1;
}

/* The cost of the loop [wl] over the [n] operands [a] as the walk orders
   it, [tiled] or not, [per] an element, but at least its operands' bytes
   in the unit's time, which moves each byte it copies twice, read and
   written: strided where its blocks are tiles, an operand steps more than
   one element along its rows, or it runs several rows of fewer than SHORT
   elements, as a sub-byte operand's that the walk cannot reorder. */
static double ordered_cost(int n, const nx_array *a, const nx_loop *wl,
                           int tiled, double per) {
  int r = wl->rank, strided = tiled || (r > 1 && wl->extent[r - 1] < SHORT);
  double elements = 1, bits = 0;
  for (int i = 0; i < r; i++) elements *= (double)wl->extent[i];
  for (int k = 0; k < n; k++) {
    strided |= magnitude(wl->step[k][r - 1]) > 1;
    bits += a[k].bits;
  }
  if (per < bits / 16) per = bits / 16;
  return elements * per * (strided ? NX_CPU_STRIDED_COST : 1);
}

double nx_cpu_loop_cost(int n, const nx_array *a, const nx_loop *l,
                        double per) {
  if (l->rank < 2) return ordered_cost(n, a, l, 0, per);
  nx_loop wl = *l;
  return ordered_cost(n, a, &wl, order(n, a, &wl), per);
}

/* The bytes of the loop [l]'s elements over the [n] operands [a]. */
static int64_t loop_bytes(int n, const nx_array *a, const nx_loop *l) {
  int64_t elements = 1, bits = 0;
  for (int i = 0; i < l->rank; i++) elements *= l->extent[i];
  for (int k = 0; k < n; k++) bits += a[k].bits;
  return elements * bits / 8;
}

int nx_cpu_walk_threads(int n, const nx_array *a, const nx_loop *l,
                        double per) {
  /* A held call, as every small call is, runs on its own thread whatever
     its cost (nx_cpu_threads): its entry priced the loop already. */
  if (nx_cpu_held || nx_cpu_one) return 1;
  return nx_cpu_threads(loop_bytes(n, a, l), nx_cpu_loop_cost(n, a, l, per));
}

/* Unit u's block: its first plane, then the same block in each next plane
   along the innermost axis outside the rows that the unit runs. */
static void block_of(const walk *w, int64_t u, nx_cpu_block *b) {
  const nx_loop *l = &w->l;
  int r = l->rank;
  int64_t piece = u % w->pieces;
  u /= w->pieces;
  int64_t rows = u % w->rowblocks;
  u /= w->rowblocks;
  int64_t i0 = piece * w->n0, j0 = rows * w->n1;
  int64_t len = l->extent[r - 1], height = r > 1 ? l->extent[r - 2] : 1;
  b->n0 = len - i0 < w->n0 ? len - i0 : w->n0;
  b->n1 = height - j0 < w->n1 ? height - j0 : w->n1;
  for (int k = 0; k < w->n; k++) {
    b->s0[k] = l->step[k][r - 1];
    b->s1[k] = r > 1 ? l->step[k][r - 2] : 0;
    b->at[k] = l->first[k] + i0 * b->s0[k] + j0 * b->s1[k];
    b->s2[k] = r > 2 ? l->step[k][r - 3] : 0;
  }
  b->n2 = 1;
  if (r < 3) return;
  /* u is the plane: its index on each axis outside the rows, innermost
     first, the innermost in runs of n2. */
  int64_t x = u % w->planeblocks * w->n2, planes = l->extent[r - 3] - x;
  u /= w->planeblocks;
  b->n2 = planes < w->n2 ? planes : w->n2;
  for (int k = 0; k < w->n; k++) b->at[k] += x * l->step[k][r - 3];
  for (int i = r - 4; i >= 0; i--) {
    x = u % l->extent[i];
    u /= l->extent[i];
    for (int k = 0; k < w->n; k++) b->at[k] += x * l->step[k][i];
  }
}

static void units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const walk *w = ctx;
  nx_cpu_block b;
  for (int64_t u = lo; u < hi; u++) {
    block_of(w, u, &b);
    w->f(&b, w->ctx);
  }
}

void nx_cpu_cut(int n, const nx_array *a, const nx_loop *l, int64_t most,
                double per, nx_cpu_block_fn f, void *ctx) {
  walk w = {n, *l, 0, 0, 0, 0, 1, 1, f, ctx};
  nx_loop *wl = &w.l;
  int r = wl->rank, widest = 1;
  if (wl->extent[0] == 0) return;
  for (int k = 0; k < n; k++)
    if (a[k].bits / 8 > widest) widest = a[k].bits / 8;
  int tiled = order(n, a, wl);
  int64_t elements = 1;
  for (int i = 0; i < r; i++) elements *= wl->extent[i];
  int64_t bytes = loop_bytes(n, a, wl);
  double cost = ordered_cost(n, a, wl, tiled, per);
  /* A job's threads share its blocks, but a tile keeps its width: a
     512x512 transposed copy took 16.3 us on six of fudge's cores in 52
     tiles 42 elements wide, 13.7 in four tiles of 128x512. */
  int64_t threads = nx_cpu_threads(bytes, cost);
  int64_t share = (elements + threads * NX_CPU_CHUNKS - 1) /
                  (threads * NX_CPU_CHUNKS);
  if (!tiled && threads > 1 && share < most) most = share;
  int64_t len = wl->extent[r - 1], height = r > 1 ? wl->extent[r - 2] : 1;
  if (tiled) {
    /* The tile reads its input's lines whole and writes long runs of the
       output, as long as its span allows. */
    int64_t stride = 1;
    for (int k = 1; k < n; k++) {
      int64_t b = magnitude(wl->step[k][r - 1]) * (a[k].bits / 8);
      if (b > stride) stride = b;
    }
    int64_t across = TILE_SPAN / stride > 1 ? TILE_SPAN / stride : 1;
    /* A block of fewer elements than the tile's rows takes fewer rows. */
    w.n1 = TILE_WIDE / widest < height ? TILE_WIDE / widest : height;
    if (w.n1 > most) w.n1 = most;
    if (across > most / w.n1) across = most / w.n1;
    /* Whole lines of operand 0 a row, which no block another thread runs
       at once writes too, and which a copy may stream (copy.c): a
       transposed 4000x4000 float32 copy took 6.09 ms in tiles 64 wide
       against 6.76 in tiles 65 wide on one Arrow Lake core. */
    int64_t line = RIG_LINE_BYTES / (a[0].bits / 8);
    if (across > line) across -= across % line;
    w.n0 = across < len ? across : len;
  } else if (r > 1 && height <= most &&
             magnitude(wl->step[0][r - 2]) < magnitude(wl->step[0][r - 1])) {
    w.n1 = height;
    w.n0 = most / height < len ? most / height : len;
  } else {
    w.n0 = len < most ? len : most;
    w.n1 = most / w.n0 < height ? most / w.n0 : height;
  }
  w.pieces = (len + w.n0 - 1) / w.n0;
  w.rowblocks = (height + w.n1 - 1) / w.n1;
  int64_t planes = elements / (len * height);
  if (r > 2) {
    /* A block of a whole small plane runs with the next ones in its
       unit. */
    int64_t merged = PLANES < most ? PLANES : most;
    if (w.pieces == 1 && w.rowblocks == 1 && len * height < merged)
      w.n2 = merged / (len * height);
    if (w.n2 > wl->extent[r - 3]) w.n2 = wl->extent[r - 3];
    w.planeblocks = (wl->extent[r - 3] + w.n2 - 1) / w.n2;
    planes = planes / wl->extent[r - 3] * w.planeblocks;
  }
  nx_cpu_job(planes * w.rowblocks * w.pieces, bytes, cost, units, &w);
}
