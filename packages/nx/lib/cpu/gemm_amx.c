/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Contraction kernels on the matrix unit of Apple's M1 (amx.h), and the amx
   table: base's, with these kernels for chain order.

   A register holds L = 64 / w elements of w bytes: 16 float32, 8 float64.
   A kernel adds 2L × 2L outputs per step of k, 32 × 32 float32 or 16 × 16
   float64, as four L × L accumulators in Z, q = 2·(row half) + (column
   half): output (i, j) lives in Z row w·(i mod L) + q, lane j mod L. A
   step loads a's 2L elements into Y and b's 2L into X, 128 bytes each, and
   runs four outer products, one per accumulator: on one thread, the
   unit's peak, fma32 at 1.49 TFLOP/s and fma64 at 372 GFLOP/s on the M1
   Max, with operands in the caches. Four steps load at a time, into all
   eight X and Y registers. a is packed, each step on 128 bytes; b may be
   read in place, by pairs of registers where its steps lie on 128 bytes,
   else a register at a time where they lie on 64, else through the 64-byte
   lines that hold them (tile). Each output adds a[i]·b[j] fused, in
   increasing k: the chain NEON's kernels compute, bit for bit on every
   result but a NaN, which the unit gives as the default NaN. The driver
   calls either for each block of a chain (cpu.h's NX_CPU_CHAIN_TERMS),
   so that a product has one association on both, whichever its threads
   choose (gemm.c's fastest).

   A sliver of n columns, L ≤ n < 2L, is a tile whose column halves are
   its first L columns and its last L, read in place and stored straight
   to c: the columns in both halves are computed twice, in the same order,
   and stored twice with the same bits. Narrower slivers are packed and
   computed into a buffer (edge). On the M1 Max a 50³ float32 product took
   1.59 us with its 18-column sliver packed and copied out, 1.17 so.

   The kernel and the pack run in a live state of the unit that enter makes
   and leave ends, once per body of the driver's jobs (gemm.c): a state per
   call drained the unit at each end. A thread holds none between jobs. A
   call of a chain's block, 256 steps of k, is 1,024 outer products,
   against which the tile's stores from Z cost about 12%, four times the
   3% measured for a call of a KC block of 1024 steps; each call starts
   from +0, which four outer products write, and adds the outputs of the
   blocks before it to Z's rows as it stores them. An M1 has one unit per
   cluster of cores, which every core of the cluster feeds: products run
   on all the performance cores, which on
   the M1 Max beat one thread per unit (1024³ float32: 1.09 against 2.02
   ms).

   A kernel's speed and a thread's start on the unit price its jobs
   (cpu.h): a 128³ product runs on one thread, which beats eight (5.9
   against 8.0 us). The cores of a cluster share its unit, so that the M1
   Max's eight performance cores hold two: products of at most 8 rows, as
   decoding is, run faster on the cores' vector units (base's kernels, the
   table's other), and the unit packs only in jobs of at most one thread
   per unit (gemm.c).

   The functions below take the element's bytes [w]: 4 or 8, a constant
   in each width's kernel and pack, into which they are inlined. */

#include "cpu.h"

#if defined(__APPLE__) && defined(__aarch64__)

#include <string.h>
#include <sys/sysctl.h>

#include "amx.h"

/* The unit's speed (cpu.h), against the 100 GB/s a performance core's
   memcpy moves: fma32 at 1.36 TFLOP/s from one thread of the M1 Max in a
   product, fma64 at a quarter of it, as each outer product adds a quarter
   as many. */
#define SPEED32 13.0
#define SPEED64 (SPEED32 / 4)

/* The price from which a product's job on the unit gains from a second
   thread: on the M1 Max about 1.45 MB.

     product       priced at   two threads against one
     float32 160³    0.84 MB   1.09
     float32 192³    1.38 MB   1.03
     float32 224³    2.13 MB   0.90
     float64 96³     0.69 MB   1.11
     float64 128³    1.55 MB   0.97
     float64 160³    2.93 MB   0.85 */
#define TWO_THREADS 1450000

/* What a thread adds to a job's start on the unit (cpu.h), past a core
   job's NX_CPU_THREAD_BYTES: such that two threads pay from TWO_THREADS,
   the cost c where c / 2 + NX_CPU_START_BYTES + NX_CPU_THREAD_BYTES +
   START = c. */
#define START (TWO_THREADS / 2 - NX_CPU_START_BYTES - NX_CPU_THREAD_BYTES)

/* What a product on the unit adds to its flops' time on one thread
   (cpu.h): its state made and drained, a packed, its edges, set between
   the sizes where a core and the unit take turns. On the M1 Max float32
   products up to 22³ took less time on a core (22³: 0.49 µs against
   0.72), from 24³ on the unit (0.48 against 0.51): CALL32 lies between
   the 20.4 and 24.2 KiB that split them. float64 14³ took 0.37 µs on a
   core against 0.59 on the unit, 16³ 0.39 on the unit against 0.41 on a
   core: CALL64 between 7.6 and 13.5 KiB. */
#define CALL32 (22 * 1024)
#define CALL64 (11 * 1024)

#define INLINE static inline __attribute__((always_inline))

/* The elements of a register. */
#define LANES(w) (64 / (w))

/* A tile's side, 2L, and the bytes of a row of it: two registers. */
#define SIDE(w) (2 * LANES(w))
#define ROW_BYTES 128

/* The Z row of row [i]'s column half [h] of a tile. */
#define ZROW(w, i, h) ((w) * ((i) % LANES(w)) + 2 * ((i) / LANES(w)) + (h))

/* Whether [p], and every [step] bytes from it, lie on 128 bytes: where a
   pair load moves two registers at once. */
static int on128(const void *p, int64_t step) {
  return ((uintptr_t)p | (uintptr_t)step) % ROW_BYTES == 0;
}

/* The load or store [move] of registers [r] and [r + 1] from or to the
   64 bytes at [p] and those [hi] bytes past it: in one instruction where
   [paired], which needs [hi] 64 and [p] on 128 bytes, else in two. */
#define MOVE2(move, p, r, hi, paired)                                \
  do {                                                               \
    if (paired) move((uint64_t)(p) | NX_AMX_PAIR, r);                \
    else {                                                           \
      move(p, r);                                                    \
      move((p) + (hi), (r) + 1);                                     \
    }                                                                \
  } while (0)

/* Loads the first [rows] rows of the tile at [c], [ldc] bytes apart, into
   Z, each row's column halves [hi] bytes apart: row L·h + i of the tile is
   the Z rows ZROW(w, i, 0) + 2h and the next, adjacent, so that where its
   halves are adjacent and its rows start on 128 bytes each moves in one
   instruction, else in two. One loop over the rows, rather than these over
   h and i, made the pack's transposes a quarter slower on the M1 Max. */
INLINE void zload(int w, const uint8_t *c, int64_t ldc, int64_t hi,
                  int64_t rows) {
  int paired = hi == 64 && on128(c, ldc), l = LANES(w);
  for (int h = 0; h < 2; h++)
    for (int i = 0; i < l && l * h + i < rows; i++)
      MOVE2(NX_AMX_LDZ, c + (l * h + i) * ldc, ZROW(w, i, 0) + 2 * h, hi,
            paired);
}

/* Z's rows to the tile, as zload reads them, or where [add] added to it:
   each row loads into a pair of X's registers, four pairs by turns. */
INLINE void zstore(int w, uint8_t *c, int64_t ldc, int64_t hi, int64_t rows,
                   int add) {
  int paired = hi == 64 && on128(c, ldc), l = LANES(w);
  for (int h = 0; h < 2; h++)
    for (int i = 0; i < l && l * h + i < rows; i++) {
      uint8_t *y = c + (l * h + i) * ldc;
      int z = ZROW(w, i, 0) + 2 * h, r = 2 * (i % 4);
      if (add) MOVE2(NX_AMX_LDX, y, r, hi, paired);
      for (int q = 0; add && q < 2; q++)
        if (w == 4) NX_AMX_ADDX32(64 * (r + q), z + q);
        else NX_AMX_ADDX64(64 * (r + q), z + q);
      MOVE2(NX_AMX_STZ, y, z, hi, paired);
    }
}

/* A row of +0, a pair of Y registers for zeroing Z. */
static _Alignas(ROW_BYTES) const uint8_t zeros[ROW_BYTES];

/* Sets Z to +0: fma32's four accumulators, its 64 rows, take 1·y, y +0. */
static void zzero(void) {
  NX_AMX_LDY((uint64_t)zeros | NX_AMX_PAIR, 0);
  for (int q = 0; q < 4; q++)
    NX_AMX_FMA32_SKIP(0, 0, q, NX_AMX_SKIP_Z | NX_AMX_SKIP_X);
}

/* The four outer products of a step whose column halves lie at X's bytes
   [x0] and [x1] and whose row halves at Y's [y] and [y + 64]. */
INLINE void outer(int w, int x0, int x1, int y) {
  for (int q = 0; q < 4; q++) {
    int x = q % 2 ? x1 : x0, yq = y + 64 * (q / 2);
    if (w == 4) NX_AMX_FMA32(x, yq, q);
    else NX_AMX_FMA64(x, yq, q);
  }
}

/* The four outer products of the step in X and Y's registers [r] and
   [r + 1]. */
INLINE void outer4(int w, int r) { outer(w, 64 * r, 64 * r + 64, 64 * r); }

/* How a tile loads b's steps: as they lie, or through the 64-byte lines
   that hold them (tile). */
typedef enum { B_AS_LAID, B_BY_LINES } b_load;

/* The first [rows] rows of the tile at [c]: a's packed steps from [a],
   each on 128 bytes, times b's columns in two halves of L, the second [hi]
   bytes past the first in b and in c; steps [a_k] and [b_k] bytes apart.
   The rows past [rows] are computed from a's padding and not stored.

   By B_BY_LINES, each step of b loads the one to three aligned lines that
   hold its two halves, no line past them, one step at a time, and the
   outer products read X from the step's offset into them, as a load off
   64 bytes costs the unit more: an outer product reads its 64 bytes from
   any offset of X, wrapping (corsix/amx's fma.md, MIT). On the M1 Max a
   100³ float32 product, its rows 400 bytes apart, took 4.86 µs with b's
   loads off 64 bytes, 4.29 so; 56³ 1.06 and 0.98. A tile that reads its
   steps once keeps the loads off 64 bytes, four steps at a time: 24³ took
   3% longer through the lines. */
INLINE void tile(int w, int64_t k, const uint8_t *a, int64_t a_k,
                 const uint8_t *b, int64_t b_k, uint8_t *c, int64_t ldc,
                 int64_t hi, int64_t rows, b_load load, int add) {
  int pair_b = hi == 64 && on128(b, b_k);
  zzero();
  int64_t p = 0;
  if (load == B_BY_LINES) {
    for (; p < k; p++) {
      const uint8_t *row = b + p * b_k;
      const uint8_t *line =
          (const uint8_t *)((uintptr_t)row & ~(uintptr_t)63);
      int off = (int)(row - line);
      NX_AMX_LDY((uint64_t)(a + p * a_k) | NX_AMX_PAIR, 0);
      NX_AMX_LDX(line, 0);
      if (off + hi > 0) NX_AMX_LDX(line + 64, 1);
      if (off + hi > 64) NX_AMX_LDX(line + 128, 2);
      outer(w, off, off + (int)hi, 0);
    }
    zstore(w, c, ldc, hi, rows, add);
    return;
  }
  for (; p + 4 <= k; p += 4) {
    for (int s = 0; s < 4; s++) {
      NX_AMX_LDY((uint64_t)(a + (p + s) * a_k) | NX_AMX_PAIR, 2 * s);
      MOVE2(NX_AMX_LDX, b + (p + s) * b_k, 2 * s, hi, pair_b);
    }
    for (int s = 0; s < 4; s++) outer4(w, 2 * s);
  }
  for (; p < k; p++) {
    NX_AMX_LDY((uint64_t)(a + p * a_k) | NX_AMX_PAIR, 0);
    MOVE2(NX_AMX_LDX, b + p * b_k, 0, hi, pair_b);
    outer4(w, 0);
  }
  zstore(w, c, ldc, hi, rows, add);
}

/* Copies [bytes] from [s] to [d], a multiple of 4 below 64, by moves of
   16, 8 or 4 bytes, the last ending at [bytes]: inline, where memcpy would
   be a call. */
INLINE void copy_short(uint8_t *d, const uint8_t *s, int64_t bytes) {
  if (bytes >= 16) {
    for (int64_t i = 0; i + 16 < bytes; i += 16) memcpy(d + i, s + i, 16);
    memcpy(d + bytes - 16, s + bytes - 16, 16);
  } else if (bytes >= 8) {
    memcpy(d, s, 8);
    memcpy(d + bytes - 8, s + bytes - 8, 8);
  } else if (bytes > 0) memcpy(d, s, 4);
}

/* The rows of an edge's buffer: a block of a's, MC below. */
#define EDGE_ROWS 128

/* [m] rows, at most EDGE_ROWS (the kernel splits more into pieces of
   EDGE_ROWS), of [n] columns, fewer than L: each of their tiles whole
   into one buffer on the stack, then copied out. A load
   of the cores waits for the unit's stores before it: on the M1 Max the
   first load after STZ and CLR waits about 160 ns, whatever it reads, so
   that a profile charges the unit's work to the next code that loads. A
   copy per tile waited on each tile in turn; one copy waits once. Apart
   from the kernel, so that the kernel's frame holds no buffer, which
   macOS would probe page by page at each call. */
static __attribute__((noinline)) void edge(
    int w, int64_t m, int64_t k, const uint8_t *a, int64_t a_row,
    int64_t a_k, const uint8_t *b, int64_t b_k, uint8_t *y, int64_t ldc,
    int64_t n, int add) {
  _Alignas(ROW_BYTES) uint8_t t[EDGE_ROWS * ROW_BYTES];
  for (int64_t i = 0; add && i < m; i++)
    copy_short(t + ROW_BYTES * i, y + i * ldc, n * w);
  for (int64_t i0 = 0; i0 < m; i0 += SIDE(w)) {
    int64_t rows = m - i0 < SIDE(w) ? m - i0 : SIDE(w);
    const uint8_t *ai = a + i0 * a_row;
    uint8_t *ti = t + i0 * ROW_BYTES;
    if (w == 4)
      tile(4, k, ai, a_k, b, b_k, ti, ROW_BYTES, 64, rows, B_AS_LAID, add);
    else tile(8, k, ai, a_k, b, b_k, ti, ROW_BYTES, 64, rows, B_AS_LAID, add);
  }
  for (int64_t i = 0; i < m; i++)
    copy_short(y + i * ldc, t + ROW_BYTES * i, n * w);
}

/* a is packed (NX_CPU_A_PACKED), its rows adjacent. */
INLINE void kernel(int w, int64_t m, int64_t n, int64_t k, const void *va,
                   int64_t a_row, int64_t a_k, const void *vb, int64_t b_k,
                   void *vc, int64_t ldc, int add) {
  const uint8_t *a = va, *b = vb;
  uint8_t *c = vc;
  int wide = n >= LANES(w);
  int64_t step = wide ? SIDE(w) : EDGE_ROWS;
  /* b's steps off 64 bytes that tiles of several blocks of rows reread
     load through their lines (tile). */
  b_load load = m > SIDE(w) && ((uintptr_t)b | (uintptr_t)(b_k * w)) % 64
                    ? B_BY_LINES
                    : B_AS_LAID;
  for (int64_t i0 = 0; i0 < m; i0 += step) {
    int64_t rows = m - i0 < step ? m - i0 : step;
    const uint8_t *ai = a + i0 * a_row * w;
    uint8_t *ci = c + i0 * ldc * w;
    if (wide)
      tile(w, k, ai, a_k * w, b, b_k * w, ci, ldc * w, (n - LANES(w)) * w,
           rows, load, add);
    else
      edge(w, rows, k, ai, a_row * w, a_k * w, b, b_k * w, ci, ldc * w, n,
           add);
  }
}

static void kernel_f32(int64_t m, int64_t n, int64_t k, const void *a,
                       int64_t a_row, int64_t a_k, const void *b,
                       int64_t b_k, void *c, int64_t ldc, int add) {
  kernel(4, m, n, k, a, a_row, a_k, b, b_k, c, ldc, add);
}

static void kernel_f64(int64_t m, int64_t n, int64_t k, const void *a,
                       int64_t a_row, int64_t a_k, const void *b,
                       int64_t b_k, void *c, int64_t ldc, int add) {
  kernel(8, m, n, k, a, a_row, a_k, b, b_k, c, ldc, add);
}

/* Transposes [rows] rows, at most 2L, of [steps] steps, L to 2L, from [s]
   into [d], rows [ld] and steps [pitch] bytes apart, on the unit, and
   stores steps [first] to [steps] - 1. The rows load as a tile's (zload),
   their halves the first L steps and the last L, [hi] bytes apart; step k
   is then lane k of row i's first half, k < L, or lane k - hi / w of its
   second, a column of Z, which extrv c = w·lane + half moves into Y for
   the rows below L and c + 2 for the others. Steps that start on 128 bytes
   store in one instruction, others in two. A move rounds nothing, so
   every bit moves, a NaN's payload included; past [rows], a step holds
   what Z held. */
INLINE void transpose(int w, const uint8_t *s, int64_t ld, uint8_t *d,
                      int64_t pitch, int64_t rows, int64_t first,
                      int64_t steps, int64_t hi) {
  int l = LANES(w), out_pairs = on128(d, pitch);
  zload(w, s, ld, hi, rows);
  for (int k = first; k < steps; k++) {
    int half = k >= l, c = w * (half ? k - (int)(hi / w) : k) + half;
    if (w == 4) {
      NX_AMX_EXTRV32(0, c);
      NX_AMX_EXTRV32(64, c + 2);
    } else {
      NX_AMX_EXTRV64(0, c);
      NX_AMX_EXTRV64(64, c + 2);
    }
    MOVE2(NX_AMX_STY, d + k * pitch, 0, 64, out_pairs);
  }
}

/* The elements below which rows of L to 2L steps, contiguous across, move
   element by element rather than through transposes, whose latency on
   the unit a small product waits for. On the M1 Max, transposing every
   such pack made float64 products of 9³ to 14³ (81 to 196 elements of a)
   5-10% slower; float32 18³ (324) is 7% faster. */
#define SHORT_LEAST 320

/* [n0] rows of [n1] steps, L to 2L, contiguous across, [s0] elements
   apart, into [d]: 2L rows at a time through transpose, as their first L
   steps and their last L. Apart from pack, into which its transposes
   inlined made float64 products whose packs move element by element 3-5%
   slower on the M1 Max (14³, 16 × 12 × 16). */
static __attribute__((noinline)) void short_steps(int w, int64_t n0,
                                                  int64_t n1,
                                                  const uint8_t *s,
                                                  int64_t s0, uint8_t *d,
                                                  int64_t pitch) {
  int64_t side = SIDE(w), hi = (n1 - LANES(w)) * w;
  for (int64_t i = 0; i < n0; i += side) {
    int64_t rows = n0 - i < side ? n0 - i : side;
    const uint8_t *from = s + i * s0 * w;
    if (w == 4)
      transpose(4, from, s0 * 4, d + i * 4, pitch * 4, rows, 0, n1, hi);
    else transpose(8, from, s0 * 8, d + i * 8, pitch * 8, rows, 0, n1, hi);
  }
}

/* The pack. Contiguous rows of at least L elements move 2L at a time
   through X, four rows to the eight registers, then the rest L at a time,
   eight rows, the last L ending at the row's end; shorter rows move by
   copy_short. Rows contiguous across move 2L × 2L at a time through Z
   (transpose), a block of fewer rows storing whole steps into d's
   padding (cpu.h); a block of fewer steps loads the 2L steps that end at
   its last, all within its rows, and stores its own. Rows of L to 2L
   steps transpose as their first L steps and their last L where they are
   SHORT_LEAST elements or more; others move element by element. */
INLINE void pack(int w, int64_t n0, int64_t n1, const void *vs, int64_t s0,
                 int64_t s1, void *vd, int64_t pitch) {
  const uint8_t *s = vs;
  uint8_t *d = vd;
  int64_t side = SIDE(w);
  if (s0 == 1 && n0 >= LANES(w)) {
    int64_t l = LANES(w), i_most = n0 / side * side;
    for (int64_t j = 0; j < n1; j += 4) {
      int rows = n1 - j < 4 ? (int)(n1 - j) : 4;
      for (int64_t i = 0; i < i_most; i += side) {
        for (int u = 0; u < rows; u++)
          MOVE2(NX_AMX_LDX, s + ((j + u) * s1 + i) * w, 2 * u, 64, 0);
        for (int u = 0; u < rows; u++)
          MOVE2(NX_AMX_STX, d + ((j + u) * pitch + i) * w, 2 * u, 64, 0);
      }
    }
    for (int64_t j = 0; j < n1; j += 8) {
      int rows = n1 - j < 8 ? (int)(n1 - j) : 8;
      for (int64_t i = i_most; i < n0; i += l) {
        int64_t at = i + l > n0 ? n0 - l : i;
        for (int u = 0; u < rows; u++)
          NX_AMX_LDX(s + ((j + u) * s1 + at) * w, u);
        for (int u = 0; u < rows; u++)
          NX_AMX_STX(d + ((j + u) * pitch + at) * w, u);
      }
    }
    return;
  }
  if (s0 == 1) {
    for (int64_t j = 0; j < n1; j++)
      copy_short(d + j * pitch * w, s + j * s1 * w, n0 * w);
    return;
  }
  if (n1 < side) {
    if (n1 >= LANES(w) && n0 * n1 >= SHORT_LEAST) {
      short_steps(w, n0, n1, s, s0, d, pitch);
      return;
    }
    for (int64_t j = 0; j < n1; j++)
      for (int64_t i = 0; i < n0; i++)
        memcpy(d + (j * pitch + i) * w, s + (i * s0 + j) * w, (size_t)w);
    return;
  }
  for (int64_t i = 0; i < n0; i += side)
    for (int64_t j = 0; j < n1; j += side) {
      int64_t rows = n0 - i < side ? n0 - i : side;
      int64_t back = j + side > n1 ? j + side - n1 : 0;
      const uint8_t *from = s + (i * s0 + j - back) * w;
      uint8_t *to = d + ((j - back) * pitch + i) * w;
      if (rows == side && back == 0)
        transpose(w, from, s0 * w, to, pitch * w, side, 0, side, 64);
      else transpose(w, from, s0 * w, to, pitch * w, rows, back, side, 64);
    }
}

static void pack_f32(int64_t n0, int64_t n1, const void *s, int64_t s0,
                     int64_t s1, void *d, int64_t pitch) {
  pack(4, n0, n1, s, s0, s1, d, pitch);
}

static void pack_f64(int64_t n0, int64_t n1, const void *s, int64_t s0,
                     int64_t s1, void *d, int64_t pitch) {
  pack(8, n0, n1, s, s0, s1, d, pitch);
}

static int sysctl_int(const char *name) {
  int v = 0;
  size_t n = sizeof v;
  return sysctlbyname(name, &v, &n, NULL, 0) == 0 ? v : 0;
}

static void enter(void) { NX_AMX_SET(); }
static void leave(void) { NX_AMX_CLR(); }

/* Whether the host has the matrix unit these kernels use: the M1's cores,
   hw.cpufamily CPUFAMILY_ARM_FIRESTORM_ICESTORM of <mach/machine.h>. M2
   and M3 carry the unit too and join when a machine here runs the suite on
   them; M4 and later have SME instead. */
int nx_cpu_has_amx(void) {
  return (uint32_t)sysctl_int("hw.cpufamily") == 0x1b588bb3u;
}

/* The rows of a block of a, and those up to which a product streams b
   past all of a (cpu.h's mc and few). */
#define MC 128

/* The table's kernels: the unit's, priced against base's. */
void nx_cpu_set_amx(nx_cpu_target *t) {
  /* The cores that share a unit: a cluster's, which share its L2. */
  int shared = sysctl_int("hw.perflevel0.cpusperl2");
  shared = shared > 0 ? shared : 1;
  t->gemm[NX_FLOAT32] = (nx_cpu_gemm){
      .kernel = {.f = kernel_f32,
                 .mr = SIDE(4),
                 .nr = SIDE(4),
                 .a = NX_CPU_A_PACKED,
                 .b = NX_CPU_B_HALVES,
                 .flops_per_byte = SPEED32,
                            .shared = shared},
      .mc = MC,
      .kc = 1024,
      .nc = 2048,
      .few = MC,
      .pack = pack_f32,
      .other = &nx_cpu_base.gemm[NX_FLOAT32],
      .enter = enter,
      .leave = leave,
      .start = START,
      .call = CALL32};
  /* float64 takes float32's blocks: KC 1024 beat 256 and 512 from 1024³
     to 4096³. */
  t->gemm[NX_FLOAT64] = (nx_cpu_gemm){
      .kernel = {.f = kernel_f64,
                 .mr = SIDE(8),
                 .nr = SIDE(8),
                 .a = NX_CPU_A_PACKED,
                 .b = NX_CPU_B_HALVES,
                 .flops_per_byte = SPEED64,
                            .shared = shared},
      .mc = MC,
      .kc = 1024,
      .nc = 2048,
      .few = MC,
      .pack = pack_f64,
      .other = &nx_cpu_base.gemm[NX_FLOAT64],
      .enter = enter,
      .leave = leave,
      .start = START,
      .call = CALL64};
}

#else

/* ISO C forbids an empty unit. */
typedef int nx_cpu_no_amx;

#endif
