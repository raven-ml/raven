/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Copies and casts.

   A copy moves bits, a block of planes at a time through nx_copy_box:
   rows of bytes by memcpy, a transposed source in square blocks (on
   x86-64 through a buffer where its rows lie 4 KiB apart), sub-byte rows
   as runs of whole bytes with compare-and-swap ends, other strides
   element by element. A cast is unstage ∘ stage, plane by plane:
   the stage brings the source's block to its carrier, in place where the
   source is already one in contiguous rows, and the unstage converts the
   carrier into the destination's dtype. A cast to the source's own dtype,
   and a bitcast, is a copy, NaN payloads kept. A copy's rows and a
   transposed copy's square blocks store past the caches where its result
   gains (streams). */

#include <string.h>

#include <caml/mlvalues.h>

#include "cpu.h"

/* Boxes */

/* Rows of a copy are read ahead: a row that starts apart from the one before,
   as a box's rows do in a wider array, is a stream the hardware prefetcher has
   not seen, and its copy would wait on memory. On the M1, 4 MiB in rows of
   1 KiB, 4 KiB apart, gather in 470 us without it and in 104 us reading two
   rows ahead, where one memcpy of the 4 MiB takes 90. Only a row's first 4 KiB
   are asked for: the prefetcher follows a longer row once it has started. A
   read ahead is a hint: past the buffer's end it loads nothing and faults
   nothing. */
#define READ_AHEAD_ROWS 2
#define READ_AHEAD_BYTES 4096
#define CACHE_LINE 64

/* Asks for the first bytes, at most [READ_AHEAD_BYTES], of the [n] at
   [base + off] in cache. The address is formed as an integer, since it may
   lie past the buffer. */
static inline __attribute__((always_inline)) void read_ahead(
    const uint8_t *base, int64_t off, int64_t n) {
  if (n > READ_AHEAD_BYTES) n = READ_AHEAD_BYTES;
  for (int64_t b = 0; b < n; b += CACHE_LINE)
    __builtin_prefetch((const void *)((uintptr_t)base + (uintptr_t)(off + b)));
}

/* Copies [n] elements of [w] bytes, the [k]th from [s + k·bs] to
   [d + k·bd]. Called with a constant [w], the copies are loads and stores. */
static inline __attribute__((always_inline)) void strided(
    uint8_t *d, int64_t bd, const uint8_t *s, int64_t bs, int64_t n,
    size_t w) {
  for (int64_t k = 0; k < n; k++, d += bd, s += bs) memcpy(d, s, w);
}

/* strided, its steps of 2 and 3 elements into adjacent ones, a window's or a
   pair's, as constants, whose loads the compiler makes vectors' shuffles. */
static inline __attribute__((always_inline)) void stepped(
    uint8_t *d, int64_t bd, const uint8_t *s, int64_t bs, int64_t n, size_t w) {
  int64_t e = (int64_t)w;
  if (bd == e && bs == 2 * e) strided(d, e, s, 2 * e, n, w);
  else if (bd == e && bs == 3 * e) strided(d, e, s, 3 * e, n, w);
  else strided(d, bd, s, bs, n, w);
}

/* Vectors [NAME] of [N] elements of [T], and NAME_at, the same at any
   address and of any type's memory, which loads and stores go through: gcc
   keeps in memory a variable of that type. */
#define VECTOR(NAME, T, N)                                                   \
  typedef T NAME __attribute__((vector_size((N) * sizeof(T))));              \
  typedef T NAME##_at                                                        \
      __attribute__((vector_size((N) * sizeof(T)), aligned(1), may_alias))
VECTOR(bytes4, uint8_t, 4);
VECTOR(halves4, uint16_t, 4);
VECTOR(words4, uint32_t, 4);
VECTOR(longs2, uint64_t, 2);
VECTOR(longs4, uint64_t, 4);

/* The first, or the last, two elements of each of two vectors [V] of 4,
   interleaved. */
#define ZIP_LOW(V, a, b) NX_SHUFFLE(V, a, b, 0, 4, 1, 5)
#define ZIP_HIGH(V, a, b) NX_SHUFFLE(V, a, b, 2, 6, 3, 7)

/* Loads into [x] the transpose of the 4x4 block whose column q is the
   vector [V] at [s + q·sc]: its rows. */
#define TRANSPOSE(V, x, s, sc)                                               \
  do {                                                                       \
    V y0 = *(const V##_at *)(s), y1 = *(const V##_at *)((s) + (sc));         \
    V y2 = *(const V##_at *)((s) + 2 * (sc));                                \
    V y3 = *(const V##_at *)((s) + 3 * (sc));                                \
    V a = ZIP_LOW(V, y0, y2), b = ZIP_LOW(V, y1, y3);                        \
    V c = ZIP_HIGH(V, y0, y2), e = ZIP_HIGH(V, y1, y3);                      \
    (x)[0] = ZIP_LOW(V, a, b), (x)[1] = ZIP_HIGH(V, a, b);                   \
    (x)[2] = ZIP_LOW(V, c, e), (x)[3] = ZIP_HIGH(V, c, e);                   \
  } while (0)

/* Copies the 4x4 block whose column q is the vector [V] at [s + q·sc]
   into the rows at [d + p·dr]. */
#define BLOCK(NAME, V)                                                       \
  static inline __attribute__((always_inline)) void NAME(                    \
      uint8_t *d, int64_t dr, const uint8_t *s, int64_t sc) {                \
    V x[4];                                                                  \
    TRANSPOSE(V, x, s, sc);                                                  \
    for (int p = 0; p < 4; p++) *(V##_at *)(d + p * dr) = x[p];              \
  }
BLOCK(block4x1, bytes4)
BLOCK(block4x2, halves4)
BLOCK(block4x4, words4)

/* nx_stream32 of [a] then [b] at [d], joined in a register: two stores of
   16 bytes do not forward to a load of 32. */
static inline __attribute__((always_inline)) void stream(uint8_t *d, longs2 a,
                                                         longs2 b) {
  longs4 x = {a[0], a[1], b[0], b[1]};
  nx_stream32(d, &x);
}

/* The 8x8 block of 4-byte elements whose column q is the 32 bytes at
   [s + q·sc] into the rows at [d + p·dr], in registers: each column read
   and each row written as two 16-byte vectors, four 4x4 transposes
   between, each row streamed where [nt]. 32 bytes of each line at a time
   beat the 16 of 4x4 blocks: a transposed 512x512 float32 copy on one
   thread takes 36.4 us against 59.2 in 4x4 blocks on the M1, where
   Accelerate's vDSP_mtrans takes 35.4, and 35.5 against 61.7 on kimchi,
   where OpenBLAS takes 41.2. Each row's two stores are adjacent: with the
   halves of four rows interleaved that copy takes 43.8 on kimchi, and no
   less on arm64. block4x4 takes the rows block8 leaves and short last
   axes. */
static inline __attribute__((always_inline)) void block8(
    uint8_t *d, int64_t dr, const uint8_t *s, int64_t sc, int nt) {
  for (int h = 0; h < 2; h++) {
    words4 t[2][4];
    for (int v = 0; v < 2; v++)
      TRANSPOSE(words4, t[v], s + 4 * v * sc + 16 * h, sc);
    for (int p = 0; p < 4; p++) {
      uint8_t *o = d + (4 * h + p) * dr;
      if (nt) {
        stream(o, (longs2)t[0][p], (longs2)t[1][p]);
        continue;
      }
      *(words4_at *)o = t[0][p];
      *(words4_at *)(o + 16) = t[1][p];
    }
  }
}

/* The 4x4 block of 8-byte elements whose column q is the 32 bytes at
   [s + q·sc] into the rows at [d + p·dr], in registers: each column read
   and each row written as two 16-byte vectors, the pairs of columns
   interleaved, each row streamed where [nt]. On an Arrow Lake E core,
   32-byte vectors take 1.3 times as long under gcc and 1.7 under clang,
   and plain stores a whole row at a time twice as long under clang where
   rows lie 4 KiB apart. */
static inline __attribute__((always_inline)) void block4x8(
    uint8_t *d, int64_t dr, const uint8_t *s, int64_t sc, int nt) {
  for (int h = 0; h < 2; h++) {
    longs2 r[2][2];
    for (int v = 0; v < 2; v++) {
      longs2 a = *(const longs2_at *)(s + 2 * v * sc + 16 * h);
      longs2 b = *(const longs2_at *)(s + (2 * v + 1) * sc + 16 * h);
      r[0][v] = NX_SHUFFLE(longs2, a, b, 0, 2);
      r[1][v] = NX_SHUFFLE(longs2, a, b, 1, 3);
      for (int p = 0; !nt && p < 2; p++)
        *(longs2_at *)(d + (2 * h + p) * dr + 16 * v) = r[p][v];
    }
    for (int p = 0; nt && p < 2; p++)
      stream(d + (2 * h + p) * dr, r[p][0], r[p][1]);
  }
}

/* Interleaves the [n] elements of [w] bytes at [a] and at [b] into [d]:
   a's i-th element at d's 2i-th, b's at the 2i+1-th, as a window two
   elements wide reads its rows. 4- and 8-byte elements zip in registers,
   four or two pairs at a time; the compiler makes vectors of the others'
   loop. */
static inline __attribute__((always_inline)) void zip2(uint8_t *d,
                                                       const uint8_t *a,
                                                       const uint8_t *b,
                                                       int64_t n, size_t w) {
  int64_t i = 0;
  if (w == 4)
    for (; i + 4 <= n; i += 4) {
      words4 x = *(const words4_at *)(a + 4 * i);
      words4 y = *(const words4_at *)(b + 4 * i);
      words4_at *o = (words4_at *)(d + 8 * i);
      o[0] = ZIP_LOW(words4, x, y), o[1] = ZIP_HIGH(words4, x, y);
    }
  if (w == 8)
    for (; i + 2 <= n; i += 2) {
      longs2 x = *(const longs2_at *)(a + 8 * i);
      longs2 y = *(const longs2_at *)(b + 8 * i);
      longs2_at *o = (longs2_at *)(d + 16 * i);
      o[0] = NX_SHUFFLE(longs2, x, y, 0, 2);
      o[1] = NX_SHUFFLE(longs2, x, y, 1, 3);
    }
  for (; i < n; i++) {
    memcpy(d + 2 * i * w, a + i * w, w);
    memcpy(d + (2 * i + 1) * w, b + i * w, w);
  }
}

/* [n] contiguous bytes from [s] to [d], their whole lines past the caches
   where [nt]: memcpy streams only past the C library's own bound, far
   above a block's bytes. */
static inline __attribute__((always_inline)) void run(uint8_t *d,
                                                      const uint8_t *s,
                                                      int64_t n, int nt) {
  int64_t i = nt ? (int64_t)(-(uintptr_t)d % CACHE_LINE) : n;
  if (i > n) i = n;
  memcpy(d, s, (size_t)i);
  for (; i + CACHE_LINE <= n; i += CACHE_LINE) {
    nx_stream32(d + i, s + i);
    nx_stream32(d + i + 32, s + i + 32);
  }
  memcpy(d + i, s + i, (size_t)(n - i));
}

/* A block of elements of [w] bytes, steps in bytes: rows of adjacent
   elements are memcpy, a source that steps one element across rows into
   adjacent elements moves in square blocks, 8x8 of 4-byte elements, then
   4x4 of theirs and of the others, two adjacent runs of the source into
   adjacent elements zip, other steps element by element. The rows of
   adjacent elements and the square blocks, block4x4's aside, of 4- and
   8-byte elements store past the caches where [nt]. */
static inline __attribute__((always_inline)) void bytes(
    uint8_t *d, int64_t dr, int64_t dc, const uint8_t *s, int64_t sr,
    int64_t sc, int64_t rows, int64_t cols, size_t w, int nt) {
  int64_t i = 0, sw = (int64_t)w, side = w == 4 ? 8 : 4;
  if (rows == 2 && dr == sw && dc == 2 * sw && sc == sw) {
    zip2(d, s, s + sr, cols, w);
    return;
  }
  if (cols == 2 && dc == sw && dr == 2 * sw && sr == sw) {
    zip2(d, s, s + sc, rows, w);
    return;
  }
  if (dc == sw && sr == sw) {
    for (; i + side <= rows; i += side) {
      int64_t j = 0;
      for (; j + side <= cols; j += side) {
        uint8_t *o = d + i * dr + j * sw;
        const uint8_t *a = s + i * sr + j * sc;
        if (w == 1) block4x1(o, dr, a, sc);
        else if (w == 2) block4x2(o, dr, a, sc);
        else if (w == 4) block8(o, dr, a, sc, nt);
        else if (w == 8) block4x8(o, dr, a, sc, nt);
        else
          for (int p = 0; p < 4; p++)
            strided(o + p * dr, sw, a + p * sr, sc, 4, w);
      }
      for (int p = 0; p < side; p++)
        strided(d + (i + p) * dr + j * sw, sw, s + (i + p) * sr + j * sc, sc,
                cols - j, w);
    }
    if (w == 4 && i + 4 <= rows) {
      int64_t j = 0;
      for (; j + 4 <= cols; j += 4)
        block4x4(d + i * dr + j * sw, dr, s + i * sr + j * sc, sc);
      for (int p = 0; p < 4; p++, i++)
        strided(d + i * dr + j * sw, sw, s + i * sr + j * sc, sc, cols - j, w);
    }
  }
  for (; i < rows; i++)
    if (dc == sw && sc == sw) {
      if (sr != cols * sw && i + READ_AHEAD_ROWS < rows)
        read_ahead(s, (i + READ_AHEAD_ROWS) * sr, cols * sw);
      run(d + i * dr, s + i * sr, cols * sw, nt);
    } else
      stepped(d + i * dr, dc, s + i * sr, sc, cols, w);
}

/* A plane of nx_copy_box, inlined into its planes loop; of nx_stream_box
   where [nt]. */
static inline __attribute__((always_inline)) void plane(
    uint8_t *dst, int64_t pd, int64_t dst_row, int64_t dst_col,
    const uint8_t *src, int64_t ps, int64_t src_row, int64_t src_col,
    int64_t rows, int64_t cols, int bits, int nt) {
  if (bits < 8) {
    for (int64_t i = 0; i < rows; i++) {
      int64_t d = pd + i * dst_row, s = ps + i * src_row;
      if (dst_col == 1) {
        nx_sub_copy_run(dst, d, src, s, src_col, cols, bits);
        continue;
      }
      for (int64_t j = 0; j < cols; j++, d += dst_col, s += src_col)
        nx_sub_store(dst, bits, d, nx_sub_load(src, bits, s));
    }
    return;
  }
  int64_t w = bits / 8;
  uint8_t *d = dst + pd * w;
  const uint8_t *s = src + ps * w;
  if (dst_col == 1 && src_col == 1 && dst_row == cols && src_row == cols) {
    run(d, s, rows * cols * w, nt);
    return;
  }
  int64_t dr = dst_row * w, dc = dst_col * w;
  int64_t sr = src_row * w, sc = src_col * w;
  /* A plane streams where its pieces of rows are whole lines. */
  nt = nt && ((uintptr_t)d | (uint64_t)dr | (uint64_t)(cols * w)) % 64 == 0;
  switch (w) {
    case 1: bytes(d, dr, dc, s, sr, sc, rows, cols, 1, 0); return;
    case 2: bytes(d, dr, dc, s, sr, sc, rows, cols, 2, 0); return;
    case 4: bytes(d, dr, dc, s, sr, sc, rows, cols, 4, nt); return;
    case 8: bytes(d, dr, dc, s, sr, sc, rows, cols, 8, nt); return;
    default: bytes(d, dr, dc, s, sr, sc, rows, cols, 16, 0); return;
  }
}

/* The planes loop below plane's dispatch, inlined into it, so a box of
   small planes chooses its case once. A destination that steps one element
   across rows, its source one along them, swaps the two axes on both sides:
   the same copy, as a transposed source, which the square blocks take. */
static inline __attribute__((always_inline)) void box(
    uint8_t *dst, const uint8_t *src, const nx_box *b, int bits, int nt) {
  int64_t pd = b->first[0], ps = b->first[1];
  int64_t dp = b->step[0][0], dr = b->step[0][1], dc = b->step[0][2];
  int64_t sp = b->step[1][0], sr = b->step[1][1], sc = b->step[1][2];
  int64_t rows = b->extent[1], cols = b->extent[2];
  if (dr == 1 && sc == 1 && !(dc == 1 && sr == 1)) {
    int64_t x = dr;
    dr = dc;
    dc = x;
    x = sr;
    sr = sc;
    sc = x;
    x = rows;
    rows = cols;
    cols = x;
  }
  /* One plane, the walk's common block, takes no loop. */
  if (b->extent[0] == 1) {
    plane(dst, pd, dr, dc, src, ps, sr, sc, rows, cols, bits, nt);
    return;
  }
  for (int64_t p = 0; p < b->extent[0]; p++, pd += dp, ps += sp)
    plane(dst, pd, dr, dc, src, ps, sr, sc, rows, cols, bits, nt);
}

void nx_copy_box(uint8_t *dst, const uint8_t *src, const nx_box *b,
                 int bits) {
  box(dst, src, b, bits, 0);
}

void nx_stream_box(uint8_t *dst, const uint8_t *src, const nx_box *b,
                   int bits) {
  box(dst, src, b, bits, NX_STREAMS);
  nx_stream_drain();
}

/* Elements of a copy's block: at 64 Ki a block's call costs next to
   nothing beside its memcpy, and a job still has units to share. */
#define COPY_MOST (64 * 1024)

/* The widest form of a cast from [s] to [d]: its source, its carrier or its
   destination. */
static int64_t cast_most(int s, int d) {
  int w = nx_cpu_width(s), c = nx_cpu_width(nx_cpu_carrier(s));
  int x = nx_cpu_width(d);
  if (c > w) w = c;
  if (x > w) w = x;
  return NX_CPU_SLOT / w;
}

/* The bytes of a piece of a row a plane casts through where the thread's
   kept scratch cannot be had. */
#define PIECE 1024

/* A plane staged into a slot of the carrier [c], then unstaged: the slot
   in the thread's kept scratch, which a thread's stack should not hold,
   else a piece of a row at a time through a small one. */
static void cast_slot(const nx_cpu_block *b, const nx_array *a, int c) {
  int64_t w = nx_cpu_width(c);
  uint8_t *slot = nx_cpu_take(NX_CPU_SLOT);
  if (slot != NULL) {
    nx_cpu_stage(&a[1], b, 1, slot, b->n0 * w);
    nx_cpu_unstage(&a[0], b, 0, slot, b->n0 * w, c);
    nx_cpu_give(slot);
    return;
  }
  _Alignas(64) uint8_t piece[PIECE];
  nx_cpu_block p = *b;
  p.n1 = 1;
  for (int64_t j = 0; j < b->n1; j++)
    for (int64_t i = 0; i < b->n0; i += PIECE / w) {
      p.n0 = b->n0 - i < PIECE / w ? b->n0 - i : PIECE / w;
      for (int k = 0; k < 2; k++)
        p.at[k] = b->at[k] + j * b->s1[k] + i * b->s0[k];
      nx_cpu_stage(&a[1], &p, 1, piece, p.n0 * w);
      nx_cpu_unstage(&a[0], &p, 0, piece, p.n0 * w, c);
    }
}

/* A plane of a cast. */
static void cast_plane(const nx_cpu_block *b, const nx_array *a) {
  int s = a[1].dtype, c = nx_cpu_carrier(s), w = nx_cpu_width(c);
  /* A source that is its carrier in rows of contiguous elements is read in
     place. */
  if (s == c && b->s0[1] == 1) {
    nx_cpu_unstage(&a[0], b, 0, a[1].base + b->at[1] * w, b->s1[1] * w, c);
    return;
  }
  /* A destination that is the carrier, in rows of contiguous elements, is
     staged into. */
  if (a[0].dtype == c && b->s0[0] == 1) {
    nx_cpu_stage(&a[1], b, 1, a[0].base + b->at[0] * w, b->s1[0] * w);
    return;
  }
  cast_slot(b, a, c);
}

/* A cast stages plane by plane: its slot holds one. */
static void cast_block(const nx_cpu_block *b, void *ctx) {
  if (b->n2 == 1) {
    cast_plane(b, ctx);
    return;
  }
  nx_cpu_block p = *b;
  p.n2 = 1;
  for (int64_t q = 0; q < b->n2; q++) {
    cast_plane(&p, ctx);
    for (int k = 0; k < 2; k++) p.at[k] += b->s2[k];
  }
}

/* A copy's operands, destination first, and the copy of its boxes:
   nx_copy_box, or nx_stream_box past the caches. */
typedef struct {
  const nx_array *a;
  void (*box)(uint8_t *, const uint8_t *, const nx_box *, int);
} copying;

#if defined(__x86_64__)
/* The bytes of a tile buffered on x86-64. There a load waits for an earlier
   store whose address has the same low 12 bits, and the rows of a tile
   whose input rows lie a multiple of 4 KiB apart all share theirs with the
   output's: such a tile is first copied row by row into a buffer, then
   transposed from it. A transposed 4096x4096 float32 copy on kimchi takes
   2.91 ms against 3.21; on the M1, which has no such wait, staging took it
   from 1.7 to 2.6 ms. */
#define TILE_BUFFER (32 * 1024)

/* A tile through the thread's kept scratch, which a thread's stack should
   not hold: 0, or 1 where the scratch cannot be had, the tile then
   copied as any other. */
static int via_buffer(const nx_cpu_block *b, const copying *c) {
  const nx_array *a = c->a;
  uint8_t *tile = nx_cpu_take(TILE_BUFFER);
  if (tile == NULL) return 1;
  nx_copy_box(tile, a[1].base,
              &(nx_box){{1, b->n0, b->n1},
                        {0, b->at[1]},
                        {{0, b->n1, 1}, {0, b->s0[1], 1}}},
              a[0].bits);
  c->box(a[0].base, tile,
         &(nx_box){{1, b->n1, b->n0},
                   {b->at[0], 0},
                   {{0, b->s1[0], 1}, {0, 1, b->n1}}},
         a[0].bits);
  nx_cpu_give(tile);
  return 0;
}
#endif

static void copy_block(const nx_cpu_block *b, void *ctx) {
  const copying *c = ctx;
  const nx_array *a = c->a;
#if defined(__x86_64__)
  int64_t w = a[0].bits / 8;
  if (b->n2 == 1 && b->s0[0] == 1 && b->s1[1] == 1 && a[0].bits >= 8 &&
      b->s0[1] * w % 4096 == 0 && b->n0 * b->n1 * w <= TILE_BUFFER &&
      via_buffer(b, c) == 0)
    return;
#endif
  c->box(a[0].base, a[1].base,
         &(nx_box){{b->n2, b->n1, b->n0},
                   {b->at[0], b->at[1]},
                   {{b->s2[0], b->s1[0], b->s0[0]},
                    {b->s2[1], b->s1[1], b->s0[1]}}},
         a[0].bits);
}

/* Whether a copy of [bytes] on [threads] threads streams its square blocks
   (nx_stream_box): where its result exceeds what a cache keeps for its
   reader. On x86-64, past a core's L2 on one thread and past the largest
   cache on several: on Arrow Lake a transposed 4096x4096 float32 copy took
   5.34 ms streamed against 8.67 on one core and 1.83 against 2.70 on six,
   a float64 2048x2048 one 2.83 against 3.32 and 0.79 against 0.90, while
   results of 4 to 8 MiB took 0.95 to 1.04 times as long streamed on six.
   On arm64, past half of a core's L2 on one thread and past four times
   the largest cache on several: macOS reports the M1 Max's 12 MiB cluster
   L2, not its 48 MiB system cache, and on eight of its cores float32
   results of 4 to 16 MiB took 1.05 to 1.15 times as long streamed, of 32
   MiB 0.97 to 1.01, of 62 MiB 0.72 to 0.88. A copy of [rows] of adjacent
   elements streams them past the caches of several threads alone, which
   could not keep its result for the next operation: on mochi a float32
   copy of 32 MiB took 53 GB/s streamed against 32 on one core, 150
   against 99 on six, one of 512 MiB 45 against 29 on one, as fast on six,
   while one of 16 MiB stays in the caches. */
static int streams(int64_t bytes, int threads, int rows) {
#if defined(__x86_64__)
  int64_t one = nx_cpu_l2, several = nx_cpu_llc;
#else
  int64_t one = nx_cpu_l2 / 2, several = 4 * nx_cpu_llc;
#endif
  return NX_STREAMS && bytes > (threads == 1 && !rows ? one : several);
}

/* Copies the loop [l] of the operands [a], destination first, [per] an
   element, as one box on the calling thread, and answers whether it did:
   where [l] has up to three axes and pays for no second thread even at a
   strided walk's cost. It starts in 10 ns where a walk, which copies the
   5 KiB loop twice, takes 150 (Core Ultra 5 235). As a walk does (walk.c,
   rule 1), it runs along the rows where they are longer than their few
   columns. */
static int copy_small(const nx_array *a, const nx_loop *l, double per) {
  if (l->rank > 3) return 0;
  nx_box b = {.extent = {1, 1, 1}, .first = {l->first[0], l->first[1]}};
  int swap = l->rank > 1 && a[0].bits >= 8 && l->extent[l->rank - 1] < 8 &&
             l->extent[l->rank - 2] >= 8;
  double n = 1;
  for (int i = 0; i < l->rank; i++) {
    int at = 3 - l->rank + i;
    if (swap && at > 0) at = 3 - at;
    b.extent[at] = l->extent[i];
    for (int k = 0; k < 2; k++) b.step[k][at] = l->step[k][i];
    n *= (double)l->extent[i];
  }
  if (n * per * NX_CPU_STRIDED_COST >= NX_CPU_RELEASE_BYTES) return 0;
  nx_copy_box(a[0].base, a[1].base, &b, a[0].bits);
  return 1;
}

/* Copies the loop [l] of the operands [a], destination first, [per] an
   element, on the threads its walk takes, its rows of adjacent elements
   where both step one along its last axis. */
static void copy_walk(nx_array *a, const nx_loop *l, double per) {
  if (copy_small(a, l, per)) return;
  int64_t n = 1;
  for (int i = 0; i < l->rank; i++) n *= l->extent[i];
  int64_t bytes = n * a[0].bits / 8;
  int threads = nx_cpu_walk_threads(2, a, l, per);
  int rows = l->step[0][l->rank - 1] == 1 && l->step[1][l->rank - 1] == 1;
  copying c = {a, streams(bytes, threads, rows) ? nx_stream_box
                                                : nx_copy_box};
  nx_cpu_walk(2, a, l, COPY_MOST, per, copy_block, &c);
}

/* Casts the loop [l] of the operands [a], destination first, [per] an
   element. */
static void cast_walk(nx_array *a, const nx_loop *l, double per) {
  nx_cpu_walk(2, a, l, cast_most(a[1].dtype, a[0].dtype), per, cast_block,
              a);
}

void nx_cpu_copy_loop(uint8_t *dst, const uint8_t *src, int bits,
                      const nx_loop *l, double per) {
  /* The walk and the block copy read the operands' bases and widths. */
  nx_array pair[2] = {{.base = dst, .bits = bits},
                      {.base = (uint8_t *)src, .bits = bits}};
  copy_walk(pair, l, per);
}

void nx_cpu_cast_loop(const nx_array *dst, const nx_array *src,
                      const nx_loop *l, double per) {
  nx_array pair[2] = {*dst, *src};
  if (dst->dtype == src->dtype)
    copy_walk(pair, l, per);
  else
    nx_cpu_walk(2, pair, l, cast_most(src->dtype, dst->dtype), per,
                cast_block, pair);
}

/* Reads [vd], written, and [vs] of the dtypes [d] and [s] through the door,
   and walks them with [walk], whose element is [kind]'s (nx_kernel.h's
   code): a cast's from [s] to [d], a copy's or a bitcast's at [s], of
   [d]'s width, which it computes in. */
static value walk_operands(value vd, value vs, int d, int s, int kind,
                           void (*walk)(nx_array *, const nx_loop *,
                                        double)) {
  nx_operand in[2] = {{vd, d, 1}, {vs, s, 0}};
  nx_array a[2];
  nx_loop l;
  int e = nx_read(2, in, a);
  if (e) return Val_int(e);
  if (!(e = nx_coalesce(2, a, &l))) {
    double per = kind == NX_OP1_CAST ? nx_cpu_cast_cost(s, d)
                                     : nx_cpu_kind_cost(1, kind, s, s);
    int released = nx_cpu_release(nx_cpu_loop_cost(2, a, &l, per), 2, a);
    walk(a, &l, per);
    nx_cpu_reacquire(released);
  }
  nx_done(2, a);
  return Val_int(e);
}

value nx_cpu_copy(value vd, value vs) {
  int d = nx_array_dtype(vd);
  return walk_operands(vd, vs, d, d, NX_OP1_COPY, copy_walk);
}

/* A bitcast copies the bits of a dtype of the destination's width. */
value nx_cpu_bitcast(value vd, value vs) {
  int d = nx_array_dtype(vd), s = nx_array_dtype(vs);
  if (nx_dtype_row_of(d).bits != nx_dtype_row_of(s).bits)
    return Val_int(NX_DTYPE);
  return walk_operands(vd, vs, d, s, NX_OP1_BITCAST, copy_walk);
}

value nx_cpu_cast(value vd, value vs) {
  int d = nx_array_dtype(vd), s = nx_array_dtype(vs);
  if (d == s) return nx_cpu_copy(vd, vs);
  return walk_operands(vd, vs, d, s, NX_OP1_CAST, cast_walk);
}
