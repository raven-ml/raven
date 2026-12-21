/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Sorts.

   Each slice along the axis sorts on its own, slices on the job's threads.
   A slice's elements become keys, unsigned integers in the order of
   prog.mli's Domains section: a float's bits with every bit flipped where the
   sign is set and the sign flipped elsewhere, so -0 sits below +0; every
   NaN the greatest key, so NaNs are equal and last; a narrow float its
   float32 carrier's key, float4's its code ranked as a float's bits; a
   signed integer its bits with the sign flipped; a complex number its real
   part's key, then its imaginary part's. A sub-byte slice's codes are read
   one per byte first. A descending sort complements the keys, so that
   sorting them ascending, stably, gives the reversed order with equal
   elements in increasing position.

   Keys sort with their positions, stably: into k slots where a sort keeps
   k of many; by insertion below SMALL elements; otherwise by LSD
   radix of 8-bit digits of each key less the slice's least, over the
   digits their span takes, skipping a digit every key shares, from one
   pass that counts every digit; a long slice's keys split by their top
   bits until each bucket sorts so in the cache, none past the k-th least
   moving (Long slices). Keys that span at most 4 bytes travel above their
   positions in one word: integers of a narrow range sort as 32-bit keys
   whatever their width. A complex128's
   two keys sort by the imaginary part's, then stably by the real part's.
   Values then move once, by position, their bits unchanged. */

#include <stdlib.h>
#include <string.h>

#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "cpu.h"

/* Slices of fewer elements sort by insertion. */
#define SMALL 64

/* A sort that keeps at most KEEP elements, of a slice at least SPARE
   times longer, keeps them in slots. */
#define KEEP 64
#define SPARE 8

/* The elements whose keys a sort into slots, or a long slice's pass,
   makes at once. */
#define BLOCK 256

/* A long slice's buckets of at most this many items sort in the cache: an
   item's key and position, 16 bytes, through two buffers, 1 MiB a bucket,
   within the 3 MiB L2 of fudge's performance cores, where it was
   measured. */
#define BUCKET (32 * 1024)

/* A single slice at least this long sorts by its keys' top bits first
   (Long slices). */
#define LONG (64 * 1024)

/* A split of a long slice's items counts them in bins of the top bits of
   their keys' span: as many bits as leave a bin of at most BIN items
   where the keys spread evenly, at most BIN_BITS. */
#define BIN (BUCKET / 32)
#define BIN_BITS 11
#define BINS (1 << BIN_BITS)

/* A slice's scratch: two arrays of keys and two of positions. */
#define SCRATCH 4

/* What a sort takes, in copies of its elements' and positions' bytes
   (cpu.h, Calls and jobs, streaming; mochi, 2026-12-19): slices of 4096
   float64, float32, int32 and int64 and of 64 float32, 11 to 40; complex
   slices, whose two keys sort apart, of 64 complex128 and 4096 complex64,
   38 and 40. */
#define CALL_COST 23
#define COMPLEX_CALL_COST 39

typedef struct {
  const nx_array *a; /* the values, the positions, the operand */
  int dt, bits, w, kb; /* the dtype, its bits, its bytes and its keys' */
  int descending;
  int64_t n, keep;   /* a slice's elements, and those it keeps */
  int64_t sx, sv, sp; /* steps along the axis */
  nx_loop l;          /* the slices: operands values, positions, x */
  uint64_t *scratch;  /* per worker: SCRATCH arrays of n words */
} sorter;

/* Keys */

static inline uint64_t rank32(uint32_t b) {
  return b & 0x80000000u ? (uint32_t)~b : b | 0x80000000u;
}

static inline uint64_t rank64(uint64_t b) {
  return b & 0x8000000000000000ull ? ~b : b | 0x8000000000000000ull;
}

static inline uint64_t key32(float f) {
  return nx_float_nan(f) ? 0xFFFFFFFFull : rank32(nx_float_bits(f));
}

static inline uint64_t key64(double f) {
  return f != f ? ~0ull : rank64(nx_double_bits(f));
}

/* A 4-bit float's code ranked as rank32 ranks a float32's bits. */
static inline uint64_t rank4(uint8_t b) {
  return b & 8 ? ~b & 15u : b | 8u;
}

/* The key of the element of dtype [dt] at [p], a sub-byte one's code in
   the low bits of the byte at [p], int4's sign-extended or not; a
   complex128's is its imaginary part's, real_key gives the other. */
static inline uint64_t key_of(int dt, const uint8_t *p) {
  switch (dt) {
    case NX_FLOAT32: return key32(*(const float *)p);
    case NX_FLOAT64: return key64(*(const double *)p);
    case NX_FLOAT16:
    case NX_BFLOAT16: return key32(nx_bits_to_float(dt, *(const uint16_t *)p));
    case NX_FLOAT8_E4M3FN:
    case NX_FLOAT8_E5M2: return key32(nx_bits_to_float(dt, *p));
    case NX_INT64: return *(const uint64_t *)p ^ 0x8000000000000000ull;
    case NX_INT32: return *(const uint32_t *)p ^ 0x80000000u;
    case NX_INT16: return (uint16_t)(*(const uint16_t *)p ^ 0x8000u);
    case NX_INT8: return (uint8_t)(*p ^ 0x80u);
    case NX_INT4: return (*p ^ 8u) & 15u;
    case NX_FLOAT4_E2M1FN: return rank4(*p);
    case NX_UINT64: return *(const uint64_t *)p;
    case NX_UINT32: return *(const uint32_t *)p;
    case NX_UINT16: return *(const uint16_t *)p;
    case NX_COMPLEX64: {
      const float *c = (const float *)p;
      if (nx_float_nan(c[0]) || nx_float_nan(c[1])) return ~0ull;
      return key32(c[0]) << 32 | key32(c[1]);
    }
    case NX_COMPLEX128: {
      const double *c = (const double *)p;
      return c[0] != c[0] || c[1] != c[1] ? ~0ull : key64(c[1]);
    }
    case NX_BOOL: return *p != 0; /* a boolean is true where not zero */
    default: return *p; /* uint8, uint4 and bit */
  }
}

/* Stores at [v] the element of dtype [dt] whose key is [k], where the
   key is the element's bits reordered: a float32's or float64's but a
   NaN's, which keeps no payload, or an integer's. Answers whether it
   stored it. */
static inline int unkey(int dt, uint64_t k, uint8_t *v) {
  uint64_t b;
  switch (dt) {
    case NX_FLOAT64:
      if (k == ~0ull) return 0;
      b = k >> 63 ? k ^ 0x8000000000000000ull : ~k;
      memcpy(v, &b, 8);
      return 1;
    case NX_FLOAT32: {
      if (k == 0xFFFFFFFFull) return 0;
      uint32_t c = (uint32_t)(k >> 31 ? k ^ 0x80000000u : ~k);
      memcpy(v, &c, 4);
      return 1;
    }
    case NX_INT64: b = k ^ 0x8000000000000000ull; break;
    case NX_INT32: b = k ^ 0x80000000u; break;
    case NX_INT16: b = k ^ 0x8000u; break;
    case NX_INT8: b = k ^ 0x80u; break;
    case NX_UINT64:
    case NX_UINT32:
    case NX_UINT16:
    case NX_UINT8: b = k; break;
    default: return 0;
  }
  memcpy(v, &b, (size_t)nx_cpu_width(dt));
  return 1;
}

/* A complex128's real part's key, which orders it before its imaginary
   part's. */
static uint64_t real_key(const double *c) {
  return c[0] != c[0] || c[1] != c[1] ? ~0ull : key64(c[0]);
}

/* The bytes of [dt]'s keys. */
static int key_bytes(int dt) {
  switch (dt) {
    case NX_FLOAT16:
    case NX_BFLOAT16:
    case NX_FLOAT8_E4M3FN:
    case NX_FLOAT8_E5M2: return 4;
    case NX_COMPLEX64:
    case NX_COMPLEX128: return 8;
    default: return nx_cpu_width(dt);
  }
}

/* Orders */

/* Sorts the [n] keys [k] of [kb] bytes with their positions [p] by
   nx_cpu_radix through the buffers [k2] and [p2]; the result lands back
   in [k] and [p]. */
static void radix(uint64_t *k, int64_t *p, uint64_t *k2, int64_t *p2,
                  int64_t n, int kb) {
  if (!nx_cpu_radix(k, p, k2, p2, n, kb, 0)) return;
  memcpy(k, k2, (size_t)n * sizeof *k);
  memcpy(p, p2, (size_t)n * sizeof *p);
}

/* Sorts the [n] items [t], each a key of [kb] bytes, at most 4, above its
   position in the low 32 bits, by LSD radix over the key's digits through
   [t2]: half the bytes a pass moves of radix's. Answers whether the
   sorted items ended in t2. */
static int radix_packed(uint64_t *t, uint64_t *t2, int64_t n, int kb) {
  int64_t count[4][256];
  memset(count, 0, (size_t)kb * sizeof count[0]);
  for (int64_t i = 0; i < n; i++)
    for (int d = 0; d < kb; d++) count[d][(t[i] >> (32 + 8 * d)) & 255]++;
  uint64_t *ts = t, *td = t2;
  for (int d = 0; d < kb; d++) {
    int64_t *c = count[d], at = 0;
    int shift = 32 + 8 * d;
    if (c[(ts[0] >> shift) & 255] == n) continue;
    for (int b = 0; b < 256; b++) {
      int64_t x = c[b];
      c[b] = at;
      at += x;
    }
    for (int64_t i = 0; i < n; i++) td[c[(ts[i] >> shift) & 255]++] = ts[i];
    uint64_t *tt = ts;
    ts = td;
    td = tt;
  }
  return ts != t;
}

/* Slices */

/* Makes the keys of the [n] elements at [x], [step] bytes apart, into [k],
   xored with [flip], and their least and greatest into [span]. The common
   dtypes have loops of their own, where key_of's switch folds away and the
   loop vectorises; keys of at most 4 bytes find their span in 32 bits,
   which x86's base vectors compare and 64 bits they do not. Through
   key_of's switch, fudge's sort-f32-rows-512x512 ran 7% slower. */
static __attribute__((flatten)) void make_keys(const sorter *s,
                                               const uint8_t *x, int64_t n,
                                               int64_t step, uint64_t flip,
                                               uint64_t *k,
                                               uint64_t span[2]) {
#define KEYS(U, dt)                                                          \
  do {                                                                       \
    U least = (U)~0ull, most = 0;                                            \
    for (int64_t i = 0; i < n; i++) {                                        \
      U y = (U)(key_of(dt, x + i * step) ^ flip);                            \
      k[i] = y;                                                              \
      least = y < least ? y : least;                                         \
      most = y > most ? y : most;                                            \
    }                                                                        \
    span[0] = least;                                                         \
    span[1] = most;                                                          \
  } while (0)
  switch (s->dt) {
    case NX_FLOAT32: KEYS(uint32_t, NX_FLOAT32); break;
    case NX_INT32: KEYS(uint32_t, NX_INT32); break;
    case NX_FLOAT64: KEYS(uint64_t, NX_FLOAT64); break;
    case NX_INT64: KEYS(uint64_t, NX_INT64); break;
    default:
      if (s->kb <= 4) KEYS(uint32_t, s->dt);
      else KEYS(uint64_t, s->dt);
  }
#undef KEYS
}

/* Whether a sort keeps few enough elements to keep them in slots. */
static int few(const sorter *s) {
  return s->keep <= KEEP && s->keep * SPARE <= s->n && s->dt != NX_COMPLEX128;
}

/* Keeps in [k] and [p] the least keys of the slice at [x], as many as [s]
   keeps, in order, the earlier position first among equal ones. A block
   with no key below the last kept is passed over whole. */
static void slots(const sorter *s, const uint8_t *x, int64_t step,
                  uint64_t flip, uint64_t *k, int64_t *p) {
  int64_t n = s->n, keep = s->keep, used = 0;
  uint64_t in[BLOCK], span[2];
  for (int64_t i0 = 0; i0 < n; i0 += BLOCK) {
    int64_t m = n - i0 < BLOCK ? n - i0 : BLOCK;
    make_keys(s, x + i0 * step, m, step, flip, in, span);
    if (used == keep && span[0] >= k[keep - 1]) continue;
    for (int64_t i = 0; i < m; i++) {
      uint64_t y = in[i];
      if (used == keep && y >= k[keep - 1]) continue;
      int64_t j = used < keep ? used++ : keep - 1;
      for (; j > 0 && k[j - 1] > y; j--) {
        k[j] = k[j - 1];
        p[j] = p[j - 1];
      }
      k[j] = y;
      p[j] = i0 + i;
    }
  }
}

/* Sorts the slice's keys [k], whose least and greatest are [span], by radix
   over their span, stably, through [k2] and [p2]: less the least, above
   their positions where they span at most 4 bytes. The kept positions land
   in [p]. */
static void by_span(const sorter *s, const uint64_t span[2], uint64_t *k,
                    int64_t *p, uint64_t *k2, int64_t *p2) {
  int64_t n = s->n, keep = s->keep;
  uint64_t least = span[0];
  int kb = nx_cpu_span_bytes(span[1] - least);
  if (kb > 4 || n > UINT32_MAX) {
    for (int64_t i = 0; i < n; i++) {
      k[i] -= least;
      p[i] = i;
    }
    radix(k, p, k2, p2, n, kb);
    return;
  }
  for (int64_t i = 0; i < n; i++) k[i] = (k[i] - least) << 32 | (uint64_t)i;
  if (radix_packed(k, k2, n, kb)) k = k2;
  for (int64_t i = 0; i < keep; i++) p[i] = (int64_t)(k[i] & 0xFFFFFFFFu);
}

static void sort_slice(const sorter *s, int64_t pv, int64_t pp, int64_t px,
                       uint64_t *scratch) {
  int64_t n = s->n;
  uint64_t *k = scratch, *k2 = scratch + n;
  int64_t *p = (int64_t *)(scratch + 2 * n), *p2 = (int64_t *)(scratch + 3 * n);
  const uint8_t *x = s->a[2].base + px * s->w;
  int64_t step = s->sx * s->w;
  /* A sub-byte slice's codes, a byte each, wait in k2 for their keys. */
  if (s->bits < 8) {
    uint8_t *c = (uint8_t *)k2;
    if (s->sx == 1) nx_sub_unpack_run(s->a[2].base, s->dt, px, c, n);
    else
      for (int64_t i = 0; i < n; i++)
        c[i] = (uint8_t)nx_sub_load(s->a[2].base, s->bits, px + i * s->sx);
    x = c;
    step = 1;
  }
  uint64_t mask = s->kb == 8 ? ~0ull : (1ull << (8 * s->kb)) - 1;
  uint64_t flip = s->descending ? mask : 0, span[2];
  int64_t keep = s->keep;
  if (few(s)) slots(s, x, step, flip, k, p);
  else {
    make_keys(s, x, n, step, flip, k, span);
    if (s->dt != NX_COMPLEX128 && n >= SMALL) by_span(s, span, k, p, k2, p2);
    else {
      for (int64_t i = 0; i < n; i++) p[i] = i;
      if (s->dt == NX_COMPLEX128) {
        /* The imaginary parts' order, then the real parts' over it. */
        radix(k, p, k2, p2, n, 8);
        for (int64_t i = 0; i < n; i++)
          k[i] = real_key((const double *)(x + p[i] * s->sx * s->w)) ^ flip;
        radix(k, p, k2, p2, n, 8);
      } else nx_cpu_insertion(k, p, n);
    }
  }
  int64_t *pos = (int64_t *)s->a[1].base + pp;
  for (int64_t i = 0; i < keep; i++) pos[i * s->sp] = p[i];
  int64_t sv = s->sv, sx = s->sx;
  if (s->bits < 8) {
    for (int64_t i = 0; i < keep; i++)
      nx_sub_store(s->a[0].base, s->bits, pv + i * sv,
                   nx_sub_load(s->a[2].base, s->bits, px + p[i] * sx));
    return;
  }
  uint8_t *v = s->a[0].base + pv * s->w;
  switch (s->w) {
#define MOVE(T)                                                              \
  for (int64_t i = 0; i < keep; i++)                                         \
    ((T *)v)[i * sv] = ((const T *)x)[p[i] * sx];                            \
  break
    case 1: MOVE(uint8_t);
    case 2: MOVE(uint16_t);
    case 4: MOVE(uint32_t);
    case 8: MOVE(nx_cpu_w8);
#undef MOVE
    default:
      for (int64_t i = 0; i < keep; i++)
        memcpy(v + i * sv * s->w, x + p[i] * sx * s->w, (size_t)s->w);
  }
}

static void sort_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  const sorter *s = ctx;
  const nx_loop *l = &s->l;
  uint64_t *scratch = s->scratch + (int64_t)worker * SCRATCH * s->n;
  for (int64_t u = lo; u < hi; u++) {
    int64_t v = u, pv = l->first[0], pp = l->first[1], px = l->first[2];
    for (int i = l->rank - 1; i >= 0; i--) {
      int64_t x = v % l->extent[i];
      v /= l->extent[i];
      pv += x * l->step[0][i];
      pp += x * l->step[1][i];
      px += x * l->step[2][i];
    }
    sort_slice(s, pv, pp, px, scratch);
  }
}

/* Long slices

   A long slice sorts by radix, most significant digit first, on the job's
   threads in blocks of its items. Each block finds the span of its
   elements' keys, made in the cache BLOCK at a time (make_keys). A split
   of a run of items counts, in every block, the bin of each key less the
   slice's least: its top w bits below those the run's keys share. It
   groups adjacent bins into at most 256 buckets of at most BUCKET items,
   unless one bin holds more, makes the counts each block's offsets,
   bucket by bucket and block by block, and every block moves its items, a
   key and its element's position, to their bucket; blocks keep their
   items' order, so the split stays stable. The first split counts and
   moves the elements, their keys made again; a later one the items it
   moved. A bucket of at most BUCKET items is a leaf. A larger one splits
   again on the job's threads, through the part of the run its items
   left, or after the first split an array of its own. All the leaves
   sort in one job after the splits, each on a thread by LSD radix of
   8-bit digits in the cache, through the part of the run its items left,
   or after the first split the thread's kept scratch (nx_cpu_take), and
   write their part of the result.

   A split takes w bits such that a bin holds at most BIN items where the
   keys spread evenly, at most BIN_BITS: bins finer than buckets let
   buckets follow keys that bunch, as floats' do by their exponents. A
   split's count also finds the bits where its keys differ: a run whose
   keys share the bits counted counts again below them, and a run of
   equal keys stands sorted, in leaves of BUCKET items that spread over
   the threads. Every split takes bits off its keys' span, which bounds
   the depth by their bits. A slice of equal keys is written in order.

   A sort that keeps k elements moves no bin past the one that holds the
   k-th least key, which takes a bucket of its own; the sort recurses into
   it with the same rule. Where it runs past k in a split of the
   elements, it moves to an array of its own, or, of more than BUCKET
   items whose keys differ, not at all: the elements in its bin count
   again, finer, as a run of their own. Of equal keys, only its items up
   to the k-th move.

   The items lie in the result: keys spanning at most 4 bytes packed above
   their positions in the positions' destination, wider ones in the
   values' beside their positions, where these lie in order on words; else
   in arrays of their own. A leaf's items in the result lie at their own
   place in it, written there in place. */

typedef struct {
  uint64_t *k, *k2;
  int64_t *q, *q2;
  int64_t m, at;
  int b;
} leaf;

typedef struct {
  const sorter *s;
  const uint8_t *x;      /* the slice's first element */
  int64_t blocks;        /* a split's blocks */
  double pass;           /* a pass over an item's share of the cost */
  int wide, failed;      /* keys beside positions; memory ran out */
  uint64_t least, flip;  /* subtracted from, and xored into, each key */
  uint64_t (*span)[2];   /* each block's least and greatest key of a run */
  int64_t (*count)[BINS]; /* each block's count of each bin */
  int64_t (*at)[256];    /* each block's offset in each bucket */
  leaf *leaf;            /* the buckets that sort on one thread */
  int64_t leaves, room;
  uint64_t *own[67];     /* the arrays to free: the items', a split's */
  int owned;             /* scratch at each depth, the last bucket's */
  /* A split: */
  uint64_t *sk;          /* its run's items, NULL for the elements */
  int64_t *sq;           /* their positions beside wide keys, else NULL */
  int64_t m;             /* its items */
  int shift, w, last;    /* its bins, w bits from shift; its last bucket */
  int bin;               /* the first bin of its last bucket */
  uint64_t top, prefix;  /* the elements' run: keys whose bits top are
                            prefix */
  int64_t cap;           /* the most items of a bucket it moves */
  uint16_t of[BINS];     /* each bin's bucket, past the last for none */
  int bits[256];         /* the low bits where each bucket's keys differ */
  int64_t start[257];    /* each bucket's first item in the run */
  uint64_t *dk[256];     /* each bucket's items */
  int64_t *dq[256];      /* and their positions beside wide keys */
} spread;

static void block_range(const spread *p, int64_t b, int64_t *lo, int64_t *hi) {
  *lo = p->m * b / p->blocks;
  *hi = p->m * (b + 1) / p->blocks;
}

/* The bits of the bins of a split of [m] items whose keys differ in their
   [b] low bits. */
static int width(int64_t m, int b) {
  int w = 1;
  while (w < BIN_BITS && m >> w > BIN) w++;
  return w < b ? w : b;
}

/* The low bits of [x] up to its highest set one: where keys differ, of
   their least xor their greatest. */
static int differ(uint64_t x) { return x == 0 ? 0 : 64 - __builtin_clzll(x); }

/* The key of the item [t], whose position lies beside it in [q], else
   packed below it. */
static inline uint64_t key_at(const int64_t *q, uint64_t t) {
  return q != NULL ? t : t >> 32;
}

/* The passes' loops keep the spread's fields in locals: under
   -fno-strict-aliasing a store through a count would reload them. */

static void count_blocks(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  spread *p = ctx;
  const sorter *s = p->s;
  int64_t step = s->sx * s->w;
  int shift = p->shift, off = p->sq != NULL ? 0 : 32;
  uint64_t mask = (1ull << p->w) - 1, least0 = p->least, top = p->top,
           prefix = p->prefix;
  for (int64_t b = lo; b < hi; b++) {
    int64_t i0, i1, *c = p->count[b];
    uint64_t least = ~0ull, most = 0;
    block_range(p, b, &i0, &i1);
    memset(c, 0, (size_t)(mask + 1) * sizeof *c);
    if (p->sk == NULL)
      for (int64_t i = i0; i < i1; i += BLOCK) {
        uint64_t k[BLOCK], span[2];
        int64_t m = i1 - i < BLOCK ? i1 - i : BLOCK;
        make_keys(s, p->x + i * step, m, step, p->flip, k, span);
        /* The first count, of no bits over every element, finds the
           slice's span alone. */
        if ((mask | top) == 0) {
          c[0] += m;
          least = span[0] < least ? span[0] : least;
          most = span[1] > most ? span[1] : most;
          continue;
        }
        for (int64_t j = 0; j < m; j++) {
          /* An element out of the run counts 0, at random in a split
             of a bucket of the elements, so without a branch. */
          uint64_t y = k[j] - least0, in = (y & top) == prefix;
          uint64_t ly = y | (in - 1), my = y & -in;
          c[(y >> shift) & mask] += (int64_t)in;
          least = ly < least ? ly : least;
          most = my > most ? my : most;
        }
      }
    else
      for (int64_t i = i0; i < i1; i++) {
        uint64_t y = p->sk[i] >> off;
        c[(y >> shift) & mask]++;
        least = y < least ? y : least;
        most = y > most ? y : most;
      }
    p->span[b][0] = least;
    p->span[b][1] = most;
  }
}

static void move_blocks(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  spread *p = ctx;
  const sorter *s = p->s;
  int64_t step = s->sx * s->w, cap = p->cap;
  int shift = p->shift, last = p->last, wide = p->wide;
  uint64_t mask = (1ull << p->w) - 1, least = p->least, top = p->top,
           prefix = p->prefix;
  const uint16_t *of = p->of;
  uint64_t *const *dk = p->dk;
  int64_t *const *dq = p->dq;
  for (int64_t b = lo; b < hi; b++) {
    int64_t i0, i1, *at = p->at[b];
    block_range(p, b, &i0, &i1);
    if (p->sk != NULL) {
      const uint64_t *sk = p->sk;
      const int64_t *sq = p->sq;
      int sh = (sq != NULL ? 0 : 32) + shift;
      for (int64_t i = i0; i < i1; i++) {
        uint64_t t = sk[i];
        int d = of[(t >> sh) & mask];
        if (d > last) continue;
        int64_t j = at[d]++;
        dk[d][j] = t;
        if (sq != NULL) dq[d][j] = sq[i];
      }
    }
    /* A capped split, of equal keys in one bucket, moves nothing from a
       block that begins past the cap. */
    else if (at[0] < cap)
      for (int64_t i = i0; i < i1; i += BLOCK) {
        uint64_t k[BLOCK], span[2];
        int64_t m = i1 - i < BLOCK ? i1 - i : BLOCK;
        make_keys(s, p->x + i * step, m, step, p->flip, k, span);
        for (int64_t j = 0; j < m; j++) {
          uint64_t y = k[j] - least;
          if ((y & top) != prefix) continue;
          int d = of[(y >> shift) & mask];
          if (d > last || at[d] >= cap) continue;
          int64_t e = at[d]++;
          if (wide) {
            dk[d][e] = y;
            dq[d][e] = i + j;
          } else dk[d][e] = y << 32 | (uint64_t)(i + j);
        }
      }
  }
}

/* Writes the positions and values of the result from its [at]-th on,
   of the [n] sorted items [k], with their positions [q] beside wide keys,
   else NULL: a value from its key where unkey can, else from its
   position. An item may lie in the result's destinations, at its own
   index. Gathering the values cost 0.85 ms of a million float64s' 4.5,
   their keys 0.15. */
static void emit(const spread *p, const uint64_t *k, const int64_t *q,
                 int64_t at, int64_t n) {
  const sorter *s = p->s;
  int64_t *pos = (int64_t *)s->a[1].base + s->l.first[1] + at * s->sp;
  uint8_t *v = s->a[0].base + (s->l.first[0] + at * s->sv) * s->w;
  for (int64_t i = 0; i < n; i++) {
    uint64_t t = k[i];
    int64_t j = q != NULL ? q[i] : (int64_t)(t & 0xFFFFFFFFu);
    uint8_t *vi = v + i * s->sv * s->w;
    pos[i * s->sp] = j;
    if (!unkey(s->dt, (key_at(q, t) + p->least) ^ p->flip, vi))
      memcpy(vi, p->x + j * s->sx * s->w, (size_t)s->w);
  }
}

/* Sorts each leaf on its thread through its scratch, or the thread's, and
   writes its part of the result. */
static void leaf_blocks(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  spread *p = ctx;
  for (int64_t g = lo; g < hi; g++) {
    const leaf *l = &p->leaf[g];
    uint64_t *k2 = l->k2;
    int64_t *q2 = l->q2;
    if (k2 == NULL) {
      k2 = nx_cpu_take(l->m * (p->wide ? 16 : 8));
      if (k2 == NULL) {
        __atomic_store_n(&p->failed, 1, __ATOMIC_RELAXED);
        continue;
      }
      q2 = p->wide ? (int64_t *)(k2 + l->m) : NULL;
    }
    int64_t n = p->s->keep - l->at < l->m ? p->s->keep - l->at : l->m;
    int kb = (l->b + 7) / 8;
    int there = l->m > 1 && kb > 0 &&
                (l->q == NULL ? radix_packed(l->k, k2, l->m, kb)
                              : nx_cpu_radix(l->k, l->q, k2, q2, l->m, kb, 0));
    if (there) emit(p, k2, q2, l->at, n);
    else emit(p, l->k, l->q, l->at, n);
    if (l->k2 == NULL) nx_cpu_give(k2);
  }
}

/* Groups the bins of [p]'s split of [m] items into its buckets, each of
   adjacent bins up to the one that holds its [need]-th least item, which
   takes a bucket of its own, and of at most BUCKET items unless one bin
   holds more, or of more where 256 would not hold them; then makes each
   block's offsets in each bucket. */
static void group(spread *p, int64_t m, int64_t need) {
  int bins = 1 << p->w, g = 0, i = 0, lo = 0, hi = 0;
  int64_t most = 2 * m / 254 + 1, at = 0, in = 0;
  most = most > BUCKET ? most : BUCKET;
  p->start[0] = 0;
  for (; i < bins && at < need; i++) {
    int64_t n = 0;
    for (int64_t c = 0; c < p->blocks; c++) n += p->count[c][i];
    if (n > 0 && in > 0 && (in + n > most || at + n >= need)) {
      p->bits[g++] = p->shift + differ((uint64_t)(lo ^ hi));
      p->start[g] = at;
      in = 0;
    }
    p->of[i] = (uint16_t)g;
    if (n == 0) continue;
    lo = in == 0 ? i : lo;
    hi = i;
    in += n;
    at += n;
  }
  p->bin = lo;
  p->bits[g] = p->shift + differ((uint64_t)(lo ^ hi));
  p->start[g + 1] = at;
  p->last = g;
  for (int j = i; j < bins; j++) p->of[j] = UINT16_MAX;
  for (int64_t c = 0; c < p->blocks; c++) {
    memset(p->at[c], 0, (size_t)(g + 1) * sizeof p->at[c][0]);
    for (int j = 0; j < i; j++) p->at[c][p->of[j]] += p->count[c][j];
  }
  for (int d = 0; d <= g; d++)
    for (int64_t c = 0, sum = 0; c < p->blocks; c++) {
      int64_t n = p->at[c][d];
      p->at[c][d] = sum;
      sum += n;
    }
}

static void split_run(spread *p, uint64_t *k, int64_t *q, uint64_t *k2,
                      int64_t *q2, int64_t m, int b, int64_t need,
                      int64_t at);

/* The greatest key of [p]'s run, counted, and its [least]. */
static uint64_t run_span(const spread *p, uint64_t *least) {
  uint64_t most = 0;
  *least = ~0ull;
  for (int64_t c = 0; c < p->blocks; c++) {
    *least = p->span[c][0] < *least ? p->span[c][0] : *least;
    most = p->span[c][1] > most ? p->span[c][1] : most;
  }
  return most;
}

/* Sorts the bucket of [m] items [k] and [q], whose keys differ in their
   [b] low bits, through [k2] and [q2], the thread's where NULL, into the
   result from its [at]-th, at least its [need] least: as leaves, of equal
   keys or at most BUCKET items, else by a split on the job's threads. */
static void bucket(spread *p, uint64_t *k, int64_t *q, uint64_t *k2,
                   int64_t *q2, int64_t m, int b, int64_t need, int64_t at) {
  if (m > BUCKET && b > 0) {
    split_run(p, k, q, k2, q2, m, b, need, at);
    return;
  }
  for (int64_t i = 0; i < m; i += BUCKET) {
    if (p->leaves == p->room) {
      int64_t room = p->room < 256 ? 256 : 2 * p->room;
      leaf *more = realloc(p->leaf, (size_t)room * sizeof *more);
      if (more == NULL) {
        p->failed = 1;
        return;
      }
      p->leaf = more;
      p->room = room;
    }
    p->leaf[p->leaves++] =
        (leaf){k + i, k2 != NULL ? k2 + i : NULL, q != NULL ? q + i : NULL,
               q2 != NULL ? q2 + i : NULL, m - i < BUCKET ? m - i : BUCKET,
               at + i, b};
  }
}

/* Sorts on the job's threads the run of [m] items [k], their positions
   [q] beside wide keys, else NULL, or where [k] is NULL of the elements
   whose keys' bits [p->top] are [p->prefix], whose keys differ in their
   [b] low bits, through [k2] and [q2], into the result from its [at]-th,
   at least their [need] least. The elements' run moves to the result's
   items from its [at]-th, [k2] and [q2]. */
static void split_run(spread *p, uint64_t *k, int64_t *q, uint64_t *k2,
                      int64_t *q2, int64_t m, int b, int64_t need,
                      int64_t at) {
  p->sk = k;
  p->sq = q;
  p->m = k != NULL ? m : p->s->n;
  p->w = width(m, b);
  p->shift = b - p->w;
  nx_cpu_job(p->blocks, p->m * 16, p->pass * (double)p->m, count_blocks, p);
  uint64_t least, most = run_span(p, &least);
  int d = differ(least ^ most);
  if (d > 0 && d <= p->shift) {
    split_run(p, k, q, k2, q2, m, d, need, at);
    return;
  }
  if (d == 0 && k != NULL) {
    bucket(p, k, q, k2, q2, m, 0, need, at);
    return;
  }
  group(p, m, need);
  /* The buckets, kept from the splits below, which overwrite p's. Equal
     elements move up to the need-th, in their one bucket. */
  int last = p->last, item = p->wide ? 16 : 8, shift = p->shift, bits[256];
  int64_t start[257], cap = d > 0 ? INT64_MAX : need, tn = 0;
  uint64_t *dk[256], *t = NULL, top = ((1ull << p->w) - 1) << shift,
                     prefix = (uint64_t)p->bin << shift;
  int64_t *dq[256];
  memcpy(start, p->start, sizeof start);
  memcpy(bits, p->bits, sizeof bits);
  bits[0] = d > 0 ? bits[0] : 0;
  /* The elements' last bucket, where it runs past need, moves to an array
     of its own, or where of more than BUCKET items whose keys differ,
     stays: its elements count again. Their large buckets split through
     an array of their own, t. */
  int64_t before = start[last], size = start[last + 1] - before;
  int past = k == NULL && before + size > need && d > 0;
  int again = past && size > BUCKET;
  for (int g = 0; g <= last; g++) {
    p->dk[g] = dk[g] = k2 + start[g];
    p->dq[g] = dq[g] = q2 != NULL ? q2 + start[g] : NULL;
    if (k == NULL && g <= last - again && start[g + 1] - start[g] > BUCKET)
      tn += bits[g] > 0 ? start[g + 1] - start[g] : 0;
  }
  if (past && !again) {
    p->dk[last] = dk[last] = p->own[p->owned++] = malloc((size_t)size * item);
    p->dq[last] = dq[last] = p->wide ? (int64_t *)(dk[last] + size) : NULL;
    p->failed |= dk[last] == NULL;
  }
  if (tn > 0)
    p->failed |= (t = p->own[p->owned++] = malloc((size_t)tn * item)) == NULL;
  if (p->failed) return;
  p->last = last -= again;
  p->cap = cap;
  if (last >= 0)
    nx_cpu_job(p->blocks, p->m * 16, p->pass * (double)p->m, move_blocks, p);
  /* Each bucket sorts into the result from the run's at-th, through the
     part of the run its items left; after the elements' split, through
     the thread's scratch, or t for the large ones. */
  for (int64_t g = 0, taken = 0; g <= last && !p->failed; g++) {
    int64_t i = start[g], n = start[g + 1] - i, in = need - i;
    n = n < cap ? n : cap;
    if (k != NULL)
      bucket(p, dk[g], dq[g], k + i, q != NULL ? q + i : NULL, n, bits[g], in,
             at + i);
    else if (n > BUCKET && bits[g] > 0) {
      int64_t *tq = p->wide ? (int64_t *)(t + tn) + taken : NULL;
      bucket(p, dk[g], dq[g], t + taken, tq, n, bits[g], in, at + i);
      taken += n;
    } else bucket(p, dk[g], dq[g], NULL, NULL, n, bits[g], in, at + i);
  }
  if (!again || p->failed) return;
  p->top |= top;
  p->prefix |= prefix;
  split_run(p, NULL, NULL, k2 + before, q2 != NULL ? q2 + before : NULL, size,
            shift, need - before, at + before);
}

/* Writes the result of a slice of equal keys: its elements in order. */
static void equal_blocks(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  spread *p = ctx;
  const sorter *s = p->s;
  int64_t *pos = (int64_t *)s->a[1].base + s->l.first[1];
  uint8_t *v = s->a[0].base + s->l.first[0] * s->w;
  for (int64_t b = lo; b < hi; b++) {
    int64_t i0, i1;
    block_range(p, b, &i0, &i1);
    for (int64_t i = i0; i < i1; i++) {
      pos[i * s->sp] = i;
      memcpy(v + i * s->sv * s->w, p->x + i * s->sx * s->w, (size_t)s->w);
    }
  }
}

/* A pass's share of the [cost] of a long slice's sort over keys of [kb]
   bytes: the passes over its elements, the span, a count and a move, and
   the result's, each a like share; the buckets sort their bytes below
   the split's in the cache, two passes a byte. */
static double pass_cost(double cost, int kb) { return cost / (4 + 2 * kb); }

/* Sorts the one slice of [s], of [bytes] and [cost], on [blocks] blocks.
   Answers 0, or -1 where memory runs out. */
static int sort_long(const sorter *s, int64_t blocks, int64_t bytes,
                     double cost) {
  int64_t n = s->n, keep = s->keep;
  uint64_t mask = s->kb == 8 ? ~0ull : (1ull << (8 * s->kb)) - 1;
  spread p = {.s = s,
              .x = s->a[2].base + s->l.first[2] * s->w,
              .blocks = blocks,
              .pass = pass_cost(cost, s->kb) / (double)n,
              .flip = s->descending ? mask : 0,
              .m = n,
              .cap = INT64_MAX,
              .span = malloc((size_t)blocks * sizeof *p.span),
              .count = malloc((size_t)blocks * sizeof *p.count),
              .at = malloc((size_t)blocks * sizeof *p.at)};
  p.failed = p.span == NULL || p.count == NULL || p.at == NULL;
  if (!p.failed) {
    nx_cpu_job(blocks, bytes, p.pass * (double)n, count_blocks, &p);
    uint64_t least, most = run_span(&p, &least);
    p.least = least;
    p.wide = differ(most - least) > 32;
    uint64_t *pos = (uint64_t *)((int64_t *)s->a[1].base + s->l.first[1]);
    uint8_t *v = s->a[0].base + s->l.first[0] * s->w;
    int words = s->sv == 1 && s->w == 8 && (uintptr_t)v % sizeof(uint64_t) == 0;
    size_t room = (size_t)keep * 8;
    uint64_t *k = !p.wide && s->sp == 1 ? pos
                  : p.wide && words     ? (uint64_t *)v
                                        : (p.own[p.owned++] = malloc(room));
    int64_t *q = !p.wide      ? NULL
                 : s->sp == 1 ? (int64_t *)pos
                              : (int64_t *)(p.own[p.owned++] = malloc(room));
    p.failed = k == NULL || (p.wide && q == NULL);
    if (!p.failed && most == least) {
      p.m = keep;
      nx_cpu_job(blocks, bytes, p.pass * (double)keep, equal_blocks, &p);
    } else if (!p.failed)
      split_run(&p, NULL, NULL, k, q, n, differ(most - least), keep, 0);
    if (!p.failed && p.leaves > 0)
      nx_cpu_job(p.leaves, bytes, p.pass * (double)keep * (2 * s->kb + 1),
                 leaf_blocks, &p);
  }
  for (int i = 0; i < p.owned; i++) free(p.own[i]);
  free(p.leaf);
  free(p.span);
  free(p.count);
  free(p.at);
  return p.failed ? -1 : 0;
}

value nx_cpu_sort(value vaxis, value vdescending, value vv, value vp,
                  value vx) {
  CAMLparam5(vaxis, vdescending, vv, vp, vx);
  intnat axis = Long_val(vaxis);
  int descending = Bool_val(vdescending);
  int dt = nx_array_dtype(vx);
  int64_t xd[2 * NX_MAX_RANK], vd[2 * NX_MAX_RANK], pd[2 * NX_MAX_RANK], off;
  int rank = nx_array_layout(vx, xd, &off), rv = nx_array_layout(vv, vd, &off),
      rp = nx_array_layout(vp, pd, &off);
  if (axis < 0 || axis >= rank || rv != rank || rp != rank ||
      vd[axis] > xd[axis])
    CAMLreturn(Val_int(NX_SHAPE));
  for (int i = 0; i < rank; i++)
    if (pd[i] != vd[i] || (i != axis && vd[i] != xd[i]))
      CAMLreturn(Val_int(NX_SHAPE));
  nx_operand in[3] = {{vv, dt, 1}, {vp, NX_INT64, 1}, {vx, dt, 0}};
  nx_array a[3];
  int e = nx_read(3, in, a);
  if (e) CAMLreturn(Val_int(e));
  int rx = a[2].rank;
  const int64_t *xs = a[2].dim;
  int64_t keep = a[0].dim[axis];
  int64_t slices = 1;
  for (int i = 0; i < rx; i++)
    if (i != axis) slices *= xs[i];
  if (slices == 0 || keep == 0) {
    nx_done(3, a);
    CAMLreturn(Val_int(NX_OK));
  }
  sorter s = {.a = a,
              .dt = dt,
              .bits = nx_dtype_row_of(dt).bits,
              .w = nx_dtype_row_of(dt).bits / 8,
              .kb = key_bytes(dt),
              .descending = descending,
              .n = xs[axis],
              .keep = keep,
              .sx = a[2].dim[rx + axis],
              .sv = a[0].dim[rx + axis],
              .sp = a[1].dim[rx + axis]};
  s.l.rank = rx;
  s.l.first[0] = a[0].offset;
  s.l.first[1] = a[1].offset;
  s.l.first[2] = a[2].offset;
  for (int i = 0; i < rx; i++) {
    s.l.extent[i] = i == axis ? 1 : xs[i];
    s.l.step[0][i] = a[0].dim[rx + i];
    s.l.step[1][i] = a[1].dim[rx + i];
    s.l.step[2][i] = a[2].dim[rx + i];
  }
  s.l.rank = nx_coalesce_dims(3, rx, s.l.extent, s.l.step);
  int64_t bytes = slices * s.n * (s.w + 8);
  int two_keys = dt == NX_COMPLEX64 || dt == NX_COMPLEX128;
  double cost = (two_keys ? COMPLEX_CALL_COST : CALL_COST) * (double)bytes;
  int released = nx_cpu_release(cost, 3, a);
  int64_t workers = nx_cpu_threads(bytes, cost);
  /* One long slice sorts as one (Long slices), on the job's threads in
     blocks of its items, more blocks than threads (nx_cpu_blocks); a
     complex128's two keys, a sub-byte slice, whose blocks would read
     their elements by byte, and keeping a few, which slots read once,
     sort as slices. */
  if (slices == 1 && s.n >= LONG && dt != NX_COMPLEX128 && s.bits >= 8 &&
      !few(&s) && s.n <= UINT32_MAX) {
    int e = sort_long(&s, nx_cpu_blocks(s.n, BUCKET), bytes, cost);
    nx_cpu_reacquire(released);
    nx_done(3, a);
    if (e) caml_raise_out_of_memory();
    CAMLreturn(Val_int(NX_OK));
  }
  if (workers > slices) workers = slices;
  s.scratch =
      malloc((size_t)workers * SCRATCH * (size_t)s.n * sizeof(uint64_t));
  if (s.scratch == NULL) {
    nx_cpu_reacquire(released);
    nx_done(3, a);
    caml_raise_out_of_memory();
  }
  nx_cpu_job(slices, bytes, cost, sort_units, &s);
  free(s.scratch);
  nx_cpu_reacquire(released);
  nx_done(3, a);
  CAMLreturn(Val_int(NX_OK));
}
