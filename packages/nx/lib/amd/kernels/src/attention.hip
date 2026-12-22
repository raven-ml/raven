/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Attention (Nx_kernel.S.attention): each query row's softmax over its
   visible keys' scores, times their values, by blocks of NX_ATT_KEYS keys
   with a running maximum m, sum l and accumulator a a row (FlashAttention-2's
   forward, Dao 2023, arXiv 2307.08691, Algorithm 1), in nx.cpu's arithmetic
   over one span of keys, so that a row has nx.cpu's bits.

   The pair program runs apart, through loop.hip's map, which the host
   launches first (attention.ml): outputs 0 and 2 become a byte a pair, and
   output 1, where it is not the score, maps the scores attention_scores
   stores. The kernels here run no tape.

   A unit is a tile of rows that read one key head, and a chunk of o's
   columns. A group takes a unit at a time and walks the blocks from the one
   that holds its lead index's start up to its length:

     each row's visible keys, a word of 64 bits --> next block if none
     --> q, k in LDS --> s = q k^T times the scale, or x from memory
     --> m' = max (m, s), weights exp (s - m'), l = alpha l + their sum
     --> v and the weights in LDS --> a = alpha a + weights v

   A wave holds 16 rows. Lane 8 i + c holds rows i, i + 4, i + 8 and i + 12
   of them, at keys c, c + 8, ... c + 56: lane j mod 8 of nx.cpu's sum, which
   the 8 lanes of a row then add by nx.cpu's tree. It holds four consecutive
   columns of a in 32, from 4 c.

   The rows of a unit of 16 or fewer fill one wave, so in float32 every wave
   holds them and takes a share of the rest: of the keys in q k^T, of a span's
   columns in weights v. A score's sum runs over dimensions and a column's over
   keys, each whole in one wave, so the shares change no bit. The weights' sum
   runs over the keys: the waves exchange their scores in LDS, and each computes
   the softmax. */

#include "device.h"
#include "dtypes.h"

#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
#include "nx_kernel.h"
#include "nx_kinds.h"
#pragma clang attribute pop

typedef uint64_t u64;

#define KEYS NX_ATT_KEYS
#define INF __builtin_inff()

/* Arithmetic */

DEVICE float exp_(float x) { return nx_exp_f32(x); }
DEVICE double exp_(double x) { return nx_exp_f64(x); }
DEVICE float log_(float x) { return nx_log_f32(x); }
DEVICE double log_(double x) { return nx_log_f64(x); }
DEVICE float fma_(float a, float b, float c) {
  return __builtin_fmaf(a, b, c);
}
DEVICE double fma_(double a, double b, double c) {
  return __builtin_fma(a, b, c);
}

/* The greater of a and b, a NaN where either is. */
template <class A> DEVICE A greatest(A a, A b) {
  return __builtin_elementwise_maximum(a, b);
}

/* The [x] of the lane whose index differs from the calling one's by [H], 1, 2
   or 4. The compiler may move this read into a branch that alone uses its
   result, and there a lane that is off does not give its [x]. So each condition
   on a result, or on what is computed from it, must hold in all 8 lanes of a
   row or in none: that a row sees a key, or that its maximum, the same in its 8
   lanes, is not -inf ([on] in [unit]). */
template <int H> DEVICE uint32_t across(uint32_t x) {
  constexpr unsigned lanes = (0 ^ H) | (1 ^ H) << 3 | (2 ^ H) << 6 |
                             (3 ^ H) << 9 | (4 ^ H) << 12 | (5 ^ H) << 15 |
                             (6 ^ H) << 18 | (unsigned)(7 ^ H) << 21;
  return __builtin_amdgcn_mov_dpp8(x, lanes);
}
template <int H> DEVICE float across(float x) {
  return __builtin_bit_cast(float, across<H>(__builtin_bit_cast(uint32_t, x)));
}
template <int H> DEVICE double across(double x) {
  const u64 b = __builtin_bit_cast(u64, x);
  const u64 hi = across<H>((uint32_t)(b >> 32));
  return __builtin_bit_cast(double, hi << 32 | across<H>((uint32_t)b));
}

/* LDS

   A group's tile holds ROWS rows and COLS columns of o, and stages DIMS
   dimensions of q and k and SPAN columns of v at once, all widened to the
   accumulator A. A staged row is 16 bytes longer than what it holds: the 8
   lanes of a row read 8 consecutive keys at once, which at a multiple of 128
   bytes would share their banks. */
template <class A> struct Tile {
  enum {
    ROWS = sizeof(A) == 4 ? NX_ATT_ROWS_F32 : NX_ATT_ROWS_F64,
    COLS = sizeof(A) == 4 ? NX_ATT_COLS_F32 : NX_ATT_COLS_F64,
    ITEMS = 2 * ROWS,
    WAVES = ITEMS / 32,
    PIECE = 16 / sizeof(A), /* the elements a load from LDS takes */
    /* The elements of a row a work-item stages at once: 8 doubles would leave
       attention_f64 no register. */
    STAGED = sizeof(A) == 4 ? 16 : 4,
    DIMS = 128 / sizeof(A),
    SPAN = COLS / 2,
    /* The most rows of a unit whose work its waves share: in float64 none, as
       the shares would leave attention_f64 no register. */
    FEW = sizeof(A) == 4 ? 16 : 0,
  };
  union alignas(16) {
    struct {
      A weights[KEYS][ROWS + PIECE];
      A q[ROWS][DIMS + PIECE];
      union {
        A k[KEYS][DIMS + PIECE];
        A v[KEYS][SPAN + PIECE];
      };
    };
    A o[ROWS][COLS + PIECE]; /* the results, once the blocks are read */
  };
  /* Each row's visible keys and those output 2 keeps, in halves, and each
     wave's rows that see some. */
  uint32_t seen[ROWS][2], kept[ROWS][2], some[WAVES];

  /* Whether row [r] sees a key of the block: a row past the unit's does not. */
  DEVICE_MEMBER bool sees(int r) const { return (seen[r][0] | seen[r][1]) != 0; }
};

static SHARED int64_t att_words[NX_ATT_WORDS];

/* Units */

/* Array [i]'s stride [by], or the launch's word [i]. */
DEVICE int64_t stride(int i, int by) {
  return wd(att_words, NX_ATT_STRIDES + NX_ATT_BY * i + by);
}
DEVICE int64_t word(int i) { return wd(att_words, i); }
DEVICE const gbyte *array(int i) { return (const gbyte *)word(i); }

/* A unit: its rows, [nt] of each head, the first position of each array at
   them, k's and v's at their key head, its first column of o, its lead
   index's start and length, and the table's row. */
struct Unit {
  int64_t at[NX_ATT_ARRAYS];
  int64_t col, start, len;
  int rows, nt;

  /* The position of the unit's row [r] in array [i]. */
  DEVICE_MEMBER int64_t row(int i, int r) const {
    const int h = r / nt;
    return at[i] + h * stride(i, NX_ATT_BY_HEAD) +
           (r - h * nt) * stride(i, NX_ATT_BY_ROW);
  }

  /* The page that holds key [t], 0 for dense keys, -1 where the table's entry
     is none. */
  DEVICE_MEMBER int64_t page(int64_t t) const {
    const int64_t n = word(NX_ATT_PAGE);
    if (n == 0) return 0;
    split(t, n, is_small(word(NX_ATT_TK)));
    const int64_t p = at[NX_ATT_TABLE] + t * stride(NX_ATT_TABLE, NX_ATT_BY_ROW);
    const int64_t e = ((const GLOBAL int64_t *)array(NX_ATT_TABLE))[p];
    return e < word(NX_ATT_PAGES) ? imax(e, -1) : -1;
  }

  /* The position of key [t], which is present, in array [i], k or v. */
  DEVICE_MEMBER int64_t key(int i, int64_t t) const {
    const int64_t n = word(NX_ATT_PAGE), p = page(t);
    const int64_t slot = n == 0 ? t : split(t, n, is_small(word(NX_ATT_TK)));
    return at[i] + p * stride(i, NX_ATT_BY_PAGE) + slot * stride(i, NX_ATT_BY_ROW);
  }

  /* The keys present among the 64 from [j0], a bit each: those in [start, len)
     whose page is one. */
  DEVICE_MEMBER u64 present(int64_t j0) const {
    const int64_t lo = start - j0, hi = len - j0;
    u64 keys = hi >= KEYS ? ~0ull : (1ull << hi) - 1;
    if (lo > 0) keys &= ~0ull << lo;
    if (word(NX_ATT_PAGE) == 0) return keys;
    const uint32_t l = lane();
    const bool a = (keys >> l & 1) && page(j0 + l) >= 0;
    const bool b = (keys >> (32 + l) & 1) && page(j0 + 32 + l) >= 0;
    return __builtin_amdgcn_ballot_w32(a) |
           (u64)__builtin_amdgcn_ballot_w32(b) << 32;
  }
};

/* Lead index's entry of the bound at array [i], within [0, tk], or [none]. */
DEVICE int64_t bound(const Unit &c, int i, int64_t none) {
  if (word(i) == 0) return none;
  const int64_t x = uniform(((const GLOBAL int64_t *)array(i))[c.at[i]]);
  return imin(imax(x, 0), word(NX_ATT_TK));
}

/* Unit [u] of the launch, whose tiles have columns of o by [cols]. */
DEVICE Unit unit_of(int64_t u, int cols) {
  Unit c;
  const bool small = is_small(word(NX_ATT_UNITS));
  const int64_t col = split(u, word(NX_ATT_COLUMNS), small);
  const int64_t tile = split(u, word(NX_ATT_TILES), small);
  const int64_t chunk = split(u, word(NX_ATT_CHUNKS), small);
  const int64_t kh = split(u, word(NX_ATT_HK), small);
  const int64_t g = word(NX_ATT_G), hg = word(NX_ATT_HG), tr = word(NX_ATT_TR);
  const int64_t h0 = kh * g + chunk * hg, i0 = tile * tr;
  c.col = col * cols;
  c.nt = (int)imin(tr, word(NX_ATT_TQ) - i0);
  c.rows = c.nt * (int)imin(hg, g - chunk * hg);

  int64_t at[NX_ATT_ARRAYS] = {};
  place(att_words + NX_ATT_AXES, NX_ATT_AXIS, (int)word(NX_ATT_RANK), u, small, at);
#pragma unroll
  for (int i = 0; i < NX_ATT_ARRAYS; i++) {
    const bool keys = i == NX_ATT_K || i == NX_ATT_V;
    c.at[i] = uniform(at[i]);
    if (i < NX_ATT_TABLE) c.at[i] += (keys ? kh : h0) * stride(i, NX_ATT_BY_HEAD);
    if (i < NX_ATT_TABLE && !keys) c.at[i] += i0 * stride(i, NX_ATT_BY_ROW);
  }
  c.start = bound(c, NX_ATT_STARTS, 0);
  c.len = bound(c, NX_ATT_LENGTHS, word(NX_ATT_TK));
  if (word(NX_ATT_ROWS)) {
    /* A row outside the table leaves the unit no key. */
    const int64_t r = uniform(((const GLOBAL int64_t *)array(NX_ATT_ROWS))[c.at[NX_ATT_ROWS]]);
    const bool in = r >= 0 && r < word(NX_ATT_N);
    if (in) c.at[NX_ATT_TABLE] += r * stride(NX_ATT_TABLE, NX_ATT_BY_PAGE);
    else c.len = 0;
  }
  return c;
}

/* Staging */

/* No position: an array laid last first has negative ones. */
constexpr int64_t NONE = INT64_MIN;

/* The bits of an element as an accumulator's lanes load it. */
template <class A> struct Bits { typedef uint32_t T; };
template <> struct Bits<double> { typedef u64 T; };

/* What a work-item stages of a row at once, as its loads leave it: the bits of
   its elements, two 16-bit ones a word where it is [packed]. Loading and
   widening are apart, so that every load is issued before one is waited for. */
template <class A> struct Staged {
  enum { N = Tile<A>::STAGED };
  typename Bits<A>::T b[N];
  bool packed;

  /* Loads the elements of dtype [dt] from position [p] of [x], [step] apart;
     those from the [n]th on, and all where [p] is NONE, are zeros. */
  DEVICE_MEMBER void load(const gbyte *x, int64_t p, int64_t step, int64_t n, int dt) {
    packed = false;
#pragma unroll
    for (int i = 0; i < N; i++) b[i] = 0;
    if (p == NONE) return;
    const bool run = step == 1 && n >= N;
    auto elements = [&](auto *e) __attribute__((always_inline)) {
      if (run) {
#pragma unroll
        for (int i = 0; i < N; i++) b[i] = e[i];
        return;
      }
#pragma unroll
      for (int i = 0; i < N; i++)
        if (i < n) b[i] = e[i * step];
    };
    if (dt == NX_FLOAT64) {
      if constexpr (sizeof(A) == 8) elements((const GLOBAL u64 *)x + p);
      return;
    }
    if (dt == NX_FLOAT32) return elements((const GLOBAL uint32_t *)x + p);
    const GLOBAL uint16_t *e = (const GLOBAL uint16_t *)x + p;
    packed = run && (uintptr_t)e % 4 == 0;
    if (!packed) return elements(e);
#pragma unroll
    for (int i = 0; i < N / 2; i++) b[i] = ((const GLOBAL uint32_t *)e)[i];
  }

  /* Makes [y] the elements, of dtype [dt], widened. The dtype is tested once,
     so that whole pieces are written to LDS at a time. */
  DEVICE_MEMBER void widen(A (&y)[N], int dt) const {
    if (dt == NX_FLOAT64) {
#pragma unroll
      for (int i = 0; i < N; i++)
        y[i] = sizeof(A) == 8 ? (A)__builtin_bit_cast(double, (u64)b[i]) : (A)0;
    } else if (dt == NX_FLOAT32) {
#pragma unroll
      for (int i = 0; i < N; i++) y[i] = (A)__builtin_bit_cast(float, (uint32_t)b[i]);
    } else {
#pragma unroll
      for (int i = 0; i < N; i++) {
        const uint32_t h =
            packed ? (uint32_t)b[i / 2] >> (i % 2 * 16) & 0xffff : (uint32_t)b[i];
        y[i] = dt == NX_BFLOAT16 ? (A)nx_bf16_to_float((uint16_t)h)
                                 : (A)(float)__builtin_bit_cast(_Float16, (uint16_t)h);
      }
    }
  }
};

/* Stages elements [0, n) of [R] rows of [LEN] into [to], then zeros: row r's
   from position at (r) of [x], [step] apart, or zeros where that is NONE. Each
   work-item takes STAGED elements of a row at a time. */
template <class A, int R, int LEN, int ROW, class At>
DEVICE void stage(A (&to)[R][ROW], const gbyte *x, int64_t step, int64_t n, const At &at) {
  constexpr int N = Tile<A>::STAGED, PER = LEN / N;
  const int dt = (int)word(NX_ATT_IN);
#pragma unroll 1
  for (int j = item(); j < R * PER; j += Tile<A>::ITEMS) {
    const int r = j / PER, e = j % PER * N;
    const int64_t p = e < n ? at(r) : NONE;
    Staged<A> got;
    got.load(x, p == NONE ? NONE : p + e * step, step, n - e, dt);
    A y[N];
    got.widen(y, dt);
#pragma unroll
    for (int i = 0; i < N; i++) to[r][e + i] = y[i];
  }
}

/* Whether each of the 32 bytes at [x], on 4, is not 0, a bit each. */
DEVICE uint32_t bits(const gbyte *x) {
  uint32_t m = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t b = ((const GLOBAL uint32_t *)x)[i];
    const uint32_t some = ((((b & 0x7f7f7f7f) + 0x7f7f7f7f) | b) & 0x80808080) >> 7;
    m |= (some * 0x01020408) >> 24 << (4 * i);
  }
  return m;
}

/* Stages the halves of each row's word of the block from [j0]: its keys
   among [keys] where the pair's byte of array [i] is not 0, all where the call
   has none. */
template <int R>
DEVICE uint32_t stage_bits(uint32_t (&to)[R][2], const Unit &c, int i, int64_t j0, u64 keys) {
  const int r = item() / 2, half = item() % 2;
  uint32_t m = r < c.rows ? (uint32_t)(keys >> (32 * half)) : 0;
  if (word(i) && m) m &= bits(array(i) + c.row(i, r) + j0 + 32 * half);
  to[r][half] = m;
  return m;
}

/* Stores [v] rounded once to [dt] as element [p] of [x]. */
template <class A> DEVICE void put(const gbyte *x, int64_t p, int dt, A v) {
  gbyte *b = (gbyte *)x;
  switch (dt) {
  case NX_FLOAT64: ((GLOBAL double *)b)[p] = v; return;
  case NX_FLOAT32: ((GLOBAL float *)b)[p] = (float)v; return;
  default:
    ((GLOBAL uint16_t *)b)[p] = sizeof(A) == 4
                                    ? (uint16_t)narrow_code(dt, (float)v)
                                    : (uint16_t)nx_double_to_bits(dt, v);
  }
}

/* The kernel */

/* Adds to [s] the products of the first [nd] staged dimensions of the lane's
   rows of q, from the wave's [first] on, and of N of its keys, from its
   [key]-th on. */
template <int N, class A>
DEVICE void scores(A (&s)[8][4], const Tile<A> &S, int first, int key, int nd) {
  constexpr int PIECE = Tile<A>::PIECE;
  const int c = lane() % 8, i = lane() / 8;
#pragma unroll 1
  for (int e = 0; e < nd; e += PIECE) {
    /* The piece is read whole before the sums, zeros past nd: a load behind
       their test of nd would wait alone. */
    A y[4][PIECE], z[N][PIECE];
#pragma unroll
    for (int x = 0; x < 4; x++)
#pragma unroll
      for (int h = 0; h < PIECE; h++) y[x][h] = S.q[first + i + 4 * x][e + h];
#pragma unroll
    for (int n = 0; n < N; n++)
#pragma unroll
      for (int h = 0; h < PIECE; h++) z[n][h] = S.k[8 * (key + n) + c][e + h];
#pragma unroll
    for (int n = 0; n < N; n++)
#pragma unroll
      for (int h = 0; h < PIECE; h++) {
        if (e + h >= nd) break;
#pragma unroll
        for (int x = 0; x < 4; x++) s[n][x] = fma_(y[x][h], z[n][h], s[n][x]);
      }
  }
}

/* The column of a span that the lane's element [e] of it is. */
DEVICE int column(int e) { return e / 4 * 32 + lane() % 8 * 4 + e % 4; }

/* Makes [a] alpha a + y at N of the lane's elements of a span of [n] columns,
   from its [col]-th on, in the rows that see a key ([any]): y the rows' weights
   times v, from +0 in increasing key, with [APART] over the keys each row sees
   and keeps alone. The answer is whether a y is a NaN, which without [APART]
   leaves [a] as it was. The weights and values of AT keys are read before their
   sums: 1 in float64, whose kernel has no register left for more. */
template <bool APART, int N, class A>
DEVICE bool values(A (*a)[4], const Tile<A> &S, const A (&alpha)[4], const bool (&any)[4],
                   int first, int col, int n) {
  constexpr int AT = sizeof(A) == 4 && !APART ? 4 : 1;
  const int i = lane() / 8, from = column(col);
  A y[N][4] = {};
#pragma unroll 1
  for (int j0 = 0; j0 < KEYS; j0 += AT) {
    A p[AT][4], z[AT][N];
#pragma unroll
    for (int t = 0; t < AT; t++) {
#pragma unroll
      for (int x = 0; x < 4; x++) p[t][x] = S.weights[j0 + t][first + 4 * i + x];
#pragma unroll
      for (int e = 0; e < N; e++) z[t][e] = S.v[j0 + t][from + e / 4 * 32 + e % 4];
    }
#pragma unroll
    for (int e = 0; e < N; e++) {
      if ((col + e) / 4 * 32 >= n) break;
#pragma unroll
      for (int t = 0; t < AT; t++)
#pragma unroll
        for (int x = 0; x < 4; x++) {
          const int j = j0 + t, r = first + i + 4 * x;
          if (!APART || (S.seen[r][j / 32] & S.kept[r][j / 32]) >> j % 32 & 1)
            y[e][x] = fma_(p[t][x], z[t][e], y[e][x]);
        }
    }
  }
  bool bad = false;
#pragma unroll
  for (int e = 0; e < N; e++)
#pragma unroll
    for (int x = 0; x < 4; x++) bad |= y[e][x] != y[e][x];
  if (bad && !APART) return true;
#pragma unroll
  for (int e = 0; e < N; e++)
#pragma unroll
    for (int x = 0; x < 4; x++)
      if (any[x]) a[e][x] = fma_(alpha[x], a[e][x], y[e][x]);
  return bad;
}

/* Unit [u]: with [SCORES], its pairs' scores into X, else its rows' o and
   lse. */
template <class A, bool SCORES> DEVICE void unit(Tile<A> &S, int64_t u) {
  typedef Tile<A> T;
  const Unit un = unit_of(u, T::COLS);
  /* The wave's rows, and its share of their work: the lane's keys from [key]
     on, and a span's columns from [col] on, KEYED and WIDE of them where the
     unit has few rows, else all. */
  constexpr int M = T::SPAN / 8, KEYED = 8 / T::WAVES, WIDE = M / T::WAVES;
  const bool few = T::FEW > 0 && un.rows <= T::FEW;
  const int w = wave(), first = few ? 0 : 16 * w;
  const int key = few ? KEYED * w : 0, col = few ? WIDE * w : 0;
  const int c = lane() % 8, i = lane() / 8;
  const int64_t dk = word(NX_ATT_DK), dv = word(NX_ATT_DV);
  const int cols = (int)imin(dv - un.col, T::COLS);
  const A scale = (A)__builtin_bit_cast(double, word(NX_ATT_SCALE));
  const bool given = !SCORES && word(NX_ATT_X), live = first < un.rows;

  int64_t xs[4]; /* the lane's rows in X */
#pragma unroll
  for (int x = 0; x < 4; x++) xs[x] = SCORES || given ? un.row(NX_ATT_X, first + i + 4 * x) + c : 0;
  GLOBAL A *const X = (GLOBAL A *)array(NX_ATT_X);

  A m[4], l[4], a[2][M][4] = {};
#pragma unroll
  for (int x = 0; x < 4; x++) m[x] = -INF, l[x] = 0;

  auto queries = [&](int64_t d) __attribute__((always_inline)) {
    const int64_t step = stride(NX_ATT_Q, NX_ATT_BY_DIM);
    stage<A, T::ROWS, T::DIMS>(S.q, array(NX_ATT_Q), step, dk - d,
                               [&](int r) __attribute__((always_inline)) {
      return r < un.rows ? un.row(NX_ATT_Q, r) + d * step : NONE;
    });
  };
  if (!given && dk <= T::DIMS) queries(0);

  const int64_t kb0 = un.start / KEYS;
#pragma unroll 1
  for (int64_t j0 = kb0 * KEYS; j0 < un.len; j0 += KEYS) {
    const u64 here = un.present(j0);
    barrier(); /* the last block's words are read */
    const uint32_t mine = stage_bits(S.seen, un, NX_ATT_SEEN, j0, here);
    if (!SCORES) stage_bits(S.kept, un, NX_ATT_KEPT, j0, ~0ull);
    S.some[wave()] = __builtin_amdgcn_ballot_w32(mine != 0);
    barrier();
    uint32_t some = 0;
#pragma unroll
    for (int e = 0; e < T::WAVES; e++) some |= S.some[e];
    if (uniform(some) == 0) continue;
    /* Rows [0, 64) of the block's keys, in array [f]. */
    auto keys = [&](int f, int64_t from) __attribute__((always_inline)) {
      return [&un, f, from, here, j0](int r) __attribute__((always_inline)) {
        return here >> r & 1 ? un.key(f, j0 + r) + from : NONE;
      };
    };

    A s[8][4] = {};
    if (given) {
      /* A row past the unit's may lie past X. One that sees a key has all the
         block's pairs there (kernels.h). */
#pragma unroll
      for (int x = 0; x < 4; x++) {
        if (!S.sees(first + i + 4 * x)) continue;
#pragma unroll
        for (int n = 0; n < 8; n++) s[n][x] = X[xs[x] + j0 + 8 * n];
      }
    } else {
#pragma unroll 1
      for (int64_t d = 0; d < dk; d += T::DIMS) {
        const int64_t step = stride(NX_ATT_K, NX_ATT_BY_DIM);
        if (dk > T::DIMS) queries(d);
        stage<A, KEYS, T::DIMS>(S.k, array(NX_ATT_K), step, dk - d, keys(NX_ATT_K, d * step));
        barrier();
        const int nd = (int)imin(dk - d, T::DIMS);
        if (few) scores<KEYED>(s, S, first, key, nd);
        else if (live) scores<8>(s, S, first, 0, nd);
        barrier(); /* the chunk is read */
      }
#pragma unroll
      for (int n = 0; n < 8; n++)
#pragma unroll
        for (int x = 0; x < 4; x++) s[n][x] = s[n][x] * scale;
      if (few) {
        /* The waves' scores, past the 16 rows the weights take. */
#pragma unroll
        for (int n = 0; n < KEYED; n++)
#pragma unroll
          for (int x = 0; x < 4; x++) S.weights[8 * (key + n) + c][16 + 4 * i + x] = s[n][x];
        barrier();
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
          for (int x = 0; x < 4; x++) s[n][x] = S.weights[8 * n + c][16 + 4 * i + x];
      }
    }

    /* The rows' words from the lane's first key on: key 8 n + c is bit 8 (n mod
       4) of half n / 4. */
    uint32_t sees[4][2], keeps[4][2];
    bool any[4]; /* whether the row sees a key */
#pragma unroll
    for (int x = 0; x < 4; x++) {
      const int r = first + i + 4 * x;
      any[x] = S.sees(r);
#pragma unroll
      for (int h = 0; h < 2; h++)
        sees[x][h] = S.seen[r][h] >> c, keeps[x][h] = SCORES ? 0 : S.kept[r][h] >> c;
    }
    if (SCORES) {
#pragma unroll
      for (int n = 0; n < 8; n++)
#pragma unroll
        for (int x = 0; x < 4; x++)
          if (key == 0 && sees[x][n / 4] >> n % 4 * 8 & 1) X[xs[x] + j0 + 8 * n] = s[n][x];
      continue;
    }

    A alpha[4];
#pragma unroll
    for (int x = 0; x < 4; x++) {
      A g = m[x];
#pragma unroll
      for (int n = 0; n < 8; n++) {
        if (!(sees[x][n / 4] >> n % 4 * 8 & 1)) s[n][x] = -INF;
        g = greatest(g, s[n][x]);
      }
      g = greatest(g, across<4>(g));
      g = greatest(g, across<2>(g));
      g = greatest(g, across<1>(g));
      const bool on = any[x] && g != -INF;
      A t = 0;
#pragma unroll
      for (int n = 0; n < 8; n++) {
        const bool seen = sees[x][n / 4] >> n % 4 * 8 & 1;
        const A e = on && seen ? exp_(s[n][x] - g) : (A)0;
        t = t + e;
        s[n][x] = keeps[x][n / 4] >> n % 4 * 8 & 1 ? e : (A)0;
      }
      t = t + across<4>(t);
      t = t + across<2>(t);
      t = t + across<1>(t);
      alpha[x] = on ? exp_(m[x] - g) : (A)1;
      if (on) l[x] = fma_(alpha[x], l[x], t), m[x] = g;
    }
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int x = 0; x < 4; x++)
        if (key == 0) S.weights[8 * n + c][first + 4 * i + x] = s[n][x];

#pragma unroll
    for (int b = 0; b < 2; b++) {
      const int n = cols - b * T::SPAN;
      if (n <= 0) break;
      const int64_t step = stride(NX_ATT_V, NX_ATT_BY_DIM);
      stage<A, KEYS, T::SPAN>(S.v, array(NX_ATT_V), step, n,
                              keys(NX_ATT_V, (un.col + b * T::SPAN) * step));
      barrier();
      /* A weight of 0 makes a NaN of an infinity or a NaN: where one came, the
         sum runs again over the row's kept pairs alone, so that a value hidden
         from it never reaches its o. */
      if (few) {
        if (values<false, WIDE>(a[b], S, alpha, any, first, col, n))
          values<true, WIDE>(a[b], S, alpha, any, first, col, n);
      } else if (live && values<false, M>(a[b], S, alpha, any, first, 0, n))
        values<true, M>(a[b], S, alpha, any, first, 0, n);
      barrier(); /* the span is read */
    }
  }
  barrier(); /* the last block's words are read */
  if (SCORES) return;

  /* The rows of o leave through LDS, each with its l: a work-item then stores
     an element at a time, consecutive ones together. */
#pragma unroll
  for (int x = 0; x < 4; x++) {
    A(&o)[T::COLS + T::PIECE] = S.o[first + i + 4 * x];
#pragma unroll
    for (int e = 0; e < 2 * M; e++)
      if (!few || e % M < WIDE) o[e / M * T::SPAN + column(col + e % M)] = a[e / M][e % M][x];
    if (c == 0 && key == 0) o[T::COLS] = l[x], o[T::COLS + 1] = m[x];
  }
  barrier();
  const int dt = (int)word(NX_ATT_OUT);
#pragma unroll 1
  for (int e = item(); e < un.rows * T::COLS; e += T::ITEMS) {
    const int r = e / T::COLS, col = e % T::COLS;
    const A n = S.o[r][T::COLS];
    if (col < cols)
      put(array(NX_ATT_O), un.row(NX_ATT_O, r) + un.col + col, dt,
          n == 0 ? (A)0 : S.o[r][col] / n + (A)0);
  }
  if (un.col == 0 && item() < (uint32_t)un.rows) {
    const A n = S.o[item()][T::COLS], g = S.o[item()][T::COLS + 1];
    ((GLOBAL A *)array(NX_ATT_LSE))[un.row(NX_ATT_LSE, item())] =
        n == 0 ? (A)-INF : g == INF ? g : g + log_(n);
  }
  barrier(); /* o is read */
}

template <class A, bool SCORES> DEVICE void attention(Tile<A> &S) {
  stage(att_words, NX_ATT_AXES + NX_ATT_AXIS * words()[NX_ATT_RANK], Tile<A>::ITEMS);
  const int64_t units = word(NX_ATT_UNITS), groups = word(NX_ATT_GROUPS);
#pragma unroll 1
  for (int64_t u = group_x(); u < units; u += groups) unit<A, SCORES>(S, u);
}

#define ATTENTION(name, A, SCORES)                                             \
  KERNEL SIZED(Tile<A>::ITEMS) void name(Words<NX_ATT_WORDS>) {                \
    static SHARED Tile<A> tile;                                                \
    attention<A, SCORES>(tile);                                                \
  }

ATTENTION(attention_f32, float, false)
ATTENTION(attention_f64, double, false)
ATTENTION(attention_scores_f32, float, true)
ATTENTION(attention_scores_f64, double, true)
