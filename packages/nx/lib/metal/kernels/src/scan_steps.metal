/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Direct scans (kernels.h, A direct scan)

   A Monoid's or Arg's scan whose term is a direct form, whose carrier is
   float32, int32 or uint32 and whose results are of its carrier runs as
   loop_scan_direct or loop_scan_cols, specialised by its key: the form,
   the reduction and the form's operands' dtypes are function constants,
   so that each pipeline holds one kind, one reduction, one carrier and
   one path, and every switch on them folds. Every key's code is in this
   unit; the constants select it. Its terms come from the direct maps'
   loads and kinds in registers, so their bits are the tape's, and each
   chunk chains its terms in order from scan_mode's start state by fold's
   combines, so its results' bits are scan_mode's (loop.metal). It is
   never wide. A lane finds its chunk by one divide of its number, by the
   host's divisor in NX_SCAN_DIVISOR, and each operand's element at the
   chunk's first term by place, whose divisions are the host's too; its
   terms then step by the operand's last stride.

   loop_scan_direct takes the scans whose results step by one along
   slices of NX_SCAN_TILE terms or more: a group takes NX_SCAN_CHUNKS
   consecutive chunks, a tile of each a step; lane l takes terms
   4 (l mod 4) to 4 (l mod 4) + 3, and 16 past them, of chunk l / 4, so
   that 4 adjacent lanes read 64 contiguous bytes. A float Sum or Prod,
   and an Arg, stage a tile in a row of SCAN_ROW words a chunk, the odd
   stride keeping a row's words in distinct banks, and lane j below
   NX_SCAN_CHUNKS chains row j. A Max, a Min and an integer Sum or Prod
   are associative bit for bit (a float's Maximum and Minimum keep the
   first NaN and order by keys; integers wrap), so a chunk's 4 lanes scan
   its 16 terms of a step by simd_shuffle_up, the earlier operand on the
   left, from the state their last lane leaves. A lane issues its next
   tile's loads before it chains a tile, so that they are in flight while
   it does.

   loop_scan_cols takes the others: a group takes the chunks of
   NX_SCAN_THREADS neighbouring slices, a tile of NX_SCAN_COLS_ROWS terms
   of each a step. Thread t loads and computes the 8 terms of slice
   t mod 32 at rows t / 32 + 8 j of the tile, which it stages at stride
   33; thread t < 32 chains its slice's tile in order and every thread
   stores its 8 results.

   A float Sum or Prod chains a tile by plain adds or multiplies where no
   term of it nor chain state is a NaN (a vote): they differ from c_add's
   and c_mul's only past a NaN the chain makes, whose payload nx_metal.mli
   leaves open. */

#include "direct.h"
#include "fold.h"

using metal::simd_all;
using metal::simd_shuffle;
using metal::simd_shuffle_up;
using metal::simdgroup_barrier;

constant uint fc_form [[function_constant(NX_SCAN_FC_FORM)]];
constant uint fc_reduction [[function_constant(NX_SCAN_FC_REDUCTION)]];
constant uint fc_dt0 [[function_constant(NX_SCAN_FC_DTYPES)]];
constant uint fc_dt1 [[function_constant(NX_SCAN_FC_DTYPES + 1)]];
constant uint fc_dt2 [[function_constant(NX_SCAN_FC_DTYPES + 2)]];

static_assert(NX_SCAN_FC_COUNT == NX_SCAN_FC_DTYPES + 3,
              "a constant for each operand's dtype");
static_assert(NX_SCAN_COLS_THREADS == 8 * NX_SCAN_THREADS &&
                  NX_SCAN_COLS_ROWS == 8 * 8,
              "a cols thread takes 8 rows of a tile");

/* The key's reduction, as reduction_of reads a header's. */
static inline reduction key_reduction() {
  reduction x;
  x.rk = int(fc_reduction & 0xff);
  x.ct = int((fc_reduction >> 8) & 0xff);
  x.carrier = int((fc_reduction >> 16) & 0xff);
  x.fin = int((fc_reduction >> 24) & 0xff);
  return x;
}

static inline int key_dtype(uint j) {
  return int(j == 0 ? fc_dt0 : j == 1 ? fc_dt1 : fc_dt2);
}

#define SCAN_ROW (NX_SCAN_TILE + 1)
#define EACH8 _Pragma("unroll") for (uint v = 0; v < 8; v++)
#define ROLLED8                                                                \
  _Pragma("clang loop unroll(disable)") for (uint v = 0; v < 8; v++)

/* Loads and stores */

/* An operand's buffer, its element at the lane's chunk's first term and
   its last stride, and whether its quads lie on 4 times its elements'
   size. */
struct scan_slot {
  device uchar *b;
  uint p, st;
  bool vec;
};

static inline scan_slot scan_slot_of(thread const loop &c, constant u64 *d,
                                     u64 L) {
  scan_slot s;
  s.p = uint(place(c, d, L));
  s.st = uint(last_stride(c, d));
  s.b = buffer_of(c, d);
  const uint size = metal::max(bits_of(int(d[0] & 0xff)) / 8, 1u);
  s.vec = s.st == 1 && on(c, d, s.p, size, 4 * size);
  return s;
}

/* The bits of slot [s]'s elements of E at its chunk's terms [e] to [e] +
   3, those below [len], into [y]: one vector where they lie on its
   size. */
template <class E, class E4>
__attribute__((always_inline)) static inline void
scan_quad_in(scan_slot s, uint e, uint len, thread uint *y) {
  device const E *b = (device const E *)s.b;
  const uint p = s.p + e * s.st;
  if (s.vec && e + 4 <= len) {
    const E4 q = *(device const E4 *)(b + p);
    y[0] = uint(q.x);
    y[1] = uint(q.y);
    y[2] = uint(q.z);
    y[3] = uint(q.w);
    return;
  }
  EACH4 y[v] = e + v < len ? uint(b[p + v * s.st]) : 0u;
}

/* Slot [s]'s elements, of dtype [dt], at the lane's two quads from terms
   [e0] and [e1], as the op takes them by [how], into [y]. */
__attribute__((always_inline)) static inline void
scan_in(scan_slot s, int dt, uint how, uint e0, uint e1, uint len,
        thread uint *y) {
  switch (bits_of(dt)) {
  case 32:
    scan_quad_in<uint, uint4>(s, e0, len, y);
    scan_quad_in<uint, uint4>(s, e1, len, y + 4);
    break;
  case 16:
    scan_quad_in<ushort, ushort4>(s, e0, len, y);
    scan_quad_in<ushort, ushort4>(s, e1, len, y + 4);
    break;
  default:
    scan_quad_in<uchar, uchar4>(s, e0, len, y);
    scan_quad_in<uchar, uchar4>(s, e1, len, y + 4);
  }
  EACH8 y[v] = held_word(dt, y[v]);
  direct_in(how, y);
  direct_in(how, y + 4);
}

/* The words [y] at the lane's two quads, from terms [e0] and [e1] of its
   chunk, into destination [s], those below [len]: one vector a quad
   where it lies on 16 bytes. */
__attribute__((always_inline)) static inline void
scan_quad_out(scan_slot s, uint e, uint len, thread const uint *y) {
  device uint *b = (device uint *)s.b;
  const uint p = s.p + e * s.st;
  if (s.vec && e + 4 <= len) {
    *(device uint4 *)(b + p) = uint4(y[0], y[1], y[2], y[3]);
    return;
  }
  EACH4 if (e + v < len) b[p + v * s.st] = y[v];
}

__attribute__((always_inline)) static inline void
scan_positions_out(scan_slot s, uint e, uint len, thread const uint *x) {
  device long *b = (device long *)s.b;
  const uint p = s.p + e * s.st;
  EACH4 if (e + v < len) b[p + v * s.st] = long(x[v]);
}

/* Terms */

#define TK1(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_OP1_##U:                                             \
    EACH8 r[v] = as_type<uint>(nx_##n##_##S(as_type<T>(a[v])));               \
    return;
#define TK2(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_LOOP_BINARY + NX_OP2_##U:                            \
    EACH8 r[v] =                                                               \
        as_type<uint>(nx_##n##_##S(as_type<T>(a[v]), as_type<T>(b[v])));       \
    return;
#define TKC(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_LOOP_BINARY + NX_OP2_##U:                            \
    EACH8 r[v] =                                                               \
        nx_##n##_##S(as_type<T>(a[v]), as_type<T>(b[v])) != 0 ? 1u : 0u;       \
    return;
#define TK3(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_LOOP_TERNARY + NX_OP3_##U:                           \
    EACH8 r[v] = as_type<uint>(                                                \
        nx_##n##_##S(as_type<T>(a[v]), as_type<T>(b[v]), as_type<T>(e[v])));   \
    return;
/* A long kind's terms one at a time, in a rolled loop, as the direct
   maps run them. */
#define TS1(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_OP1_##U:                                             \
    ROLLED8 r[v] = as_type<uint>(nx_##n##_##S(as_type<T>(a[v])));             \
    return;
#define TS2(S, T, U, n)                                                        \
  case (CT_##S << 7) + NX_LOOP_BINARY + NX_OP2_##U:                            \
    ROLLED8 r[v] =                                                             \
        as_type<uint>(nx_##n##_##S(as_type<T>(a[v]), as_type<T>(b[v])));       \
    return;

/* The kind [op] of a lane's 8 operands' words [a], [b] and [e] into
   [r], as direct_kind takes a quad. */
__attribute__((always_inline)) static inline void
scan_kind(int op, thread const uint *a, thread const uint *b,
          thread const uint *e, thread uint *r) {
  switch (op) {
    REAL1S_SHORT(TK1, f32, float)
    REAL1S_LONG(TS1, f32, float) REAL2S(TS2, f32, float)
    INT1S(TS1, i32, int) INT2S(TS2, i32, int)
    INT1S(TS1, u32, uint) INT2S(TS2, u32, uint)
    REAL1F(TK1, f32, float) REAL2F(TK2, f32, float)
    COMPARE(TKC, f32, float) TK3(f32, float, FMA, fma)
    INT1F(TK1, i32, int) INT2F(TK2, i32, int) COMPARE(TKC, i32, int)
    TK3(i32, int, FMA, fma)
    INT1F(TK1, u32, uint) INT2F(TK2, u32, uint)
    COMPARE(TKC, u32, uint) TK3(u32, uint, FMA, fma)
  case (NX_LOOP_F32 << 7) + NX_LOOP_FMA_NARROW:
    EACH8 r[v] = as_type<uint>(nx_fma_narrow(
        as_type<float>(a[v]), as_type<float>(b[v]), as_type<float>(e[v])));
    return;
  case (NX_LOOP_F32 << 7) + NX_LOOP_FMA_BF16:
    EACH8 r[v] = as_type<uint>(nx_fma_bf16(
        as_type<float>(a[v]), as_type<float>(b[v]), as_type<float>(e[v])));
    return;
  }
}

/* The terms of form [f] over its operands' words [a], [b] and [e] into
   [y], in one pass over a lane's 8. */
__attribute__((always_inline)) static inline void
scan_terms(u64 f, thread const uint *a, thread const uint *b,
           thread const uint *e, thread uint *y) {
  const int op = int(f & 0xffff);
  if (op == NX_LOOP_WHERE1) EACH8 y[v] = a[v] != 0 ? b[v] : e[v];
  else if (op == NX_LOOP_CAST) EACH8 y[v] = a[v];
  else scan_kind(op, a, b, e, y);
}

/* Chains */

/* A float Sum's and Prod's plain combines; an integer's are fold's,
   which wrap. */
static inline float plain_add(float a, float b) { return a + b; }
static inline int plain_add(int a, int b) { return c_add(a, b); }
static inline uint plain_add(uint a, uint b) { return c_add(a, b); }
static inline float plain_mul(float a, float b) { return a * b; }
static inline int plain_mul(int a, int b) { return c_mul(a, b); }
static inline uint plain_mul(uint a, uint b) { return c_mul(a, b); }

/* State [a] at position [at], holding a term where [has], then terms [y]
   at positions [p0] + i, i below [n] of K, in order: each result, the
   state after its term, into [y], an Arg's position into [x]. Fold's
   combines in its order, as chain_words', or a float Sum's and Prod's
   plain ones where [plain]. */
template <class T, uint K>
__attribute__((always_inline)) static inline void
scan_chain(int rk, bool plain, thread T &a, thread uint &has,
           thread uint &at, thread uint *y, thread uint *x, uint n,
           uint p0) {
  switch (rk) {
  case NX_LOOP_SUM:
#pragma unroll
    for (uint i = 0; i < K; i++)
      if (i < n) {
        const T t = as_type<T>(y[i]);
        a = plain ? plain_add(a, t) : c_add(a, t);
        y[i] = as_type<uint>(a);
      }
    has = has || n > 0;
    return;
  case NX_LOOP_PROD:
#pragma unroll
    for (uint i = 0; i < K; i++)
      if (i < n) {
        const T t = as_type<T>(y[i]);
        a = !has ? t : plain ? plain_mul(a, t) : c_mul(a, t);
        has = 1;
        y[i] = as_type<uint>(a);
      }
    return;
  case NX_LOOP_MAX:
#pragma unroll
    for (uint i = 0; i < K; i++)
      if (i < n) {
        const T t = as_type<T>(y[i]);
        a = has ? c_max(a, t) : t;
        has = 1;
        y[i] = as_type<uint>(a);
      }
    return;
  case NX_LOOP_MIN:
#pragma unroll
    for (uint i = 0; i < K; i++)
      if (i < n) {
        const T t = as_type<T>(y[i]);
        a = has ? c_min(a, t) : t;
        has = 1;
        y[i] = as_type<uint>(a);
      }
    return;
  }
  /* Arg, as chain_words': a later term is taken only where it orders
     first, or it is a NaN and the state is not. */
#pragma unroll
  for (uint i = 0; i < K; i++)
    if (i < n) {
      const T t = as_type<T>(y[i]);
      const uint p = p0 + i;
      bool take;
      if (!has) take = true;
      else {
        const int o = c_order(a, t);
        const bool an = o & 1, bn = o & 2;
        const bool b_first = rk == NX_LOOP_ARG_MAX ? (o & 8) : (o & 4);
        const bool a_first = rk == NX_LOOP_ARG_MAX ? (o & 4) : (o & 8);
        if (an || bn) take = an && bn ? p < at : bn;
        else if (b_first) take = true;
        else if (a_first) take = false;
        else take = p < at;
      }
      if (take) {
        a = t;
        at = p;
      }
      has = 1;
      y[i] = as_type<uint>(a);
      x[i] = at;
    }
}

/* scan_chain of a whole block of K terms where [plain] at a float Sum or
   Prod (a Prod's state holding a term): an unpredicated loop of plain
   combines. */
template <class T, uint K, int RK>
__attribute__((always_inline)) static inline void
block_chain(bool plain, thread T &a, thread uint &has, thread uint &at,
            thread uint *y, thread uint *x, uint n, uint p0) {
  if ((RK == NX_LOOP_SUM || RK == NX_LOOP_PROD) && plain && n == K &&
      (RK == NX_LOOP_SUM || has)) {
#pragma unroll
    for (uint i = 0; i < K; i++) {
      const T t = as_type<T>(y[i]);
      a = RK == NX_LOOP_SUM ? plain_add(a, t) : plain_mul(a, t);
      y[i] = as_type<uint>(a);
    }
    has = 1;
    return;
  }
  scan_chain<T, K>(RK, false, a, has, at, y, x, n, p0);
}

/* A Monoid's combine of [a] then [b], and its identity, which every term
   keeps as it is under it: a Max's least key, a Min's greatest. */
template <class T> static inline T scan_op(int rk, T a, T b) {
  switch (rk) {
  case NX_LOOP_SUM: return c_add(a, b);
  case NX_LOOP_PROD: return c_mul(a, b);
  case NX_LOOP_MAX: return c_max(a, b);
  default: return c_min(a, b);
  }
}

template <class T> static inline T scan_identity(int rk);
template <> inline float scan_identity<float>(int rk) {
  return rk == NX_LOOP_MAX ? -INFINITY : INFINITY;
}
template <> inline int scan_identity<int>(int rk) {
  return rk == NX_LOOP_SUM    ? 0
         : rk == NX_LOOP_PROD ? 1
         : rk == NX_LOOP_MAX  ? int(0x80000000u)
                              : 0x7fffffff;
}
template <> inline uint scan_identity<uint>(int rk) {
  return rk == NX_LOOP_SUM    ? 0u
         : rk == NX_LOOP_PROD ? 1u
         : rk == NX_LOOP_MAX  ? 0u
                              : ~0u;
}

/* A step of a chunk's 16 terms over its 4 lanes, the calling lane [q]
   of them holding [y], 4 consecutive terms, [n] of them below the
   chunk's end, and the chunk's state [a]: each result into [y], and the
   state after the step into [a]. Every lane calls it. */
template <class T>
__attribute__((always_inline)) static inline void
scan_shuffled(int rk, uint q, uint l, thread T &a, thread uint *y, uint n) {
  const T id = scan_identity<T>(rk);
  T p[4];
  p[0] = n > 0 ? as_type<T>(y[0]) : id;
#pragma unroll
  for (uint i = 1; i < 4; i++)
    p[i] = scan_op(rk, p[i - 1], i < n ? as_type<T>(y[i]) : id);
  T s = p[3];
  T o = simd_shuffle_up(s, ushort(1));
  if (q >= 1) s = scan_op(rk, o, s);
  o = simd_shuffle_up(s, ushort(2));
  if (q >= 2) s = scan_op(rk, o, s);
  o = simd_shuffle_up(s, ushort(1));
  const T before = q >= 1 ? scan_op(rk, a, o) : a;
  EACH4 y[v] = as_type<uint>(scan_op(rk, before, p[v]));
  a = scan_op(rk, a, simd_shuffle(s, ushort(l | 3)));
}

/* Whether a stepping scan at carrier T by RK chains by shuffles. */
template <class T> constexpr bool shuffles(int rk) {
  return rk == NX_LOOP_MAX || rk == NX_LOOP_MIN ||
         (!metal::is_same<T, float>::value &&
          (rk == NX_LOOP_SUM || rk == NX_LOOP_PROD));
}

static inline bool shuffles_at(reduction r) {
  return r.ct == NX_LOOP_F32 ? shuffles<float>(r.rk) : shuffles<int>(r.rk);
}

/* Chunks */

/* A chunk: its unit, slice, first term and terms; [live] where it is
   one of the launch's. */
struct scan_chunk {
  uint u, slice, start, len;
  bool live;
};

/* The chunk of a stepping group's [u]. */
static inline scan_chunk scan_unit(thread const loop &c, uint u) {
  const uint chunks = uint(hd(c, NX_LOOP_SEGMENTS));
  const uint R = uint(hd(c, NX_LOOP_TERMS));
  scan_chunk k;
  k.u = u;
  k.live = u < uint(hd(c, NX_LOOP_OUTPUTS));
  k.slice = divide(u, hd(c, NX_SCAN_DIVISOR));
  k.start = (u - k.slice * chunks) * NX_LOOP_CHUNK;
  k.len = k.live ? metal::min(uint(NX_LOOP_CHUNK), R - k.start) : 0;
  return k;
}

/* The chunk of lane [g] of the slices' lanes, chunk g / slices of slice
   g mod slices. */
static inline scan_chunk scan_across(thread const loop &c, uint g) {
  const uint chunks = uint(hd(c, NX_LOOP_SEGMENTS));
  const uint slices = uint(hd(c, NX_SCAN_SLICES));
  const uint R = uint(hd(c, NX_LOOP_TERMS));
  scan_chunk k;
  k.live = g < uint(hd(c, NX_LOOP_OUTPUTS));
  const uint j = divide(g, hd(c, NX_SCAN_DIVISOR));
  k.slice = g - j * slices;
  k.u = k.slice * chunks + j;
  k.start = j * NX_LOOP_CHUNK;
  k.len = k.live ? metal::min(uint(NX_LOOP_CHUNK), R - k.start) : 0;
  return k;
}

/* The state chunk [k] starts the launch from, as scan_mode's. */
static inline st scan_start(thread const loop &c, reduction r, scan_chunk k,
                            uint T0) {
  if (!k.live || T0 >= k.len) return empty(r.rk);
  return hd(c, NX_LOOP_SEGMENTS) > 1 || T0 > 0
             ? load_work(work_at(c, NX_LOOP_TOTALS, k.u))
             : carried(c, r, k.slice);
}

/* The state [a], [has], [at] into chunk [k]'s total, where terms remain
   past the launch's [T0] + [span]. */
static inline void scan_leave(thread const loop &c, st s0, scan_chunk k,
                              uint T0, uint span, uint a, uint has,
                              uint at) {
  if (!k.live || T0 >= k.len || T0 + span >= k.len) return;
  st s = s0;
  s.v = held_of(a, 0);
  s.x = at;
  s.has = has;
  store_work(work_at(c, NX_LOOP_TOTALS, k.u), s);
}

/* The vote of a float Sum's or Prod's tile: whether none of the lane's
   terms [y] below [len] at [e0] and [e0] + [qstep] nor its state [s],
   where it [holds] one, is a NaN. */
static inline bool scan_finite(bool holds, uint has, float s,
                               thread const uint *y, uint e0, uint qstep,
                               uint len) {
  bool fin = !(holds && has && s != s);
  EACH8 {
    const uint ev = v < 4 ? e0 + v : e0 + qstep + v - 4;
    const float t = as_type<float>(y[v]);
    fin = fin && (ev >= len || t == t);
  }
  return fin;
}

/* loop_scan_direct */

/* A tile of stepping chunks at carrier T by RK: the lane's terms [y] at
   [e0] and [e0] + 16 of its chunk, the results into [y], an Arg's
   positions into [x]. The calling lane's state is chunk [k]'s, of its
   chain ([a], [has], [at]), where it holds one ([holds]); a staged
   group stages the tile in [tg]. Every lane calls it. */
template <class T, int RK>
__attribute__((always_inline)) static inline void
step_tile(uint l, scan_chunk k, bool holds, uint tile_at, uint e0, uint len,
          threadgroup uint *tg, thread uint &a, thread uint &has,
          thread uint &at, thread uint *y, thread uint *x) {
  T s = as_type<T>(a);
  const uint q = l & 3;
  if (shuffles<T>(RK)) {
    const uint e1 = e0 + 16;
    T b = has ? s : scan_identity<T>(RK);
    const uint n0 = len > e0 ? metal::min(4u, len - e0) : 0u;
    const uint n1 = len > e1 ? metal::min(4u, len - e1) : 0u;
    scan_shuffled<T>(RK, q, l, b, y, n0);
    scan_shuffled<T>(RK, q, l, b, y + 4, n1);
    has = has || len > tile_at;
    a = as_type<uint>(b);
    return;
  }
  /* Staged: row l / 4 takes the lane's quads; lane j < NX_SCAN_CHUNKS
     chains row j, of chunk [k]. */
  const bool arg = RK == NX_LOOP_ARG_MAX || RK == NX_LOOP_ARG_MIN;
  const bool plain =
      metal::is_same<T, float>::value && !arg &&
      simd_all(scan_finite(holds, has, as_type<float>(a), y, e0, 16, len));
  threadgroup uint *row = tg + (l / 4) * SCAN_ROW + 4 * q;
  threadgroup uint *pos = tg + NX_SCAN_CHUNKS * SCAN_ROW;
  EACH4 {
    row[v] = y[v];
    row[16 + v] = y[4 + v];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (holds) {
    threadgroup uint *mine = tg + l * SCAN_ROW;
    const uint n =
        k.len > tile_at ? metal::min(uint(NX_SCAN_TILE), k.len - tile_at) : 0u;
    if (plain && n == NX_SCAN_TILE && (RK == NX_LOOP_SUM || has)) {
      uint z[NX_SCAN_TILE];
#pragma unroll
      for (uint i = 0; i < NX_SCAN_TILE; i++) z[i] = mine[i];
#pragma unroll
      for (uint i = 0; i < NX_SCAN_TILE; i++) {
        const T t = as_type<T>(z[i]);
        s = RK == NX_LOOP_SUM ? plain_add(s, t) : plain_mul(s, t);
        z[i] = as_type<uint>(s);
      }
#pragma unroll
      for (uint i = 0; i < NX_SCAN_TILE; i++) mine[i] = z[i];
      has = 1;
    } else {
      _Pragma("clang loop unroll(disable)") for (uint b = 0; b < 4; b++) {
        uint z[8], w[8];
        EACH8 {
          z[v] = mine[8 * b + v];
          w[v] = 0;
        }
        const uint nb = n > 8 * b ? metal::min(8u, n - 8 * b) : 0u;
        scan_chain<T, 8>(RK, false, s, has, at, z, w, nb,
                         k.start + tile_at + 8 * b);
        EACH8 mine[8 * b + v] = z[v];
        if (arg) EACH8 pos[l * SCAN_ROW + 8 * b + v] = w[v];
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  EACH4 {
    y[v] = row[v];
    y[4 + v] = row[16 + v];
  }
  if (arg) {
    threadgroup uint *prow = pos + (row - tg);
    EACH4 {
      x[v] = prow[v];
      x[4 + v] = prow[16 + v];
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  a = as_type<uint>(s);
}

#define STEP_TILE(RK)                                                          \
  case RK:                                                                     \
    step_tile<T, RK>(l, k, holds, tile_at, e0, len, tg, a, has, at, y, x);     \
    return;

template <class T>
__attribute__((always_inline)) static inline void
step_tile_by(int rk, uint l, scan_chunk k, bool holds, uint tile_at, uint e0,
             uint len, threadgroup uint *tg, thread uint &a, thread uint &has,
             thread uint &at, thread uint *y, thread uint *x) {
  switch (rk) {
    STEP_TILE(NX_LOOP_SUM)
    STEP_TILE(NX_LOOP_PROD)
    STEP_TILE(NX_LOOP_MAX)
    STEP_TILE(NX_LOOP_MIN)
    STEP_TILE(NX_LOOP_ARG_MAX)
    STEP_TILE(NX_LOOP_ARG_MIN)
  }
}

/* The operands of a group's lanes: each slot, dtype and how, of the
   form's operand j, operand 0's slot past its count. */
struct scan_operands {
  scan_slot in[3];
  int dt[3];
  uint how[3];
  uint m;
};

static inline scan_operands scan_operands_of(thread const loop &c, u64 f,
                                             u64 L) {
  scan_operands o;
  o.m = uint(f >> NX_DIRECT_COUNT) & 3;
  for (uint j = 0; j < 3; j++) {
    constant u64 *d =
        operand(c, NX_LOOP_LOADS,
                j < o.m ? uint(f >> (NX_DIRECT_OPERANDS + 4 * j)) & 3 : 0u);
    o.in[j] = scan_slot_of(c, d, L);
    o.dt[j] = key_dtype(j);
    o.how[j] = direct_how(f, j);
  }
  return o;
}

/* The lane's operands' words at its two quads from term [e0] and [e1]. */
__attribute__((always_inline)) static inline void
scan_loads(thread const scan_operands &o, uint e0, uint e1, uint len,
           thread uint *r0, thread uint *r1, thread uint *r2) {
  scan_in(o.in[0], o.dt[0], o.how[0], e0, e1, len, r0);
  if (o.m > 1) scan_in(o.in[1], o.dt[1], o.how[1], e0, e1, len, r1);
  if (o.m > 2) scan_in(o.in[2], o.dt[2], o.how[2], e0, e1, len, r2);
}

/* A stepping group: NX_LOOP_RUNS tiles of each of its chunks from term
   NX_LOOP_SEGMENT; past a chunk's first term it starts from the state an
   earlier launch left in the chunk's total, and leaves its own there
   where terms remain, as scan_mode does. */
static inline void scan_direct(thread const loop &c, threadgroup uint *tg,
                               uint gid, uint l) {
  const reduction r = key_reduction();
  const u64 f = u64(fc_form);
  const uint g = uint(hd(c, NX_LOOP_FIRST)) + gid;
  const uint T0 = uint(hd(c, NX_LOOP_SEGMENT));
  const uint runs = uint(hd(c, NX_LOOP_RUNS));
  const uint R = uint(hd(c, NX_LOOP_TERMS));
  const bool staged = !shuffles_at(r);
  /* The chunk whose terms the lane loads and stores, and the one whose
     chain it holds. */
  const scan_chunk k = scan_unit(c, g * NX_SCAN_CHUNKS + l / 4);
  const bool holds = staged ? l < NX_SCAN_CHUNKS : k.live;
  const scan_chunk ck =
      staged ? scan_unit(c, g * NX_SCAN_CHUNKS + (l % NX_SCAN_CHUNKS)) : k;
  const st s0 = holds ? scan_start(c, r, ck, T0) : empty(r.rk);
  uint a = uint(s0.v.lo), has = s0.has, at = uint(s0.x);
  /* The lane's quads lie at [qoff] and [qoff] + 16 in a tile. */
  const uint qoff = 4 * (l & 3);
  const u64 L = u64(k.slice) * R + k.start;
  const scan_operands o = scan_operands_of(c, f, L);
  const scan_slot out = scan_slot_of(c, operand(c, NX_LOOP_DSTS, 0), L);
  const bool arg = r.rk == NX_LOOP_ARG_MAX || r.rk == NX_LOOP_ARG_MIN;
  const scan_slot outx =
      arg ? scan_slot_of(c, operand(c, NX_LOOP_DSTS, 1), L) : out;
  uint c0[8], c1[8], c2[8], n0[8], n1[8], n2[8];
  EACH8 {
    c1[v] = 0;
    c2[v] = 0;
    n0[v] = 0;
    n1[v] = 0;
    n2[v] = 0;
  }
  scan_loads(o, T0 + qoff, T0 + qoff + 16, k.len, c0, c1, c2);
  for (uint i = 0; i < runs; i++) {
    const uint tile_at = T0 + i * NX_SCAN_TILE, e = tile_at + qoff;
    if (i + 1 < runs) {
      const uint e2 = e + NX_SCAN_TILE;
      scan_loads(o, e2, e2 + 16, k.len, n0, n1, n2);
    }
    uint y[8] = {0, 0, 0, 0, 0, 0, 0, 0}, x[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    scan_terms(f, c0, c1, c2, y);
    switch (r.ct) {
    case NX_LOOP_F32:
      step_tile_by<float>(r.rk, l, ck, holds, tile_at, e, k.len, tg, a, has,
                          at, y, x);
      break;
    case NX_LOOP_I32:
      step_tile_by<int>(r.rk, l, ck, holds, tile_at, e, k.len, tg, a, has, at,
                        y, x);
      break;
    default:
      step_tile_by<uint>(r.rk, l, ck, holds, tile_at, e, k.len, tg, a, has,
                         at, y, x);
    }
    scan_quad_out(out, e, k.len, y);
    scan_quad_out(out, e + 16, k.len, y + 4);
    if (arg) {
      scan_positions_out(outx, e, k.len, x);
      scan_positions_out(outx, e + 16, k.len, x + 4);
    }
    EACH8 {
      c0[v] = n0[v];
      c1[v] = n1[v];
      c2[v] = n2[v];
    }
  }
  const bool leader = staged ? holds : (l & 3) == 0;
  if (leader) scan_leave(c, s0, ck, T0, runs * NX_SCAN_TILE, a, has, at);
}

[[kernel]] void loop_scan_direct(constant loop_words &w [[buffer(0)]],
                                 threadgroup uint *pl [[threadgroup(0)]],
                                 uint gid [[threadgroup_position_in_grid]],
                                 uint me [[thread_index_in_threadgroup]]) {
  scan_direct(loop_of(w, pl, me, 4, false), pl, gid, me);
}

/* loop_scan_cols */

/* A tile's chain at carrier T by RK of slice [mine]'s staged terms, [n]
   of them, at positions [p0] on, 8 at a time; an Arg's positions into
   [mpos]. */
template <class T, int RK>
__attribute__((always_inline)) static inline void
cols_chain(bool plain, threadgroup uint *mine, threadgroup uint *mpos,
           uint n, uint p0, thread uint &a, thread uint &has,
           thread uint &at) {
  T s = as_type<T>(a);
  _Pragma("clang loop unroll(disable)") for (uint b = 0;
                                             b < NX_SCAN_COLS_ROWS / 8; b++) {
    uint z[8], w[8];
    EACH8 {
      z[v] = mine[(8 * b + v) * 33];
      w[v] = 0;
    }
    const uint nb = n > 8 * b ? metal::min(8u, n - 8 * b) : 0u;
    block_chain<T, 8, RK>(plain, s, has, at, z, w, nb, p0 + 8 * b);
    EACH8 mine[(8 * b + v) * 33] = z[v];
    if (RK == NX_LOOP_ARG_MAX || RK == NX_LOOP_ARG_MIN)
      EACH8 mpos[(8 * b + v) * 33] = w[v];
  }
  a = as_type<uint>(s);
}

#define COLS_CHAIN(RK)                                                         \
  case RK:                                                                     \
    cols_chain<T, RK>(plain, mine, mpos, n, p0, a, has, at);                   \
    return;

template <class T>
__attribute__((always_inline)) static inline void
cols_chain_by(int rk, bool plain, threadgroup uint *mine,
              threadgroup uint *mpos, uint n, uint p0, thread uint &a,
              thread uint &has, thread uint &at) {
  switch (rk) {
    COLS_CHAIN(NX_LOOP_SUM)
    COLS_CHAIN(NX_LOOP_PROD)
    COLS_CHAIN(NX_LOOP_MAX)
    COLS_CHAIN(NX_LOOP_MIN)
    COLS_CHAIN(NX_LOOP_ARG_MAX)
    COLS_CHAIN(NX_LOOP_ARG_MIN)
  }
}

/* A slot of thread [r1]'s rows: its row r1 + 8 j of a tile is element j
   of the slot, 8 terms apart. */
static inline scan_slot rows_of(scan_slot s, uint r1) {
  s.p += r1 * s.st;
  s.st *= 8;
  s.vec = false;
  return s;
}

/* A cols group: NX_LOOP_RUNS tiles of each of its chunks from term
   NX_LOOP_SEGMENT, as scan_direct's. */
static inline void scan_cols(thread const loop &c, threadgroup uint *tg,
                             uint gid, uint me) {
  const reduction r = key_reduction();
  const u64 f = u64(fc_form);
  const uint g = uint(hd(c, NX_LOOP_FIRST)) + gid;
  const uint T0 = uint(hd(c, NX_LOOP_SEGMENT));
  const uint runs = uint(hd(c, NX_LOOP_RUNS));
  const uint R = uint(hd(c, NX_LOOP_TERMS));
  const uint col = me % NX_SCAN_THREADS, r1 = me / NX_SCAN_THREADS;
  const scan_chunk k = scan_across(c, g * NX_SCAN_THREADS + col);
  const bool holds = me < NX_SCAN_THREADS && k.live;
  const st s0 = holds ? scan_start(c, r, k, T0) : empty(r.rk);
  uint a = uint(s0.v.lo), has = s0.has, at = uint(s0.x);
  const u64 L = u64(k.slice) * R + k.start;
  scan_operands o = scan_operands_of(c, f, L);
  for (uint j = 0; j < 3; j++) o.in[j] = rows_of(o.in[j], r1);
  const scan_slot out =
      rows_of(scan_slot_of(c, operand(c, NX_LOOP_DSTS, 0), L), r1);
  const bool arg = r.rk == NX_LOOP_ARG_MAX || r.rk == NX_LOOP_ARG_MIN;
  const scan_slot outx =
      arg ? rows_of(scan_slot_of(c, operand(c, NX_LOOP_DSTS, 1), L), r1)
          : out;
  const bool sum =
      r.ct == NX_LOOP_F32 && (r.rk == NX_LOOP_SUM || r.rk == NX_LOOP_PROD);
  /* The thread's rows of the chunk, its elements of the slots. */
  const uint len = k.len > r1 ? (k.len - r1 + 7) / 8 : 0u;
  threadgroup uint *pos = tg + NX_SCAN_COLS_ROWS * 33;
  threadgroup uint *flags = pos + NX_SCAN_COLS_ROWS * 33;
  for (uint i = 0; i < runs; i++) {
    const uint t0 = T0 + i * NX_SCAN_COLS_ROWS, e = t0 / 8;
    uint c0[8], c1[8], c2[8], y[8], x[8];
    EACH8 {
      c1[v] = 0;
      c2[v] = 0;
      x[v] = 0;
    }
    scan_loads(o, e, e + 4, len, c0, c1, c2);
    scan_terms(f, c0, c1, c2, y);
    EACH8 tg[(r1 + 8 * v) * 33 + col] = y[v];
    if (sum)
      flags[me] = scan_finite(holds, has, as_type<float>(a), y, e, 4, len);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (holds) {
      /* The vote of the slice's 8 threads. */
      bool plain = sum;
      EACH8 plain = plain && flags[col + NX_SCAN_THREADS * v] != 0;
      const uint n =
          k.len > t0 ? metal::min(uint(NX_SCAN_COLS_ROWS), k.len - t0) : 0u;
      threadgroup uint *mine = tg + col, *mpos = pos + col;
      const uint p0 = k.start + t0;
      switch (r.ct) {
      case NX_LOOP_F32:
        cols_chain_by<float>(r.rk, plain, mine, mpos, n, p0, a, has, at);
        break;
      case NX_LOOP_I32:
        cols_chain_by<int>(r.rk, plain, mine, mpos, n, p0, a, has, at);
        break;
      default:
        cols_chain_by<uint>(r.rk, plain, mine, mpos, n, p0, a, has, at);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    EACH8 {
      y[v] = tg[(r1 + 8 * v) * 33 + col];
      if (arg) x[v] = pos[(r1 + 8 * v) * 33 + col];
    }
    scan_quad_out(out, e, len, y);
    scan_quad_out(out, e + 4, len, y + 4);
    if (arg) {
      scan_positions_out(outx, e, len, x);
      scan_positions_out(outx, e + 4, len, x + 4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (holds) scan_leave(c, s0, k, T0, runs * NX_SCAN_COLS_ROWS, a, has, at);
}

[[kernel]] void loop_scan_cols(constant loop_words &w [[buffer(0)]],
                               threadgroup uint *pl [[threadgroup(0)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint me [[thread_index_in_threadgroup]]) {
  scan_cols(loop_of(w, pl, me, 4, false), pl, gid, me);
}
