/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Attention (Nx_kernel.S.attention): each query row's softmax over its
   visible keys' scores, times their values, by blocks of NX_ATT_KEYS keys
   with a running maximum m, sum l and accumulator a per row
   (FlashAttention-2's forward, Dao 2023, arXiv 2307.08691, Algorithm 1).

   A unit is a lead index's key head, some of its group's query heads
   ([hg] at most) and some of their rows ([tr] at most): a tile of rows
   that share each block of keys and values. A group, of 8 warps or the fewer
   that hold a unit's rows, 16 a warp, takes a unit and NX_ATT_COLUMNS columns
   of o (64 in float64), and walks the unit's blocks, anchored at key 0, from
   the block holding its lead index's start up to its length, a key below the
   start absent:

     the blocks some row sees, by output 0's words of bits (below)
       --> per block: the keys present, absent where a table entry is out
           of range; each row's visible keys and its kept ones
       --> S = q k^T, times the scale; output 1 on the visible pairs
       --> m' = max (m, S); weights exp (s - m'); l = α l + Σ, fused,
           the sum in nx.cpu's eight lanes and their tree
       --> the weights of the visible pairs output 2 drops, 0
       --> a = α a + y, fused, y the block's p v from +0
     then o = a / l + 0 and lse = m + log l, or a part's (m, l, a)

   One kernel (run) computes a unit by lanes, 32 pairs of a block each, around a
   product that steps over them. Fused products (Fma) compute nx.cpu's
   arithmetic, so a row's bits are nx.cpu's: each score's in increasing
   dimension from +0, each block's values' in increasing key from +0. The matrix
   units (Mma, mma.sync m16n8k16) take float16 or bfloat16 q, k and v into
   float32, each weight rounded once to v's dtype for p v. Under both, a block
   whose values hold one that is not finite takes p v by fused products over
   each row's visible and kept pairs alone, so a value hidden from a row or
   dropped never reaches its o.

   Outputs 0 and 2 read no score, so attention_bits computes each first,
   one that is not true everywhere, over the axes it varies along: a 64-bit
   word a row and block, bit j its value at the block's key j. Heads, batch
   elements and rows that share a mask then share its words. Where a call's
   words pass the workspace attention.ml gives them, it cuts the call into
   bands of key heads and rows, each a launch of attention_bits for each output
   and one of the attention kernel, over the same words.

   The pair program runs on loop.cu's tape over NX_ATT_THREADS x V
   elements, the kinds NX_ATT_KINDS lists in line, its planes first in
   dynamic shared memory: the kernel fills
   the planes of the nodes the host gave (the score, coordinates, loads,
   or their bounds over a block's box), runs the tape and reads its result.
   A thread fills and reads its own elements alone, so a tape runs without
   barriers. Output 1's tape runs in the attention kernel, the others' in
   attention_bits.

   Parts: where the units are few, the keys are cut into parts of [pblocks]
   blocks; each part's (m, l, a) goes to the workspace, and merge combines
   them in part order as a block does. */

#ifndef NX_CUDA_ATTENTION_CU
#define NX_CUDA_ATTENTION_CU

#include <type_traits>

#include "loop.cu"

#define KEYS NX_ATT_KEYS
#define AT ((int)blockDim.x) /* NX_ATT_THREADS at most */

namespace att {

using nx_loop::held;
using nx_loop::word;

enum { HIDDEN, MIXED, SHOWN };

/* Words */

__device__ __forceinline__ const u64 *desc(const u64 *w, int f) {
  return w + w[f];
}

__device__ __forceinline__ const uint8_t *base(const u64 *w,
                                               const u64 *d) {
  return (const uint8_t *)w[NX_ATT_HEADER + (d[0] & 0xffff)];
}

__device__ __forceinline__ int dtype(const u64 *d) {
  return (int)((d[0] >> 16) & 0xff);
}

__device__ __forceinline__ int64_t stride(const u64 *d, int k) {
  return ((const int64_t *)d)[2 + k];
}

__device__ __forceinline__ int64_t hw(const u64 *w, int f) {
  return (int64_t)w[f];
}

/* Lead index [b]'s first position in the array of descriptor [d], whose
   first strides are the lead axes'. */
__device__ __forceinline__ int64_t lead_at(const u64 *w, const u64 *d,
                                        int64_t b) {
  int nl = (int)w[NX_ATT_NLEAD];
  const u64 *ext = w + w[NX_ATT_LEAD];
  int64_t at = (int64_t)d[1];
  for (int x = nl - 1; x > 0; x--) {
    int64_t e = (int64_t)ext[x], q = b / e;
    at += (b - q * e) * stride(d, x);
    b = q;
  }
  return nl > 0 ? at + b * stride(d, 0) : at;
}

/* Lead index [b]'s coordinate along lead axis [a]. */
__device__ __noinline__ int64_t lead_coord(const u64 *w, int64_t b,
                                           int a) {
  int nl = (int)w[NX_ATT_NLEAD];
  const u64 *ext = w + w[NX_ATT_LEAD];
  for (int x = nl - 1; x > a; x--) b /= (int64_t)ext[x];
  return a == 0 ? b : b % (int64_t)ext[a];
}

/* Elements */

/* Element [i] of [x], of the float dtype [dt], widened to A. */
template <class A>
__device__ __forceinline__ A rd(const void *x, int64_t i, int dt) {
  switch (dt) {
  case NX_FLOAT16: return (A)nx_f16_to_float(((const uint16_t *)x)[i]);
  case NX_BFLOAT16: return (A)nx_bf16_to_float(((const uint16_t *)x)[i]);
  case NX_FLOAT32: return (A)((const float *)x)[i];
  default: return (A)((const double *)x)[i];
  }
}

/* Whether a T holds the bits of an element of the float dtype [dt]. */
template <class T> __device__ __forceinline__ bool holds(int dt) {
  if (sizeof(T) == 2) return dt == NX_FLOAT16 || dt == NX_BFLOAT16;
  return dt == (sizeof(T) == 4 ? NX_FLOAT32 : NX_FLOAT64);
}

/* [x] rounded once into [dt], at element [i] of [o]. */
__device__ __noinline__ void wr(void *o, int64_t i, int dt, float x) {
  switch (dt) {
  case NX_FLOAT16: ((uint16_t *)o)[i] = nx_float_to_f16(x); break;
  case NX_BFLOAT16: ((uint16_t *)o)[i] = nx_float_to_bf16(x); break;
  default: ((float *)o)[i] = x;
  }
}

__device__ __noinline__ void wr(void *o, int64_t i, int dt, double x) {
  switch (dt) {
  case NX_FLOAT16: ((uint16_t *)o)[i] = (uint16_t)nx_double_to_bits(NX_FLOAT16, x); break;
  case NX_BFLOAT16: ((uint16_t *)o)[i] = (uint16_t)nx_double_to_bits(NX_BFLOAT16, x); break;
  case NX_FLOAT32: ((float *)o)[i] = (float)x; break;
  default: ((double *)o)[i] = x;
  }
}

/* Two float32 rounded once to nearest into float16 or, where BF, bfloat16,
   packed, x low: nx_float_to_f16's and nx_float_to_bf16's bits but a NaN's
   payload. */
template <bool BF>
__device__ __forceinline__ unsigned pack2(float x, float y) {
  unsigned d;
  if (BF) asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(y), "f"(x));
  else asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(y), "f"(x));
  return d;
}

/* The greatest of a and b, a NaN where either is. */
__device__ __forceinline__ float greatest(float a, float b) {
  float d;
  asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ double greatest(double a, double b) {
  if (a != a || b != b) return a + b;
  return b > a ? b : a;
}

__device__ __forceinline__ float exp_(float x) { return nx_exp_f32(x); }
__device__ __forceinline__ double exp_(double x) { return nx_exp_f64(x); }
__device__ __forceinline__ float log_(float x) { return nx_log_f32(x); }
__device__ __forceinline__ double log_(double x) { return nx_log_f64(x); }
__device__ __forceinline__ float fma_(float a, float b, float c) {
  return fmaf(a, b, c);
}
__device__ __forceinline__ double fma_(double a, double b, double c) {
  return fma(a, b, c);
}

/* Units */

/* A unit: its lead index, key head, first head and row, its heads and
   rows of a head, its rows in all, its lead index's start and length, and
   the lead positions of k, v and the table's row. */
typedef struct {
  int64_t b, kh, h0, i0, start, len;
  int nh, nt, rows;
  int64_t ka, va, ta;
} unit;

/* Lead index [b]'s entry of the bound at header word [f], within
   [0, tk]. */
__device__ __forceinline__ int64_t bound_of(const u64 *w, int f, int64_t b) {
  const u64 *d = desc(w, f);
  int64_t x = ((const int64_t *)base(w, d))[lead_at(w, d, b)];
  int64_t tk = hw(w, NX_ATT_TK);
  return x < 0 ? 0 : x > tk ? tk : x;
}

/* Unit [u] of the launch's band, the heaviest rows first, as a causal mask
   leaves them. */
__device__ __forceinline__ unit unit_of(const u64 *w, int64_t u) {
  unit c;
  int64_t tiles = hw(w, NX_ATT_TILES), chunks = hw(w, NX_ATT_CHUNKS);
  int64_t hk = hw(w, NX_ATT_HK), g = hw(w, NX_ATT_HQ) / hk;
  int64_t hg = hw(w, NX_ATT_HG), tr = hw(w, NX_ATT_TR), tq = hw(w, NX_ATT_TQ);
  int64_t tile = tiles - 1 - u % tiles, rest = u / tiles;
  int64_t chunk = rest % chunks;
  rest = hw(w, NX_ATT_HEAD) + rest / chunks;
  c.kh = rest % hk;
  c.b = rest / hk;
  c.h0 = c.kh * g + chunk * hg;
  c.i0 = hw(w, NX_ATT_ROW) + tile * tr;
  c.nh = (int)(g - chunk * hg < hg ? g - chunk * hg : hg);
  c.nt = (int)(tq - c.i0 < tr ? tq - c.i0 : tr);
  c.rows = c.nh * c.nt;
  c.len = w[NX_ATT_LENGTHS] ? bound_of(w, NX_ATT_LENGTHS, c.b) : hw(w, NX_ATT_TK);
  c.start = w[NX_ATT_STARTS] ? bound_of(w, NX_ATT_STARTS, c.b) : 0;
  if (w[NX_ATT_PAGE] == 0) {
    c.ka = lead_at(w, desc(w, NX_ATT_K), c.b);
    c.va = lead_at(w, desc(w, NX_ATT_VALUES), c.b);
    c.ta = 0;
  } else {
    c.ka = (int64_t)desc(w, NX_ATT_K)[1];
    c.va = (int64_t)desc(w, NX_ATT_VALUES)[1];
    const u64 *tb = desc(w, NX_ATT_TABLE);
    if (!w[NX_ATT_ROWS]) {
      c.ta = lead_at(w, tb, c.b);
    } else {
      /* The row is compared with the table's rows before it scales a
         stride; one outside them leaves the unit no key. */
      const u64 *d = desc(w, NX_ATT_ROWS);
      int64_t r = ((const int64_t *)base(w, d))[lead_at(w, d, c.b)];
      bool in = r >= 0 && r < hw(w, NX_ATT_N);
      c.ta = in ? (int64_t)tb[1] + r * stride(tb, 0) : 0;
      if (!in) c.len = 0;
    }
  }
  return c;
}

/* The positions of a unit's rows in an array: of row [r], by its head and its
   row of that head. */
struct rows {
  int64_t at, head, row;
  int nt;

  __device__ __forceinline__ int64_t operator()(int r) const {
    const int h = r < nt ? 0 : r / nt;
    return at + h * head + (r - h * nt) * row;
  }
};

/* Those of the array at header word [f], whose strides past the lead axes' are
   the heads' and the rows'. */
__device__ __forceinline__ rows rows_of(const u64 *w, const unit &c, int f) {
  const u64 *d = desc(w, f);
  const int nl = (int)w[NX_ATT_NLEAD];
  const int64_t sh = stride(d, nl), si = stride(d, nl + 1);
  return {lead_at(w, d, c.b) + c.h0 * sh + c.i0 * si, sh, si, c.nt};
}

/* Key [t] of the unit: its first elements in k and v, or -1 where it lies
   below the start or its table entry is outside [0, pages). A key below
   the start reads nothing, its table entry included. */
__device__ __forceinline__ void key_at(const u64 *w, const unit &c,
                                    int64_t t, int64_t *ko, int64_t *vo) {
  const u64 *k = desc(w, NX_ATT_K), *v = desc(w, NX_ATT_VALUES);
  int64_t page = hw(w, NX_ATT_PAGE);
  if (t < c.start) {
    *ko = *vo = -1;
    return;
  }
  if (page == 0) {
    int nl = (int)w[NX_ATT_NLEAD];
    *ko = c.ka + c.kh * stride(k, nl) + t * stride(k, nl + 1);
    *vo = c.va + c.kh * stride(v, nl) + t * stride(v, nl + 1);
    return;
  }
  const u64 *tb = desc(w, NX_ATT_TABLE);
  /* the table's pages' axis: its last, after the lead axes or its rows */
  int pa = w[NX_ATT_ROWS] ? 1 : (int)w[NX_ATT_NLEAD];
  int64_t e = ((const int64_t *)base(w, tb))[c.ta + t / page * stride(tb, pa)];
  if (e < 0 || e >= hw(w, NX_ATT_PAGES)) {
    *ko = *vo = -1;
    return;
  }
  int64_t s = t % page;
  *ko = c.ka + e * stride(k, 0) + c.kh * stride(k, 1) + s * stride(k, 2);
  *vo = c.va + e * stride(v, 0) + c.kh * stride(v, 1) + s * stride(v, 2);
}

/* The dimension's stride of k or v. */
__device__ __forceinline__ int64_t dim_stride(const u64 *w, int f) {
  return stride(desc(w, f), w[NX_ATT_PAGE] ? 3 : (int)w[NX_ATT_NLEAD] + 2);
}

/* Tapes */

/* [x] held of [from] cast into [to], both of float32, float64, int64 and
   bool, as loop.cu's cast stores it. */
__device__ __forceinline__ held cast_in(int from, int to, held x) {
  if (from == to) return x;
  bool integer = from == NX_INT64 || from == NX_BOOL;
  int64_t s = from == NX_BOOL ? (int64_t)(x.lo != 0) : (int64_t)x.lo;
  double f = from == NX_FLOAT64 ? __longlong_as_double((long long)x.lo)
                                : (double)__uint_as_float((uint32_t)x.lo);
  held r = {0, 0};
  switch (to) {
  case NX_BOOL: r.lo = integer ? s != 0 : f != 0; break;
  case NX_FLOAT64:
    r.lo = (u64)__double_as_longlong(integer ? (double)s : f);
    break;
  case NX_FLOAT32: r.lo = __float_as_uint(integer ? (float)s : (float)f); break;
  default: r.lo = integer ? (u64)s : (u64)nx_double_to_bits(NX_INT64, f);
  }
  return r;
}

#define ATT_DO_1(S, T, n) put<T>(E, d, i, nx_##n##_##S(get<T>(E, a, i)))
#define ATT_DO_2(S, T, n)                                                      \
  put<T>(E, d, i, nx_##n##_##S(get<T>(E, a, i), get<T>(E, b, i)))
#define ATT_DO_C(S, T, n)                                                      \
  word(E, d, i) = nx_##n##_##S(get<T>(E, a, i), get<T>(E, b, i)) != 0
#define ATT_CASE(S, T, A, U, n)                                                \
  case NX_ATT_OP(S, A, U): ATT_DO_##A(S, T, n); break;

/* Runs the tape of the words w[f] on, w[f + 1] of them, over the thread's
   [V] elements of [E], an element at a time: the kinds NX_ATT_KINDS lists,
   constants, casts among float32, float64, int64 and bool, selections of one
   or two words and truths, each in line, as loop.cu runs them. The host lowers a
   program to no other instruction here, nor to a load, a coordinate or a
   store: the kernel gives their planes. */
__device__ __noinline__ void tape(const u64 *w, int E, int V, int f) {
  using namespace nx_loop;
  const int from = (int)w[f], end = from + (int)w[f + 1];
  for (int at = from; at < end; at++) {
    u64 x = w[at];
    int op = (int)(x & 0xffff), d = (int)((x >> 16) & 0xfff);
    int a = (int)((x >> 28) & 0xfff), b = (int)((x >> 40) & 0xfff);
    int c = (int)((x >> 52) & 0xfff);
    for (int v = 0; v < V; v++) {
      int i = v * AT + threadIdx.x;
      switch (op) {
        NX_ATT_KINDS(ATT_CASE)
      case NX_LOOP_CONST: put_held(E, d, i, b, held{w[at + 1], w[at + 2]}); break;
      case NX_LOOP_CAST:
        put_held(E, d, i, words_of(c), cast_in(b, c, get_held(E, a, i, words_of(b))));
        break;
      case NX_LOOP_WHERE1:
        word(E, d, i) = word(E, a, i) != 0 ? word(E, b, i) : word(E, c, i);
        break;
      case NX_LOOP_WHERE2:
        put64(E, d, i, word(E, a, i) != 0 ? get64(E, b, i) : get64(E, c, i));
        break;
      case NX_LOOP_TRUTH: word(E, d, i) = word(E, a, i) != 0; break;
      }
    }
    if (op == NX_LOOP_CONST) at += 2;
  }
}

#undef ATT_DO_1
#undef ATT_DO_2
#undef ATT_DO_C
#undef ATT_CASE

/* A thread's element slot [v] of a run of V elements a thread. */
__device__ __forceinline__ int slot(int v) { return v * AT + threadIdx.x; }

/* Load [k]'s element at head [h], row [i] and key [j] of the unit. */
__device__ __noinline__ held load_at(const u64 *w, int k, const unit &c,
                                     int64_t h, int64_t i, int64_t j) {
  const u64 *d = w + w[w[NX_ATT_LOADS] + k];
  int nl = (int)w[NX_ATT_NLEAD];
  int64_t at = lead_at(w, d, c.b) + h * stride(d, nl) + i * stride(d, nl + 1) +
               j * stride(d, nl + 2);
  return nx_loop::read(base(w, d), at, dtype(d));
}

/* The planes of the table at word [g] for the pair (h, i, j) of the unit
   at element [e] of a tape of E elements, with the score [x]. */
template <class A>
__device__ __noinline__ void give(const u64 *w, int g, int E, int e,
                                  const unit &c, int64_t h, int64_t i,
                                  int64_t j, A x) {
  int nl = (int)w[NX_ATT_NLEAD], n = (int)w[g];
  for (int k = 1; k <= n; k++) {
    u64 t = w[g + k];
    int kind = (int)(t & 0xff), x8 = (int)((t >> 8) & 0xffffff);
    int pl = (int)(t >> 32);
    switch (kind) {
    case NX_ATT_GIVE_SCORE: nx_loop::put<A>(E, pl, e, x); break;
    case NX_ATT_GIVE_COORD: {
      int64_t y = x8 < nl ? lead_coord(w, c.b, x8)
                  : x8 == nl ? h : x8 == nl + 1 ? i : j;
      nx_loop::put<int64_t>(E, pl, e, y);
      break;
    }
    case NX_ATT_GIVE_LOAD: {
      const u64 *d = w + w[w[NX_ATT_LOADS] + x8];
      nx_loop::put_held(E, pl, e, nx_loop::words_of(dtype(d)),
                        load_at(w, x8, c, h, i, j));
      break;
    }
    }
  }
}

/* Whether held [a] of the integer or boolean dtype [dt] comes before [b]
   in its order. */
__device__ __forceinline__ bool before(int dt, held a, held b) {
  if (!nx_loop::is_signed(dt)) return a.lo < b.lo;
  if (dt == NX_INT64) return (int64_t)a.lo < (int64_t)b.lo;
  return (int32_t)(uint32_t)a.lo < (int32_t)(uint32_t)b.lo;
}

/* The least or the greatest held value of the integer or boolean [dt]. */
__device__ held end_of(int dt, bool greatest) {
  int bits = nx_loop::bits_of(dt);
  held h = {0, 0};
  if (nx_loop::is_bool(dt)) h.lo = greatest;
  else if (!nx_loop::is_signed(dt))
    h.lo = !greatest ? 0 : bits == 64 ? ~0ull : (1ull << bits) - 1;
  else if (bits == 64) h.lo = greatest ? (uint64_t)INT64_MAX : (uint64_t)INT64_MIN;
  else {
    int32_t m = (int32_t)((1u << (bits - 1)) - 1);
    h.lo = (uint32_t)(greatest ? m : -m - 1);
  }
  return h;
}

/* Load [k]'s least or greatest element over the box of the unit's rows
   and the keys [j0, j0 + nk): over the positions its strides reach, or
   its dtype's end past NX_ATT_BOX of them. */
__device__ held load_end(const u64 *w, int k, const unit &c, int64_t j0,
                         int nk, bool greatest) {
  const u64 *d = w + w[w[NX_ATT_LOADS] + k];
  int nl = (int)w[NX_ATT_NLEAD], dt = dtype(d);
  int nh = stride(d, nl) ? c.nh : 1, nt = stride(d, nl + 1) ? c.nt : 1;
  int nj = stride(d, nl + 2) ? nk : 1;
  if ((int64_t)nh * nt * nj > NX_ATT_BOX) return end_of(dt, greatest);
  held best = end_of(dt, !greatest);
  for (int a = 0; a < nh; a++)
    for (int b = 0; b < nt; b++)
      for (int e = 0; e < nj; e++) {
        held x = load_at(w, k, c, c.h0 + a, c.i0 + b, j0 + e);
        if (greatest ? before(dt, best, x) : before(dt, x, best)) best = x;
      }
  return best;
}

/* The ranges' planes at element [e] for the box of the unit's rows and
   the keys [j0, j0 + nk). */
__device__ __noinline__ void give_box(const u64 *w, int E, int e,
                                      const unit &c, int64_t j0, int nk) {
  int g = (int)w[NX_ATT_RANGES_GIVEN];
  int nl = (int)w[NX_ATT_NLEAD], n = (int)w[g];
  for (int k = 1; k <= n; k++) {
    u64 t = w[g + k];
    int kind = (int)(t & 0xff), x8 = (int)((t >> 8) & 0xffffff);
    int pl = (int)(t >> 32);
    bool hi = kind == NX_ATT_GIVE_COORD_HI || kind == NX_ATT_GIVE_LOAD_HI;
    if (kind == NX_ATT_GIVE_COORD_LO || kind == NX_ATT_GIVE_COORD_HI) {
      int64_t y = x8 < nl       ? lead_coord(w, c.b, x8)
                  : x8 == nl     ? c.h0 + (hi ? c.nh - 1 : 0)
                  : x8 == nl + 1 ? c.i0 + (hi ? c.nt - 1 : 0)
                                 : j0 + (hi ? nk - 1 : 0);
      nx_loop::put<int64_t>(E, pl, e, y);
    } else {
      const u64 *d = w + w[w[NX_ATT_LOADS] + x8];
      nx_loop::put_held(E, pl, e, nx_loop::words_of(dtype(d)),
                        load_end(w, x8, c, j0, nk, hi));
    }
  }
}

/* Bits */

/* The tape's output on the pairs of the program's loop, of the extents of
   its header, into words. A group takes a lead index's head, NX_ATT_BIT_ROWS
   rows and a run of 64 blocks: the output's ranges over each block's box,
   where the launch has them, class the blocks, and the tape runs on the
   mixed ones alone, a warp on 32 keys of a row, whose ballot is half a
   word. */
__device__ void bits(const u64 *w) {
  extern __shared__ __align__(16) unsigned char smem[];
  constexpr int ROWS = NX_ATT_BIT_ROWS, RUN = NX_ATT_CLASS_RUN;
  uint8_t *CLS = smem + (size_t)w[NX_ATT_SHARED];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int V = (int)w[NX_ATT_V], E = V * AT, out = (int)w[NX_ATT_TAPE_OUT];
  const bool ranges = w[NX_ATT_FLAGS] & NX_ATT_RANGES;
  u64 *const words = (u64 *)base(w, desc(w, NX_ATT_BITS));
  const int64_t tk = hw(w, NX_ATT_TK), runs = hw(w, NX_ATT_RUNS);
  const int64_t hq = hw(w, NX_ATT_HQ), tiles = hw(w, NX_ATT_TILES);
  for (int64_t u = blockIdx.x; u < hw(w, NX_ATT_UNITS); u += gridDim.x) {
    unit c;
    const int64_t b0 = u % runs * RUN, t = u / runs;
    const int64_t head = hw(w, NX_ATT_HEAD) + t / tiles;
    c.i0 = hw(w, NX_ATT_ROW) + t % tiles * ROWS;
    c.h0 = head % hq;
    c.b = head / hq;
    c.nh = 1;
    c.rows = c.nt = (int)(hw(w, NX_ATT_TQ) - c.i0 < ROWS ? hw(w, NX_ATT_TQ) - c.i0 : ROWS);
    const rows at = rows_of(w, c, NX_ATT_BITS);
    const int64_t left = (tk - b0 * KEYS + KEYS - 1) / KEYS;
    const int nb = (int)(left < RUN ? left : RUN);
    __syncthreads(); /* the previous unit's readers of CLS are done */
    if (ranges && tid < RUN) {
      const int64_t j0 = (b0 + tid) * KEYS;
      if (tid < nb)
        give_box(w, RUN, tid, c, j0, (int)(tk - j0 < KEYS ? tk - j0 : KEYS));
      tape(w, RUN, 1, NX_ATT_RANGES_AT);
      const int lo = (int)w[NX_ATT_RANGES_LO], hi = (int)w[NX_ATT_RANGES_HI];
      CLS[tid] = word(RUN, lo, tid) ? SHOWN : word(RUN, hi, tid) ? MIXED : HIDDEN;
    } else if (tid < RUN) {
      CLS[tid] = MIXED;
    }
    __syncthreads();
    for (int e = tid; e < ROWS * nb; e += AT) {
      const int r = e % ROWS, x = e / ROWS;
      if (r < c.rows && CLS[x] != MIXED)
        words[at(r) + b0 + x] = CLS[x] == SHOWN ? ~0ull : 0ull;
    }
    for (int x = 0; x < nb; x++) {
      if (CLS[x] != MIXED) continue;
      const int64_t j0 = (b0 + x) * KEYS;
      for (int h0 = warp; h0 < 2 * c.rows; h0 += 8 * V) {
        for (int v = 0; v < V; v++) {
          const int h = h0 + 8 * v, j = h % 2 * 32 + lane;
          if (h < 2 * c.rows && j0 + j < tk)
            give<float>(w, (int)w[NX_ATT_TAPE_GIVEN], E, slot(v), c, c.h0,
                        c.i0 + h / 2, j0 + j, 0.f);
        }
        tape(w, E, V, NX_ATT_TAPE_AT);
        for (int v = 0; v < V; v++) {
          const int h = h0 + 8 * v;
          const uint32_t m = __ballot_sync(
              0xffffffff, j0 + h % 2 * 32 + lane < tk && word(E, out, slot(v)));
          if (lane == 0 && h < 2 * c.rows)
            ((uint32_t *)(words + at(h / 2) + b0 + x))[h % 2] = m;
        }
      }
    }
  }
}

/* The words of a unit's row of the bits at header word [f], block 0's first:
   null where the launch has none, and past the unit's rows. */
struct row_bits {
  const u64 *x;
  rows at;
  int n;

  __device__ __forceinline__ row_bits(const u64 *w, const unit &c, int f)
      : x(w[f] ? (const u64 *)base(w, desc(w, f)) : nullptr), n(c.rows) {
    if (x) at = rows_of(w, c, f);
  }

  __device__ __forceinline__ const u64 *operator()(int r) const {
    return x && r < n ? x + at(r) : nullptr;
  }
};

/* The unit's blocks that some row sees by output 0's words, in order:
   next (x) is the first from x, or [end]. Every thread of the group calls
   it, with x increasing by one past the last answer, or from [first]. It
   reads 64 blocks' words at once, and [S], 8 shared words, holds nothing
   between calls. */
struct blocks {
  int first, end;
  u64 map;

  __device__ __noinline__ u64 seen(const u64 *w, const unit &c, int x,
                                   u64 *S) const {
    const int r = threadIdx.x / 2; /* two threads a row */
    u64 m = 0;
    if (r < c.rows) {
      const u64 *a = row_bits(w, c, NX_ATT_BITS)(r);
      for (int j = threadIdx.x % 2; j < 64 && x + j < end; j += 2)
        m |= (u64)(a[x + j] != 0) << j;
    }
    __syncthreads(); /* the last call's readers of S are done */
    const u64 lo = __reduce_or_sync(0xffffffff, (unsigned)m);
    const u64 hi = __reduce_or_sync(0xffffffff, (unsigned)(m >> 32));
    if (threadIdx.x % 32 == 0) S[threadIdx.x / 32] = lo | hi << 32;
    __syncthreads();
    m = 0;
    for (int i = 0; i < AT / 32; i++) m |= S[i];
    return m;
  }

  __device__ __forceinline__ int next(const u64 *w, const unit &c, int x,
                                      u64 *S) {
    if (!w[NX_ATT_BITS]) return x < end ? x : end;
    for (; x < end; x += 64 - (x - first) % 64) {
      if ((x - first) % 64 == 0) map = seen(w, c, x, S);
      const u64 rest = map >> ((x - first) % 64);
      if (rest) return x + __ffsll(rest) - 1;
    }
    return end;
  }
};

/* The block [j0, j0 + 64)'s keys that are present, a bit a key. */
__device__ __noinline__ u64 present_paged(const u64 *w, const unit &c,
                                          int64_t j0) {
  const int lane = threadIdx.x % 32;
  int64_t k0 = -1, k1 = -1, v;
  if (j0 + lane < c.len) key_at(w, c, j0 + lane, &k0, &v);
  if (j0 + 32 + lane < c.len) key_at(w, c, j0 + 32 + lane, &k1, &v);
  return __ballot_sync(0xffffffff, k0 >= 0) |
         (u64)__ballot_sync(0xffffffff, k1 >= 0) << 32;
}

/* With [PAGED] false, of dense keys. */
template <bool PAGED>
__device__ __forceinline__ u64 present(const u64 *w, const unit &c,
                                       int64_t j0) {
  if (PAGED && w[NX_ATT_PAGE]) return present_paged(w, c, j0);
  const int64_t lo = c.start - j0, hi = c.len - j0;
  return (hi >= KEYS ? ~0ull : (1ull << hi) - 1) &
         (lo <= 0 ? ~0ull : lo >= KEYS ? 0ull : ~0ull << lo);
}

/* Output 1 of the pairs of a thread's [n] scores x[], at most
   NX_ATT_MOST_V, at element slots 0 to n - 1 of rows rr[] and keys jj[],
   in place: one run of the tape. A pair of key -1 takes no part. In line,
   its slots unrolled, so that x[] stays in its caller's registers. */
template <class A>
__device__ __forceinline__ void rescore(const u64 *w, const unit &c, int n,
                                        A *x, const int *rr,
                                        const int64_t *jj) {
  int V = (int)w[NX_ATT_V], E = V * AT, out = (int)w[NX_ATT_TAPE_OUT];
  int g = (int)w[NX_ATT_TAPE_GIVEN];
#pragma unroll
  for (int v = 0; v < NX_ATT_MOST_V; v++)
    if (v < n && jj[v] >= 0)
      give<A>(w, g, E, slot(v), c, c.h0 + rr[v] / c.nt, c.i0 + rr[v] % c.nt,
              jj[v], x[v]);
  tape(w, E, n, NX_ATT_TAPE_AT);
#pragma unroll
  for (int v = 0; v < NX_ATT_MOST_V; v++)
    if (v < n && jj[v] >= 0) x[v] = nx_loop::get<A>(E, out, slot(v));
}

/* Where the unit's rows put their results: o, of dtype [dt] and [step] between
   columns, and lse; or, [dt] being -1, this part's states in the workspace, a
   row's m, l then a. */
template <class A> struct results {
  rows o, lse;
  void *x;
  A *y;
  int64_t step;
  int dt;

  __device__ __forceinline__ results(const u64 *w, const unit &c) {
    const int nl = (int)w[NX_ATT_NLEAD];
    if (w[NX_ATT_PARTS] > 1) {
      const int64_t hq = hw(w, NX_ATT_HQ), tq = hw(w, NX_ATT_TQ);
      const int64_t n = hw(w, NX_ATT_DV) + 2, z = blockIdx.z;
      const int64_t at = ((z * hw(w, NX_ATT_B) + c.b) * hq + c.h0) * tq + c.i0;
      x = y = (A *)w[NX_ATT_HEADER + w[NX_ATT_WORK]];
      lse = {at * n, tq * n, n, c.nt};
      o = lse, o.at += 2, step = 1, dt = -1;
      return;
    }
    x = (void *)base(w, desc(w, NX_ATT_O));
    y = (A *)base(w, desc(w, NX_ATT_LSE));
    o = rows_of(w, c, NX_ATT_O), lse = rows_of(w, c, NX_ATT_LSE);
    step = stride(desc(w, NX_ATT_O), nl + 2), dt = (int)((w[NX_ATT_DT] >> 8) & 0xff);
  }

  /* Column [col] of the row at [at] in o, from its a and l. */
  __device__ __forceinline__ void put_o(int64_t at, int64_t col, A a, A l) const {
    if (dt < 0) ((A *)x)[at + col] = a;
    else wr(x, at + col * step, dt, l == 0 ? (A)0 : a / l + (A)0);
  }

  __device__ __forceinline__ void put_lse(int r, A m, A l) const {
    A *p = y + lse(r);
    if (dt < 0) p[0] = m, p[1] = l;
    else *p = l == 0 ? (A)-INFINITY : m == (A)INFINITY ? m : m + log_(l);
  }
};

/* The element of the unit's row [r] and key [j] in the scores
   (NX_ATT_SCORES). */
__device__ __forceinline__ int64_t score_at(const u64 *w, const unit &c,
                                            int r, int64_t j) {
  int64_t hq = hw(w, NX_ATT_HQ), tq = hw(w, NX_ATT_TQ);
  return ((c.b * hq + c.h0 + r / c.nt) * tq + c.i0 + r % c.nt) *
             hw(w, NX_ATT_TK) + j;
}

/* The keys' blocks of the group's part: [*kb0, *kb1). */
__device__ __forceinline__ void part_blocks(const u64 *w, int64_t *kb0,
                                            int64_t *kb1) {
  int64_t nblk = (hw(w, NX_ATT_TK) + KEYS - 1) / KEYS;
  *kb0 = w[NX_ATT_PARTS] > 1 ? blockIdx.z * hw(w, NX_ATT_PBLOCKS) : 0;
  *kb1 = w[NX_ATT_PARTS] > 1 ? *kb0 + hw(w, NX_ATT_PBLOCKS) : nblk;
}

/* The unit's first block of the part from [kb0]: the one holding its
   start where that lies past [kb0]. Blocks stay anchored at key 0 and a
   part keeps its blocks, so that starts at most 0 keep every bit. */
__device__ __forceinline__ int64_t first_block(const unit &c, int64_t kb0) {
  int64_t s = c.start / KEYS;
  return s > kb0 ? s : kb0;
}

/* The parts' states merged in order, a thread an element of o (and the
   row's lse at column dv): mx = max, α = exp (m - mx), β = exp (m_p - mx),
   l = l α + l_p β, a = fma (β, a_p, α a), a sum where mx = -inf. */
template <class A> __device__ void merge(const u64 *w) {
  int64_t hq = hw(w, NX_ATT_HQ), tq = hw(w, NX_ATT_TQ), dv = hw(w, NX_ATT_DV);
  int64_t rows = hw(w, NX_ATT_B) * hq * tq, width = dv + 1;
  int parts = (int)w[NX_ATT_PARTS], nl = (int)w[NX_ATT_NLEAD];
  int odt = (int)((w[NX_ATT_DT] >> 8) & 0xff);
  const A *ws = (const A *)w[NX_ATT_HEADER + w[NX_ATT_WORK]];
  const u64 *od = desc(w, NX_ATT_O), *ld = desc(w, NX_ATT_LSE);
  int64_t step = (int64_t)gridDim.x * blockDim.x;
  for (int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       t < rows * width; t += step) {
    int64_t R = t / width, col = t % width;
    int64_t part = rows * (dv + 2);
    A m = ws[R * (dv + 2)], l = ws[R * (dv + 2) + 1];
    A a = col < dv ? ws[R * (dv + 2) + 2 + col] : (A)0;
    for (int z = 1; z < parts; z++) {
      const A *y = ws + z * part + R * (dv + 2);
      A ym = y[0], yl = y[1], ya = col < dv ? y[2 + col] : (A)0;
      A mx = greatest(m, ym);
      if (mx == (A)-INFINITY) {
        a = a + ya;
        continue;
      }
      A al = exp_(m - mx), be = exp_(ym - mx);
      A t1 = l * al, t2 = yl * be;
      l = t1 + t2;
      m = mx;
      A aa = al != 1 ? a * al : a;
      a = fma_(be, ya, aa);
    }
    int64_t i = R % tq, h = R / tq % hq, b = R / tq / hq;
    if (col < dv) {
      int64_t at = lead_at(w, od, b) + h * stride(od, nl) + i * stride(od, nl + 1) +
                   col * stride(od, nl + 2);
      wr((void *)base(w, od), at, odt, l == 0 ? (A)0 : a / l + (A)0);
    } else {
      int64_t at = lead_at(w, ld, b) + h * stride(ld, nl) + i * stride(ld, nl + 1);
      ((A *)base(w, ld))[at] =
          l == 0 ? (A)-INFINITY : m == (A)INFINITY ? m : m + log_(l);
    }
  }
}

/* The products

   A warp holds 16 rows of the unit, and each of its lanes, for each of eight
   tiles of 8 columns of a product, four elements: L columns of 4 / L rows. A
   lane's columns of tile n of q k^T are keys 8 n + L c + i, i below L, c its
   place among the 8 / L lanes of a row. A product P gives:

     A, T          the accumulator's type, and the elements' it multiplies
     L, RS         the columns, and the step between the lane's rows from
                   row (lane)
     DC, STEP      q's and k's dimensions staged at once, and those of a step
     COLS, VC      o's columns in a group, and v's staged at once
     AHEAD         whether, where dk is at most DC, a block is one chunk of k
                   and one of v, each with memory of its own, so that the next
                   one's copies start under this one's products
     column (c, n, e)  the column of v's chunk of o's element [n][e], whose
                   row is its e / L-th
     weights (r)   the weights' shared bytes for r rows
     lay           o's element [.][e] and its row's next L - 1, at their columns
                   of a row of shared memory
     qk, put, pv   the scores' steps over a chunk; the weights to shared
                   memory, where they go by it; and o = alpha o + y, fused, y
                   the chunk's products from +0
     weights_of (j)  key j's weights of the lane's rows. */

/* N consecutive A's of shared memory, 16 bytes at a time. */
template <class A, int N>
__device__ __forceinline__ void ld(const A *x, A (&y)[N]) {
#pragma unroll
  for (int i = 0; i < N; i += 16 / (int)sizeof(A))
    if constexpr (sizeof(A) == 4) {
      const float4 v = *(const float4 *)(x + i);
      y[i] = v.x, y[i + 1] = v.y, y[i + 2] = v.z, y[i + 3] = v.w;
    } else {
      const double2 v = *(const double2 *)(x + i);
      y[i] = v.x, y[i + 1] = v.y;
    }
}

template <class A, int N>
__device__ __forceinline__ void st(A *x, const A (&y)[N]) {
#pragma unroll
  for (int i = 0; i < N; i += 16 / (int)sizeof(A))
    if constexpr (sizeof(A) == 4) *(float4 *)(x + i) = make_float4(y[i], y[i + 1], y[i + 2], y[i + 3]);
    else *(double2 *)(x + i) = make_double2(y[i], y[i + 1]);
}

__device__ __forceinline__ void st(uint16_t *x, const uint16_t (&y)[8]) {
  *(uint4 *)x = make_uint4(y[0] | y[1] << 16, y[2] | y[3] << 16, y[4] | y[5] << 16, y[6] | y[7] << 16);
}

/* A staged row of [n] T's: 16 bytes more, so that rows 8 apart alone share
   their banks. */
template <class T> __device__ constexpr int staged_row(int n) { return n + 16 / (int)sizeof(T); }

/* Fused multiply-adds of E's: nx.cpu's arithmetic, bit for bit. A lane holds
   four rows of a column, 4 apart, and the weights go through shared memory,
   where a key holds a lane's rows side by side. A warp computes the rows of
   the unit it holds: its lanes' first alone where they are 4 or fewer. */
template <class E> struct Fma {
  typedef E A;
  typedef E T;
  static constexpr int L = 1, RS = 4, DC = 128 / sizeof(E), STEP = 4;
  static constexpr bool AHEAD = false;
  static constexpr int COLS = NX_ATT_COLUMNS * 4 / sizeof(E), VC = COLS / 2;
  static constexpr int QS = staged_row<T>(DC), VS = staged_row<T>(VC);
  const T *q, *k, *v;
  A *p;
  int ps, live;

  static __device__ __forceinline__ int row(int lane) { return lane / 8; }
  static __device__ __forceinline__ int column(int c, int n, int) { return n / 4 * 32 + 4 * c + n % 4; }
  static __device__ __forceinline__ int weights(int rows) { return KEYS * staged_row<A>(rows) * (int)sizeof(A); }
  static __device__ __forceinline__ A value(int, T x) { return x; }

  /* Over the unit's [rows] rows, q's, k's and v's chunks and the weights. */
  __device__ __forceinline__ Fma(const u64 *, int rows, const T *Q, const T *K, const T *V, A *P) {
    const int lane = threadIdx.x % 32, first = threadIdx.x / 32 * 16;
    q = Q + (first + lane / 8) * QS, k = K + lane % 8 * QS, v = V + lane % 8 * 4;
    ps = staged_row<A>(AT / 2), p = P + first + lane / 8 * 4, live = rows - first;
  }

  static __device__ __forceinline__ void lay(const A (&o)[COLS / 8][4], int e, A *z, int c) {
#pragma unroll
    for (int n = 0; n < COLS / 8; n += 4) {
      const A v[4] = {o[n][e], o[n + 1][e], o[n + 2][e], o[n + 3][e]};
      st(z + 8 * n + 4 * c, v);
    }
  }

  template <int X> __device__ __forceinline__ void steps(A (&s)[8][4], int nd) const {
#pragma unroll 4
    for (int d = 0; d < nd; d += STEP) {
      A a[X][4];
#pragma unroll
      for (int x = 0; x < X; x++) ld(q + 4 * x * QS + d, a[x]);
#pragma unroll
      for (int n = 0; n < 8; n++) {
        A b[4];
        ld(k + 8 * n * QS + d, b);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int x = 0; x < X; x++) s[n][x] = fma_(a[x][i], b[i], s[n][x]);
      }
    }
  }

  __device__ __forceinline__ void qk(A (&s)[8][4], int nd) const {
    if (live > 4) steps<4>(s, nd);
    else if (live > 0) steps<1>(s, nd);
  }

  __device__ __forceinline__ void put(const A (&s)[8][4]) const {
#pragma unroll
    for (int n = 0; n < 8; n++) st(p + (8 * n + threadIdx.x % 8) * ps, s[n]);
  }

  __device__ __forceinline__ void weights_of(int j, const A (&)[8][4], A (&y)[4]) const { ld(p + j * ps, y); }

  template <int X>
  __device__ __forceinline__ void sums(A (&o)[COLS / 8][4], const A (&alpha)[4], int cc, int n) const {
    A y[VC / 8][4] = {};
#pragma unroll 4
    for (int j = 0; j < KEYS; j++) {
      A a[4];
      ld(p + j * ps, a);
#pragma unroll
      for (int b = 0; b < VC / 32; b++) {
        if (32 * b >= n) break;
        A z[4];
        ld(v + j * VS + 32 * b, z);
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int x = 0; x < X; x++) y[4 * b + i][x] = fma_(a[x], z[i], y[4 * b + i][x]);
      }
    }
#pragma unroll
    for (int m = 0; m < VC / 8; m++)
#pragma unroll
      for (int x = 0; x < X; x++) o[cc / 8 + m][x] = fma_(alpha[x], o[cc / 8 + m][x], y[m][x]);
  }

  __device__ __forceinline__ void pv(A (&o)[COLS / 8][4], const A (&)[8][4], const A (&alpha)[4],
                                     int cc, int n) const {
    if (live > 4) sums<4>(o, alpha, cc, n);
    else if (live > 0) sums<1>(o, alpha, cc, n);
  }
};

__device__ __forceinline__ unsigned smem_at(const void *a) {
  return (unsigned)__cvta_generic_to_shared(a);
}

/* ldmatrix x4 at the shared address [s], plain and transposed. */
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], unsigned s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], unsigned s) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(s));
}

/* d = a b + d, m16n8k16, float32 accumulators; BF selects bfloat16. */
template <bool BF>
__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned (&a)[4],
                                         unsigned b0, unsigned b1) {
  if (BF)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/* Matrix units, on float16 or, where [bf], bfloat16 q, k and v into float32.
   A lane holds two columns of two rows, its weights, rounded to v's dtype, the
   left fragments of p v. */
struct Mma {
  typedef float A;
  typedef uint16_t T;
  static constexpr int L = 2, RS = 8, DC = NX_ATT_MMA_DK, STEP = 16;
  static constexpr bool AHEAD = true;
  static constexpr int COLS = NX_ATT_COLUMNS, VC = COLS;
  static constexpr int QS = staged_row<T>(DC), VS = staged_row<T>(VC);
  unsigned q, k, v;
  bool bf;

  static __device__ __forceinline__ int row(int lane) { return lane / 4; }
  static __device__ __forceinline__ int column(int c, int n, int e) { return 8 * n + 2 * c + e % 2; }
  static __device__ __forceinline__ int weights(int) { return 0; }
  static __device__ __forceinline__ float value(int dt, T x) {
    return dt == NX_BFLOAT16 ? nx_bf16_to_float(x) : nx_f16_to_float(x);
  }

  __device__ __forceinline__ Mma(const u64 *w, int, const T *Q, const T *K, const T *V, float *) {
    const int lane = threadIdx.x % 32, mi = lane / 8;
    bf = (w[NX_ATT_DT] & 0xff) == NX_BFLOAT16;
    q = smem_at(Q + (threadIdx.x / 32 * 16 + lane % 16) * QS + lane / 16 * 8);
    k = smem_at(K + (mi / 2 * 8 + lane % 8) * QS + mi % 2 * 8);
    v = smem_at(V + (mi % 2 * 8 + lane % 8) * VS + mi / 2 * 8);
  }

  static __device__ __forceinline__ void lay(const float (&o)[COLS / 8][4], int e, float *z, int c) {
#pragma unroll
    for (int n = 0; n < COLS / 8; n++) *(float2 *)(z + 8 * n + 2 * c) = make_float2(o[n][e], o[n][e + 1]);
  }

  template <bool BF> __device__ __forceinline__ void steps(float (&s)[8][4], int nd) const {
    for (int i = 0; i < (nd + STEP - 1) / STEP; i++) {
      unsigned qf[4], kf[4][4];
      ldsm4(qf, q + 32 * i);
#pragma unroll
      for (int n = 0; n < 4; n++) ldsm4(kf[n], k + 2 * (16 * n * QS) + 32 * i);
#pragma unroll
      for (int n = 0; n < 4; n++) {
        mma16816<BF>(s[2 * n], qf, kf[n][0], kf[n][1]);
        mma16816<BF>(s[2 * n + 1], qf, kf[n][2], kf[n][3]);
      }
    }
  }

  template <bool BF>
  __device__ __forceinline__ void sums(float (&o)[COLS / 8][4], const float (&s)[8][4],
                                       const float (&alpha)[2], int nv) const {
    unsigned p[4][4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      p[j][0] = pack2<BF>(s[2 * j][0], s[2 * j][1]);
      p[j][1] = pack2<BF>(s[2 * j][2], s[2 * j][3]);
      p[j][2] = pack2<BF>(s[2 * j + 1][0], s[2 * j + 1][1]);
      p[j][3] = pack2<BF>(s[2 * j + 1][2], s[2 * j + 1][3]);
    }
#pragma unroll
    for (int n = 0; n < COLS / 8; n += 2) {
      if (8 * n >= nv) break;
      float y[2][4] = {};
      unsigned vf[4][4];
#pragma unroll
      for (int j = 0; j < 4; j++) ldsm4t(vf[j], v + 2 * (16 * j * VS + 8 * n));
#pragma unroll
      for (int j = 0; j < 4; j++) {
        mma16816<BF>(y[0], p[j], vf[j][0], vf[j][1]);
        mma16816<BF>(y[1], p[j], vf[j][2], vf[j][3]);
      }
#pragma unroll
      for (int t = 0; t < 2; t++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[n + t][e] = fmaf(alpha[e / 2], o[n + t][e], y[t][e]);
    }
  }

  /* Each dtype's loop is of its own, so that no mma issues predicated off. */
  __device__ __forceinline__ void qk(float (&s)[8][4], int nd) const {
    if (bf) steps<true>(s, nd);
    else steps<false>(s, nd);
  }

  __device__ __forceinline__ void put(const float (&)[8][4]) const {}

  __device__ __forceinline__ void weights_of(int j, const float (&s)[8][4], float (&y)[2]) const {
    const int from = (threadIdx.x % 32 & ~3) | j % 8 / 2;
#pragma unroll
    for (int x = 0; x < 2; x++) {
      y[x] = 0;
#pragma unroll
      for (int n = 0; n < 8; n++)
        if (n == j / 8) y[x] = j % 2 ? s[n][2 * x + 1] : s[n][2 * x];
      y[x] = __shfl_sync(0xffffffff, y[x], from);
    }
  }

  __device__ __forceinline__ void pv(float (&o)[COLS / 8][4], const float (&s)[8][4],
                                     const float (&alpha)[2], int, int n) const {
    if (bf) sums<true>(o, s, alpha, n);
    else sums<false>(o, s, alpha, n);
  }
};

/* Staging */

__device__ __forceinline__ void copy16(void *s, const void *x) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_at(s)), "l"(x)
               : "memory");
}

/* Waits for every copy of the thread, then for the group: what its threads
   staged is in shared memory. */
__device__ __forceinline__ void staged() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
}

/* Elements x[0], x[step], ... of dtype [dt], n of them, then zeros, as T's: all
   read, then widened, so that a thread waits for one read. */
template <class T, class R, int N>
__device__ __forceinline__ void read(T (&y)[N], const R *x, int64_t step, int64_t n, int dt) {
  R r[N];
#pragma unroll
  for (int i = 0; i < N; i++) r[i] = i < n ? x[i * step] : (R)0;
#pragma unroll
  for (int i = 0; i < N; i++)
    if constexpr (sizeof(R) == 2 && sizeof(T) > 2)
      y[i] = dt == NX_BFLOAT16 ? nx_bf16_to_float(r[i]) : nx_f16_to_float(r[i]);
    else y[i] = r[i];
}

/* Elements [0, n) of [rows] rows of x, of dtype dt and [step] between them,
   into S, staged_row (LEN) apart and zeros up to a step of the product: row r's
   from at (r), a position from the start x of an array's buffer, negative only
   for a row that is not there, which is zeros. A thread takes 16 bytes of each
   of its rows, by cp.async where they are 16 bytes of x, so that they are in
   flight until [staged]; where WHOLE, they are. */
template <class P, int LEN, bool WHOLE, class At>
__device__ __forceinline__ void stage(typename P::T *S, int rows, const void *x, int dt,
                                      int64_t step, int64_t n, At at) {
  typedef typename P::T T;
  constexpr int N = 16 / sizeof(T), PER = LEN / N;
  const int e = threadIdx.x % PER * N;
  if (e < (n + P::STEP - 1) / P::STEP * P::STEP) {
    const bool flat = step == 1 && n >= e + N && holds<T>(dt);
#pragma unroll 1
    for (int r = threadIdx.x / PER; r < rows; r += AT / PER) {
      T *s = S + r * staged_row<T>(LEN) + e;
      const int64_t a = at(r);
      const T *x16 = (const T *)x + a + e;
      if (a >= 0 && (WHOLE || (flat && (uintptr_t)x16 % 16 == 0))) copy16(s, x16);
      else {
        T y[N] = {};
        if (!WHOLE && a >= 0) {
          const int64_t i = a + e * step;
          if (holds<T>(dt)) read(y, (const T *)x + i, step, n - e, dt);
          else if (holds<uint16_t>(dt)) read(y, (const uint16_t *)x + i, step, n - e, dt);
          else if constexpr (sizeof(T) == 8) read(y, (const float *)x + i, step, n - e, dt);
        }
        st(s, y);
      }
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

/* Elements [d, d + n) of the unit's rows of q into S, and of a block's keys from
   [j0] on, v's where V. What is not WHOLE is out of line, as the programs that
   take it are slower by other things and stage at three places each. */
template <class P, bool WHOLE>
__device__ __forceinline__ void stage_q(const u64 *w, const unit &u, typename P::T *S, int64_t d,
                                        int n) {
  const u64 *qd = desc(w, NX_ATT_Q);
  const rows at = rows_of(w, u, NX_ATT_Q);
  const int64_t step = stride(qd, (int)w[NX_ATT_NLEAD] + 2);
  stage<P, P::DC, WHOLE>(S, AT / 2, base(w, qd), (int)(w[NX_ATT_DT] & 0xff), step, n, [&](int i) {
    return i < u.rows ? at(i) + d * step : (int64_t)-1;
  });
}

template <class P, bool V>
__device__ __noinline__ void stage_keys(const u64 *w, const unit &u, typename P::T *S, int64_t j0,
                                        int64_t d, int n) {
  const int f = V ? NX_ATT_VALUES : NX_ATT_K;
  const int64_t step = dim_stride(w, f);
  stage<P, V ? P::VC : P::DC, false>(
      S, KEYS, base(w, desc(w, f)), (int)(w[NX_ATT_DT] & 0xff), step, n, [&](int r) {
        int64_t at[2] = {-1, -1};
        if (j0 + r < u.len) key_at(w, u, j0 + r, &at[0], &at[1]);
        return at[V] < 0 ? (int64_t)-1 : at[V] + d * step;
      });
}

template <class P>
__device__ __noinline__ void stage_rows(const u64 *w, const unit &u, typename P::T *S, int64_t d,
                                        int n) {
  stage_q<P, false>(w, u, S, d, n);
}

/* The softmax, in registers */

/* [v] at the lane's pairs whose bit of its row's word in [m] is 0. */
template <int L, class A>
__device__ __forceinline__ void fill(A (&s)[8][4], const u64 (&m)[4 / L], int c, A v) {
  u64 all = ~0ull;
#pragma unroll
  for (int x = 0; x < 4 / L; x++) all &= m[x];
  if (__all_sync(0xffffffff, all == ~0ull)) return;
#pragma unroll
  for (int x = 0; x < 4 / L; x++) {
    const unsigned b[2] = {(unsigned)m[x] >> (L * c), (unsigned)(m[x] >> 32) >> (L * c)};
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int i = 0; i < L; i++)
        if (!((b[n / 4] >> (8 * (n % 4) + i)) & 1)) s[n][L * x + i] = v;
  }
}

/* Output 1 on the visible pairs among a lane's scores, four of a row at a time,
   V of them a run of the tape: 32 / V runs a block. The index of the scores
   stays a loop's, moved by selects, so that s stays in registers. */
template <class P, int V, class A>
__device__ __forceinline__ void rescore_tiles(const u64 *w, const unit &u, A (&s)[8][4], int r0,
                                              int c, int64_t j0, const u64 (&vis)[4 / P::L]) {
#pragma unroll 1
  for (int g = 0; g < 8; g++) { /* element g / 2 of four tiles */
    A x[4];
    int rr[4];
    int64_t jj[4];
    bool any = false;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      x[i] = s[i][0];
#pragma unroll
      for (int m = 1; m < 8; m++)
        if (m == g) x[i] = s[m % 2 * 4 + i][m / 2];
      const int e = g / 2, j = 8 * (g % 2 * 4 + i) + P::L * c + e % P::L;
      const bool on = (vis[e / P::L] >> j) & 1;
      rr[i] = r0 + P::RS * (e / P::L);
      jj[i] = on ? j0 + j : -1;
      any |= on;
    }
    if (!any) continue;
#pragma unroll
    for (int h = 0; h < 4; h += V) rescore<A>(w, u, V, x + h, rr + h, jj + h);
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int m = 0; m < 8; m++)
        if (m == g && jj[i] >= 0) s[m % 2 * 4 + i][m / 2] = x[i];
  }
}

/* nx_exp_f32's bits at x at most 0, some number at a NaN. 1 + em takes the
   exponent k + 64, normal for k at least -150, then one rounding by 2^-64:
   k is the low bits of x log2 e + 1.5 2^23, whose shift by 64 adds 64 to
   them. */
__device__ __forceinline__ float exp_neg(float x) {
  const float c = fmaxf(x, NX_EXP_LO_F32), shift = 0x1.8p23f + 64;
  const float ks = fmaf(c, NX_LOG2E_F32, shift), k = ks - shift;
  const float r = fmaf(-k, NX_LN2_LO_F32, fmaf(-k, NX_LN2_HI_F32, c));
  const float em = fmaf(r * r, nx_exp_q_f32(r), r);
  return __uint_as_float(__float_as_uint(1.f + em) + (__float_as_uint(ks) << 23)) * 0x1p-64f;
}
__device__ __forceinline__ double exp_neg(double x) { return nx_exp_f64(x); }

/* The results */

/* The quotients x[i] / l to nearest, by one reciprocal y of l, which is 1 or
   more: q = x y corrected by its remainder, q + (x - l q) y, which is x / l to
   nearest for every pair of significands (by exhaustion). The remainder is
   exact unless x is close to the least normal or not finite. */
__device__ __forceinline__ void divide(float (&x)[8], float l) {
  const float y = 1.f / l;
  bool plain = true;
#pragma unroll
  for (int i = 0; i < 8; i++)
    plain &= (x[i] == 0) | ((fabsf(x[i]) >= 0x1p-96f) & (fabsf(x[i]) < INFINITY));
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const float q = x[i] * y;
    x[i] = plain ? fmaf(fmaf(-l, q, x[i]), y, q) : x[i];
  }
  if (!plain)
#pragma unroll 1
    for (int i = 0; i < 8; i++) x[i] = x[i] / l;
}

__device__ __forceinline__ void divide(double (&x)[8], double l) {
#pragma unroll 1
  for (int i = 0; i < 8; i++) x[i] = x[i] / l;
}

/* The unit's [n] rows of o from column [c0] on, or this part's a, from [O],
   rows of COLS elements and, past them, the row's l: a thread stores 8 columns
   at a time, by 16 bytes where o has them so. Whether one of its a's is not
   finite. */
template <int COLS, class A>
__device__ __forceinline__ bool store_rows(const results<A> &d, int n, int64_t dv, int64_t c0,
                                           const A *O) {
  const bool same = d.dt < 0 || holds<A>(d.dt);
  bool finite = true;
#pragma unroll 1
  for (int e = threadIdx.x; e < n * COLS / 8; e += AT) {
    const int r = e / (COLS / 8);
    const int64_t col = c0 + e % (COLS / 8) * 8;
    if (col >= dv) continue;
    const A *x = O + r * (COLS + 8), l = x[COLS];
    const int64_t at = d.o(r) + col * d.step;
    A y[8];
    ld(x + (col - c0), y);
#pragma unroll
    for (int i = 0; i < 8; i++) finite &= fabs(y[i]) < INFINITY;
    if (d.dt >= 0) {
      if (l != 0) divide(y, l);
#pragma unroll
      for (int i = 0; i < 8; i++) y[i] = l == 0 ? (A)0 : y[i] + 0;
    }
    void *p = (uint8_t *)d.x + at * (same ? sizeof(A) : 2);
    const bool flat = d.step == 1 && col + 8 <= dv && (uintptr_t)p % 16 == 0;
    if (flat && same) {
      st((A *)p, y);
      continue;
    }
    if constexpr (sizeof(A) == 4)
      if (flat) {
        unsigned h[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
          h[i] = d.dt == NX_BFLOAT16 ? pack2<true>(y[2 * i], y[2 * i + 1])
                                     : pack2<false>(y[2 * i], y[2 * i + 1]);
        *(uint4 *)p = make_uint4(h[0], h[1], h[2], h[3]);
        continue;
      }
#pragma unroll 1
    for (int i = 0; i < 8 && col + i < dv; i++)
      if (d.dt < 0) ((A *)p)[i] = y[i];
      else wr(d.x, at + i * d.step, d.dt, y[i]);
  }
  return !finite;
}

/* The kernel

   A group's programs: WHOLE where keys, queries and values are whole rows of 16
   bytes, of P's dtype, no pair program but output 0's is given and, where P
   stages AHEAD, q is one chunk; and ANY, any. RARE, any too, stores the pairs'
   scores alone, or computes a group's units again where an o is not finite: a
   value that is not makes every row's o of its column so, a weight of 0
   included, so it looks at every value. What a program might do costs it
   registers where it does not. */
enum { WHOLE, ANY, RARE };

/* Unit [u] by chunk [cb] of columns under [HOW]: whether an o is not finite. */
template <class P, int HOW>
__device__ __forceinline__ bool run(const u64 *w, int64_t cb, int64_t u) {
  typedef typename P::A A;
  typedef typename P::T T;
  constexpr int L = P::L, X = 4 / L, RS = P::RS;
  const bool scores = HOW == RARE && w[NX_ATT_FLAGS] & NX_ATT_SCORES;
  extern __shared__ __align__(16) unsigned char smem[];
  /* Shared memory: the weights, over the end of the tapes' planes, which no
     pair program reads once they are written; q where it is one chunk; k's
     chunk, with q's beside it where q has more; v's, over it unless ahead; and
     the units' blocks seen. */
  const int64_t dk = hw(w, NX_ATT_DK), dv = hw(w, NX_ATT_DV), c0 = cb * P::COLS;
  const bool once = (HOW == WHOLE && P::AHEAD) || dk <= P::DC, ahead = P::AHEAD && once;
  A *W = (A *)(smem + (size_t)w[NX_ATT_SHARED]);
  T *Qs = (T *)((uint8_t *)W + P::weights(AT / 2)), *Ks = Qs + (once ? AT / 2 * P::QS : 0);
  T *Q = once ? Qs : Ks + KEYS * P::QS;
  const int kz = (once ? KEYS : KEYS + AT / 2) * P::QS, vz = KEYS * P::VS;
  T *V = ahead ? Ks + kz : Ks;
  u64 *SEEN = (u64 *)(ahead ? V + vz : Ks + (kz > vz ? kz : vz));

  const int lane = threadIdx.x % 32, c = lane % (8 / L);
  const int r0 = threadIdx.x / 32 * 16 + P::row(lane);
  const int dt = (int)(w[NX_ATT_DT] & 0xff);
  const int ndv = (int)(dv - c0 < P::COLS ? (dv > c0 ? dv - c0 : 0) : P::COLS);
  const A scale = (A)__longlong_as_double((long long)w[NX_ATT_SCALE]);
  int64_t kb0, kb1;
  part_blocks(w, &kb0, &kb1);
  const unit un = unit_of(w, u);
  const row_bits vis(w, un, NX_ATT_BITS), kept(w, un, NX_ATT_KEEP);
  const u64 *vw[X], *kw[X];
#pragma unroll
  for (int x = 0; x < X; x++) {
    vw[x] = vis(r0 + RS * x);
    kw[x] = HOW != WHOLE ? kept(r0 + RS * x) : nullptr;
  }
  const u64 *kd = desc(w, NX_ATT_K), *vd = desc(w, NX_ATT_VALUES);
  const int nl = (int)w[NX_ATT_NLEAD];
  const int64_t ks = stride(kd, nl + 1), vs = stride(vd, nl + 1);
  const int64_t ka = un.ka + un.kh * stride(kd, nl), va = un.va + un.kh * stride(vd, nl) + c0;
  auto queries = [&](T *S, int64_t d, int n) __attribute__((always_inline)) {
    if (HOW == WHOLE) stage_q<P, true>(w, un, S, d, n);
    else stage_rows<P>(w, un, S, d, n);
  };
  auto keys = [&](auto v, T *S, int kb, int64_t d, int n) __attribute__((always_inline)) {
    constexpr bool V = decltype(v)::value;
    const int64_t j0 = (int64_t)kb * KEYS, st = V ? vs : ks;
    if (HOW == WHOLE) {
      const u64 here = present<false>(w, un, j0);
      const int64_t at = (V ? va : ka) + j0 * st + d;
      stage<P, V ? P::VC : P::DC, true>(S, KEYS, base(w, V ? vd : kd), dt, 1, n, [&](int r) {
        return (here >> r) & 1 ? at + r * st : (int64_t)-1;
      });
    } else stage_keys<P, V>(w, un, S, j0, (V ? c0 : 0) + d, n);
  };
  /* Block [kb]'s chunk of k, and of q, from dimension [d], and of v from column
     [d]. */
  auto chunk_k = [&](int kb, int64_t d) __attribute__((always_inline)) {
    const int n = (int)(dk - d < P::DC ? dk - d : P::DC);
    keys(std::false_type(), Ks, kb, d, n);
    if (!once) queries(Q, d, n);
  };
  auto chunk_v = [&](int kb, int d) __attribute__((always_inline)) {
    keys(std::true_type(), V, kb, d, ndv - d < P::VC ? ndv - d : P::VC);
  };

  A m[X], l[X], o[P::COLS / 8][4] = {};
#pragma unroll
  for (int x = 0; x < X; x++) m[x] = -INFINITY, l[x] = 0;
  const int64_t nb = (un.len + KEYS - 1) / KEYS;
  blocks seen = {(int)first_block(un, kb0), (int)(kb1 < nb ? kb1 : nb), 0};
  __syncthreads(); /* the previous unit's readers are done */
  if (once) queries(Q, 0, (int)dk);
  int kb = seen.next(w, un, seen.first, SEEN);
  if (ahead && kb < seen.end) chunk_k(kb, 0);
  while (kb < seen.end) {
    const int kn = seen.next(w, un, kb + 1, SEEN);
    const int64_t j0 = (int64_t)kb * KEYS;
    const u64 here = present<HOW != WHOLE>(w, un, j0);
    u64 sees[X], keeps[X]; /* the lane's rows' visible and kept keys */
#pragma unroll
    for (int x = 0; x < X; x++) {
      sees[x] = r0 + RS * x < un.rows ? here & (vw[x] ? vw[x][kb] : ~0ull) : 0;
      keeps[x] = kw[x] ? kw[x][kb] : ~0ull;
    }

    A s[8][4] = {}; /* q k^T */
#pragma unroll 1
    for (int64_t d = 0; d == 0 || d < (ahead ? 1 : dk); d += P::DC) {
      if (!ahead) chunk_k(kb, d);
      staged(); /* and, where ahead, v's last chunk is read */
      if (ahead) chunk_v(kb, 0);
      P(w, un.rows, Q, Ks, V, W).qk(s, (int)(dk - d < P::DC ? dk - d : P::DC));
      if (!ahead) __syncthreads(); /* the chunk is read */
    }
    if (!ahead) chunk_v(kb, 0);
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) s[n][e] = s[n][e] * scale;

    A alpha[X];
    if (scores) {
      /* The scores of the lane's pairs whose keys are present. */
      A *const SC = (A *)w[NX_ATT_HEADER + w[NX_ATT_WORK]];
#pragma unroll 1
      for (int h = 0; h < 32; h++) {
        const int e = h % 4, r = r0 + RS * (e / L), j = h / 4 * 8 + L * c + e % L;
        if ((sees[e / L] >> j) & 1) SC[score_at(w, un, r, j0 + j)] = s[h / 4][e];
      }
    } else {
      if (HOW != WHOLE && w[NX_ATT_FLAGS] & NX_ATT_SCORE) {
        const int V = (int)w[NX_ATT_V];
        if (V >= 4) rescore_tiles<P, 4>(w, un, s, r0, c, j0, sees);
        else if (V == 2) rescore_tiles<P, 2>(w, un, s, r0, c, j0, sees);
        else rescore_tiles<P, 1>(w, un, s, r0, c, j0, sees);
        __syncthreads(); /* the weights go over the planes */
      }
      /* The scores to their weights, and the rows' m, l and alpha: the greatest
         and the sum of lane j mod 8 of nx.cpu's, in order, in the lane, then
         across the 8 / L lanes of a row, the sum by nx.cpu's tree. They are
         written here: as a function, ptxas schedules them worse. */
      fill<L, A>(s, sees, c, -INFINITY);
      A mx[X], at[X], t[X][L];
#pragma unroll
      for (int x = 0; x < X; x++) {
        A g[8];
#pragma unroll
        for (int n = 0; n < 8; n++)
          g[n] = L == 1 ? s[n][x] : greatest(s[n][2 * x % 4], s[n][(2 * x + 1) % 4]);
#pragma unroll
        for (int h = 4; h > 0; h /= 2)
#pragma unroll
          for (int n = 0; n < h; n++) g[n] = greatest(g[n], g[n + h]);
        mx[x] = greatest(g[0], m[x]);
#pragma unroll
        for (int i = 0; i < L; i++) t[x][i] = 0;
      }
#pragma unroll
      for (int h = 1; h < 8 / L; h *= 2)
#pragma unroll
        for (int x = 0; x < X; x++) mx[x] = greatest(mx[x], __shfl_xor_sync(0xffffffff, mx[x], h));
      /* Where mx is a NaN or inf, a weight is a NaN: the weights are some numbers
         here, and alpha, a NaN, makes l and o NaNs. Where mx is -inf, every weight
         is 0. */
#pragma unroll
      for (int x = 0; x < X; x++) at[x] = mx[x] == -INFINITY ? (A)0 : mx[x];
#pragma unroll
      for (int n = 0; n < 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          s[n][e] = exp_neg(s[n][e] - at[e / L]);
          t[e / L][e % L] = t[e / L][e % L] + s[n][e];
        }
#pragma unroll
      for (int h = 4; h >= L; h /= 2)
#pragma unroll
        for (int e = 0; e < 4; e++)
          t[e / L][e % L] = t[e / L][e % L] + __shfl_xor_sync(0xffffffff, t[e / L][e % L], h / L);
#pragma unroll
      for (int x = 0; x < X; x++) {
        if (L == 2) t[x][0] = t[x][0] + t[x][L - 1];
        const bool on = sees[x] != 0 && mx[x] != -INFINITY;
        const A al = mx[x] < INFINITY ? exp_neg(m[x] - at[x]) : (A)NAN;
        alpha[x] = on ? al : (A)1;
        l[x] = on ? fma_(al, l[x], t[x][0]) : l[x];
        m[x] = on ? mx[x] : m[x];
      }
      fill<L, A>(s, keeps, c, 0); /* the weights output 2 drops, past the sum */
      P(w, un.rows, Q, Ks, V, W).put(s);
    }

#pragma unroll
    for (int cc = 0; cc < P::COLS; cc += P::VC) {
      if (cc > 0 && cc >= ndv) break;
      const int n = ndv - cc < P::VC ? ndv - cc : P::VC;
      if (cc > 0) chunk_v(kb, cc);
      staged(); /* and, where ahead, k's chunk is read */
      if (ahead && kn < seen.end) chunk_k(kn, 0);
      /* whether a value of the chunk is not finite */
      int bad = 0;
      if (HOW == RARE && !scores) {
#pragma unroll 1
        for (int e = threadIdx.x; e < KEYS * n; e += AT)
          bad |= !(fabs(P::value(dt, V[e / n * P::VS + e % n])) < INFINITY);
        bad = __syncthreads_or(bad);
      }
      if (!scores && !bad) P(w, un.rows, Q, Ks, V, W).pv(o, s, alpha, cc, n);
      if (HOW == RARE && bad) {
        /* The pairs each row sees and keeps, fused in increasing key from
           +0, then fused into o. */
        A y[P::VC / 8][4] = {};
        const P mul(w, un.rows, Q, Ks, V, W);
#pragma unroll 1
        for (int j = 0; j < KEYS; j++) {
          A p[X];
          mul.weights_of(j, s, p);
#pragma unroll
          for (int h = 0; h < P::VC / 8; h++) {
            if (P::column(0, h, 0) >= n) break;
#pragma unroll
            for (int i = 0; i < L; i++) {
              const A v = P::value(dt, V[j * P::VS + P::column(c, h, i)]);
#pragma unroll
              for (int x = 0; x < X; x++)
                if ((sees[x] & keeps[x]) >> j & 1) y[h][L * x + i] = fma_(p[x], v, y[h][L * x + i]);
            }
          }
        }
#pragma unroll
        for (int h = 0; h < P::VC / 8; h++)
#pragma unroll
          for (int e = 0; e < 4; e++)
            o[cc / 8 + h][e] = fma_(alpha[e / L], o[cc / 8 + h][e], y[h][e]);
      }
      if (!ahead) __syncthreads(); /* the chunk is read */
    }
    kb = kn;
  }

  /* Every copy is in, a unit's that sees no block included, before o goes
     over them, and the last chunk is read. */
  staged();
  if (scores) return false;

  /* o by whole rows through shared memory, with each row's l past its
     columns, and lse. */
  constexpr int OS = P::COLS + 8;
  A *O = (A *)(smem + (size_t)w[NX_ATT_SHARED]);
#pragma unroll
  for (int e = 0; e < 4; e++) {
    A *z = O + (r0 + RS * (e / L)) * OS;
    if (e % L == 0) P::lay(o, e, z, c);
    if (c == 0) z[P::COLS] = l[e / L];
  }
  __syncthreads();
  const results<A> to(w, un);
  const bool bad = store_rows<P::COLS>(to, un.rows, dv, c0, O);
#pragma unroll
  for (int x = 0; x < X; x++)
    if (r0 + RS * x < un.rows && c == 0 && cb == 0) to.put_lse(r0 + RS * x, m[x], l[x]);
  return bad;
}

/* The group's units under [HOW]: whether an o of theirs is not finite. */
template <class P, int HOW> __device__ __forceinline__ bool units(const u64 *w) {
  const int64_t dv = hw(w, NX_ATT_DV);
  const int64_t ncols = dv > P::COLS ? (dv + P::COLS - 1) / P::COLS : 1;
  bool bad = false;
  for (int64_t cb = blockIdx.y; cb < ncols; cb += gridDim.y)
    for (int64_t u = blockIdx.x; u < hw(w, NX_ATT_UNITS); u += gridDim.x) bad |= run<P, HOW>(w, cb, u);
  return __syncthreads_or(bad);
}

template <class P, int HOW> __device__ __noinline__ bool apart(const u64 *w) { return units<P, HOW>(w); }

/* Whether the rows of [n] elements of the array at header word [f] are whole
   steps of P that lie on 16 bytes. */
template <class P> __device__ __forceinline__ bool whole(const u64 *w, int f, int64_t n) {
  const u64 *d = desc(w, f);
  const int last = (int)w[NX_ATT_NLEAD] + 2;
  u64 at = (u64)base(w, d) | d[1] * sizeof(typename P::T);
  for (int x = 0; x < last; x++) at |= stride(d, x) * sizeof(typename P::T);
  return at % 16 == 0 && n % P::STEP == 0 && stride(d, last) == 1;
}

template <class P> __device__ __forceinline__ void attention(const u64 *w) {
  const int64_t dk = hw(w, NX_ATT_DK);
  const bool plain = !w[NX_ATT_FLAGS] && !w[NX_ATT_KEEP] && !w[NX_ATT_PAGE] &&
                     (!P::AHEAD || dk <= P::DC) &&
                     holds<typename P::T>((int)(w[NX_ATT_DT] & 0xff)) &&
                     whole<P>(w, NX_ATT_Q, dk) && whole<P>(w, NX_ATT_K, dk) &&
                     whole<P>(w, NX_ATT_VALUES, hw(w, NX_ATT_DV));
  if (w[NX_ATT_FLAGS] & NX_ATT_SCORES || (plain ? units<P, WHOLE>(w) : apart<P, ANY>(w)))
    apart<P, RARE>(w);
}

} // namespace att

#undef KEYS
#undef AT

/* The products, each a kernel of its own: ptxas gives a kernel's functions their
   registers together, so products in one kernel would spill for one another. */

#define ATTENTION(name, ...)                                                   \
  extern "C" __global__ void __launch_bounds__(NX_ATT_THREADS, 1)              \
      name(const __grid_constant__ attention_params p) {                       \
    att::attention<att::__VA_ARGS__>((const u64 *)p.w);                        \
  }

#define ATTENTION_BITS(name, ...)                                              \
  extern "C" __global__ void __launch_bounds__(NX_ATT_THREADS)                 \
      name(const __grid_constant__ attention_params p) {                       \
    att::bits((const u64 *)p.w);                                               \
  }

#define ATTENTION_MERGE(name, A)                                               \
  extern "C" __global__ void __launch_bounds__(NX_ATT_THREADS)                 \
      name(const __grid_constant__ attention_params p) {                       \
    att::merge<A>((const u64 *)p.w);                                           \
  }

#endif
