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
   that share each block of keys and values. A group of NX_ATT_THREADS
   threads takes a unit and NX_ATT_COLUMNS columns of o (64 in float64),
   and walks the unit's blocks, anchored at key 0, from the block holding
   its lead index's start up to its length, a key below the start absent:

     the blocks some row sees, by output 0's words of bits (below)
       --> per block: the keys present, absent where a table entry is out
           of range; each row's visible keys and its kept ones
       --> S = q k^T, times the scale; output 1 on the visible pairs
       --> m' = max (m, S); weights exp (s - m'); l = α l + Σ, fused,
           the sum in nx.cpu's eight lanes and their tree
       --> the weights of the visible pairs output 2 drops, 0
       --> a = α a + y, fused, y the block's p v from +0
     then o = a / l + 0 and lse = m + log l, or a part's (m, l, a)

   The FFMA kernel (simt) computes nx.cpu's arithmetic, so a row's bits are
   nx.cpu's: each score's products fused in increasing dimension from +0,
   each block's value products fused in increasing key from +0. The
   matrix-unit kernel (mma) takes float16 or bfloat16 q, k and v into
   float32: q k^T and p v on mma.sync m16n8k16, each weight rounded once to
   v's dtype for p v, the softmax in registers in nx.cpu's lane order. A
   block whose values hold one that is not finite takes, in either kernel,
   p v by fused products over each row's visible and kept pairs alone, so a
   value hidden from a row or dropped never reaches its o.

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
#define AT NX_ATT_THREADS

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
template <class A> __device__ __forceinline__ A greatest(A a, A b) {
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

/* unit_of out of line, for simt: inlined there, it has ptxas spill o. */
__device__ __noinline__ unit unit_at(const u64 *w, int64_t u) {
  return unit_of(w, u);
}

/* The positions of a unit's rows in an array: of row [r], by its head and its
   row of that head. */
struct rows {
  int64_t at, head, row;
  int nt;

  __device__ __forceinline__ int64_t operator()(int r) const {
    const int h = r / nt;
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
template <int RT> struct blocks {
  int first, end;
  u64 map;

  __device__ __noinline__ u64 seen(const u64 *w, const unit &c, int x,
                                   u64 *S) const {
    constexpr int G = AT / RT; /* threads a row */
    const int r = threadIdx.x % RT;
    u64 m = 0;
    if (r < c.rows) {
      const u64 *a = row_bits(w, c, NX_ATT_BITS)(r);
      for (int j = threadIdx.x / RT; j < 64 && x + j < end; j += G)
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

/* The FFMA kernel: nx.cpu's arithmetic, bit for bit, on tiles.

   Thread (ty, tx) holds rows ty RPT .. + RPT of both S and o, keys
   4 tx .. 4 tx + 3 of S, and columns tx DPT .. + DPT of o. Each pair's
   arithmetic is nx.cpu's, so a row's bits are nx.cpu's where the keys are
   one part; the tile changes no bit. Staging goes in two halves: raw
   loads into registers, issued a chunk ahead so that they are in flight
   while the group computes, then the widening stores into shared memory.
   R holds an element's bits: 32 bits under a float32 accumulator, 64
   under float64. */

template <class R, int W>
__device__ __forceinline__ R raw_at(const void *x, int64_t i) {
  if (W == 2) return ((const uint16_t *)x)[i];
  if (W == 4) return ((const uint32_t *)x)[i];
  return (R)((const unsigned long long *)x)[i];
}

template <class A, int DT, class R> __device__ __forceinline__ A widen(R r) {
  if (DT == NX_FLOAT16) return (A)nx_f16_to_float((uint16_t)r);
  if (DT == NX_BFLOAT16) return (A)nx_bf16_to_float((uint16_t)r);
  if (DT == NX_FLOAT32) return (A)__uint_as_float((uint32_t)r);
  return (A)__longlong_as_double((long long)r);
}

template <class R, int DT> __device__ __forceinline__ bool finite_raw(R r) {
  if (DT == NX_FLOAT16) return (r & 0x7c00) != 0x7c00;
  if (DT == NX_BFLOAT16) return (r & 0x7f80) != 0x7f80;
  if (DT == NX_FLOAT32) return (r & 0x7f800000u) != 0x7f800000u;
  return ((unsigned long long)r & 0x7ff0000000000000ull) !=
         0x7ff0000000000000ull;
}

__device__ __forceinline__ bool narrow(int dt) {
  return dt == NX_FLOAT16 || dt == NX_BFLOAT16;
}

/* A chunk of rows ro[] (element offsets, -1 absent) of x, dimensions
   [dc, dc + nd) of stride sd: element it of this thread is dimension
   8 (y % 4) + lane % 8 of row 4 (y / 4) + lane / 8, y = warp + 8 it, so
   that a warp's shared stores fall in 32 banks: the thread's dimension
   t_dim and its rows t_row + 8 it. */
__device__ __forceinline__ int t_dim() {
  return (threadIdx.x / 32 % 4) * 8 + threadIdx.x % 8;
}

__device__ __forceinline__ int t_row() {
  return (threadIdx.x / 128) * 4 + threadIdx.x % 32 / 8;
}

template <class R, int W, int NI>
__device__ __forceinline__ void ld_t(R (&raw)[NI], const void *x,
                                     const int64_t *ro, int64_t sd, int64_t dc,
                                     int nd) {
  const int d = t_dim(), r = t_row();
  const bool in = d < nd;
  const int64_t at = (dc + d) * sd;
#pragma unroll
  for (int it = 0; it < NI; it++) {
    int64_t a = ro[r + 8 * it];
    raw[it] = a >= 0 && in ? raw_at<R, W>(x, a + at) : (R)0;
  }
}

template <class R, int NI>
__device__ __forceinline__ void ld_tw(R (&raw)[NI], const void *x,
                                      const int64_t *ro, int64_t sd,
                                      int64_t dc, int nd, int dt) {
  if (narrow(dt)) ld_t<R, 2, NI>(raw, x, ro, sd, dc, nd);
  else if (dt == NX_FLOAT32 || sizeof(R) == 4) ld_t<R, 4, NI>(raw, x, ro, sd, dc, nd);
  else ld_t<R, 8, NI>(raw, x, ro, sd, dc, nd);
}

template <class A, int DT, class R, int NI>
__device__ __forceinline__ void st_t(A *T, int TS, const R (&raw)[NI]) {
  A *t = T + t_dim() * TS + t_row();
#pragma unroll
  for (int it = 0; it < NI; it++) t[8 * it] = widen<A, DT>(raw[it]);
}

template <class A, class R, int NI>
__device__ __forceinline__ void st_tw(A *T, int TS, const R (&raw)[NI],
                                      int dt) {
  switch (dt) {
  case NX_FLOAT16: st_t<A, NX_FLOAT16>(T, TS, raw); break;
  case NX_BFLOAT16: st_t<A, NX_BFLOAT16>(T, TS, raw); break;
  case NX_FLOAT32: st_t<A, NX_FLOAT32>(T, TS, raw); break;
  default:
    if constexpr (sizeof(A) == 8) st_t<A, NX_FLOAT64>(T, TS, raw);
  }
}

/* A chunk of keys vo[0..nv) of v, columns [c0, c0 + DVC) below dv:
   element it of this thread is e = tid + 256 it, key e / DVC, column
   e % DVC, the thread's column for each; zeros elsewhere. */
template <class R, int W, int NI, int DVC>
__device__ __forceinline__ void ld_v(R (&raw)[NI], const void *x,
                                     const int64_t *vo, int nv, int64_t sd,
                                     int64_t c0, int64_t dv) {
  static_assert(AT % DVC == 0, "a thread's column is one");
  const int c = threadIdx.x % DVC, j = threadIdx.x / DVC;
  const bool in = c0 + c < dv;
  const int64_t at = (c0 + c) * sd;
#pragma unroll
  for (int it = 0; it < NI; it++) {
    int jj = j + AT / DVC * it;
    int64_t a = jj < nv ? vo[jj] : -1;
    raw[it] = a >= 0 && in ? raw_at<R, W>(x, a + at) : (R)0;
  }
}

template <class R, int NI, int DVC>
__device__ __forceinline__ void ld_vw(R (&raw)[NI], const void *x,
                                      const int64_t *vo, int nv, int64_t sd,
                                      int64_t c0, int64_t dv, int dt) {
  if (narrow(dt)) ld_v<R, 2, NI, DVC>(raw, x, vo, nv, sd, c0, dv);
  else if (dt == NX_FLOAT32 || sizeof(R) == 4) ld_v<R, 4, NI, DVC>(raw, x, vo, nv, sd, c0, dv);
  else ld_v<R, 8, NI, DVC>(raw, x, vo, nv, sd, c0, dv);
}

/* The stores; whether an element is not finite. */
template <class A, int DT, class R, int NI>
__device__ __forceinline__ int st_v(A *V, const R (&raw)[NI]) {
  int bad = 0;
#pragma unroll
  for (int it = 0; it < NI; it++) {
    bad |= !finite_raw<R, DT>(raw[it]);
    V[threadIdx.x + AT * it] = widen<A, DT>(raw[it]);
  }
  return bad;
}

template <class A, class R, int NI>
__device__ __forceinline__ int st_vw(A *V, const R (&raw)[NI], int dt) {
  switch (dt) {
  case NX_FLOAT16: return st_v<A, NX_FLOAT16>(V, raw);
  case NX_BFLOAT16: return st_v<A, NX_BFLOAT16>(V, raw);
  case NX_FLOAT32: return st_v<A, NX_FLOAT32>(V, raw);
  default:
    if constexpr (sizeof(A) == 8) return st_v<A, NX_FLOAT64>(V, raw);
    return 0;
  }
}

/* N consecutive A's from shared memory, by 16-byte loads where N fills
   them (the callers align them). */
template <class A, int N>
__device__ __forceinline__ void ld(const A *x, A (&y)[N]) {
  if (sizeof(A) * N % 16 == 0) {
#pragma unroll
    for (int i = 0; i < N; i += 16 / (int)sizeof(A)) {
      if (sizeof(A) == 4) {
        float4 v = *(const float4 *)(x + i);
        ((float *)y)[i] = v.x, ((float *)y)[i + 1] = v.y;
        ((float *)y)[i + 2] = v.z, ((float *)y)[i + 3] = v.w;
      } else {
        double2 v = *(const double2 *)(x + i);
        ((double *)y)[i] = v.x, ((double *)y)[i + 1] = v.y;
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < N; i++) y[i] = x[i];
  }
}

/* One dimension of a thread's scores: RPT rows by 4 keys, fused. */
template <class A, int RPT>
__device__ __forceinline__ void dot_step(const A *q, const A *k,
                                         A (&s)[RPT][4]) {
  A qv[RPT], kv[4];
  ld<A, RPT>(q, qv);
  ld<A, 4>(k, kv);
#pragma unroll
  for (int r = 0; r < RPT; r++)
#pragma unroll
    for (int x = 0; x < 4; x++) s[r][x] = fma_(qv[r], kv[x], s[r][x]);
}

/* One key of a thread's o: RPT rows by DPT columns, fused. */
template <class A, int RPT, int DPT>
__device__ __forceinline__ void pv_step(const A *pr, const A *vr,
                                        A (&o)[RPT][DPT]) {
  A pv[RPT], vv[DPT];
  ld<A, RPT>(pr, pv);
  ld<A, DPT>(vr, vv);
#pragma unroll
  for (int r = 0; r < RPT; r++)
#pragma unroll
    for (int x = 0; x < DPT; x++) o[r][x] = fma_(pv[r], vv[x], o[r][x]);
}

template <class A, int RT, int DVC> struct Simt {
  static constexpr int RPT = RT / 16, DPT = DVC / 16, DKC = 32, VKC = 32;
  static constexpr int PAD = sizeof(A) == 4 ? 4 : 2;
  static constexpr int QS = RT + PAD, KS = KEYS + PAD, PS = RT + PAD;
  static constexpr int G = AT / RT; /* threads a row in the softmax */
  /* Shared memory, in A's: the staging region (Qc and Kc, or Vc), P,
     the rows' m, l, alpha, the greatest per thread of a row, the lanes. */
  static constexpr int STAGE = (DKC * QS + DKC * KS) > (VKC * DVC)
                                   ? (DKC * QS + DKC * KS)
                                   : (VKC * DVC);
  static constexpr int OFF_P = STAGE, OFF_M = OFF_P + KEYS * PS;
  static constexpr int OFF_L = OFF_M + RT, OFF_AL = OFF_L + RT;
  static constexpr int OFF_MX = OFF_AL + RT, OFF_RED = OFF_MX + RT;
  static constexpr int OFF_LANE = OFF_RED + G * RT, N_A = OFF_LANE + 8 * RT;
};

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

template <class A, int RT, int DVC>
__device__ __forceinline__ void simt(const u64 *w) {
  typedef Simt<A, RT, DVC> S;
  typedef typename std::conditional<sizeof(A) == 8, unsigned long long,
                                    uint32_t>::type R;
  constexpr int RPT = S::RPT, DPT = S::DPT, DKC = S::DKC, VKC = S::VKC;
  constexpr int QS = S::QS, KS = S::KS, PS = S::PS, G = S::G;
  extern __shared__ __align__(16) unsigned char smem[];
  int V = (int)w[NX_ATT_V];
  A *sa = (A *)(smem + (size_t)w[NX_ATT_SHARED]);
  A *Qc = sa, *Kc = sa + DKC * QS, *Vc = sa;
  A *P = sa + S::OFF_P, *M = sa + S::OFF_M, *L = sa + S::OFF_L;
  A *AL = sa + S::OFF_AL, *MX = sa + S::OFF_MX, *RED = sa + S::OFF_RED;
  A *LANE = sa + S::OFF_LANE;
  const bool scores = w[NX_ATT_FLAGS] & NX_ATT_SCORES;
  const bool keeps = w[NX_ATT_KEEP] && !scores;
  u64 *VIS = (u64 *)(sa + S::N_A);
  int64_t *KO = (int64_t *)(VIS + RT), *VO = KO + KEYS;
  int64_t *ROWQ = VO + KEYS;
  u64 *SEEN = (u64 *)(ROWQ + RT), *KEEP = SEEN + AT / 32;

  const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
  const int dt = (int)(w[NX_ATT_DT] & 0xff);
  const int64_t dk = hw(w, NX_ATT_DK), dv = hw(w, NX_ATT_DV);
  const int64_t ksd = dim_stride(w, NX_ATT_K), vsd = dim_stride(w, NX_ATT_VALUES);
  const u64 *qd = desc(w, NX_ATT_Q);
  const int nl = (int)w[NX_ATT_NLEAD];
  const void *qx = base(w, qd), *kx = base(w, desc(w, NX_ATT_K));
  const void *vx = base(w, desc(w, NX_ATT_VALUES));
  const int64_t qsd = stride(qd, nl + 2);
  const bool rescores = w[NX_ATT_FLAGS] & NX_ATT_SCORE;
  A *const SC = (A *)w[NX_ATT_HEADER + w[NX_ATT_WORK]];
  int64_t kb0, kb1;
  part_blocks(w, &kb0, &kb1);
  const A scale = (A)__longlong_as_double((long long)w[NX_ATT_SCALE]);
  int64_t ncols = (dv + DVC - 1) / DVC;
  ncols = ncols > 0 ? ncols : 1;

  for (int64_t cb = blockIdx.y; cb < ncols; cb += gridDim.y)
  for (int64_t u = blockIdx.x; u < hw(w, NX_ATT_UNITS); u += gridDim.x) {
    const int64_t cbase = cb * DVC;
    unit c = unit_at(w, u);
    __syncthreads(); /* the previous unit's readers are done */
    if (tid < RT) {
      M[tid] = -INFINITY;
      L[tid] = 0;
      ROWQ[tid] = -1;
      if (tid < c.rows)
        ROWQ[tid] = rows_of(w, c, NX_ATT_Q)(tid);
    }
    A o[RPT][DPT];
#pragma unroll
    for (int rr = 0; rr < RPT; rr++)
#pragma unroll
      for (int x = 0; x < DPT; x++) o[rr][x] = 0;

    int64_t nb = (c.len + KEYS - 1) / KEYS;
    int64_t e1 = kb1 < nb ? kb1 : nb;
    const u64 *vw = row_bits(w, c, NX_ATT_BITS)(tid);
    const u64 *kw = keeps ? row_bits(w, c, NX_ATT_KEEP)(tid) : nullptr;
    blocks<RT> seen = {(int)first_block(c, kb0), (int)e1, 0};
    for (int kb = seen.next(w, c, seen.first, SEEN); kb < e1;
         kb = seen.next(w, c, kb + 1, SEEN)) {
      int64_t j0 = (int64_t)kb * KEYS;
      int nk = (int)(c.len - j0 < KEYS ? c.len - j0 : KEYS);
      const u64 here = present<true>(w, c, j0);
      if (!here) continue;
      __syncthreads(); /* the previous block's readers are done */
      if (tid < KEYS) {
        int64_t ko = -1, vo = -1;
        if (tid < nk) key_at(w, c, j0 + tid, &ko, &vo);
        KO[tid] = ko, VO[tid] = vo;
      }
      if (tid < RT) {
        VIS[tid] = tid < c.rows ? here & (vw ? vw[kb] : ~0ull) : 0;
        if (keeps) KEEP[tid] = tid < c.rows ? kw[kb] : 0;
      }
      __syncthreads();

      /* S = q k^T: chunks of DKC dimensions, staged widened and
         transposed. */
      A s[RPT][4];
#pragma unroll
      for (int rr = 0; rr < RPT; rr++)
#pragma unroll
        for (int x = 0; x < 4; x++) s[rr][x] = 0;
      R qr[RT / 8], kr[KEYS / 8];
      if (dk > 0) {
        int nd = (int)(dk < DKC ? dk : DKC);
        ld_tw(qr, qx, ROWQ, qsd, 0, nd, dt);
        ld_tw(kr, kx, KO, ksd, 0, nd, dt);
      }
      for (int64_t dc = 0; dc < dk; dc += DKC) {
        int nd = (int)(dk - dc < DKC ? dk - dc : DKC);
        __syncthreads();
        st_tw(Qc, QS, qr, dt);
        st_tw(Kc, KS, kr, dt);
        __syncthreads();
        if (dc + DKC < dk) {
          int nn = (int)(dk - dc - DKC < DKC ? dk - dc - DKC : DKC);
          ld_tw(qr, qx, ROWQ, qsd, dc + DKC, nn, dt);
          ld_tw(kr, kx, KO, ksd, dc + DKC, nn, dt);
        }
        if (nd == DKC) {
#pragma unroll 2
          for (int d = 0; d < DKC; d++)
            dot_step<A, RPT>(Qc + d * QS + ty * RPT, Kc + d * KS + tx * 4, s);
        } else {
#pragma unroll 1
          for (int d = 0; d < nd; d++)
            dot_step<A, RPT>(Qc + d * QS + ty * RPT, Kc + d * KS + tx * 4, s);
        }
      }
#pragma unroll
      for (int rr = 0; rr < RPT; rr++)
#pragma unroll
        for (int x = 0; x < 4; x++)
          P[(tx * 4 + x) * PS + ty * RPT + rr] = s[rr][x] * scale;
      __syncthreads();
      if (scores) {
        /* The block's present keys' scores, a row's keys by consecutive
           threads. */
        for (int e = tid; e < RT * KEYS; e += AT) {
          int r = e / KEYS, j = e % KEYS;
          if (r < c.rows && (VIS[r] >> j) & 1)
            SC[score_at(w, c, r, j0 + j)] = P[j * PS + r];
        }
        continue;
      }

      /* Phase A: output 1 on the visible pairs, V of a thread's at once,
         hidden pairs -inf, each thread's greatest. */
      {
        int r = tid % RT, k = tid / RT;
        unsigned long long vis = r < c.rows ? VIS[r] : 0;
        if (rescores)
          for (int j1 = k; j1 < KEYS; j1 += G * V) {
            A x[NX_ATT_MOST_V] = {};
            int rr[NX_ATT_MOST_V] = {};
            int64_t jj[NX_ATT_MOST_V];
#pragma unroll
            for (int v = 0; v < NX_ATT_MOST_V; v++) {
              int j = j1 + G * v;
              bool on = v < V && j < nk && ((vis >> j) & 1);
              x[v] = on ? P[j * PS + r] : (A)0;
              rr[v] = r;
              jj[v] = on ? j0 + j : -1;
            }
            rescore<A>(w, c, V, x, rr, jj);
#pragma unroll
            for (int v = 0; v < NX_ATT_MOST_V; v++)
              if (jj[v] >= 0) P[(j1 + G * v) * PS + r] = x[v];
          }
        A mx = -INFINITY;
        if (vis)
          for (int j = k; j < nk; j += G) {
            A x = (vis >> j) & 1 ? P[j * PS + r] : (A)-INFINITY;
            P[j * PS + r] = x;
            mx = greatest(mx, x);
          }
        RED[k * RT + r] = mx;
      }
      /* The first chunk of v in flight through the softmax, issued past
         output 1, whose run holds the most registers. */
      R vr[VKC * DVC / AT];
      ld_vw<R, VKC * DVC / AT, DVC>(vr, vx, VO, nk < VKC ? nk : VKC, vsd, cbase, dv, dt);
      __syncthreads();
      if (tid < RT && tid < c.rows && VIS[tid]) {
        A mx = M[tid];
        for (int k = 0; k < G; k++) mx = greatest(mx, RED[k * RT + tid]);
        MX[tid] = mx;
      }
      __syncthreads();
      /* Phase B: the weights, 0 where the greatest is -inf or the row sees
         no key. */
      {
        int r = tid % RT, k = tid / RT;
        bool on = r < c.rows && VIS[r] != 0 && MX[r] != (A)-INFINITY;
        A mx = on ? MX[r] : (A)0;
        for (int j = k; j < nk; j += G)
          P[j * PS + r] = on ? exp_(P[j * PS + r] - mx) : (A)0;
      }
      __syncthreads();
      /* Phase C: lane i sums terms i, i + 8, ... from +0. */
      {
        int r = tid % RT, k = tid / RT;
        if (r < c.rows && VIS[r] != 0)
          for (int i = k; i < 8; i += G) {
            A t = 0;
            for (int j = i; j < nk; j += 8) t = t + P[j * PS + r];
            LANE[r * 8 + i] = t;
          }
      }
      __syncthreads();
      /* Phase D: the lanes' tree, l, m and alpha. */
      if (tid < RT) {
        A al = 1;
        if (tid < c.rows && VIS[tid] != 0 && MX[tid] != (A)-INFINITY) {
          A *ln = LANE + tid * 8, mx = MX[tid];
          for (int hh = 4; hh > 0; hh /= 2)
            for (int i = 0; i < hh; i++) ln[i] = ln[i] + ln[i + hh];
          al = exp_(M[tid] - mx);
          L[tid] = fma_(al, L[tid], ln[0]);
          M[tid] = mx;
        }
        AL[tid] = al;
      }
      __syncthreads();
      /* Phase E: the weights of the pairs output 2 drops, 0, past the
         rows' sums. */
      if (keeps) {
        int r = tid % RT, k = tid / RT;
        if (r < c.rows) {
          unsigned long long kp = KEEP[r];
          for (int j = k; j < nk; j += G)
            if (!((kp >> j) & 1)) P[j * PS + r] = (A)0;
        }
        __syncthreads();
      }

      /* The block's products y from +0, by chunks of VKC keys, then
         o = alpha o + y, fused. A chunk holding a value not finite takes
         the pairs its rows see and keep alone. */
      A y[RPT][DPT];
#pragma unroll
      for (int rr = 0; rr < RPT; rr++)
#pragma unroll
        for (int x = 0; x < DPT; x++) y[rr][x] = 0;
      for (int vk = 0; vk < nk; vk += VKC) {
        int nv = nk - vk < VKC ? nk - vk : VKC;
        __syncthreads();
        int bad = st_vw(Vc, vr, dt);
        bad = __syncthreads_or(bad);
        if (vk + VKC < nk) {
          int nn = nk - vk - VKC < VKC ? nk - vk - VKC : VKC;
          ld_vw<R, VKC * DVC / AT, DVC>(vr, vx, VO + vk + VKC, nn, vsd, cbase, dv, dt);
        }
        if (!bad && nv == VKC) {
#pragma unroll 2
          for (int jj = 0; jj < VKC; jj++)
            pv_step<A, RPT, DPT>(P + (vk + jj) * PS + ty * RPT, Vc + jj * DVC + tx * DPT, y);
        } else if (!bad) {
#pragma unroll 1
          for (int jj = 0; jj < nv; jj++)
            pv_step<A, RPT, DPT>(P + (vk + jj) * PS + ty * RPT, Vc + jj * DVC + tx * DPT, y);
        } else {
          for (int jj = 0; jj < nv; jj++) {
            const A *pr = P + (vk + jj) * PS + ty * RPT, *vv = Vc + jj * DVC + tx * DPT;
#pragma unroll
            for (int rr = 0; rr < RPT; rr++) {
              unsigned long long use =
                  VIS[ty * RPT + rr] & (keeps ? KEEP[ty * RPT + rr] : ~0ull);
              if (!((use >> (vk + jj)) & 1)) continue;
#pragma unroll
              for (int x = 0; x < DPT; x++) y[rr][x] = fma_(pr[rr], vv[x], y[rr][x]);
            }
          }
        }
      }
#pragma unroll
      for (int rr = 0; rr < RPT; rr++) {
        A al = AL[ty * RPT + rr];
#pragma unroll
        for (int x = 0; x < DPT; x++) o[rr][x] = fma_(al, o[rr][x], y[rr][x]);
      }
    }

    if (scores) continue;
    /* The rows' results: o and lse, or this part's state. One loop over
       the thread's elements, out of registers. */
    __syncthreads();
    A ol[RPT * DPT];
#pragma unroll
    for (int rr = 0; rr < RPT; rr++)
#pragma unroll
      for (int x = 0; x < DPT; x++) ol[rr * DPT + x] = o[rr][x];
    const results<A> to(w, c);
#pragma unroll 1
    for (int rr = 0; rr < RPT; rr++) {
      int r = ty * RPT + rr;
      if (r >= c.rows) continue;
      const int64_t at = to.o(r);
#pragma unroll 1
      for (int x = 0; x < DPT; x++) {
        int64_t col = cbase + tx * DPT + x;
        if (col < dv) to.put_o(at, col, ol[rr * DPT + x], L[r]);
      }
    }
    if (tid < c.rows && cb == 0) to.put_lse(tid, M[tid], L[tid]);
  }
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

/* The matrix-unit kernel: float16 or bfloat16 q, k and v into a float32
   accumulator. Eight warps take 128 rows, a warp 16, against blocks of
   64 keys:

     q tile --> shared, once a tile
     per block: S = q k^T (8 key tiles x dk/16 steps); scale, output 1,
       hidden -inf; the row's greatest, the weights, lanes 2t and 2t + 1
       in the thread, the tree across the quad (xor 2, xor 1): nx.cpu's
       lane order; p rounded into A fragments; per pair of tiles of 8
       columns, y = p v from +0 (4 steps), v by ldmatrix.trans, then
       o = alpha o + y, fused
     o --> shared, whole rows --> the output

   Shared memory holds q's tile and one block of k and one of v. The next
   block's k is in flight (cp.async) under this one's softmax and p v, and
   its v under its own q k^T, so a block takes two barriers: k's region is
   free and v is here; v's region is free and the next k is here.

   Registers bound this kernel: o and S are 96 of a thread's 255. q k^T
   holds one step's fragments, since the products of a subcore's other warp
   cover their loads, and a second step's would have ptxas order the whole
   kernel for registers. What most launches never do (outputs 1 and 2, paged
   keys, rows that are not 16-byte words, values that are not finite) is out
   of line, in programs of the unit's own, so that the rest spills nothing. No
   array is indexed by a variable, which would put it on the stack.

   dk at most NX_ATT_MMA_DK, any dv by chunks of 128 columns. */

constexpr int MMA_RT = 128, MMA_DVC = NX_ATT_COLUMNS, MMA_DK = NX_ATT_MMA_DK;
constexpr int MMA_S = MMA_DK + 8; /* a staged row, in 16-bit elements */
static_assert(MMA_DVC == MMA_DK, "q's, k's and v's rows are staged alike");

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

/* The greater of a and b, a NaN where one is. */
__device__ __forceinline__ float max_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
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

__device__ __forceinline__ void copy16(uint16_t *s, const uint16_t *x) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_at(s)), "l"(x)
               : "memory");
}

/* Eight elements of a row of x from element [a], -1 for an absent row, by
   [st], the first [n] of them, then zeros, into [s]: by cp.async where they
   are 16 bytes of x, so that they are in flight until a wait. */
__device__ __forceinline__ void chunk(uint16_t *s, const uint16_t *x,
                                      int64_t a, int64_t st, int64_t n) {
  if (a >= 0 && st == 1 && n >= 8 && (uintptr_t)(x + a) % 16 == 0) {
    copy16(s, x + a);
    return;
  }
#pragma unroll 1
  for (int e = 0; e < 8; e++) s[e] = a >= 0 && e < n ? x[a + e * st] : 0;
}

__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

/* Waits for every copy of the thread, then for the group: what its threads
   staged is in shared memory. */
__device__ __forceinline__ void staged() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
}

/* A row's [n] elements in whole steps of 16 of them, as the products read. */
__device__ __forceinline__ int64_t steps16(int64_t n) { return (n + 15) / 16 * 16; }

/* The unit's rows of q into S: a thread copies chunk tid % 16 of rows
   tid / 16 + 16 h, so that a warp reads two rows. */
__device__ __forceinline__ void stage_q(const u64 *w, const unit &c, uint16_t *S) {
  const u64 *d = desc(w, NX_ATT_Q);
  const uint16_t *x = (const uint16_t *)base(w, d);
  const rows at = rows_of(w, c, NX_ATT_Q);
  const int e = threadIdx.x % 16 * 8;
  const int64_t st = stride(d, (int)w[NX_ATT_NLEAD] + 2), n = hw(w, NX_ATT_DK);
  if (e < steps16(n))
#pragma unroll 1
    for (int r = threadIdx.x / 16; r < MMA_RT; r += AT / 16)
      chunk(S + r * MMA_S + e, x, r < c.rows ? at(r) + e * st : -1, st, n - e);
  commit();
}

/* The keys of a unit's blocks, k's or v's, as a thread copies them: chunk
   tid % 16 of keys tid / 16 + 16 h, by the address of the thread's first one
   at key 0. They are whole where the keys are dense and their rows are steps
   of 16 elements that lie on 16 bytes. */
struct keys_of {
  const uint16_t *at;
  uint16_t *s;
  int64_t st;
  bool in, whole;

  __device__ __forceinline__ keys_of(const u64 *w, const unit &c, int f,
                                     uint16_t *S, int64_t from, int64_t n) {
    const u64 *d = desc(w, f);
    const int nl = (int)w[NX_ATT_NLEAD], row = threadIdx.x / 16;
    const int e = threadIdx.x % 16 * 8;
    const int64_t first = f == NX_ATT_K ? c.ka : c.va;
    st = stride(d, nl + 1);
    in = e < steps16(n);
    s = S + row * MMA_S + e;
    at = (const uint16_t *)base(w, d) + first + c.kh * stride(d, nl) + row * st + from + e;
    whole = w[NX_ATT_PAGE] == 0 && dim_stride(w, f) == 1 && n % 16 == 0 &&
            ((uintptr_t)at | 2 * st) % 16 == 0;
  }

  /* The whole keys of block [x], its present ones the bits of [here]. */
  __device__ __forceinline__ void stage(int64_t x, u64 here) const {
    const uint16_t *a = at + x * KEYS * st;
    if (in && here == ~0ull) {
#pragma unroll
      for (int h = 0; h < KEYS / 16; h++) copy16(s + 16 * h * MMA_S, a + 16 * h * st);
    } else if (in) {
#pragma unroll 1
      for (int h = 0; h < KEYS / 16; h++)
        if ((here >> (16 * h + threadIdx.x / 16)) & 1) copy16(s + 16 * h * MMA_S, a + 16 * h * st);
        else *(uint4 *)(s + 16 * h * MMA_S) = make_uint4(0, 0, 0, 0);
    }
    commit();
  }

  /* The keys of block [x], of any layout. */
  static __device__ __noinline__ void any(const u64 *w, const unit &c, int f,
                                          uint16_t *S, int64_t from, int64_t n,
                                          int64_t x0) {
    const uint16_t *x = (const uint16_t *)base(w, desc(w, f));
    const int64_t j0 = x0 * KEYS + threadIdx.x / 16, st = dim_stride(w, f);
    const int e = threadIdx.x % 16 * 8;
    if (e >= steps16(n)) return;
    int64_t a[KEYS / 16]; /* the keys' table entries read at once */
#pragma unroll
    for (int h = 0; h < KEYS / 16; h++) {
      int64_t k = -1, v = -1;
      if (j0 + 16 * h < c.len) key_at(w, c, j0 + 16 * h, &k, &v);
      a[h] = f == NX_ATT_K ? k : v;
    }
#pragma unroll
    for (int h = 0; h < KEYS / 16; h++)
      chunk(S + (16 * h + threadIdx.x / 16) * MMA_S + e, x,
            a[h] < 0 ? -1 : a[h] + (from + e) * st, st, n - e);
    commit();
  }
};

/* Output 1 on the visible pairs among an mma thread's 32 scores s[n][e]
   (rows r0 + 8 (e / 2), keys 8 n + 2 t4 + e % 2), a fragment's four at a
   time, VV of them a run of the tape: 32 / VV runs a block. The
   fragment's index stays a loop's, its scores moved by selects, so that s
   stays in registers. */
template <int VV>
__device__ __forceinline__ void rescore_units(const u64 *w, const unit &c,
                                              float (&s)[8][4], int r0,
                                              int t4, int64_t j0,
                                              const u64 (&vis)[2]) {
#pragma unroll 1
  for (int n = 0; n < 8; n++) {
    float x[4];
    int rr[4];
    int64_t jj[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      x[e] = s[0][e];
#pragma unroll
      for (int m = 1; m < 8; m++)
        if (m == n) x[e] = s[m][e];
      const int j = 8 * n + 2 * t4 + e % 2;
      rr[e] = r0 + 8 * (e / 2);
      jj[e] = (vis[e / 2] >> j) & 1 ? j0 + j : -1;
    }
#pragma unroll
    for (int h = 0; h < 4; h += VV) rescore<float>(w, c, VV, x + h, rr + h, jj + h);
#pragma unroll
    for (int e = 0; e < 4; e++)
#pragma unroll
      for (int m = 0; m < 8; m++)
        if (m == n && jj[e] >= 0) s[m][e] = x[e];
  }
}

/* [x] at the thread's pairs whose bit of its row's word in [m] is 0. */
__device__ __forceinline__ void fill(float (&s)[8][4], const u64 (&m)[2], int t4,
                                     float x) {
  if (__all_sync(0xffffffff, (m[0] & m[1]) == ~0ull)) return;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const unsigned b[2] = {(unsigned)m[h] >> (2 * t4), (unsigned)(m[h] >> 32) >> (2 * t4)};
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (!((b[n / 4] >> (8 * (n % 4) + e)) & 1)) s[n][2 * h + e] = x;
  }
}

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

/* The unit's rows of o from column [c0] on, or this part's a, from [O], rows
   of MMA_S floats, past its columns the row's l: a thread stores 8 columns at
   a time, at once where they are 16 bytes of a 16-bit o. */
__device__ __forceinline__ void store_rows(const results<float> &d, int n,
                                           int64_t dv, int64_t c0,
                                           const float *O) {
  constexpr int N = MMA_DVC / 8;
#pragma unroll 1
  for (int e = threadIdx.x; e < n * N; e += AT) {
    const int r = e / N;
    const int64_t col = c0 + e % N * 8;
    if (col >= dv) continue;
    const float *x = O + r * MMA_S, l = x[MMA_DVC];
    const int64_t at = d.o(r);
    const float4 lo = ((const float4 *)x)[e % N * 2], hi = ((const float4 *)x)[e % N * 2 + 1];
    float y[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    if (d.dt >= 0) {
      if (l != 0) divide(y, l); /* else y is 0 */
#pragma unroll
      for (int i = 0; i < 8; i++) y[i] = y[i] + 0.f;
    }
    uint16_t *p = (uint16_t *)d.x + at + col;
    if (narrow(d.dt) && d.step == 1 && col + 8 <= dv && (uintptr_t)p % 16 == 0) {
      unsigned h[4];
#pragma unroll
      for (int i = 0; i < 4; i++)
        h[i] = d.dt == NX_BFLOAT16 ? pack2<true>(y[2 * i], y[2 * i + 1])
                                   : pack2<false>(y[2 * i], y[2 * i + 1]);
      *(uint4 *)p = make_uint4(h[0], h[1], h[2], h[3]);
      continue;
    }
#pragma unroll 1
    for (int i = 0; i < 8 && col + i < dv; i++) {
      if (d.dt < 0) ((float *)d.x)[at + col + i] = y[i];
      else wr(d.x, at + (col + i) * d.step, d.dt, y[i]);
    }
  }
}

/* The unit's programs, each doing what the last leaves to it: WHOLE takes
   dense keys in whole rows (keys_of) and a pair program of output 0 alone;
   ANY, any keys and program; CAREFUL, any values. A value that is not finite
   makes every row's o of its column so, a weight of 0 included, so the first
   two look at o alone. SCORES stores the pairs' scores: in another program,
   its loop, never run, would still cost ptxas the softmax's registers. */
enum { WHOLE, ANY, CAREFUL, SCORES, DONE };

/* Unit [u] by chunk [cb] of columns under [HOW]: DONE, or the program that
   does it. */
template <int HOW>
__device__ __forceinline__ int mma_unit(const u64 *w, int64_t cb, int64_t u) {
  extern __shared__ __align__(16) unsigned char smem[];
  uint16_t *Qs = (uint16_t *)(smem + (size_t)w[NX_ATT_SHARED]);
  uint16_t *Ks = Qs + MMA_RT * MMA_S, *Vs = Ks + KEYS * MMA_S;
  u64 *SEEN = (u64 *)(Vs + KEYS * MMA_S);

  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int t4 = lane % 4, r0 = warp * 16 + lane / 4; /* rows r0, r0 + 8 */
  const bool bf = (w[NX_ATT_DT] & 0xff) == NX_BFLOAT16;
  const int64_t dk = hw(w, NX_ATT_DK), dv = hw(w, NX_ATT_DV);
  const int nks = (int)((dk + 15) / 16);
  int64_t kb0, kb1;
  part_blocks(w, &kb0, &kb1);
  const float scale = (float)__longlong_as_double((long long)w[NX_ATT_SCALE]);
  /* The lane's addresses in q, k and v, the fragments' offsets from them
     constants. */
  const int mi = lane / 8;
  const unsigned qa = smem_at(Qs + (warp * 16 + lane % 16) * MMA_S + (lane / 16) * 8);
  const unsigned ka = smem_at(Ks + (8 * (mi / 2) + lane % 8) * MMA_S + (mi % 2) * 8);
  const unsigned va = smem_at(Vs + ((mi % 2) * 8 + lane % 8) * MMA_S + 8 * (mi / 2));

  const int64_t cbase = cb * MMA_DVC;
  const int ndv = (int)(dv - cbase < MMA_DVC ? (dv - cbase > 0 ? dv - cbase : 0) : MMA_DVC);
  const unit c = unit_of(w, u);
  const row_bits vis(w, c, NX_ATT_BITS);
  const u64 *vw[2] = {vis(r0), vis(r0 + 8)}, *kw[2] = {};
  if (HOW != WHOLE) {
    const row_bits kept(w, c, NX_ATT_KEEP);
    kw[0] = kept(r0), kw[1] = kept(r0 + 8);
  }
  const keys_of ks(w, c, NX_ATT_K, Ks, 0, dk);
  const keys_of vs(w, c, NX_ATT_VALUES, Vs, cbase, ndv);
  if (HOW == WHOLE && __syncthreads_or(!ks.whole || !vs.whole)) return ANY;
  const int64_t nb = (c.len + KEYS - 1) / KEYS;
  blocks<MMA_RT> seen = {(int)first_block(c, kb0), (int)(kb1 < nb ? kb1 : nb), 0};

  float m[2], l[2], o[MMA_DVC / 8][4];
  __syncthreads(); /* the previous unit's readers are done */
  stage_q(w, c, Qs);

#pragma unroll
  for (int x = 0; x < 2; x++) m[x] = -INFINITY, l[x] = 0;
#pragma unroll
  for (int n = 0; n < MMA_DVC / 8; n++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[n][e] = 0;

  auto stage_k = [&](int64_t x) __attribute__((always_inline)) {
    if (HOW != WHOLE) keys_of::any(w, c, NX_ATT_K, Ks, 0, dk, x);
    else ks.stage(x, present<false>(w, c, x * KEYS));
  };
  auto stage_v = [&](int64_t x) __attribute__((always_inline)) {
    if (HOW != WHOLE) keys_of::any(w, c, NX_ATT_VALUES, Vs, cbase, ndv, x);
    else vs.stage(x, present<false>(w, c, x * KEYS));
  };
  int kb = seen.next(w, c, seen.first, SEEN);
  if (kb < seen.end) stage_k(kb), stage_v(kb);
  staged();
  while (kb < seen.end) {
    const int64_t j0 = (int64_t)kb * KEYS;
    const int kn = seen.next(w, c, kb + 1, SEEN);
    const u64 here = present<HOW != WHOLE>(w, c, j0);
    u64 sees[2], keeps[2]; /* the thread's rows' visible and kept keys */
#pragma unroll
    for (int x = 0; x < 2; x++) {
      sees[x] = r0 + 8 * x < c.rows ? here & (vw[x] ? vw[x][kb] : ~0ull) : 0;
      keeps[x] = HOW != WHOLE && kw[x] ? kw[x][kb] : ~0ull;
    }

    /* S = q k^T by steps of 16 dimensions. Each dtype's loop is of its own,
       so that no mma issues predicated off. */
    float s[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0;
    auto qk = [&](auto bfc) __attribute__((always_inline)) {
      for (int i = 0; i < nks; i++) {
        unsigned qf[4], kf[4][4];
        ldsm4(qf, qa + 32 * i);
#pragma unroll
        for (int n = 0; n < 4; n++) ldsm4(kf[n], ka + 2 * (16 * n * MMA_S) + 32 * i);
#pragma unroll
        for (int n = 0; n < 4; n++) {
          mma16816<decltype(bfc)::value>(s[2 * n], qf, kf[n][0], kf[n][1]);
          mma16816<decltype(bfc)::value>(s[2 * n + 1], qf, kf[n][2], kf[n][3]);
        }
      }
    };
    if (bf) qk(std::true_type());
    else qk(std::false_type());

    staged(); /* k's region is free, v is here */
    if (kn < seen.end) stage_k(kn);
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) s[n][e] = s[n][e] * scale;

    if (HOW == SCORES) {
      /* The thread's pairs' scores where their keys are present. */
      float *const SC = (float *)w[NX_ATT_HEADER + w[NX_ATT_WORK]];
#pragma unroll 1
      for (int q = 0; q < 32; q++) {
        int r = r0 + 8 * (q % 4 / 2), j = 8 * (q / 4) + 2 * t4 + q % 2;
        if ((sees[q % 4 / 2] >> j) & 1) SC[score_at(w, c, r, j0 + j)] = s[q / 4][q % 4];
      }
      staged();
      kb = kn; /* v is not read */
      continue;
    }

    /* Output 1 on the thread's visible pairs. */
    if (HOW != WHOLE && w[NX_ATT_FLAGS] & NX_ATT_SCORE && (sees[0] | sees[1])) {
      const int V = (int)w[NX_ATT_V];
      if (V >= 4) rescore_units<4>(w, c, s, r0, t4, j0, sees);
      else if (V == 2) rescore_units<2>(w, c, s, r0, t4, j0, sees);
      else rescore_units<1>(w, c, s, r0, t4, j0, sees);
    }

    /* The softmax of rows r0 (x = 0) and r0 + 8 (x = 1), in registers. */
    fill(s, sees, t4, -INFINITY);
    float mx[2], at[2], l0[2] = {0, 0}, l1[2] = {0, 0}, alpha[2];
#pragma unroll
    for (int x = 0; x < 2; x++) {
      float g[8];
#pragma unroll
      for (int n = 0; n < 8; n++) g[n] = max_nan(s[n][2 * x], s[n][2 * x + 1]);
#pragma unroll
      for (int h = 4; h > 0; h /= 2)
#pragma unroll
        for (int n = 0; n < h; n++) g[n] = max_nan(g[n], g[n + h]);
      mx[x] = max_nan(g[0], m[x]);
    }
#pragma unroll
    for (int h = 1; h < 3; h++)
#pragma unroll
      for (int x = 0; x < 2; x++) mx[x] = max_nan(mx[x], __shfl_xor_sync(0xffffffff, mx[x], h));
    /* Where m' is a NaN or inf, a weight is a NaN: the weights are some
       numbers here, and alpha, a NaN, makes l and o NaNs. Where m' is
       -inf, every weight is 0. */
#pragma unroll
    for (int x = 0; x < 2; x++) at[x] = mx[x] == -INFINITY ? 0.f : mx[x];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int x = 0; x < 2; x++) {
        s[n][2 * x] = exp_neg(s[n][2 * x] - at[x]);
        s[n][2 * x + 1] = exp_neg(s[n][2 * x + 1] - at[x]);
        l0[x] = l0[x] + s[n][2 * x], l1[x] = l1[x] + s[n][2 * x + 1];
      }
    /* lanes i and i + 4 (xor 2), then i + 2 (xor 1), then i + 1 */
#pragma unroll
    for (int h = 2; h > 0; h--)
#pragma unroll
      for (int x = 0; x < 2; x++) {
        l0[x] = l0[x] + __shfl_xor_sync(0xffffffff, l0[x], h);
        l1[x] = l1[x] + __shfl_xor_sync(0xffffffff, l1[x], h);
      }
#pragma unroll
    for (int x = 0; x < 2; x++) {
      const bool on = sees[x] != 0 && mx[x] != -INFINITY;
      const float al = mx[x] < INFINITY ? exp_neg(m[x] - at[x]) : NAN;
      alpha[x] = on ? al : 1.f;
      l[x] = on ? fmaf(al, l[x], l0[x] + l1[x]) : l[x];
      m[x] = on ? mx[x] : m[x];
    }
    /* The weights of the pairs output 2 drops, 0, past the row's sum. */
    fill(s, keeps, t4, 0.f);

    /* whether a value of the block is not finite */
    int bad = 0;
    if (HOW == CAREFUL) {
      const uint16_t ex = bf ? 0x7f80 : 0x7c00;
#pragma unroll 1
      for (int e = tid; e < KEYS * ndv; e += AT)
        bad |= (Vs[e / ndv * MMA_S + e % ndv] & ex) == ex;
      bad = __syncthreads_or(bad);
    }
    if (HOW != CAREFUL || !bad) {
      /* o = alpha o + p v, p from the score fragments, rounded into v's
         dtype: a pair of tiles' products from +0, then fused into o. */
      auto pv = [&](auto bfc) __attribute__((always_inline)) {
        constexpr bool BF = decltype(bfc)::value;
        unsigned pa[4][4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          pa[kk][0] = pack2<BF>(s[2 * kk][0], s[2 * kk][1]);
          pa[kk][1] = pack2<BF>(s[2 * kk][2], s[2 * kk][3]);
          pa[kk][2] = pack2<BF>(s[2 * kk + 1][0], s[2 * kk + 1][1]);
          pa[kk][3] = pack2<BF>(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < MMA_DVC / 8; n += 2) {
          if (8 * n >= ndv) break;
          float y[2][4] = {};
          unsigned vf[4][4];
#pragma unroll
          for (int kk = 0; kk < 4; kk++) ldsm4t(vf[kk], va + 2 * (16 * kk * MMA_S + 8 * n));
#pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            mma16816<BF>(y[0], pa[kk], vf[kk][0], vf[kk][1]);
            mma16816<BF>(y[1], pa[kk], vf[kk][2], vf[kk][3]);
          }
#pragma unroll
          for (int t = 0; t < 2; t++)
#pragma unroll
            for (int e = 0; e < 4; e++)
              o[n + t][e] = fmaf(alpha[e / 2], o[n + t][e], y[t][e]);
        }
      };
      if (bf) pv(std::true_type());
      else pv(std::false_type());
    } else {
      /* The pairs each row sees and keeps, fused in increasing key from
         +0, then fused into o: each key's weights from the quad's thread
         that holds them. */
      const u64 v0 = sees[0] & keeps[0], v1 = sees[1] & keeps[1];
      float y[MMA_DVC / 8][4] = {};
#pragma unroll 1
      for (int j = 0; j < KEYS; j++) {
        const int from = (lane & ~3) | (j % 8) / 2;
        float w0 = 0, w1 = 0;
#pragma unroll
        for (int x = 0; x < 8; x++)
          if (x == j / 8) {
            w0 = j % 2 ? s[x][1] : s[x][0];
            w1 = j % 2 ? s[x][3] : s[x][2];
          }
        const float p0 = __shfl_sync(0xffffffff, w0, from);
        const float p1 = __shfl_sync(0xffffffff, w1, from);
        const bool s0 = (v0 >> j) & 1, s1 = (v1 >> j) & 1;
#pragma unroll
        for (int n = 0; n < MMA_DVC / 8; n++) {
          if (8 * n >= ndv) break;
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const uint16_t x = Vs[j * MMA_S + 8 * n + 2 * t4 + e];
            const float vx = bf ? nx_bf16_to_float(x) : nx_f16_to_float(x);
            if (s0) y[n][e] = fmaf(p0, vx, y[n][e]);
            if (s1) y[n][2 + e] = fmaf(p1, vx, y[n][2 + e]);
          }
        }
      }
#pragma unroll
      for (int n = 0; n < MMA_DVC / 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[n][e] = fmaf(alpha[e / 2], o[n][e], y[n][e]);
    }
    staged(); /* v's region is free, the next k is here */
    if (kn < seen.end) stage_v(kn);
    kb = kn;
  }

  if (HOW == SCORES) return DONE;
  if (HOW != CAREFUL) {
    float most = 0;
#pragma unroll
    for (int n = 0; n < MMA_DVC / 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) most = max_nan(most, fabsf(o[n][e]));
    if (__syncthreads_or(!(most < INFINITY))) return CAREFUL;
  }

  /* o by whole rows through shared memory, with each row's l past its
     columns, and lse. */
  float *O = (float *)Qs;
  static_assert(2 * MMA_RT == MMA_RT + 2 * KEYS, "o's rows fill q's, k's and v's");
#pragma unroll
  for (int x = 0; x < 2; x++) {
    float *y = O + (r0 + 8 * x) * MMA_S;
#pragma unroll
    for (int n = 0; n < MMA_DVC / 8; n++)
      *(float2 *)(y + 8 * n + 2 * t4) = make_float2(o[n][2 * x], o[n][2 * x + 1]);
    if (t4 == 0) y[MMA_DVC] = l[x];
  }
  __syncthreads();
  const results<float> to(w, c);
  store_rows(to, c.rows, dv, cbase, O);
#pragma unroll
  for (int x = 0; x < 2; x++)
    if (r0 + 8 * x < c.rows && t4 == 0 && cb == 0) to.put_lse(r0 + 8 * x, m[x], l[x]);
  return DONE;
}

/* The group's units under [HOW]: DONE, or the program to run them all by
   next. Each program has a loop of its own: in one loop, ptxas would spill o
   for each. */
template <int HOW> __device__ __forceinline__ int mma_units(const u64 *w) {
  const int64_t dv = hw(w, NX_ATT_DV);
  const int64_t ncols = dv > MMA_DVC ? (dv + MMA_DVC - 1) / MMA_DVC : 1;
  int left = DONE;
  for (int64_t cb = blockIdx.y; cb < ncols; cb += gridDim.y)
    for (int64_t u = blockIdx.x; u < hw(w, NX_ATT_UNITS); u += gridDim.x) {
      const int how = mma_unit<HOW>(w, cb, u);
      left = how == DONE ? left : how;
    }
  return left;
}

__device__ __noinline__ int mma_any(const u64 *w) { return mma_units<ANY>(w); }
__device__ __noinline__ void mma_careful(const u64 *w) { mma_units<CAREFUL>(w); }
__device__ __noinline__ void mma_scores(const u64 *w) { mma_units<SCORES>(w); }

__device__ __forceinline__ void mma(const u64 *w) {
  if (w[NX_ATT_FLAGS] & NX_ATT_SCORES) {
    mma_scores(w);
    return;
  }
  const bool plain = !w[NX_ATT_FLAGS] && !w[NX_ATT_KEEP] && !w[NX_ATT_PAGE];
  int how = plain ? mma_units<WHOLE>(w) : ANY;
  if (how == ANY) how = mma_any(w);
  if (how == CAREFUL) mma_careful(w);
}

} // namespace att

#undef KEYS
#undef AT

/* The paths, each a kernel of its own: ptxas gives a kernel's functions their
   registers together, so paths in one kernel would spill for one another. */

namespace att {
__device__ __forceinline__ void f32(const u64 *w) { simt<float, 128, NX_ATT_COLUMNS>(w); }
__device__ __forceinline__ void f32_r16(const u64 *w) { simt<float, 16, NX_ATT_COLUMNS>(w); }
__device__ __forceinline__ void f64(const u64 *w) { simt<double, 64, 64>(w); }
} // namespace att

#define ATTENTION(name, PATH)                                                  \
  extern "C" __global__ void __launch_bounds__(NX_ATT_THREADS, 1)              \
      name(const __grid_constant__ attention_params p) {                       \
    att::PATH((const u64 *)p.w);                                               \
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
