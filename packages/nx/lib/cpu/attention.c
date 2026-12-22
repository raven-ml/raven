/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Attention (Nx_kernel.S.attention): a softmax over each query row's
   visible keys of their scores, times their values, by blocks of keys
   with a running maximum, sum and accumulator per row (FlashAttention-2's
   forward, Dao 2023, arXiv 2307.08691, Algorithm 1), so that no score
   outlives its block.

   A unit is a lead index's key head, some of its group's query heads and
   some of their rows, at most ROWS rows in all, which share each block of
   keys and values. Where a group's rows fit one unit, as in decoding, its
   keys split into spans of SPAN blocks or, past SPANS spans, of 1 / SPANS
   of the blocks, each holding a key of its lead index a unit, whose
   states join in order (join): the split is set by the shape alone, so
   the threads change no bit. A row's
   keys go in blocks of KEYS
   from key 0, from the block holding its lead index's start up to its
   length; per block and row:

     visible   the pair program's output 0, past the keys the kernel hides
               itself: those below the start or past the length, those of a
               row outside the table read by rows and those whose page table
               entry is out of range, which it never reads
     scores    the row's products with each key, added in increasing
               dimension, each fused (chain order), times the scale,
               rewritten by the program's output 1, -inf where hidden
     update    m' = max (m, scores); α = exp (m - m'); p = exp (s - m');
               l = α l + Σ p over the visible pairs, then p = 0 where the
               program's output 2 drops a visible pair, and acc = α acc +
               Σ p v, each one fused multiply-add, the block's products
               added in chain order from +0

   Units of many rows compute both products on the chain kernel's tiles
   (cpu.h, nx_cpu_kernel), over the keys staged transposed; units of few,
   each row against the keys as they lie and a gemv of the values. Each
   adds the same products in the same order. A row with no visible pair in
   a block leaves its state as it was, and a block no row of the unit sees
   is skipped before its keys are read. A row whose hidden or dropped
   pairs in a block hold a value that is not finite adds its kept pairs'
   products alone, in the same order: such a value never reaches o. Each
   row's arithmetic is a function of its own pairs, the blocks from key 0
   and its spans, so the threads and the extents other than the keys',
   their dimensions, the rows and the group's change no bit.

   Each unit classes its blocks first by the ranges of the mask's output
   0 over its box of pairs (Classes): a block the mask hides from every
   pair of the unit is skipped, one it shows to every pair is read without
   running the mask. A mask that reads no lead index, head or score is
   classed once a call per tile of rows and block, by its ranges, then
   where they leave the block mixed by running it at lead index 0 and
   head 0 (shared).

   Bound (nx_cpu.mli), barring overflow and underflow, for a row of t
   keys in n blocks, scores s within [-b, b], m the final maximum, u the
   accumulator's unit roundoff (2^-24 or 2^-53) and u' = u / (1 - u). The
   errors are in log space, which composes by addition: a rounding
   multiplies by 1 + δ, |δ| <= u, and |ln (1 + δ)| <= u'. exp is within 2
   ulps, ranks from the correctly rounded value, each rank at most a
   factor 1 + 2u: 4u + u' <= 5u'. log is within k ulps (1 in float32, 2 in
   float64) of the correctly rounded value, so within
   (1 + u) (1 + 2u)^k - 1 <= e^(λu) - 1 relative, λ = 2k + 1.
   1. Exponents. p_j = exp (s_j - m_k) and α_i = exp (m_(i-1) - m_i) each
      round their difference once, by at most u times its size. A key's
      weight in l and acc is p_j times the α of each later block of its
      span and the exp scaling it at each later join, whose differences
      telescope to m - s_j, as m only rises: at most
      u (m - s_j) <= 2bu in all. Averaged over l's terms, x_j = m - s_j
      >= 0, one of them 0: ln Σ π_j e^(u x_j), π_j = e^(-x_j) / Σ e^(-x),
      is the integral over β in [1 - u, 1] of the mean of x under
      e^(-βx), and β times that mean is its entropy less ln Σ e^(-βx),
      at most ln t: u' ln t in all, and -u ln t below.
   2. l. A key's term passes p_j's exp (5u'), its block's sum (at most 7
      additions in its lane and 3 in the lanes' tree, 10u') and the fused
      α l + Σ p (u'); each later block's α (exp 5u') and fused α l + Σ p
      (u'): 6u'. A join scales one state by one exp and adds it in one
      fused multiply-add, as a block's α does: a key of a span of n_s
      blocks of s spans passes at most n_s - 1 later blocks and s - 1
      joins, each 6u', and n_s + s - 1 <= n. With 1's u' ln t, the
      computed l' is within (6n + 10 + ln t) u' of l = Σ e^(s_j - m) in
      log space.
   3. lse = m + log l', l in [1, t]: log errs by
      (e^(λu) - 1) |ln l'| <= (e^(λu) - 1) (ln t + (6n + 10 + ln t) u'),
      the addition by u' |lse|: e^(λu) (6n + 10 + ln t) u'
      + (e^(λu) - 1) ln t + u' |lse|.
   4. A weight at an element of o, p_j Π α / l with that element's
      rounding of the division: the exponents' 2bu, p_j's exp (5u'), each
      later block's or join's (exp 5u'), l's (6n + 10 + ln t) u' and the
      division's u': within 2bu + (11n + 11 + ln t) u' of s_j - L. The
      sums of products round a term once at each fused product of its
      block from its own on, at most min (t, 64), and once at each fused
      α acc + Σ p v from its block's on and each join, at most n:
      γ(min (t, 64) + n), within nx.cpu's error factor γ(t + 1), where
      one chain over the t keys would pass t.
   The ε nx_cpu.mli states covers 3 and 4's (11n + 11 + ln t) u':
   e^(λu) (11n + 11 + ln t) u' + (e^(λu) - 1) ln t + u' |lse|.

   At the end o = acc / l + 0, rounded once to o's dtype, and
   lse = m + log l; a row of l = 0 has o = +0 and lse = -inf. Scores,
   weights, sums and accumulators are in the accumulator, lse's dtype,
   float32 or float64; narrower operands are widened on load. Values of the
   accumulator's dtype whose dimension steps one element are read in place;
   keys are staged transposed, or for few rows of float32 read in place
   where of unit steps. Each accumulator's units are attention_body.h's. */

#include <math.h>
#include <stdatomic.h>
#include <string.h>

#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "cpu.h"
#include "nx_kinds.h"

/* The rows a unit holds at most, and the keys of a block. KEYS fixes the
   association: a row's blocks start at multiples of it. */
#define ROWS 64
#define KEYS 64
/* The most bytes a shared mask's output is kept in for the units. */
#define VISIBLE_BYTES (1 << 20)
/* A span's least blocks, and a row's most spans. */
#define SPAN 8
#define SPANS 64

/* The door's operands, in order: o, lse, q, k, v, then the page table where
   paged, its rows, the lengths and the starts where given, then the
   loads. */
enum { O, LSE, Q, K, V };

/* A run of a block's keys that one step reaches, from key [j] of the
   block: [n] keys, key i's key and value at positions ka + i·kk and
   va + i·vk of their arrays. */
typedef struct {
  int j, n;
  int64_t ka, kk, va, vk;
} run;

/* Rows from which a unit's products run on the chain kernel's tiles; fewer
   take a gemv of each row. Both add in chain order. */
#define CHAIN_ROWS 12

/* A block's class for a unit's rows (Classes): its mask false at every
   pair, true at every pair, or either. */
enum { HIDDEN, SHOWN, MIXED };

typedef struct {
  const nx_array *a; /* the door's descriptors */
  const nx_array *table, *rows, *lengths, *starts;
  int rank, lead; /* q's rank, its lead axes */
  int64_t ext[NX_MAX_RANK];
  int64_t hq, hk, g, tq, tk, dk, dv;
  int64_t pages, page, max_pages;
  int dt, acc, odt, w; /* q's dtype, the accumulator's, o's and its
                          element's bytes */
  double scale;
  /* Units: heads of a group and rows of a head each holds. */
  int64_t hg, tr, chunks, tiles;
  /* Each unit's keys in spans of [span] keys, [spans] of them. Where
     spans > 1, the spans that hold a key of their lead index's [start,
     len), unit u's at [live] from begin[u] up to begin[u + 1], each
     u · spans + s in increasing key, are units of their own, whose maxima,
     sums and products, [pr] rows of each, [parts] holds in that order where
     a unit's live spans are other than one, else NULL. */
  int64_t spans, span, pr;
  int64_t *begin, *live;
  void *parts;
  /* The program, where an output is not the default: [mask] where output 0
     is not [true], [score] where output 1 is not the score itself, [keep]
     where output 2 is not [true]. */
  const nx_cpu_prog *prog;
  nx_cpu_places pl;
  int mask, score, keep;
  /* Keys and values read in place. */
  int k_in, v_in;
  /* The ranges of the mask's output 0 bound over the tiles' loop
     (Classes), else NULL, every block then mixed. */
  nx_cpu_prog *ranges;
  nx_cpu_places rpl;
  int64_t blocks;
  /* The block of the least start, 0 without starts: no lead index reads a
     block before it, so no class before it is computed. */
  int64_t first;
  /* Classes of a tile's blocks where every lead index and head's are one
     (shared), else NULL. */
  uint8_t *cls;
  /* The mask's output 0 at each mixed block of each tile, its rows KEYS
     apart, where [cls] is and it fits VISIBLE_BYTES, else NULL. */
  uint8_t *visible;
  int64_t kd, vd; /* the keys' and values' steps along their dimension */
  nx_cpu_gemv gemv;
  nx_cpu_kernel pv;
  int nr;
  atomic_int failed;
} att;

/* Lead index [b]'s position in [x], whose first [lead] axes are [ext]'s. */
static int64_t lead_at(const nx_array *x, int lead, const int64_t *ext,
                       int64_t b) {
  int64_t at = x->offset;
  for (int i = lead - 1; i >= 0; i--) {
    at += b % ext[i] * x->dim[x->rank + i];
    b /= ext[i];
  }
  return at;
}

static inline int64_t step(const nx_array *x, int axis) {
  return x->dim[x->rank + axis];
}

/* Lead index [b]'s entry of [x], [lead…], within [0, tk]. */
static int64_t bound_of(const att *c, const nx_array *x, int64_t b) {
  int64_t l = ((const int64_t *)x->base)[lead_at(x, c->lead, c->ext, b)];
  return l < 0 ? 0 : l > c->tk ? c->tk : l;
}

/* The keys lead index [b] reads: from its start, 0 without starts, up to its
   length, tk without lengths. */
static int64_t length_of(const att *c, int64_t b) {
  return c->lengths == NULL ? c->tk : bound_of(c, c->lengths, b);
}

static int64_t start_of(const att *c, int64_t b) {
  return c->starts == NULL ? 0 : bound_of(c, c->starts, b);
}

static uint8_t *align64(uint8_t *p) {
  return p + (64 - (uintptr_t)p % 64) % 64;
}

/* Whether the page of [m] keys from the block's key [j], at [ka] and
   [va] and stepping [kk] and [vk] within the page, continues the run [u],
   which it then extends: from u's last key by u's steps, or, where u holds
   one key, by the steps from that key to the page. A table of one position
   a page over one contiguous run of slots, as a cache holds a sequence,
   so reads a block's keys as one run, whose scores row_scores takes eight
   keys a gather, where a run of one key takes a scalar dot. Each sum adds
   its keys in their order either way, so the bits are the same. */
static int extends(run *u, int j, int m, int64_t ka, int64_t va, int64_t kk,
                   int64_t vk) {
  if (u->j + u->n != j) return 0;
  int64_t ck = u->n == 1 ? ka - u->ka : u->kk;
  int64_t cv = u->n == 1 ? va - u->va : u->vk;
  if (ck <= 0 || cv <= 0) return 0;
  if (ka != u->ka + u->n * ck || va != u->va + u->n * cv) return 0;
  if (m > 1 && (kk != ck || vk != cv)) return 0;
  u->kk = ck;
  u->vk = cv;
  u->n += m;
  return 1;
}

/* The block of [nk] keys from [j0] of lead index [b] and key head [kh] as
   runs into [runs], each key's presence into [present]: a key before the
   block's key [from], of a row outside the table read by rows, or whose page
   table entry is out of range is absent and never read, and a page that
   continues the run before it joins it (extends). Answers the runs'
   count. */
static int runs_of(const att *c, run *runs, int64_t b, int64_t kh,
                   int64_t j0, int nk, int from, uint8_t *present) {
  const nx_array *k = &c->a[K], *v = &c->a[V];
  int n = 0;
  memset(present, 0, (size_t)from);
  if (c->table == NULL) {
    memset(present + from, 1, (size_t)(nk - from));
    int r = c->rank;
    int64_t ka = lead_at(k, c->lead, c->ext, b) + kh * step(k, r - 3) +
                 (j0 + from) * step(k, r - 2);
    int64_t va = lead_at(v, c->lead, c->ext, b) + kh * step(v, r - 3) +
                 (j0 + from) * step(v, r - 2);
    run *u = &runs[n++];
    u->j = from;
    u->n = nk - from;
    u->ka = ka;
    u->kk = step(k, r - 2);
    u->va = va;
    u->vk = step(v, r - 2);
    return n;
  }
  const int64_t *t = (const int64_t *)c->table->base;
  int64_t ta, ts;
  if (c->rows == NULL) {
    ta = lead_at(c->table, c->lead, c->ext, b);
    ts = step(c->table, c->lead);
  } else {
    /* The row is compared with the table's rows before it scales a step. */
    int64_t row =
        ((const int64_t *)c->rows->base)[lead_at(c->rows, c->lead, c->ext, b)];
    if (row < 0 || row >= c->table->dim[0]) {
      memset(present, 0, (size_t)nk);
      return 0;
    }
    ta = c->table->offset + row * step(c->table, 0);
    ts = step(c->table, 1);
  }
  for (int j = from; j < nk;) {
    int64_t key = j0 + j, pi = key / c->page, at = key % c->page;
    int m = (int)(c->page - at < nk - j ? c->page - at : nk - j);
    int64_t e = t[ta + pi * ts];
    int in = e >= 0 && e < c->pages;
    memset(present + j, in, (size_t)m);
    if (in) {
      int64_t ka = k->offset + e * step(k, 0) + kh * step(k, 1) +
                   at * step(k, 2);
      int64_t va = v->offset + e * step(v, 0) + kh * step(v, 1) +
                   at * step(v, 2);
      if (n == 0 || !extends(&runs[n - 1], j, m, ka, va, step(k, 2),
                             step(v, 2))) {
        run *u = &runs[n++];
        u->j = j;
        u->n = m;
        u->ka = ka;
        u->kk = step(k, 2);
        u->va = va;
        u->vk = step(v, 2);
      }
    }
    j += m;
  }
  return n;
}

/* The scores of [r] rows at [q], row i's dk elements at q + i·dk, against
   [n] keys at [k], key j's elements at k + j·ks, into [s], row i's at
   s + i·KEYS, each added in increasing dimension from +0, each fused, as
   the chain kernel adds them: on x86-64 eight keys a gather of one
   dimension, which four rows share. */
#if defined(__AVX2__) && defined(__FMA__)
#define ROW_SCORES 1
#define GATHER(d) _mm256_i32gather_ps(kj + (d), idx, 4)
#define ROWS4(R)                                                        \
  static void scores##R(const float *q, int64_t dk, const float *kj,    \
                        __m256i idx, float *s) {                        \
    __m256 a[4];                                                        \
    for (int i = 0; i < R; i++) a[i] = _mm256_setzero_ps();             \
    _Pragma("GCC unroll 4") for (int64_t d = 0; d < dk; d++) {          \
      __m256 x = GATHER(d);                                             \
      _Pragma("GCC unroll 4") for (int i = 0; i < R; i++) a[i] =        \
          _mm256_fmadd_ps(_mm256_set1_ps(q[i * dk + d]), x, a[i]);      \
    }                                                                   \
    for (int i = 0; i < R; i++) _mm256_storeu_ps(s + i * KEYS, a[i]);   \
  }
ROWS4(1)
ROWS4(2)
ROWS4(3)
ROWS4(4)

static void row_scores(const float *q, int r, const float *k, int64_t ks,
                       int n, int64_t dk, float *s) {
  int j = 0;
  if (ks <= INT32_MAX / 8) {
    __m256i idx = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                     _mm256_set1_epi32((int32_t)ks));
    for (; j + 8 <= n; j += 8) {
      const float *kj = k + j * ks;
      int i = 0;
      for (; i + 4 <= r; i += 4) scores4(q + i * dk, dk, kj, idx, s + i * KEYS + j);
      if (r - i == 3) scores3(q + i * dk, dk, kj, idx, s + i * KEYS + j);
      else if (r - i == 2) scores2(q + i * dk, dk, kj, idx, s + i * KEYS + j);
      else if (r - i == 1) scores1(q + i * dk, dk, kj, idx, s + i * KEYS + j);
    }
  }
  for (; j < n; j++)
    for (int i = 0; i < r; i++) {
      float a = 0;
      for (int64_t d = 0; d < dk; d++)
        a = fmaf(q[i * dk + d], k[j * ks + d], a);
      s[i * KEYS + j] = a;
    }
}
#else
#define ROW_SCORES 0
#endif

/* The ranges of unit [u]'s blocks [k0, nb) into [lo] and [hi] at those
   blocks, its mask's least and greatest over each block's pairs, in one run
   of the ranges' program: every block mixed where the ranges cannot run.
   A window from a start thus ranges its own blocks, not those before. */
static void ranges_of(const att *c, uint8_t *lo, uint8_t *hi, int64_t u,
                      int64_t k0, int64_t nb) {
  int64_t n = nb - k0;
  if (n <= 0) return;
  uint8_t *out[2] = {lo + k0, hi + k0};
  memset(lo + k0, 0, (size_t)n);
  memset(hi + k0, 1, (size_t)n);
  nx_cpu_prog_each(c->ranges, &c->rpl, out, u * c->blocks + k0, 1, n, n, 1);
  if (nx_cpu_prog_failed(c->ranges)) {
    memset(lo + k0, 0, (size_t)n);
    memset(hi + k0, 1, (size_t)n);
  }
}

static int class_of(uint8_t lo, uint8_t hi) {
  return lo ? SHOWN : hi ? MIXED : HIDDEN;
}

/* The units, in each accumulator (attention_body.h). */
#define T float
#define DT NX_FLOAT32
#define WORD uint32_t
#define SWORD int32_t
#define EXPONENT 0x7f800000u
#define EXP nx_exp_f32
#define EXP_NEAR nx_exp_near_f32
#define EXP_BIG nx_exp_big_f32
#define LOG nx_log_f32
#define FMA fmaf
#define ROWWISE ROW_SCORES
#define F(name) name##_f32
#include "attention_body.h"

#define T double
#define DT NX_FLOAT64
#define WORD uint64_t
#define SWORD int64_t
#define EXPONENT 0x7ff0000000000000u
#define EXP nx_exp_f64
#define EXP_NEAR nx_exp_near_f64
#define EXP_BIG nx_exp_big_f64
#define LOG nx_log_f64
#define FMA fma
#define ROWWISE 0
#define F(name) name##_f64
#include "attention_body.h"

/* The shared classes of tiles [lo, hi): a tile's ranges, those of unit
   [t], at lead index 0 and head 0, then the mask at every pair of a block
   they leave mixed. */
static void shared(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  att *c = ctx;
  uint8_t vis[ROWS * KEYS];
  uint8_t *ends = c->ranges != NULL ? nx_cpu_take(2 * c->blocks) : NULL;
  for (int64_t t = lo; t < hi; t++) {
    int64_t i0 = t * c->tr;
    int nt = (int)(c->tq - i0 < c->tr ? c->tq - i0 : c->tr);
    if (ends != NULL)
      ranges_of(c, ends, ends + c->blocks, t, c->first, c->blocks);
    /* Blocks before the least start's are never read. */
    memset(c->cls + t * c->blocks, HIDDEN, (size_t)c->first);
    for (int64_t k = c->first; k < c->blocks; k++) {
      int cls = ends != NULL ? class_of(ends[k], ends[c->blocks + k]) : MIXED;
      if (cls == MIXED) {
        int64_t j0 = k * KEYS;
        int nk = (int)(c->tk - j0 < KEYS ? c->tk - j0 : KEYS);
        nx_cpu_prog_terms(c->prog, &c->pl, 0, i0 * c->tk + j0, 1, nk, c->tk,
                          nt, vis);
        int n = 0;
        for (int j = 0; j < nt * nk; j++) n += vis[j] != 0;
        cls = n == 0 ? HIDDEN : n == nt * nk ? SHOWN : MIXED;
        for (int i = 0; cls == MIXED && c->visible != NULL && i < nt; i++)
          memcpy(c->visible + ((t * c->blocks + k) * c->tr + i) * KEYS,
                 vis + i * nk, (size_t)nk);
      }
      c->cls[t * c->blocks + k] = (uint8_t)cls;
    }
  }
  if (ends != NULL) nx_cpu_give(ends);
}

/* Whether the program's output 0 reads no lead index or head: no score,
   no coordinate before the rows' and no load that steps along such an
   axis. Its [nl] loads are at [loads]. */
static int shared_mask(const att *c, const nx_cpu_prog *g,
                       const nx_array *loads, int nl) {
  uint8_t axes[NX_MAX_RANK] = {0};
  uint8_t local[64], *reads = nl < 64 ? local : calloc((size_t)nl + 1, 1);
  if (reads == NULL) return 0;
  memset(reads, 0, (size_t)nl + 1);
  nx_cpu_prog_reads(g, 0, reads, axes);
  int shared = !reads[0];
  for (int a = 0; a < c->rank - 2; a++) shared &= !axes[a];
  for (int k = 0; k < nl; k++)
    for (int a = 0; reads[1 + k] && a < c->rank - 2; a++)
      shared &= loads[k].dim[a] <= 1 || loads[k].dim[loads[k].rank + a] == 0;
  if (reads != local) free(reads);
  return shared;
}

/* The chain order kernel of the accumulator [acc] that reads a in place
   and n columns of b in place: the table's, its other's, or the base
   table's. */
static const nx_cpu_micro *pv_kernel(int acc) {
  const nx_cpu_gemm *g = &nx_cpu_table->gemm[acc];
  for (int i = 0; i < 2 && g != NULL; i++, g = g->other)
    if (g->kernel.f != NULL && g->kernel.a == NX_CPU_A_ELEMENTS &&
        g->kernel.b == NX_CPU_B_COLUMNS && g->enter == NULL)
      return &g->kernel;
  return &nx_cpu_base.gemm[acc].kernel;
}

/* Programs */

/* Whether output [o] of the program at [vp] is its default: [true] for
   outputs 0 and 2, operand 0 itself for output 1. */
static int is_default(value vp, int o) {
  value outs = Field(vp, NX_PROG_OUTS), nodes = Field(vp, NX_PROG_NODES);
  value d = Field(nodes, Int_val(Field(outs, o)));
  if (Is_long(d)) return 0;
  if (o == 1)
    return Tag_val(d) == NX_NODE_IN && Int_val(Field(d, NX_IN_OPERAND)) == 0;
  return Tag_val(d) == NX_NODE_CONST &&
         Int_val(Field(d, NX_CONST_DTYPE)) == NX_BOOL &&
         caml_string_length(Field(d, NX_CONST_BITS)) > 0 &&
         Byte_u(Field(d, NX_CONST_BITS), 0) != 0;
}

/* [g] bound to the [n] operands [ins] over a loop of [r] axes of extents
   [shape], with its places in [pl] (cpu.h, Places), [st] holding n + 2
   rows and [first] n + 1 entries: NX_OK, or nx_cpu_prog_bind's error. */
static int bind_over(nx_cpu_prog *g, const nx_array *ins, int n, int r,
                     const int64_t *shape, nx_cpu_places *pl,
                     int64_t (*st)[NX_MAX_RANK], int64_t *first) {
  int index, e = nx_cpu_prog_bind(g, ins, r, shape, &index);
  if (e) return e;
  /* The virtual operand, C-contiguous, and the operands, coalesced; the
     index steps as the virtual operand. */
  int64_t past = 1;
  for (int i = r - 1; i >= 0; i--) {
    pl->ext[i] = shape[i];
    st[0][i] = past;
    past *= shape[i];
    for (int k = 0; k < n; k++) st[1 + k][i] = ins[k].dim[r + i];
  }
  pl->rank = nx_coalesce_dims(1 + n, r, pl->ext, st);
  memcpy(pl->vs, st[0], sizeof(int64_t) * (size_t)pl->rank);
  memcpy(st[1 + n], st[0], sizeof(int64_t) * (size_t)pl->rank);
  for (int k = 0; k < n; k++) first[k] = ins[k].offset;
  first[n] = 0;
  pl->n = n + index;
  pl->step = st + 1;
  pl->first = first;
  return NX_OK;
}

/* An operand of [dt] holding the one element at [base] at every index of
   [r] axes of extents [shape]. */
static nx_array everywhere(const void *base, int dt, int r,
                           const int64_t *shape) {
  nx_array x = {.base = (uint8_t *)base,
                .dtype = dt,
                .bits = nx_dtype_row_of(dt).bits,
                .rank = r};
  for (int i = 0; i < r; i++) x.dim[i] = shape[i];
  return x;
}

/* The program [g] bound to the loads at [a], [nl] of them, over the pairs'
   loop of [c]: its operand 0 a stand-in, every element of which the
   kernel's tiles give (nx_cpu_prog_tile); and [c]'s places of the loads,
   [st] holding nl + 3 rows, [first] nl + 2 entries. */
static int bind(att *c, nx_cpu_prog *g, const nx_array *a, int nl,
                nx_array *ins, int64_t (*st)[NX_MAX_RANK], int64_t *first) {
  static const double zero = 0;
  int r = c->rank;
  int64_t shape[NX_MAX_RANK];
  memcpy(shape, c->ext, sizeof(int64_t) * (size_t)(r - 3));
  shape[r - 3] = c->hq;
  shape[r - 2] = c->tq;
  shape[r - 1] = c->tk;
  ins[0] = everywhere(&zero, c->acc, r, shape);
  for (int k = 0; k < nl; k++) ins[1 + k] = a[k];
  return bind_over(g, ins, nl + 1, r, shape, &c->pl, st, first);
}

/* Classes

   A unit reads the pairs of a box: its lead index, its group's heads
   [h0, h0 + nh), its rows [i0, i0 + nt) and, block by block, the keys
   [j0, j0 + 64). The ranges of the mask's output 0 over a block's box
   (Prog.ranges) are its least and greatest value there: where the least
   is true the mask shows every pair of the block, and the block is read
   without it; where the greatest is false it hides every pair, and the
   block is skipped. The unit hides keys past the length and keys of a
   table entry out of range itself; the box holds keys past the length,
   which only widens it.

   The ranges run over the tiles' loop [lead…; groups; tiles; blocks], a
   group being one unit's heads, hk · chunks of them, so that unit u's
   blocks are its positions u · blocks on. Each coordinate's bounds are a
   table along its axis. Each load the ranges read has its least and
   greatest element over each box in two tables of its dtype, along the
   axes where it steps: one pass over its elements, once a call. A load of
   fewer bits than a byte stands at its dtype's ends.

   A mask whose output 0 reads no lead index, head or score (shared_mask)
   has one class per tile and block for every unit, the ranges' where they
   decide it, else from the mask at every pair of the tile's rows at lead
   index 0 and head 0 (shared): a mask the ranges cannot follow, as one
   computed through floats, is then run once a call.

   Example: a causal mask k <= q + (len - tq), len = tq, over a unit of
   rows [64, 128) and the block of keys [192, 256) has its least,
   255 <= 64, and its greatest, 192 <= 127, false: hidden. */

/* The box of position [i] of the tiles' loop along its axis [a] in the
   pairs' loop: [*from, *from + *n). */
static void box_along(const att *c, int a, int64_t i, int64_t *from,
                      int64_t *n) {
  int r = c->rank;
  if (a < r - 3) {
    *from = i;
    *n = 1;
  } else if (a == r - 3) {
    int64_t ch = i % c->chunks;
    *from = i / c->chunks * c->g + ch * c->hg;
    *n = c->g - ch * c->hg < c->hg ? c->g - ch * c->hg : c->hg;
  } else if (a == r - 2) {
    *from = i * c->tr;
    *n = c->tq - *from < c->tr ? c->tq - *from : c->tr;
  } else {
    *from = i * KEYS;
    *n = c->tk - *from < KEYS ? c->tk - *from : KEYS;
  }
}

/* A load's table: its least and greatest elements over each box, at
   [lo] and [hi], [n] of [w] bytes each, C-contiguous over the extents
   [ext], 1 where the load does not step. Each starts on 8 bytes. */
typedef struct {
  const att *c;
  const nx_array *x;
  int w;
  int64_t n, ext[NX_MAX_RANK];
  uint8_t *lo, *hi;
} table;

/* Rows of a box staged at once. */
#define STAGED 16

static int64_t aligned8(int64_t b) { return (b + 7) / 8 * 8; }

/* The least and greatest of the [n] elements of the integer or boolean
   dtype [dt] at [v] into [lo] and [hi], with theirs unless [first]. A
   boolean's byte is true where it is not 0, which its least and greatest
   byte keep. */
#define EXTREMES(T)                                         \
  {                                                         \
    const T *e = (const T *)v;                              \
    T a = first ? e[0] : *(T *)lo, b = first ? e[0] : *(T *)hi; \
    for (int64_t j = 0; j < n; j++) {                       \
      a = e[j] < a ? e[j] : a;                              \
      b = e[j] > b ? e[j] : b;                              \
    }                                                       \
    *(T *)lo = a;                                           \
    *(T *)hi = b;                                           \
    return;                                                 \
  }

static void extremes(int dt, const uint8_t *v, int64_t n, int first,
                     uint8_t *lo, uint8_t *hi) {
  switch (dt) {
    case NX_INT64: EXTREMES(int64_t)
    case NX_UINT64: EXTREMES(uint64_t)
    case NX_INT32: EXTREMES(int32_t)
    case NX_UINT32: EXTREMES(uint32_t)
    case NX_INT16: EXTREMES(int16_t)
    case NX_UINT16: EXTREMES(uint16_t)
    case NX_INT8: EXTREMES(int8_t)
    default: EXTREMES(uint8_t)
  }
}

#undef EXTREMES

static void fill(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const table *t = ctx;
  const att *c = t->c;
  const nx_array *x = t->x;
  int r = c->rank;
  _Alignas(64) uint8_t v[STAGED * KEYS * 8];
  for (int64_t e = lo; e < hi; e++) {
    /* The box's heads, rows and keys along the last three axes, one of
       each where the load does not step or has one element, then its
       lead index, one along each lead axis. */
    int64_t n[3], rest = e, at = x->offset;
    for (int k = 2; k >= 0; k--) {
      int a = r - 3 + k;
      int64_t from = 0;
      n[k] = 1;
      if (step(x, a) != 0 && x->dim[a] > 1)
        box_along(c, a, rest % t->ext[a], &from, &n[k]);
      rest /= t->ext[a];
      at += from * step(x, a);
    }
    for (int a = r - 4; a >= 0; a--) {
      at += rest % t->ext[a] * step(x, a);
      rest /= t->ext[a];
    }
    int64_t nk = n[2];
    int first = 1;
    for (int64_t h = 0; h < n[0]; h++)
      for (int64_t i = 0; i < n[1]; i += STAGED, first = 0) {
        int64_t m = n[1] - i < STAGED ? n[1] - i : STAGED;
        nx_cpu_stage_as(x, at + h * step(x, r - 3) + i * step(x, r - 2),
                        step(x, r - 1), step(x, r - 2), nk, m, x->dtype, v,
                        nk);
        extremes(x->dtype, v, m * nk, first, t->lo + e * t->w,
                 t->hi + e * t->w);
      }
  }
}

/* The ranges [g] bound over the tiles' loop of [c], with the loads at
   [a], [nl] of them, read into tables in memory it takes: answers that
   memory, to free after the call's work, or NULL where host memory runs
   out, [g] then unbound. */
static void *bind_ranges(att *c, nx_cpu_prog *g, const nx_array *a, int nl) {
  static const int64_t zero[2] = {0, 0};
  /* int4's ends, then those of uint4 and bit, in a byte's low bits. */
  static const uint8_t ends[2][2] = {{0x88, 0x77}, {0x00, 0xFF}};
  int r = c->rank, n = 2 * (nl + 1) + 2 * r;
  int64_t shape[NX_MAX_RANK];
  memcpy(shape, c->ext, sizeof(int64_t) * (size_t)(r - 3));
  shape[r - 3] = c->hk * c->chunks;
  shape[r - 2] = c->tiles;
  shape[r - 1] = c->blocks;
  uint8_t *reads = calloc((size_t)n, 1), axes[NX_MAX_RANK];
  table *t = calloc((size_t)nl + 1, sizeof(table));
  if (reads == NULL || t == NULL) {
    free(reads);
    free(t);
    return NULL;
  }
  nx_cpu_prog_reads(g, 0, reads, axes);
  nx_cpu_prog_reads(g, 1, reads, axes);
  /* The memory: the operands, their places, the coordinates' bounds, then
     each read load's two tables. */
  int64_t coords = 0, bytes = 0;
  for (int i = 0; i < r; i++) coords += 2 * shape[i];
  for (int k = 0; k < nl; k++) {
    const nx_array *x = &a[k];
    nx_dtype_row row = nx_dtype_row_of(x->dtype);
    if (!(reads[2 * k + 2] || reads[2 * k + 3]) || row.bits < 8 ||
        row.kind == NX_KIND_FLOAT || row.kind == NX_KIND_COMPLEX)
      continue;
    t[k] = (table){.c = c, .x = x, .w = row.bits / 8, .n = 1};
    for (int i = 0; i < r; i++) {
      t[k].ext[i] = step(x, i) != 0 && x->dim[i] > 1 ? shape[i] : 1;
      t[k].n *= t[k].ext[i];
    }
    bytes += 2 * aligned8(t[k].n * t[k].w);
  }
  size_t size = (size_t)n * sizeof(nx_array) +
                (size_t)(n + 2) * NX_MAX_RANK * sizeof(int64_t) +
                (size_t)(n + 1 + coords) * sizeof(int64_t) + (size_t)bytes;
  uint8_t *mem = malloc(size);
  free(reads);
  if (mem == NULL) {
    free(t);
    return NULL;
  }
  nx_array *ins = (nx_array *)mem;
  int64_t(*st)[NX_MAX_RANK] = (int64_t(*)[NX_MAX_RANK])(ins + n);
  int64_t *first = (int64_t *)(st + n + 2), *coord = first + n + 1;
  uint8_t *tables = (uint8_t *)(coord + coords);
  /* The scores' bounds, of the accumulator's dtype, which the ranges never
     read, then each load's. */
  ins[0] = ins[1] = everywhere(zero, c->acc, r, shape);
  for (int k = 0; k < nl; k++) {
    nx_array *lo = &ins[2 * k + 2], *hi = lo + 1;
    int dt = a[k].dtype, sub = nx_dtype_row_of(dt).bits < 8;
    if (t[k].x == NULL) {
      const uint8_t *e = ends[dt != NX_INT4];
      *lo = everywhere(sub ? (const void *)e : zero, dt, r, shape);
      *hi = everywhere(sub ? (const void *)(e + 1) : zero, dt, r, shape);
      continue;
    }
    t[k].lo = tables;
    t[k].hi = tables + aligned8(t[k].n * t[k].w);
    tables += 2 * aligned8(t[k].n * t[k].w);
    *lo = everywhere(t[k].lo, dt, r, shape);
    *hi = everywhere(t[k].hi, dt, r, shape);
    for (int64_t s = 1, i = r - 1; i >= 0; i--) {
      lo->dim[r + i] = hi->dim[r + i] = t[k].ext[i] > 1 ? s : 0;
      s *= t[k].ext[i];
    }
    double b = nx_cpu_bytes(&a[k]);
    nx_cpu_job(t[k].n, (int64_t)b, NX_CPU_STRIDED_COST * b, fill, &t[k]);
  }
  free(t);
  /* The coordinates' bounds: a lead index its own, a group's heads, a
     tile's rows and a block's keys. */
  for (int i = 0; i < r; i++) {
    nx_array *lo = &ins[2 * (nl + 1) + 2 * i], *hi = lo + 1;
    for (int64_t j = 0; j < shape[i]; j++) {
      int64_t from, m;
      box_along(c, i, j, &from, &m);
      coord[j] = from;
      coord[shape[i] + j] = from + m - 1;
    }
    *lo = everywhere(coord, NX_INT64, r, shape);
    *hi = everywhere(coord + shape[i], NX_INT64, r, shape);
    lo->dim[r + i] = hi->dim[r + i] = 1;
    coord += 2 * shape[i];
  }
  if (bind_over(g, ins, n, r, shape, &c->rpl, st, first)) {
    free(mem);
    return NULL;
  }
  return mem;
}

/* The external */

/* What a call holds on the C heap: the copies of the program and of its
   ranges, and the tables of its loads. A custom block owns them, so that
   a raise of the door leaves them to its finalizer. */
typedef struct {
  nx_cpu_prog *g, *ranges;
  void *tables;
} held;

static void release(value owner) {
  held *h = Data_custom_val(owner);
  nx_cpu_prog_free(h->g);
  nx_cpu_prog_free(h->ranges);
  free(h->tables);
  h->g = NULL;
  h->ranges = NULL;
  h->tables = NULL;
}

/* release, what a count sized freed with the domain lock released where
   [many] (nx_free_released). */
static void drop(value owner, int many) {
  if (!many) {
    release(owner);
    return;
  }
  held h = *(held *)Data_custom_val(owner);
  *(held *)Data_custom_val(owner) = (held){NULL, NULL, NULL};
  caml_enter_blocking_section_no_pending();
  nx_cpu_prog_free(h.g);
  nx_cpu_prog_free(h.ranges);
  free(h.tables);
  caml_leave_blocking_section();
}

static struct custom_operations held_ops = {
    "nx.cpu.attention",         release,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

/* The door's operands from the roots of the call: [rows], [lengths] and
   [starts] 1 where given. */
typedef struct {
  const value *vo, *vlse, *vq, *vkv, *vlengths, *vstarts, *vloads;
  int dt, acc, odt, paged, rows, lengths, starts;
  const nx_cpu_prog *g;
} operands;

static int operand(void *ctx, int k, nx_operand *in) {
  const operands *o = ctx;
  int at = 5 + o->paged + o->rows;
  if (k == O) *in = (nx_operand){*o->vo, o->odt, 1};
  else if (k == LSE) *in = (nx_operand){*o->vlse, o->acc, 1};
  else if (k == Q) *in = (nx_operand){*o->vq, o->dt, 0};
  else if (k == K || k == V)
    *in = (nx_operand){Field(*o->vkv, k - K), o->dt, 0};
  else if (o->paged && k == 5)
    *in = (nx_operand){Field(*o->vkv, 2), NX_INT64, 0};
  else if (o->rows && k == 6)
    *in = (nx_operand){Field(Field(*o->vkv, 3), 0), NX_INT64, 0};
  else if (o->lengths && k == at)
    *in = (nx_operand){Field(*o->vlengths, 0), NX_INT64, 0};
  else if (o->starts && k == at + o->lengths)
    *in = (nx_operand){Field(*o->vstarts, 0), NX_INT64, 0};
  else {
    /* With a program, each load is claimed at its operand's dtype, which
       sizes its slot (map.c), so the door refuses another dtype, which
       the caller does not pass (cpu.h, Checks). */
    int i = k - at - o->lengths - o->starts;
    int dt = o->g ? nx_cpu_prog_in(o->g, 1 + i)
                  : nx_array_dtype(Field(*o->vloads, i));
    *in = (nx_operand){Field(*o->vloads, i), dt, 0};
  }
  return NX_OK;
}

static int same_shape(const nx_array *x, int r, const int64_t *s) {
  if (x->rank != r) return 0;
  for (int i = 0; i < r; i++)
    if (x->dim[i] != s[i]) return 0;
  return 1;
}

/* The extents of the call read into [c] from the descriptors [a], and
   whether they fit: NX_OK or NX_SHAPE. */
static int extents(att *c, const nx_array *a, int paged) {
  const nx_array *q = &a[Q], *k = &a[K], *v = &a[V];
  int r = q->rank;
  if (r < 3) return NX_SHAPE;
  c->rank = r;
  c->lead = r - 3;
  memcpy(c->ext, q->dim, sizeof(int64_t) * (size_t)(r - 3));
  c->hq = q->dim[r - 3];
  c->tq = q->dim[r - 2];
  c->dk = q->dim[r - 1];
  int64_t s[NX_MAX_RANK];
  memcpy(s, c->ext, sizeof(int64_t) * (size_t)c->lead);
  if (!paged) {
    if (k->rank != r || v->rank != r) return NX_SHAPE;
    c->hk = k->dim[r - 3];
    c->tk = k->dim[r - 2];
    c->dv = v->dim[r - 1];
    s[r - 3] = c->hk;
    s[r - 2] = c->tk;
    s[r - 1] = c->dk;
    if (!same_shape(k, r, s)) return NX_SHAPE;
    s[r - 1] = c->dv;
    if (!same_shape(v, r, s)) return NX_SHAPE;
  } else {
    /* A table read by rows is [n; max_pages], else [lead…; max_pages]. */
    const nx_array *t = c->table;
    int tr = c->rows != NULL ? 2 : r - 2;
    if (k->rank != 4 || v->rank != 4 || t->rank != tr) return NX_SHAPE;
    c->pages = k->dim[0];
    c->hk = k->dim[1];
    c->page = k->dim[2];
    c->dv = v->dim[3];
    int64_t pk[4] = {c->pages, c->hk, c->page, c->dk};
    int64_t pv[4] = {c->pages, c->hk, c->page, c->dv};
    if (!same_shape(k, 4, pk) || !same_shape(v, 4, pv)) return NX_SHAPE;
    c->max_pages = t->dim[tr - 1];
    if (c->rows != NULL) {
      if (!same_shape(c->rows, c->lead, c->ext)) return NX_SHAPE;
    } else {
      s[r - 3] = c->max_pages;
      if (!same_shape(t, r - 2, s)) return NX_SHAPE;
    }
    if (c->page > 0 && c->max_pages > NX_MAX_NUMEL / c->page) return NX_SHAPE;
    c->tk = c->max_pages * c->page;
  }
  if ((c->hk == 0 && c->hq != 0) || (c->hk > 0 && c->hq % c->hk != 0))
    return NX_SHAPE;
  c->g = c->hk == 0 ? 1 : c->hq / c->hk;
  if (c->lengths != NULL && !same_shape(c->lengths, c->lead, c->ext))
    return NX_SHAPE;
  if (c->starts != NULL && !same_shape(c->starts, c->lead, c->ext))
    return NX_SHAPE;
  s[r - 3] = c->hq;
  s[r - 2] = c->tq;
  s[r - 1] = c->dv;
  if (!same_shape(&a[O], r, s)) return NX_SHAPE;
  if (!same_shape(&a[LSE], r - 1, s)) return NX_SHAPE;
  return NX_OK;
}

/* Answers [e] after the door's claims end, raising Out_of_memory where
   [failed], and frees what the custom block at the root [*owner] holds,
   released where [many] (drop). Past NX_MAX_OPERANDS operands nx_done
   lets other domains collect, which moves the block, so it is found
   through its root after. */
static value finish(const value *owner, int many, int n, nx_array *a, int e,
                    int failed) {
  nx_done(n, a);
  drop(*owner, many);
  if (failed) caml_raise_out_of_memory();
  return Val_int(e);
}

/* The live spans of the [units] units of one tile (att), at c->begin and
   c->live in one block: their number, or -1 where memory fails. [*joins]
   is the number of units whose live spans are not one. */
static int64_t live_spans(att *c, int64_t units, int64_t *joins) {
  int64_t n = 0;
  *joins = 0;
  for (int64_t u = 0; u < units; u++) {
    int64_t b = u / c->chunks / c->hk;
    int64_t len = length_of(c, b), start = start_of(c, b);
    int64_t m = start < len ? (len - 1) / c->span - start / c->span + 1 : 0;
    n += m;
    *joins += m != 1;
  }
  c->begin = malloc(sizeof(int64_t) * (size_t)(units + 1 + n));
  if (c->begin == NULL) return -1;
  c->live = c->begin + units + 1;
  for (int64_t u = 0, i = 0; u < units; u++) {
    int64_t b = u / c->chunks / c->hk;
    int64_t len = length_of(c, b), start = start_of(c, b);
    c->begin[u] = i;
    for (int64_t s = start / c->span; start < len && s * c->span < len; s++)
      c->live[i++] = u * c->spans + s;
  }
  c->begin[units] = n;
  return n;
}

value nx_cpu_attention(value vp, value vranges, value vscale, value vo,
                       value vlse, value vlengths, value vstarts, value vq,
                       value vkv, value vloads) {
  CAMLparam5(vp, vranges, vscale, vo, vlse);
  CAMLxparam5(vlengths, vstarts, vq, vkv, vloads);
  CAMLlocal2(owner, vr);
  /* The caller passes dtypes and a program that Nx_kernel.attention_refusal
     lets through, which nothing here checks: q float16 to float64, the
     accumulator, lse's dtype, float32 or float64 and not narrower, o of
     either, and the program over the score and the loads, its outputs 0
     and 2 bools reading no score and its output 1 in the accumulator. */
  int dt = nx_array_dtype(vq), acc = nx_array_dtype(vlse);
  int nl = (int)Wosize_val(vloads);
  int paged = Tag_val(vkv) == 1, lengths = Is_block(vlengths);
  int by_rows = paged && Is_block(Field(vkv, 3)), starts = Is_block(vstarts);
  att c = {0};
  c.mask = !is_default(vp, 0);
  c.score = !is_default(vp, 1);
  c.keep = !is_default(vp, 2);
  c.scale = Double_val(vscale);
  c.dt = dt;
  c.acc = acc;
  c.odt = nx_array_dtype(vo);
  c.w = nx_cpu_width(c.odt);
  /* What the call holds, owned by a custom block: the program's copy, the
     descriptors of more operands than the stack's table holds, the
     program's loads and the places' tables. */
  int n = 5 + paged + by_rows + lengths + starts + nl;
  owner = caml_alloc_custom(&held_ops, sizeof(held), 0, 1);
  *(held *)Data_custom_val(owner) = (held){NULL, NULL, NULL};
  /* Each copy and table below may be allocated with the domain lock
     released, and a collection within the release moves the custom block:
     each is stored through the root after it. */
  /* What a count sized past NX_CPU_ITEMS, which is freed released too
     (drop). */
  int many = n + nl > NX_CPU_ITEMS;
  nx_cpu_prog *g = NULL;
  if (c.mask || c.score || c.keep) {
    g = nx_cpu_prog_copy(&vp);
    if (g == NULL) caml_raise_out_of_memory();
    ((held *)Data_custom_val(owner))->g = g;
    many |= nx_cpu_prog_released(g);
  }
  /* The mask's ranges, where it has them. */
  nx_cpu_prog *rg = NULL;
  if (c.mask && Is_block(vranges)) {
    vr = Field(vranges, 0);
    rg = nx_cpu_prog_copy(&vr);
    if (rg == NULL) {
      drop(owner, many);
      caml_raise_out_of_memory();
    }
    ((held *)Data_custom_val(owner))->ranges = rg;
    many |= nx_cpu_prog_released(rg);
  }

  size_t tables = (size_t)n * sizeof(nx_array) +
                  (size_t)(nl + 1) * sizeof(nx_array) +
                  (size_t)(nl + 3) * NX_MAX_RANK * sizeof(int64_t) +
                  (size_t)(nl + 2) * sizeof(int64_t);
  uint8_t *mem = n + nl > NX_CPU_ITEMS ? nx_cpu_alloc_released(tables)
                                        : malloc(tables);
  if (mem == NULL) {
    drop(owner, many);
    caml_raise_out_of_memory();
  }
  ((held *)Data_custom_val(owner))->tables = mem;
  nx_array *a = (nx_array *)mem, *ins = a + n;
  int64_t(*st)[NX_MAX_RANK] = (int64_t(*)[NX_MAX_RANK])(ins + nl + 1);
  int64_t *first = (int64_t *)(st + nl + 3);
  operands ops = {&vo, &vlse,   &vq,   &vkv,  &vlengths, &vstarts,
                  &vloads, dt, acc, c.odt, paged, by_rows, lengths, starts,
                  g};
  int e = nx_read_each(n, operand, &ops, a);
  if (e) {
    drop(owner, many);
    CAMLreturn(Val_int(e));
  }
  c.a = a;
  int at = 5 + paged + by_rows;
  c.table = paged ? &a[5] : NULL;
  c.rows = by_rows ? &a[6] : NULL;
  c.lengths = lengths ? &a[at] : NULL;
  c.starts = starts ? &a[at + lengths] : NULL;
  const nx_array *loads = &a[at + lengths + starts];
  if ((e = extents(&c, a, paged)))
    CAMLreturn(finish(&owner, many, n, a, e, 0));
  {
    int64_t s[NX_MAX_RANK];
    memcpy(s, c.ext, sizeof(int64_t) * (size_t)c.lead);
    s[c.rank - 3] = c.hq;
    s[c.rank - 2] = c.tq;
    s[c.rank - 1] = c.tk;
    for (int i = 0; i < nl; i++)
      if (!same_shape(&loads[i], c.rank, s))
        CAMLreturn(finish(&owner, many, n, a, NX_SHAPE, 0));
  }
  int64_t leads = 1;
  for (int i = 0; i < c.lead; i++) leads *= c.ext[i];
  int64_t rows = leads * c.hq * c.tq;
  if (rows == 0) CAMLreturn(finish(&owner, many, n, a, NX_OK, 0));
  if (g != NULL && (e = bind(&c, g, loads, nl, ins, st, first)))
    CAMLreturn(finish(&owner, many, n, a, e < 0 ? NX_OK : e, e < 0));
  c.prog = g;
  int r = c.rank;
  c.k_in = dt == acc && step(&a[K], paged ? 3 : r - 1) == 1;
  c.v_in = dt == acc && step(&a[V], paged ? 3 : r - 1) == 1;
  c.kd = step(&a[K], paged ? 3 : r - 1);
  c.vd = step(&a[V], paged ? 3 : r - 1);
  c.gemv = nx_cpu_table->gemv[acc];
  const nx_cpu_micro *mk = pv_kernel(acc);
  c.pv = mk->f;
  c.nr = mk->nr;
  /* Units of at most ROWS rows: a group's heads, then rows of each. */
  c.hg = c.g < ROWS ? c.g : ROWS;
  c.tr = ROWS / c.hg;
  c.chunks = (c.g + c.hg - 1) / c.hg;
  c.tiles = (c.tq + c.tr - 1) / c.tr;
  int64_t units = leads * c.hk * c.chunks * c.tiles;
  atomic_init(&c.failed, 0);
  /* Its cost: each pair's products at the core's speed, the operands'
     bytes moved once, and each unit's classes of its blocks. */
  c.blocks = (c.tk + KEYS - 1) / KEYS;
  /* Units of one tile split their keys into spans set by tk alone, at
     least SPAN blocks and at most SPANS of them, so that a few rows of
     many keys run on many cores with the bits of any thread count. */
  int64_t sb = (c.blocks + SPANS - 1) / SPANS;
  sb = sb > SPAN ? sb : SPAN;
  c.span = sb * KEYS;
  c.spans = c.tiles == 1 && c.blocks > sb ? (c.blocks + sb - 1) / sb : 1;
  c.pr = c.hg * c.tq;
  c.begin = c.live = NULL;
  c.parts = NULL;
  c.first = c.blocks;
  for (int64_t b = 0; b < leads && c.first > 0; b++) {
    int64_t k = start_of(&c, b) / KEYS;
    if (k < c.first) c.first = k;
  }
  double pairs = (double)rows * (double)c.tk;
  double cost = 2 * pairs * (double)(c.dk + c.dv) / nx_cpu_core_speed(acc);
  double bytes = 0;
  for (int i = 0; i < n; i++) bytes += nx_cpu_bytes(&a[i]);
  cost += NX_CPU_STRIDED_COST * bytes;
  /* A mask every lead index and head share is classed once per tile and
     block, at most its pairs at one lead index and head run. */
  int share = g != NULL && c.mask && units > c.tiles && c.blocks > 0 &&
              shared_mask(&c, g, loads, nl);
  /* Ranges class blocks without running the mask, which a shared mask's
     one tile and block runs once anyway. */
  int classed = rg != NULL && c.blocks > 0 &&
                !(share && c.tiles * c.blocks == 1) &&
                nx_cpu_prog_ins(rg) == 2 * (nl + 1) + 2 * r &&
                nx_cpu_prog_outs(rg) == 2 &&
                nx_cpu_prog_out(rg, 0) == NX_BOOL &&
                nx_cpu_prog_out(rg, 1) == NX_BOOL;
  if (classed)
    cost += (double)units * (double)c.blocks * nx_cpu_prog_cost(rg);
  double pairs1 = (double)c.tq * (double)c.tk;
  if (share) cost += pairs1 * nx_cpu_prog_cost(g);
  int released = nx_cpu_release(cost, n, a);
  /* Ranges whose tables cannot be held leave every block mixed, and a
     shared table that cannot be held leaves each unit its ranges. */
  void *classes = classed ? bind_ranges(&c, rg, loads, nl) : NULL;
  c.ranges = classes != NULL ? rg : NULL;
  c.cls = share ? malloc((size_t)(c.tiles * c.blocks)) : NULL;
  int64_t visible = c.tiles * c.blocks * c.tr * KEYS;
  c.visible = c.cls != NULL && visible <= VISIBLE_BYTES
                  ? malloc((size_t)visible)
                  : NULL;
  if (c.cls != NULL)
    nx_cpu_job(c.tiles, (int64_t)pairs1, pairs1 * nx_cpu_prog_cost(g), shared,
               &c);
  int64_t joins = 0;
  int64_t work = c.spans > 1 ? live_spans(&c, units, &joins) : units;
  if (joins > 0)
    c.parts = malloc((size_t)((work + 1) * c.pr * (c.dv + 2)) *
                     (acc == NX_FLOAT64 ? sizeof(double) : sizeof(float)));
  if (work < 0 || (joins > 0 && c.parts == NULL))
    atomic_store(&c.failed, 1);
  else
    nx_cpu_job(work, (int64_t)bytes, cost,
               acc == NX_FLOAT64 ? body_f64 : body_f32, &c);
  if (c.parts != NULL) {
    double joined = (double)work * (double)c.pr * (double)(c.dv + 2);
    nx_cpu_job(units, (int64_t)joined, 2 * joined / nx_cpu_core_speed(acc),
               acc == NX_FLOAT64 ? join_f64 : join_f32, &c);
  }
  nx_cpu_reacquire(released);
  free(classes);
  free(c.cls);
  free(c.visible);
  free(c.parts);
  free(c.begin);
  int failed = atomic_load(&c.failed) || (g != NULL && nx_cpu_prog_failed(g));
  CAMLreturn(finish(&owner, many, n, a, NX_OK, failed));
}

value nx_cpu_attention_byte(value *argv, int argn) {
  (void)argn;
  return nx_cpu_attention(argv[0], argv[1], argv[2], argv[3], argv[4],
                          argv[5], argv[6], argv[7], argv[8], argv[9]);
}
