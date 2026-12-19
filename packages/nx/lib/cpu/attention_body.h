/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* attention.c's units in one accumulator, included once per accumulator
   with T its element, DT its dtype code, WORD and SWORD the unsigned and
   signed integers of its width, EXPONENT its exponent's bits in WORD, EXP
   and LOG its kinds, EXP_NEAR and EXP_BIG exp's near function and its test
   (nx_kinds.h), FMA its fused multiply-add and ROWWISE 1 where row_scores
   serves it, which it undefines at its end. F(name) names the
   accumulator's instance. */

/* A worker's scratch, by unit. */
typedef struct {
  T *q;         /* ROWS × dk */
  T *s;         /* ROWS × KEYS: scores, then weights */
  T *t;         /* ROWS × KEYS: a score program's output */
  T *acc;       /* ROWS × dv */
  T *part;      /* ROWS × dv: the block's products */
  T *kt;        /* dk × KEYS: the keys transposed */
  T *vf;        /* KEYS × dv */
  T m[ROWS], l[ROWS], alpha[ROWS];
  uint8_t *vis; /* ROWS × KEYS, row r's at r·nk */
  uint8_t *kept; /* ROWS × KEYS: the visible pairs output 2 keeps */
  uint8_t *lo, *hi; /* blocks each: the mask's least and greatest */
  uint8_t sees[ROWS], hides[ROWS], drops[ROWS], picks[ROWS];
  uint8_t bad[KEYS]; /* a value not finite */
  const T *v;        /* the block's values: key vj + i's at v + i·vs, */
  int64_t vs;        /* i < vn */
  int vj, vn;
  run runs[KEYS];
} F(scratch);

static int64_t F(scratch_bytes)(const att *c) {
  int64_t f = ROWS * c->dk + 2 * ROWS * KEYS + 2 * ROWS * c->dv +
              KEYS * c->dk + KEYS * c->dv;
  int64_t classes = c->ranges != NULL ? 2 * c->blocks : 0;
  return (int64_t)sizeof(F(scratch)) + (int64_t)sizeof(T) * f +
         2 * ROWS * KEYS + classes + 11 * 64;
}

static void F(lay_out)(const att *c, F(scratch) *x) {
  uint8_t *p = align64((uint8_t *)(x + 1));
#define TAKE(f, n)                         \
  x->f = (void *)p;                        \
  p = align64(p + (int64_t)(n) * sizeof(T));
  TAKE(q, ROWS * c->dk);
  TAKE(s, ROWS * KEYS);
  TAKE(t, ROWS * KEYS);
  TAKE(acc, ROWS * c->dv);
  TAKE(part, ROWS * c->dv);
  TAKE(kt, KEYS * c->dk);
  TAKE(vf, KEYS * c->dv);
#undef TAKE
  x->vis = p;
  x->kept = align64(p + ROWS * KEYS);
  x->lo = x->kept + ROWS * KEYS;
  x->hi = x->lo + c->blocks;
}

/* Whether any of the [n] elements at [x] is not finite. */
static int F(any_bad)(const T *x, int64_t n) {
  const WORD *b = (const WORD *)x;
  WORD e = EXPONENT, any = 0;
  for (int64_t i = 0; i < n; i++) any |= (b[i] & e) == e;
  return any != 0;
}

/* The values of the block's [n] runs, from its first key present to its
   last: one run's in place where they are read so, else staged into vf, an
   absent key's 0. Its weight is 0 too, so that it adds nothing to a sum but
   a +0, which can make a -0 +0, as the result's last + 0 does. */
static void F(values_of)(const att *c, F(scratch) *x, int n) {
  const nx_array *v = &c->a[V];
  const run *u = x->runs, *end = u + n;
  x->vj = u->j;
  x->vn = end[-1].j + end[-1].n - u->j;
  if (n == 1 && c->v_in) {
    x->v = (const T *)v->base + u->va;
    x->vs = u->vk;
    return;
  }
  x->v = x->vf;
  x->vs = c->dv;
  for (; u < end; u++) {
    T *at = x->vf + (u->j - x->vj) * c->dv, *past = at + u->n * c->dv;
    nx_cpu_stage_as(v, u->va, c->vd, u->vk, c->dv, u->n, DT, (uint8_t *)at,
                    c->dv);
    if (u + 1 < end)
      memset(past, 0, sizeof(T) * (size_t)((u[1].j - u->j - u->n) * c->dv));
  }
}

/* Eight lanes of T, of the integers of T's width for comparisons. */
typedef T F(v8) __attribute__((vector_size(8 * sizeof(T))));
typedef SWORD F(v8i) __attribute__((vector_size(8 * sizeof(T))));

/* The greatest of [m] and the [n] scores at [s], a NaN where one is. */
static T F(greatest)(const T *s, int n, T m) {
  F(v8) m8 = {m, m, m, m, m, m, m, m};
  F(v8i) nan = {0, 0, 0, 0, 0, 0, 0, 0};
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    F(v8) y;
    memcpy(&y, s + j, sizeof y);
    F(v8i) gt = y > m8;
    m8 = (F(v8))(((F(v8i))y & gt) | ((F(v8i))m8 & ~gt));
    nan |= y != y;
  }
  T mx = m;
  int any = 0;
  for (int i = 0; i < 8; i++) {
    mx = m8[i] > mx ? m8[i] : mx;
    any |= nan[i] != 0;
  }
  for (; j < n; j++) {
    mx = s[j] > mx ? s[j] : mx;
    any |= s[j] != s[j];
  }
  return any ? NAN : mx;
}

/* The [n] weights at [s] summed term j into lane j mod 8, the lanes then
   summed by halves: one order on every target. */
static T F(lanes_sum)(const T *s, int n) {
  F(v8) l8 = {0, 0, 0, 0, 0, 0, 0, 0};
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    F(v8) y;
    memcpy(&y, s + j, sizeof y);
    l8 += y;
  }
  T lane[8];
  memcpy(lane, &l8, sizeof lane);
  for (; j < n; j++) lane[j % 8] += s[j];
  for (int h = 4; h > 0; h /= 2)
    for (int i = 0; i < h; i++) lane[i] += lane[i + h];
  return lane[0];
}

/* The rows' updates by the block's [nk] scores at x->s, hidden ones
   -inf: each row's maximum, its weights into its scores, its sum and its
   α. A row that sees no key of the block takes weights 0 and keeps its
   state, as does one whose visible scores are all -inf, its α 1. Each
   step is a pass over the unit's rows, every row's maximum, then the αs,
   the weights and the sums, so that a row's chain of dependent steps, a
   maximum across its lanes, an exp and a sum, overlaps the other rows'
   where a row's steps in turn ran them one after another. A row's
   weights take exp's near function where no difference to its maximum
   but a hidden pair's -inf, whose weight is +0, lies past exp's near
   test, which gives the kind's bits (nx_kinds.h),
   as the rows' runs of exp take it (rows.c). On two performance cores of
   fudge Whisper tiny's encoder shape, 6 heads of 1500 queries and keys of
   64 dimensions, took 17.9 ms with each row's steps in turn, 16.3 in
   passes and 15.6 with the near function. */
static void F(updates)(F(scratch) *x, int rows, int nk) {
  T mx[ROWS];
  for (int i = 0; i < rows; i++)
    mx[i] = x->sees[i] ? F(greatest)(x->s + i * KEYS, nk, x->m[i])
                       : -INFINITY;
  for (int i = 0; i < rows; i++) {
    T alpha = EXP(x->m[i] - mx[i]);
    x->alpha[i] = mx[i] == -INFINITY ? 1 : alpha;
  }
  for (int i = 0; i < rows; i++) {
    T *s = x->s + i * KEYS, m = mx[i];
    if (m == -INFINITY) {
      memset(s, 0, sizeof(T) * (size_t)nk);
      continue;
    }
    int big = 0;
    for (int j = 0; j < nk; j++) {
      s[j] = s[j] - m;
      big |= EXP_BIG(s[j]) & (s[j] != -INFINITY);
    }
    if (big)
      for (int j = 0; j < nk; j++) s[j] = EXP(s[j]);
    else
      for (int j = 0; j < nk; j++)
        s[j] = s[j] == -INFINITY ? 0 : EXP_NEAR(s[j]);
  }
  for (int i = 0; i < rows; i++) {
    if (mx[i] == -INFINITY) continue;
    x->l[i] = FMA(x->alpha[i], x->l[i], F(lanes_sum)(x->s + i * KEYS, nk));
    x->m[i] = mx[i];
  }
}

/* Row r's accumulator after its block: α acc plus the block's products,
   each element one fused multiply-add, in vectors: the bound is read once,
   since under -fno-strict-aliasing a store to acc could change c->dv, and
   gcc keeps a loop scalar whose count it cannot compute. */
static void F(rescale)(const att *c, F(scratch) *x, int r) {
  int64_t dv = c->dv;
  T *acc = x->acc + r * dv, alpha = x->alpha[r];
  const T *p = x->part + r * dv;
  for (int64_t e = 0; e < dv; e++) acc[e] = FMA(alpha, acc[e], p[e]);
}

/* Row r's products of the pairs [use] marks alone into its part, as the
   kernel adds them: from +0 in increasing key, each fused into its sum. */
static void F(picked)(const att *c, F(scratch) *x, const uint8_t *use, int r,
                      int nk) {
  int64_t dv = c->dv;
  T *y = x->part + r * dv;
  memset(y, 0, sizeof(T) * (size_t)dv);
  const T *p = x->s + r * KEYS + x->vj;
  const uint8_t *vis = use + r * nk + x->vj;
  for (int i = 0; i < x->vn; i++) {
    if (!vis[i]) continue;
    T pj = p[i];
    const T *v = x->v + i * x->vs;
    for (int64_t e = 0; e < dv; e++) y[e] = FMA(pj, v[e], y[e]);
  }
}

/* The [nh] heads from h0 of [nt] rows from i0 of lead index [b], row
   hh · nt + i's maximum, sum and products at m, l and acc: o = acc / l + 0,
   rounded once to o's dtype, and lse. The +0 makes +0 a -0 that α acc +
   part leaves of zero products, as α = 0 does of a negative acc: a sum of
   zeros is +0 (nx.mli), all of whose bytes are 0. acc is read only at
   rows of l > 0. */
static void F(store)(const att *c, int64_t b, int64_t h0, int64_t i0, int nh,
                     int nt, const T *m, const T *l, T *acc) {
  int64_t dv = c->dv;
  nx_cpu_run store = nx_cpu_convert(DT, c->odt);
  const nx_array *o = &c->a[O], *lse = &c->a[LSE];
  for (int hh = 0; hh < nh; hh++)
    for (int i = 0; i < nt; i++) {
      int row = hh * nt + i;
      int64_t at = ((b * c->hq + h0 + hh) * c->tq + i0 + i);
      uint8_t *to = o->base + (o->offset + at * dv) * c->w;
      T z;
      if (l[row] == 0) {
        memset(to, 0, (size_t)(dv * c->w));
        z = -INFINITY;
      } else {
        T *y = acc + row * dv;
        for (int64_t e = 0; e < dv; e++) y[e] = y[e] / l[row] + 0;
        store(y, to, dv);
        z = m[row] == INFINITY ? m[row] : m[row] + LOG(l[row]);
      }
      ((T *)lse->base)[lse->offset + at] = z;
    }
}

/* The maxima, sums and products of the live span [i], c->pr rows of
   each. */
static T *F(part)(const att *c, int64_t i) {
  return (T *)c->parts + i * c->pr * (c->dv + 2);
}

/* The unit [i]: where keys split, the live span i, span w mod c->spans
   of the keys of the rows of unit w / c->spans of the tiles' loop, w =
   c->live[i]; otherwise that unit. */
static void F(unit)(att *c, F(scratch) *x, int64_t i) {
  int64_t w = c->live != NULL ? c->live[i] : i;
  int64_t u = w / c->spans, sp = w % c->spans;
  int64_t tile = u % c->tiles, chunk = u / c->tiles % c->chunks;
  int64_t kh = u / c->tiles / c->chunks % c->hk;
  int64_t b = u / c->tiles / c->chunks / c->hk;
  int64_t h0 = kh * c->g + chunk * c->hg, i0 = tile * c->tr;
  int nh = (int)(c->g - chunk * c->hg < c->hg ? c->g - chunk * c->hg : c->hg);
  int nt = (int)(c->tq - i0 < c->tr ? c->tq - i0 : c->tr);
  int rows = nh * nt, r = c->rank;
  int64_t dk = c->dk, dv = c->dv;
  const T scale = (T)c->scale;
  const nx_array *q = &c->a[Q];
  /* The lead index's keys [start, len), within the unit's span. */
  int64_t len = length_of(c, b), start = start_of(c, b);
  if (c->spans > 1) {
    int64_t s0 = sp * c->span, s1 = s0 + c->span;
    start = start > s0 ? start : s0;
    len = len < s1 ? len : s1;
  }
  /* The rows, head by head, staged into the accumulator. */
  int64_t qa = lead_at(q, c->lead, c->ext, b) + i0 * step(q, r - 2);
  for (int hh = 0; hh < nh; hh++)
    nx_cpu_stage_as(q, qa + (h0 + hh) * step(q, r - 3), step(q, r - 1),
                    step(q, r - 2), dk, nt, DT,
                    (uint8_t *)(x->q + hh * nt * dk), dk);
  for (int i = 0; i < rows; i++) {
    x->m[i] = -INFINITY;
    x->l[i] = 0;
  }
  memset(x->acc, 0, sizeof(T) * (size_t)(rows * dv));
  uint8_t present[KEYS];
  /* Classes (attention.c): the shared table's, else the unit's ranges',
     else mixed. */
  int ranged = c->cls == NULL && c->ranges != NULL && len > start;
  if (ranged)
    ranges_of(c, x->lo, x->hi, u, start / KEYS, (len + KEYS - 1) / KEYS);
  /* Blocks stay anchored at key 0: the first is the start's, its keys below
     the start absent, so that the row has the bits of a mask hiding them. A
     start at or past the length leaves no key. */
  for (int64_t j0 = start / KEYS * KEYS; start < len && j0 < len; j0 += KEYS) {
    int nk = (int)(len - j0 < KEYS ? len - j0 : KEYS);
    int from = (int)(start > j0 ? start - j0 : 0);
    int64_t k = j0 / KEYS;
    int cls = c->cls != NULL ? c->cls[tile * c->blocks + k]
              : ranged       ? class_of(x->lo[k], x->hi[k])
                             : MIXED;
    if (cls == HIDDEN) continue;
    int mask = c->mask && cls == MIXED;
    int nr = runs_of(c, x->runs, b, kh, j0, nk, from, present);
    if (nr == 0) continue;
    int all = 1;
    for (int j = 0; j < nk; j++) all &= present[j];
    /* Visibility: the mask program's output 0, head by head, of keys the
       kernel reads. */
    if (mask) {
      const uint8_t *visible =
          c->visible != NULL
              ? c->visible + (tile * c->blocks + k) * c->tr * KEYS
              : NULL;
      for (int hh = 0; hh < nh; hh++) {
        int64_t p = (((b * c->hq + h0 + hh) * c->tq + i0) * c->tk) + j0;
        if (visible == NULL)
          nx_cpu_prog_terms(c->prog, &c->pl, 0, p, 1, nk, c->tk, nt,
                            x->vis + hh * nt * nk);
        else
          for (int i = 0; i < nt; i++)
            memcpy(x->vis + (hh * nt + i) * nk, visible + i * KEYS,
                   (size_t)nk);
      }
      if (!all)
        for (int i = 0; i < rows; i++)
          for (int j = 0; j < nk; j++) x->vis[i * nk + j] &= present[j];
    } else if (!all)
      for (int i = 0; i < rows; i++)
        memcpy(x->vis + i * nk, present, (size_t)nk);
    int any = 0, hidden = 0;
    if (mask || !all)
      for (int i = 0; i < rows; i++) {
        const uint8_t *vi = x->vis + i * nk;
        int n = 0;
        for (int j = 0; j < nk; j++) n += vi[j] != 0;
        x->sees[i] = n > 0;
        x->hides[i] = n > 0 && n < nk;
        any |= n > 0;
        hidden |= x->hides[i];
      }
    else {
      memset(x->sees, 1, (size_t)rows);
      memset(x->hides, 0, (size_t)rows);
      any = 1;
    }
    if (!any) continue;
    /* Scores of the rows that see a key; an absent key's, 0 until the
       mask hides it. */
    if (!all || dk == 0)
      for (int i = 0; i < rows; i++)
        memset(x->s + i * KEYS, 0, sizeof(T) * (size_t)nk);
    /* Each score adds its products in increasing dimension from +0, each
       fused: on the chain kernel's tiles over the keys staged transposed,
       or, for few rows, each row against the keys in rows. */
    for (int g = 0; dk > 0 && g < nr; g++) {
      const run *v = &x->runs[g];
#if ROWWISE
      if (rows < CHAIN_ROWS) {
        const T *k;
        int64_t ks;
        if (c->k_in) {
          k = (const T *)c->a[K].base + v->ka;
          ks = v->kk;
        } else {
          nx_cpu_stage_as(&c->a[K], v->ka, c->kd, v->kk, dk, v->n, DT,
                          (uint8_t *)x->kt, dk);
          k = x->kt;
          ks = dk;
        }
        row_scores(x->q, rows, k, ks, v->n, dk, x->s + v->j);
        continue;
      }
#endif
      nx_cpu_stage_as(&c->a[K], v->ka, v->kk, c->kd, v->n, dk, DT,
                      (uint8_t *)(x->kt + v->j), KEYS);
      if (rows >= CHAIN_ROWS)
        for (int j = 0; j < v->n; j += c->nr) {
          int n = v->n - j < c->nr ? v->n - j : c->nr;
          c->pv(rows, n, dk, x->q, dk, 1, x->kt + v->j + j, KEYS,
                x->s + v->j + j, KEYS, 0);
        }
      else
        for (int i = 0; i < rows; i++) {
          if (!x->sees[i]) continue;
          T *y = x->s + i * KEYS + v->j;
          memset(y, 0, sizeof(T) * (size_t)v->n);
          c->gemv(v->n, dk, x->kt + v->j, KEYS, x->q + i * dk, y);
        }
    }
    for (int i = 0; i < rows; i++) {
      T *s = x->s + i * KEYS;
      for (int j = 0; j < nk; j++) s[j] *= scale;
    }
    /* The score program's output 1 over the scores, head by head. */
    if (c->score)
      for (int hh = 0; hh < nh; hh++) {
        int64_t p = (((b * c->hq + h0 + hh) * c->tq + i0) * c->tk) + j0;
        T *s = x->s + hh * nt * KEYS;
        nx_cpu_prog_tile(c->prog, &c->pl, 1, p, nk, c->tk, nt,
                         (uint8_t *)x->t, 0, s, KEYS);
        for (int i = 0; i < nt; i++)
          if (x->sees[hh * nt + i])
            memcpy(s + i * KEYS, x->t + i * nk, sizeof(T) * (size_t)nk);
      }
    F(values_of)(c, x, nr);
    if (mask || !all)
      for (int i = 0; i < rows; i++) {
        if (!x->hides[i]) continue;
        T *s = x->s + i * KEYS;
        const uint8_t *vi = x->vis + i * nk;
        for (int j = 0; j < nk; j++) s[j] = vi[j] ? s[j] : -INFINITY;
      }
    /* Output 2 on the visible pairs: [kept] the pairs whose values count,
       [drops] the rows with a visible pair it drops. */
    const uint8_t *use = x->vis;
    int dropping = 0;
    if (c->keep) {
      for (int hh = 0; hh < nh; hh++) {
        int64_t p = (((b * c->hq + h0 + hh) * c->tq + i0) * c->tk) + j0;
        nx_cpu_prog_terms(c->prog, &c->pl, 2, p, 1, nk, c->tk, nt,
                          x->kept + hh * nt * nk);
      }
      for (int i = 0; i < rows; i++) {
        uint8_t *ki = x->kept + i * nk;
        const uint8_t *vi = x->vis + i * nk;
        int d = 0;
        for (int j = 0; j < nk; j++) {
          int seen = mask || !all ? vi[j] != 0 : 1;
          d |= seen && !ki[j];
          ki[j] = seen && ki[j];
        }
        x->drops[i] = (uint8_t)(x->sees[i] && d);
        dropping |= x->drops[i];
      }
      use = x->kept;
    } else
      for (int i = 0; i < rows; i++) x->drops[i] = 0;
    /* A value not finite at a key hidden from a row or dropped sends the
       row's products through the pairs it keeps alone. */
    int picking = 0;
    if (hidden || dropping) {
      for (int j = 0; j < nk; j++) x->bad[j] = 0;
      for (int j = 0; j < x->vn; j++)
        x->bad[x->vj + j] = (uint8_t)F(any_bad)(x->v + j * x->vs, dv);
      for (int i = 0; i < rows; i++) {
        x->picks[i] = 0;
        if (!x->hides[i] && !x->drops[i]) continue;
        const uint8_t *vi = use + i * nk;
        for (int j = 0; j < nk; j++) x->picks[i] |= !vi[j] && x->bad[j];
        picking |= x->picks[i];
      }
    }
    F(updates)(x, rows, nk);
    /* The weights of the pairs output 2 drops are 0, past the row's sum. */
    if (dropping)
      for (int i = 0; i < rows; i++) {
        if (!x->drops[i]) continue;
        T *s = x->s + i * KEYS;
        const uint8_t *ki = x->kept + i * nk;
        for (int j = 0; j < nk; j++) s[j] = ki[j] ? s[j] : 0;
      }
    /* Each row's products of the block into its part, from +0: a gemv a
       row for few rows, else the chain kernel's tiles, whose parts of the
       rows that see no key or add their visible pairs apart are not
       read. */
    if (rows < CHAIN_ROWS)
      for (int i = 0; i < rows; i++) {
        if (!x->sees[i]) continue;
        if (picking && x->picks[i]) {
          F(picked)(c, x, use, i, nk);
          continue;
        }
        memset(x->part + i * dv, 0, sizeof(T) * (size_t)dv);
        c->gemv(dv, x->vn, x->v, x->vs, x->s + i * KEYS + x->vj,
                x->part + i * dv);
      }
    else {
      for (int64_t e = 0; e < dv; e += c->nr) {
        int n = (int)(dv - e < c->nr ? dv - e : c->nr);
        c->pv(rows, n, x->vn, x->s + x->vj, KEYS, 1, x->v + e, x->vs,
              x->part + e, dv, 0);
      }
      for (int i = 0; i < rows; i++)
        if (x->sees[i] && picking && x->picks[i])
          F(picked)(c, x, use, i, nk);
    }
    for (int i = 0; i < rows; i++)
      if (x->sees[i]) F(rescale)(c, x, i);
  }
  if (c->spans == 1 || c->begin[u + 1] - c->begin[u] == 1) {
    F(store)(c, b, h0, i0, nh, nt, x->m, x->l, x->acc);
    return;
  }
  T *p = F(part)(c, i);
  memcpy(p, x->m, sizeof(T) * (size_t)rows);
  memcpy(p + c->pr, x->l, sizeof(T) * (size_t)rows);
  memcpy(p + 2 * c->pr, x->acc, sizeof(T) * (size_t)(rows * dv));
}

/* The live spans of units [lo, hi) of the tiles' loop, one tile each,
   joined in increasing order into the first's part, then stored, but for
   a unit of one, which stored its own. A row's next
   span, of maximum ms, sum ls and products ps, joins its m, l and acc as a
   block does where its maximum rises (updates, rescale), the state of the
   lesser maximum scaled, so that a term passes one fused multiply-add a
   join: where ms > m, α = exp (m - ms), l = α l + ls, acc = α acc + ps and
   m = ms; otherwise β = exp (ms - m), 1 where both are -inf, l = β ls + l,
   acc = β ps + acc, and m a NaN where ms is. */
static void F(join)(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const att *c = ctx;
  int64_t dv = c->dv, pr = c->pr;
  for (int64_t u = lo; u < hi; u++) {
    int64_t chunk = u % c->chunks, kh = u / c->chunks % c->hk;
    int64_t b = u / c->chunks / c->hk;
    int64_t h0 = kh * c->g + chunk * c->hg;
    int nh = (int)(c->g - chunk * c->hg < c->hg ? c->g - chunk * c->hg : c->hg);
    int nt = (int)c->tq, rows = nh * nt;
    int64_t first = c->begin[u], past = c->begin[u + 1];
    if (past - first == 1) continue;
    if (first == past) {
      T m[ROWS], l[ROWS];
      for (int i = 0; i < rows; i++) {
        m[i] = -INFINITY;
        l[i] = 0;
      }
      F(store)(c, b, h0, 0, nh, nt, m, l, NULL);
      continue;
    }
    T *p = F(part)(c, first), *m = p, *l = p + pr, *acc = p + 2 * pr;
    for (int64_t s = first + 1; s < past; s++) {
      const T *q = F(part)(c, s), *ms = q, *ls = q + pr;
      for (int i = 0; i < rows; i++) {
        T *a = acc + i * dv;
        const T *ps = q + 2 * pr + i * dv;
        if (ms[i] > m[i]) {
          T alpha = EXP(m[i] - ms[i]);
          l[i] = FMA(alpha, l[i], ls[i]);
          for (int64_t e = 0; e < dv; e++) a[e] = FMA(alpha, a[e], ps[e]);
          m[i] = ms[i];
        } else {
          T beta =
              m[i] == -INFINITY && ms[i] == -INFINITY ? 1 : EXP(ms[i] - m[i]);
          l[i] = FMA(beta, ls[i], l[i]);
          for (int64_t e = 0; e < dv; e++) a[e] = FMA(beta, ps[e], a[e]);
          m[i] = ms[i] != ms[i] ? ms[i] : m[i];
        }
      }
    }
    F(store)(c, b, h0, 0, nh, nt, m, l, acc);
  }
}

static void F(body)(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  att *c = ctx;
  uint8_t *mem = nx_cpu_take(F(scratch_bytes)(c));
  if (mem == NULL) {
    atomic_store(&c->failed, 1);
    return;
  }
  F(scratch) *x = (F(scratch) *)align64(mem);
  F(lay_out)(c, x);
  for (int64_t u = lo; u < hi; u++) F(unit)(c, x, u);
  nx_cpu_give(mem);
}

#undef T
#undef DT
#undef WORD
#undef SWORD
#undef EXPONENT
#undef EXP
#undef EXP_NEAR
#undef EXP_BIG
#undef LOG
#undef FMA
#undef ROWWISE
#undef F
