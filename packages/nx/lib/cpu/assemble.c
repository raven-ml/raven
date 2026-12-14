/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Assemblies, and folds: the adjoint of a padded, windowed load.

   An assembly is one job over slabs, each a run of the result. A slab is
   filled, then takes every piece's part in it in order, so the last piece
   holding an element wins and each thread writes elements of its own, while
   the lines it filled are still in its cache. Around a single piece, as a
   pad's, only what the piece leaves out is filled, so that every element is
   written once. Pieces that cover the result (nx_array.h, Coverings), as a
   concatenation's do, leave nothing to fill, which is found out only where
   that takes less time than the fill. A first piece that is the destination
   over the whole result is already in place.

   A fold's result starts at -0, the sum of no term with no +0 in it: a
   float's -0 + x is x, so each element is the sum of its taps alone, a
   single -0 tap included. Then each tap, the indices along the window axes
   in C order, adds the operand's elements of that tap into the result:
   within a tap each result element receives at most one, so every element
   adds its taps in C order, as nx_cpu.mli states. An element no tap
   reaches is set to +0 last. Taps are a product of each axis's spans, so
   an element no tap reaches is one whose index along some axis no span
   holds: those slices are set, axis by axis. Along an
   axis, the operand's indices whose padded coordinate w·step + j·dilation
   lands on an element, lo + i·(interior + 1) with 0 <= i < d, step by a
   constant and so do the i they land on: a tap is one box of the operand
   added into one box of the result, rows by rows.c's add. An axis no
   window takes is one of step 1 and tap 0, and its span is every tap's:
   the leading such axes, as a convolution's batch and channels, cut the
   boxes into slabs of disjoint results that threads take whole, each
   starting its slab at -0, then adding its taps in order while it holds
   the operand's slab in cache. Where the leading axes' indices miss some
   slab, as padding along them does, the whole result starts at -0 first.

   An operand whose taps lie innermost, as a convolution's [n; c; h; w; kh;
   kw] does, gives each tap's rows a step of the taps' count: adding them
   ran at about three cycles an element on one fudge core. On a target
   that copies strided rows (cpu.h's NX_CPU_COPY_STRIDED), where the
   slab fits half the L2, a unit first copies it into scratch with the
   taps outermost, through the copy's transposed tiles, and adds each
   tap's rows from there in unit steps. A narrow float's or sub-byte
   dtype's rows, which the stage gathers into slots anyway, do not. */

#include <stdlib.h>
#include <string.h>

#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "cpu.h"

/* Assemblies */

/* A fill of the element of bits [fill] into [dst]. */
typedef struct {
  const nx_array *dst;
  const uint8_t *fill;
} filling;

/* A fill's block. */
static void fill_block(const nx_cpu_block *b, void *ctx) {
  const filling *f = ctx;
  nx_cpu_fill_block(f->dst, b, f->fill);
}

/* The most elements of a box that fills as one block, without a walk. */
#define SMALL_BOX 4096

/* Stores the element of bits [fill] into the box of [dst] from [first],
   of [r] axes of [extent] stepping [step] elements, on the job's threads
   as a fill's walk does; a small box of up to three axes is one block. */
static void fill_box(const nx_array *dst, const uint8_t *fill, int r,
                     const int64_t *extent, const int64_t *step,
                     int64_t first) {
  nx_loop l;
  int64_t n = 1;
  for (int i = 0; i < r; i++) {
    n *= l.extent[i] = extent[i];
    l.step[0][i] = step[i];
  }
  if (n == 0) return;
  l.first[0] = first;
  l.rank = nx_coalesce_dims(1, r, l.extent, l.step);
  filling f = {dst, fill};
  int q = l.rank;
  if (q <= 3 && n <= SMALL_BOX) {
    nx_cpu_block b;
    b.n0 = l.extent[q - 1];
    b.n1 = q > 1 ? l.extent[q - 2] : 1;
    b.n2 = q > 2 ? l.extent[0] : 1;
    b.at[0] = first;
    b.s0[0] = l.step[0][q - 1];
    b.s1[0] = q > 1 ? l.step[0][q - 2] : 0;
    b.s2[0] = q > 2 ? l.step[0][0] : 0;
    fill_block(&b, &f);
    return;
  }
  int w = dst->bits < 8 ? 1 : dst->bits / 8;
  nx_cpu_walk(1, dst, &l, NX_CPU_SLOT / w, w, fill_block, &f);
}

/* What a call takes past its elements' moves (cpu.h, Calls and jobs,
   scalar): a piece's copy in a slab, 5.6 KiB for one int4 element of rank 7
   along reversed axes (Core Ultra 5 235, 2026-12-13); a span's step over a
   position of a tap (span_of), 313 for a fold of one axis, its sums
   included (fudge, 2026-10-14). */
#define PIECE_COST 16384
#define SPAN_COST 512

/* A slab's look at a piece, in the same bytes: slabs priced at 64 a look
   ran the bench's grid of 4096 pieces in 1.1 to 1.5 times the time (Core
   Ultra 5 235). */
#define LOOK_COST 256

/* What nx_covers takes, in the same bytes (Core Ultra 5 235, 2026-12-13):
   its sort, 490 to 530 a key and doubling of the keys, for the 8194 and
   16388 keys of 4096 pieces of one and two cut axes; a pair of pieces' test
   along an axis, 79 for two intervals' bounds (fudge, 2026-10-14), before
   ranges_meet's residue. */
#define CORNER_COST 512
#define PAIR_COST 128

/* The mean bytes of a piece from which pieces that leave nothing to fill
   run one after another, each a copy's own job. A transposed piece's tiles
   then read whole lines and may stream (copy.c): two of 8 MiB took 208 us
   in slabs against 139, two of 2 MiB 29 against 42 (Core Ultra 5 235). */
#define LARGE_PIECE (4 * 1024 * 1024)

/* The most bytes of a slab of a single piece, the rows of its fill and of
   the piece close together: half the columns of 4096x4096 float32 took 1.31
   ms in a job's chunks, 1.25 so, and 1.21 row by row (Core Ultra 5 235). */
#define PAD_SLAB (32 * 1024)

/* What moving, filling or adding [n] elements of [dt] takes, at a strided
   walk's bound (streaming): a walk of them at their bytes an element
   costs at most this. */
static double moves_cost(int dt, double n) {
  return NX_CPU_STRIDED_COST * nx_cpu_width(dt) * n;
}

/* An assembly: the result a[0], of [r] axes of [shape], and its pieces a[1]
   to a[np], piece j's region along axis i the range at ranges[3·(j·r + i)].
   Pieces before [first] are in place, and an element's copy costs [per].
   Where [fill] is not NULL the element of its bits is at every index first.
   A slab is one of [parts] parts of the axis [cut] at one index of the axes
   before it: a run of the result, which is C-contiguous. */
typedef struct {
  const nx_array *a;
  const uint8_t *fill;
  int first, np, r, cut;
  int64_t parts;
  const int64_t *shape, *ranges;
  double per;
} assembly;

/* The elements in [lo, hi) of the range [x], a Move.range's start, count and
   step: how many, at most 0 for none, from the range's index [*from]. */
static int64_t within(const int64_t *x, int64_t lo, int64_t hi,
                      int64_t *from) {
  int64_t start = x[0], n = x[1], step = n > 1 ? x[2] : 1;
  if (step < 0) {
    /* Its elements negated ascend. */
    int64_t least = 1 - hi;
    hi = 1 - lo;
    lo = least;
    start = -start;
    step = -step;
  }
  *from = 0;
  if (start >= hi || start + (n - 1) * step < lo) return 0;
  if (start < lo) *from = (lo - start + step - 1) / step;
  int64_t end = (hi - start + step - 1) / step;
  return (end < n ? end : n) - *from;
}

/* Copies piece [j]'s elements in the box [lo, hi) of the result. */
static void copy_piece(const assembly *s, int j, const int64_t *lo,
                       const int64_t *hi) {
  const nx_array *d = &s->a[0], *p = &s->a[1 + j];
  int r = s->r;
  const int64_t *x = s->ranges + 3 * j * r;
  nx_loop l;
  l.first[0] = d->offset;
  l.first[1] = p->offset;
  for (int i = 0; i < r; i++, x += 3) {
    int64_t from;
    l.extent[i] = within(x, lo[i], hi[i], &from);
    if (l.extent[i] <= 0) return;
    l.step[0][i] = x[2] * d->dim[r + i];
    l.step[1][i] = p->dim[r + i];
    l.first[0] += x[0] * d->dim[r + i] + from * l.step[0][i];
    l.first[1] += from * l.step[1][i];
  }
  l.rank = nx_coalesce_dims(2, r, l.extent, l.step);
  nx_cpu_copy_loop(d->base, p->base, d->bits, &l, s->per);
}

static int64_t clamp(int64_t x, int64_t lo, int64_t hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/* Fills the box [lo, hi) of the result: around a single piece, the boxes
   before and after it along each axis, within it along the axes before;
   else, or where that piece steps over indices, what is left whole. */
static void fill_around(const assembly *s, const int64_t *lo,
                        const int64_t *hi) {
  const nx_array *d = &s->a[0];
  int r = s->r, whole = s->np != 1;
  const int64_t *step = d->dim + r;
  int64_t extent[NX_MAX_RANK], first = d->offset;
  for (int i = 0; i < r; i++) {
    extent[i] = hi[i] - lo[i];
    first += lo[i] * step[i];
  }
  for (int i = 0; i < r && s->np == 1; i++) {
    const int64_t *x = s->ranges + 3 * i;
    if (x[1] > 1 && x[2] != 1) {
      whole = 1;
      continue;
    }
    int64_t from = clamp(x[0], lo[i], hi[i]);
    int64_t to = clamp(x[0] + x[1], from, hi[i]);
    extent[i] = from - lo[i];
    fill_box(d, s->fill, r, extent, step, first);
    extent[i] = hi[i] - to;
    fill_box(d, s->fill, r, extent, step, first + (to - lo[i]) * step[i]);
    extent[i] = to - from;
    first += (from - lo[i]) * step[i];
  }
  if (whole) fill_box(d, s->fill, r, extent, step, first);
}

/* A job's units: each a slab, its fill then every piece's part in order. */
static void slab_units(int64_t from, int64_t to, int worker, void *ctx) {
  (void)worker;
  const assembly *s = ctx;
  int64_t lo[NX_MAX_RANK] = {0}, hi[NX_MAX_RANK];
  for (int i = 0; i < s->r; i++) hi[i] = s->shape[i];
  for (int64_t u = from; u < to; u++) {
    int64_t part = u % s->parts, at = u / s->parts;
    if (s->r > 0) {
      int64_t d = s->shape[s->cut];
      lo[s->cut] = d * part / s->parts;
      hi[s->cut] = d * (part + 1) / s->parts;
    }
    for (int i = s->cut - 1; i >= 0; i--) {
      lo[i] = at % s->shape[i];
      hi[i] = lo[i] + 1;
      at /= s->shape[i];
    }
    if (s->fill != NULL) fill_around(s, lo, hi);
    for (int j = s->first; j < s->np; j++) copy_piece(s, j, lo, hi);
  }
}

/* Chooses the slabs of the assembly [s], of [total] elements, and runs it at
   [cost]. A slab costs at least what a job asks for a thread, and eight
   times its looks at the pieces, and a single piece's holds at most PAD_SLAB
   bytes. Large pieces run in one slab, where each copy begins a job of its
   own. */
static void assemble_job(assembly *s, int64_t total, double cost) {
  int64_t bytes = total * s->a[0].bits / 8;
  int threads = nx_cpu_threads(2 * bytes, cost);
  int64_t slabs = threads == 1 ? 1 : (int64_t)threads * NX_CPU_CHUNKS;
  if (s->np == 1 && slabs < bytes / PAD_SLAB) slabs = bytes / PAD_SLAB;
  double most = cost / (NX_CPU_THREAD_BYTES + 8.0 * LOOK_COST * s->np);
  if (slabs > most) slabs = (int64_t)most;
  if (slabs < 1 || (s->fill == NULL && bytes / s->np >= LARGE_PIECE))
    slabs = 1;
  int64_t before = 1;
  s->cut = 0;
  while (s->cut < s->r - 1 && before * s->shape[s->cut] < slabs)
    before *= s->shape[s->cut++];
  s->parts = (slabs + before - 1) / before;
  if (s->r > 0 && s->parts > s->shape[s->cut]) s->parts = s->shape[s->cut];
  nx_cpu_job(s->r > 0 ? before * s->parts : 1, 2 * bytes, cost, slab_units, s);
}

/* What nx_covers takes at most for [np] pieces of rank [r]: the corners of
   every piece along up to NX_TILE_AXES axes, and each pair's comparison
   where a region is [stepped] or more axes may be cut. */
static double covers_cost(int np, int r, int stepped) {
  double m = np;
  int p = r < NX_TILE_AXES ? r : NX_TILE_AXES;
  uint64_t keys = (uint64_t)(np + 1) << p;
  double pairs = stepped || r > NX_TILE_AXES ? m * (m - 1) / 2 * r : 0;
  return CORNER_COST * (double)keys * (64 - __builtin_clzll(keys)) +
         PAIR_COST * pairs;
}

/* Whether the pieces are known to leave no index of the result out: asked
   only where the answer, from one core, takes less time than the fill it
   may save takes the job's threads, and 0 where its scratch cannot be had,
   since a fill too many changes no element. */
static int covered_for_less(const assembly *s, int64_t total, int stepped,
                            double cost) {
  int64_t bytes = total * s->a[0].bits / 8;
  if (covers_cost(s->np, s->r, stepped) * nx_cpu_threads(2 * bytes, cost) >=
      (double)bytes)
    return 0;
  void *scratch = malloc(nx_covers_bytes(s->np));
  int covered = scratch != NULL && nx_covers(s->np, s->r, s->shape, s->ranges,
                                             scratch) == 1;
  free(scratch);
  return covered;
}

/* The table of an assembly of more than NX_MAX_OPERANDS operands, their
   descriptors then the pieces' ranges, which a custom block owns, so that an
   exception the door raises leaves it to the finalizer. */

static void free_table(value v) { free(*(void **)Data_custom_val(v)); }

static struct custom_operations table_ops = {
    "nx.cpu.assemble",          free_table,
    custom_compare_default,     custom_hash_default,
    custom_serialize_default,   custom_deserialize_default,
    custom_compare_ext_default, custom_fixed_length_default};

/* Frees the table [v] owns, if any, with the domain lock released
   (nx_free_released). */
static void drop_table(value v) {
  if (v == Val_unit) return;
  void *b = *(void **)Data_custom_val(v);
  *(void **)Data_custom_val(v) = NULL;
  nx_free_released(b);
}

/* Whether the range [x], a Move.range's start, count and step, keeps
   elements of an axis of extent [d], as Move.Slice takes it. */
static int keeps(const int64_t *x, int64_t d) {
  int64_t start = x[0], count = x[1], step = x[2], last;
  if (step == 0 || count < 0) return 0;
  if (count == 0) return 1;
  if (__builtin_mul_overflow(count - 1, step, &last) ||
      __builtin_add_overflow(start, last, &last))
    return 0;
  return start >= 0 && start < d && last >= 0 && last < d;
}

/* The operands of an assembly as the door reads them, the destination
   then each piece, from the roots [vd] and [vpieces]: each piece is read
   once, its region into [ranges] and checked there, as another domain may
   write [vpieces]. [elements] counts the pieces', for the price, and
   [stepped] tells whether a region steps over an index. */
typedef struct {
  const value *vd, *vpieces;
  int r, dt;
  const int64_t *shape;
  int64_t *ranges, elements;
  int stepped;
} reading;

static int operand(void *ctx, int k, nx_operand *in) {
  reading *c = ctx;
  if (k == 0) {
    *in = (nx_operand){*c->vd, c->dt, 1};
    return NX_OK;
  }
  int j = k - 1, r = c->r;
  value piece = Field(*c->vpieces, j), region = Field(piece, 0);
  int64_t ps[2 * NX_MAX_RANK], off, n = 1;
  *in = (nx_operand){Field(piece, 1), c->dt, 0};
  if ((int)Wosize_val(region) != r || nx_array_layout(in->array, ps, &off) != r)
    return NX_SHAPE;
  for (int i = 0; i < r; i++) {
    int64_t *x = c->ranges + 3 * (j * r + i);
    for (int f = 0; f < 3; f++) x[f] = Long_val(Field(Field(region, i), f));
    if (!keeps(x, c->shape[i]) || ps[i] != x[1]) return NX_SHAPE;
    c->stepped |= x[1] > 1 && x[2] != 1 && x[2] != -1;
    n *= x[1];
  }
  c->elements += n;
  return NX_OK;
}

/* The external. [vfill] is the fill's bits and [vpieces] the pieces, each a
   region, a Move.range per axis, and its array, which the door reads with
   the regions (operand). */
value nx_cpu_assemble(value vfill, value vd, value vpieces) {
  CAMLparam3(vfill, vd, vpieces);
  CAMLlocal1(table);
  int np = (int)Wosize_val(vpieces), n = 1 + np;
  int64_t shape[2 * NX_MAX_RANK], off;
  int r = nx_array_layout(vd, shape, &off);
  /* On the stack up to NX_MAX_OPERANDS operands: from the C heap, a
     concatenation of two 4-element pieces spent a tenth of its
     instructions on its table. */
  nx_array few[NX_MAX_OPERANDS], *a = few;
  int64_t few_ranges[3 * NX_MAX_RANK * NX_MAX_OPERANDS], *ranges = few_ranges;
  if (n > NX_MAX_OPERANDS) {
    size_t bytes = (size_t)n * sizeof *a;
    table = caml_alloc_custom(&table_ops, sizeof(void *), 0, 1);
    *(void **)Data_custom_val(table) = NULL;
    a = nx_cpu_alloc_released(bytes + 3 * (size_t)r * np * sizeof *ranges);
    if (a == NULL) caml_raise_out_of_memory();
    /* A collection within the release moves the custom block, found through
       its root after. */
    *(void **)Data_custom_val(table) = a;
    ranges = (int64_t *)((uint8_t *)a + bytes);
  }
  uint8_t fill[16] = {0};
  size_t nfill = caml_string_length(vfill);
  memcpy(fill, String_val(vfill), nfill < sizeof fill ? nfill : sizeof fill);
  int dt = nx_array_dtype(vd);
  reading c = {&vd, &vpieces, r, dt, shape, ranges, 0, 0};
  int e = nx_read_each(n, operand, &c, a);
  if (e) {
    drop_table(table);
    CAMLreturn(Val_int(e));
  }
  double moved = nx_cpu_elements(&a[0]) + (double)c.elements;
  double cost = moves_cost(dt, moved) + PIECE_COST * (double)np;
  int released = nx_cpu_release(cost, n, a);
  int64_t total = 1;
  for (int i = 0; i < r; i++) total *= shape[i];
  /* A piece the door found identical to the destination is in place only
     as the first, over the whole result in order; elsewhere the kernel
     would read it at other indices than it writes. */
  int in_place = np > 0 && a[1].alias;
  for (int i = 0; i < r && in_place; i++) {
    const int64_t *x = ranges + 3 * i;
    in_place = x[0] == 0 && x[1] == shape[i] && (x[2] == 1 || x[1] <= 1);
  }
  for (int j = 0; j < np; j++)
    if (a[1 + j].alias && !(j == 0 && in_place)) e = NX_OVERLAP;
  assembly s = {.a = a, .fill = fill, .np = np, .r = r, .shape = shape,
                .ranges = ranges, .per = nx_cpu_width(dt)};
  if (!e && total > 0) {
    s.first = in_place;
    if (in_place || covered_for_less(&s, total, c.stepped, cost))
      s.fill = NULL;
    assemble_job(&s, total, cost);
  }
  nx_cpu_reacquire(released);
  nx_done(n, a);
  drop_table(table);
  CAMLreturn(Val_int(e));
}

/* Folds */

/* A padding, Nx_kernel.pad, copied out of OCaml: [lo], [hi] and
   [interior] by axis of its [rank], then by window its axis, size, step
   and dilation. */
typedef struct {
  int rank, nwindows;
  int64_t lo[NX_MAX_RANK], hi[NX_MAX_RANK], interior[NX_MAX_RANK];
  int64_t window[NX_MAX_RANK][4];
} load_pad;

/* Copies the Nx_kernel.pad [v] into [p] and answers NX_OK, or NX_SHAPE
   where [lo], [hi] and [interior] differ in length or the rank and the
   windows number more than NX_MAX_RANK. Reads [v] alone and allocates
   nothing. */
static int pad_of(value v, load_pad *p) {
  value lo = Field(v, 0), hi = Field(v, 1), inner = Field(v, 2);
  value windows = Field(v, 3);
  mlsize_t r = Wosize_val(lo), nw = Wosize_val(windows);
  if (Wosize_val(hi) != r || Wosize_val(inner) != r || r + nw > NX_MAX_RANK)
    return NX_SHAPE;
  p->rank = (int)r;
  p->nwindows = (int)nw;
  for (mlsize_t i = 0; i < r; i++) {
    p->lo[i] = Long_val(Field(lo, i));
    p->hi[i] = Long_val(Field(hi, i));
    p->interior[i] = Long_val(Field(inner, i));
  }
  /* A Move.window: axis, size, step, dilation. */
  for (mlsize_t k = 0; k < nw; k++)
    for (int f = 0; f < 4; f++)
      p->window[k][f] = Long_val(Field(Field(windows, k), f));
  return NX_OK;
}

/* The number of windows of [w] (axis, size, step, dilation) along an axis
   of extent [e], as Move.Window counts them: none where the dilated window
   is longer than the axis. The reach is compared through a division, so no
   product overflows. */
static int64_t nx_cpu_windows(int64_t e, const int64_t *w) {
  if (e < 1 || w[1] - 1 > (e - 1) / w[3]) return 0;
  return (e - 1 - w[3] * (w[1] - 1)) / w[2] + 1;
}

/* Fills [y] with the shape an operand of shape [x] and rank [r] has once
   padded by [p], its windows' axes last, as Nx_kernel.Shape.padded
   computes it. Answers NX_OK, or NX_SHAPE for a pad it cannot apply: [r]
   other than [p]'s rank, an extent below zero or past int64, or a window
   whose size, step or dilation is below one. */
static int padded_shape(const load_pad *p, int r, const int64_t *x,
                        int64_t *y) {
  if (p->rank != r) return NX_SHAPE;
  for (int i = 0; i < r; i++) {
    int64_t d = x[i], gaps = 0, e;
    if (p->interior[i] < 0) return NX_SHAPE;
    if (d > 0 && __builtin_mul_overflow(p->interior[i], d - 1, &gaps))
      return NX_SHAPE;
    if (__builtin_add_overflow(p->lo[i], p->hi[i], &e) ||
        __builtin_add_overflow(e, d, &e) || __builtin_add_overflow(e, gaps, &e))
      return NX_SHAPE;
    if (e < 0) return NX_SHAPE;
    y[i] = e;
  }
  for (int k = 0; k < p->nwindows; k++) {
    const int64_t *w = p->window[k]; /* axis, size, step, dilation */
    if (w[0] < 0 || w[0] >= r || (k > 0 && w[0] <= p->window[k - 1][0]))
      return NX_SHAPE;
    if (w[1] < 1 || w[2] < 1 || w[3] < 1) return NX_SHAPE;
    y[w[0]] = nx_cpu_windows(y[w[0]], w);
    y[r + k] = w[1];
  }
  return NX_OK;
}


/* Zeroes the [n] elements of [a] from position [p], contiguous: a
   sub-byte dtype's as a run (nx_array.h), whose end bytes other units'
   runs may share. */
static void zero_run(const nx_array *a, int64_t p, int64_t n) {
  if (a->bits < 8) nx_sub_fill_run(a->base, a->bits, p, n, 0);
  else memset(a->base + p * (a->bits / 8), 0, (size_t)(n * (a->bits / 8)));
}

/* Stores the element of bits [start] into the [n] elements of [a] from
   position [p], contiguous, as zero_run does. */
static void start_run(const nx_array *a, const uint8_t *start, int64_t p,
                      int64_t n) {
  nx_cpu_block b = {.n0 = n, .n1 = 1, .n2 = 1, .at = {p}, .s0 = {1}};
  nx_cpu_fill_block(a, &b, start);
}

/* The bits of -0 of [dt], a float's or each part of a complex number's
   sign alone, into [start]; 0 for another dtype. Answers whether they are
   -0's. */
static int negative_zero(int dt, uint8_t *start) {
  memset(start, 0, 16);
  int bits = nx_dtype_row_of(dt).bits, kind = nx_dtype_row_of(dt).kind;
  if (kind == NX_KIND_FLOAT) {
    if (bits < 8) start[0] = (uint8_t)(1u << (bits - 1));
    else start[bits / 8 - 1] = 0x80;
    return 1;
  }
  if (kind == NX_KIND_COMPLEX) {
    start[bits / 16 - 1] = 0x80;
    start[bits / 8 - 1] = 0x80;
    return 1;
  }
  return 0;
}

/* An axis of a tap's box: [count] operand indices from [x0] stepping [xs],
   landing on result indices from [d0] stepping [ds]. */
typedef struct {
  int64_t count, x0, xs, d0, ds;
} span;

/* The span of the operand's indices w in [0, n) along an axis of the
   result's extent [d] that land on it at tap [j]: w·step + j·dilation =
   lo + i·s. */
static span span_of(int64_t n, int64_t step, int64_t j, int64_t dilation,
                    int64_t lo, int64_t s, int64_t d) {
  span a = {0, 0, 0, 0, 0};
  for (int64_t w = 0; w < n; w++) {
    int64_t q = w * step + j * dilation - lo;
    if (q < 0 || q % s != 0 || q / s >= d) continue;
    if (a.count == 0) {
      a.x0 = w;
      a.d0 = q / s;
    } else if (a.count == 1) {
      a.xs = w - a.x0;
      a.ds = q / s - a.d0;
    }
    a.count++;
  }
  return a;
}

/* The bytes of a narrow row's piece in its carrier, each operand's: small,
   since the slots live on the stack of every padded load's copy. */
#define ADD_SLOT 2048

/* Adds the [n] elements of operand 1 from position [x], [sx] apart, into
   those of operand 0 from [d], [sd] apart, by [add], the row of their
   carrier. A narrow float or a sub-byte dtype adds through slots of its
   carrier, a piece of ADD_SLOT bytes at a time, each sum rounded to it on
   the store, as Prog.Add rounds; the stage's ends of a sub-byte row are
   atomic, so units whose rows share a byte may add at once. */
static void add_row(const nx_cpu_row2 add, const nx_array *a, int w,
                    int64_t n, int64_t d, int64_t sd, int64_t x, int64_t sx) {
  int c = nx_cpu_carrier(a[0].dtype);
  if (c == a[0].dtype) {
    uint8_t *dp = a[0].base + d * w;
    add(n, dp, sd, dp, sd, a[1].base + x * w, sx);
    return;
  }
  _Alignas(64) uint8_t ds[ADD_SLOT], xs[ADD_SLOT];
  int64_t cw = nx_cpu_width(c), most = ADD_SLOT / cw;
  nx_cpu_block b = {.n1 = 1, .n2 = 1};
  b.s0[0] = sd;
  b.s0[1] = sx;
  for (int64_t i = 0; i < n; i += most) {
    b.n0 = n - i < most ? n - i : most;
    b.at[0] = d + i * sd;
    b.at[1] = x + i * sx;
    nx_cpu_stage(&a[0], &b, 0, ds, b.n0 * cw);
    nx_cpu_stage(&a[1], &b, 1, xs, b.n0 * cw);
    add(b.n0, ds, 1, ds, 1, xs, 1);
    nx_cpu_unstage(&a[0], &b, 0, ds, b.n0 * cw, c);
  }
}

/* Adds the box of [r] spans from the operand's position [px] into the
   result's [pd], each span's steps scaled by the strides [sx] and [sd]. */
static void add_box(const nx_cpu_row2 add, const nx_array *a, int w, int r,
                    const span *b, const int64_t *sx, const int64_t *sd,
                    int64_t px, int64_t pd) {
  int64_t extent[NX_MAX_RANK], step[2][NX_MAX_RANK];
  for (int i = 0; i < r; i++) {
    if (b[i].count == 0) return;
    extent[i] = b[i].count;
    step[0][i] = b[i].ds * sd[i];
    step[1][i] = b[i].xs * sx[i];
    pd += b[i].d0 * sd[i];
    px += b[i].x0 * sx[i];
  }
  int n = nx_coalesce_dims(2, r, extent, step);
  int64_t at[NX_MAX_RANK] = {0};
  int64_t rows = 1;
  for (int i = 0; i < n - 1; i++) rows *= extent[i];
  for (int64_t k = 0; k < rows; k++) {
    int64_t d = pd, x = px;
    for (int i = 0; i < n - 1; i++) {
      d += at[i] * step[0][i];
      x += at[i] * step[1][i];
    }
    add_row(add, a, w, extent[n - 1], d, step[0][n - 1], x, step[1][n - 1]);
    for (int i = n - 2; i >= 0 && ++at[i] == extent[i]; i--) at[i] = 0;
  }
}

typedef struct {
  const nx_array *a; /* the result, the operand */
  nx_cpu_row2 add;
  int w, r, leading; /* bytes, rank, leading axes no window takes */
  int64_t taps;
  int64_t slab; /* elements a unit starts first, or 0 */
  const uint8_t *start; /* the bits each result element starts from */
  /* Whether a unit copies its operand slab into [scratch_bytes] of
     scratch, taps first: the slab's copy there from position 0, its
     elements per tap and its steps along the result's axes. */
  int tap_major;
  int64_t scratch_bytes, plane;
  nx_box copy;
  int64_t ss[NX_MAX_RANK];
  span (*boxes)[NX_MAX_RANK]; /* by tap, then axis */
  int64_t *tap_px;            /* by tap, the operand's position */
  int64_t sx[NX_MAX_RANK], sd[NX_MAX_RANK];
} folder;

/* Units: an index of each leading axis's span, in C order. Each adds its
   slab of every tap's box in tap order, so a thread holds its operand's
   slab in cache across the taps. Where the scratch cannot be had, the
   taps add from the operand, strided. */
static void fold_units(int64_t lo, int64_t hi, int worker, void *ctx) {
  (void)worker;
  const folder *f = ctx;
  uint8_t *scratch = f->tap_major ? nx_cpu_take(f->scratch_bytes) : NULL;
  nx_array s[2] = {f->a[0], {.base = scratch}};
  for (int64_t u = lo; u < hi; u++) {
    int64_t v = u, pd = f->a[0].offset, px = 0;
    for (int i = f->leading - 1; i >= 0; i--) {
      const span *b = &f->boxes[0][i];
      int64_t k = v % b->count;
      v /= b->count;
      pd += (b->d0 + k * b->ds) * f->sd[i];
      px += (b->x0 + k * b->xs) * f->sx[i];
    }
    int rest = f->r - f->leading;
    if (f->slab > 0) start_run(&f->a[0], f->start, pd, f->slab);
    if (scratch == NULL) {
      for (int64_t t = 0; t < f->taps; t++)
        add_box(f->add, f->a, f->w, rest, f->boxes[t] + f->leading,
                f->sx + f->leading, f->sd + f->leading, px + f->tap_px[t],
                pd);
      continue;
    }
    nx_box b = f->copy;
    b.first[1] = f->tap_px[0] + px;
    nx_copy_box(scratch, f->a[1].base, &b, f->a[1].bits);
    for (int64_t t = 0; t < f->taps; t++)
      add_box(f->add, s, f->w, rest, f->boxes[t] + f->leading,
              f->ss + f->leading, f->sd + f->leading, t * f->plane, pd);
  }
  nx_cpu_give(scratch);
}

/* Lays out [f]'s scratch: the operand's slab off the leading axes, of
   extents [xs], with the taps of the [nw] windows [win] outermost, then
   the result's axes in C order. Answers 0 where the slab exceeds half the
   L2 or its copy takes more than a box's three axes; the fold then reads
   none of the layout. */
static int slab_copy(folder *f, const nx_array *a, const int64_t *xs,
                     int64_t (*win)[4], int nw) {
  int r = f->r, rx = r + nw, n = 0;
  int64_t extent[NX_MAX_RANK], step[NX_MAX_OPERANDS][NX_MAX_RANK];
  f->plane = 1;
  for (int i = r - 1; i >= f->leading; i--) {
    f->ss[i] = f->plane;
    f->plane *= xs[i];
  }
  int64_t at = f->plane;
  for (int k = nw - 1; k >= 0; k--) {
    extent[k] = win[k][1];
    step[0][k] = at;
    step[1][k] = a[1].dim[rx + r + k];
    at *= win[k][1];
  }
  for (int i = f->leading; i < r; i++) {
    extent[nw + i - f->leading] = xs[i];
    step[0][nw + i - f->leading] = f->ss[i];
    step[1][nw + i - f->leading] = f->sx[i];
  }
  f->scratch_bytes = at * f->w;
  if (f->scratch_bytes > nx_cpu_l2 / 2) return 0;
  n = nx_coalesce_dims(2, nw + r - f->leading, extent, step);
  if (n > 3) return 0;
  nx_box *b = &f->copy;
  for (int i = 0; i < 3; i++) {
    int j = i - (3 - n);
    b->extent[i] = j < 0 ? 1 : extent[j];
    b->step[0][i] = j < 0 ? 0 : step[0][j];
    b->step[1][i] = j < 0 ? 0 : step[1][j];
  }
  b->first[0] = 0;
  return 1;
}

/* Sets +0 where no tap of [f] lands, in the result of [shape] whose
   windows are [win], [nw] of them: along each axis, the runs of indices no
   tap's span holds, each one box. An axis's spans are those of its window's
   taps alone, the taps where every other window's index is 0, or tap 0's
   for an axis no window takes; an axis one span holds whole is skipped. A
   box two axes share is set twice. Answers 1 where the marks' memory cannot
   be had. */
static int unreached_zeros(const folder *f, const int64_t *shape,
                           int64_t (*win)[4], int nw) {
  static const uint8_t zero[16] = {0};
  int r = f->r;
  uint8_t *held = NULL;
  for (int i = 0; i < r; i++) {
    int64_t n = shape[i], count = 1, every = 0;
    /* The taps of the window along [i]: [count] of them, [every] apart. */
    for (int k = 0; k < nw; k++)
      if (win[k][0] == i) {
        count = win[k][1];
        every = 1;
        for (int q = k + 1; q < nw; q++) every *= win[q][1];
      }
    int whole = 0;
    for (int64_t j = 0; j < count && !whole; j++)
      whole = f->boxes[j * every][i].count == n;
    if (whole) continue;
    if (held == NULL) {
      int64_t widest = 1;
      for (int q = 0; q < r; q++)
        if (shape[q] > widest) widest = shape[q];
      held = malloc((size_t)widest);
      if (held == NULL) return 1;
    }
    memset(held, 0, (size_t)n);
    for (int64_t j = 0; j < count; j++) {
      const span *b = &f->boxes[j * every][i];
      for (int64_t k = 0; k < b->count; k++) held[b->d0 + k * b->ds] = 1;
    }
    int64_t extent[NX_MAX_RANK];
    for (int q = 0; q < r; q++) extent[q] = shape[q];
    for (int64_t d = 0; d < n;) {
      if (held[d]) {
        d++;
        continue;
      }
      int64_t e = d;
      while (e < n && !held[e]) e++;
      extent[i] = e - d;
      fill_box(&f->a[0], zero, r, extent, f->sd,
               f->a[0].offset + d * f->sd[i]);
      d = e;
    }
  }
  free(held);
  return 0;
}

/* A fold of no window has one tap, which lands each element of the
   operand's box on one of the result's. Without interior padding, as a
   slice's transpose has none, the fold is the pad of that box with +0,
   -0 + x being x: it runs as one (pad_job), each element written once, at
   the speed of a copy, where its units would each start, add and zero
   one element. Answers 0, doing nothing, for a sub-byte dtype, interior
   padding ([s], each axis's interior + 1), or a result of one element. */
static int pads(const folder *f, const int64_t *s, const int64_t *shape,
                int64_t total, double cost) {
  static const uint8_t zero[16] = {0};
  if (nx_dtype_row_of(f->a[0].dtype).bits < 8) return 0;
  int64_t box[3 * NX_MAX_RANK];
  nx_array a[2] = {f->a[0], f->a[1]};
  for (int i = 0; i < f->r; i++) {
    const span *b = &f->boxes[0][i];
    if (s[i] != 1) return 0;
    box[3 * i] = b->d0;
    box[3 * i + 1] = b->count;
    box[3 * i + 2] = 1;
    a[1].offset += b->x0 * f->sx[i];
  }
  assembly one = {.a = a, .fill = zero, .np = 1, .r = f->r,
                  .shape = shape, .ranges = box, .per = f->w};
  assemble_job(&one, total, cost);
  return 1;
}

value nx_cpu_fold_pad(value vpad, value vd, value vx) {
  CAMLparam3(vpad, vd, vx);
  int dt = nx_array_dtype(vx);
  if (nx_dtype_row_of(dt).kind == NX_KIND_BOOLEAN)
    CAMLreturn(Val_int(NX_DTYPE));
  nx_cpu_row2 add = nx_cpu_rows.op2[NX_OP2_ADD][nx_cpu_carrier(dt)];
  /* The operand's shape: the padded extents, each window's axis by its
     count, then the windows' sizes. */
  load_pad pad;
  int64_t shape[2 * NX_MAX_RANK], xs[2 * NX_MAX_RANK], off, want[NX_MAX_RANK];
  int r = nx_array_layout(vd, shape, &off), rx = nx_array_layout(vx, xs, &off);
  if (pad_of(vpad, &pad) || padded_shape(&pad, r, shape, want))
    CAMLreturn(Val_int(NX_SHAPE));
  int nw = pad.nwindows, ry = r;
  if (rx != r + nw) CAMLreturn(Val_int(NX_SHAPE));
  for (int i = 0; i < r + nw; i++)
    if (xs[i] != want[i]) CAMLreturn(Val_int(NX_SHAPE));
  int64_t lo[NX_MAX_RANK], s[NX_MAX_RANK];
  for (int i = 0; i < r; i++) {
    lo[i] = pad.lo[i];
    s[i] = pad.interior[i] + 1;
  }
  int64_t(*win)[4] = pad.window; /* by window: axis, size, step, dilation */
  nx_operand in[2] = {{vd, dt, 1}, {vx, dt, 0}};
  nx_array a[2];
  int e = nx_read(2, in, a);
  if (e) CAMLreturn(Val_int(e));
  int w = nx_cpu_width(dt);
  int64_t total = 1, taps = 1, positions = 0;
  for (int i = 0; i < r; i++) total *= shape[i];
  for (int k = 0; k < nw; k++) taps *= win[k][1];
  /* An operand with no element adds nothing. */
  int64_t xn = 1;
  for (int i = 0; i < r + nw; i++) xn *= xs[i];
  for (int i = 0; i < r; i++) positions += xs[i];
  /* The zeros, each tap's sum of a result, and each tap's spans. */
  double taps_total = (double)taps * (double)total;
  double adds = moves_cost(dt, taps_total + (double)xn);
  int released = nx_cpu_release(
      (double)total * w + adds + SPAN_COST * (double)taps * (double)positions,
      2, a);
  if (total > 0 && xn == 0) zero_run(&a[0], a[0].offset, total);
  if (total > 0 && xn > 0) {
    folder f = {.a = a, .add = add, .w = w, .r = r, .taps = taps};
    uint8_t start[16];
    int signed_zero = negative_zero(dt, start);
    f.start = start;
    f.boxes = malloc((size_t)taps * sizeof *f.boxes);
    f.tap_px = malloc((size_t)taps * sizeof *f.tap_px);
    if (f.boxes == NULL || f.tap_px == NULL) {
      free(f.boxes);
      free(f.tap_px);
      nx_cpu_reacquire(released);
      nx_done(2, a);
      caml_raise_out_of_memory();
    }
    int windowed[NX_MAX_RANK] = {0};
    for (int k = 0; k < nw; k++) windowed[win[k][0]] = 1;
    for (int i = 0; i < r; i++) {
      f.sx[i] = a[1].dim[rx + i];
      f.sd[i] = a[0].dim[ry + i];
    }
    for (int64_t t = 0; t < taps; t++) {
      /* Tap t's indices along the window axes, in C order. */
      int64_t q = t, j[NX_MAX_RANK];
      f.tap_px[t] = a[1].offset;
      for (int k = nw - 1; k >= 0; k--) {
        j[k] = q % win[k][1];
        q /= win[k][1];
        f.tap_px[t] += j[k] * a[1].dim[rx + r + k];
      }
      span *box = f.boxes[t];
      for (int i = 0; i < r; i++)
        box[i] = span_of(xs[i], 1, 0, 0, lo[i], s[i], shape[i]);
      for (int k = 0; k < nw; k++) {
        int64_t ax = win[k][0];
        box[ax] = span_of(xs[ax], win[k][2], j[k], win[k][3], lo[ax], s[ax],
                          shape[ax]);
      }
    }
    if (nw == 0 && pads(&f, s, shape, total, adds)) {
      free(f.boxes);
      free(f.tap_px);
      nx_cpu_reacquire(released);
      nx_done(2, a);
      CAMLreturn(Val_int(NX_OK));
    }
    /* The leading axes no window takes have one span for every tap: their
       indices cut the work into units of disjoint results, each holding
       whole rows of the last axis, which its adds take at once. */
    int64_t units = 1, slab = 1;
    while (f.leading < r - 1 && !windowed[f.leading])
      units *= f.boxes[0][f.leading++].count;
    for (int i = f.leading; i < r; i++) slab *= shape[i];
    /* Where the units miss some slab, the whole result starts at -0 first,
       on the job's threads: on one thread a 64 MiB result's start took
       2.6 ms more (fudge, 2026-10-27). */
    if (units * slab == total) f.slab = slab;
    else fill_box(&a[0], start, r, shape, f.sd, a[0].offset);
    int64_t bytes = xn * w + taps * total * w;
    f.tap_major = NX_CPU_COPY_STRIDED && nx_cpu_carrier(dt) == dt &&
                  r > f.leading && f.sx[r - 1] != 1 &&
                  slab_copy(&f, a, xs, win, nw);
    nx_cpu_job(units, bytes, adds, fold_units, &f);
    int lost = signed_zero && unreached_zeros(&f, shape, win, nw);
    free(f.boxes);
    free(f.tap_px);
    if (lost) {
      nx_cpu_reacquire(released);
      nx_done(2, a);
      caml_raise_out_of_memory();
    }
  }
  nx_cpu_reacquire(released);
  nx_done(2, a);
  CAMLreturn(Val_int(NX_OK));
}
