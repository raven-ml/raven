/* The sequences section (RFC 8878 section 3.1.1.3.2) and the execution of
   its sequences (section 3.1.1.4).

   Each sequence is decoded from the three FSE states and executed at
   once. The fast path copies literals and matches in 16-byte steps that
   may write up to LZ_ZSTD_SLACK bytes past their end and read as far past
   the literals, so it runs while those bytes stay in the buffers, the
   output within the block's maximum and, when the literals are the
   destination's last bytes within the block's reach, before the literals
   not yet read; a match closer than 16 bytes is first spread to a period
   of at least 8. Everything else, a match into the window's earlier
   segment, the end of the buffer and every error, takes the exact path.

   An error in a sequence is at the byte holding its first bit, the first
   of the state bits that select its codes, found by reading the bitstream
   again from its end. */

#include "zstd_dec.h"

#include "copy.h"
#include "cpu.h"

static const char header_past[] = "Sequences_Section_Header past the block";
static const char after_none[] = "bytes after Number_of_Sequences 0";
static const char reserved[] = "reserved Symbol_Compression_Modes bits";
static const char no_table[] = "Repeat_Mode with no previous table";
static const char rle_past[] = "RLE_Mode symbol past the block";
static const char rle_big[] = "RLE_Mode symbol above the maximum";
static const char stream_zero[] = "sequences bitstream ends in a 0 byte";
static const char stream_inexact[] = "sequences bitstream not read exactly";
static const char zero_offset[] = "offset of 0";
static const char far_offset[] = "offset above Window_Size";
static const char early_offset[] = "offset before the frame's start";
static const char lit_past[] = "Literals_Length past the literals";
static const char too_large[] = "block output above Block_Maximum_Size";

/* Codes */

/* Section 3.1.1.3.2.1.1, Tables 16 and 17: the baseline of each literals
   length and match length code. An offset code c reads c extra bits; from
   c = 2 its baseline is the offset itself, 2^c - 3 (Offset_Value - 3), and
   codes 0 and 1 select repeat offsets. */
static const uint32_t ll_base[LL_MAX + 1] = {
    0,  1,  2,  3,  4,  5,  6,  7,   8,   9,   10,   11,
    12, 13, 14, 15, 16, 18, 20, 22,  24,  28,  32,   40,
    48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};

static const uint32_t ml_base[ML_MAX + 1] = {
    3,  4,  5,  6,  7,  8,  9,  10,  11,  12,   13,   14,   15,   16,
    17, 18, 19, 20, 21, 22, 23, 24,  25,  26,   27,   28,   29,   30,
    31, 32, 33, 34, 35, 37, 39, 41,  43,  47,   51,   59,   67,   83,
    99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};

static const uint32_t of_base[OF_MAX + 1] = {
    0,         1,         1,          5,          13,        29,
    61,        125,       253,        509,        1021,      2045,
    4093,      8189,      16381,      32765,      65533,     131069,
    262141,    524285,    1048573,    2097149,    4194301,   8388605,
    16777213,  33554429,  67108861,   134217725,  268435453, 536870909,
    1073741821, 2147483645};

static const uint8_t of_extra[OF_MAX + 1] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

/* A field's codes: the largest, its table's largest accuracy log, what
   each code decodes as, and the predefined distribution. */
struct field {
  unsigned max, log_max;
  const uint32_t *base;
  const uint8_t *extra;
  const int16_t *dflt;
  unsigned dflt_max, dflt_log;
};

/* The fields, in the order the block describes their tables. */
enum { LL, OF, ML };

static const struct field fields[3] = {
    [LL] = {LL_MAX, LL_LOG, ll_base, ll_extra, ll_default, LL_MAX,
            LL_DEFAULT_LOG},
    [OF] = {OF_MAX, OF_LOG, of_base, of_extra, of_default, OF_DEFAULT_MAX,
            OF_DEFAULT_LOG},
    [ML] = {ML_MAX, ML_LOG, ml_base, ml_extra, ml_default, ML_MAX,
            ML_DEFAULT_LOG}};

/* Tables */

/* [table t c mode s n f] sets [t] to the table of [mode] (Table 15) for
   the codes [c], reading its description from [s]. It is the description's
   size, or -1 with [f] set. Repeat_Mode keeps the table in place. */
static long table(struct lz_zstd_table *t, const struct field *c,
                  unsigned mode, const uint8_t *s, size_t n,
                  struct lz_zstd_fail *f) {
  switch (mode) {
  case SEQ_BASIC:
    if (!t->built)
      lz_fse_build(t->dflt, c->dflt, c->dflt_max, c->dflt_log, c->base,
                   c->extra);
    t->built = true;
    t->cells = t->dflt;
    t->log = c->dflt_log;
    return 0;
  case SEQ_RLE:
    if (n == 0) return lz_zstd_malformed(f, s, rle_past);
    if (s[0] > c->max) return lz_zstd_malformed(f, s, rle_big);
    t->own[0].next = 0;
    t->own[0].bits = 0;
    t->own[0].extra = c->extra[s[0]];
    t->own[0].base = c->base[s[0]];
    t->cells = t->own;
    t->log = 0;
    return 1;
  case SEQ_FSE: {
    int16_t norm[256];
    unsigned max = c->max;
    long k = lz_fse_ncount(norm, &max, &t->log, c->log_max, s, n, f);
    if (k < 0) return -1;
    lz_fse_build(t->own, norm, max, t->log, c->base, c->extra);
    t->cells = t->own;
    return k;
  }
  default:
    return 0;
  }
}

/* Copies */

/* [wild d s n] copies [n] bytes in 16-byte steps, [s] at least 16 bytes
   from [d], writing up to 32 bytes past [d + n]: one step up to 16 bytes,
   two up to 32, then two a round. */
LZ_INLINE void wild(uint8_t *d, const uint8_t *s, size_t n) {
  lz_copy16(d, s);
  if (LZ_LIKELY(n <= 16)) return;
  lz_copy16(d + 16, s + 16);
  for (size_t i = 32; i < n; i += 32) {
    lz_copy16(d + i, s + i);
    lz_copy16(d + i + 16, s + i + 16);
  }
}

/* [match op off n] copies [n] bytes from [off] bytes back, writing up to
   32 bytes past [op + n]. Below 16 bytes the copy overlaps itself: the
   first 8 bytes are written so that the source can then stay a multiple
   of [off] of at least 8 bytes behind. Those of 4 to 7 come from the
   smallest multiple of [off] of at least 4 back. */
LZ_INLINE void match(uint8_t *op, size_t off, size_t n) {
  static const uint8_t back4[8] = {0, 4, 4, 6, 4, 5, 6, 7};
  const uint8_t *m = op - off;
  if (LZ_LIKELY(off >= 16)) {
    wild(op, m, n);
    return;
  }
  uint8_t *e = op + n;
  if (off < 8) {
    op[0] = m[0];
    op[1] = m[1];
    op[2] = m[2];
    op[3] = m[3];
    memcpy(op + 4, op + 4 - back4[off], 4);
    m = op + 8 - lz_period8[off];
    op += 8;
    if (op >= e) return;
  }
  do {
    lz_copy8(op, m);
    op += 8;
    m += 8;
  } while (op < e);
}

/* Execution */

/* The block being executed: its start, the hard end of its output (the
   buffer's or the block limit's, whichever is first), the end of the
   output wide copies may reach, the literals' end, the byte an excess of
   them is reported at, and whether they are tight (zstd_dec.h). Pointers
   to the block's output and literals in place of these copies make clang's
   build up to 3 % slower on text. */
struct run {
  uint8_t *ostart;
  uint8_t *hard;
  uint8_t *fast;
  const uint8_t *lit_end;
  const uint8_t *lit_at;
  bool tight;
  const struct lz_zstd_out *o;
};

/* [wide r op lit ll ml] is whether a sequence of [ll] literals at [lit]
   and a match of [ml] may be copied wide at [op]. With tight literals,
   the first copy reads no further than their end, and the match's writes
   stop before those not yet read. [run_body] writes the same test
   out: calling this there makes clang's build up to 3 % slower on text. */
LZ_INLINE bool wide(const struct run *r, const uint8_t *op, const uint8_t *lit,
                    size_t ll, size_t ml) {
  size_t slack = r->tight ? LZ_ZSTD_SLACK : 0;
  return ll + slack <= (size_t)(r->lit_end - lit) &&
         (ptrdiff_t)(ll + ml) <= r->fast - op &&
         !(r->tight && (ptrdiff_t)(ml + LZ_ZSTD_SLACK) > lit - op);
}

/* [overflow r op k f] reports [k] bytes at [op] that pass the hard end:
   past the block limit the block is malformed, at the literals' size, else
   the destination is too short. */
static long overflow(const struct run *r, uint8_t *op, size_t k,
                     struct lz_zstd_fail *f) {
  size_t total = (size_t)(op - r->ostart) + k;
  return total > r->o->block_max ? lz_zstd_malformed(f, r->lit_at, too_large)
                                 : lz_zstd_too_long(f);
}

static uint8_t *refuse(struct lz_zstd_fail *f, const char *msg) {
  lz_zstd_malformed(f, NULL, msg);
  return NULL;
}

/* The exact path of one sequence. It is the new output position, or NULL
   with [f] set but for its byte. */
LZ_NOINLINE uint8_t *slow(const struct run *r, uint8_t *op,
                          const uint8_t **lit, size_t ll, size_t ml,
                          size_t off, struct lz_zstd_fail *f) {
  const struct lz_zstd_out *o = r->o;
  size_t hist = (size_t)(op - o->base) + ll;
  if (ll > (size_t)(r->lit_end - *lit)) return refuse(f, lit_past);
  /* A sequence read whole that breaks the format is malformed before its
     output is too long: no larger destination makes it valid. */
  if (off == 0) return refuse(f, zero_offset);
  if (off > o->window) return refuse(f, far_offset);
  if (off > hist + o->ext) return refuse(f, early_offset);
  if (ll + ml > (size_t)(r->hard - op)) {
    overflow(r, op, ll + ml, f);
    return NULL;
  }

  /* A sequence with the fast path's room reached here for a match into
     the earlier segment: its source lies at least LZ_ZSTD_SLACK bytes
     ahead of the output (the ring wraps past the window and the slack),
     so wide copies read it before overwriting anything. */
  bool room = wide(r, op, *lit, ll, ml);
  if (room)
    wild(op, *lit, ll);
  else
    memmove(op, *lit, ll);
  *lit += ll;
  op += ll;
  if (off > hist) {
    size_t back = off - hist;
    size_t k = back < ml ? back : ml;
    if (room)
      wild(op, o->ext_end - back, k);
    else
      memmove(op, o->ext_end - back, k);
    op += k;
    ml -= k;
    if (ml == 0) return op;
  }
  if (room)
    match(op, off, ml);
  else
    lz_repeat(op, op - off, ml);
  return op + ml;
}

/* [seq_byte st s len i] is the byte of the bitstream [s] that holds
   sequence [i]'s first bit: the bitstream is read again as
   run_body reads it, up to the states that select the sequence's codes:
   for the first sequence, the bits after the end mark. */
LZ_NOINLINE const uint8_t *seq_byte(const struct lz_zstd_dec *st,
                                    const uint8_t *s, size_t len, size_t i) {
  struct lz_bits b;
  if (!lz_bits_init(&b, s, len)) return s + len - 1;
  if (i == 0) return s + lz_bits_byte(&b);
  size_t ls = lz_bits_read(&b, st->tables[LL].log);
  size_t os = lz_bits_read(&b, st->tables[OF].log);
  size_t ms = lz_bits_read(&b, st->tables[ML].log);
  for (size_t k = 1;; k++) {
    const struct lz_zstd_cell *L = &st->tables[LL].cells[ls],
                              *M = &st->tables[ML].cells[ms],
                              *O = &st->tables[OF].cells[os];
    lz_bits_reload(&b);
    lz_bits_read(&b, O->extra);
    lz_bits_reload(&b);
    lz_bits_read(&b, M->extra);
    lz_bits_read(&b, L->extra);
    lz_bits_reload(&b);
    if (k == i) return s + lz_bits_byte(&b);
    ls = L->next + lz_bits_read(&b, L->bits);
    ms = M->next + lz_bits_read(&b, M->bits);
    os = O->next + lz_bits_read(&b, O->bits);
  }
}

/* Section 3.1.1.3.2.1.2 and 3.1.1.5: [count] sequences from the bitstream
   [s] of [len] bytes. [tight] is the literals' (zstd_dec.h): without it
   the loop skips the checks that keep the wide copies off them. One loop
   that tests it is up to 7 % slower with clang and 2 % with gcc. */
LZ_INLINE long run_body(struct lz_zstd_dec *st, const struct run *r,
                        size_t count, const uint8_t *s, size_t len,
                        const uint8_t *lit,
                        struct lz_zstd_fail *f, const bool tight) {
  struct lz_bits b;
  if (!lz_bits_init(&b, s, len))
    return lz_zstd_malformed(f, len > 0 ? s + len - 1 : s, stream_zero);

  const struct lz_zstd_cell *llt = st->tables[LL].cells,
                            *oft = st->tables[OF].cells,
                            *mlt = st->tables[ML].cells;
  size_t lls = lz_bits_read(&b, st->tables[LL].log);
  size_t ofs = lz_bits_read(&b, st->tables[OF].log);
  size_t mls = lz_bits_read(&b, st->tables[ML].log);
  lz_bits_reload(&b);
  uint64_t rep0 = st->rep[0], rep1 = st->rep[1], rep2 = st->rep[2];
  const struct lz_zstd_out *o = r->o;
  uint8_t *const base = o->base;
  const uint8_t *const lit_end = r->lit_end;
  const size_t slack = tight ? LZ_ZSTD_SLACK : 0;
  uint8_t *const fast = r->fast;
  const uint64_t window = o->window;
  uint8_t *op = o->op;

  for (size_t n = count; n > 0; n--) {
    const struct lz_zstd_cell L = llt[lls], M = mlt[mls], O = oft[ofs];
    size_t ll = L.base, ml = M.base;
    uint64_t off;
    if (O.extra > 1) {
      off = O.base + lz_bits_read(&b, O.extra);
      rep2 = rep1;
      rep1 = rep0;
      rep0 = off;
    } else {
      /* A literals length of 0 shifts the repeat offsets by one. */
      unsigned i = O.base + (ll == 0) + (unsigned)lz_bits_read(&b, O.extra);
      if (i == 0) {
        off = rep0;
      } else if (i == 1) {
        off = rep1;
        rep1 = rep0;
        rep0 = off;
      } else {
        off = i == 2 ? rep2 : rep0 - 1;
        rep2 = rep1;
        rep1 = rep0;
        rep0 = off;
      }
    }
    if (M.extra) ml += lz_bits_read(&b, M.extra);
    /* What is left of a reload's 56 bits must hold the next states'. */
    if (O.extra + M.extra + L.extra > 56 - (LL_LOG + ML_LOG + OF_LOG))
      lz_bits_reload(&b);
    if (L.extra) ll += lz_bits_read(&b, L.extra);
    if (n > 1) {
      lls = L.next + lz_bits_read(&b, L.bits);
      mls = M.next + lz_bits_read(&b, M.bits);
      ofs = O.next + lz_bits_read(&b, O.bits);
      lz_bits_reload(&b);
    }

    uint8_t *olit = op + ll;
    if (LZ_UNLIKELY(ll + slack > (size_t)(lit_end - lit) ||
                    (ptrdiff_t)(ll + ml) > fast - op ||
                    off > (uint64_t)(olit - base) || off > window || off == 0 ||
                    (tight && (ptrdiff_t)(ml + LZ_ZSTD_SLACK) > lit - op))) {
      op = slow(r, op, &lit, ll, ml, (size_t)off, f);
      if (op != NULL) continue;
      if (f->kind == LZ_MALFORMED) f->at = seq_byte(st, s, len, count - n);
      return -1;
    }
    wild(op, lit, ll);
    lit += ll;
    match(olit, (size_t)off, ml);
    op = olit + ml;
  }

  if (!lz_bits_done(&b)) return lz_zstd_malformed(f, s, stream_inexact);
  st->rep[0] = rep0;
  st->rep[1] = rep1;
  st->rep[2] = rep2;

  size_t rest = (size_t)(lit_end - lit);
  if (rest > (size_t)(r->hard - op)) return overflow(r, op, rest, f);
  memmove(op, lit, rest);
  return (long)(op + rest - r->ostart);
}

static long run_base(struct lz_zstd_dec *st, const struct run *r, size_t n,
                     const uint8_t *s, size_t len, const uint8_t *lit,
                     struct lz_zstd_fail *f) {
  if (r->tight) return run_body(st, r, n, s, len, lit, f, true);
  return run_body(st, r, n, s, len, lit, f, false);
}

#if LZ_BMI2
LZ_TARGET_BMI2 static long run_bmi2(struct lz_zstd_dec *st, const struct run *r,
                                    size_t n, const uint8_t *s, size_t len,
                                    const uint8_t *lit,
                                    struct lz_zstd_fail *f) {
  if (r->tight) return run_body(st, r, n, s, len, lit, f, true);
  return run_body(st, r, n, s, len, lit, f, false);
}
#endif

static long run_seqs(struct lz_zstd_dec *st, const struct run *r, size_t n,
                     const uint8_t *s, size_t len, const uint8_t *lit,
                     struct lz_zstd_fail *f) {
#if LZ_BMI2
  if (lz_cpu_has(LZ_CPU_BMI2)) return run_bmi2(st, r, n, s, len, lit, f);
#endif
  return run_base(st, r, n, s, len, lit, f);
}

/* Section 3.1.1.3.2.1: the header, the three tables, the bitstream. A
   header cut by the block's end is at the section's first byte. */
long lz_zstd_sequences(struct lz_zstd_dec *st, const uint8_t *s, size_t n,
                       const struct lz_zstd_lits *l,
                       const struct lz_zstd_out *o, struct lz_zstd_fail *f) {
  struct run r;
  size_t room = (size_t)(o->end - o->op);
  size_t hard = room < o->block_max ? room : o->block_max;
  r.ostart = o->op;
  r.hard = o->op + hard;
  r.fast = o->op + lz_zstd_reach(o);
  r.lit_end = l->p + l->len;
  r.lit_at = l->at;
  r.o = o;
  r.tight = l->tight;

  if (n == 0) return lz_zstd_malformed(f, s, header_past);
  size_t count = s[0], h = 1;
  if (count >= 128) {
    h = count == 255 ? 3 : 2;
    if (n < h) return lz_zstd_malformed(f, s, header_past);
    count = count == 255 ? lz_load_le16(s + 1) + LONG_NBSEQ
                         : ((count - 128) << 8) + s[1];
  }

  if (count == 0) {
    if (h != n) return lz_zstd_malformed(f, s + h, after_none);
    if (l->len > hard) return lz_zstd_too_long(f);
    memmove(o->op, l->p, l->len);
    return (long)l->len;
  }

  if (h >= n) return lz_zstd_malformed(f, s, header_past);
  const uint8_t *modes_at = s + h;
  unsigned modes = s[h++];
  if ((modes & 3) != 0) return lz_zstd_malformed(f, modes_at, reserved);
  for (int i = 0; i < 3; i++) {
    unsigned mode = modes >> (6 - 2 * i) & 3;
    if (mode == SEQ_REPEAT && st->tables[i].cells == NULL)
      return lz_zstd_malformed(f, modes_at, no_table);
    long k = table(&st->tables[i], &fields[i], mode, s + h, n - h, f);
    if (k < 0) return -1;
    h += (size_t)k;
  }

  return run_seqs(st, &r, count, s + h, n - h, l->p, f);
}
