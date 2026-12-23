/* The Zstandard encoder's frames (RFC 8878 section 3.1.1): the header,
   the blocks and the XXH64 content checksum, every frame carrying it.

   Both drivers run the same block loop: the whole-buffer encode reads
   the input in place and writes Frame_Content_Size; a stream copies its
   input into a window and never does. A block is cut only from bytes
   both drivers hold alike: a stream holds back up to 128 KiB of input
   until another byte or [last] arrives, so a block is chosen from at
   least 128 KiB, or from the input's end. When the input's end is known
   before the first block, the level's parameters shrink to its size
   (params_of): always in the whole-buffer encode, and in a stream that
   ends within its first block. So the two drivers' bytes agree but for
   the header on an input of at most a block or at least the level's
   window. Between the two, the whole-buffer encode may search smaller
   hash tables, at levels 7 to 12.

   A block is compressed (zstd_enc_match.c, zstd_enc_entropy.c), then
   written as such if that saves a minimum gain, as one repeated byte if
   it is that, or raw.
   A full block may be cut shorter where the data changes, so that each
   part gets its own entropy tables (cut). */

#include "checksum.h"
#include "zstd_enc_int.h"

/* The smallest window (RFC 8878 section 3.1.1.1.2). */
#define MIN_WLOG 10

/* The reference's thresholds: blocks below this are written raw; a
   compressed block this short is checked for a single repeated byte. */
#define MIN_BLOCK 7
#define RLE_MAX 25

/* A cut falls on a multiple of a span, 8 KiB or more, from the block's
   start, so that every block but the last holds 8 KiB at least
   (lz_zstd_bound). [xlg] is tabled below XLG_TAB. */
#define CUT_SPAN 8192
#define CUT_SPANS (LZ_ZSTD_BLOCK_MAX / CUT_SPAN)
#define XLG_TAB 4097

/* How each strategy cuts: spans of [CUT_SPAN << shift] bytes,
   counts of one byte in [step], read eight neighbouring bytes at a time,
   and a cut kept when the counts say it saves [gain] bytes, plus [noise]
   half-bits a byte value present: the gain that the sampling alone
   shows between two parts of the same statistics. The fast strategies
   sample least and cut only where it pays most, for each block costs a
   few microseconds of tables; the lazy ones sample more and cut more.
   A step of 8 or more keeps the counts within 16 bits. */
struct cut_rule {
  unsigned shift, step, gain, noise;
};

static const struct cut_rule cut_rules[] = {
    [ZE_FAST] = {1, 512, 2400, 2}, [ZE_DFAST] = {0, 128, 1200, 2},
    [ZE_GREEDY] = {0, 8, 1200, 4}, [ZE_LAZY] = {0, 8, 1200, 4},
    [ZE_LAZY2] = {0, 8, 300, 4},
};

/* The index a block may not end past, so that positions keep below 2^31:
   the finders start again at the block, with empty tables. A frame loses
   the matches into one window, 4 MiB at most, every 2 GiB. */
#define INDEX_LIMIT (2u << 30)

/* The reference's level table (clevels.h): window, short hash, hash and
   search logs, hashed length, step and strategy, for inputs above 128 KiB
   or of unknown size, of at most 128 KiB and of at most 16 KiB. Its
   binary-tree strategies, at levels 9 to 12 for small inputs, are lazy2
   here. A strategy reads its own columns: only ZE_DFAST the short hash's
   log, only those from ZE_GREEDY on the search log, and only ZE_FAST the
   step. The others hold the reference's values, to be read against it. */
static const struct ze_params levels[3][12] = {
    {{19, 13, 14, 1, 7, 0, ZE_FAST},
     {20, 15, 16, 1, 6, 0, ZE_FAST},
     {21, 16, 17, 1, 5, 0, ZE_DFAST},
     {21, 18, 18, 1, 5, 0, ZE_DFAST},
     {21, 18, 19, 3, 5, 2, ZE_GREEDY},
     {21, 18, 19, 3, 5, 4, ZE_LAZY},
     {21, 19, 20, 4, 5, 8, ZE_LAZY},
     {21, 19, 20, 4, 5, 16, ZE_LAZY2},
     {22, 20, 21, 4, 5, 16, ZE_LAZY2},
     {22, 21, 22, 5, 5, 16, ZE_LAZY2},
     {22, 21, 22, 6, 5, 16, ZE_LAZY2},
     {22, 22, 23, 6, 5, 32, ZE_LAZY2}},
    {{17, 12, 13, 1, 6, 0, ZE_FAST},
     {17, 13, 15, 1, 5, 0, ZE_FAST},
     {17, 15, 16, 2, 5, 0, ZE_DFAST},
     {17, 17, 17, 2, 4, 0, ZE_DFAST},
     {17, 16, 17, 3, 4, 2, ZE_GREEDY},
     {17, 16, 17, 3, 4, 4, ZE_LAZY},
     {17, 16, 17, 3, 4, 8, ZE_LAZY2},
     {17, 16, 17, 4, 4, 8, ZE_LAZY2},
     {17, 16, 17, 5, 4, 8, ZE_LAZY2},
     {17, 16, 17, 6, 4, 8, ZE_LAZY2},
     {17, 17, 17, 5, 4, 8, ZE_LAZY2},
     {17, 18, 17, 7, 4, 12, ZE_LAZY2}},
    {{14, 14, 15, 1, 5, 0, ZE_FAST},
     {14, 14, 15, 1, 4, 0, ZE_FAST},
     {14, 14, 15, 2, 4, 0, ZE_DFAST},
     {14, 14, 14, 4, 4, 2, ZE_GREEDY},
     {14, 14, 14, 3, 4, 4, ZE_LAZY},
     {14, 14, 14, 4, 4, 8, ZE_LAZY2},
     {14, 14, 14, 6, 4, 8, ZE_LAZY2},
     {14, 14, 14, 8, 4, 8, ZE_LAZY2},
     {14, 15, 14, 5, 4, 8, ZE_LAZY2},
     {14, 15, 14, 9, 4, 8, ZE_LAZY2},
     {14, 15, 14, 3, 4, 12, ZE_LAZY2},
     {14, 15, 14, 4, 4, 24, ZE_LAZY2}},
};

struct ze_work {
  /* The frame, while [open]: its parameters, [fixed] once its first block
     is cut, the hash of its input, the bytes its blocks saved, the repeat
     offsets, the current entropy tables and the index no block
     ends past. */
  bool open;
  bool fixed;
  struct ze_params p;
  int64_t saved;
  uint32_t rep[2];
  int cur;
  uint32_t limit;
  struct lz_xxh64 xxh;
  struct ze_match ms;

  /* The tables, the sequence buffers and a block's scratch output. */
  uint8_t *mem;
  size_t mem_cap;
  struct ze_seqs ss;
  uint8_t *out;

  /* Streaming: the window, with [next] the first byte not yet in a block
     and [hi] the end of the input taken. */
  uint8_t *buf;
  size_t cap;
  size_t next, hi;

  struct ze_entropy ent[2];
  struct ze_fse dflt[3];

  /* cut's scratch: the sampled byte counts of spans [0, k) in [cum k],
     and [xlg]'s table once [xlg_ready]. */
  uint16_t cum[CUT_SPANS + 1][256];
  bool xlg_ready;
  uint32_t xlg[XLG_TAB];
};

/* Parameters */

/* [params_of p level sized n] is the level's parameters. For a frame
   known to hold [n] bytes they are the reference's row for [n], the first
   row above a block, shrunk as the reference shrinks a known size: with
   [s] the log of the smallest power of two, 64 or more, that holds [n],
   the window log falls to [s], the hash log to [s + 1] and the chain log
   to [s]; the window log then rises to the format's least. An input of at
   least the row's window keeps the row's logs, so its frame finds the
   matches of a frame of unknown size. Above a block only the whole-buffer
   encode knows [n], and there 1 MiB at level 12 takes 10 MiB of tables
   where a stream takes 40. The hash log is then 7 at least, two rows of
   the most slots. */
static void params_of(struct ze_params *p, int level, bool sized, uint64_t n) {
  int row = !sized || n > LZ_ZSTD_BLOCK_MAX ? 0 : n <= 16 * 1024 ? 2 : 1;
  *p = levels[row][level - 1];
  if (sized) {
    unsigned s = p->wlog;
    if (n < ((uint64_t)1 << p->wlog))
      s = n < 64 ? 6 : lz_high_bit((uint32_t)(n - 1)) + 1;
    if (p->wlog > s) p->wlog = (uint8_t)s;
    if (p->hlog > p->wlog + 1) p->hlog = (uint8_t)(p->wlog + 1);
    if (p->clog > p->wlog) p->clog = p->wlog;
    if (p->wlog < MIN_WLOG) p->wlog = MIN_WLOG;
  }
}

/* Memory */

static size_t align64(size_t n) { return (n + 63) & ~(size_t)63; }

size_t lz_zstd_enc_held(const struct lz_zstd_enc *st) {
  const struct ze_work *w = st->w;
  if (!w) return 0;
  return sizeof *w + w->cap + w->mem_cap;
}

/* [fix w level sized n] sets the parameters of a frame, of [n] bytes when
   [sized], and starts its entropy and repeat state. One allocation holds
   its tables, not emptied, then the sequences, the literals and the
   scratch output of a block, each at a multiple of 64 bytes. A sequence
   covers 3 bytes at least. */
static bool fix(struct ze_work *w, int level, bool sized, uint64_t n) {
  params_of(&w->p, level, sized, n);
  size_t bmax = sized && n < LZ_ZSTD_BLOCK_MAX ? (size_t)n : LZ_ZSTD_BLOCK_MAX;
  size_t tables = align64(ze_match_bytes(&w->p));
  size_t seqs = align64((bmax / 3 + 1) * sizeof(struct ze_seq));
  size_t lits = align64(bmax + ZE_SLACK);
  size_t need = 63 + tables + seqs + lits + bmax + 3 + ZE_SLACK;
  if (w->mem_cap < need) {
    lz_free(w->mem);
    w->mem = lz_alloc(need);
    w->mem_cap = w->mem ? need : 0;
    if (!w->mem) return false;
  }

  uint8_t *t = (uint8_t *)align64((size_t)w->mem);
  size_t h = (size_t)4 << w->p.hlog;
  struct ze_match *ms = &w->ms;
  ms->p = w->p;
  ms->t1 = (uint32_t *)(void *)t;
  ms->t2 = w->p.strat == ZE_DFAST ? (uint32_t *)(void *)(t + h) : NULL;
  ms->tags = w->p.strat >= ZE_GREEDY ? t + h : NULL;
  w->ss.seq = (struct ze_seq *)(void *)(t + tables);
  w->ss.lit = t + tables + seqs;
  w->out = t + tables + seqs + lits;

  /* Section 3.1.1.5: a frame starts with repeat offsets 1, 4 and 8, of
     which the finders read the first two, and no table to repeat. */
  w->rep[0] = 1;
  w->rep[1] = 4;
  w->cur = 0;
  w->ent[0].huf.repeat = false;
  for (int k = 0; k < 3; k++) w->ent[0].fse[k].repeat = false;
  w->saved = 0;
  w->fixed = true;
  return true;
}

/* Output */

struct sink {
  uint8_t *p, *end;
  bool full;
};

static void put(struct sink *o, const void *s, size_t n) {
  if (o->full || (size_t)(o->end - o->p) < n) {
    o->full = true;
    return;
  }
  memcpy(o->p, s, n);
  o->p += n;
}

/* A block's header (section 3.1.1.2). */
static uint32_t block_header(bool last, unsigned type, size_t size) {
  return (uint32_t)last | (type << 1) | ((uint32_t)size << 3);
}

static void put_block_header(struct sink *o, bool last, unsigned type,
                             size_t size) {
  uint8_t h[3];
  ze_wr24(h, block_header(last, type, size));
  put(o, h, 3);
}

/* [put_header o p sized n] writes the frame header: Single_Segment when
   a known size fits the window, the Window_Descriptor otherwise, and the
   Frame_Content_Size when the size is known (section 3.1.1.1). */
static void put_header(struct sink *o, const struct ze_params *p, bool sized,
                       uint64_t n) {
  uint8_t h[14];
  size_t k = 4;
  lz_store_le32(h, FRAME_MAGIC);
  uint8_t wd = (uint8_t)((p->wlog - MIN_WLOG) << 3);
  if (!sized) {
    h[k++] = 0x04;
    h[k++] = wd;
    put(o, h, k);
    return;
  }
  unsigned code = (n >= 256) + (n >= 65536 + 256) + (n >= 0xFFFFFFFFu);
  bool single = ((uint64_t)1 << p->wlog) >= n;
  h[k++] = (uint8_t)((code << 6) | ((unsigned)single << 5) | 0x04);
  if (!single) h[k++] = wd;
  switch (code) {
  case 0:
    h[k++] = (uint8_t)n;
    break;
  case 1:
    lz_store_le16(h + k, (uint16_t)(n - 256));
    k += 2;
    break;
  case 2:
    lz_store_le32(h + k, (uint32_t)n);
    k += 4;
    break;
  default:
    lz_store_le64(h + k, n);
    k += 8;
    break;
  }
  put(o, h, k);
}

/* Block cuts */

/* [xlg x] is 256 x log2 x, 0 for 0: the bits, in 1/256, that [x] symbols
   of a part of [x] symbols would take if each were alone. */
static uint64_t xlg(uint32_t x) { return x ? (uint64_t)x * ze_lg256(x) : 0; }

/* [xlg_of w x] is [xlg x], from the table when [x] is in it. */
static uint64_t xlg_of(const struct ze_work *w, uint32_t x) {
  return x < XLG_TAB ? w->xlg[x] : xlg(x);
}

/* [present w end sym] sets [sym] to the byte values that spans [0, end)
   hold, and is their number. */
static unsigned present(const struct ze_work *w, unsigned end,
                        uint8_t sym[256]) {
  unsigned ns = 0;
  for (unsigned v = 0; v < 256; v++)
    if (w->cum[end][v]) sym[ns++] = (uint8_t)v;
  return ns;
}

/* [cost w a b m sym ns] is the bits, in 1/256, that the entropy of spans
   [a, b) gives their counts, [m] a span: n log2 n for their number less
   x log2 x for each value's, the values being among the [ns] of [sym]. */
static int64_t cost(const struct ze_work *w, unsigned a, unsigned b,
                    uint32_t m, const uint8_t *sym, unsigned ns) {
  const uint16_t *lo = w->cum[a], *hi = w->cum[b];
  uint64_t f = 0;
  for (unsigned i = 0; i < ns; i++)
    f += xlg_of(w, (uint32_t)(hi[sym[i]] - lo[sym[i]]));
  return (int64_t)xlg_of(w, (b - a) * m) - (int64_t)f;
}

/* [split w end m pre gain kinds] is the span, from 1 to [end - 1], at
   which a cut of spans [0, end) saves the most, by the counts' entropy,
   with [*gain] what it saves in 1/256 bits; 0 if no cut saves anything.
   [pre c] is the [cost] of spans [0, c), and [*kinds] is set to the number
   of byte values present. */
static unsigned split(const struct ze_work *w, unsigned end, uint32_t m,
                      const int64_t *pre, int64_t *gain, unsigned *kinds) {
  uint8_t sym[256];
  unsigned ns = *kinds = present(w, end, sym);

  int64_t best = 0;
  unsigned at = 0;
  for (unsigned c = 1; c < end; c++) {
    int64_t g = pre[end] - pre[c] - cost(w, c, end, m, sym, ns);
    if (g > best) {
      best = g;
      at = c;
    }
  }
  *gain = best;
  return at;
}

/* [cut w src left] is the next block's size, from 1 to
   [LZ_ZSTD_BLOCK_MAX], given the [left] bytes known at [src], which are
   the input's last when they are fewer than [LZ_ZSTD_BLOCK_MAX]. A block
   has one set of entropy tables, which code bytes of two kinds worse than
   a set for each, so the block ends where the counts of its bytes change
   enough to pay for another block, by the strategy's [cut_rules]. Until
   the frame's blocks have saved 3 bytes, a header's cost, a block is
   whole. The size depends only on [LZ_ZSTD_BLOCK_MAX] bytes at [src],
   those past the block's end included, or on [left] when it is less, and
   on [w->saved] and [w->p]: a stream that holds as many bytes cuts as a
   whole-buffer encode does. */
static size_t cut(struct ze_work *w, const uint8_t *src, size_t left) {
  if (left < LZ_ZSTD_BLOCK_MAX) return left;
  if (w->saved < 3) return LZ_ZSTD_BLOCK_MAX;
  if (!w->xlg_ready) {
    for (uint32_t x = 0; x < XLG_TAB; x++) w->xlg[x] = (uint32_t)xlg(x);
    w->xlg_ready = true;
  }

  const struct cut_rule *r = &cut_rules[w->p.strat];
  size_t span = (size_t)CUT_SPAN << r->shift;
  unsigned spans = CUT_SPANS >> r->shift;
  memset(w->cum[0], 0, sizeof w->cum[0]);
  for (unsigned k = 0; k < spans; k++) {
    const uint8_t *p = src + k * span;
    uint16_t *h = w->cum[k + 1];
    memcpy(h, w->cum[k], sizeof w->cum[k]);
    for (size_t i = 0; i < span; i += 8 * r->step) {
      uint64_t x = lz_load_le64(p + i);
      for (unsigned b = 0; b < 64; b += 8) h[(x >> b) & 0xff]++;
    }
  }

  uint32_t m = (uint32_t)(span / r->step);
  uint8_t sym[256];
  unsigned ns = present(w, spans, sym);
  int64_t pre[CUT_SPANS + 1];
  for (unsigned c = 1; c <= spans; c++) pre[c] = cost(w, 0, c, m, sym, ns);

  /* The block ends at the first change: the best cut of the window, then
     the best of what precedes it, while a cut pays. What follows is
     weighed again in the next block's window. */
  unsigned end = spans;
  for (;;) {
    int64_t g;
    unsigned kinds;
    unsigned c = split(w, end, m, pre, &g, &kinds);
    uint64_t need = (uint64_t)r->gain * 2048 +
                    (uint64_t)r->step * r->noise * kinds * 128;
    if (!c || (uint64_t)g * r->step < need) break;
    end = c;
  }
  return end * span;
}

/* Blocks */

/* [block w src n last o] writes one block of the [n] bytes at [src]. */
static void block(struct ze_work *w, const uint8_t *src, size_t n, bool last,
                  struct sink *o) {
  struct ze_match *ms = &w->ms;
  if ((size_t)(src - ms->base) + n > w->limit) ze_match_start(ms, src);

  size_t written = 0;
  if (n >= MIN_BLOCK) {
    struct ze_seqs *ss = &w->ss;
    ss->n = 0;
    ss->nlit = 0;
    uint32_t rep[2] = {w->rep[0], w->rep[1]};
    size_t tail = ze_match_block(ms, ss, rep, src, n);
    memcpy(ss->lit + ss->nlit, src + n - tail, tail);
    ss->nlit += tail;

    bool direct = (size_t)(o->end - o->p) >= n + 3 + ZE_SLACK && !o->full;
    uint8_t *body = direct ? o->p + 3 : w->out + 3;
    struct ze_entropy *prev = &w->ent[w->cur], *next = &w->ent[w->cur ^ 1];
    size_t c = ze_body(body, n, ss, prev, next, w->dflt, w->p.strat);
    if (c && c < n - ((n >> 6) + 2)) {
      if (c < RLE_MAX && ze_all_equal(src, n)) {
        put_block_header(o, last, BLOCK_RLE, n);
        put(o, src, 1);
        written = 4;
      } else {
        ze_wr24(body - 3, block_header(last, BLOCK_COMPRESSED, c));
        if (direct)
          o->p += c + 3;
        else
          put(o, body - 3, c + 3);
        written = c + 3;
        w->cur ^= 1;
        w->rep[0] = rep[0];
        w->rep[1] = rep[1];
      }
    }
  }
  if (!written) {
    put_block_header(o, last, BLOCK_RAW, n);
    put(o, src, n);
    written = n + 3;
  }
  w->saved += (int64_t)n - (int64_t)written;
}

/* Frames */

static struct ze_work *work(struct lz_zstd_enc *st) {
  if (st->w) return st->w;
  struct ze_work *w = lz_alloc(sizeof *w);
  if (!w) return NULL;
  memset(w, 0, sizeof *w);
  w->limit = st->limit;
  ze_defaults_build(w->dflt);
  st->w = w;
  return w;
}

static void begin(struct ze_work *w) {
  w->open = true;
  w->fixed = false;
  w->next = w->hi = 0;
  lz_xxh64_init(&w->xxh, 0);
}

static void put_checksum(struct sink *o, struct ze_work *w) {
  uint8_t c[4];
  lz_store_le32(c, (uint32_t)lz_xxh64_digest(&w->xxh));
  put(o, c, 4);
}

static enum lz_status nomem(struct lz_error *err) {
  return lz_fail(err, LZ_NOMEM, 0, NULL);
}

/* The whole-buffer encode: the input in place, its size in the header. */
static enum lz_status whole(struct lz_zstd_enc *st, struct ze_work *w,
                            struct lz_io *io, struct lz_error *err) {
  const uint8_t *src = io->src;
  size_t n = io->src_len;
  struct sink o = {io->dst, io->dst + io->dst_cap, false};

  lz_did(io->work, n);
  begin(w);
  if (!fix(w, st->level, true, n)) return nomem(err);
  put_header(&o, &w->p, true, n);
  ze_match_start(&w->ms, src);

  /* Each block is hashed as it is compressed, while it is in cache. */
  if (n == 0) put_block_header(&o, true, BLOCK_RAW, 0);
  for (size_t at = 0; at < n && !o.full;) {
    size_t b = cut(w, src + at, n - at);
    block(w, src + at, b, at + b == n, &o);
    lz_xxh64_update(&w->xxh, src + at, b);
    at += b;
  }
  put_checksum(&o, w);
  io->consumed = n;
  if (o.full) return LZ_NEED_OUTPUT;
  io->produced = (size_t)(o.p - io->dst);
  return LZ_DONE;
}

/* [hold w s n work] appends [n] input bytes to the window, first moving
   the window down when they do not fit: it keeps the bytes a match may
   still reach, the window before the next block, and [ms.base] moves with
   them. The move, of the window and the input in no block, over 4 MiB at
   levels 9 to 12, is reported to [work]. */
static bool hold(struct ze_work *w, const uint8_t *s, size_t n,
                 struct lz_work *work) {
  size_t wsize = w->fixed ? (size_t)1 << w->p.wlog : 0;
  size_t need = 2 * wsize + 2 * LZ_ZSTD_BLOCK_MAX;
  if (w->cap < need) {
    uint8_t *b = lz_alloc(need);
    if (!b) return false;
    if (w->buf) memcpy(b, w->buf, w->hi);
    lz_free(w->buf);
    w->buf = b;
    w->cap = need;
  }
  if (w->hi + n > w->cap) {
    size_t keep = w->next > wsize ? w->next - wsize : 0;
    lz_did(work, w->hi - keep);
    memmove(w->buf, w->buf + keep, w->hi - keep);
    w->ms.base -= keep;
    w->next -= keep;
    w->hi -= keep;
  }
  memcpy(w->buf + w->hi, s, n);
  w->hi += n;
  return true;
}

/* A step: take the input, write the blocks it completes, and with
   [last] the rest and the frame's end. */
static enum lz_status step(struct lz_zstd_enc *st, struct ze_work *w,
                           struct lz_io *io, bool last, struct lz_error *err) {
  if (!w->open) begin(w);
  size_t n = io->src_len < LZ_ZSTD_ENC_QUOTA ? io->src_len : LZ_ZSTD_ENC_QUOTA;
  bool fin = last && n == io->src_len;
  struct sink o = {io->dst, io->dst + io->dst_cap, false};

  if (!hold(w, io->src, n, io->work)) return nomem(err);
  lz_xxh64_update(&w->xxh, io->src, n);
  io->consumed = n;

  /* The input in no block, reported before the blocks this step writes
     and the tables they may set up: under [fin] they take all of it,
     otherwise all but at most a block. */
  size_t left = w->hi - w->next;
  if (fin || left > LZ_ZSTD_BLOCK_MAX) lz_did(io->work, left);
  for (;;) {
    left = w->hi - w->next;
    if (!fin && left <= LZ_ZSTD_BLOCK_MAX) break;
    if (!w->fixed) {
      /* All the input so far is in no block; it is the frame's when it is
         at most a block, which only [fin] cuts. */
      if (!fix(w, st->level, left <= LZ_ZSTD_BLOCK_MAX, left))
        return nomem(err);
      if (!hold(w, io->src, 0, io->work)) return nomem(err);
      ze_match_start(&w->ms, w->buf);
      put_header(&o, &w->p, false, 0);
    }
    if (left == 0) {
      put_block_header(&o, true, BLOCK_RAW, 0);
      break;
    }
    const uint8_t *src = w->buf + w->next;
    /* Only under [fin] can a block take all of it. */
    size_t b = cut(w, src, left);
    block(w, src, b, b == left, &o);
    w->next += b;
    if (b == left) break;
  }
  if (fin) {
    put_checksum(&o, w);
    w->open = false;
  }
  io->produced = (size_t)(o.p - io->dst);
  return fin ? LZ_DONE : LZ_NEED_INPUT;
}

/* Entries */

void lz_zstd_enc_init(struct lz_zstd_enc *st, int level, bool stream) {
  st->level = level;
  st->stream = stream;
  st->w = NULL;
  st->limit = INDEX_LIMIT;
}

void lz_zstd_enc_free(struct lz_zstd_enc *st) {
  struct ze_work *w = st->w;
  if (!w) return;
  lz_free(w->mem);
  lz_free(w->buf);
  lz_free(w);
  st->w = NULL;
}

enum lz_status lz_zstd_encode(struct lz_zstd_enc *st, struct lz_io *io,
                              bool last, struct lz_error *err) {
  struct ze_work *w = work(st);
  if (!w) return nomem(err);
  return st->stream ? step(st, w, io, last, err) : whole(st, w, io, err);
}

/* Each block costs at most 3 bytes over its input, and blocks are cut at
   8 KiB or more but for the last; the header takes at most 14 bytes and
   the checksum 4. */
size_t lz_zstd_bound(size_t n) { return n + 3 * (n / CUT_SPAN + 1) + 14 + 4; }
