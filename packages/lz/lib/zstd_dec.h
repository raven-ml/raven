/* What the units of the Zstandard decoder share: little-endian loads, the
   backward bit reader of RFC 8878's entropy-coded streams, the output a
   block is written to, and the entries of each unit.

     zstd_decode.c    frames, blocks, the window, the stream's stages
     zstd_dec_lit.c   the literals section: Huffman tables and streams
     zstd_dec_fse.c   FSE table descriptions and decoding tables
     zstd_dec_seq.c   the sequences section: decoding and execution

   An entry reports an error at the first byte of what is wrong: a field's
   first byte, a section's or a table description's first byte when it runs
   past the block, a bitstream's first byte when it is not read exactly to
   its start, the byte holding a sequence's first bit when the sequence
   breaks a rule. An element that has no byte in the block is reported at
   the block's end, which zstd_decode.c moves to the block's last byte. */

#ifndef LZ_ZSTD_DEC_H
#define LZ_ZSTD_DEC_H

#include <string.h>

#include "byteorder.h"
#include "zstd.h"
#include "zstd_format.h"

/* The bytes a wide copy may write past the end of what it copies. */
#define LZ_ZSTD_SLACK 32

/* [lz_le p n] is the [n] bytes at [p], at most 8, little-endian. */
static inline uint64_t lz_le(const uint8_t *p, size_t n) {
  if (n == 8) return lz_load_le64(p);
  uint64_t v = 0;
  for (size_t i = 0; i < n; i++) v |= (uint64_t)p[i] << (8 * i);
  return v;
}

/* Backward bit reader

   RFC 8878 section 4.1 and 4.2.2: a stream is written forward and read
   from its last byte to its first; the highest set bit of the last byte
   marks where the data begins. [c] holds the 8 bytes at [p]; [used] counts
   its bits already read, from the top. Reading never moves [p] below
   [start] nor loads past the stream's end: a stream shorter than 8 bytes
   sits in [c] whole, its missing high bytes counted as read. A read past
   the stream's start returns bits of no meaning and leaves [used] above
   64; the stream was read exactly when [p == start] and [used == 64]. */

struct lz_bits {
  uint64_t c;
  unsigned used;
  const uint8_t *p;
  const uint8_t *start;
};

/* [lz_bits_init b s n] starts reading the [n] bytes at [s]. It is false
   when the stream is empty or its last byte holds no end mark. */
static inline bool lz_bits_init(struct lz_bits *b, const uint8_t *s,
                                size_t n) {
  if (n == 0) return false;
  uint8_t last = s[n - 1];
  if (last == 0) return false;
  size_t k = n < 8 ? n : 8;
  b->start = s;
  b->p = s + n - k;
  b->c = lz_le(b->p, k);
  b->used = 8 * (unsigned)(8 - k) + 8 - lz_high_bit(last);
  return true;
}

/* [lz_bits_read b n] reads [n] bits, 0 to 56 of them, as a number whose
   first bit read is the highest. */
LZ_INLINE uint64_t lz_bits_read(struct lz_bits *b, unsigned n) {
  uint64_t v = (b->c >> ((64 - b->used - n) & 63)) & ((1ull << n) - 1);
  b->used += n;
  return v;
}

/* [lz_bits_reload b] moves the window down so that it holds at least 56
   unread bits, or all that are left. No more than 56 may be read before
   the next: bits read past [c] short of the stream's start have no meaning
   either, and the next reload hides that they were. */
LZ_INLINE void lz_bits_reload(struct lz_bits *b) {
  if (b->p == b->start) return;
  size_t n = b->used >> 3;
  size_t room = (size_t)(b->p - b->start);
  if (LZ_UNLIKELY(n > room)) n = room;
  b->p -= n;
  b->used -= 8 * (unsigned)n;
  b->c = lz_load_le64(b->p);
}

static inline bool lz_bits_done(const struct lz_bits *b) {
  return b->p == b->start && b->used == 64;
}

/* [lz_bits_byte b] is the offset from [b->start] of the byte holding the
   next bit to read, or 0 once the stream is read to its start. */
static inline size_t lz_bits_byte(const struct lz_bits *b) {
  int64_t left = 8 * (int64_t)(b->p - b->start) + 64 - (int64_t)b->used;
  return left > 0 ? (size_t)(left - 1) >> 3 : 0;
}

/* Output

   A block is written at [op]. The frame's output in the current segment
   starts at [base]; with a streaming window that has wrapped, the [ext]
   bytes before [ext_end] precede [base] in the frame. No write passes
   [end], the end of the buffer, and a block's output never passes
   [op + block_max]. */

struct lz_zstd_out {
  uint8_t *base;
  uint8_t *op;
  uint8_t *end;
  const uint8_t *ext_end;
  size_t ext;
  uint64_t window;
  size_t block_max;
};

/* Errors */

/* Why a block fails, an error kind of lz.h: malformed, with the byte of the
   block it is reported at and its message, or too long for the
   destination. */
struct lz_zstd_fail {
  int kind;
  const uint8_t *at;
  const char *msg;
};

/* Both set [f] and are -1, what every unit returns for an error. */
static inline int lz_zstd_malformed(struct lz_zstd_fail *f, const uint8_t *at,
                                    const char *msg) {
  f->kind = LZ_MALFORMED;
  f->at = at;
  f->msg = msg;
  return -1;
}

static inline int lz_zstd_too_long(struct lz_zstd_fail *f) {
  f->kind = LZ_TOO_LONG;
  f->at = NULL;
  f->msg = NULL;
  return -1;
}

/* FSE (zstd_dec_fse.c) */

/* [lz_fse_ncount norm max log log_max s n f] reads the table description
   at [s], of at most [n] bytes, into [norm]: the normalised count of each
   symbol up to [*max], which it lowers to the last present symbol, and
   its accuracy log, at most [log_max]. It is the description's size, or
   -1 with [f] set: at the field that breaks a rule, or at [s] when the
   description runs past the [n] bytes. */
long lz_fse_ncount(int16_t norm[256], unsigned *max, unsigned *log,
                   unsigned log_max, const uint8_t *s, size_t n,
                   struct lz_zstd_fail *f);

/* [lz_fse_build t norm max log base extra] fills the [1 << log] cells of
   [t] from a valid description. Symbol [s] decodes as [base[s]] and
   [extra[s]] extra bits; with [base] NULL, as [s] itself and no extra
   bits. */
void lz_fse_build(struct lz_zstd_cell *t, const int16_t *norm, unsigned max,
                  unsigned log, const uint32_t *base, const uint8_t *extra);

/* Literals (zstd_dec_lit.c) */

/* A block's literals: [len] bytes at [p], in the block, a stream's buffer
   or the destination. They are [tight] near the destination's end: fewer
   than LZ_ZSTD_SLACK bytes follow them, and the block's output may run
   into those not yet read. Otherwise that slack follows them and no copy
   of the block writes on them. [at] is the byte of the block that holds
   their Regenerated_Size. */
struct lz_zstd_lits {
  const uint8_t *at;
  const uint8_t *p;
  size_t len;
  bool tight;
};

/* [lz_zstd_reach o] is how far past [o->op] a sequence copied wide may
   end: LZ_ZSTD_SLACK short of the buffer's end, since its copies write
   that far past it, and within the block's maximum. */
static inline size_t lz_zstd_reach(const struct lz_zstd_out *o) {
  size_t room = (size_t)(o->end - o->op);
  size_t fast = room > LZ_ZSTD_SLACK ? room - LZ_ZSTD_SLACK : 0;
  return fast < o->block_max ? fast : o->block_max;
}

/* [lz_zstd_literals st s n o l f] decodes the literals section at the
   start of the [n] bytes of block content [s] into [l]: in place, in a
   stream's buffer, or in [o]'s destination. It is the section's size, or
   -1 with [f] set. */
long lz_zstd_literals(struct lz_zstd_dec *st, const uint8_t *s, size_t n,
                      const struct lz_zstd_out *o, struct lz_zstd_lits *l,
                      struct lz_zstd_fail *f);

/* Sequences (zstd_dec_seq.c) */

/* [lz_zstd_sequences st s n l o f] decodes the sequences section [s], the
   last [n] bytes of the block, and executes it with the literals [l] into
   [o]. It is the block's output size, or -1 with [f] set. */
long lz_zstd_sequences(struct lz_zstd_dec *st, const uint8_t *s, size_t n,
                       const struct lz_zstd_lits *l,
                       const struct lz_zstd_out *o, struct lz_zstd_fail *f);

#endif
