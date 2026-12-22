/* LZ4 blocks and frames, whole-buffer only.

   The formats are lz4's "LZ4 Block Format Description" and "LZ4 Frame
   Format Description" 1.6.4 (doc/ of https://github.com/lz4/lz4). Their
   constants are the specifications', named below.

   A block is a run of sequences, each a token, literals and a match:

     token      literal length   literals   offset   match length
     LLLL MMMM  (LLLL = 15:      ...        2 bytes  (MMMM = 15:
                 255* then <255)            LE       255* then <255)

   The last sequence holds literals only. A match copies [MMMM + 4] bytes
   from [offset] bytes back, and may overlap the bytes it writes.

   A frame is a header, blocks each prefixed by their size (the high bit
   marks a stored block), an end mark of four zero bytes, and an optional
   XXH32 of the content:

     magic  FLG BD [content size] [dict id] HC  (size block [xxh32])*  0  [xxh32]

   Blocks of a frame are linked (a match reaches up to 64 KiB back into
   earlier blocks of the same frame) or independent.

   An error is at the first byte of what is wrong. A sequence is two
   codes: its literals, which begin at the token, and its match, which
   begins at the offset field. A code that passes the output's limit, or
   that the block's end cuts, is at its first byte, as are a bad offset
   and last literals breaking the end-of-block rules; the last literals
   missing after a match, at the block's end. A block outside a frame has
   no size to end it: where it may not end, it is Truncated at the
   input's end. A frame's field is at its first byte: the block size, a
   checksum, the content size, the dictionary ID; a byte that begins no
   frame is at that byte. */

#include "lz4.h"

#include <string.h>

#include "byteorder.h"
#include "checksum.h"

/* The block format's constants. */
#define MIN_MATCH 4      /* a match token's length 0 means 4 bytes */
#define LAST_LITERALS 5  /* a block ends with at least 5 literals */
#define MATCH_MARGIN 12  /* the last match starts 12 bytes before the end */

/* The frame format's constants. */
#define FRAME_MAGIC 0x184D2204u
#define SKIP_MAGIC 0x184D2A50u /* to 0x184D2A5F */
#define SKIP_MASK 0xFFFFFFF0u
#define LEGACY_MAGIC 0x184C2102u
#define FLG_VERSION 0x40u /* bits 7-6 are 01 */
#define FLG_INDEPENDENT 0x20u
#define FLG_BLOCK_CHECKSUM 0x10u
#define FLG_CONTENT_SIZE 0x08u
#define FLG_CONTENT_CHECKSUM 0x04u
#define FLG_RESERVED 0x02u
#define FLG_DICT_ID 0x01u
#define BD_RESERVED 0x8Fu
#define STORED 0x80000000u /* a block size's flag for a stored block */

/* Bytes */

static inline uint32_t le16(const uint8_t *p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8;
}

static inline uint32_t le32(const uint8_t *p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
         (uint32_t)p[3] << 24;
}

static inline uint64_t le64(const uint8_t *p) {
  return (uint64_t)le32(p) | (uint64_t)le32(p + 4) << 32;
}

static inline void put32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
  p[3] = (uint8_t)(v >> 24);
}

static inline void put64(uint8_t *p, uint64_t v) {
  put32(p, (uint32_t)v);
  put32(p + 4, (uint32_t)(v >> 32));
}

static inline void copy8(uint8_t *d, const uint8_t *s) { memcpy(d, s, 8); }
static inline void copy16(uint8_t *d, const uint8_t *s) { memcpy(d, s, 16); }

/* Block decoding */

/* The fast loop decodes whole sequences while each buffer has this many
   bytes left, so that literals of up to 14 bytes are copied as 16 and a
   match as 8- or 16-byte stores past its end. A sequence that does not
   fit in the slack is left to the exact loop. */
#define IN_SLACK 32
#define OUT_SLACK 32

/* How a block's decoding ended: every sequence decoded; the input ended
   inside the block, or where the end-of-block rules let none end; a code
   asked for output past [oend] and not past the format's end, or past it
   too; or a code is not the format. */
enum outcome { DECODED, ENDS_EARLY, OVERFLOWS, PASSES_LIMIT, MALFORMED };

/* A block to decode: [src, src + len) into [op, oend), matches reaching
   back to [lo] at the furthest. The output the format allows ends [past]
   bytes after [oend]: a code asking for output past that end breaks the
   format whatever the destination's room. It is a count, since the end
   may lie past the destination, where no pointer may point. [ends] says
   that the block is known to end at [src + len], so that no byte after
   it mends its last literals. On return [op] is the end of the output; on
   failure [at] is the offset in [src] of what failed, and [msg] says how,
   but for output past an end. */
struct block {
  const uint8_t *src;
  size_t len;
  bool ends;
  uint8_t *lo;
  uint8_t *op;
  uint8_t *oend;
  size_t past;
  size_t at;
  const char *msg;
  struct told *told;
};

/* The call's work (lz.h), and the input taken and output written when it
   was last reported. */
struct told {
  struct lz_work *work;
  const uint8_t *in;
  uint8_t *out;
};

/* [tell t ip op] reports the work up to [ip] and [op]. */
static void tell(struct told *t, const uint8_t *ip, uint8_t *op) {
  lz_did(t->work, (size_t)(ip - t->in) + (size_t)(op - t->out));
  t->in = ip;
  t->out = op;
}

/* [tell_ahead t ip op n] reports the work up to [ip] and [op] before a
   copy whose work is [n] bytes, and releases first if the copy would
   reach the threshold (lz.h). */
static void tell_ahead(struct told *t, const uint8_t *ip, uint8_t *op,
                       size_t n) {
  tell(t, ip, op);
  lz_ahead(t->work, n);
}

/* For an offset under 8, the smallest multiple of it that is 8 or more:
   once 8 bytes of the match are written, copying 8 bytes from that far
   back continues the pattern. */
static const uint8_t period8[8] = {0, 8, 8, 9, 8, 10, 12, 14};

/* For an offset under 8, a 1 in every byte whose index is a multiple of
   it. */
static const uint64_t spread[8] = {
    0,
    0x0101010101010101ull,
    0x0001000100010001ull,
    0x0001000001000001ull,
    0x0000000100000001ull,
    0x0000010000000001ull,
    0x0001000000000001ull,
    0x0100000000000001ull,
};

/* Copies the match of [len] bytes at [off] back, writing up to 31 bytes
   past its end. Each store's bytes are read only once written: a load
   that overlaps a store still in flight stalls. */
static inline void wide_match(uint8_t *op, size_t off, size_t len) {
  const uint8_t *m = op - off;
  if (off >= 16) {
    copy16(op, m);
    for (size_t i = 16; i < len; i += 16) copy16(op + i, m + i);
  } else if (off >= 8) {
    for (size_t i = 0; i < len; i += 8) copy8(op + i, m + i);
  } else {
    /* The first 8 bytes: the pattern's [off] bytes, repeated by a
       multiplication whose factor has a 1 every [off] bytes. */
    uint64_t pattern = le64(m) & (((uint64_t)1 << (8 * off)) - 1);
    put64(op, pattern * spread[off]);
    size_t step = period8[off];
    for (size_t i = 8; i < len; i += 8) copy8(op + i, op + i - step);
  }
}

/* Writes [d, end) by copying from [m] on, where [m, d) holds whole
   periods of the match. Each copy is of the bytes from [m] to [d], which
   end where it begins, so copies never overlap, read only bytes written
   before them, and each doubles the bytes written. */
static inline void repeat(const uint8_t *m, uint8_t *d, uint8_t *const end) {
  while (d < end) {
    size_t n = (size_t)(d - m) < (size_t)(end - d) ? (size_t)(d - m)
                                                   : (size_t)(end - d);
    memcpy(d, m, n);
    d += n;
  }
}

/* A match of LONG_MATCH or more is copied by doubling ([repeat]) once its
   first SEED bytes are written. In an overlapping match, [wide_match]
   reads each load from the store just before it, or across two of them
   when [off] is neither 8 nor a multiple of 16, which stalls every load:
   0.5 ns a byte at offset 3, where doubling copies at memcpy's speed,
   0.04. Under LONG_MATCH, doubling's calls to memcpy cost more than they
   save at offsets 1, 2 and 4. For 8 and the multiples of 16, whose loads
   only wait on the store before, doubling gains from LONG_ALIGNED.
   Measured decoding on an Intel Core Ultra 5 235. */
#define LONG_MATCH 320
#define LONG_ALIGNED 1024
#define SEED 32

/* Copies the match of [len] bytes, LONG_MATCH or more, at [off] back,
   writing past its end as [wide_match] does. */
LZ_NOINLINE void long_match(uint8_t *op, size_t off, size_t len) {
  bool aligned = off % 16 == 0 || off == 8;
  if (aligned && len < LONG_ALIGNED) {
    wide_match(op, off, len);
    return;
  }
  uint8_t *d = op;
  if (off < SEED) {
    wide_match(op, off, SEED);
    d += SEED / off * off;
  }
  repeat(op - off, d, op + len);
}

static enum outcome fail(struct block *b, enum outcome o, const uint8_t *at,
                         const char *msg) {
  b->at = (size_t)(at - b->src);
  b->msg = msg;
  return o;
}

/* Where decoding stands: the next sequence's token, the output's end so
   far, and the length of the last match, 0 before the first. */
struct cursor {
  const uint8_t *ip;
  uint8_t *op;
  uint64_t last_match;
};

/* Decodes whole sequences while both buffers have their slack, and stops
   before the first sequence that may not fit: the exact loop decodes it.
   It also stops once the output reaches [span], before [oend], so that
   its work is reported (lz.h); a sequence may run past [span], and
   reports before a copy of LZ_WORK_SPAN or more. Kept out of line, so
   that the exact loop's calls do not take its registers. */
LZ_NOINLINE enum outcome fast_sequences(struct block *b, struct cursor *c,
                                        uint8_t *span) {
  const uint8_t *ip = c->ip;
  const uint8_t *const iend = b->src + b->len;
  uint8_t *op = c->op;
  uint8_t *const oend = b->oend;
  uint8_t *const lo = b->lo;
  uint64_t last_match = c->last_match;
  unsigned s;

  while (iend - ip >= IN_SLACK && span - op >= OUT_SLACK) {
    const uint8_t *const seq = ip;
    uint8_t *const out = op;
    unsigned token = *ip++;
    uint64_t lit = token >> 4;
    if (lit == 15) {
      /* A length past the room leaves the rest of its bytes unread: the
         exact loop refuses it. */
      do {
        if (ip == iend) goto exact;
        s = *ip++;
        lit += s;
      } while (s == 255 && lit <= (uint64_t)(oend - op));
      if ((uint64_t)(iend - ip) < lit + IN_SLACK ||
          (uint64_t)(oend - op) < lit + OUT_SLACK)
        goto exact;
      if (lit >= LZ_WORK_SPAN) tell_ahead(b->told, ip, op, 2 * lit);
      for (uint64_t i = 0; i < lit; i += 16) copy16(op + i, ip + i);
    } else {
      copy16(op, ip);
    }
    op += lit;
    ip += lit;

    const uint8_t *const at_offset = ip;
    size_t off = le16(ip);
    ip += 2;
    if (off == 0) return fail(b, MALFORMED, at_offset, "invalid zero offset");
    if (off > (size_t)(op - lo))
      return fail(b, MALFORMED, at_offset, "invalid offset too far back");
    uint64_t len = token & 15;
    if (len == 15) {
      do {
        if (ip == iend) goto exact;
        s = *ip++;
        len += s;
      } while (s == 255 && len + MIN_MATCH <= (uint64_t)(oend - op));
    }
    len += MIN_MATCH;
    if ((uint64_t)(oend - op) < len + 16) goto exact;
    if (len >= LZ_WORK_SPAN) tell_ahead(b->told, ip, op, len);
    if (len >= LONG_MATCH)
      long_match(op, off, len);
    else
      wide_match(op, off, len);
    op += len;
    last_match = len;
    continue;

  exact:
    /* Undo the sequence: the exact loop decodes it again. */
    ip = seq;
    op = out;
    break;
  }

  c->ip = ip;
  c->op = op;
  c->last_match = last_match;
  return DECODED;
}

/* What a block that ends early breaks. */
static const char bad_end[] = "invalid end of block";
static const char cut_sequence[] = "block ends inside a sequence";

/* Whether last literals of [lit] bytes break the end-of-block rules after
   a match of [last_match] bytes, 0 for none: at least 5 literals end a
   block, and its last match starts at least 12 bytes before its end. */
static inline bool breaks_end(uint64_t lit, uint64_t last_match) {
  return last_match != 0 &&
         (lit < LAST_LITERALS || lit + last_match < MATCH_MARGIN);
}

/* Adds to the length [*n] the bytes from [*ip] that continue it: 255s,
   then one below. A length only grows with its bytes, so one that passes
   [most], the most the format allows, is left there, which bounds the
   scan of a hostile one. False when the input ends first. */
static bool read_length(const uint8_t **ip, const uint8_t *iend, uint64_t *n,
                        uint64_t most) {
  unsigned s;
  do {
    if (*ip == iend) return false;
    s = *(*ip)++;
    *n += s;
  } while (s == 255 && *n <= most);
  return true;
}

/* The code at [at] asks for [n] bytes, more than the [room]. */
static enum outcome too_much(struct block *b, const uint8_t *at, uint64_t n,
                             uint64_t room) {
  return fail(b, n > room + b->past ? PASSES_LIMIT : OVERFLOWS, at, NULL);
}

static enum outcome block_decode(struct block *b) {
  /* The fast loop in spans of LZ_WORK_SPAN of output, each reported. A
     span it leaves short has a sequence for the exact loop. */
  struct cursor c = {b->src, b->op, 0};
  for (;;) {
    uint8_t *span = (size_t)(b->oend - c.op) > LZ_WORK_SPAN + OUT_SLACK
                        ? c.op + LZ_WORK_SPAN + OUT_SLACK
                        : b->oend;
    if (fast_sequences(b, &c, span) == MALFORMED) return MALFORMED;
    if (span == b->oend || span - c.op >= OUT_SLACK) break;
    tell(b->told, c.ip, c.op);
  }

  /* The exact loop: one sequence, every bound checked. A length that
     passes the room does so however many of its bytes, or of its
     literals, follow, so the room is checked before the input. Only what
     the block's end breaks comes first, where the block is known to end
     there: it breaks the format whatever the room. */
  const uint8_t *ip = c.ip;
  const uint8_t *const iend = b->src + b->len;
  uint8_t *op = c.op;
  uint8_t *const oend = b->oend;
  uint64_t last_match = c.last_match;
  for (;;) {
    const uint8_t *const seq = ip;
    if (ip == iend) return fail(b, ENDS_EARLY, seq, bad_end);
    unsigned token = *ip++;
    uint64_t room = (uint64_t)(oend - op);
    uint64_t lit = token >> 4;
    bool whole = lit < 15 || read_length(&ip, iend, &lit, room + b->past);
    uint64_t left = (uint64_t)(iend - ip);
    const char *broken = !whole || lit > left ? cut_sequence
                         : lit == left && breaks_end(lit, last_match)
                             ? bad_end
                             : NULL;
    if (lit > room && !(b->ends && broken)) return too_much(b, seq, lit, room);
    if (broken) return fail(b, ENDS_EARLY, seq, broken);
    if (lit >= LZ_WORK_SPAN) tell_ahead(b->told, ip, op, 2 * lit);
    memcpy(op, ip, lit);
    op += lit;
    ip += lit;

    if (ip == iend) {
      b->op = op;
      return DECODED;
    }

    /* The offset before the match length: a bad offset is final whatever
       follows. */
    const uint8_t *const at_offset = ip;
    if (iend - ip < 2) return fail(b, ENDS_EARLY, at_offset, cut_sequence);
    size_t off = le16(ip);
    ip += 2;
    if (off == 0) return fail(b, MALFORMED, at_offset, "invalid zero offset");
    if (off > (size_t)(op - b->lo))
      return fail(b, MALFORMED, at_offset, "invalid offset too far back");
    room = (uint64_t)(oend - op);
    uint64_t len = (token & 15) + MIN_MATCH;
    whole = (token & 15) < 15 || read_length(&ip, iend, &len, room + b->past);
    if (len > room && !(b->ends && !whole))
      return too_much(b, at_offset, len, room);
    if (!whole) return fail(b, ENDS_EARLY, at_offset, cut_sequence);
    if (len >= LZ_WORK_SPAN) tell_ahead(b->told, ip, op, len);
    /* A match longer than its offset repeats its first [off] bytes. */
    repeat(op - off, op, op + len);
    op += len;
    last_match = len;
  }
}

enum lz_status lz_lz4_block_decode(struct lz_io *io, struct lz_error *err) {
  struct told t = {io->work, io->src, io->dst};
  struct block b = {.src = io->src,
                    .len = io->src_len,
                    .lo = io->dst,
                    .op = io->dst,
                    .oend = io->dst + io->dst_cap,
                    .past = 0,
                    .told = &t};
  switch (block_decode(&b)) {
  case DECODED:
    io->consumed = io->src_len;
    io->produced = (size_t)(b.op - io->dst);
    return LZ_DONE;
  case ENDS_EARLY:
    /* The input is the block, and more of it may follow. */
    return lz_truncated(err, io);
  case OVERFLOWS:
  case PASSES_LIMIT:
    /* A block alone sets no limit but the destination's. */
    return lz_too_long(err, b.at);
  case MALFORMED:
    break;
  }
  return lz_malformed(err, b.at, b.msg);
}

/* Block encoding */

/* Matches are found through a hash table of the last position seen with
   each 5-byte prefix's hash: 2^13 entries of 16 bits. Hashing a fifth byte
   spreads the positions of short repeats, such as words, over more
   entries. An entry holds a position modulo 2^16, and the candidate is
   the position that many bytes back, under 64 KiB: a stale entry names
   some earlier position, which the comparison of 4 bytes then rejects or
   accepts as a true match. The table thus serves inputs of any size. */
#define HASH_LOG 13

/* The search steps one byte at a time, then a byte more for each 2^6
   positions without a match, so that incompressible input is crossed
   quickly. */
#define SKIP_LOG 6

/* An input shorter than this is literals only: a block's first match
   follows at least one literal and starts 12 bytes before its end. */
#define MIN_INPUT (MATCH_MARGIN + 1)

/* The 5 bytes at [p], shifted to the top of a 64-bit word and multiplied
   by lz4's prime for 5 bytes: the product's top bits mix all 5. */
static inline uint32_t hash(const uint8_t *p) {
  return (uint32_t)(((le64(p) << 24) * 889523592379ull) >>
                    (64 - HASH_LOG));
}

/* The index of the first byte that differs in two little-endian 8-byte
   words, given their XOR, which is not 0. */
static inline size_t first_difference(uint64_t x) {
  return (size_t)(__builtin_ctzll(x) >> 3);
}

/* The number of bytes from [p] and [q] that agree, up to [limit]. The
   first 8 are compared apart: most matches end within them. */
static inline size_t agree(const uint8_t *p, const uint8_t *q,
                           const uint8_t *limit) {
  const uint8_t *const start = p;
  uint64_t a, b;
  if (limit - p >= 8) {
    a = lz_load_le64(p);
    b = lz_load_le64(q);
    if (a != b) return first_difference(a ^ b);
    p += 8;
    q += 8;
  }
  while (limit - p >= 8) {
    a = lz_load_le64(p);
    b = lz_load_le64(q);
    if (a != b) return (size_t)(p - start) + first_difference(a ^ b);
    p += 8;
    q += 8;
  }
  while (p < limit && *p == *q) {
    p++;
    q++;
  }
  return (size_t)(p - start);
}

/* The bytes a length of [n] takes after its token's 15. */
static inline size_t length_bytes(size_t n) {
  return n < 15 ? 0 : (n - 15) / 255 + 1;
}

static inline uint8_t *put_length(uint8_t *op, size_t n) {
  if (n < 15) return op;
  size_t full = (n - 15) / 255;
  memset(op, 255, full);
  op[full] = (uint8_t)(n - 15 - 255 * full);
  return op + full + 1;
}

/* A sequence's token, offset and match length take fewer bytes than its
   match covers, so a block of n bytes is at most its literals with a token
   and length bytes for each run: n + n / 255 + 2. The bound is lz4's,
   which leaves a margin. */
size_t lz_lz4_block_bound(size_t n) { return n + n / 255 + 16; }

/* Writes [n] literals from [p], each followed in the input by at least 5
   more bytes: up to 16 are copied as 8 or 16, which stays inside the
   input, and inside the output when [room] says it holds 16 bytes. */
static inline uint8_t *put_literals(uint8_t *op, const uint8_t *p, size_t n,
                                    bool room) {
  if (room && n <= 8)
    copy8(op, p);
  else if (room && n <= 16)
    copy16(op, p);
  else
    memcpy(op, p, n);
  return op + n;
}

#define TABLE_BYTES (sizeof(uint16_t) << HASH_LOG)

/* Writes the block of [src, src + n) to [dst, dst + cap) and returns its
   length, or 0 if it does not fit. A block is never empty. [table] has
   TABLE_BYTES, and may be NULL when [n] is under MIN_INPUT. */
static size_t block_encode(const uint8_t *const src, size_t n,
                           uint8_t *const dst, size_t cap,
                           uint16_t *const table) {
  const uint8_t *const iend = src + n;
  const uint8_t *anchor = src;
  uint8_t *op = dst;
  uint8_t *const oend = dst + cap;

  if (n >= MIN_INPUT) {
    /* The last position a match may start at, and where it must end. */
    const uint8_t *const mflimit = iend - MATCH_MARGIN;
    const uint8_t *const mlimit = iend - LAST_LITERALS;
    memset(table, 0, TABLE_BYTES);

    const uint8_t *ip = src + 1;
    for (;;) {
      /* Find a match: [ip] at [d] bytes after an equal 4 bytes. */
      const uint8_t *next = ip;
      unsigned attempts = 1u << SKIP_LOG;
      uint32_t h = hash(next);
      size_t d;
      do {
        ip = next;
        size_t step = attempts++ >> SKIP_LOG;
        if (mflimit - ip < (ptrdiff_t)step) goto last;
        next = ip + step;
        uint16_t cur = (uint16_t)(ip - src);
        d = (uint16_t)(cur - table[h]);
        table[h] = cur;
        h = hash(next);
      } while (d == 0 || memcmp(ip - d, ip, 4) != 0);

      /* Extend it backwards over the pending literals. */
      const uint8_t *m = ip - d;
      while (ip > anchor && m > src && ip[-1] == m[-1]) {
        ip--;
        m--;
      }

      for (;;) {
        size_t len = MIN_MATCH + agree(ip + MIN_MATCH, m + MIN_MATCH, mlimit);
        size_t lit = (size_t)(ip - anchor);
        if ((size_t)(oend - op) <
            1 + length_bytes(lit) + lit + 2 + length_bytes(len - MIN_MATCH))
          return 0;

        uint8_t *token = op++;
        size_t lc = lit < 15 ? lit : 15;
        size_t mc = len - MIN_MATCH < 15 ? len - MIN_MATCH : 15;
        *token = (uint8_t)(lc << 4 | mc);
        op = put_length(op, lit);
        op = put_literals(op, anchor, lit, oend - op >= 16);
        op[0] = (uint8_t)d;
        op[1] = (uint8_t)(d >> 8);
        op = put_length(op + 2, len - MIN_MATCH);

        ip += len;
        anchor = ip;
        if (ip > mflimit) goto last;

        /* Index a position inside the match, then try the next one
           directly: matches often follow each other. */
        table[hash(ip - 2)] = (uint16_t)(ip - 2 - src);
        uint32_t hn = hash(ip);
        uint16_t cur = (uint16_t)(ip - src);
        d = (uint16_t)(cur - table[hn]);
        table[hn] = cur;
        if (d == 0 || memcmp(ip - d, ip, 4) != 0) break;
        m = ip - d;
      }
      ip++;
    }
  }

last:;
  size_t lit = (size_t)(iend - anchor);
  if ((size_t)(oend - op) < 1 + length_bytes(lit) + lit) return 0;
  *op++ = (uint8_t)((lit < 15 ? lit : 15) << 4);
  op = put_length(op, lit);
  memcpy(op, anchor, lit);
  return (size_t)(op + lit - dst);
}

/* The hash table for [n] input bytes, NULL when it needs none; [*ok] is
   false when it needs one and the allocation is refused. */
static uint16_t *table_for(size_t n, bool *ok) {
  if (n < MIN_INPUT) {
    *ok = true;
    return NULL;
  }
  uint16_t *t = lz_alloc(TABLE_BYTES);
  *ok = t != NULL;
  return t;
}

enum lz_status lz_lz4_block_encode(struct lz_io *io) {
  lz_did(io->work, io->src_len);
  bool ok;
  uint16_t *table = table_for(io->src_len, &ok);
  if (!ok) return LZ_ERROR;
  size_t n = block_encode(io->src, io->src_len, io->dst, io->dst_cap, table);
  lz_free(table);
  if (n == 0) return LZ_NEED_OUTPUT;
  io->consumed = io->src_len;
  io->produced = n;
  return LZ_DONE;
}

/* Frame decoding */

static inline size_t max_block(unsigned id) {
  return (size_t)1 << (8 + 2 * id);
}

/* Whether the [n] bytes at [p], at most 4, begin the magic number of a
   frame, a skippable frame or a legacy frame: a cut magic number is
   truncated, any other byte begins no frame. */
static bool begins_magic(const uint8_t *p, size_t n) {
  static const uint32_t magic[3] = {FRAME_MAGIC, SKIP_MAGIC, LEGACY_MAGIC};
  static const uint32_t mask[3] = {0xFFFFFFFFu, SKIP_MASK, 0xFFFFFFFFu};
  for (int j = 0; j < 3; j++) {
    bool same = true;
    for (size_t i = 0; i < n; i++) {
      unsigned byte = (magic[j] >> (8 * i)) & 0xFF;
      same &= ((p[i] ^ byte) & (mask[j] >> (8 * i))) == 0;
    }
    if (same) return true;
  }
  return false;
}

/* Decodes the frame whose descriptor starts at [io->consumed], after its
   magic number, to [io->produced], and advances both past it. */
static enum lz_status frame_decode(struct lz_io *io, struct told *t,
                                   struct lz_error *err) {
  const uint8_t *const src = io->src;
  size_t n = io->src_len, q = io->consumed;

  /* The descriptor */
  if (n - q < 1) return lz_truncated(err, io);
  unsigned flg = src[q];
  if ((flg & 0xC0u) != FLG_VERSION)
    return lz_malformed(err, q, "invalid version");
  if (flg & FLG_RESERVED) return lz_malformed(err, q, "reserved bit set");
  if (n - q < 2) return lz_truncated(err, io);
  unsigned bd = src[q + 1];
  if (bd & BD_RESERVED) return lz_malformed(err, q + 1, "reserved bit set");
  unsigned id = bd >> 4;
  if (id < 4) return lz_malformed(err, q + 1, "invalid block maximum size");
  bool sized = flg & FLG_CONTENT_SIZE;
  size_t size_at = q + 2, dict_at = size_at + (sized ? 8 : 0);
  size_t sum_at = dict_at + (flg & FLG_DICT_ID ? 4 : 0);
  if (n <= sum_at) return lz_truncated(err, io);
  if (((lz_xxh32(0, src + q, sum_at - q) >> 8) & 0xFF) != src[sum_at])
    return lz_malformed(err, sum_at, "incorrect header checksum");
  if (flg & FLG_DICT_ID)
    return lz_fail(err, LZ_UNSUPPORTED, (int64_t)dict_at, "dictionary");
  q = sum_at + 1;

  size_t max = max_block(id);
  /* A frame that states no content size allows any. */
  uint64_t size = sized ? le64(src + size_at) : UINT64_MAX;
  struct lz_xxh32 h;
  if (flg & FLG_CONTENT_CHECKSUM) lz_xxh32_init(&h, 0);
  uint8_t *const first = io->dst + io->produced;
  uint8_t *op = first;

  for (;;) {
    if (n - q < 4) return lz_truncated(err, io);
    uint32_t word = le32(src + q);
    size_t at = q;
    q += 4;
    if (word == 0) break;
    tell(t, src + q, op);
    size_t len = word & ~STORED;
    if (len > max) return lz_malformed(err, at, "invalid block size");

    /* The format allows this block's output the frame's block maximum and
       what is left of the content size. A code past either is malformed,
       at the code or at the content size; a code past the destination
       alone is too long. */
    size_t room = (size_t)(io->dst + io->dst_cap - op);
    uint64_t left = size - (uint64_t)(op - first);
    size_t limit = left < max ? (size_t)left : max;

    /* A block the input cuts is decoded as far as the input goes: an
       error before the cut is final. */
    bool cut = n - q < len;
    size_t produced = len;
    if (word & STORED) {
      if (len > left)
        return lz_malformed(err, size_at, "incorrect content size");
      if (len > room) return lz_too_long(err, at);
      if (cut) return lz_truncated(err, io);
      if (len >= LZ_WORK_SPAN) tell_ahead(t, src + q, op, 2 * len);
      memcpy(op, src + q, len);
    } else {
      struct block b = {.src = src + q,
                        .len = cut ? n - q : len,
                        .ends = !cut,
                        .lo = flg & FLG_INDEPENDENT ? op : first,
                        .op = op,
                        .oend = op + (limit < room ? limit : room),
                        .past = limit < room ? 0 : limit - room,
                        .told = t};
      enum outcome o = block_decode(&b);
      if (cut && (o == DECODED || o == ENDS_EARLY))
        return lz_truncated(err, io);
      switch (o) {
      case DECODED:
        break;
      case OVERFLOWS:
        return lz_too_long(err, q + b.at);
      case PASSES_LIMIT:
        if (left <= max)
          return lz_malformed(err, size_at, "incorrect content size");
        return lz_malformed(err, q + b.at, "block too large");
      case ENDS_EARLY:
      case MALFORMED:
        return lz_malformed(err, q + b.at, b.msg);
      }
      produced = (size_t)(b.op - op);
    }

    if (flg & FLG_BLOCK_CHECKSUM) {
      size_t sum = q + len;
      if (n - sum < 4) return lz_truncated(err, io);
      if (lz_xxh32(0, src + q, len) != le32(src + sum))
        return lz_malformed(err, sum, "incorrect block checksum");
      q += 4;
    }
    q += len;
    if (flg & FLG_CONTENT_CHECKSUM) lz_xxh32_update(&h, op, produced);
    op += produced;
  }

  if (sized && (uint64_t)(op - first) != size)
    return lz_malformed(err, size_at, "incorrect content size");
  if (flg & FLG_CONTENT_CHECKSUM) {
    if (n - q < 4) return lz_truncated(err, io);
    if (lz_xxh32_digest(&h) != le32(src + q))
      return lz_malformed(err, q, "incorrect content checksum");
    q += 4;
  }
  io->consumed = q;
  io->produced = (size_t)(op - io->dst);
  return LZ_DONE;
}

/* Frames are read to the input's end: wherever bytes remain after a
   frame, the next begins, and a byte that begins no frame is malformed at
   its offset. */
enum lz_status lz_lz4_frame_decode(struct lz_io *io, struct lz_error *err) {
  struct told t = {io->work, io->src, io->dst};
  do {
    size_t at = io->consumed, rest = io->src_len - at;
    const uint8_t *p = io->src + at;
    /* An empty or skippable frame makes no report of its own. */
    tell(&t, p, io->dst + io->produced);
    if (rest < 4) {
      if (begins_magic(p, rest)) return lz_truncated(err, io);
      return lz_malformed(err, at, "unknown frame magic");
    }
    uint32_t magic = le32(p);
    if ((magic & SKIP_MASK) == SKIP_MAGIC) {
      if (rest < 8 || le32(p + 4) > rest - 8)
        return lz_truncated(err, io);
      io->consumed += 8 + (size_t)le32(p + 4);
      continue;
    }
    if (magic == LEGACY_MAGIC)
      return lz_fail(err, LZ_UNSUPPORTED, (int64_t)at, "legacy frame");
    if (magic != FRAME_MAGIC)
      return lz_malformed(err, at, "unknown frame magic");
    io->consumed += 4;
    enum lz_status s = frame_decode(io, &t, err);
    if (s != LZ_DONE) return s;
  } while (io->consumed < io->src_len);
  return LZ_DONE;
}

/* Frame encoding */

/* The frame encoder writes blocks of up to 4 MiB, the format's largest,
   each independent, with the content size and the content's XXH32, and
   declares the smallest maximum block size that holds the input. */
#define BLOCK_ID_MAX 7
#define HEADER_SIZE 15 /* magic, FLG, BD, content size, HC */
#define FOOTER_SIZE 8  /* end mark, content checksum */

size_t lz_lz4_frame_bound(size_t n) {
  size_t block = max_block(BLOCK_ID_MAX);
  return HEADER_SIZE + n + 4 * ((n + block - 1) / block) + FOOTER_SIZE;
}

static enum lz_status frame_encode(struct lz_io *io, uint16_t *table) {
  const uint8_t *const src = io->src;
  size_t n = io->src_len;
  uint8_t *const dst = io->dst;
  uint8_t *const oend = dst + io->dst_cap;
  if (io->dst_cap < HEADER_SIZE) return LZ_NEED_OUTPUT;

  unsigned id = 4;
  while (id < BLOCK_ID_MAX && n > max_block(id)) id++;
  size_t block = max_block(id);
  put32(dst, FRAME_MAGIC);
  dst[4] = FLG_VERSION | FLG_INDEPENDENT | FLG_CONTENT_SIZE |
           FLG_CONTENT_CHECKSUM;
  dst[5] = (uint8_t)(id << 4);
  put64(dst + 6, n);
  dst[14] = (uint8_t)(lz_xxh32(0, dst + 4, 10) >> 8);
  uint8_t *op = dst + HEADER_SIZE;

  struct lz_xxh32 h;
  lz_xxh32_init(&h, 0);
  for (size_t p = 0; p < n;) {
    size_t len = n - p < block ? n - p : block;
    size_t room = (size_t)(oend - op);
    if (room < 4) return LZ_NEED_OUTPUT;
    lz_xxh32_update(&h, src + p, len);
    /* A block is stored when compressing it saves nothing. */
    size_t cap = room - 4 < len - 1 ? room - 4 : len - 1;
    size_t c = block_encode(src + p, len, op + 4, cap, table);
    if (c != 0) {
      put32(op, (uint32_t)c);
    } else {
      if (room - 4 < len) return LZ_NEED_OUTPUT;
      put32(op, (uint32_t)len | STORED);
      memcpy(op + 4, src + p, len);
      c = len;
    }
    op += 4 + c;
    p += len;
  }

  if (oend - op < FOOTER_SIZE) return LZ_NEED_OUTPUT;
  put32(op, 0);
  put32(op + 4, lz_xxh32_digest(&h));
  io->consumed = n;
  io->produced = (size_t)(op + FOOTER_SIZE - dst);
  return LZ_DONE;
}

enum lz_status lz_lz4_frame_encode(struct lz_io *io) {
  lz_did(io->work, io->src_len);
  bool ok;
  uint16_t *table = table_for(io->src_len, &ok);
  if (!ok) return LZ_ERROR;
  enum lz_status s = frame_encode(io, table);
  lz_free(table);
  return s;
}
