/* The literals section (RFC 8878 section 3.1.1.3.1) and its Huffman
   coding (section 4.2).

   Huffman codes are at most 11 bits, so every table has 2^11 cells, read
   with the next 11 bits of the stream: a code of n bits fills the
   2^(11 - n) cells it prefixes. A single-symbol cell is a 16-bit
   [symbol << 8 | length]. A double-symbol cell, built from the single
   ones, also decodes the symbol that follows when both codes fit in 11
   bits: its 32 bits are [s1 | s2 << 8 | length << 16 | count << 24],
   which writes both bytes at once and advances by [count]. Double
   symbols cost a larger table and pay off on large, compressible
   sections. */

#include "cpu.h"
#include "zstd_dec.h"

#define HUF_CELLS (1 << HUF_LOG)

static const char header_past[] = "Literals_Section_Header past the block";
static const char regen_big[] = "Regenerated_Size above Block_Maximum_Size";
static const char regen_four[] = "Regenerated_Size short of four streams";
static const char raw_past[] = "Raw_Literals_Block past the block";
static const char rle_past[] = "RLE_Literals_Block past the block";
static const char csize_past[] = "Compressed_Size past the block";
static const char csize_small[] = "Compressed_Size short of its streams";
static const char no_tree[] = "Treeless_Literals_Block with no Huffman tree";
static const char tree_past[] = "Huffman_Tree_Description past Compressed_Size";
static const char big_weight[] = "Huffman Weight above 11";
static const char no_code[] = "Huffman weights complete to no prefix code";
static const char no_least[] = "Huffman weights without a weight of 1";
static const char weights_zero[] = "Huffman weights' bitstream ends in a 0 byte";
static const char weights_inexact[] = "Huffman weights' bitstream not read exactly";
static const char jump_past[] = "Jump_Table past Total_Streams_Size";
static const char stream_zero[] = "Huffman-coded stream ends in a 0 byte";
static const char stream_inexact[] = "Huffman-coded stream not read exactly";

/* Weights */

/* Section 4.2.1.2: the weights of up to 255 symbols, FSE-coded in the [n]
   bytes at [s] by two states that take turns over one table of accuracy
   log at most 6. The stream ends when a state's update reads past its
   start: the other state's symbol is the last weight, the 255th at most.
   It is the number of weights, or -1 with [f] set. */
static int fse_weights(uint8_t w[256], const uint8_t *s, size_t n,
                       struct lz_zstd_fail *f) {
  int16_t norm[256];
  unsigned max = 11, log;
  long k = lz_fse_ncount(norm, &max, &log, WEIGHT_LOG, s, n, f);
  if (k < 0) return -1;
  const uint8_t *codes = s + k;
  struct lz_zstd_cell t[1 << WEIGHT_LOG];
  lz_fse_build(t, norm, max, log, NULL, NULL);

  struct lz_bits b;
  if (!lz_bits_init(&b, codes, n - (size_t)k))
    return lz_zstd_malformed(f, s + n - 1, weights_zero);
  size_t st[2];
  st[0] = lz_bits_read(&b, log);
  st[1] = lz_bits_read(&b, log);
  lz_bits_reload(&b);
  if (b.used > 64) return lz_zstd_malformed(f, codes, weights_inexact);

  int count = 0;
  for (int k = 0; count < 254; k ^= 1) {
    const struct lz_zstd_cell *c = &t[st[k]];
    w[count++] = (uint8_t)c->base;
    st[k] = c->next + lz_bits_read(&b, c->bits);
    lz_bits_reload(&b);
    if (b.used > 64) {
      w[count++] = (uint8_t)t[st[k ^ 1]].base;
      return count;
    }
  }
  return lz_zstd_malformed(f, codes, weights_inexact);
}

/* Section 4.2.1: the tree description at [s], FSE-coded or as 4-bit
   fields, into the single-symbol table, and into [cells] the number of its
   cells that hold a code of each length. The last symbol's weight
   completes the weights to a power of two, which gives the longest code.
   A symbol of that length has weight 1, and weights without one are
   refused as the reference's zstd_compression_format.md asks.
   It is the description's size, or -1 with [f] set: at the byte of a
   weight above 11, at [s] for a description that builds no prefix
   code. */
static long huf_table(uint16_t *t, uint32_t cells[HUF_LOG + 1],
                      const uint8_t *s, size_t n, struct lz_zstd_fail *f) {
  uint8_t w[256];
  int count;
  size_t size;
  unsigned head = s[0];
  if (head < 128) {
    size = 1 + head;
    if (size > n) return lz_zstd_malformed(f, s, tree_past);
    count = fse_weights(w, s + 1, head, f);
    if (count < 0) return -1;
  } else {
    count = (int)head - 127;
    size = 1 + ((size_t)count + 1) / 2;
    if (size > n) return lz_zstd_malformed(f, s, tree_past);
    for (int i = 0; i < count; i++) {
      w[i] = (uint8_t)(i & 1 ? s[1 + i / 2] & 15 : s[1 + i / 2] >> 4);
      if (w[i] > HUF_LOG)
        return lz_zstd_malformed(f, s + 1 + i / 2, big_weight);
    }
  }

  uint32_t rank[HUF_LOG + 2] = {0};
  uint32_t total = 0;
  for (int i = 0; i < count; i++) {
    rank[w[i]]++;
    total += (1u << w[i]) >> 1;
  }
  if (total == 0) return lz_zstd_malformed(f, s, no_code);
  unsigned bits = lz_high_bit(total) + 1;
  uint32_t rest = (1u << bits) - total;
  if (bits > HUF_LOG || (rest & (rest - 1)))
    return lz_zstd_malformed(f, s, no_code);
  w[count] = (uint8_t)(lz_high_bit(rest) + 1);
  rank[w[count]]++;
  count++;
  if (rank[1] == 0) return lz_zstd_malformed(f, s, no_least);

  /* Codes are given in increasing weight, then symbol, from the all-zero
     code: the cells of weight w start after those of every lower weight. */
  unsigned shift = HUF_LOG - bits;
  uint32_t pos[HUF_LOG + 2];
  uint32_t at = 0;
  memset(cells, 0, (HUF_LOG + 1) * sizeof cells[0]);
  for (unsigned k = 1; k <= bits; k++) {
    uint32_t filled = rank[k] << (k - 1 + shift);
    cells[bits + 1 - k] = filled;
    pos[k] = at;
    at += filled;
  }
  for (int sym = 0; sym < count; sym++) {
    unsigned k = w[sym];
    if (k == 0) continue;
    uint32_t len = 1u << (k - 1 + shift);
    uint16_t cell = (uint16_t)(sym << 8 | (bits + 1 - k));
    uint16_t *p = t + pos[k];
    pos[k] += len;
    if (len >= 4) {
      uint64_t four = cell * 0x0001000100010001ull;
      for (uint32_t i = 0; i < len; i += 4) memcpy(p + i, &four, 8);
    } else {
      for (uint32_t i = 0; i < len; i++) p[i] = cell;
    }
  }
  return (long)size;
}

/* The double-symbol table. After a code of n1 bits at cell i, the cell's
   last 11 - n1 bits begin the next code, which fits when its length n2 is
   at most 11 - n1. The run of a symbol of length n1 starts at a multiple
   of 2^(11 - n1), so its j-th cell continues with the code at j << n1
   whatever the symbol: one row per length serves every symbol of that
   length. A cell holds the first symbol in bits 0-7, the second in bits
   8-15, the bits they take in bits 16-23 and their count in bits
   24-31: its low 16 bits, stored little-endian, are the output. */
static void huf_double(uint32_t *t2, const uint16_t *t1) {
  uint32_t rows[HUF_CELLS];
  bool built[HUF_LOG + 1] = {false};
  for (uint32_t i = 0; i < HUF_CELLS;) {
    uint32_t c1 = t1[i];
    uint32_t n1 = c1 & 0xFF;
    uint32_t len = HUF_CELLS >> n1;
    uint32_t *row = rows + len;
    if (!built[n1]) {
      built[n1] = true;
      for (uint32_t j = 0; j < len; j++) {
        uint32_t c2 = t1[j << n1];
        uint32_t n = n1 + (c2 & 0xFF);
        row[j] = n <= HUF_LOG ? (c2 >> 8) << 8 | n << 16 | 2u << 24
                              : n1 << 16 | 1u << 24;
      }
    }
    uint32_t s1 = c1 >> 8;
    for (uint32_t j = 0; j < len; j++) t2[i + j] = s1 | row[j];
    i += len;
  }
}

/* [put_pair o cell] writes the two symbols of a double-symbol cell at
   [o]: the cell's low 16 bits, little-endian. It copies from the 32-bit
   cell itself, where lz_store_le16 would copy a 16-bit value: from that,
   clang spills more registers in the four-lane loop. */
LZ_INLINE void put_pair(uint8_t *o, uint32_t cell) {
  if (LZ_BIG_ENDIAN) cell = __builtin_bswap32(cell);
  memcpy(o, &cell, 2);
}

/* Streams with the checked reader */

/* [one_x1 t b op n] decodes [n] symbols with the single-symbol table. */
LZ_INLINE void one_x1(const uint16_t *t, struct lz_bits *b, uint8_t *op,
                      size_t n) {
  while (n > 0) {
    lz_bits_reload(b);
    size_t k = n < 4 ? n : 4;
    for (size_t i = 0; i < k; i++) {
      uint32_t c = t[(b->c << (b->used & 63)) >> (64 - HUF_LOG)];
      b->used += c & 0xFF;
      *op++ = (uint8_t)(c >> 8);
    }
    n -= k;
  }
}

/* [one_x2 t2 t1 b op n] decodes [n] symbols two at a time where they fit,
   the last one alone. */
LZ_INLINE void one_x2(const uint32_t *t2, const uint16_t *t1,
                      struct lz_bits *b, uint8_t *op, size_t n) {
  uint8_t *end = op + n;
  while (end - op >= 2) {
    lz_bits_reload(b);
    for (int i = 0; i < 4 && end - op >= 2; i++) {
      uint32_t c = t2[(b->c << (b->used & 63)) >> (64 - HUF_LOG)];
      put_pair(op, c);
      b->used += (c >> 16) & 0xFF;
      op += c >> 24;
    }
  }
  if (op < end) one_x1(t1, b, op, 1);
}

/* Lanes

   Four streams decode as four lanes. A lane keeps its unread bits at the
   top of a word and, under them, one set bit, its marker: shifting a
   code's bits out moves the marker up, so the zeros below the marker
   count the bits taken since the word was loaded. A refill steps the
   lane's pointer back over the whole bytes among them and loads the word
   there; at least 56 unread bits then sit above the marker (55 on a
   lane's first word, whose end mark may fill its last byte), room for
   five codes of 11 bits.

   A burst takes five codes from each lane, then refills it. Bursts run
   unchecked while every lane has the room for one: 7 bytes below its
   pointer, the most a refill steps back, and 5 bytes of output, 10 for a
   double-symbol table, whose cells write two bytes. The lanes then
   finish with the checked reader, which takes the stream's exact end. */

struct lane {
  uint64_t w;
  const uint8_t *p;
};

/* [lane_start l s n] starts [l] on the [n] bytes at [s], at least 8, whose
   last is not 0: the end mark and the zeros above it are taken. */
LZ_INLINE void lane_start(struct lane *l, const uint8_t *s, size_t n) {
  unsigned mark = 8 - lz_high_bit(s[n - 1]);
  l->p = s + n - 8;
  l->w = (lz_load_le64(l->p) | 1) << mark;
}

LZ_INLINE void lane_refill(struct lane *l) {
  unsigned taken = (unsigned)__builtin_ctzll(l->w);
  l->p -= taken >> 3;
  l->w = (lz_load_le64(l->p) | 1) << (taken & 7);
}

/* [lane_bits l s] is the checked reader where [l] stands on the stream at
   [s]. */
LZ_INLINE struct lz_bits lane_bits(const struct lane *l, const uint8_t *s) {
  struct lz_bits b;
  b.start = s;
  b.p = l->p;
  b.c = lz_load_le64(l->p);
  b.used = (unsigned)__builtin_ctzll(l->w);
  return b;
}

LZ_INLINE void burst_x1(const uint16_t *t, struct lane *l, uint8_t *o) {
  uint64_t w = l->w;
  for (int j = 0; j < 5; j++) {
    unsigned cell = t[w >> (64 - HUF_LOG)];
    o[j] = (uint8_t)(cell >> 8);
    w <<= cell & 63;
  }
  l->w = w;
  lane_refill(l);
}

LZ_INLINE uint8_t *burst_x2(const uint32_t *t, struct lane *l, uint8_t *o) {
  uint64_t w = l->w;
  for (int j = 0; j < 5; j++) {
    uint32_t cell = t[w >> (64 - HUF_LOG)];
    put_pair(o, cell);
    w <<= (cell >> 16) & 63;
    o += cell >> 24;
  }
  l->w = w;
  lane_refill(l);
  return o;
}

/* [bursts l o s e out] is the number of bursts every lane has room for,
   lane [k] standing on the stream at [s[k]] and writing [out] bytes a
   burst at most to [o[k]], below [e[k]]. */
LZ_INLINE size_t bursts(const struct lane l[4], uint8_t *const o[4],
                        const uint8_t *const s[4], uint8_t *const e[4],
                        size_t out) {
  size_t n = SIZE_MAX;
  for (int k = 0; k < 4; k++) {
    size_t in = (size_t)(l[k].p - s[k]) / 7;
    size_t room = (size_t)(e[k] - o[k]) / out;
    if (in < n) n = in;
    if (room < n) n = room;
  }
  return n;
}

/* Section 3.1.1.3.1.6: four streams, of sizes from the jump table at [s],
   each regenerating a quarter of the [n] literals, rounded up, but the
   last. Every stream must end where its bits do. It is 0, or -1 with [f]
   set. */
LZ_INLINE int four_body(const struct lz_zstd_dec *st, uint8_t *out, size_t n,
                        const uint8_t *s, size_t len,
                        struct lz_zstd_fail *f) {
  const bool x2 = st->huf == 2;
  size_t size[4];
  size[0] = lz_load_le16(s);
  size[1] = lz_load_le16(s + 2);
  size[2] = lz_load_le16(s + 4);
  size_t three = size[0] + size[1] + size[2];
  if (three + JUMP_TABLE >= len) return lz_zstd_malformed(f, s, jump_past);
  size[3] = len - JUMP_TABLE - three;

  const uint8_t *first[4];
  uint8_t *o[4], *end[4];
  size_t seg = (n + 3) / 4;
  first[0] = s + JUMP_TABLE;
  for (int k = 1; k < 4; k++) first[k] = first[k - 1] + size[k - 1];
  for (int k = 0; k < 4; k++) {
    o[k] = out + (size_t)k * seg;
    end[k] = k == 3 ? out + n : o[k] + seg;
  }
  struct lz_bits b[4];
  for (int k = 0; k < 4; k++)
    if (!lz_bits_init(&b[k], first[k], size[k]))
      return lz_zstd_malformed(f, first[k] + size[k] - 1, stream_zero);

  if (size[0] >= 8 && size[1] >= 8 && size[2] >= 8 && size[3] >= 8) {
    struct lane l[4];
    for (int k = 0; k < 4; k++) lane_start(&l[k], first[k], size[k]);
    if (x2) {
      for (size_t m; (m = bursts(l, o, first, end, 10)) > 0;)
        for (; m > 0; m--)
          for (int k = 0; k < 4; k++) o[k] = burst_x2(st->huf2, &l[k], o[k]);
    } else {
      for (size_t m; (m = bursts(l, o, first, end, 5)) > 0;)
        for (; m > 0; m--)
          for (int k = 0; k < 4; k++) {
            burst_x1(st->huf1, &l[k], o[k]);
            o[k] += 5;
          }
    }
    for (int k = 0; k < 4; k++) b[k] = lane_bits(&l[k], first[k]);
  }

  for (int k = 0; k < 4; k++) {
    size_t left = (size_t)(end[k] - o[k]);
    if (x2)
      one_x2(st->huf2, st->huf1, &b[k], o[k], left);
    else
      one_x1(st->huf1, &b[k], o[k], left);
    if (!lz_bits_done(&b[k]))
      return lz_zstd_malformed(f, first[k], stream_inexact);
  }
  return 0;
}

static int four_base(const struct lz_zstd_dec *st, uint8_t *out, size_t n,
                     const uint8_t *s, size_t len, struct lz_zstd_fail *f) {
  return four_body(st, out, n, s, len, f);
}

#if LZ_BMI2
LZ_TARGET_BMI2 static int four_bmi2(const struct lz_zstd_dec *st,
                                    uint8_t *out, size_t n, const uint8_t *s,
                                    size_t len, struct lz_zstd_fail *f) {
  return four_body(st, out, n, s, len, f);
}
#endif

static int four_streams(const struct lz_zstd_dec *st, uint8_t *out, size_t n,
                        const uint8_t *s, size_t len, struct lz_zstd_fail *f) {
#if LZ_BMI2
  if (lz_cpu_has(LZ_CPU_BMI2)) return four_bmi2(st, out, n, s, len, f);
#endif
  return four_base(st, out, n, s, len, f);
}

/* Section 3.1.1.3.1.6: one stream; as four_streams. */
static int one_stream(const struct lz_zstd_dec *st, uint8_t *out, size_t n,
                      const uint8_t *s, size_t len, struct lz_zstd_fail *f) {
  struct lz_bits b;
  if (!lz_bits_init(&b, s, len))
    return lz_zstd_malformed(f, s + len - 1, stream_zero);
  one_x1(st->huf1, &b, out, n);
  if (!lz_bits_done(&b)) return lz_zstd_malformed(f, s, stream_inexact);
  return 0;
}

/* [want_x2 cells n] is whether [n] literals decode faster by double
   symbols than by the table of [cells] ([huf_table]): a few KiB of them, to
   pay for the second table, and enough of its cells holding two. A double
   lookup is slower, and the two tables decode at one speed when about
   three cells in ten do, measured on an Intel Core Ultra 5 235. The codes'
   mean length does not tell: codes of 6 bits each never pair, while uneven
   ones of that mean pair their short codes. A code of k bits pairs with
   the codes of at most 11 - k. */
static bool want_x2(const uint32_t cells[HUF_LOG + 1], size_t n) {
  uint32_t second = 0, pairs = 0;
  for (int first = HUF_LOG - 1; first > 0; first--) {
    second += cells[HUF_LOG - first];
    pairs += cells[first] * second;
  }
  return n >= 4096 && 10 * pairs >= 3 * HUF_CELLS * HUF_CELLS;
}

/* [place st o size l] is where [size] decoded literals go, which [l] then
   holds: a stream's buffer, or the destination at the first byte the
   block's wide copies cannot write, or as near it as they fit before the
   end. There the next blocks' output soon lands on the lines the literals
   brought into the cache. It is NULL when the destination cannot hold
   them, nor then the block's output. */
static uint8_t *place(const struct lz_zstd_dec *st, const struct lz_zstd_out *o,
                      size_t size, struct lz_zstd_lits *l) {
  l->len = size;
  l->tight = false;
  if (st->stream) {
    l->p = st->lits;
    return st->lits;
  }
  size_t room = (size_t)(o->end - o->op);
  if (size > room) return NULL;
  size_t at = lz_zstd_reach(o) + LZ_ZSTD_SLACK;
  if (at > room - size) at = room - size;
  l->p = o->op + at;
  l->tight = room - at - size < LZ_ZSTD_SLACK;
  return o->op + at;
}

/* Section 3.1.1.3.1.1: the header, then raw, repeated or Huffman-coded
   literals. A field the format refuses is at its first byte: the
   Regenerated_Size at the header's first, the Compressed_Size at the
   byte holding its low bits. */
long lz_zstd_literals(struct lz_zstd_dec *st, const uint8_t *s, size_t n,
                      const struct lz_zstd_out *o, struct lz_zstd_lits *l,
                      struct lz_zstd_fail *f) {
  if (n == 0) return lz_zstd_malformed(f, s, header_past);
  l->at = s;
  unsigned type = s[0] & 3;
  unsigned format = (s[0] >> 2) & 3;

  if (type == LIT_RAW || type == LIT_RLE) {
    size_t head = format == 1 ? 2 : format == 3 ? 3 : 1;
    if (n < head) return lz_zstd_malformed(f, s, header_past);
    size_t size = (size_t)lz_le(s, head) >> (head == 1 ? 3 : 4);
    if (size > st->block_max) return lz_zstd_malformed(f, s, regen_big);
    if (type == LIT_RLE && n == head) return lz_zstd_malformed(f, s, rle_past);
    if (type == LIT_RAW && n - head < size)
      return lz_zstd_malformed(f, s, raw_past);
    /* Raw literals are read in place when the block holds the wide
       copies' slack after them. */
    if (type == LIT_RAW && n - head - size >= LZ_ZSTD_SLACK) {
      l->p = s + head;
      l->len = size;
      l->tight = false;
      return (long)(head + size);
    }
    uint8_t *buf = place(st, o, size, l);
    if (buf == NULL) return lz_zstd_too_long(f);
    if (type == LIT_RLE) {
      memset(buf, s[head], size);
      return (long)(head + 1);
    }
    memcpy(buf, s + head, size);
    return (long)(head + size);
  }

  /* Size_Format 0 is one stream, the others four. */
  static const uint8_t heads[4] = {3, 3, 4, 5};
  static const uint8_t bits[4] = {10, 10, 14, 18};
  size_t head = heads[format];
  if (n < head) return lz_zstd_malformed(f, s, header_past);
  uint64_t h = lz_le(s, head);
  size_t mask = ((size_t)1 << bits[format]) - 1;
  size_t size = (size_t)(h >> 4) & mask;
  size_t csize = (size_t)(h >> (4 + bits[format])) & mask;
  const uint8_t *csize_at = s + (format < 2 ? 1 : 2);
  bool four = format != 0;
  size_t min = four ? JUMP_TABLE + 4 : 1; /* a byte for each stream */
  if (size > st->block_max) return lz_zstd_malformed(f, s, regen_big);
  if (four && size < FOUR_MIN) return lz_zstd_malformed(f, s, regen_four);
  if (csize > n - head) return lz_zstd_malformed(f, csize_at, csize_past);
  if (csize < min) return lz_zstd_malformed(f, csize_at, csize_small);

  const uint8_t *c = s + head;
  if (type == LIT_HUF) {
    uint32_t cells[HUF_LOG + 1];
    long tree = huf_table(st->huf1, cells, c, csize, f);
    if (tree < 0) return -1;
    c += tree;
    csize -= (size_t)tree;
    if (csize < min) return lz_zstd_malformed(f, csize_at, csize_small);
    st->huf = four && want_x2(cells, size) ? 2 : 1;
    if (st->huf == 2) huf_double(st->huf2, st->huf1);
  } else if (st->huf == 0) {
    return lz_zstd_malformed(f, s, no_tree);
  }

  uint8_t *buf = place(st, o, size, l);
  if (buf == NULL) return lz_zstd_too_long(f);
  int k = four ? four_streams(st, buf, size, c, csize, f)
               : one_stream(st, buf, size, c, csize, f);
  if (k < 0) return -1;
  return (long)(c - s + csize);
}
