/* What the Zstandard encoder's units share: the parameters of a level, the
   sequences a match finder emits for a block, the match finders' state,
   and the entropy tables a block may repeat from the one before it.

   The pipeline of a block (RFC 8878 section 3.1.1.3):

     bytes --match finder--> sequences + literals --entropy--> block body
              zstd_enc_match.c                     zstd_enc_entropy.c

   zstd_encode.c cuts the input into blocks, keeps the window, writes the
   frame header, the block headers and the checksum, and chooses between
   a compressed, an RLE and a raw block. */

#ifndef LZ_ZSTD_ENC_INT_H
#define LZ_ZSTD_ENC_INT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "byteorder.h"
#include "zstd_enc.h"
#include "zstd_format.h"

/* Bytes the bit writers and wide copies may store past what they keep. */
#define ZE_SLACK 32

enum ze_strategy { ZE_FAST = 1, ZE_DFAST, ZE_GREEDY, ZE_LAZY, ZE_LAZY2 };

/* A level's parameters, named as the reference's level table names them:
   log2 of the window, of the short hash (double-fast), of the hash table,
   of the searches per position, the hashed match length, the step of the
   fast strategy, and the strategy. */
struct ze_params {
  uint8_t wlog, clog, hlog, slog, mls, tlen, strat;
};

/* A sequence as the format codes it: literals length, match length, and
   Offset_Value (1 to 3 a repeat offset, otherwise the offset plus 3); and
   the three fields' codes, literals length, match length and offset, one
   byte each from the lowest. */
struct ze_seq {
  uint32_t ll, ml, off, code;
};

struct ze_seqs {
  struct ze_seq *seq;
  size_t n;
  uint8_t *lit;
  size_t nlit;
};

/* The match finders' state. Positions are indices from [base], kept in
   32 bits; the first is 1, so a zeroed table holds no candidate. For the
   row strategies, [next] is the first position not yet inserted,
   [cache] the hashes of the positions from [next] while [cached] holds,
   and [skipping] whether searches insert only themselves. [low] is the
   first position's index, always 1. As a constant it cost speed, for a
   cause not found: gcc 14's level 12 took 4 % longer on text and 8 % on
   columns, and clang's level 1 2 % on text, on an Intel Core Ultra 5 235,
   with loops aligned or not. */
struct ze_match {
  const uint8_t *base;
  uint32_t low;
  uint32_t next;
  uint32_t *t1;
  uint32_t *t2;
  uint8_t *tags;
  uint32_t cache[8];
  bool cached;
  bool skipping;
  struct ze_params p;
};

/* Entropy tables. A Huffman table codes each literal; an FSE table holds
   the encoder's transform of a normalised distribution. [repeat] says
   whether the next block may repeat the table. */
struct ze_huf {
  uint16_t code[256];
  uint8_t bits[256];
  unsigned max_sym;
  unsigned log;
  bool repeat;
};

struct ze_fse_sym {
  int32_t find;
  uint32_t nbits;
};

struct ze_fse {
  uint16_t state[512];
  struct ze_fse_sym sym[53];
  int16_t norm[53];
  uint8_t log;
  uint8_t max_sym;
  bool repeat;
};

struct ze_entropy {
  struct ze_huf huf;
  struct ze_fse fse[3];
};

/* The 24-bit fields of block and literals headers, little-endian. */
LZ_INLINE void ze_wr24(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)v;
  p[1] = (uint8_t)(v >> 8);
  p[2] = (uint8_t)(v >> 16);
}

/* The code of a literals length below 64 and of a match length minus 3
   below 128 (section 3.1.1.3.2.1.1, Tables 16 and 17); longer ones take
   their highest bit. */
static const uint8_t ze_ll_code[64] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 20, 20, 21, 21, 21, 21,
    22, 22, 22, 22, 22, 22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23,
    24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24};
static const uint8_t ze_ml_code[128] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    32, 32, 33, 33, 34, 34, 35, 35, 36, 36, 36, 36, 37, 37, 37, 37,
    38, 38, 38, 38, 38, 38, 38, 38, 39, 39, 39, 39, 39, 39, 39, 39,
    40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
    41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
    42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42,
    42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42, 42};

static inline bool ze_all_equal(const uint8_t *s, size_t n) {
  for (size_t i = 1; i < n; i++)
    if (s[i] != s[0]) return false;
  return true;
}

/* [ze_code ll ml off] is the three fields' codes of a sequence. */
LZ_INLINE uint32_t ze_code(uint32_t ll, uint32_t ml, uint32_t off) {
  uint32_t m = ml - 3;
  uint32_t a = ll < 64 ? ze_ll_code[ll] : lz_high_bit(ll) + 19;
  uint32_t b = m < 128 ? ze_ml_code[m] : lz_high_bit(m) + 36;
  return a | (b << 8) | (lz_high_bit(off) << 16);
}

/* 256 log2(m / 128) for m from 128 to 255, rounded. */
static const uint8_t ze_lg_frac[128] = {
    0,   3,   6,   9,   11,  14,  17,  20,  22,  25,  28,  30,  33,  36,
    38,  41,  44,  46,  49,  51,  54,  56,  59,  61,  63,  66,  68,  71,
    73,  75,  78,  80,  82,  85,  87,  89,  92,  94,  96,  98,  100, 103,
    105, 107, 109, 111, 113, 116, 118, 120, 122, 124, 126, 128, 130, 132,
    134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 155, 157, 159,
    161, 163, 165, 167, 169, 170, 172, 174, 176, 178, 179, 181, 183, 185,
    186, 188, 190, 192, 193, 195, 197, 198, 200, 202, 203, 205, 207, 208,
    210, 212, 213, 215, 216, 218, 220, 221, 223, 224, 226, 228, 229, 231,
    232, 234, 235, 237, 238, 240, 241, 243, 244, 246, 247, 249, 250, 252,
    253, 255};

/* [ze_lg256 x] is 256 log2 x for x >= 1, from the top 8 bits of [x]. */
LZ_INLINE unsigned ze_lg256(uint32_t x) {
  unsigned e = lz_high_bit(x);
  return 256 * e + ze_lg_frac[(((uint64_t)x << 7) >> e) & 127];
}

/* zstd_enc_match.c */

/* [ze_match_start ms src] empties the tables, of the sizes [ms->p] gives,
   and gives [src] the index 1: no match reaches before it. A row's
   positions are valid only under a tag, so only the tags are cleared. */
void ze_match_start(struct ze_match *ms, const uint8_t *src);

/* [ze_match_bytes p] is the table memory the match finder of [p] needs. */
size_t ze_match_bytes(const struct ze_params *p);

/* [ze_match_block ms ss rep src n] finds the sequences of the block of [n]
   bytes at [src], appending them, their codes and their literals to
   [ss], from the decoder's first two repeat offsets [rep], which it sets
   to theirs after the block; it uses none the window no longer holds. Its
   sequences never refer to the third repeat offset, which they leave
   unread. It reads no byte past [src + n], nor before the window. It
   returns the length of the literals after the last sequence, which it
   does not copy. */
size_t ze_match_block(struct ze_match *ms, struct ze_seqs *ss,
                      uint32_t rep[2], const uint8_t *src, size_t n);

/* zstd_enc_entropy.c */

/* [ze_defaults_build d] builds the predefined distributions' tables. */
void ze_defaults_build(struct ze_fse d[3]);

/* [ze_body dst cap ss prev next d strat] writes the literals and
   sequences sections of a block whose sequences are [ss], at most [cap]
   bytes plus ZE_SLACK of scratch, and fills [next] with the tables the
   next block inherits. It returns the length, or 0 if the body does not
   fit [cap]. */
size_t ze_body(uint8_t *dst, size_t cap, struct ze_seqs *ss,
               const struct ze_entropy *prev, struct ze_entropy *next,
               const struct ze_fse d[3], int strat);

#endif
