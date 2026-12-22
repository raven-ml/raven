/* What RFC 1951 fixes, for the decoder and the encoder: the symbols of a
   block's three codes and what follows each. The window is
   LZ_DEFLATE_WINDOW (deflate.h). */

#ifndef LZ_DEFLATE_FORMAT_H
#define LZ_DEFLATE_FORMAT_H

#include <stdint.h>
#include <string.h>

/* A match's length (section 3.2.5). */
#define MIN_MATCH 3
#define MAX_MATCH 258

/* The symbols of the literal/length, distance and code length codes, those
   no valid block sends included (sections 3.2.5 to 3.2.7), and the symbol
   that ends a block. */
#define NLITLEN 288
#define NDIST 32
#define NPRE 19
#define EOB 256

/* The longest code of the first two and of the code length code (section
   3.2.7). */
#define MAX_CODE 15
#define MAX_PRE_CODE 7

/* Section 3.2.5: the base and extra bits of length symbols 257 to 285 and
   of distance symbols 0 to 29. */
static const uint16_t length_base[29] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
static const uint8_t length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
                                         1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                         4, 4, 4, 4, 5, 5, 5, 5, 0};
static const uint16_t dist_base[30] = {
    1,    2,    3,    4,    5,    7,     9,     13,    17,  25,
    33,   49,   65,   97,   129,  193,   257,   385,   513, 769,
    1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
static const uint8_t dist_extra[30] = {0, 0, 0, 0, 1, 1, 2,  2,  3,  3,
                                       4, 4, 5, 5, 6, 6, 7,  7,  8,  8,
                                       9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

/* Section 3.2.7: the order of the code length code's lengths, and the
   extra bits of its symbols. */
static const uint8_t pre_order[NPRE] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                        11, 4,  12, 3, 13, 2, 14, 1, 15};
static const uint8_t pre_extra[NPRE] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                        0, 0, 0, 0, 0, 0, 2, 3, 7};

/* Section 3.2.6: the lengths of the fixed literal/length code, then of the
   fixed distance code. */
static inline void fixed_lengths(uint8_t lens[NLITLEN + NDIST]) {
  memset(lens, 8, 144);
  memset(lens + 144, 9, 112);
  memset(lens + 256, 7, 24);
  memset(lens + 280, 8, 8);
  memset(lens + NLITLEN, 5, NDIST);
}

/* Section 3.1.1: a code is sent from its highest bit and every other field
   from its lowest. [reverse c n] is the code [c], of [n] bits, 1 to 16, as
   a field. */
static inline uint32_t reverse(uint32_t c, unsigned n) {
  c = ((c & 0x5555) << 1) | ((c >> 1) & 0x5555);
  c = ((c & 0x3333) << 2) | ((c >> 2) & 0x3333);
  c = ((c & 0x0F0F) << 4) | ((c >> 4) & 0x0F0F);
  c = ((c & 0x00FF) << 8) | ((c >> 8) & 0x00FF);
  return c >> (16 - n);
}

#endif
