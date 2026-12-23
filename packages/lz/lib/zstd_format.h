/* What RFC 8878 fixes, for the decoder and the encoder. */

#ifndef LZ_ZSTD_FORMAT_H
#define LZ_ZSTD_FORMAT_H

#include <stdint.h>

/* The Magic_Number of a frame, and of a skippable frame, whose low 4 bits
   are free (sections 3.1.1 and 3.1.2). */
#define FRAME_MAGIC 0xFD2FB528u
#define SKIP_MAGIC 0x184D2A50u

/* The most bytes a block holds, compressed or not (section 3.1.1.2.4). */
#define LZ_ZSTD_BLOCK_MAX (128 * 1024)

/* Block_Type (section 3.1.1.2.2). */
enum { BLOCK_RAW, BLOCK_RLE, BLOCK_COMPRESSED, BLOCK_RESERVED };

/* Literals_Block_Type (section 3.1.1.3.1.1) and Symbol_Compression_Modes
   (section 3.1.1.3.2.1). */
enum { LIT_RAW, LIT_RLE, LIT_HUF, LIT_REPEAT };
enum { SEQ_BASIC, SEQ_RLE, SEQ_FSE, SEQ_REPEAT };

/* The longest Huffman code of a literal, and the largest accuracy log of
   the table that codes the codes' lengths (section 4.2.1). */
#define HUF_LOG 11
#define WEIGHT_LOG 6

/* The fewest literals coded as four streams (RFC 8878's erratum 7297). */
#define FOUR_MIN 6

/* The bytes of four streams' Jump_Table, the sizes of the first three
   (section 3.1.1.3.1.6). */
#define JUMP_TABLE 6

/* The least Number_of_Sequences that takes three bytes (section
   3.1.1.3.2.1). */
#define LONG_NBSEQ 0x7F00u

/* [lz_high_bit x] is the index of the highest set bit of [x], which is not
   0: what the format's codes and accuracy logs count in. */
static inline unsigned lz_high_bit(uint32_t x) {
  return 31 - (unsigned)__builtin_clz(x);
}

/* A normalised count of an FSE table (section 4.1.1) is a symbol's number
   of cells, or -1, "less than 1", which takes one cell too. */
static inline unsigned fse_cells(int16_t v) {
  return v < 0 ? 1u : (unsigned)v;
}

/* [fse_spread sym norm max log] sets [sym] to the symbol of each of the
   [1 << log] cells of the FSE table of [norm], whose symbols go up to
   [max], as its decoder and its encoder must both have them (section
   4.1.1). The symbols' cells ([fse_cells]) must number [1 << log]: else
   some stay unset, or are written twice or outside the table. Symbols of
   count -1 take the cells of the table's end, from the last. The others
   are spread in their order, every cell [step] after the previous one
   modulo the table, skipping those of the end. */
static inline void fse_spread(uint8_t *sym, const int16_t *norm, unsigned max,
                              unsigned log) {
  uint32_t size = 1u << log;
  uint32_t mask = size - 1;
  uint32_t step = (size >> 1) + (size >> 3) + 3;
  uint32_t high = size - 1;
  for (unsigned s = 0; s <= max; s++)
    if (norm[s] < 0) sym[high--] = (uint8_t)s;
  uint32_t u = 0;
  for (unsigned s = 0; s <= max; s++)
    for (int i = 0; i < norm[s]; i++) {
      sym[u] = (uint8_t)s;
      do u = (u + step) & mask;
      while (u > high);
    }
}

/* A sequence's literals length, offset and match length, in the order in
   which a block describes their tables (section 3.1.1.3.2.1). */
enum { LL, OF, ML };

/* The largest literals length, match length and offset codes, and the
   largest accuracy logs of their tables (section 3.1.1.3.2.1). Offset codes
   up to 31 are supported, as the reference decoder does. */
#define LL_MAX 35
#define ML_MAX 52
#define OF_MAX 31
#define LL_LOG 9
#define ML_LOG 9
#define OF_LOG 8

/* The extra bits of each literals length and match length code (section
   3.1.1.3.2.1.1, Tables 16 and 17). Offset code [c] has [c]. */
static const uint8_t ll_extra[LL_MAX + 1] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  1,  1,
    1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
static const uint8_t ml_extra[ML_MAX + 1] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
    2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

/* Section 3.1.1.3.2.2: the predefined distributions and their accuracy
   logs. The offsets' ends at code 28. */
#define LL_DEFAULT_LOG 6
#define ML_DEFAULT_LOG 6
#define OF_DEFAULT_LOG 5
#define OF_DEFAULT_MAX 28

static const int16_t ll_default[LL_MAX + 1] = {
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2,  2,
    2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
static const int16_t ml_default[ML_MAX + 1] = {
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,  1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1};
static const int16_t of_default[OF_DEFAULT_MAX + 1] = {
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

#endif
