/* The copies of the decoders: 8 or 16 bytes at once, of literals or of a
   match, and those of a match that overlaps its output. A match from
   [off] bytes back that is longer than [off] repeats those bytes: it
   reads what it has itself written. */

#ifndef LZ_COPY_H
#define LZ_COPY_H

#include "byteorder.h"

/* 8 bytes, read whole before they are written: [s] and [d] may overlap. */
LZ_INLINE void lz_copy8(uint8_t *d, const uint8_t *s) {
  uint64_t v;
  memcpy(&v, s, 8);
  memcpy(d, &v, 8);
}

/* 16 bytes, where [s] is at least 16 bytes from [d]. */
LZ_INLINE void lz_copy16(uint8_t *d, const uint8_t *s) { memcpy(d, s, 16); }

/* [lz_period8[off]], for [off] from 1 to 7, is the smallest multiple of
   [off] that is at least 8: a match's bytes from the ninth on are also
   those that far back, where a load of 8 reads only bytes written. */
static const uint8_t lz_period8[8] = {0, 8, 8, 9, 8, 10, 12, 14};

/* [lz_repeat8 d off] writes the first 8 bytes of a match from [off] bytes
   back, [off] from 1 to 7: the [off] bytes as a number, times one that
   has a 1 in every byte whose index is a multiple of [off]. */
LZ_INLINE void lz_repeat8(uint8_t *d, size_t off) {
  static const uint64_t ones[8] = {
      0,
      UINT64_C(0x0101010101010101),
      UINT64_C(0x0001000100010001),
      UINT64_C(0x0001000001000001),
      UINT64_C(0x0000000100000001),
      UINT64_C(0x0000010000000001),
      UINT64_C(0x0001000000000001),
      UINT64_C(0x0100000000000001),
  };
  uint64_t v = lz_load_le64(d - off) & ((UINT64_C(1) << (8 * off)) - 1);
  lz_store_le64(d, v * ones[off]);
}

/* [lz_repeat d m n] writes the [n] bytes of a match from [m], before [d],
   and none past them. Each copy is of all the bytes from [m] on, which
   end where it begins, so none overlaps, and each doubles them. */
static inline void lz_repeat(uint8_t *d, const uint8_t *m, size_t n) {
  while (n > 0) {
    size_t k = (size_t)(d - m) < n ? (size_t)(d - m) : n;
    memcpy(d, m, k);
    d += k;
    n -= k;
  }
}

#endif
