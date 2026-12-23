/* Loads and stores in a fixed byte order, at any address, so that what a
   kernel reads and writes never depends on the host's. On a host of the
   same order each is one load or store; on the other, that and a byte
   swap. */

#ifndef LZ_BYTEORDER_H
#define LZ_BYTEORDER_H

#include <stdint.h>
#include <string.h>

#include "compiler.h"

#if !defined(__BYTE_ORDER__)
#error "lz needs the C compiler's __BYTE_ORDER__"
#elif __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define LZ_BIG_ENDIAN 0
#elif __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define LZ_BIG_ENDIAN 1
#else
#error "lz needs a little- or big-endian host"
#endif

/* Little-endian */

LZ_INLINE uint16_t lz_load_le16(const uint8_t *p) {
  uint16_t v;
  memcpy(&v, p, 2);
  return LZ_BIG_ENDIAN ? __builtin_bswap16(v) : v;
}

LZ_INLINE uint32_t lz_load_le32(const uint8_t *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return LZ_BIG_ENDIAN ? __builtin_bswap32(v) : v;
}

LZ_INLINE uint64_t lz_load_le64(const uint8_t *p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return LZ_BIG_ENDIAN ? __builtin_bswap64(v) : v;
}

LZ_INLINE void lz_store_le16(uint8_t *p, uint16_t v) {
  if (LZ_BIG_ENDIAN) v = __builtin_bswap16(v);
  memcpy(p, &v, 2);
}

LZ_INLINE void lz_store_le32(uint8_t *p, uint32_t v) {
  if (LZ_BIG_ENDIAN) v = __builtin_bswap32(v);
  memcpy(p, &v, 4);
}

LZ_INLINE void lz_store_le64(uint8_t *p, uint64_t v) {
  if (LZ_BIG_ENDIAN) v = __builtin_bswap64(v);
  memcpy(p, &v, 8);
}

/* [lz_first_diff x] is the index of the first byte that differs in two
   little-endian words, given their XOR, which is not 0. */
LZ_INLINE unsigned lz_first_diff(uint64_t x) {
  return (unsigned)__builtin_ctzll(x) >> 3;
}

/* Big-endian */

LZ_INLINE uint64_t lz_load_be64(const uint8_t *p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return LZ_BIG_ENDIAN ? v : __builtin_bswap64(v);
}

LZ_INLINE void lz_store_be32(uint8_t *p, uint32_t v) {
  if (!LZ_BIG_ENDIAN) v = __builtin_bswap32(v);
  memcpy(p, &v, 4);
}

#endif
