/* TIFF's LZW (TIFF 6.0, section 13): codes of 9 to 12 bits, most
   significant bit first, each naming a string of bytes. Codes 0 to 255
   are the bytes themselves, 256 is ClearCode, 257 EndOfInformation, and
   each code read after the first one since a ClearCode adds an entry to
   the table, numbered from 258: the string of the code before it and the
   first byte of its own.

   Those bytes follow each other in the output: the code before wrote its
   string, and this code's string begins right after it. So the table is
   the place in the output where each code since the ClearCode began to
   write, [at[FIRST]] for the first:

     output    | string of a code | string of the next | ...
               at[e]              at[e + 1]            at[e + 2]

   Entry [e] is the bytes from [at[e]] to [at[e + 1]], that one included,
   and a code above 257 is a copy from earlier output, as a match is in
   deflate. The entry that the code being read completes is one of them
   (the section's "else" branch): its last byte is the first that the code
   writes.

   A code is as wide as the number of the place it writes at: 9 bits up to
   511, 10 from 512. The section states it by entries, one behind the
   places: the decoder switches to 10 bits "as soon as string #510 is
   stored", that is, once place 511 completes it.

   An error is at the byte that holds the first bit of the code at
   fault, or at the input's end when it ends inside a code. */

#include <string.h>

#include "byteorder.h"
#include "copy.h"
#include "lzw.h"

/* Codes (section 13) */

#define CLEAR 256
#define EOI 257
#define FIRST 258

/* "our table can have at most 4096 entries" */
#define ENTRIES 4096

/* The width of the code that writes at place [e], "arbitrarily" at most
   12 bits. */
static inline unsigned width(unsigned e) {
  return e < 512 ? 9 : e < 1024 ? 10 : e < 2048 ? 11 : 12;
}

/* [peek src len bit w code] sets [code] to the [w] bits of [src] from bit
   [bit], the first bit the most significant of byte 0, and is false when
   [src] ends before them. */
static inline bool peek(const uint8_t *src, size_t len, size_t bit,
                        unsigned w, uint32_t *code) {
  size_t byte = bit >> 3;
  uint64_t v;
  if (len >= 8 && byte <= len - 8) v = lz_load_be64(src + byte);
  else {
    if (bit + w > (uint64_t)len * 8) return false;
    v = 0;
    for (size_t i = 0; i < 8 && byte + i < len; i++)
      v |= (uint64_t)src[byte + i] << (56 - 8 * i);
  }
  *code = (uint32_t)((v << (bit & 7)) >> (64 - w));
  return true;
}

enum lz_status lz_lzw_decode(struct lz_io *io, struct lz_error *err) {
  const uint8_t *src = io->src;
  size_t len = io->src_len, cap = io->dst_cap;
  uint8_t *dst = io->dst;

  /* ClearCode written least significant bit first sets byte 1's low bit
     after a zero byte, where the most significant bit first sets byte 0's
     high bit. */
  if (len >= 2 && src[0] == 0 && (src[1] & 1))
    return lz_fail(err, LZ_UNSUPPORTED, 0,
                   "codes least significant bit first");

  uint32_t code;
  if (!peek(src, len, 0, 9, &code))
    return lz_truncated(err, io);
  if (code != CLEAR)
    return lz_malformed(err, 0, "the first code is not ClearCode");

  /* The table, and the place [e] the next code writes at. */
  size_t at[ENTRIES + 1];
  unsigned e = FIRST;
  size_t bit = 9, op = 0;

  for (;;) {
    size_t ip = bit >> 3;
    /* Work is input taken and output written, so that a run of ClearCodes,
       which write nothing, reports too. */
    if (ip + op - io->work->done >= LZ_WORK_SPAN)
      lz_report(io, src + ip, dst + op);
    if (!peek(src, len, bit, width(e), &code)) return lz_truncated(err, io);
    bit += width(e);

    if (code == CLEAR) {
      e = FIRST;
      continue;
    }
    if (code == EOI) break;
    if (code >= e) return lz_malformed(err, ip, "invalid code");
    /* Before the room: no larger [dst] lets the decode go on. */
    if (e > ENTRIES) return lz_malformed(err, ip, "the table is full");

    at[e++] = op;
    if (code < CLEAR) {
      if (op == cap) return lz_too_long(err, ip);
      dst[op++] = (uint8_t)code;
      continue;
    }
    /* The entry's first [n] bytes end at or before [op], where the copy
       writes. The last may be the first byte it writes. The copy of 16
       bytes stays inside [dst]. */
    const uint8_t *from = dst + at[code];
    size_t n = at[code + 1] - at[code];
    if (n >= cap - op) return lz_too_long(err, ip);
    if (n <= 16 && cap - op >= 16) {
      lz_copy8(dst + op, from);
      lz_copy8(dst + op + 8, from + 8);
    } else {
      memcpy(dst + op, from, n);
    }
    dst[op + n] = from[n];
    op += n + 1;
  }
  io->consumed = (bit + 7) >> 3;
  io->produced = op;
  return LZ_DONE;
}
