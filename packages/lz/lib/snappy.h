/* Snappy blocks, which end with their input: [consumed] is [src_len]. The
   encoder takes at most 2^32 - 1 bytes, the largest length a preamble
   states: the caller checks it. */

#ifndef LZ_SNAPPY_H
#define LZ_SNAPPY_H

#include "lz.h"

enum lz_status lz_snappy_decode(struct lz_io *io, struct lz_error *err);
enum lz_status lz_snappy_encode(struct lz_io *io);
size_t lz_snappy_bound(size_t n);

#endif
