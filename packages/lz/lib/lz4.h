/* LZ4 blocks and frames, both read to the input's end: [consumed] is
   [src_len]. */

#ifndef LZ_LZ4_H
#define LZ_LZ4_H

#include "lz.h"

enum lz_status lz_lz4_block_decode(struct lz_io *io, struct lz_error *err);
enum lz_status lz_lz4_block_encode(struct lz_io *io);
size_t lz_lz4_block_bound(size_t n);

/* Decodes every frame of [src], skippable frames among them. A byte that
   begins no frame is LZ_MALFORMED, a cut magic number LZ_TRUNCATED. */
enum lz_status lz_lz4_frame_decode(struct lz_io *io, struct lz_error *err);
enum lz_status lz_lz4_frame_encode(struct lz_io *io);
size_t lz_lz4_frame_bound(size_t n);

#endif
