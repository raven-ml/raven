/* LZF blocks, which end with their input: [consumed] is [src_len]. */

#ifndef LZ_LZF_H
#define LZ_LZF_H

#include "lz.h"

enum lz_status lz_lzf_decode(struct lz_io *io, struct lz_error *err);

#endif
