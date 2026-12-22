/* TIFF's LZW. The decoder reads [src] up to the byte that holds
   EndOfInformation's last bit, and sets [consumed] past it. Its table
   takes 40 KiB of stack. */

#ifndef LZ_LZW_H
#define LZ_LZW_H

#include "lz.h"

enum lz_status lz_lzw_decode(struct lz_io *io, struct lz_error *err);

#endif
