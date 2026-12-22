/* Zstandard (RFC 8878): frames and skippable frames. The entries follow
   lz.h's contract. */

#ifndef LZ_ZSTD_H
#define LZ_ZSTD_H

#include "checksum.h"
#include "lz.h"

/* A cell of an FSE decoding table (RFC 8878 section 4.1): the state's
   symbol, as the baseline and extra bits of its code, and how to reach the
   next state. */
struct lz_zstd_cell {
  uint16_t next;
  uint8_t bits;
  uint8_t extra;
  uint32_t base;
};

/* A sequence field's decoding table: 1 << [log] [cells], which are [own],
   a block's, or [dflt], the predefined ones, or NULL before the frame's
   first. [dflt] is [built] at its first use and serves every frame. */
struct lz_zstd_table {
  const struct lz_zstd_cell *cells;
  unsigned log;
  bool built;
  struct lz_zstd_cell own[512], dflt[64];
};

/* The decoder of one stream of frames. The whole-buffer decode keeps it on
   the stub's stack, which bounds its size (about 26 KiB), and allocates
   nothing: the destination is the window and holds each block's literals
   just past what the block may write, or at its own end when it has less
   room. A streaming decoder writes into the buffer the stubs lend it
   (lz.h), asking for a larger one when a frame header fixes a larger
   window, and allocates [in], where a block that arrives in pieces is
   gathered, and [lits], a block's literals; reset keeps both. */
struct lz_zstd_dec {
  uint64_t window_max;
  bool stream;

  /* Where the decoder is in the stream, in input bytes since the last
     reset, and the bytes of the current header gathered in [unit]. */
  int stage;
  uint64_t total;
  uint64_t call;
  size_t have;
  uint8_t unit[24];

  /* The frame: its start, Window_Size, declared content size and where
     its field begins, block limit, the output so far and the running
     content checksum. */
  uint64_t frame_at;
  uint64_t window;
  uint64_t content_size;
  uint64_t fcs_at;
  bool sized;
  bool checked;
  uint32_t block_max;
  uint64_t produced;
  struct lz_xxh64 hash;

  /* The block being read, or the skippable frame's bytes left, and
     whether the block has its place in the output. */
  uint64_t block_at;
  uint32_t block_size;
  uint8_t block_type;
  bool placed;
  bool last;
  uint64_t skip;

  /* What a compressed block inherits from the previous ones of its frame:
     the repeat offsets, the Huffman table and the tables of the literals
     lengths, the offsets and the match lengths, in that order. */
  uint64_t rep[3];
  uint8_t huf; /* literals a cell of its table gives: 1, up to 2, 0 for none */
  struct lz_zstd_table tables[3];
  uint16_t huf1[2048];
  uint32_t huf2[2048];

  /* Where the frame's output in this segment of the buffer begins, set
     at its first block ([fresh] until then); the end of the window's
     earlier segment and the frame's bytes before it; and, streaming only,
     the gathered block and the literals, and the block size they hold. */
  bool fresh;
  size_t seg;
  size_t ext_end;
  size_t ext;
  uint8_t *in;
  uint8_t *lits;
  size_t cap;
};

/* [window_max] bounds the window a frame may declare; a frame above it is
   LZ_UNSUPPORTED at the field that declares it. */
void lz_zstd_dec_init(struct lz_zstd_dec *st, uint64_t window_max,
                      bool stream);
void lz_zstd_dec_reset(struct lz_zstd_dec *st);
void lz_zstd_dec_free(struct lz_zstd_dec *st);

/* [lz_zstd_dec_held st] is the bytes [st] holds outside the OCaml heap,
   for the collector's accounting: none before a stream's first frame
   header, then twice the largest block its frames allow and the literals'
   slack, at most 256 KiB and 32 bytes. */
size_t lz_zstd_dec_held(const struct lz_zstd_dec *st);
enum lz_status lz_zstd_decode(struct lz_zstd_dec *st, struct lz_io *io,
                              bool final, struct lz_error *err);

#endif
