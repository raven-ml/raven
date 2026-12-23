/* Zstandard frames (RFC 8878 section 3.1): the stream's stages, frame
   headers, blocks and the window.

   The input is read in units: a magic number, a frame header descriptor,
   the rest of the header, a block header, a block, a checksum. A unit the
   input holds whole is read in place; in a stream, one that arrives in
   pieces is gathered first, in [unit] or, for a block, in [in], on every
   step, the last included. A unit is checked once it is whole, so that
   the same bytes fail with the same error however they are sliced. An
   error is at the first byte of the field it refuses.

   The whole-buffer decode writes each block straight into the
   destination, which is the window. A streaming decoder writes each block
   straight into its buffer (lz.h), where the step's run gathers blocks
   while the next one fits in it:

     buffer  [ frame output | run: blocks ... | ... | earlier segment | ]
              0 after a wrap  [run]   [produced]             [ext_end]

   The buffer holds the window, a run and twice the slack. When a step's
   run would pass its end, the run goes back to the start and the bytes
   before become the earlier segment, still in place behind the new
   output: at least a window of history stays readable while the new
   output and its slack overwrite the segment's start. */

#include "zstd_dec.h"

/* A streaming decoder's run (lz.h): the blocks a step writes, of at most
   this many bytes. A block decodes whole, and a compressed block's output
   is known only once decoded, so a step places one only while the run
   has room for the largest. With room for two, a step ends only once its
   run holds at least a block's maximum, however small its blocks. */
#define LZ_ZSTD_RUN (256 * 1024)
_Static_assert(LZ_ZSTD_RUN >= 2 * LZ_ZSTD_BLOCK_MAX, "a run holds two blocks");

enum stage { MAGIC, DESCRIPTOR, HEADER, START, BLOCK_HEADER, PLACE, BLOCK,
             CHECKSUM, END, SKIP_SIZE, SKIP };

static const char bad_magic[] = "Magic_Number of no frame";
static const char reserved[] = "reserved Frame_Header_Descriptor bit";
static const char dictionary[] = "Dictionary_ID names a dictionary";
static const char too_wide[] = "Window_Size above the decoder's limit";
static const char bad_type[] = "reserved Block_Type";
static const char too_large[] = "Block_Size above Block_Maximum_Size";
static const char bad_size[] = "Frame_Content_Size not the frame's size";
static const char bad_check[] = "Content_Checksum mismatch";

/* Section 3.1.1 and 3.1.2: [0x28 0xB5 0x2F 0xFD] begins a frame,
   [0x5? 0x2A 0x4D 0x18] a skippable frame. [begins v n] is whether one of
   them begins with the [n] bytes [v], little-endian, at most 4. */
static bool begins(uint64_t v, size_t n) {
  uint64_t mask = (1ull << (8 * n)) - 1;
  return ((v ^ FRAME_MAGIC) & mask) == 0 ||
         ((v ^ SKIP_MAGIC) & mask & ~0xFull) == 0;
}

void lz_zstd_dec_init(struct lz_zstd_dec *st, uint64_t window_max,
                      bool stream) {
  st->window_max = window_max;
  st->stream = stream;
  for (int i = 0; i < 3; i++) st->tables[i].built = false;
  st->in = NULL;
  st->lits = NULL;
  st->cap = 0;
  lz_zstd_dec_reset(st);
}

void lz_zstd_dec_reset(struct lz_zstd_dec *st) {
  st->stage = MAGIC;
  st->total = 0;
  st->have = 0;
}

void lz_zstd_dec_free(struct lz_zstd_dec *st) {
  lz_free(st->in);
  lz_free(st->lits);
  st->in = NULL;
  st->lits = NULL;
  st->cap = 0;
}

size_t lz_zstd_dec_held(const struct lz_zstd_dec *st) {
  return st->lits ? 2 * st->cap + LZ_ZSTD_SLACK : 0;
}

/* Errors and positions */

/* [here st io] is the stream offset of the next input byte. */
static uint64_t here(const struct lz_zstd_dec *st, const struct lz_io *io) {
  return st->total + io->consumed;
}

/* [fail st err kind pos msg] reports an error at the byte at stream
   offset [pos], relative to the call's input. */
static enum lz_status fail(const struct lz_zstd_dec *st, struct lz_error *err,
                           int kind, uint64_t pos, const char *msg) {
  return lz_fail(err, kind, (int64_t)(pos - st->total), msg);
}

/* [take st io n buf p] points [*p] at the next [n] bytes of the stream:
   in place when the input holds them and none is gathered, else, in a
   stream, gathered into [buf] across calls. It is false while they are
   not all there; a stream has then consumed all the input. The
   whole-buffer decode, whose input is all there is, gathers nothing. */
static bool take(struct lz_zstd_dec *st, struct lz_io *io, size_t n,
                 uint8_t *buf, const uint8_t **p) {
  size_t avail = io->src_len - io->consumed;
  if (st->have == 0 && avail >= n) {
    *p = io->src + io->consumed;
    io->consumed += n;
    return true;
  }
  if (!st->stream) return false;
  size_t k = n - st->have < avail ? n - st->have : avail;
  memcpy(buf + st->have, io->src + io->consumed, k);
  st->have += k;
  io->consumed += k;
  if (st->have < n) return false;
  st->have = 0;
  *p = buf;
  return true;
}

/* The input ran out inside a unit: the end of the stream when [final]. */
static enum lz_status starved(struct lz_io *io, bool final,
                              struct lz_error *err) {
  if (final) return lz_truncated(err, io);
  return LZ_NEED_INPUT;
}

/* Frames */

/* Section 3.1.1.1.1: the sizes of the fields the descriptor announces. */
static const uint8_t did_sizes[4] = {0, 1, 2, 4};

static bool single(uint8_t d) { return (d >> 5) & 1; }

static size_t fcs_size(uint8_t d) {
  static const uint8_t sizes[4] = {0, 2, 4, 8};
  return single(d) && d >> 6 == 0 ? 1 : sizes[d >> 6];
}

static size_t header_size(uint8_t d) {
  return (single(d) ? 0 : 1) + did_sizes[d & 3] + fcs_size(d);
}

/* Section 3.1.1.1: the header after its descriptor [d], at [h]. */
static enum lz_status frame(struct lz_zstd_dec *st, uint8_t d,
                            const uint8_t *h, struct lz_error *err) {
  uint64_t at = st->frame_at + 5;
  uint64_t window = 0;
  if (!single(d)) {
    unsigned exponent = h[0] >> 3, mantissa = h[0] & 7;
    uint64_t base = 1ull << (10 + exponent);
    window = base + (base >> 3) * mantissa;
    if (window > st->window_max)
      return fail(st, err, LZ_UNSUPPORTED, at, too_wide);
    h++;
    at++;
  }
  size_t did = did_sizes[d & 3];
  if (lz_le(h, did) != 0) return fail(st, err, LZ_UNSUPPORTED, at, dictionary);
  h += did;
  at += did;
  size_t fcs = fcs_size(d);
  st->sized = fcs > 0;
  st->fcs_at = at;
  st->content_size = lz_le(h, fcs) + (fcs == 2 ? 256 : 0);
  if (single(d)) {
    window = st->content_size;
    if (window > st->window_max)
      return fail(st, err, LZ_UNSUPPORTED, at, too_wide);
  }

  st->window = window;
  st->block_max = window < LZ_ZSTD_BLOCK_MAX ? (uint32_t)window
                                             : LZ_ZSTD_BLOCK_MAX;
  st->checked = (d >> 2) & 1;
  st->produced = 0;
  st->rep[0] = 1;
  st->rep[1] = 4;
  st->rep[2] = 8;
  st->huf = 0;
  for (int i = 0; i < 3; i++) st->tables[i].cells = NULL;
  if (st->checked) lz_xxh64_init(&st->hash, 0);
  if (!st->stream) return LZ_DONE;

  /* A block's bytes and its literals are at most Block_Maximum_Size
     (section 3.1.1.2.4), so the gathered block and the literals are
     sized to the frame's, and grow for a later frame that allows more: a
     frame with a 64 KiB window holds 64 KiB of each. The block a frame
     allows none of is never gathered; the literals keep their slack for
     the wide copies. */
  size_t cap = st->block_max;
  if (st->lits != NULL && cap <= st->cap) return LZ_DONE;
  lz_zstd_dec_free(st);
  st->in = cap > 0 ? lz_alloc(cap) : NULL;
  st->lits = lz_alloc(cap + LZ_ZSTD_SLACK);
  if ((cap > 0 && st->in == NULL) || st->lits == NULL) {
    lz_zstd_dec_free(st);
    return lz_fail(err, LZ_NOMEM, 0, NULL);
  }
  st->cap = cap;
  return LZ_DONE;
}

/* [need st] is the buffer a streaming decoder needs for the frame: its
   window, or its content when that is smaller, a run and twice the
   slack. */
static size_t need(const struct lz_zstd_dec *st) {
  uint64_t hist = st->sized && st->content_size < st->window
                      ? st->content_size
                      : st->window;
  return (size_t)hist + LZ_ZSTD_RUN + 2 * LZ_ZSTD_SLACK;
}

/* [place st io] gives a stream's block, its header read, its place. It is
   false when the block might pass the step's run, which then ends, holding
   at least a block's maximum. An empty run that leaves less than a run and
   the slack before the buffer's end goes back to its start, and the bytes
   behind become the window's earlier segment: more than the window and the
   slack, by the buffer's size ([need]). */
static bool place(struct lz_zstd_dec *st, struct lz_io *io) {
  size_t pos = io->produced;
  size_t size = st->block_type == BLOCK_COMPRESSED ? st->block_max
                                                   : st->block_size;
  if (pos > io->run)
    return pos - io->run + size <= LZ_ZSTD_RUN &&
           pos + size + LZ_ZSTD_SLACK <= io->dst_cap;
  if (pos + LZ_ZSTD_RUN + LZ_ZSTD_SLACK > io->dst_cap) {
    st->ext = pos - st->seg;
    st->ext_end = pos;
    st->seg = 0;
    io->produced = 0;
    io->run = 0;
  }
  return true;
}

/* Blocks */

/* [block st io final out n err] reads the block whose header was read and
   writes it at [out->op]; [*n] is its output size. Output the block asks
   for and the destination lacks is Too_long at the block's header. */
static enum lz_status block(struct lz_zstd_dec *st, struct lz_io *io,
                            bool final, const struct lz_zstd_out *out,
                            size_t *n, struct lz_error *err) {
  const uint8_t *p;
  size_t size = st->block_size;

  if (st->block_type != BLOCK_COMPRESSED) {
    /* A stream gathers a raw block where it goes. */
    bool rle = st->block_type == BLOCK_RLE;
    if (!take(st, io, rle ? 1 : size, rle ? st->unit : out->op, &p))
      return starved(io, final, err);
    if (size > (size_t)(out->end - out->op))
      return fail(st, err, LZ_TOO_LONG, st->block_at, NULL);
    if (rle)
      memset(out->op, p[0], size);
    else if (p != out->op)
      memcpy(out->op, p, size);
    *n = size;
    return LZ_DONE;
  }

  if (!take(st, io, size, st->in, &p)) return starved(io, final, err);
  uint64_t content = here(st, io) - size;
  struct lz_zstd_fail f;
  struct lz_zstd_lits l;
  long k = lz_zstd_literals(st, p, size, out, &l, &f);
  if (k >= 0)
    k = lz_zstd_sequences(st, p + k, size - (size_t)k, &l, out, &f);
  if (k < 0) {
    if (f.kind == LZ_TOO_LONG)
      return fail(st, err, LZ_TOO_LONG, st->block_at, NULL);
    /* An element with no byte in the block is at the block's last. */
    ptrdiff_t at = f.at - p;
    if (at == (ptrdiff_t)size) at--;
    return fail(st, err, LZ_MALFORMED, content + (uint64_t)at, f.msg);
  }
  *n = (size_t)k;
  return LZ_DONE;
}

/* [fits st total] is whether [total] bytes, the frame's output after the
   current block, keep to the declared content size. */
static bool fits(const struct lz_zstd_dec *st, uint64_t total) {
  return total <= st->content_size && (!st->last || total == st->content_size);
}

/* A block's work is reported before the next block's header (lz.h),
   once there is TELL_MIN of it, so that a stream of small blocks does
   not pay a report for each: [told] is the input taken at the last
   report, [wrote] the output written since. */
#define TELL_MIN 4096

static enum lz_status step(struct lz_zstd_dec *st, struct lz_io *io,
                           bool final, struct lz_error *err) {
  const uint8_t *p;
  size_t told = io->consumed, wrote = 0;
  for (;;) {
    switch (st->stage) {
    case MAGIC: {
      /* Bytes no magic number begins with end the stream: no frame
         begins at the first of them. */
      size_t avail = io->src_len - io->consumed;
      size_t n = st->have, k = 4 - n < avail ? 4 - n : avail;
      uint64_t v = lz_le(st->unit, n);
      v |= lz_le(io->src + io->consumed, k) << (8 * n);
      st->frame_at = here(st, io) - n;
      if (!begins(v, n + k))
        return fail(st, err, LZ_MALFORMED, st->frame_at, bad_magic);
      if (!take(st, io, 4, st->unit, &p)) return starved(io, final, err);
      st->stage = v == FRAME_MAGIC ? DESCRIPTOR : SKIP_SIZE;
      break;
    }

    case DESCRIPTOR:
      if (!take(st, io, 1, st->unit + 4, &p)) return starved(io, final, err);
      if (p[0] & 0x08)
        return fail(st, err, LZ_MALFORMED, st->frame_at + 4, reserved);
      st->unit[4] = p[0];
      st->stage = HEADER;
      break;

    case HEADER: {
      uint8_t d = st->unit[4];
      if (!take(st, io, header_size(d), st->unit + 5, &p))
        return starved(io, final, err);
      enum lz_status s = frame(st, d, p, err);
      if (s == LZ_ERROR) return s;
      st->stage = START;
      break;
    }

    case START:
      if (st->stream && io->dst_cap < need(st)) {
        io->need = need(st);
        return LZ_NEED_BUFFER;
      }
      /* The frame's output goes on from the last one's. */
      st->seg = io->produced;
      st->ext = 0;
      st->ext_end = 0;
      st->stage = BLOCK_HEADER;
      break;

    case BLOCK_HEADER: {
      st->block_at = here(st, io) - st->have;
      size_t work = io->consumed - told + wrote;
      if (work >= TELL_MIN) {
        lz_did(io->work, work);
        told = io->consumed;
        wrote = 0;
      }
      if (!take(st, io, 3, st->unit, &p)) return starved(io, final, err);
      uint32_t h = (uint32_t)lz_le(p, 3);
      st->last = h & 1;
      st->block_type = (h >> 1) & 3;
      st->block_size = h >> 3;
      /* Every field begins in the header's first byte. A raw or RLE
         block states its output: past or short of the content size, it
         makes Frame_Content_Size wrong. */
      if (st->block_type == BLOCK_RESERVED)
        return fail(st, err, LZ_MALFORMED, st->block_at, bad_type);
      if (st->block_size > st->block_max)
        return fail(st, err, LZ_MALFORMED, st->block_at, too_large);
      if (st->sized && st->block_type != BLOCK_COMPRESSED &&
          !fits(st, st->produced + st->block_size))
        return fail(st, err, LZ_MALFORMED, st->fcs_at, bad_size);
      st->stage = PLACE;
      break;
    }

    case PLACE:
      if (st->stream && !place(st, io)) return LZ_NEED_OUTPUT;
      st->stage = BLOCK;
      break;

    case BLOCK: {
      struct lz_zstd_out out = {
          .base = io->dst + st->seg,
          .op = io->dst + io->produced,
          .end = io->dst + io->dst_cap,
          .ext_end = io->dst + st->ext_end,
          .ext = st->ext,
          .window = st->window,
          .block_max = st->block_max,
      };
      size_t n;
      enum lz_status s = block(st, io, final, &out, &n, err);
      if (s != LZ_DONE) return s;
      if (st->checked) lz_xxh64_update(&st->hash, out.op, n);
      st->produced += n;
      io->produced += n;
      wrote += n;
      if (st->sized && !fits(st, st->produced))
        return fail(st, err, LZ_MALFORMED, st->fcs_at, bad_size);
      st->stage = !st->last ? BLOCK_HEADER : st->checked ? CHECKSUM : END;
      break;
    }

    case CHECKSUM:
      if (!take(st, io, 4, st->unit, &p)) return starved(io, final, err);
      if (lz_load_le32(p) != (uint32_t)lz_xxh64_digest(&st->hash))
        return fail(st, err, LZ_MALFORMED, here(st, io) - 4, bad_check);
      st->stage = END;
      break;

    case END:
      st->stage = MAGIC;
      return LZ_DONE;

    case SKIP_SIZE:
      if (!take(st, io, 4, st->unit, &p)) return starved(io, final, err);
      st->skip = lz_load_le32(p);
      st->stage = SKIP;
      break;

    case SKIP: {
      size_t avail = io->src_len - io->consumed;
      size_t k = st->skip < avail ? (size_t)st->skip : avail;
      io->consumed += k;
      st->skip -= k;
      if (st->skip > 0) return starved(io, final, err);
      st->stage = END;
      break;
    }
    }
  }
}

enum lz_status lz_zstd_decode(struct lz_zstd_dec *st, struct lz_io *io,
                              bool final, struct lz_error *err) {
  enum lz_status s = step(st, io, final, err);
  st->total += io->consumed;
  return s;
}
