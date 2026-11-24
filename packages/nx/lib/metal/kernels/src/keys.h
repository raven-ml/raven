/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* Keys: an element's bits as an unsigned integer in the contract's order,
   which sorts order elements by and scatters take extremes by.

   An unsigned integer keys its bits; a signed one its bits with the sign
   flipped; a boolean 1 where not zero; a float its bits with every bit
   flipped where the sign is set and the sign flipped elsewhere, so -0
   sits below +0, and every NaN, a magnitude past [nan_abs], [kmask],
   above +inf and equal; a complex number its real part's key above its
   imaginary part's, [kmask] where either is a NaN. A descending key is
   the ascending one xored with [dmask]: its complement within the key's
   bytes, so a NaN keys [kmask] ^ [dmask], all ones for a [kmask] of 0.

   The format is a launch's words, those kernels.h's NX_KEY_* name, which
   a sort's and a scatter's parameters each hold as fields of these names:
   the same for every element, so the branches below are uniform. */

#ifndef NX_METAL_KEYS_H
#define NX_METAL_KEYS_H

/* A key's words, in kernels.h's order. */
struct key_words {
  ulong kind;
  ulong ebits;
  ulong kbytes;
  ulong nan_abs;
  ulong kmask;
  ulong flip;
  ulong flip_signed;
  ulong dmask_lo;
  ulong dmask_hi;
};

NX_FIELD(key_words, kind, NX_KEY_KIND);
NX_FIELD(key_words, ebits, NX_KEY_EBITS);
NX_FIELD(key_words, kbytes, NX_KEY_KBYTES);
NX_FIELD(key_words, nan_abs, NX_KEY_NAN_ABS);
NX_FIELD(key_words, kmask, NX_KEY_KMASK);
NX_FIELD(key_words, flip, NX_KEY_FLIP);
NX_FIELD(key_words, flip_signed, NX_KEY_FLIP_SIGNED);
NX_FIELD(key_words, dmask_lo, NX_KEY_DMASK_LO);
NX_FIELD(key_words, dmask_hi, NX_KEY_DMASK_HI);
NX_SIZE(key_words, NX_KEY_WORDS);

static inline bool fnan32(uint b, uint nan_abs) {
  return (b & 0x7FFFFFFFu) > nan_abs;
}
static inline uint fkey32(uint b) {
  return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}
static inline bool fnan64(ulong b, ulong nan_abs) {
  return (b & 0x7FFFFFFFFFFFFFFFul) > nan_abs;
}
static inline ulong fkey64(ulong b) {
  return (b >> 63) != 0 ? ~b : b | (1ul << 63);
}

/* A real element's key is its bits xored with [flip_signed] where its
   sign is set and [flip] where not, or [kmask] where its magnitude is past
   [nan_abs]: the flips are the sign and all ones for a float, the sign
   twice for a signed integer, zero for the others, and [nan_abs] all ones
   for every non-float. A boolean's bits are first 1 where not zero. [W]
   is the parameters that hold the key's words. */
template <typename W>
static inline uint key_of(constant W &w, uint b) {
  if (w.kind == NX_SORT_BOOL) b = b != 0 ? 1u : 0u;
  const uint sign = 1u << (uint(w.ebits) - 1);
  const uint k = (b & ~sign) > uint(w.nan_abs)
                     ? uint(w.kmask)
                     : b ^ ((b & sign) != 0 ? uint(w.flip_signed) : uint(w.flip));
  return k ^ uint(w.dmask_lo);
}

template <typename W>
static inline ulong key_of(constant W &w, ulong b) {
  ulong k;
  if (w.kind == NX_SORT_COMPLEX) {
    const uint re = uint(b), im = uint(b >> 32), nan = uint(w.nan_abs);
    k = fnan32(re, nan) || fnan32(im, nan)
            ? w.kmask
            : ulong(fkey32(re)) << 32 | ulong(fkey32(im));
  } else {
    const ulong sign = 1ul << 63;
    k = (b & ~sign) > w.nan_abs ? w.kmask
                                : b ^ ((b & sign) != 0 ? w.flip_signed : w.flip);
  }
  return k ^ w.dmask_lo;
}

#endif
