/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The rows of the kinds of one, two and three operands and of fills, and
   what computing each kind costs.

   A row loads each operand's element into its compute type, computes the
   kind as nx_kinds.h does, and stores the result in the destination's
   dtype: 8- and 16-bit integers compute in the 32-bit type of their
   signedness and wrap on the store, booleans compute in uint32 from 0 or 1.
   A row whose destination is contiguous and whose operands are contiguous
   or one repeated element, as a broadcast operand or a program's constant
   is, takes a loop the compiler vectorises, the transcendental kinds'
   polynomials included. A row whose operands each repeat one element
   computes its one value once and stores it along the row, where a scalar
   loop took about 24 instructions an element on fudge: a Where of two
   repeated values, as the derivative of a maximum takes, was an eighth of
   eager attention's backward. Rows exist at the carriers alone (cpu.h):
   apply.c runs a narrow or sub-byte dtype's kinds at its carrier's rows,
   but a narrow float's fma, which rounds to odd there. */

#include "cpu.h"

#include <string.h>

#include "nx_kinds.h"

/* A kind's row, with every function it calls inlined: gcc otherwise calls
   a long kind, as erf, threefry or pow, out of its loop, which then runs
   one element at a time. */
#define ROW static __attribute__((flatten)) void

/* A row of [F] over one operand of the type [T], loaded by [LD]. */
#define UN(NAME, T, LD, F)                                                   \
  ROW NAME(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,            \
           int64_t sx) {                                                     \
    T *d = (T *)d_;                                                          \
    const T *x = (const T *)x_;                                              \
    if (sd == 1 && sx == 1)                                                  \
      for (int64_t i = 0; i < n; i++) d[i] = F(LD(x[i]));                    \
    else if (sd == 1 && sx == 0) {                                           \
      T v = F(LD(x[0]));                                                     \
      for (int64_t i = 0; i < n; i++) d[i] = v;                              \
    } else                                                                   \
      for (int64_t i = 0; i < n; i++) d[i * sd] = F(LD(x[i * sx]));          \
  }

/* Elements of a piece of a row that splits its kind's range, a multiple
   of eight. */
#define PIECE 256

/* A kind with a near function, as nx_kinds.h says a vector loop computes
   it: a piece with no lane past the test [BIG] runs the near function on
   every lane, a piece with one runs the kind. Both loops vectorise but the
   trigonometric kinds', which branch. Each piece is tested before it is
   written, so a destination that is its operand reads every element
   first. */
#define NEAR(K, S, T, BIG)                                                   \
  ROW K##_##S(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,         \
              int64_t sx) {                                                  \
    T *d = (T *)d_;                                                          \
    const T *x = (const T *)x_;                                              \
    if (sd == 1 && sx == 0) {                                                \
      T v = nx_##K##_##S(x[0]);                                              \
      for (int64_t i = 0; i < n; i++) d[i] = v;                              \
      return;                                                                \
    }                                                                        \
    if (sd != 1 || sx != 1) {                                                \
      for (int64_t i = 0; i < n; i++) d[i * sd] = nx_##K##_##S(x[i * sx]);   \
      return;                                                                \
    }                                                                        \
    for (int64_t b = 0; b < n; b += PIECE) {                                 \
      int64_t e = n - b < PIECE ? n : b + PIECE;                             \
      int big = 0;                                                           \
      for (int64_t i = b; i < e; i++) big |= nx_##BIG##_big_##S(x[i]);       \
      if (big)                                                               \
        for (int64_t i = b; i < e; i++) d[i] = nx_##K##_##S(x[i]);           \
      else                                                                   \
        for (int64_t i = b; i < e; i++) d[i] = nx_##K##_near_##S(x[i]);      \
    }                                                                        \
  }

/* erf at f64 as nx_kinds.h says a vector loop computes it: a piece runs
   the range most of its lanes are in, [NEAR] or [FAR] as [BIG] tells, on
   every lane, and the other range on the others' lanes, gathered into a
   run of their own; both loops vectorise. The gathering reads a flag per
   lane eight at a time and skips eight lanes of the majority at once. The
   others are computed first, from the operand, so that a destination that
   is the operand reads every element before it is written. [F] is the
   scalar kind. */
#define RANGED(NAME, T, BIG, NEAR, FAR, F)                                   \
  ROW NAME(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,            \
           int64_t sx) {                                                     \
    T *d = (T *)d_;                                                          \
    const T *x = (const T *)x_;                                              \
    if (sd == 1 && sx == 0) {                                                \
      T v = F(x[0]);                                                         \
      for (int64_t i = 0; i < n; i++) d[i] = v;                              \
      return;                                                                \
    }                                                                        \
    if (sd != 1 || sx != 1) {                                                \
      for (int64_t i = 0; i < n; i++) d[i * sd] = F(x[i * sx]);              \
      return;                                                                \
    }                                                                        \
    uint8_t big[PIECE];                                                      \
    int idx[PIECE];                                                          \
    T in[PIECE], out[PIECE];                                                 \
    for (int64_t b = 0; b < n; b += PIECE) {                                 \
      int len = n - b < PIECE ? (int)(n - b) : PIECE;                        \
      const T *xb = x + b;                                                   \
      T *db = d + b;                                                         \
      int bigs = 0, m = 0;                                                   \
      for (int i = 0; i < len; i++) {                                        \
        big[i] = (uint8_t)BIG(xb[i]);                                        \
        bigs += big[i];                                                      \
      }                                                                      \
      uint8_t far = 2 * bigs > len;                                          \
      if (bigs != 0 && bigs != len) {                                        \
        uint64_t all = far ? 0x0101010101010101u : 0;                        \
        for (int i = len; i % 8 != 0; i++) big[i] = far;                     \
        for (int j = 0; j < len; j += 8) {                                   \
          uint64_t w;                                                        \
          memcpy(&w, big + j, 8);                                            \
          if (w == all) continue;                                            \
          for (int i = j; i < j + 8 && i < len; i++) {                       \
            idx[m] = i;                                                      \
            in[m] = xb[i];                                                   \
            m += big[i] != far;                                              \
          }                                                                  \
        }                                                                    \
      }                                                                      \
      if (far) {                                                             \
        for (int k = 0; k < m; k++) out[k] = NEAR(in[k]);                    \
        for (int i = 0; i < len; i++) db[i] = FAR(xb[i]);                    \
      } else {                                                               \
        for (int k = 0; k < m; k++) out[k] = FAR(in[k]);                     \
        for (int i = 0; i < len; i++) db[i] = NEAR(xb[i]);                   \
      }                                                                      \
      for (int k = 0; k < m; k++) db[idx[k]] = out[k];                       \
    }                                                                        \
  }

/* The kinds of one operand by nx_kernel.h's code and nx_kinds.h's name: of
   floats, of floats with a near function, of integers. Each applies [X] to
   the code, the name and the arguments that follow [X]; NEAR_KINDS passes
   after the name the prefix of the near function's test. */
#define FLOAT_KINDS1(X, ...)                                                 \
  X(NEG, neg, __VA_ARGS__) X(RECIP, recip, __VA_ARGS__)                      \
  X(ABS, abs, __VA_ARGS__) X(SIGN, sign, __VA_ARGS__)                        \
  X(SQRT, sqrt, __VA_ARGS__) X(EXP2, exp2, __VA_ARGS__)                      \
  X(LOG, log, __VA_ARGS__) X(LOG2, log2, __VA_ARGS__)                        \
  X(LOG1P, log1p, __VA_ARGS__)                                               \
  X(EXPM1, expm1, __VA_ARGS__) X(ASIN, asin, __VA_ARGS__)                    \
  X(ACOS, acos, __VA_ARGS__) X(ATAN, atan, __VA_ARGS__)                      \
  X(SINH, sinh, __VA_ARGS__) X(COSH, cosh, __VA_ARGS__)                      \
  X(TANH, tanh, __VA_ARGS__) X(FLOOR, floor, __VA_ARGS__)                    \
  X(CEIL, ceil, __VA_ARGS__) X(ROUND, round, __VA_ARGS__)                    \
  X(TRUNC, trunc, __VA_ARGS__)
#define NEAR_KINDS(X, ...)                                                   \
  X(SIN, sin, trig, __VA_ARGS__) X(COS, cos, trig, __VA_ARGS__)              \
  X(TAN, tan, trig, __VA_ARGS__) X(EXP, exp, exp, __VA_ARGS__)
#define INT_KINDS1(X, ...)                                                   \
  X(NEG, neg, __VA_ARGS__) X(RECIP, recip, __VA_ARGS__)                      \
  X(ABS, abs, __VA_ARGS__) X(SIGN, sign, __VA_ARGS__)

#define FLOAT1(C, K, S, T) UN(K##_##S, T, , nx_##K##_##S)
#define NEAR1(C, K, B, S, T) NEAR(K, S, T, B)
#define INT1(C, K, D, T, CT, S) UN(K##_##D, T, (CT), nx_##K##_##S)

/* Floor, Ceil, Round and Trunc are the identity on integers: a row per
   width. */
#define IDENT(W, T) UN(ident_##W, T, , )

IDENT(1, uint8_t)
IDENT(2, uint16_t)
IDENT(4, uint32_t)
IDENT(8, uint64_t)

/* Stores [v] along the row of [n] elements of [d], [sd] apart. */
#define SPREAD(v)                                                            \
  if (sd == 1)                                                               \
    for (int64_t i = 0; i < n; i++) d[i] = v;                                \
  else                                                                       \
    for (int64_t i = 0; i < n; i++) d[i * sd] = v

/* The loops of a row of [F] over two operands of the storage type [T],
   loaded by [LD] into the compute type, stored as [R]: both a repeated
   element, the row's one value computed once and stored along it;
   contiguous or one of them a repeated element; or any steps. */
#define LOOPS2(T, R, LD, F)                                                  \
  if (sx == 0 && sy == 0) {                                                  \
    R v = F(LD(x[0]), LD(y[0]));                                             \
    SPREAD(v);                                                               \
  } else if (sd == 1 && sx == 1 && sy == 1)                                  \
    for (int64_t i = 0; i < n; i++) d[i] = F(LD(x[i]), LD(y[i]));            \
  else if (sd == 1 && sx == 1 && sy == 0) {                                  \
    T b = y[0];                                                              \
    for (int64_t i = 0; i < n; i++) d[i] = F(LD(x[i]), LD(b));               \
  } else if (sd == 1 && sx == 0 && sy == 1) {                                \
    T a = x[0];                                                              \
    for (int64_t i = 0; i < n; i++) d[i] = F(LD(a), LD(y[i]));               \
  } else                                                                     \
    for (int64_t i = 0; i < n; i++)                                          \
      d[i * sd] = F(LD(x[i * sx]), LD(y[i * sy]))

/* A row of [F] over two operands of the storage type [T], loaded by [LD]
   into the compute type, stored as [R]. */
#define BIN(NAME, T, R, LD, F)                                               \
  ROW NAME(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,            \
           int64_t sx, const uint8_t *y_, int64_t sy) {                      \
    R *d = (R *)d_;                                                          \
    const T *x = (const T *)x_, *y = (const T *)y_;                          \
    LOOPS2(T, R, LD, F);                                                     \
  }

/* An operand's element at [i] where it steps [S], 1 or 0: its own, or [v],
   the one it repeats, read once. */
#define E3(p, S, v) ((S) ? (p)[i] : (v))

/* The loops of a row of [F] over three operands of the type [T], loaded by
   [LD]: all three a repeated element, the row's one value computed once;
   each contiguous or a repeated element; or any steps. */
#define LOOP3(T, LD, F, SA, SB, SC)                                          \
  else if (sd == 1 && sa == SA && sb == SB && sc == SC) {                    \
    for (int64_t i = 0; i < n; i++)                                          \
      d[i] = (T)F(LD(E3(a, SA, a0)), LD(E3(b, SB, b0)), LD(E3(c, SC, c0)));  \
  }
#define LOOPS3(T, LD, F)                                                     \
  T a0 = a[0], b0 = b[0], c0 = c[0];                                         \
  if (sa == 0 && sb == 0 && sc == 0) {                                       \
    T v = (T)F(LD(a0), LD(b0), LD(c0));                                      \
    SPREAD(v);                                                               \
  }                                                                          \
  LOOP3(T, LD, F, 1, 1, 1)                                                   \
  LOOP3(T, LD, F, 1, 1, 0)                                                   \
  LOOP3(T, LD, F, 1, 0, 1)                                                   \
  LOOP3(T, LD, F, 0, 1, 1)                                                   \
  LOOP3(T, LD, F, 1, 0, 0)                                                   \
  LOOP3(T, LD, F, 0, 1, 0)                                                   \
  LOOP3(T, LD, F, 0, 0, 1)                                                   \
  else for (int64_t i = 0; i < n; i++)                                       \
    d[i * sd] = (T)F(LD(a[i * sa]), LD(b[i * sb]), LD(c[i * sc]))

#define FMA(NAME, T, LD, F)                                                  \
  ROW NAME(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *a_,            \
           int64_t sa, const uint8_t *b_, int64_t sb,                        \
           const uint8_t *c_, int64_t sc) {                                  \
    T *d = (T *)d_;                                                          \
    const T *a = (const T *)a_, *b = (const T *)b_, *c = (const T *)c_;      \
    LOOPS3(T, LD, F);                                                        \
  }

/* The kinds every dtype of a class takes, at the compute suffix [S]. */
#define COMPARES(D, T, LD, S)                                                \
  BIN(equal_##D, T, uint8_t, LD, nx_equal_##S)                               \
  BIN(not_equal_##D, T, uint8_t, LD, nx_not_equal_##S)                       \
  BIN(less_##D, T, uint8_t, LD, nx_less_##S)                                 \
  BIN(less_equal_##D, T, uint8_t, LD, nx_less_equal_##S)                     \
  BIN(maximum_##D, T, T, LD, nx_maximum_##S)                                 \
  BIN(minimum_##D, T, T, LD, nx_minimum_##S)

/* Idiv and Mod of integers by a divisor 2^k repeated along the row, as
   Nx.Rng's are by 2, 2^31 and 2^32, shift and mask, as a compiler divides
   by such a constant: the kind's division is a divide instruction an
   element. A signed quotient rounds toward zero as the kind's does, a
   negative dividend taking 2^k - 1 more before its shift; the remainder is
   what the quotient leaves. Given [v] of the compute type [CT], whose
   unsigned type is [UT], QUO_ and REM_ are the quotient and the remainder,
   signed and unsigned; LOW is 2^k - 1, and NEG all ones for a negative
   [v], else 0. */
#define LOW(CT, UT) ((UT)b - 1)
#define NEG(CT, UT) ((UT)(v >> (8 * sizeof(CT) - 1)))
#define QUO_s(CT, UT) (v + (CT)(NEG(CT, UT) & LOW(CT, UT))) >> k
#define REM_s(CT, UT)                                                        \
  (CT)((UT)v - (((UT)v + (NEG(CT, UT) & LOW(CT, UT))) & ~LOW(CT, UT)))
#define QUO_u(CT, UT) v >> k
#define REM_u(CT, UT) v & LOW(CT, UT)

#define SHIFTED(NAME, T, CT, UT, F, E)                                       \
  ROW NAME(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,            \
           int64_t sx, const uint8_t *y_, int64_t sy) {                      \
    T *d = (T *)d_;                                                          \
    const T *x = (const T *)x_, *y = (const T *)y_;                          \
    CT b = sy == 0 ? (CT)y[0] : 0;                                           \
    if (sd == 1 && sx == 1 && sy == 0 && b > 0 && (b & (b - 1)) == 0) {      \
      int k = 0;                                                             \
      while (((CT)1 << k) != b) k++;                                         \
      for (int64_t i = 0; i < n; i++) {                                      \
        CT v = (CT)x[i];                                                     \
        d[i] = (T)(E(CT, UT));                                               \
      }                                                                      \
      return;                                                                \
    }                                                                        \
    LOOPS2(T, T, (CT), F);                                                   \
  }

#define ARITH(D, T, LD, S)                                                   \
  COMPARES(D, T, LD, S)                                                      \
  BIN(add_##D, T, T, LD, nx_add_##S)                                         \
  BIN(sub_##D, T, T, LD, nx_sub_##S)                                         \
  BIN(mul_##D, T, T, LD, nx_mul_##S)                                         \
  BIN(pow_##D, T, T, LD, nx_pow_##S)                                         \
  FMA(fma_##D, T, LD, nx_fma_##S)

#define FLOATS(D, T, S)                                                      \
  COMPARES(D, T, , S)                                                        \
  BIN(add_##D, T, T, , nx_add_##S)                                           \
  BIN(sub_##D, T, T, , nx_sub_##S)                                           \
  BIN(mul_##D, T, T, , nx_mul_##S)                                           \
  BIN(fdiv_##D, T, T, , nx_fdiv_##S)                                         \
  BIN(mod_##D, T, T, , nx_mod_##S)                                           \
  BIN(pow_##D, T, T, , nx_pow_##S)                                           \
  FMA(fma_##D, T, , nx_fma_##S)                                              \
  BIN(atan2_##D, T, T, , nx_atan2_##S)                                       \
  FLOAT_KINDS1(FLOAT1, S, T)                                                 \
  NEAR_KINDS(NEAR1, S, T)

#define INTS(D, T, CT, UT, S, SIGN)                                          \
  ARITH(D, T, (CT), S)                                                       \
  INT_KINDS1(INT1, D, T, CT, S)                                              \
  SHIFTED(idiv_##D, T, CT, UT, nx_idiv_##S, QUO_##SIGN)                      \
  SHIFTED(mod_##D, T, CT, UT, nx_mod_##S, REM_##SIGN)                        \
  BIN(and_##D, T, T, (CT), nx_and_##S)                                       \
  BIN(or_##D, T, T, (CT), nx_or_##S)                                         \
  BIN(xor_##D, T, T, (CT), nx_xor_##S)

/* The kinds of one operand of complex numbers, as FLOAT_KINDS1's. */
#define COMPLEX_KINDS1(X, ...)                                               \
  X(NEG, neg, __VA_ARGS__) X(RECIP, recip, __VA_ARGS__)                      \
  X(SIGN, sign, __VA_ARGS__) X(SQRT, sqrt, __VA_ARGS__)                      \
  X(EXP, exp, __VA_ARGS__) X(EXP2, exp2, __VA_ARGS__)                        \
  X(LOG, log, __VA_ARGS__) X(LOG2, log2, __VA_ARGS__)                        \
  X(SIN, sin, __VA_ARGS__) X(COS, cos, __VA_ARGS__)                          \
  X(TAN, tan, __VA_ARGS__) X(ASIN, asin, __VA_ARGS__)                        \
  X(ACOS, acos, __VA_ARGS__) X(ATAN, atan, __VA_ARGS__)                      \
  X(SINH, sinh, __VA_ARGS__) X(COSH, cosh, __VA_ARGS__)                      \
  X(TANH, tanh, __VA_ARGS__) X(ASINH, asinh, __VA_ARGS__)                    \
  X(ACOSH, acosh, __VA_ARGS__) X(ATANH, atanh, __VA_ARGS__)

/* Complex numbers take the arithmetic kinds but Mod, and Fdiv. */
#define COMPLEX(D, T)                                                        \
  COMPARES(D, T, , D)                                                        \
  BIN(add_##D, T, T, , nx_add_##D)                                           \
  BIN(sub_##D, T, T, , nx_sub_##D)                                           \
  BIN(mul_##D, T, T, , nx_mul_##D)                                           \
  BIN(fdiv_##D, T, T, , nx_fdiv_##D)                                         \
  BIN(pow_##D, T, T, , nx_pow_##D)                                           \
  COMPLEX_KINDS1(FLOAT1, D, T)

/* A boolean is 1 where its byte is not zero. */
#define BOOL_LD(v) ((uint32_t)((v) != 0))

FLOATS(f32, float, f32)
FLOATS(f64, double, f64)
/* nx_fma_bf16's value as bfloat16 rounds it, without its float64s, which
   took five times as long. fma's [r] is the exact x rounded once, and a
   second rounding errs only where r is halfway between two bfloat16s and x
   is not r. [e] has the sign of x - r there, and r steps to the f32 of odd
   bits on x's side, as nx_fma_bf16's does. Elsewhere e's sign may be wrong,
   and a step crosses no halfway point, whose bits are even. Of several
   NaNs it gives c's, else b's, where fma's choice is the compiler's. */
static inline float fma_to_bf16(float a, float b, float c) {
  float r = nx_fmaf(a, b, c);
  float e = nx_fmaf(a, b, -r) + c;
  int below = e < 0.0f, above = e > 0.0f;
  int toward_zero = (below & (r > 0.0f)) | (above & (r < 0.0f));
  uint32_t u = nx_float_bits(r) - (uint32_t)toward_zero;
  r = nx_bits_float(u | (uint32_t)(below | above));
  r = b == b ? r : b;
  return c == c ? r : c;
}

/* Fma at a narrow float, over its float32 carriers: rounded to odd, so that
   the store rounds once (nx_kinds.h). */
FMA(fma_narrow, float, , nx_fma_narrow)
FMA(fma_bf16, float, , fma_to_bf16)
UN(erf_f32, float, , nx_erf_f32)
RANGED(erf_f64, double, nx_erf_big_f64, nx_erf_near_f64, nx_erf_far_f64,
       nx_erf_f64)
INTS(i8, int8_t, int32_t, uint32_t, i32, s)
INTS(i16, int16_t, int32_t, uint32_t, i32, s)
INTS(i32, int32_t, int32_t, uint32_t, i32, s)
INTS(i64, int64_t, int64_t, uint64_t, i64, s)
INTS(u8, uint8_t, uint32_t, uint32_t, u32, u)
INTS(u16, uint16_t, uint32_t, uint32_t, u32, u)
INTS(u32, uint32_t, uint32_t, uint32_t, u32, u)
INTS(u64, uint64_t, uint64_t, uint64_t, u64, u)
COMPLEX(c64, nx_c64)
COMPLEX(c128, nx_c128)
COMPARES(b, uint8_t, BOOL_LD, u32)
BIN(and_b, uint8_t, uint8_t, BOOL_LD, nx_and_u32)
BIN(or_b, uint8_t, uint8_t, BOOL_LD, nx_or_u32)
BIN(xor_b, uint8_t, uint8_t, BOOL_LD, nx_xor_u32)

/* Threefry's contiguous rows run on vectors of 32-bit words: TF_LANES
   elements' low words in one vector and their high words in another, as
   the rounds use them, two such blocks at a time so that their rounds
   overlap. A loop over uint64 elements left the shape to the compilers:
   clang took two elements a vector, and over word pairs gcc shuffled
   lanes at each element (fudge, one core: 1.40 and 1.93 ns an element
   under gcc, 2.18 and 1.18 under clang, against 1.13 and 1.06 here). */
#define TF_LANES (NX_VECTOR_BYTES / 4)
typedef uint32_t tf_words __attribute__((vector_size(NX_VECTOR_BYTES)));

#if TF_LANES == 8
#define TF_LOW 0, 2, 4, 6, 8, 10, 12, 14
#define TF_HIGH 1, 3, 5, 7, 9, 11, 13, 15
#define TF_ZIP0 0, 8, 1, 9, 2, 10, 3, 11
#define TF_ZIP1 4, 12, 5, 13, 6, 14, 7, 15
#else
#define TF_LOW 0, 2, 4, 6
#define TF_HIGH 1, 3, 5, 7
#define TF_ZIP0 0, 4, 1, 5
#define TF_ZIP1 2, 6, 3, 7
#endif

/* The low and high words of the TF_LANES elements at [p], or of the one
   at [p] in every lane where [s] is 0: a little-endian host lays each
   element's low word at the even index, its high word at the odd one. */
static inline void tf_load(const uint64_t *p, int s, tf_words *lo,
                           tf_words *hi) {
  if (s == 0) {
    *lo = (tf_words){0} + (uint32_t)p[0];
    *hi = (tf_words){0} + (uint32_t)(p[0] >> 32);
    return;
  }
  tf_words a, b;
  memcpy(&a, p, sizeof a);
  memcpy(&b, p + TF_LANES / 2, sizeof b);
  *lo = NX_SHUFFLE(tf_words, a, b, TF_LOW);
  *hi = NX_SHUFFLE(tf_words, a, b, TF_HIGH);
}

/* The key's three words of the elements at [p], as tf_load reads them. */
static inline void tf_key(const uint64_t *p, int s, tf_words *k) {
  tf_load(p, s, &k[0], &k[1]);
  k[2] = 0x1BD11BDAu ^ k[0] ^ k[1];
}

/* Stores TF_LANES elements of low words [lo] and high words [hi] at [p]. */
static inline void tf_store(uint64_t *p, tf_words lo, tf_words hi) {
  tf_words a = NX_SHUFFLE(tf_words, lo, hi, TF_ZIP0);
  tf_words b = NX_SHUFFLE(tf_words, lo, hi, TF_ZIP1);
  memcpy(p, &a, sizeof a);
  memcpy(p + TF_LANES / 2, &b, sizeof b);
}

/* nx_kinds.h's four rounds and injection on two blocks, (a0, a1) under key
   [ak] and (b0, b1) under [bk]. */
#define TF_ROUND(r)                                                          \
  a0 += a1;                                                                  \
  b0 += b1;                                                                  \
  a1 = NX_ROTL32(a1, r) ^ a0;                                                \
  b1 = NX_ROTL32(b1, r) ^ b0;
#define TF_FOUR(r0, r1, r2, r3, a, b, s)                                     \
  TF_ROUND(r0)                                                               \
  TF_ROUND(r1)                                                               \
  TF_ROUND(r2)                                                               \
  TF_ROUND(r3)                                                               \
  a0 += ak[a];                                                               \
  b0 += bk[a];                                                               \
  a1 += ak[b] + s;                                                           \
  b1 += bk[b] + s;

/* Two blocks at a time from element [i] while they fit in [n], the
   counters stepping [SX] elements and the keys [SY], 0 or 1: a key of
   step 0 is read once, into bk as well as ak, so that TF_FOUR reads both
   blocks' keys alike whatever the steps. */
#define THREEFRY_BLOCKS(SX, SY)                                              \
  {                                                                          \
    tf_words ak[3], bk[3];                                                   \
    if (SY == 0) {                                                           \
      tf_key(y, 0, ak);                                                      \
      tf_key(y, 0, bk);                                                      \
    }                                                                        \
    for (; i + 2 * TF_LANES <= n; i += 2 * TF_LANES) {                       \
      tf_words a0, a1, b0, b1;                                               \
      if (SY == 1) {                                                         \
        tf_key(y + i, 1, ak);                                                \
        tf_key(y + i + TF_LANES, 1, bk);                                     \
      }                                                                      \
      tf_load(x + i * SX, SX, &a0, &a1);                                     \
      tf_load(x + (i + TF_LANES) * SX, SX, &b0, &b1);                        \
      a0 += ak[0];                                                           \
      a1 += ak[1];                                                           \
      b0 += bk[0];                                                           \
      b1 += bk[1];                                                           \
      NX_THREEFRY_SCHEDULE(TF_FOUR)                                          \
      tf_store(d + i, a0, a1);                                               \
      tf_store(d + i + TF_LANES, b0, b1);                                    \
    }                                                                        \
  }

ROW threefry_u64(int64_t n, uint8_t *d_, int64_t sd, const uint8_t *x_,
                 int64_t sx, const uint8_t *y_, int64_t sy) {
  uint64_t *d = (uint64_t *)d_;
  const uint64_t *x = (const uint64_t *)x_, *y = (const uint64_t *)y_;
  int64_t i = 0;
  if (sd == 1 && sx == 1 && sy == 1) THREEFRY_BLOCKS(1, 1)
  else if (sd == 1 && sx == 1 && sy == 0) THREEFRY_BLOCKS(1, 0)
  else if (sd == 1 && sx == 0 && sy == 1) THREEFRY_BLOCKS(0, 1)
  for (; i < n; i++) d[i * sd] = nx_threefry_u64(x[i * sx], y[i * sy]);
}

/* Where selects bits and a fill stores them: one row per width. A where's
   rows select by a mask, so that they vectorise: a select of the form
   c ? x : y with a byte condition and wider words ran scalar on the M1
   (where-f32-1M 86-126 us against 31-34 for a fill of its bytes). A
   condition repeated along the row selects one operand's row, copied; a
   value operand repeated along it is read once. [PICK] stores into d[i]
   the one of [A] and [B] that the condition [k], 0 or 1, picks: by a mask
   of [k] in every bit of [T], or by a branch. */
#define BY_MASK(T, k, A, B)                                                  \
  {                                                                          \
    T m = (T)0 - (T)(k);                                                     \
    d[i] = ((A) & m) | ((B) & (T)~m);                                        \
  }
#define BY_BRANCH(T, k, A, B) d[i] = (k) ? (A) : (B);
#define WHERE_LOOP(PICK, T, SX, SY)                                          \
  else if (sx == SX && sy == SY) {                                           \
    for (int64_t i = 0; i < n; i++)                                          \
      PICK(T, c[i] != 0, E3(x, SX, a), E3(y, SY, b))                         \
  }
#define WHERE(W, T, PICK)                                                    \
  static void where_##W(int64_t n, uint8_t *d_, int64_t sd,                 \
                        const uint8_t *c, int64_t sc, const uint8_t *x_,     \
                        int64_t sx, const uint8_t *y_, int64_t sy) {         \
    T *d = (T *)d_;                                                          \
    const T *x = (const T *)x_, *y = (const T *)y_;                          \
    if (sc == 0) {                                                           \
      const T *p = c[0] ? x : y;                                             \
      int64_t sp = c[0] ? sx : sy;                                           \
      if (sp == 0) {                                                         \
        T v = p[0];                                                          \
        SPREAD(v);                                                           \
      } else if (sd == 1 && sp == 1)                                         \
        for (int64_t i = 0; i < n; i++) d[i] = p[i];                         \
      else                                                                   \
        for (int64_t i = 0; i < n; i++) d[i * sd] = p[i * sp];               \
      return;                                                                \
    }                                                                        \
    T a = x[0], b = y[0];                                                    \
    if (sd != 1 || sc != 1) {                                                \
      for (int64_t i = 0; i < n; i++)                                        \
        d[i * sd] = c[i * sc] ? x[i * sx] : y[i * sy];                       \
    }                                                                        \
    WHERE_LOOP(PICK, T, 1, 1)                                                \
    WHERE_LOOP(PICK, T, 1, 0)                                                \
    WHERE_LOOP(PICK, T, 0, 1)                                                \
    WHERE_LOOP(PICK, T, 0, 0)                                                \
    else for (int64_t i = 0; i < n; i++)                                     \
      d[i] = c[i] ? x[i * sx] : y[i * sy];                                   \
  }

typedef struct {
  uint64_t lo, hi;
} w16;

WHERE(1, uint8_t, BY_MASK)
WHERE(2, uint16_t, BY_MASK)
WHERE(4, uint32_t, BY_MASK)
WHERE(8, nx_cpu_w8, BY_MASK)
WHERE(16, w16, BY_BRANCH)

#define FILL(W, T)                                                           \
  static void fill_##W(int64_t n, uint8_t *d_, int64_t sd,                  \
                       const uint8_t *bits) {                               \
    T *d = (T *)d_;                                                          \
    T v;                                                                     \
    memcpy(&v, bits, sizeof v);                                              \
    if (sd == 1)                                                             \
      for (int64_t i = 0; i < n; i++) d[i] = v;                              \
    else                                                                     \
      for (int64_t i = 0; i < n; i++) d[i * sd] = v;                         \
  }

FILL(1, uint8_t)
FILL(2, uint16_t)
FILL(4, uint32_t)
FILL(8, nx_cpu_w8)
FILL(16, w16)

/* The table, by kind then dtype: NULL where Nx_kernel.Prog refuses the
   kind at the dtype. op1 and op2 hold rows at the carriers alone; fma holds
   one at every dtype it takes, over the dtype's carrier. */

#define CMP_ROWS(DT, D)                                                      \
  .op2[NX_OP2_EQUAL][DT] = equal_##D,                                        \
  .op2[NX_OP2_NOT_EQUAL][DT] = not_equal_##D,                                \
  .op2[NX_OP2_LESS][DT] = less_##D,                                          \
  .op2[NX_OP2_LESS_EQUAL][DT] = less_equal_##D,                              \
  .op2[NX_OP2_MAXIMUM][DT] = maximum_##D,                                    \
  .op2[NX_OP2_MINIMUM][DT] = minimum_##D,

#define ARITH_ROWS(DT, D)                                                    \
  CMP_ROWS(DT, D)                                                            \
  .op2[NX_OP2_ADD][DT] = add_##D,                                            \
  .op2[NX_OP2_SUB][DT] = sub_##D,                                            \
  .op2[NX_OP2_MUL][DT] = mul_##D,                                            \
  .op2[NX_OP2_MOD][DT] = mod_##D,                                            \
  .op2[NX_OP2_POW][DT] = pow_##D,                                            \
  .fma[DT] = fma_##D,

#define SET1(C, K, DT, D) .op1[NX_OP1_##C][DT] = K##_##D,
#define SETN(C, K, B, DT, D) SET1(C, K, DT, D)

#define FLOAT_ROWS(DT, D)                                                    \
  ARITH_ROWS(DT, D)                                                          \
  .op2[NX_OP2_FDIV][DT] = fdiv_##D,                                          \
  .op2[NX_OP2_ATAN2][DT] = atan2_##D,                                        \
  FLOAT_KINDS1(SET1, DT, D)                                                  \
  NEAR_KINDS(SETN, DT, D)

#define INT_ROWS(DT, D, W)                                                   \
  ARITH_ROWS(DT, D)                                                          \
  .op2[NX_OP2_IDIV][DT] = idiv_##D,                                          \
  .op2[NX_OP2_AND][DT] = and_##D,                                            \
  .op2[NX_OP2_OR][DT] = or_##D,                                              \
  .op2[NX_OP2_XOR][DT] = xor_##D,                                            \
  INT_KINDS1(SET1, DT, D)                                                    \
  .op1[NX_OP1_FLOOR][DT] = ident_##W,                                        \
  .op1[NX_OP1_CEIL][DT] = ident_##W,                                         \
  .op1[NX_OP1_ROUND][DT] = ident_##W,                                        \
  .op1[NX_OP1_TRUNC][DT] = ident_##W,

#define COMPLEX_ROWS(DT, D)                                                  \
  CMP_ROWS(DT, D)                                                            \
  .op2[NX_OP2_ADD][DT] = add_##D,                                            \
  .op2[NX_OP2_SUB][DT] = sub_##D,                                            \
  .op2[NX_OP2_MUL][DT] = mul_##D,                                            \
  .op2[NX_OP2_FDIV][DT] = fdiv_##D,                                          \
  .op2[NX_OP2_POW][DT] = pow_##D,                                            \
  COMPLEX_KINDS1(SET1, DT, D)

const nx_cpu_row_table nx_cpu_rows = {
    COMPLEX_ROWS(NX_COMPLEX64, c64)
    COMPLEX_ROWS(NX_COMPLEX128, c128)
    FLOAT_ROWS(NX_FLOAT32, f32)
    FLOAT_ROWS(NX_FLOAT64, f64)
    .op1[NX_OP1_ERF][NX_FLOAT32] = erf_f32,
    .op1[NX_OP1_ERF][NX_FLOAT64] = erf_f64,
    .fma[NX_FLOAT16] = fma_narrow,
    .fma[NX_BFLOAT16] = fma_bf16,
    .fma[NX_FLOAT8_E4M3FN] = fma_narrow,
    .fma[NX_FLOAT8_E5M2] = fma_narrow,
    .fma[NX_FLOAT4_E2M1FN] = fma_narrow,
    INT_ROWS(NX_INT8, i8, 1)
    INT_ROWS(NX_INT16, i16, 2)
    INT_ROWS(NX_INT32, i32, 4)
    INT_ROWS(NX_INT64, i64, 8)
    INT_ROWS(NX_UINT8, u8, 1)
    INT_ROWS(NX_UINT16, u16, 2)
    INT_ROWS(NX_UINT32, u32, 4)
    INT_ROWS(NX_UINT64, u64, 8)
    .fma[NX_INT4] = fma_i8,
    .fma[NX_UINT4] = fma_u8,
    CMP_ROWS(NX_BOOL, b)
    .op2[NX_OP2_AND][NX_BOOL] = and_b,
    .op2[NX_OP2_OR][NX_BOOL] = or_b,
    .op2[NX_OP2_XOR][NX_BOOL] = xor_b,
    .op2[NX_OP2_THREEFRY][NX_UINT64] = threefry_u64,
    .where = {where_1, where_2, where_4, where_8, where_16},
    .fill = {fill_1, fill_2, fill_4, fill_8, fill_16},
};

/* Kinds' costs

   What computing a kind at one element takes (cpu.h, Calls and jobs,
   scalar), its operands' loads and its result's store included, at the
   dtype it computes in, by that dtype's class: a real one of up to 4
   bytes, one of 8, and a complex one. Each is the geometric mean over the
   class's dtypes of their time over 4096 to 32768 elements, of values in
   [0.1, 0.9] or 1 to 90, on one thread of mochi's core 4 (2026-12-20).
   0 where the kind takes no dtype of the class (prog.mli). A class's
   dearest member takes up to 3.2 times its value: rounding a float32,
   where the class's integers round as a copy. A bitcast takes a copy's;
   a cast is priced by its dtypes' widths (nx_cpu_cast_cost). */
static const nx_cpu_costs op1_costs[NX_OP1_COUNT] = {
    [NX_OP1_COPY] = {3, 13, 20},       [NX_OP1_BITCAST] = {3, 13, 20},
    [NX_OP1_NEG] = {4, 14, 21},        [NX_OP1_RECIP] = {4, 15, 37},
    [NX_OP1_ABS] = {4, 14, 0},         [NX_OP1_SIGN] = {5, 16, 299},
    [NX_OP1_SQRT] = {8, 21, 235},     [NX_OP1_EXP] = {12, 36, 146},
    [NX_OP1_EXP2] = {22, 61, 133},    [NX_OP1_LOG] = {30, 72, 471},
    [NX_OP1_LOG2] = {34, 81, 621},    [NX_OP1_LOG1P] = {38, 89, 0},
    [NX_OP1_EXPM1] = {34, 87, 0},     [NX_OP1_SIN] = {28, 82, 752},
    [NX_OP1_COS] = {28, 84, 730},     [NX_OP1_TAN] = {42, 117, 852},
    [NX_OP1_ASIN] = {28, 77, 1269},   [NX_OP1_ACOS] = {48, 129, 1562},
    [NX_OP1_ATAN] = {23, 158, 584},   [NX_OP1_SINH] = {47, 112, 476},
    [NX_OP1_COSH] = {42, 94, 407},    [NX_OP1_TANH] = {37, 96, 198},
    [NX_OP1_ASINH] = {0, 0, 1278},    [NX_OP1_ACOSH] = {0, 0, 1601},
    [NX_OP1_ATANH] = {0, 0, 583},     [NX_OP1_ERF] = {34, 97, 0},
    [NX_OP1_FLOOR] = {4, 16, 0},      [NX_OP1_CEIL] = {4, 18, 0},
    [NX_OP1_ROUND] = {5, 18, 0},      [NX_OP1_TRUNC] = {4, 15, 0},
};

static const nx_cpu_costs op2_costs[NX_OP2_COUNT] = {
    [NX_OP2_ADD] = {5, 17, 24},        [NX_OP2_SUB] = {5, 18, 25},
    [NX_OP2_MUL] = {4, 17, 25},        [NX_OP2_FDIV] = {9, 16, 51},
    [NX_OP2_IDIV] = {83, 145, 0},      [NX_OP2_MOD] = {80, 205, 0},
    [NX_OP2_POW] = {230, 326, 756},    [NX_OP2_ATAN2] = {45, 500, 0},
    [NX_OP2_MAXIMUM] = {5, 18, 81},    [NX_OP2_MINIMUM] = {4, 17, 80},
    [NX_OP2_AND] = {4, 18, 0},         [NX_OP2_OR] = {4, 18, 0},
    [NX_OP2_XOR] = {4, 18, 0},         [NX_OP2_THREEFRY] = {0, 83, 0},
    [NX_OP2_EQUAL] = {3, 9, 15},       [NX_OP2_NOT_EQUAL] = {3, 9, 15},
    [NX_OP2_LESS] = {3, 9, 43},        [NX_OP2_LESS_EQUAL] = {3, 9, 43},
};

static const nx_cpu_costs op3_costs[NX_OP3_COUNT] = {
    [NX_OP3_WHERE] = {4, 19, 25},
    [NX_OP3_FMA] = {5, 20, 0},
};

/* What an element of a dtype other than its carrier adds where a kind
   computes it in the carrier: its operands staged and its result brought
   back (apply.c, map.c): the median over the kinds that take the dtype of
   its time over its carrier's, measured as the kinds' costs. 0 for a
   dtype that is its carrier. */
static const uint16_t stage_costs[NX_DTYPE_COUNT] = {
    [NX_FLOAT16] = 8,      [NX_BFLOAT16] = 9,       [NX_FLOAT8_E4M3FN] = 13,
    [NX_FLOAT8_E5M2] = 33, [NX_FLOAT4_E2M1FN] = 25, [NX_INT4] = 2,
    [NX_UINT4] = 1,        [NX_BIT] = 25,
};

/* What a cast takes an element of its carriers' bytes, read and written,
   over every pair of dtypes that are their carriers, as the kinds' costs
   were measured, their geometric mean: CAST_COST, 0.45 for int32 to uint8
   to 2.4 for uint64 to complex64; TRUNCATE_COST for a float into an
   integer where either has 8 bytes, which no vector instruction of AVX2
   converts, 0.64 for complex64 to int32 to 4.5 for float32 to uint64. */
#define CAST_COST 0.96
#define TRUNCATE_COST 2.1

/* What a cast into a narrow float adds from a dtype whose carrier is not
   float32: it rounds once from a float64 (convert.c), where a kind's
   result rounds from a float32. Measured as the casts, a cast into
   float16 over one into float32 less float16's stage, the mean over
   int16, int32, uint32, int64, uint64 and float64, -7 to 60. */
#define ROUND_COST 33

/* [c] at the class of [dt]. */
static double class_cost(const nx_cpu_costs *c, int dt) {
  nx_dtype_row row = nx_dtype_row_of(dt);
  if (row.kind == NX_KIND_COMPLEX) return c->cplx;
  return row.bits > 32 ? c->wide : c->narrow;
}

double nx_cpu_class_cost(const nx_cpu_costs *c, int dt) {
  int as = nx_cpu_carrier(dt);
  return class_cost(c, as) + nx_cpu_stage_cost(dt, as);
}

double nx_cpu_kind_cost(int arity, int k, int dt, int as) {
  const nx_cpu_costs *c = arity == 1   ? &op1_costs[k]
                          : arity == 2 ? &op2_costs[k]
                                       : &op3_costs[k];
  return class_cost(c, as) + nx_cpu_stage_cost(dt, as);
}

double nx_cpu_stage_cost(int dt, int as) {
  return dt == as ? 0 : stage_costs[dt];
}

/* Whether [dt] is a narrow float, one that float32 carries. */
static int narrow_float(int dt) {
  return dt != NX_FLOAT32 && nx_cpu_carrier(dt) == NX_FLOAT32;
}

double nx_cpu_cast_cost(int s, int d) {
  int cs = nx_cpu_carrier(s), cd = nx_cpu_carrier(d);
  nx_dtype_row rs = nx_dtype_row_of(cs), rd = nx_dtype_row_of(cd);
  int ws = nx_cpu_width(cs), wd = nx_cpu_width(cd);
  int truncates = (rs.kind == NX_KIND_FLOAT || rs.kind == NX_KIND_COMPLEX) &&
                  (rd.kind == NX_KIND_SIGNED || rd.kind == NX_KIND_UNSIGNED) &&
                  (ws >= 8 || wd == 8);
  int rounds = narrow_float(d) && cs != NX_FLOAT32;
  return (truncates ? TRUNCATE_COST : CAST_COST) * (ws + wd) +
         stage_costs[s] + stage_costs[d] + (rounds ? ROUND_COST : 0);
}
