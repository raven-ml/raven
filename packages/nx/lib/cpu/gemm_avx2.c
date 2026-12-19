/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* x86-64's contraction kernels, in its table (target.c), compiled with
   AVX2 and FMA as every unit of nx.cpu but target.c is.

   A step of k adds 6 rows × two vectors of outputs, 6 × 16 of float32 or
   6 × 8 of float64: 12 accumulators, two vectors of b and one broadcast of
   a, 15 of the 16 vector registers. Each output adds a[i] · b[j] by VFMADD,
   one rounding, in increasing k. Two FMA ports with a latency of four want
   eight independent accumulators; twelve leave room for the loads. A tile
   of 6 rows of every column runs in assembly, four steps of k an
   iteration (ASM_TILE); others in intrinsics, a step an iteration, whose
   accumulators are named variables: gcc keeps an array of them in memory
   and stores each at every step.

   a's elements are broadcast one at a time, so that its rows are read in
   place wherever they lie. A tile of fewer rows points its missing rows at
   its last and stores only its own; one of fewer columns loads b and its
   outputs and stores them through masks, so that it reads no column past
   its own (NX_CPU_B_COLUMNS). That rests on VMASKMOV's masked-off lanes
   never faulting, which Intel's SDM states and AMD's APM leaves to the
   implementation; no AMD core has run it. Before a tile, the next tile's
   first lines of a and of the outputs are prefetched: its rows start
   cold, where the hardware's prefetchers follow each row once it
   streams. */

#include <limits.h>
#include <math.h>
#include <string.h>

#include "cpu.h"

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)

#include "gemm_avx2.h"

/* The kernels' speed (cpu.h, Calls and jobs), flops in the time the unit
   moves a byte, a product counted as two flops: one thread of mochi's
   core 4 multiplying 256 × 256 matrices (2026-12-19), of float32 and
   float64, and of 32-, 16- and 8-bit integers. */
#define SPEED32 1.8
#define SPEED64 0.9
#define SPEED32I 1.06
#define SPEED16 3.4
#define SPEED8 3.3

/* int8 quads', in products of their words, where no VNNI's run: on one
   i9-9900K core 19 G products of words a second against 138 GFLOP/s of
   float32, that ratio of SPEED32 counting a product of words as two
   flops. */
#define SPEEDQ 0.5

/* The masks of a vector's first q lanes, q from 0 to its lanes: a run of
   ones then zeros, read from q lanes before the zeros. */
static const int32_t ones32[16] = {-1, -1, -1, -1, -1, -1, -1, -1};
static const int64_t ones64[8] = {-1, -1, -1, -1};
#define MASK32(q) _mm256_loadu_si256((const __m256i *)(ones32 + 8 - (q)))
#define MASK64(q) _mm256_loadu_si256((const __m256i *)(ones64 + 4 - (q)))

#define ADDC(ADD, LOAD, MLOAD, W, i)                    \
  if (i < rows && n == 2 * W) {                         \
    c##i##0 = ADD(c##i##0, LOAD(y + i * ldc));          \
    c##i##1 = ADD(c##i##1, LOAD(y + i * ldc + W));      \
  } else if (i < rows) {                                \
    c##i##0 = ADD(c##i##0, MLOAD(y + i * ldc, m0));     \
    c##i##1 = ADD(c##i##1, MLOAD(y + i * ldc + W, m1)); \
  }
#define STOREC(STORE, MSTORE, W, i)            \
  if (i < rows && n == 2 * W) {                \
    STORE(y + i * ldc, c##i##0);               \
    STORE(y + i * ldc + W, c##i##1);           \
  } else if (i < rows) {                       \
    MSTORE(y + i * ldc, m0, c##i##0);          \
    MSTORE(y + i * ldc + W, m1, c##i##1);      \
  }

/* Tiles of MR rows of every column whose a's elements are adjacent
   along k, as a packed block's and an operand's read in place are, run
   in assembly, four steps of k an iteration. The loop follows BLIS's sup
   kernel for 6 × 16 float32 outputs from a's rows in place
   (bli_sgemmsup_rv_haswell_asm_6x16, BSD-3; none of its code is copied
   here): each row's element and b's vectors at constant offsets from two
   pointers, a's rows rs, 2·rs, 3·rs, 4·rs and 5·rs past the first, so
   that a step is its 20 loads and FMAs and an iteration of four costs 4
   instructions more, 84 for 48 FMAs, where the loop of one step ran 25
   for 12. gcc 14, given the four steps in intrinsics, advanced a pointer
   for each and moved and spilled accumulators: 102 instructions. A tile
   costs about 60 more: its outputs loaded and stored, the next tile's
   lines prefetched, the steps past the last four one at a time. The
   accumulators are ymm4 to ymm15, row i's in 4 + 2i and 5 + 2i, b's
   vectors ymm0 and ymm1, a's broadcast ymm2. Each output's chain is the
   one-step loop's. */
#define KU 4
#define ASM_ROW(BC, FMA, d, at, c0, c1)                              \
  BC " " #d at ", %%ymm2\n\t" FMA " %%ymm0, %%ymm2, %%ymm" #c0 "\n\t" \
  FMA " %%ymm1, %%ymm2, %%ymm" #c1 "\n\t"
#define ASM_STEP(BC, FMA, d, bat)                    \
  "vmovups " bat ", %%ymm0\n\t"                      \
  "vmovups 32" bat ", %%ymm1\n\t"                    \
  ASM_ROW(BC, FMA, d, "(%[a])", 4, 5)                \
  ASM_ROW(BC, FMA, d, "(%[a],%[rs],1)", 6, 7)        \
  ASM_ROW(BC, FMA, d, "(%[a],%[rs],2)", 8, 9)        \
  ASM_ROW(BC, FMA, d, "(%[a],%[r3],1)", 10, 11)      \
  ASM_ROW(BC, FMA, d, "(%[a],%[rs],4)", 12, 13)      \
  ASM_ROW(BC, FMA, d, "(%[a],%[r5],1)", 14, 15)
/* [M] on each of the six rows from [p], [s] apart, r3 and r5 holding 3·s
   and 5·s, with the accumulators of the row where it takes them. */
#define ASM_SIX(M, p, s)                       \
  M("(%[" p "])", 4, 5)                        \
  M("(%[" p "],%[" s "],1)", 6, 7)             \
  M("(%[" p "],%[" s "],2)", 8, 9)             \
  M("(%[" p "],%[r3],1)", 10, 11)              \
  M("(%[" p "],%[" s "],4)", 12, 13)           \
  M("(%[" p "],%[r5],1)", 14, 15)
#define ASM_STORE(at, c0, c1) \
  "vmovups %%ymm" #c0 ", " at "\n\tvmovups %%ymm" #c1 ", 32" at "\n\t"
#define ASM_ADD(ADD, at, c0, c1)                \
  ADD " " at ", %%ymm" #c0 ", %%ymm" #c0 "\n\t" \
  ADD " 32" at ", %%ymm" #c1 ", %%ymm" #c1 "\n\t"
#define ASM_ADD_F32(at, c0, c1) ASM_ADD("vaddps", at, c0, c1)
#define ASM_ADD_F64(at, c0, c1) ASM_ADD("vaddpd", at, c0, c1)
#define ASM_ZERO(at, c0, c1)                                 \
  "vxorps %%ymm" #c0 ", %%ymm" #c0 ", %%ymm" #c0 "\n\t"     \
  "vxorps %%ymm" #c1 ", %%ymm" #c1 ", %%ymm" #c1 "\n\t"
#define ASM_FETCH(at, c0, c1) "prefetcht0 " at "\n\t"
#define ASM_TIMES(s)                    \
  "lea (%[" s "],%[" s "],2), %[r3]\n\t" \
  "lea (%[" s "],%[" s "],4), %[r5]\n\t"
/* The tile, each accumulator from +0: [BC] and [FMA] are the dtype's
   broadcast and VFMADD231, [d1] to [d3] the bytes of 1 to 3 elements and
   [d4] of 4. Where [pf], the next tile's rows of a and of the outputs, 6·rs
   and 6·ldc on, are prefetched, b3 pointing at each; where [add], the
   outputs are added by [ADD] before the stores. */
#define ASM_TILE(ADD, BC, FMA, d1, d2, d3, d4)    \
  ASM_TIMES("ldc")                                \
  ASM_SIX(ASM_ZERO, "y", "ldc")                   \
  "test %[pf], %[pf]\n\t"                         \
  "jz 5f\n\t"                                     \
  "lea (%[y],%[r3],2), %[b3]\n\t"                 \
  ASM_SIX(ASM_FETCH, "b3", "ldc")                 \
  ASM_TIMES("rs")                                 \
  "lea (%[a],%[r3],2), %[b3]\n\t"                 \
  ASM_SIX(ASM_FETCH, "b3", "rs")                  \
  "jmp 6f\n\t"                                    \
  "5:\n\t"                                        \
  ASM_TIMES("rs")                                 \
  "6:\n\t"                                        \
  "lea (%[bk],%[bk],2), %[b3]\n\t"                \
  "test %[nb], %[nb]\n\t"                         \
  "jz 2f\n\t"                                     \
  "1:\n\t"                                        \
  ASM_STEP(BC, FMA, , "(%[b])")                   \
  ASM_STEP(BC, FMA, d1, "(%[b],%[bk],1)")         \
  ASM_STEP(BC, FMA, d2, "(%[b],%[bk],2)")         \
  ASM_STEP(BC, FMA, d3, "(%[b],%[b3],1)")         \
  "add $" #d4 ", %[a]\n\t"                        \
  "lea (%[b],%[bk],4), %[b]\n\t"                  \
  "dec %[nb]\n\t"                                 \
  "jnz 1b\n\t"                                    \
  "2:\n\t"                                        \
  "test %[nr], %[nr]\n\t"                         \
  "jz 4f\n\t"                                     \
  "3:\n\t"                                        \
  ASM_STEP(BC, FMA, , "(%[b])")                   \
  "add $" #d1 ", %[a]\n\t"                        \
  "add %[bk], %[b]\n\t"                           \
  "dec %[nr]\n\t"                                 \
  "jnz 3b\n\t"                                    \
  "4:\n\t"                                        \
  ASM_TIMES("ldc")                                \
  "cmpl $0, %[add]\n\t"                           \
  "je 7f\n\t"                                     \
  ASM_SIX(ADD, "y", "ldc")                        \
  "7:\n\t"                                        \
  ASM_SIX(ASM_STORE, "y", "ldc")

/* [name] sums a tile of MR rows of a, a_row elements apart, its elements
   along k adjacent, and b's [k] steps, b_k apart, into the MR × NR outputs
   at [y], ldc apart, added to them where [add]; the next tile's lines
   prefetched where [pf]. */
#define ASM_KERNEL(name, T, ADD, BC, FMA, d1, d2, d3, d4)                    \
  static inline __attribute__((always_inline)) void name(                   \
      const T *a, int64_t a_row, const T *b, int64_t b_k, int64_t k, T *y,  \
      int64_t ldc, int add, int64_t pf) {                                   \
    int64_t nb = k / KU, nr = k % KU, r3, r5, b3;                           \
    int64_t rs = a_row * (int64_t)sizeof(T), bk = b_k * (int64_t)sizeof(T), \
            lc = ldc * (int64_t)sizeof(T);                                  \
    __asm__ volatile(ASM_TILE(ADD, BC, FMA, d1, d2, d3, d4)                 \
                     : [a] "+r"(a), [b] "+r"(b), [nb] "+r"(nb),             \
                       [nr] "+r"(nr), [r3] "=&r"(r3), [r5] "=&r"(r5),       \
                       [b3] "=&r"(b3)                                       \
                     : [y] "r"(y), [rs] "r"(rs), [bk] "r"(bk),              \
                       [ldc] "r"(lc), [pf] "r"(pf), [add] "m"(add)          \
                     : "cc", "memory", "xmm0", "xmm1", "xmm2", "xmm4",      \
                       "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",     \
                       "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");        \
  }
ASM_KERNEL(tile_asm_f32, float, ASM_ADD_F32, "vbroadcastss", "vfmadd231ps", 4,
           8, 12, 16)
ASM_KERNEL(tile_asm_f64, double, ASM_ADD_F64, "vbroadcastsd", "vfmadd231pd", 8,
           16, 24, 32)
#define NO_ASM(a, a_row, b, b_k, k, y, ldc, add, pf)

/* [name]: tiles of MR rows by [TILE] where it reads b whole and a's
   elements along k are adjacent ([FAST]); others, and a last tile of
   fewer rows, one step of k at a time. Before a tile, the next tile's
   first lines of a and of the outputs are prefetched. */
#define KERNEL(name, T, V, W, MASK, LOAD, MLOAD, BLOAD, STORE, MSTORE,      \
               BCAST, FMA, ADD, ZERO, FAST, TILE)                           \
  static void name(int64_t m, int64_t n, int64_t k, const void *va,         \
                   int64_t a_row, int64_t a_k, const void *vb, int64_t b_k, \
                   void *vc, int64_t ldc, int add) {                        \
    __m256i m0 = MASK(n < W ? n : W), m1 = MASK(n > W ? n - W : 0);         \
    int64_t i0 = 0;                                                         \
    for (; FAST && a_k == 1 && i0 + MR <= m; i0 += MR) {                    \
      const T *a = (const T *)va + i0 * a_row;                              \
      T *y = (T *)vc + i0 * ldc;                                            \
      for (int64_t i = MR; i0 + 2 * MR > m && i0 + i < m; i++) {            \
        _mm_prefetch((const char *)(a + i * a_row), _MM_HINT_T0);           \
        _mm_prefetch((const char *)(y + i * ldc), _MM_HINT_T0);             \
      }                                                                     \
      TILE(a, a_row, vb, b_k, k, y, ldc, add, i0 + 2 * MR <= m);            \
    }                                                                       \
    for (; i0 < m; i0 += MR) {                                              \
      int64_t rows = m - i0 < MR ? m - i0 : MR;                             \
      const T *a = (const T *)va + i0 * a_row, *b = vb;                     \
      T *y = (T *)vc + i0 * ldc;                                            \
      for (int64_t i = MR; i < 2 * MR && i0 + i < m; i++) {                 \
        _mm_prefetch((const char *)(a + i * a_row), _MM_HINT_T0);           \
        _mm_prefetch((const char *)(y + i * ldc), _MM_HINT_T0);             \
      }                                                                     \
      ROWS(DECL, V, T, ZERO);                                               \
      for (int64_t p = 0, q = 0; p < k; p++, q += a_k, b += b_k) {          \
        V b0 = BLOAD(b, m0), b1 = BLOAD(b + W, m1), ai;                     \
        ROWS(STEP, BCAST, FMA);                                             \
      }                                                                     \
      if (add) {                                                            \
        ROWS(ADDC, ADD, LOAD, MLOAD, W);                                    \
      }                                                                     \
      ROWS(STOREC, STORE, MSTORE, W);                                       \
    }                                                                       \
  }

/* A tile of every column loads b whole, one of fewer through masks: two
   instances, so that the masks cost the whole tile's loop nothing. */
#define WHOLE32(p, m) _mm256_loadu_ps(p)
#define WHOLE64(p, m) _mm256_loadu_pd(p)
#define TILES(name, T, NR)                                                   \
  static void name(int64_t m, int64_t n, int64_t k, const void *a,          \
                   int64_t a_row, int64_t a_k, const void *b, int64_t b_k,  \
                   void *c, int64_t ldc, int add) {                         \
    (n == NR ? whole_##T : edge_##T)(m, n, k, a, a_row, a_k, b, b_k, c, ldc, \
                                     add);                                  \
  }

KERNEL(whole_f32, float, __m256, 8, MASK32, _mm256_loadu_ps,
       _mm256_maskload_ps, WHOLE32, _mm256_storeu_ps, _mm256_maskstore_ps,
       _mm256_broadcast_ss, _mm256_fmadd_ps, _mm256_add_ps,
       _mm256_setzero_ps(), 1, tile_asm_f32)
KERNEL(edge_f32, float, __m256, 8, MASK32, _mm256_loadu_ps,
       _mm256_maskload_ps, _mm256_maskload_ps, _mm256_storeu_ps,
       _mm256_maskstore_ps, _mm256_broadcast_ss, _mm256_fmadd_ps,
       _mm256_add_ps, _mm256_setzero_ps(), 0, NO_ASM)
TILES(kernel_f32, f32, 16)
KERNEL(whole_f64, double, __m256d, 4, MASK64, _mm256_loadu_pd,
       _mm256_maskload_pd, WHOLE64, _mm256_storeu_pd, _mm256_maskstore_pd,
       _mm256_broadcast_sd, _mm256_fmadd_pd, _mm256_add_pd,
       _mm256_setzero_pd(), 1, tile_asm_f64)
KERNEL(edge_f64, double, __m256d, 4, MASK64, _mm256_loadu_pd,
       _mm256_maskload_pd, _mm256_maskload_pd, _mm256_storeu_pd,
       _mm256_maskstore_pd, _mm256_broadcast_sd, _mm256_fmadd_pd,
       _mm256_add_pd, _mm256_setzero_pd(), 0, NO_ASM)
TILES(kernel_f64, f64, 8)

/* The integers' kernels, modulo their width, as unsigned numbers, which
   gives a signed accumulator's bits too; 64-bit ones have no vector
   multiply and keep the portable kernel. A step adds MR rows × two
   vectors of outputs, as the floats' kernels do, each by a multiply and an
   add: twelve accumulators, b's two vectors, a's broadcast and a product,
   the 16 vector registers. b is read in packed slivers of NR columns; a
   tile of fewer columns moves its outputs through a tile on the stack,
   since AVX2 masks no 8- or 16-bit stores.

   32-bit outputs multiply by VPMULLD, 16-bit ones by VPMULLW. AVX2 has no
   8-bit multiply: an 8-bit output's product is the low byte of the 16-bit
   product of the low bytes, so a vector of 32 bytes of b multiplies as 16
   words, which give the even columns' bytes, and shifted right by a byte,
   the odd columns'; the stores merge them back.

   Quads (gemm_quads.c) of int8 or uint8 follow XNNPACK's qs8 GEMM for AVX2
   (src/qs8-gemm/MRx8c8-avx2.c.in, BSD-3-Clause; no code of it is copied
   here): each operand widened to 16 bits by VPMOVSXBW or VPMOVZXBW, then
   VPMADDWD adds pairs of their products into 32 bits, exactly: a product
   of 8-bit numbers is at most 2^14 in magnitude, an unsigned one 255^2.
   XNNPACK groups eight elements of k per column, nx's quads four: a
   vector of b widens four columns' words, a's word broadcast four times
   multiplies it, and each column's two pair sums add once, when the tile
   is stored. */

#define LOADB16(b, b0, b1) LOAD2(b, b0, b1, 16)
#define FINISH16(y, c0, c1, add) \
  (PUT(y, c0, add, 16), PUT((y) + 16, c1, add, 16))
#define BCAST16(p) _mm256_set1_epi16((int16_t) * (p))
#define MAC32(a, b, c) _mm256_add_epi32(c, _mm256_mullo_epi32(a, b))
#define MAC16(a, b, c) _mm256_add_epi16(c, _mm256_mullo_epi16(a, b))

/* 8-bit outputs: even columns in the low bytes of b0's and c0's words,
   odd ones in c1's and b1's. a's byte is broadcast into both bytes of a
   word, by one VPBROADCASTB: the high byte changes no low byte of a
   product. */
#define BCAST8(p) _mm256_set1_epi8((char)*(p))
#define LOADB8(b, b0, b1) (b0 = VLOAD(b), b1 = _mm256_srli_epi16(b0, 8))
#define FINISH8(y, c0, c1, add)                                       \
  PUT(y,                                                              \
      _mm256_or_si256(_mm256_and_si256(c0, _mm256_set1_epi16(255)),   \
                      _mm256_slli_epi16(c1, 8)),                      \
      add, 8)

INTS(kernel_u32, uint32_t, 16, LOADB32, BCAST32, MAC32, FINISH32)
INTS(kernel_u16, uint16_t, 32, LOADB16, BCAST16, MAC16, FINISH16)
INTS(kernel_u8, uint8_t, 32, LOADB8, BCAST8, MAC16, FINISH8)

/* Quads: c0 holds columns 0 to 3, two pair sums each, c1 columns 4 to 7. */
#define WIDEN_S(p) _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(p)))
#define WIDEN_U(p) _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p)))
#define LOADB_S(b, b0, b1) (b0 = WIDEN_S(b), b1 = WIDEN_S((b) + 4))
#define LOADB_U(b, b0, b1) (b0 = WIDEN_U(b), b1 = WIDEN_U((b) + 4))
#define BCAST_S(p) _mm256_cvtepi8_epi16(_mm_set1_epi32((int32_t) * (p)))
#define BCAST_U(p) _mm256_cvtepu8_epi16(_mm_set1_epi32((int32_t) * (p)))
#define MADD(a, b, c) _mm256_add_epi32(c, _mm256_madd_epi16(a, b))
/* VPHADDD sums each column's pairs within 128-bit halves, giving columns
   0 1 4 5 | 2 3 6 7; VPERMQ puts them in order. */
#define FINISH_Q(y, c0, c1, add) \
  PUT(y, _mm256_permute4x64_epi64(_mm256_hadd_epi32(c0, c1), 0xD8), add, 32)

INTS(kernel_sq, uint32_t, 8, LOADB_S, BCAST_S, MADD, FINISH_Q)
INTS(kernel_uq, uint32_t, 8, LOADB_U, BCAST_U, MADD, FINISH_Q)

QDOT(quads_dot_s8, WIDEN_S, 4, MADD)
QDOT(quads_dot_u8, WIDEN_U, 4, MADD)

/* Quads' axpys: b's rows read in place, two at a time interleaved by
   VPUNPCKLBW and VPUNPCKHBW into pairs of elements along k per column,
   widened to 16 bits, each column's pair against the broadcast pair of
   a's elements by VPMADDWD, exact as in the quads kernel. Rows past k
   repeat the last, which a's elements there, zeros, cancel. Each row of b
   prefetches the same row of [next] (gemm_quads.c says why, above AXPY_ROWS):
   on the i9-9900K one row by a 4096 × 4096 weight took 141 µs against
   263 without, from memory 508 against 964.

   The interleaving and widening run on port 5 alone, a shuffle for each
   VPMADDWD, which bounds a row alone. Several rows widen b once: the
   first runs as a row alone and keeps the pairs it widens, and the others
   broadcast a's pairs, widened on the stack, against them with no
   shuffle. On the i9-9900K at 16 threads by a 4096 × 4096 weight stored
   [k × n], against a row at a time below 6 rows and the quads kernel over
   zipped rows from 6: 2 rows took 200 µs against 208, 4 243 against 377,
   5 263 against 461, 8 358 against 575, 32 1.04 ms against 1.38, 128
   4.18 against 4.80. Groups of 6 rather than 4 ran 6 rows on one core
   1.16 times as fast. No reference was ported. */
#define CVT_S _mm256_cvtepi8_epi16
#define CVT_U _mm256_cvtepu8_epi16
/* 16 columns from [at] of rows [r0] and [r1] times a's pair [x], their
   pairs kept at [p] where KEEP. */
#define QPAIR(S, KEEP, c0, c1, x, r0, r1, at, p)                \
  {                                                             \
    __m128i v0 = _mm_loadu_si128((const __m128i *)((r0) + at)); \
    __m128i v1 = _mm_loadu_si128((const __m128i *)((r1) + at)); \
    __m256i lo = CVT_##S(_mm_unpacklo_epi8(v0, v1));            \
    __m256i hi = CVT_##S(_mm_unpackhi_epi8(v0, v1));            \
    if (KEEP) (p)[(at) / 8] = lo, (p)[(at) / 8 + 1] = hi;       \
    c0 = MADD(x, lo, c0);                                       \
    c1 = MADD(x, hi, c1);                                       \
  }
/* 16 columns from [at]: rows t and t + 1, then t + 2 and t + 3. */
#define QZIP(S, KEEP, c0, c1, at)              \
  QPAIR(S, KEEP, c0, c1, x01, r0, r1, at, p01) \
  QPAIR(S, KEEP, c0, c1, x23, r2, r3, at, p01 + QCOLS / 8)
/* Rows t to t + 3 of b from column j, a's pairs at t and t + 2, and
   where the pairs of b's rows are kept. */
#define QROWS(S, KEEP)                                           \
  const uint8_t *r0 = b + t * ldb + j;                           \
  const uint8_t *r1 = t + 1 < k ? r0 + ldb : r0;                 \
  const uint8_t *r2 = t + 2 < k ? r1 + ldb : r1;                 \
  const uint8_t *r3 = t + 3 < k ? r2 + ldb : r2;                 \
  __m256i x = BCAST_##S((const uint32_t *)(a + t));              \
  __m256i x01 = _mm256_shuffle_epi32(x, 0x00);                   \
  __m256i x23 = _mm256_shuffle_epi32(x, 0x55);                   \
  __m256i *p01 = KEEP ? pb + t / 2 * (QCOLS / 8) + j / 8 : NULL;
/* A row of [next] where [r] is a row of b. */
#define QAHEAD(r) _mm_prefetch((const char *)((r) + ahead), _MM_HINT_T0)
/* A row: 64 columns at a time in 8 accumulators, then 16 in 2, then one
   at a time. Where KEEP, at most QK rows of b and QCOLS columns, whose
   pairs it keeps at [pb] for the other rows. */
#define QAXPY_1(name, S, T, KEEP)                                   \
  static void name(const uint8_t *a, const uint8_t *b, int64_t ldb, \
                   int64_t k, int64_t n, uint32_t *y,               \
                   const uint8_t *next, __m256i *pb) {              \
    int64_t ahead = next - b;                                       \
    int64_t j = 0;                                                  \
    for (; j + 64 <= n; j += 64) {                                  \
      __m256i c[8];                                                 \
      for (int v = 0; v < 8; v++) c[v] = VLOAD(y + j + 8 * v);      \
      for (int64_t t = 0; t < k; t += 4) {                          \
        QROWS(S, KEEP)                                              \
        QAHEAD(r0);                                                 \
        QAHEAD(r1);                                                 \
        QAHEAD(r2);                                                 \
        QAHEAD(r3);                                                 \
        QZIP(S, KEEP, c[0], c[1], 0)                                \
        QZIP(S, KEEP, c[2], c[3], 16)                               \
        QZIP(S, KEEP, c[4], c[5], 32)                               \
        QZIP(S, KEEP, c[6], c[7], 48)                               \
      }                                                             \
      for (int v = 0; v < 8; v++) VSTORE(y + j + 8 * v, c[v]);      \
    }                                                               \
    for (; j + 16 <= n; j += 16) {                                  \
      __m256i c0 = VLOAD(y + j), c1 = VLOAD(y + j + 8);             \
      for (int64_t t = 0; t < k; t += 4) {                          \
        QROWS(S, KEEP)                                              \
        QZIP(S, KEEP, c0, c1, 0)                                    \
      }                                                             \
      VSTORE(y + j, c0);                                            \
      VSTORE(y + j + 8, c1);                                        \
    }                                                               \
    for (; j < n; j++)                                              \
      for (int64_t t = 0; t < k; t++)                               \
        y[j] += (uint32_t)((T)a[t] * (T)b[t * ldb + j]);            \
  }
/* A group's rows' pairs of elements, widened into words at [w]. An odd
   k's last pair ends on a's zero past it. */
#define QPREP(S, T, R)                                                 \
  _Alignas(32) uint32_t w[R][QK / 2];                                  \
  for (int i = 0; i < R; i++) {                                        \
    const T *e = (const T *)(a + i * lda);                             \
    if (kw == QK / 2) {                                                \
      VSTORE(w[i], CVT_##S(_mm_loadu_si128((const __m128i *)e)));      \
      continue;                                                        \
    }                                                                  \
    for (int64_t t = 0; t < kw; t++)                                   \
      w[i][t] =                                                        \
          (uint16_t)e[2 * t] | (uint32_t)(uint16_t)e[2 * t + 1] << 16; \
  }
#define QPREP_S(R) QPREP(S, int8_t, R)
#define QPREP_U(R) QPREP(U, uint8_t, R)
#define QWORD(i, t) w[i][t]
#define QAXPY(name, S, T)                    \
  QAXPY_1(name##_1, S, T, 0)                 \
  QAXPY_1(name##_keep, S, T, 1)              \
  QAXPYS(name, T, 2, QPREP_##S, QWORD, MADD)
QAXPY(quads_axpy_s8, S, int8_t)
QAXPY(quads_axpy_u8, U, uint8_t)

/* Lane order's dots and tiles, and the axpy: 16 lanes are 2 vectors of
   float32, 4 of float64; a dot's 4 rows of float32 or 2 of float64 hold
   8 accumulators and b's vectors. A vector's lanes' tree: lane i takes lane i + 4 (float32's),
   then i + 2, then lane 0 lane 1. */
static inline float sum8_f32(__m256 v) {
  __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  x = _mm_add_ps(x, _mm_movehl_ps(x, x));
  return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}
static inline double sum4_f64(__m256d v) {
  __m128d x =
      _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
  return _mm_cvtsd_f64(_mm_add_sd(x, _mm_unpackhi_pd(x, x)));
}
#define VT __m256
#define LOAD _mm256_loadu_ps
#define STORE _mm256_storeu_ps
#define BCAST _mm256_set1_ps
#define ADD _mm256_add_ps
#define FMA(c, a, b) _mm256_fmadd_ps(a, b, c)
#define LANE_SUM sum8_f32
#include "gemm_lanes.h"
DOT(dot1_f32, float, 8, 2, 1, fmaf)
DOT(dot2_f32, float, 8, 2, 2, fmaf)
DOT(dot4_f32, float, 8, 2, 4, fmaf)
DOTS(dot_f32, float, 4, dot4_f32, dot2_f32, dot1_f32)
AXPY(axpy_f32, float, 8, fmaf)
RT_COLUMNS(tile8_r1_f32, float, 8, 1, 8, 4)
RT_COLUMNS(tile8_r2_f32, float, 8, 2, 4, 2)
RT_COLUMNS(tile8_r3_f32, float, 8, 3, 2, 1)
RT_COLUMNS(tile8_r4_f32, float, 8, 4, 2, 1)
GEMV(gemv_f32, float, 8, fmaf)
#undef VT
#undef LOAD
#undef STORE
#undef BCAST
#undef ADD
#undef FMA
#undef LANE_SUM
#define VT __m256d
#define LOAD _mm256_loadu_pd
#define STORE _mm256_storeu_pd
#define BCAST _mm256_set1_pd
#define ADD _mm256_add_pd
#define FMA(c, a, b) _mm256_fmadd_pd(a, b, c)
#define LANE_SUM sum4_f64
DOT(dot1_f64, double, 4, 4, 1, fma)
DOT(dot2_f64, double, 4, 4, 2, fma)
DOTS(dot_f64, double, 2, dot2_f64, dot2_f64, dot1_f64)
AXPY(axpy_f64, double, 4, fma)
RT_COLUMNS(tile4_r1_f64, double, 4, 1, 8, 4)
RT_COLUMNS(tile4_r2_f64, double, 4, 2, 4, 2)
RT_COLUMNS(tile4_r3_f64, double, 4, 3, 2, 1)
RT_COLUMNS(tile4_r4_f64, double, 4, 4, 2, 1)
GEMV(gemv_f64, double, 4, fma)
#undef VT
#undef LOAD
#undef STORE
#undef BCAST
#undef ADD
#undef FMA
#undef LANE_SUM

/* Tiles of fewer columns than a 256-bit vector holds run on 128-bit
   vectors, whose lanes take them where the wider tile takes them one at a
   time: on fudge, 256-bit tiles alone took a 4³ float32 product from 0.37
   µs through rows to 0.39. */
#define VT __m128
#define LOAD _mm_loadu_ps
#define STORE _mm_storeu_ps
#define BCAST _mm_set1_ps
#define ADD _mm_add_ps
#define FMA(c, a, b) _mm_fmadd_ps(a, b, c)
RT_COLUMNS(tile4_f32, float, 4, 1, 2, 4)
#undef VT
#undef LOAD
#undef STORE
#undef BCAST
#undef ADD
#undef FMA
#define VT __m128d
#define LOAD _mm_loadu_pd
#define STORE _mm_storeu_pd
#define BCAST _mm_set1_pd
#define ADD _mm_add_pd
#define FMA(c, a, b) _mm_fmadd_pd(a, b, c)
RT_COLUMNS(tile2_f64, double, 2, 1, 2, 4)

/* Fewer columns than a 256-bit vector holds: each row on 128-bit
   vectors from their width, one column at a time below. */
TILE_FEW(few_f32, float, fmaf)
TILE_FEW(few_f64, double, fma)
#define NARROW(name, T, W, wide, few)                                     \
  static void name(const void *va, int64_t lda, int64_t a_k, int64_t r,  \
                   const void *b, int64_t b_k, int64_t k, int64_t c,     \
                   void *vy, int64_t ldy) {                              \
    const T *a = va;                                                     \
    T *y = vy;                                                           \
    if (c < W) {                                                         \
      few(va, lda, a_k, r, b, b_k, k, c, vy, ldy);                       \
      return;                                                            \
    }                                                                    \
    for (int64_t i = 0; i < r; i++)                                      \
      wide(a + i * lda, lda, a_k, b, b_k, k, c, y + i * ldy, ldy);       \
  }
NARROW(narrow_f32, float, 4, tile4_f32, few_f32)
NARROW(narrow_f64, double, 2, tile2_f64, few_f64)

/* cpu.h's lane tile of [c] columns: 256-bit vectors from a vector's
   columns, 128-bit ones below. */
TILE(tile_f32, float, 8, tile8_r1_f32, tile8_r2_f32, tile8_r3_f32,
     tile8_r4_f32, narrow_f32)
TILE(tile_f64, double, 4, tile4_r1_f64, tile4_r2_f64, tile4_r3_f64,
     tile4_r4_f64, narrow_f64)

/* cpu.h's stage of scaled runs, 8 codes a vector, each then times its
   scale, rounded once as the element's rule rounds it. A float4 code's
   magnitude, its low three bits, comes by VPERMPS from the 8 magnitudes,
   its sign bit moved to the float's; an int8 code is sign-extended and
   converted. A line's 8 codes are its 4 bytes broadcast and shifted 4 bits
   more a vector lane, or its 8 bytes widened; where the lines lie adjacent
   in y, 8 lines' 4 bytes, one a lane, give the 8 lines' codes of a step of
   k, then of the next as they shift a code's bits. On fudge a token
   through a 4096 × 4096 MXFP4 weight took 0.55 ms staged through the
   portable stage, 0.32 so. */
static inline __m256 e2m1x8(__m256i x) {
  const __m256 mag = _mm256_setr_ps(
      nx_e2m1fn_to_float(0), nx_e2m1fn_to_float(1), nx_e2m1fn_to_float(2),
      nx_e2m1fn_to_float(3), nx_e2m1fn_to_float(4), nx_e2m1fn_to_float(5),
      nx_e2m1fn_to_float(6), nx_e2m1fn_to_float(7));
  __m256i sign = _mm256_and_si256(_mm256_slli_epi32(x, 28),
                                  _mm256_set1_epi32(INT32_MIN));
  return _mm256_or_ps(_mm256_permutevar8x32_ps(mag, x),
                      _mm256_castsi256_ps(sign));
}

static inline uint32_t word_at(const uint8_t *b) {
  uint32_t x;
  memcpy(&x, b, sizeof x);
  return x;
}

/* Each lane's low int8 code, as a float. */
static inline __m256 low_i8(__m256i x) {
  return _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x, 24), 24));
}

/* A line's [q]th 8 codes from its run's first byte [b]. */
static inline __m256 eight_f4(const uint8_t *b, int q) {
  const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
  return e2m1x8(
      _mm256_srlv_epi32(_mm256_set1_epi32((int)word_at(b + 4 * q)), shifts));
}

static inline __m256 eight_i8(const uint8_t *b, int q) {
  __m128i x = _mm_loadl_epi64((const __m128i *)(const void *)(b + 8 * q));
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
}

/* A vector of 8 scales in acc, and [y]'s 8 elements set to the values
   [v] times them. */
typedef __m256 scales32;
typedef struct {
  __m256d lo, hi;
} scales64;
static inline scales32 bcast32(const float *s) { return _mm256_set1_ps(*s); }
static inline scales32 load32(const float *s) { return _mm256_loadu_ps(s); }
static inline void put32(float *y, __m256 v, scales32 s) {
  _mm256_storeu_ps(y, _mm256_mul_ps(v, s));
}
static inline scales64 bcast64(const double *s) {
  __m256d x = _mm256_set1_pd(*s);
  return (scales64){x, x};
}
static inline scales64 load64(const double *s) {
  return (scales64){_mm256_loadu_pd(s), _mm256_loadu_pd(s + 4)};
}
static inline void put64(double *y, __m256 v, scales64 s) {
  __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
  __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
  _mm256_storeu_pd(y, _mm256_mul_pd(lo, s.lo));
  _mm256_storeu_pd(y + 4, _mm256_mul_pd(hi, s.hi));
}

/* The stage's lines of codes of [BITS], each lane's low code by LOW and
   a line's 8 by EIGHT. */
#define RUNS_OF(T, S, BCAST, LOADS, PUT, BITS, LOW, EIGHT)                   \
  do {                                                                       \
    int64_t l = 0;                                                           \
    for (; dl == 1 && l + 8 <= lines; l += 8)                                \
      for (int64_t r = 0; r < runs; r++) {                                   \
        S sc = LOADS(s + r * lines + l);                                     \
        const uint8_t *b = codes + l * sl + r * sr;                          \
        for (int q = 0; q < NX_CPU_RUN * (BITS) / 32; q++) {                 \
          __m256i x = _mm256_setr_epi32(                                     \
              (int)word_at(b + 4 * q), (int)word_at(b + sl + 4 * q),         \
              (int)word_at(b + 2 * sl + 4 * q),                              \
              (int)word_at(b + 3 * sl + 4 * q),                              \
              (int)word_at(b + 4 * sl + 4 * q),                              \
              (int)word_at(b + 5 * sl + 4 * q),                              \
              (int)word_at(b + 6 * sl + 4 * q),                              \
              (int)word_at(b + 7 * sl + 4 * q));                             \
          for (int t = 0; t < 32 / (BITS); t++) {                            \
            PUT(y + (r * NX_CPU_RUN + q * (32 / (BITS)) + t) * du + l,       \
                LOW(x), sc);                                                 \
            x = _mm256_srli_epi32(x, BITS);                                  \
          }                                                                  \
        }                                                                    \
      }                                                                      \
    _Alignas(32) T tmp[8];                                                   \
    for (; l < lines; l++)                                                   \
      for (int64_t r = 0; r < runs; r++) {                                   \
        S sc = BCAST(s + r * lines + l);                                     \
        const uint8_t *b = codes + l * sl + r * sr;                          \
        for (int q = 0; q < NX_CPU_RUN / 8; q++) {                           \
          T *d = y + (r * NX_CPU_RUN + q * 8) * du + l * dl;                 \
          if (du == 1) {                                                     \
            PUT(d, EIGHT(b, q), sc);                                         \
            continue;                                                        \
          }                                                                  \
          PUT(tmp, EIGHT(b, q), sc);                                         \
          for (int i = 0; i < 8; i++) d[i * du] = tmp[i];                    \
        }                                                                    \
      }                                                                      \
  } while (0)

#define RUNS(name, T, S, BCAST, LOADS, PUT)                                   \
  static void name(int code, const uint8_t *codes, int64_t sl, int64_t sr,   \
                   int64_t lines, int64_t runs, const void *vs, void *vy,    \
                   int64_t du, int64_t dl) {                                 \
    const T *s = vs;                                                         \
    T *y = vy;                                                               \
    if (code == NX_INT8)                                                     \
      RUNS_OF(T, S, BCAST, LOADS, PUT, 8, low_i8, eight_i8);                 \
    else                                                                     \
      RUNS_OF(T, S, BCAST, LOADS, PUT, 4, e2m1x8, eight_f4);                 \
  }
RUNS(runs_f32, float, scales32, bcast32, load32, put32)
RUNS(runs_f64, double, scales64, bcast64, load64, put64)

/* The rows of a block of a (cpu.h's mc). */
#define MC 96

/* The integers' kernels of [nr] columns at [speed] (cpu.h). They stream
   b past as many rows as the floats' do: on the i9-9900K an int32 product
   of 128 rows by a 4096 × 4096 weight stored n × k took 10.2 ms so, 11.6
   in chain order (few MC); int8 quads 4.09 against 4.22. */
static nx_cpu_gemm integers(nx_cpu_kernel f, int nr, double speed) {
  return (nx_cpu_gemm){.kernel = {.f = f,
                                  .mr = MR,
                                  .nr = nr,
                                  .a = NX_CPU_A_ELEMENTS,
                                  .b = NX_CPU_B_SLIVER,
                                  .flops_per_byte = speed,
                                  .shared = 1},
                       .mc = MC,
                       .kc = 384,
                       .nc = 3072,
                       .few = FEW};
}

void nx_cpu_set_avx2(nx_cpu_target *t) {
  /* float32's KC is one chain's block (cpu.h), as float64's: each block
     of k is one call of the kernel from +0. */
  t->gemm[NX_FLOAT32] = (nx_cpu_gemm){
      .kernel = {.f = kernel_f32,
                 .mr = MR,
                 .nr = 16,
                 .a = NX_CPU_A_ELEMENTS,
                 .b = NX_CPU_B_COLUMNS,
                 .flops_per_byte = SPEED32,
                 .shared = 1},
      .mc = MC,
      .kc = NX_CPU_CHAIN_TERMS,
      .nc = 3072,
      .few = FEW};
  t->gemm[NX_FLOAT64] = (nx_cpu_gemm){
      .kernel = {.f = kernel_f64,
                 .mr = MR,
                 .nr = 8,
                 .a = NX_CPU_A_ELEMENTS,
                 .b = NX_CPU_B_COLUMNS,
                 .flops_per_byte = SPEED64,
                 .shared = 1},
      .mc = MC,
      .kc = 256,
      .nc = 3072,
      .few = FEW};
  t->dot[NX_FLOAT32] = dot_f32;
  t->dot[NX_FLOAT64] = dot_f64;
  t->axpy[NX_FLOAT32] = axpy_f32;
  t->axpy[NX_FLOAT64] = axpy_f64;
  t->tile[NX_FLOAT32] = tile_f32;
  t->tile[NX_FLOAT64] = tile_f64;
  t->gemv[NX_FLOAT32] = gemv_f32;
  t->gemv[NX_FLOAT64] = gemv_f64;
  t->runs[NX_FLOAT32] = runs_f32;
  t->runs[NX_FLOAT64] = runs_f64;
  t->gemm[NX_INT8] = t->gemm[NX_UINT8] = integers(kernel_u8, 32, SPEED8);
  t->gemm[NX_INT16] = t->gemm[NX_UINT16] = integers(kernel_u16, 32, SPEED16);
  t->gemm[NX_INT32] = t->gemm[NX_UINT32] = integers(kernel_u32, 16, SPEED32I);
  t->quads[NX_INT8] = integers(kernel_sq, 8, SPEEDQ);
  t->quads[NX_UINT8] = integers(kernel_uq, 8, SPEEDQ);
  t->quads_dot[NX_INT8] = quads_dot_s8;
  t->quads_dot[NX_UINT8] = quads_dot_u8;
  t->quads_axpy[NX_INT8] = quads_axpy_s8;
  t->quads_axpy[NX_UINT8] = quads_axpy_u8;
  /* The axpys outran the zips at every count of rows they take (above,
     at the quads' axpys). */
  t->quads_zip_rows = INT_MAX;
}

#else

/* ISO C forbids an empty unit. */
typedef int nx_cpu_no_avx2;

#endif
