/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The names nx.amd gives the kernels it shares with nx.cuda
   (packages/nx/lib/gpu): a work-item's place, the words a step reads, the
   arithmetic no device library gives, the lanes' exchanges and meetings,
   and bits and atomics. */

#ifndef NX_AMD_NAMES_H
#define NX_AMD_NAMES_H

#include <float.h>
#include <stddef.h>

#include "device.h"

/* A device function, always inlined: members and statics take it too, so
   it is not static. Every function is inlined, since a call keeps its
   frame in scratch. */
#define D inline __attribute__((device, always_inline))
#define NOINLINE D

/* A loop of a count known at run time, left rolled: clang cannot
   unroll fft.h's loads and stores as asked, and -Werror makes the
   failed hint an error. */
#define UNROLL(n)

#define NAN __builtin_nanf("")
#define INFINITY __builtin_inff()

/* Words

   A spectral kernel stages its words into LDS at entry (device.h's
   {!stage}) and reads them only there. */

/* The words a spectral kernel computes from. */
static SHARED int64_t sp_words[NX_SP_WORDS];

/* The staged words. */
D const int64_t *staged(void) { return sp_words; }

/* A work-item's place, as the words give the grid: its index in its group,
   its group's along each axis, the group's work-items and the groups along
   each axis. */
D int tid(void) { return (int)item(); }
D int bid_x(void) { return (int)group_x(); }
D int bid_y(void) { return (int)group_y(); }
D int bid_z(void) { return (int)group_z(); }
D int nthr(void) { return (int)uniform(staged()[NX_SP_THREADS_OF]); }
D int ngx(void) { return (int)uniform(staged()[NX_SP_GX]); }
D int ngy(void) { return (int)uniform(staged()[NX_SP_GY]); }
D int ngz(void) { return (int)uniform(staged()[NX_SP_GZ]); }

/* Whether [x] holds for some work-item of the group, which each receive. */
D bool barrier_or(bool x) {
  static SHARED int any;
  barrier();
  if (item() == 0) any = 0;
  barrier();
  if (x) __hip_atomic_store(&any, 1, __ATOMIC_RELAXED,
                            __HIP_MEMORY_SCOPE_WORKGROUP);
  barrier();
  return any != 0;
}

/* Arithmetic of float and double by overloads, each an instruction or
   inline code: no math library is linked. */
D float fabs(float x) { return __builtin_fabsf(x); }
D double fabs(double x) { return __builtin_fabs(x); }
D float sqrt(float x) { return __builtin_sqrtf(x); }
D double sqrt(double x) { return __builtin_sqrt(x); }
D float fmax(float a, float b) { return __builtin_fmaxf(a, b); }
D double fmax(double a, double b) { return __builtin_fmax(a, b); }
D float fmin(float a, float b) { return __builtin_fminf(a, b); }
D double fmin(double a, double b) { return __builtin_fmin(a, b); }
D float fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
D double fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
D float copysign(float a, float b) { return __builtin_copysignf(a, b); }
D double copysign(double a, double b) { return __builtin_copysign(a, b); }
D float ldexp(float x, int e) { return __builtin_ldexpf(x, e); }
D double ldexp(double x, int e) { return __builtin_ldexp(x, e); }
/* The exponent of a finite nonzero [x]: x = m 2^e with 1 <= |m| < 2. */
D int ilogb(float x) { return __builtin_amdgcn_frexp_expf(x) - 1; }
D int ilogb(double x) { return __builtin_amdgcn_frexp_exp(x) - 1; }

/* The same arithmetic under names no library function has, for la.h and
   fft.h: clang takes a call by a library function's name for a call to the
   library, which it marks convergent, so that it cannot move. */
D float fma_(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
D double fma_(double a, double b, double c) { return __builtin_fma(a, b, c); }
D float abs_(float x) { return __builtin_fabsf(x); }
D double abs_(double x) { return __builtin_fabs(x); }
D float sqrt_(float x) { return __builtin_sqrtf(x); }
D double sqrt_(double x) { return __builtin_sqrt(x); }
D float ldexp_(float x, int e) { return __builtin_ldexpf(x, e); }
D double ldexp_(double x, int e) { return __builtin_ldexp(x, e); }
D float copysign_(float x, float y) { return __builtin_copysignf(x, y); }
D double copysign_(double x, double y) { return __builtin_copysign(x, y); }
D int ilogb_(float x) { return __builtin_amdgcn_frexp_expf(x) - 1; }
D int ilogb_(double x) { return __builtin_amdgcn_frexp_exp(x) - 1; }

/* The larger of a and b, the other one where one is NaN: chosen by
   compares, not by v_max's NaN rule, which in IEEE mode answers NaN
   where an operand is a signaling NaN. */
template <typename R> D R max_(R a, R b) {
  if (a != a) return b;
  if (b != b) return a;
  return a < b ? b : a;
}

/* √(a² + b²) without undue overflow or underflow: the larger magnitude
   times √(1 + r²), r the ratio of the smaller to it, within a few ulps;
   infinite where either is, NaN where either is NaN and neither is
   infinite. */
template <class R> D R hypot_of(R a, R b) {
  a = fabs(a), b = fabs(b);
  const R big = fmax(a, b), small = fmin(a, b);
  if (big == (R)INFINITY || small == (R)INFINITY) return (R)INFINITY;
  if (a != a || b != b) return a + b;
  if (big == 0) return 0;
  const R r = small / big;
  return big * sqrt(1 + r * r);
}
D float hypot(float a, float b) { return hypot_of(a, b); }
D double hypot(double a, double b) { return hypot_of(a, b); }

/* Four values in registers, read by index: an array of four that a loop
   indexes would stay in scratch. */
template <class T> struct four {
  T v0, v1, v2, v3;
  D T operator[](int i) const {
    T x = v3;
    if (i == 0) x = v0;
    if (i == 1) x = v1;
    if (i == 2) x = v2;
    return x;
  }
};

/* A step's words that nx.cuda passes as arguments: eig's QR sweeps an
   eigenvalue and its matrices' workspace bytes. */
D int sp_qr(int) { return (int)uniform(staged()[NX_SP_QR]); }
D size_t sp_eig_per(int, int, int) { return (size_t)staged()[NX_SP_PER]; }

/* Jacobi's: its sweeps, 60 but in tests, the matrices a group holds and
   the bytes of one svd's arrays, from the words. */
D int sp_sweeps(int) { return (int)uniform(staged()[NX_SP_SWEEPS]); }
#define sp_eigh_per(n) ((int)staged()[NX_SP_PER])
#define sp_svd_per(m, n, t, r) ((int)staged()[NX_SP_PER])
#define sp_svd_span(m, k) ((size_t)staged()[NX_SP_SPAN])

/* Divide and conquer's: its matrices' workspace bytes and a secular
   equation's steps, 30 but in tests, from the words. */
#define sp_dc_per(n, r) ((size_t)staged()[NX_SP_PER])
#define sp_steps(s) ((int)uniform(staged()[NX_SP_STEPS]))

/* A block reflector's T, its matrices NX_SP_PER bytes apart. */
#define sp_per(b) ((size_t)uniform(staged()[NX_SP_PER]))

/* The tridiagonal reduction's: its matrices' workspace bytes. */
#define sp_td_per(n, t, r) ((size_t)staged()[NX_SP_PER])

/* The bidiagonal reduction's: its matrices' layout, at the offsets the
   words give (NX_SP_BD_*), which the host lays out for the call's
   format, and field [F] of it; the rotations a matrix may take, [l] K²,
   l 6 but in tests. */
#define SP_BD_LAYOUT(l, M, K, gc, t, r) const int64_t *l = staged()
#define SP_BD(l, f, F) ((l)[NX_SP_BD_##F])
#define sp_rotations(l) ((int)uniform(staged()[NX_SP_ROTATIONS]))

/* Lane l + o's [x] at the lanes l without bit [o], a power of two below
   32: those a tree of o from high to low reads. The other lanes' values,
   which it drops, are any lane's. An [o] the compiler knows takes a move
   between lanes, any other ds_bpermute, which holds each lane's index in
   a register and waits for LDS. The registers count: a SIMD holds 12 waves
   of a kernel of up to 120 VGPRs and 10 of one of up to 144, and
   sp_eig_schur_f32 takes 118. Every lane of the wave calls it. */
D uint32_t lane_down(uint32_t x, int o) {
  if (!__builtin_constant_p(o))
    return __builtin_amdgcn_ds_bpermute((tid() + o) << 2, x);
  /* dpp8 would do the last three, but LLVM 22 doesn't mark its machine
     instruction convergent, as it does these, and sinks it into a branch
     that alone reads its result, where the lanes it reads are off. */
  switch (o) {
  case 16:
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false,
                                        false);
  case 8: /* row_ror:8 */
    return __builtin_amdgcn_update_dpp(x, x, 0x128, 0xf, 0xf, false);
  case 4: /* row_ror:12 */
    return __builtin_amdgcn_update_dpp(x, x, 0x12c, 0xf, 0xf, false);
  case 2: /* quad_perm:[2,3,0,1] */
    return __builtin_amdgcn_update_dpp(x, x, 0x4e, 0xf, 0xf, false);
  default: /* quad_perm:[1,0,3,2] */
    return __builtin_amdgcn_update_dpp(x, x, 0xb1, 0xf, 0xf, false);
  }
}
D float lane_down(float x, int o) {
  return __builtin_bit_cast(float,
                            lane_down(__builtin_bit_cast(uint32_t, x), o));
}
D double lane_down(double x, int o) {
  const uint64_t b = __builtin_bit_cast(uint64_t, x);
  const uint64_t hi = lane_down((uint32_t)(b >> 32), o);
  return __builtin_bit_cast(double, hi << 32 | lane_down((uint32_t)b, o));
}
/* Lane 0's [x], at every lane of the wave. */
D float lane_first(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, x), 0));
}
D double lane_first(double x) {
  const uint64_t b = __builtin_bit_cast(uint64_t, x);
  const uint32_t lo = __builtin_amdgcn_readlane((int)(uint32_t)b, 0);
  const uint32_t hi = __builtin_amdgcn_readlane((int)(b >> 32), 0);
  return __builtin_bit_cast(double, ((uint64_t)hi << 32) | lo);
}

/* The maximum of the nthr() / 32 values of [sh], at every work-item, by a
   tree over a wave's lanes: a loop holds more registers. The lanes past
   the values repeat them, which a maximum allows. */
template <class R> D R warps_max(const R *sh) {
  R x = sh[tid() % 32 % (nthr() / 32)];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) x = fmax(x, lane_down(x, o));
  return lane_first(x);
}

/* At each of an aligned group of [w] lanes, w a power of two, the
   group's first lane's [x]. */
D float lane_lead(float x, int w) {
  const int s = tid() & 31 & -w;
  return __builtin_bit_cast(
      float, __builtin_amdgcn_ds_bpermute(s << 2, __builtin_bit_cast(int, x)));
}
D double lane_lead(double x, int w) {
  const int s = tid() & 31 & -w;
  const uint64_t b = __builtin_bit_cast(uint64_t, x);
  const uint32_t lo = __builtin_amdgcn_ds_bpermute(s << 2, (int)(uint32_t)b);
  const uint32_t hi = __builtin_amdgcn_ds_bpermute(s << 2, (int)(b >> 32));
  return __builtin_bit_cast(double, ((uint64_t)hi << 32) | lo);
}

/* [v] of lane [src] of the wave: ds_bpermute moves 32 bits, so wider
   values move in halves. */
D int32_t shfl(int32_t v, int src) {
  return __builtin_amdgcn_ds_bpermute(src << 2, v);
}
D int64_t shfl(int64_t v, int src) {
  const int32_t lo = shfl((int32_t)(uint32_t)v, src);
  const int32_t hi = shfl((int32_t)(uint32_t)((uint64_t)v >> 32), src);
  return (int64_t)(((uint64_t)(uint32_t)hi << 32) | (uint32_t)lo);
}
D float shfl(float v, int src) {
  return __builtin_bit_cast(float, shfl(__builtin_bit_cast(int32_t, v), src));
}
D double shfl(double v, int src) {
  return __builtin_bit_cast(double, shfl(__builtin_bit_cast(int64_t, v), src));
}

/* The lane [o] above this one within its segment of [width] lanes, or
   this one past the segment's end. */
D int down(int o, int width) {
  const int l = (int)lane();
  return l % width + o < width ? l + o : l;
}

/* The wave's lanes meet: each then sees the LDS the others wrote before.
   The wave's instructions run in order, so this orders the compiler's. */
D void wave_sync(void) {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

/* The factorisations' lanes: [x] of lane l ^ o, or of lane l + o (else
   its own), within segments of [w] lanes, o < w; [x] of lane [src]; the
   lane in its wave. With o < w, l ^ o stays in l's segment, so seg_xor
   needs no [w]. A matrix's [G] work-items meet: G <= 32 lanes within the
   wave, the whole group at a barrier; the wave's lanes meet. A wave's
   lanes run in step, so the lanes taking part, [m], need no naming. */
#define seg_xor(x, o, w, m) shfl(x, (int)lane() ^ (o))
#define seg_down(x, o, w, m) shfl(x, down(o, w))
#define lane_of(x, src) shfl(x, src)
#define warp_lane() lane()
D void meet(int G, unsigned) {
  if (G <= 32) wave_sync();
  else barrier();
}
#define warp_meet(m) wave_sync()

/* eig's groups of lanes: [x] of lane l + o within the aligned group of
   [w] lanes (else its own), the group's first lane's [x], and a barrier
   over the group, w a power of two at most 32. That a group whose
   neighbours took another branch needs no more than wave_sync rests on a
   wave running its active lanes in step, which no run on RDNA4 has
   checked for eig, so nx.amd's eig takes a block a matrix. */
#define lanes_down(x, o, w) shfl(x, down(o, w))
#define lanes_lead(x, w) shfl(x, (int)lane() & -(w))
#define lanes_sync(w) wave_sync()

/* A float's and a double's bits and back. */
#define f32_bits(x) __builtin_bit_cast(uint32_t, (float)(x))
#define f64_bits(x) __builtin_bit_cast(uint64_t, (double)(x))
#define bits_f32(b) __builtin_bit_cast(float, (uint32_t)(b))
#define bits_f64(b) __builtin_bit_cast(double, (uint64_t)(b))

/* Atomic and and max on LDS. */
#define shared_and(p, v)                                                      \
  __hip_atomic_fetch_and(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)
#define shared_max(p, v)                                                      \
  __hip_atomic_fetch_max(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP)

/* The elements [k] from [lt] by [g] below [n], [c] counting them, at
   most ROW: a loop unrolled, which stops at the first [k] past [n]. */
#define SP_ROWS(k, c, lt, n, g)                                               \
  _Pragma("unroll") for (int c = 0; c < ROW; c++)                             \
    if (const int k = (lt) + c * (g); k >= (n)) break; else

#endif
