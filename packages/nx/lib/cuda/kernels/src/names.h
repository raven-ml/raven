/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The names nx.cuda gives the kernels it shares with nx.amd
   (packages/nx/lib/gpu): a thread's place, a barrier, the words a step
   reads, the arithmetic la.h and fft.h call, the lanes' exchanges and
   meetings, and bits and atomics. */

#ifndef NX_CUDA_NAMES_H
#define NX_CUDA_NAMES_H

/* A device function, inlined; NOINLINE where a call bounds the code's
   size. */
#define D __device__ __forceinline__
#define NOINLINE __device__ __noinline__
#define SHARED __shared__

/* A thread's place and the block's barriers, as CUDA's own tokens: an
   inlined function in their place moves registers in eig_schur. */
#define tid() threadIdx.x
#define nthr() blockDim.x
#define bid_x() blockIdx.x
#define ngx() gridDim.x
#define bid_y() blockIdx.y
#define bid_z() blockIdx.z
#define ngy() gridDim.y
#define ngz() gridDim.z
#define barrier() __syncthreads()
#define barrier_or(x) __syncthreads_or(x)

/* A loop of a count known at run time, unrolled [n] times. */
#define UNROLL(n) _Pragma(NX_STR(unroll n))
#define NX_STR(x) #x

/* The arithmetic la.h and fft.h call, as CUDA's functions; ldexp_ is
   scalbn, as exact as ldexp. */
D float fma_(float a, float b, float c) { return fmaf(a, b, c); }
D double fma_(double a, double b, double c) { return fma(a, b, c); }
D float abs_(float x) { return fabsf(x); }
D double abs_(double x) { return fabs(x); }
D float sqrt_(float x) { return sqrtf(x); }
D double sqrt_(double x) { return sqrt(x); }
D float ldexp_(float x, int e) { return scalbnf(x, e); }
D double ldexp_(double x, int e) { return scalbn(x, e); }
D float copysign_(float x, float y) { return copysignf(x, y); }
D double copysign_(double x, double y) { return copysign(x, y); }
D int ilogb_(float x) { return ilogbf(x); }
D int ilogb_(double x) { return ilogb(x); }

/* The larger of a and b, the other one where one is NaN: fmax, one
   FMNMX. */
D float max_(float a, float b) { return fmaxf(a, b); }
D double max_(double a, double b) { return fmax(a, b); }

/* Whether the calling block is the last of [n] to take [ticket], zero
   before the first: then it stores it back to zero and sees what the
   others stored before they took it. */
D bool last_of(uint32_t *ticket, uint32_t n) {
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(ticket, 1u) == n - 1;
    if (last) *ticket = 0;
  }
  __syncthreads();
  if (!last) return false;
  __threadfence();
  return true;
}

/* The coordinate of index [i] along an axis of [n], [i] becoming the index
   over the axes before it. */
D bool is_small(int64_t) { return false; }
D int64_t split(int64_t &i, int64_t n, bool) {
  const int64_t c = i % n;
  i /= n;
  return c;
}

template <class T> using four = T[4];

/* A step's words passed as arguments: eig's QR sweeps an eigenvalue [q],
   and its matrices' workspace bytes. */
#define sp_qr(q) (q)
#define sp_eig_per nx_sp_eig_per

/* Jacobi's: its sweeps [s], the matrices a block holds and the bytes of
   one svd's arrays. */
#define sp_sweeps(s) (s)
#define sp_eigh_per nx_sp_eigh_per
#define sp_svd_per nx_sp_svd_per
#define sp_svd_span nx_sp_svd_span

/* Divide and conquer's: its matrices' workspace bytes and a secular
   equation's steps [s]. */
#define sp_dc_per nx_sp_dc_per
#define sp_steps(s) (s)

/* A block reflector's T, its matrices [b] bytes apart. */
#define sp_per(b) (b)

/* The tridiagonal reduction's: its matrices' workspace bytes. */
#define sp_td_per nx_sp_td_per

/* The bidiagonal reduction's: its matrices' layout [l] and field [f] of
   it, and the rotations a matrix may take, [l] K². */
#define SP_BD_LAYOUT(l, M, K, gc, t, r) nx_sp_bd l = nx_sp_bd_layout(M, K, gc, t, r)
#define SP_BD(l, f, F) ((l).f)
#define sp_rotations(l) (l)

/* Lane [l + o]'s [x] at lane l of a warp, l + o < 32, else its own;
   lane 0's at every lane; and at each of an aligned group of [w] lanes,
   w a power of two, the group's first lane's. */
#define lane_down(x, o) __shfl_down_sync(0xffffffffu, x, o)
#define lane_first(x) __shfl_sync(0xffffffffu, x, 0)
#define lane_lead(x, w) __shfl_sync(0xffffffffu, x, 0, w)

/* The same within the thread's aligned group of [w] lanes, w a power of
   two at most 32, and a barrier over the group: only the group's lanes
   take part, so the groups of a warp may diverge. */
#define lanes_mask(w)                                                         \
  ((w) == 32 ? 0xffffffffu : ((1u << (w)) - 1) << (threadIdx.x & 31 & -(w)))
#define lanes_down(x, o, w) __shfl_down_sync(lanes_mask(w), x, o, w)
#define lanes_lead(x, w) __shfl_sync(lanes_mask(w), x, 0, w)
#define lanes_sync(w) __syncwarp(lanes_mask(w))

/* svd's Jacobi at four blocks of 256 threads an SM, 64 registers a thread
   of an SM's 64K: its rounds are chains of barriers that more blocks hide. */
#define NX_JACOBI_BOUNDS __launch_bounds__(256, 4)

/* The maximum of the nthr() / 32 values of [sh], at every thread. */
template <class R> D R warps_max(const R *sh) {
  R x = sh[0];
  #pragma unroll 1
  for (int k = 1; k < nthr() / 32; k++) x = fmax(x, sh[k]);
  return x;
}

/* The factorisations' lanes: [x] of lane l ^ o, or of lane l + o (else
   its own), within segments of [w] lanes, [m] the warp's lanes taking
   part; [x] of lane [src]; the lane in its warp. A matrix's [G] threads
   meet: G <= 32 lanes, [m], at the warp's fence, more at the barrier; the
   warp's lanes [m] meet. */
#define seg_xor(x, o, w, m) __shfl_xor_sync(m, x, o, w)
#define seg_down(x, o, w, m) __shfl_down_sync(m, x, o, w)
#define lane_of(x, src) __shfl_sync(0xffffffffu, x, src)
#define warp_lane() (threadIdx.x % 32)
D void meet(int G, unsigned m) {
  if (G <= 32) __syncwarp(m);
  else __syncthreads();
}
#define warp_meet(m) __syncwarp(m)

/* A float's and a double's bits and back. */
#define f32_bits(x) __float_as_uint(x)
#define f64_bits(x) __double_as_longlong(x)
#define bits_f32(b) __uint_as_float(b)
#define bits_f64(b) __longlong_as_double(b)

/* Atomic and and max on shared memory. */
#define shared_and(p, v) atomicAnd(p, v)
#define shared_max(p, v) atomicMax(p, v)

/* The elements [k] from [lt] by [g] below [n], [c] counting them, at
   most ROW: a loop kept rolled. */
#define SP_ROWS(k, c, lt, n, g)                                               \
  _Pragma("unroll 1") for (int k = (lt), c = 0; k < (n); k += (g), c++)

#endif
