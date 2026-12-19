/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The names nx.cuda gives the kernels it shares with nx.amd
   (packages/nx/lib/gpu): a thread's place, a barrier, the words a step
   reads. */

#ifndef NX_CUDA_NAMES_H
#define NX_CUDA_NAMES_H

/* A device function, inlined; NOINLINE where a call bounds the code's
   size. */
#define D __device__ __forceinline__
#define NOINLINE __device__ __noinline__
#define SHARED __shared__

/* A thread's place and the block's barrier, as CUDA's own tokens: an
   inlined function in their place moves registers in eig_schur. */
#define tid() threadIdx.x
#define nthr() blockDim.x
#define bid_x() blockIdx.x
#define ngx() gridDim.x
#define barrier() __syncthreads()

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

#endif
