/* The second builds of lz's kernels that the program's CPU runs, in one
   word: every choice of build made as the program runs reads it, and
   nothing else. */

#ifndef LZ_CPU_H
#define LZ_CPU_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

/* One bit for each build, set where the CPU has all that build needs. On
   x86-64: SSE2, which every CPU has, for deflate's rebase alone, since
   Zstandard's row_mask takes its SSE2 form from the compiler; BMI1, BMI2
   and LZCNT (compiler.h); PCLMULQDQ and SSE4.1; AVX2; VPCLMULQDQ with the
   two before; AVX-VNNI and AVX2. The last three also need the operating
   system to save the 256-bit registers. On arm64: the CRC32 instructions;
   those and PMULL.
   The bits are in the order of lz.ml's [Cpu.extension]. */
enum {
  LZ_CPU_SSE2 = 1 << 0,
  LZ_CPU_BMI2 = 1 << 1,
  LZ_CPU_PCLMUL = 1 << 2,
  LZ_CPU_AVX2 = 1 << 3,
  LZ_CPU_VPCLMUL = 1 << 4,
  LZ_CPU_VNNI = 1 << 5,
  LZ_CPU_CRC32 = 1 << 6,
  LZ_CPU_PMULL = 1 << 7,
};

/* 0 until lz_init sets it to [lz_cpu_read ()], before any kernel can run.
   Only the tests write it after that, to run the other builds.

   It may change at any time, inside a call too. The builds of a kernel
   start from the same state and leave the same, and a kernel reads the
   word each time it enters one, never inside its loop. So a stream may go
   on in any build at any such point, and no state records one. */
extern _Atomic uint32_t lz_cpu;

/* [lz_cpu_has b] is whether to take the build [b]. */
static inline bool lz_cpu_has(uint32_t b) {
  return (atomic_load_explicit(&lz_cpu, memory_order_relaxed) & b) != 0;
}

/* The CPU's word: the CPU's extensions, less the checksum builds the C
   compiler could not make (checksum_paths.h). */
uint32_t lz_cpu_read(void);

#endif
