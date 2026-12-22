/* The CPU extensions lz has second paths for, read once into one word
   that every choice of path reads. */

#ifndef LZ_CPU_H
#define LZ_CPU_H

#include <stdbool.h>
#include <stdint.h>

/* x86-64: AVX2, VPCLMULQDQ and AVX-VNNI are set only where the operating
   system also saves the 256-bit registers. arm64: the CRC32 instructions
   and PMULL. */
enum {
  LZ_CPU_SSE41 = 1 << 0,
  LZ_CPU_PCLMUL = 1 << 1,
  LZ_CPU_AVX2 = 1 << 2,
  LZ_CPU_VPCLMUL = 1 << 3,
  LZ_CPU_AVX_VNNI = 1 << 4,
  LZ_CPU_BMI1 = 1 << 5,
  LZ_CPU_BMI2 = 1 << 6,
  LZ_CPU_LZCNT = 1 << 7,
  LZ_CPU_CRC32 = 1 << 8,
  LZ_CPU_PMULL = 1 << 9,
};

/* [lz_cpu] is the extensions of the CPU the program runs on, 0 until
   [lz_cpu_init] runs. */
extern uint32_t lz_cpu;

/* [lz_cpu_bmi2 ()] is whether the CPU runs what LZ_TARGET_BMI2 compiles
   (compiler.h). */
static inline bool lz_cpu_bmi2(void) {
  uint32_t bmi = LZ_CPU_BMI1 | LZ_CPU_BMI2 | LZ_CPU_LZCNT;
  return (lz_cpu & bmi) == bmi;
}

/* [lz_cpu_init ()] sets [lz_cpu]. lz_init calls it once, before any path
   is chosen. */
void lz_cpu_init(void);

#endif
