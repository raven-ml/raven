/* What the kernels ask of GCC and Clang, raven's compilers, beyond C11. */

#ifndef LZ_COMPILER_H
#define LZ_COMPILER_H

#include <stdint.h>

#define LZ_LIKELY(x) __builtin_expect(!!(x), 1)
#define LZ_UNLIKELY(x) __builtin_expect(!!(x), 0)

/* Inlined always, into the builds of a hot loop for an extension too. */
#define LZ_INLINE static inline __attribute__((always_inline))

/* Never inlined: what a hot loop seldom runs then takes none of its
   registers. */
#define LZ_NOINLINE static __attribute__((noinline))

/* [lz_high_bit x] is the index of the highest set bit of [x], which is not
   0. */
LZ_INLINE unsigned lz_high_bit(uint32_t x) {
  return 31 - (unsigned)__builtin_clz(x);
}

/* The target of a hot loop's second build on x86-64: BMI1, BMI2 and LZCNT,
   whose shifts and bit counts set no flags and take any register. Both
   builds give the same bytes and errors. The second runs where
   [lz_cpu_has(LZ_CPU_BMI2)] (cpu.h). */
#if defined(__x86_64__)
#define LZ_BMI2 1
#define LZ_TARGET_BMI2 __attribute__((target("bmi,bmi2,lzcnt")))
#else
#define LZ_BMI2 0
#endif

#endif
