/* The reading of the CPU's extensions: lz's only question to the machine.
   Off x86-64 and arm64 the word stays 0 and every call takes the generic
   paths. */

#include "cpu.h"
#include "checksum_paths.h"

_Atomic uint32_t lz_cpu;

#if defined(__x86_64__)
#include <cpuid.h>

/* CPUID leaf 1 ECX: PCLMULQDQ bit 1, SSE4.1 bit 19, OSXSAVE bit 27, AVX
   bit 28; leaf 7 subleaf 0 EBX: BMI1 bit 3, AVX2 bit 5, BMI2 bit 8, ECX:
   VPCLMULQDQ bit 10; leaf 7 subleaf 1 EAX: AVX-VNNI bit 4; leaf 0x80000001
   ECX: LZCNT bit 5. The 256-bit registers need the operating system to
   save them: XCR0 bits 1 and 2, read by XGETBV. Intel SDM vol. 2A, CPUID;
   vol. 1, section 14.3. */
static uint32_t read_cpu(void) {
  unsigned a, b, c, d;
  uint32_t w = LZ_CPU_SSE2;
  if (!__get_cpuid(1, &a, &b, &c, &d)) return w;
  bool pclmul = ((c >> 1) & 1) && ((c >> 19) & 1);
  if (pclmul) w |= LZ_CPU_PCLMUL;

  bool ymm = false;
  if (((c >> 27) & 1) && ((c >> 28) & 1)) {
    unsigned lo, hi;
    __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    ymm = (lo & 6) == 6;
  }

  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return w;
  bool bmi = ((b >> 3) & 1) && ((b >> 8) & 1);
  bool avx2 = ymm && ((b >> 5) & 1);
  if (avx2) w |= LZ_CPU_AVX2;
  if (avx2 && pclmul && ((c >> 10) & 1)) w |= LZ_CPU_VPCLMUL;
  if (avx2 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1))
    w |= LZ_CPU_VNNI;
  if (bmi && __get_cpuid(0x80000001, &a, &b, &c, &d) && ((c >> 5) & 1))
    w |= LZ_CPU_BMI2;
  return w;
}

#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>

/* AT_HWCAP's bits for arm64: HWCAP_PMULL 1 << 4, HWCAP_CRC32 1 << 7
   (Linux, arch/arm64/include/uapi/asm/hwcap.h). */
static uint32_t read_cpu(void) {
  unsigned long h = getauxval(AT_HWCAP);
  if (!((h >> 7) & 1)) return 0;
  return LZ_CPU_CRC32 | ((h >> 4) & 1 ? LZ_CPU_PMULL : 0);
}

#elif defined(__aarch64__)
/* Elsewhere, as on macOS, what the compiler's target promises: Apple's
   arm64 target has both, so every host that runs the program has them. */
static uint32_t read_cpu(void) {
#if defined(__ARM_FEATURE_CRC32) && defined(__ARM_FEATURE_AES)
  return LZ_CPU_CRC32 | LZ_CPU_PMULL;
#elif defined(__ARM_FEATURE_CRC32)
  return LZ_CPU_CRC32;
#else
  return 0;
#endif
}

#else
static uint32_t read_cpu(void) { return 0; }
#endif

uint32_t lz_cpu_read(void) {
  uint32_t w = read_cpu();
  if (!lz_crc32_pclmul) w &= ~LZ_CPU_PCLMUL;
  if (!lz_adler32_avx2) w &= ~LZ_CPU_AVX2;
  if (!lz_crc32_vpclmul) w &= ~LZ_CPU_VPCLMUL;
  if (!lz_adler32_vnni) w &= ~LZ_CPU_VNNI;
  if (!lz_crc32_arm) w &= ~LZ_CPU_CRC32;
  if (!lz_crc32_pmull) w &= ~LZ_CPU_PMULL;
  return w;
}
