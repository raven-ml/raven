/* Functions that compiled code calls at their address. */

#include <stdbool.h>
#include <stdint.h>

#include <caml/mlvalues.h>

/* Kernels call by System V on x86-64, on Windows too. */
#if defined(_WIN32) && defined(__x86_64__)
#define CALLED __attribute__((sysv_abi))
#else
#define CALLED
#endif

/* Writes 7 over [a]'s element, and into [out] its other arguments, then how far
   its frame is past a multiple of 16 bytes: 0 where the stack pointer was one
   at the call, as both conventions ask. On x86-64 no register that it may write
   keeps what it held. */
static CALLED void called(int64_t *out, int32_t *a, const uint8_t *table,
                          int32_t small, int64_t wide, int32_t x) {
  out[0] = table[1];
  out[1] = small;
  out[2] = wide;
  out[3] = x;
  out[4] = (int64_t)((uintptr_t)__builtin_frame_address(0) % 16);
  *a = 7;
#if defined(__x86_64__)
  __asm__ volatile(
      "mov $-1, %%rax\n mov $-1, %%rcx\n mov $-1, %%rdx\n mov $-1, %%rsi\n"
      "mov $-1, %%rdi\n mov $-1, %%r8\n mov $-1, %%r9\n mov $-1, %%r10\n"
      "mov $-1, %%r11\n"
      "pcmpeqd %%xmm0, %%xmm0\n pcmpeqd %%xmm1, %%xmm1\n"
      "pcmpeqd %%xmm2, %%xmm2\n pcmpeqd %%xmm3, %%xmm3\n"
      "pcmpeqd %%xmm4, %%xmm4\n pcmpeqd %%xmm5, %%xmm5\n"
      "pcmpeqd %%xmm6, %%xmm6\n pcmpeqd %%xmm7, %%xmm7\n"
      "pcmpeqd %%xmm8, %%xmm8\n pcmpeqd %%xmm9, %%xmm9\n"
      "pcmpeqd %%xmm10, %%xmm10\n pcmpeqd %%xmm11, %%xmm11\n"
      "pcmpeqd %%xmm12, %%xmm12\n pcmpeqd %%xmm13, %%xmm13\n"
      "pcmpeqd %%xmm14, %%xmm14\n pcmpeqd %%xmm15, %%xmm15\n"
      :
      :
      : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "xmm0",
        "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
        "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc");
#endif
}

/* Adds [by] to each of the [n] bytes from [a]. */
static CALLED void added(uint8_t *a, int64_t n, bool by) {
  for (int64_t i = 0; i < n; i++) a[i] += by;
}

value tolk_test_called(value unit) {
  (void)unit;
  return Val_long((intnat)called);
}

value tolk_test_added(value unit) {
  (void)unit;
  return Val_long((intnat)added);
}
