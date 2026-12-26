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

/* Writes over each register that a function may write. */
static inline void overwrite_registers(void) {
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
  /* The upper half of each vector of 32 bytes. */
  if (__builtin_cpu_supports("avx")) __asm__ volatile("vzeroupper");
#elif defined(__aarch64__)
  __asm__ volatile(
      "mov x0, #-1\n mov x1, #-1\n mov x2, #-1\n mov x3, #-1\n"
      "mov x4, #-1\n mov x5, #-1\n mov x6, #-1\n mov x7, #-1\n"
      "mov x8, #-1\n mov x9, #-1\n mov x10, #-1\n mov x11, #-1\n"
      "mov x12, #-1\n mov x13, #-1\n mov x14, #-1\n mov x15, #-1\n"
      "mov x16, #-1\n mov x17, #-1\n"
      "movi v0.16b, #255\n movi v1.16b, #255\n movi v2.16b, #255\n"
      "movi v3.16b, #255\n movi v4.16b, #255\n movi v5.16b, #255\n"
      "movi v6.16b, #255\n movi v7.16b, #255\n"
      /* A call keeps the lower halves of these: the compiler saves them. */
      "movi v8.16b, #255\n movi v9.16b, #255\n movi v10.16b, #255\n"
      "movi v11.16b, #255\n movi v12.16b, #255\n movi v13.16b, #255\n"
      "movi v14.16b, #255\n movi v15.16b, #255\n movi v16.16b, #255\n"
      "movi v17.16b, #255\n movi v18.16b, #255\n movi v19.16b, #255\n"
      "movi v20.16b, #255\n movi v21.16b, #255\n movi v22.16b, #255\n"
      "movi v23.16b, #255\n movi v24.16b, #255\n movi v25.16b, #255\n"
      "movi v26.16b, #255\n movi v27.16b, #255\n movi v28.16b, #255\n"
      "movi v29.16b, #255\n movi v30.16b, #255\n movi v31.16b, #255\n"
      :
      :
      : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10",
        "x11", "x12", "x13", "x14", "x15", "x16", "x17", "v0", "v1", "v2", "v3",
        "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
        "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
        "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "cc");
#elif defined(__riscv) && __riscv_xlen == 64
  __asm__ volatile(
      "li t0, -1\n li t1, -1\n li t2, -1\n li t3, -1\n"
      "li t4, -1\n li t5, -1\n li t6, -1\n li a0, -1\n"
      "li a1, -1\n li a2, -1\n li a3, -1\n li a4, -1\n"
      "li a5, -1\n li a6, -1\n li a7, -1\n"
      "fmv.d.x ft0, t0\n fmv.d.x ft1, t0\n fmv.d.x ft2, t0\n fmv.d.x ft3, t0\n"
      "fmv.d.x ft4, t0\n fmv.d.x ft5, t0\n fmv.d.x ft6, t0\n fmv.d.x ft7, t0\n"
      "fmv.d.x ft8, t0\n fmv.d.x ft9, t0\n fmv.d.x ft10, t0\n fmv.d.x ft11, t0\n"
      "fmv.d.x fa0, t0\n fmv.d.x fa1, t0\n fmv.d.x fa2, t0\n fmv.d.x fa3, t0\n"
      "fmv.d.x fa4, t0\n fmv.d.x fa5, t0\n fmv.d.x fa6, t0\n fmv.d.x fa7, t0\n"
      :
      :
      : "t0", "t1", "t2", "t3", "t4", "t5", "t6", "a0", "a1", "a2", "a3", "a4",
        "a5", "a6", "a7", "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6",
        "ft7", "ft8", "ft9", "ft10", "ft11", "fa0", "fa1", "fa2", "fa3", "fa4",
        "fa5", "fa6", "fa7");
#if defined(__riscv_vector)
  __asm__ volatile(
      "vsetvli t0, zero, e8, m8, ta, ma\n"
      "vmv.v.i v0, -1\n vmv.v.i v8, -1\n"
      "vmv.v.i v16, -1\n vmv.v.i v24, -1\n"
      :
      :
      : "t0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30",
        "v31");
#endif
#endif
}

/* Writes 7 over [a]'s element, and into [out] its other arguments, then how far
   its frame is past a multiple of 16 bytes: 0 where the stack pointer was one
   at the call, as both conventions ask. */
static CALLED void called(int64_t *out, int32_t *a, const uint8_t *table,
                          int32_t small, int64_t wide, int32_t x) {
  out[0] = table[1];
  out[1] = small;
  out[2] = wide;
  out[3] = x;
  out[4] = (int64_t)((uintptr_t)__builtin_frame_address(0) % 16);
  *a = 7;
  overwrite_registers();
}

/* Adds [by] to each of the [n] bytes from [a]. */
static CALLED void added(uint8_t *a, int64_t n, bool by) {
  for (int64_t i = 0; i < n; i++) a[i] += by;
  overwrite_registers();
}

value tolk_test_called(value unit) {
  (void)unit;
  return Val_long((intnat)called);
}

value tolk_test_added(value unit) {
  (void)unit;
  return Val_long((intnat)added);
}
