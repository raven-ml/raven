/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The targets' tables, each filled when nx.cpu initialises on a host that
   runs it, and the one the kernels run: the best whose instructions the
   host has.

   On x86-64 every other unit of nx.cpu is compiled for its floor, AVX2,
   FMA, F16C and BMI2 (probe/avx2.ml), under which the C compiler also
   takes SSE3 to SSE4.2 and POPCNT, and so needs AVX, AVX2, FMA, F16C,
   BMI2, SSE4.2 and POPCNT (CPUID leaves 1 and 7), and an operating system
   that saves the 256-bit registers across a switch (XCR0's bits 1 and 2,
   read with XGETBV once CPUID reports OSXSAVE). Intel SDM vol. 2A, CPUID;
   vol. 1, §14.3. AVX gates the SSE instructions the compiler encodes with
   VEX; SSE4.2's CRC32 and POPCNT have no such encoding, and the x86-64
   psABI asks for their detection "even if all current CPUs implement
   certain CPU features together". This is no level of the psABI:
   x86-64-v3 also has BMI1, LZCNT and MOVBE, which these flags do not take.
   This unit is compiled for the architecture's baseline, so that its check
   runs on any host. A table's fill is code of the other units, so
   nx_cpu_init raises before it fills one on a host without the floor. */

#include <stdatomic.h>
#include <string.h>

#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#include "cpu.h"
#include "rig.h"

#if defined(__x86_64__)
#include <cpuid.h>
#endif

/* Whether a processor whose CPUID.01H:ECX is [ecx1] and CPUID.07H.00H:EBX
   [ebx7], under XCR0 [xcr0], runs the other units. */
static int floor_holds(uint32_t ecx1, uint32_t ebx7, uint64_t xcr0) {
  const uint32_t leaf1 = (1u << 12)   /* FMA */
                         | (1u << 20) /* SSE4_2 */
                         | (1u << 23) /* POPCNT */
                         | (1u << 27) /* OSXSAVE */
                         | (1u << 28) /* AVX */
                         | (1u << 29) /* F16C */;
  const uint32_t leaf7 = (1u << 5) /* AVX2 */ | (1u << 8) /* BMI2 */;
  return (ecx1 & leaf1) == leaf1 && (ebx7 & leaf7) == leaf7 &&
         (xcr0 & 6) == 6; /* XMM and YMM state */
}

value nx_cpu_floor_holds(value ecx1, value ebx7, value xcr0) {
  return Val_bool(floor_holds((uint32_t)Long_val(ecx1),
                              (uint32_t)Long_val(ebx7),
                              (uint64_t)Long_val(xcr0)));
}

#if defined(__x86_64__)

static int has_avx2(void) {
  unsigned a, b, c, d;
  uint32_t ecx1 = 0, ebx7 = 0;
  uint64_t xcr0 = 0;
  if (__get_cpuid(1, &a, &b, &c, &d)) ecx1 = c;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) ebx7 = b;
  /* XGETBV runs only where OSXSAVE enables it. */
  if ((ecx1 >> 27) & 1) {
    unsigned lo, hi;
    __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    xcr0 = ((uint64_t)hi << 32) | lo;
  }
  return floor_holds(ecx1, ebx7, xcr0);
}

/* AVX-VNNI-INT8: CPUID leaf 7 subleaf 1, EDX bit 4 (Intel SDM vol. 2A), its
   state the AVX state has_avx2 checks. */
static int has_vnni_int8(void) {
  unsigned a, b, c, d;
  if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return 0;
  return (d >> 4) & 1;
}
#endif

int64_t nx_cpu_l2, nx_cpu_l1, nx_cpu_llc;

nx_cpu_target nx_cpu_base = {.name = "base"};

#if defined(__APPLE__) && defined(__aarch64__)
nx_cpu_target nx_cpu_amx;
#endif

const nx_cpu_target *nx_cpu_table = &nx_cpu_base;

/* The caches' bytes where the host does not state them, the least of the
   x86-64 and Apple hosts nx.cpu tunes for: 32 KiB of L1 data cache, 256
   KiB of L2 a core and 8 MiB of the largest cache. */
#define L1_UNKNOWN (32 * 1024)
#define L2_UNKNOWN (256 * 1024)
#define LLC_UNKNOWN (8 * 1024 * 1024)

/* The bytes of the host's cache [c] (rig.h), [unknown] where the host does
   not state them. */
static int64_t cache(enum rig_cache c, int64_t unknown) {
  size_t n = rig_host_cache_bytes(c);
  return n > 0 ? (int64_t)n : unknown;
}

/* Whether nx_cpu_init has done its work: a toplevel that loads Nx_cpu
   twice runs its initialiser twice, while the first run's tables and key
   may be in use. It is set once the work is done, so a run that raised
   is run again in full. */
static atomic_int initialised;

/* Raises Failure where the host lacks the instructions nx.cpu is compiled
   for or the system refuses the key of its threads' scratch, else reads
   the host's caches and fills the tables, at its first call. Nx_cpu's
   initialiser calls it first, and its externals are the only way into
   nx.cpu's C, so it runs before any kernel. */
value nx_cpu_init(value unit) {
  (void)unit;
#if defined(__x86_64__)
  if (!has_avx2())
    caml_failwith("nx.cpu needs AVX2, FMA, F16C, BMI2, SSE4.2 and POPCNT; "
                  "this host lacks one");
#endif
  if (atomic_load(&initialised)) return Val_unit;
  if (!nx_cpu_scratch_init())
    caml_failwith("nx.cpu: the system refuses a key for its threads' "
                  "scratch");
  nx_cpu_l1 = cache(RIG_CACHE_L1D, L1_UNKNOWN);
  nx_cpu_l2 = cache(RIG_CACHE_L2, L2_UNKNOWN);
  nx_cpu_llc = cache(RIG_CACHE_LAST, LLC_UNKNOWN);
  nx_cpu_set_gemm(&nx_cpu_base);
#if defined(__aarch64__)
  nx_cpu_set_neon(&nx_cpu_base);
#endif
#if defined(__x86_64__)
  nx_cpu_set_avx2(&nx_cpu_base);
  if (has_vnni_int8()) nx_cpu_set_vnni(&nx_cpu_base);
#endif
#if defined(__APPLE__) && defined(__aarch64__)
  /* amx is base with the matrix unit's kernels. */
  if (nx_cpu_has_amx()) {
    nx_cpu_amx = nx_cpu_base;
    nx_cpu_amx.name = "amx";
    nx_cpu_set_amx(&nx_cpu_amx);
    nx_cpu_table = &nx_cpu_amx;
  }
#endif
  atomic_store(&initialised, 1);
  return Val_unit;
}

/* Tables for tests */

#define MAX_TABLES 2

/* Fills [t] with the tables the host runs, base first and the best last,
   and answers how many. */
static int host_tables(const nx_cpu_target **t) {
  int n = 0;
  t[n++] = &nx_cpu_base;
#if defined(__APPLE__) && defined(__aarch64__)
  if (nx_cpu_amx.name != NULL) t[n++] = &nx_cpu_amx;
#endif
  return n;
}

value nx_cpu_targets(value unit) {
  CAMLparam1(unit);
  CAMLlocal2(l, cell);
  const nx_cpu_target *t[MAX_TABLES];
  int n = host_tables(t);
  l = Val_emptylist;
  for (int i = n - 1; i >= 0; i--) {
    cell = caml_alloc(2, Tag_cons);
    Store_field(cell, 0, caml_copy_string(t[i]->name));
    Store_field(cell, 1, l);
    l = cell;
  }
  CAMLreturn(l);
}

/* Sets nx_cpu_llc to [bytes] and answers its value before: with_cache's
   scope. */
value nx_cpu_swap_llc(value bytes) {
  value was = Val_long(nx_cpu_llc);
  nx_cpu_llc = Long_val(bytes);
  return was;
}

/* Makes the host's table named [name] the one the kernels run, and answers
   the name of the one they ran before. */
value nx_cpu_swap_target(value name) {
  CAMLparam1(name);
  const nx_cpu_target *t[MAX_TABLES];
  int n = host_tables(t);
  for (int i = 0; i < n; i++) {
    if (strcmp(t[i]->name, String_val(name)) != 0) continue;
    const char *was = nx_cpu_table->name;
    nx_cpu_table = t[i];
    CAMLreturn(caml_copy_string(was));
  }
  caml_invalid_argument("Nx_cpu.with_target: not a table the host runs");
}
