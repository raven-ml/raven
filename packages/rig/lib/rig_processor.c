/*---------------------------------------------------------------------------
   Copyright (c) 2026 The Raven authors. All rights reserved.
   SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*/

/* The host's processor: its instruction set, the features cpu.ml reads,
   and its caches, rig_host_cache_bytes. */

/* -std=c11 hides POSIX's names in glibc's headers: _DEFAULT_SOURCE asks
   for them. */
#define _DEFAULT_SOURCE

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CAML_NAME_SPACE
#include <caml/alloc.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#if defined(__riscv)
#include <sys/auxv.h>
#endif
#include <unistd.h>
#endif

#if defined(__x86_64__)
#include <cpuid.h>
#endif

#include "rig.h"

/* Each system's read_cache answers the bytes of cache [c], 0 where it
   states none. L1D is the largest level-1 data cache of a core; L2 the
   largest core's share of a level-2 cache, its bytes over the cores that
   share it, the whole cache where the system does not say which. A core's
   hardware threads count once. */

#if defined(_WIN32)

typedef PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record;

/* The records of [relation] from GetLogicalProcessorInformationEx, of
   [len] bytes, which a first call sizes and a second fills; NULL if
   none. */
static char *records(LOGICAL_PROCESSOR_RELATIONSHIP relation, DWORD *len) {
  *len = 0;
  GetLogicalProcessorInformationEx(relation, NULL, len);
  char *rs = *len > 0 ? malloc(*len) : NULL;
  if (rs != NULL &&
      !GetLogicalProcessorInformationEx(relation, (record)rs, len)) {
    free(rs);
    return NULL;
  }
  return rs;
}

/* The cores, of the RelationProcessorCore records [cs] of [len] bytes, in
   every processor group, whose logical processors meet [mask]. A core lies
   in one group. */
static size_t cores_in(const char *cs, DWORD len, const GROUP_AFFINITY *mask) {
  size_t n = 0;
  for (DWORD at = 0; cs != NULL && at < len; at += ((record)(cs + at))->Size) {
    const GROUP_AFFINITY *g = &((record)(cs + at))->Processor.GroupMask[0];
    if (g->Group == mask->Group && (g->Mask & mask->Mask) != 0) n++;
  }
  return n;
}

static size_t read_cache(enum rig_cache want) {
  DWORD len, clen = 0;
  char *rs = records(RelationCache, &len);
  char *cs = NULL;
  if (want == RIG_CACHE_L2) cs = records(RelationProcessorCore, &clen);
  size_t best = 0;
  for (DWORD at = 0; rs != NULL && at < len; at += ((record)(rs + at))->Size) {
    const CACHE_RELATIONSHIP *c = &((record)(rs + at))->Cache;
    size_t n = c->CacheSize;
    if (want == RIG_CACHE_L2) {
      if (c->Level != 2 || c->Type == CacheInstruction) continue;
      size_t sharing = cores_in(cs, clen, &c->GroupMask);
      if (sharing > 0) n /= sharing;
    }
    if (want == RIG_CACHE_L1D && !(c->Level == 1 && c->Type == CacheData))
      continue;
    if (n > best) best = n;
  }
  free(cs);
  free(rs);
  return best;
}

#elif defined(__APPLE__)

/* The value of the sysctl [name], of 4 or 8 bytes, or 0. */
static size_t sysctl_bytes(const char *name) {
  union {
    int32_t i32;
    int64_t i64;
  } v = {0};
  size_t size = sizeof v;
  if (sysctlbyname(name, &v, &size, NULL, 0) != 0) return 0;
  if (size == sizeof v.i32) return v.i32 > 0 ? (size_t)v.i32 : 0;
  if (size == sizeof v.i64) return v.i64 > 0 ? (size_t)v.i64 : 0;
  return 0;
}

/* perflevel0 is the performance cores, and each perflevel a kind of core.
   The last level is the L3 where there is one, as on Intel Macs, else
   perflevel0's L2: macOS states no system cache, as the M1 Max's 48 MB.
   cpusperl2 counts logical processors, two a core on Intel Macs with
   Hyper-Threading, so a perflevel's cores sharing an L2 are cpusperl2
   times its physicalcpu over its logicalcpu. */
static size_t read_cache(enum rig_cache c) {
  if (c == RIG_CACHE_L1D) return sysctl_bytes("hw.perflevel0.l1dcachesize");
  if (c == RIG_CACHE_LAST) {
    size_t l3 = sysctl_bytes("hw.l3cachesize");
    return l3 > 0 ? l3 : sysctl_bytes("hw.perflevel0.l2cachesize");
  }
  size_t best = 0, levels = sysctl_bytes("hw.nperflevels");
  char name[48];
  for (size_t i = 0; i < levels; i++) {
    snprintf(name, sizeof name, "hw.perflevel%zu.l2cachesize", i);
    size_t n = sysctl_bytes(name);
    snprintf(name, sizeof name, "hw.perflevel%zu.cpusperl2", i);
    size_t sharing = sysctl_bytes(name);
    snprintf(name, sizeof name, "hw.perflevel%zu.physicalcpu", i);
    size_t cores = sysctl_bytes(name);
    snprintf(name, sizeof name, "hw.perflevel%zu.logicalcpu", i);
    size_t threads = sysctl_bytes(name);
    if (cores > 0 && threads > 0) sharing = sharing * cores / threads;
    if (sharing > 0) n /= sharing;
    if (n > best) best = n;
  }
  return best;
}

#elif defined(__linux__)

/* Reads the first line of [path] into [buf]: 0 if there is none. */
static int first_line(const char *path, char *buf, int n) {
  FILE *f = fopen(path, "r");
  if (f == NULL) return 0;
  int ok = fgets(buf, n, f) != NULL;
  fclose(f);
  return ok;
}

/* Reads the first line of cpu[cpu]/cache/index[index]/[file] of
   sysfs-devices-system-cpu into [buf]: 0 if there is none. */
static int sysfs(long cpu, int index, const char *file, char *buf, int n) {
  char path[96];
  snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%ld/cache/index%d/%s",
           cpu, index, file);
  return first_line(path, buf, n);
}

/* Whether [cpu] is the first processor of its core, the first of its
   topology/thread_siblings_list; every processor is where the file is
   absent. */
static int first_of_core(long cpu) {
  char path[96], buf[256];
  snprintf(path, sizeof path,
           "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", cpu);
  if (!first_line(path, buf, sizeof buf)) return 1;
  return strtol(buf, NULL, 10) == cpu;
}

/* The bytes of an index's size file, as "48K", or 0. An index whose size
   the firmware does not describe, as on some arm64 machines, has none. */
static size_t size_bytes(long cpu, int index) {
  char size[24];
  if (!sysfs(cpu, index, "size", size, sizeof size)) return 0;
  char *unit;
  unsigned long n = strtoul(size, &unit, 10);
  return (size_t)n << (*unit == 'M' ? 20 : *unit == 'K' ? 10 : 0);
}

/* The cores of the processors of a shared_cpu_list, as "0-3,8": a core's
   processors, its hardware threads, count once. */
static size_t cores(const char *list) {
  size_t n = 0;
  for (const char *p = list; *p >= '0' && *p <= '9';) {
    char *end;
    long first = strtol(p, &end, 10), last = first;
    if (*end == '-') last = strtol(end + 1, &end, 10);
    for (long cpu = first; cpu <= last; cpu++) n += first_of_core(cpu);
    if (*end != ',') break;
    p = end + 1;
  }
  return n;
}

/* The bytes of [cpu]'s data or unified cache at [level], or 0, and in
   [sharing] the cores that share it. */
static size_t level_bytes(long cpu, int level, size_t *sharing) {
  char buf[256];
  for (int i = 0; sysfs(cpu, i, "level", buf, sizeof buf); i++) {
    if (strtol(buf, NULL, 10) != level) continue;
    if (!sysfs(cpu, i, "type", buf, sizeof buf) ||
        strcmp(buf, "Instruction\n") == 0)
      continue;
    if (sysfs(cpu, i, "shared_cpu_list", buf, sizeof buf))
      *sharing = cores(buf);
    return size_bytes(cpu, i);
  }
  return 0;
}

/* L1D and L2 are over every processor's caches, the last level the
   largest of processor 0's. */
static size_t read_cache(enum rig_cache c) {
  char level[8];
  size_t best = 0;
  if (c == RIG_CACHE_LAST) {
    for (int i = 0; sysfs(0, i, "level", level, sizeof level); i++) {
      size_t n = size_bytes(0, i);
      if (n > best) best = n;
    }
    return best;
  }
  long cpus = sysconf(_SC_NPROCESSORS_CONF);
  for (long cpu = 0; cpu < cpus; cpu++) {
    size_t sharing = 0;
    size_t n = level_bytes(cpu, c == RIG_CACHE_L1D ? 1 : 2, &sharing);
    if (c == RIG_CACHE_L2 && sharing > 0) n /= sharing;
    if (n > best) best = n;
  }
  return best;
}

#else

static size_t read_cache(enum rig_cache c) {
  (void)c;
  return 0;
}

#endif

/* Each cache's bytes, UNREAD until a call reads them. The system states
   the same bytes at every read, so two first calls at once store the
   same. */
#define UNREAD SIZE_MAX

static _Atomic size_t caches[RIG_CACHE_LAST + 1] = {UNREAD, UNREAD, UNREAD};

size_t rig_host_cache_bytes(enum rig_cache c) {
  size_t n = atomic_load_explicit(&caches[c], memory_order_relaxed);
  if (n != UNREAD) return n;
  n = read_cache(c);
  atomic_store_explicit(&caches[c], n, memory_order_relaxed);
  return n;
}

value caml_rig_host_cache_bytes(value v_unit) {
  (void)v_unit;
  return Val_long((intnat)rig_host_cache_bytes(RIG_CACHE_LAST));
}

/* The host's instruction set: the one this code is compiled for, named as
   Linux's uname names it, but arm64, which macOS's name is; "" for one this
   file does not list. The compiler names it: the system's uname names the
   kernel's, which a 32-bit process on a 64-bit kernel does not run. */
value caml_rig_instruction_set(value unit) {
  (void)unit;
#if defined(__x86_64__)
  return caml_copy_string("x86_64");
#elif defined(__aarch64__)
  return caml_copy_string("arm64");
#elif defined(__powerpc64__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  return caml_copy_string("ppc64le");
#elif defined(__powerpc64__)
  return caml_copy_string("ppc64");
#elif defined(__s390x__)
  return caml_copy_string("s390x");
#elif defined(__riscv) && __riscv_xlen == 64
  return caml_copy_string("riscv64");
#elif defined(__loongarch64)
  return caml_copy_string("loongarch64");
#else
  return caml_copy_string("");
#endif
}

/* Whether macOS states that the processor has FEAT_FP16, half-precision
   arithmetic in floating point and Advanced SIMD, as
   hw.optional.arm.FEAT_FP16; false on another system. Linux states it as
   HWCAP_FPHP and HWCAP_ASIMDHP, which rig reads once a run on Linux arm64
   has checked them. */
value caml_rig_arm64_fp16(value unit) {
  (void)unit;
#if defined(__APPLE__) && defined(__aarch64__)
  return Val_bool(sysctl_bytes("hw.optional.arm.FEAT_FP16") == 1);
#else
  return Val_false;
#endif
}

/* The words that state an x86-64 processor's level and features ([cpu.ml]):
   CPUID.01H:ECX, CPUID.07H.00H:EBX and ECX, CPUID.07H.01H:EAX,
   CPUID.80000001H:ECX and the low half of XCR0, each 0 where the processor
   has no such leaf. XGETBV runs only where
   CPUID.01H:ECX.OSXSAVE[27] is 1, which enables it (Intel SDM vol. 1, §14.3),
   and XCR0 is 0 otherwise. All are 0 off x86-64. */
value caml_rig_x86_words(value unit) {
  (void)unit;
  uint32_t w[6] = {0};
#if defined(__x86_64__)
  unsigned a, b, c, d;
  if (__get_cpuid(1, &a, &b, &c, &d)) w[0] = c;
  if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
    w[1] = b;
    w[2] = c;
    /* EAX is the greatest subleaf. */
    if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) w[3] = a;
  }
  if (__get_cpuid(0x80000001, &a, &b, &c, &d)) w[4] = c;
  if ((w[0] >> 27) & 1) {
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    (void)hi;
    w[5] = lo;
  }
#endif
  value words = caml_alloc_tuple(6);
  for (int i = 0; i < 6; i++) Store_field(words, i, Val_long((intnat)w[i]));
  return words;
}

#if defined(__linux__) && defined(__riscv) && __riscv_xlen == 64

/* The bits of riscv_hwprobe's key RISCV_HWPROBE_KEY_IMA_EXT_0, the
   extensions that every processor has, or 0 on a kernel without the call or
   the key (Linux 6.4; Documentation/arch/riscv/hwprobe.rst). The number and
   the pair are the kernel's, which older headers lack. */
#define SYS_HWPROBE 258
#define KEY_IMA_EXT_0 4

static uint64_t extensions(void) {
  struct {
    int64_t key;
    uint64_t value;
  } pair = {KEY_IMA_EXT_0, 0};
  if (syscall(SYS_HWPROBE, &pair, (size_t)1, (size_t)0, NULL, 0U) != 0)
    return 0;
  return pair.key == KEY_IMA_EXT_0 ? pair.value : 0;
}

/* The bytes of a vector register, from the register vlenb, or 0 where the
   process may not run V 1.0: riscv_hwprobe states that version, and the
   auxiliary vector has V only where the process may use it. The auxiliary
   vector alone does not serve, since the kernels of processors with the draft
   0.7.1 state that one as V there. */
#define IMA_V (1 << 2)

static uint64_t vector_bytes(void) {
  uint64_t vlenb;
  if (!(extensions() & IMA_V)) return 0;
  if (!((getauxval(AT_HWCAP) >> ('V' - 'A')) & 1)) return 0;
  __asm__ volatile("csrr %0, 0xc22" : "=r"(vlenb));
  return vlenb;
}

#else

static uint64_t extensions(void) { return 0; }
static uint64_t vector_bytes(void) { return 0; }

#endif

/* What states a riscv64 host's features (cpu.ml): the bits of
   RISCV_HWPROBE_KEY_IMA_EXT_0 an OCaml int holds, and the bytes of a vector
   register. Both are 0 off Linux's riscv64. */
value caml_rig_riscv64_words(value unit) {
  (void)unit;
  value words = caml_alloc_tuple(2);
  Store_field(words, 0, Val_long((intnat)extensions()));
  Store_field(words, 1, Val_long((intnat)vector_bytes()));
  return words;
}
