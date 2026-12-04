# C in raven's libraries

This page is the contract for the C in raven's libraries, their stubs and
kernels. That C builds wherever OCaml 5 runs: Linux, macOS, Windows, and
unikernels such as MirageOS on Solo5 and Unikraft, whose C library holds
little more than what OCaml's runtime needs. A diff to library C keeps the
contract when every rule below holds. The [check](#the-check) enforces the
headers, symbols, primitives and constructors; review holds the rest.

## Portable code and platform code

*Portable code* names no platform. *Platform code* uses a facility that
some system has and another lacks or provides differently, such as a clock,
threads, files or a device. Platform code lives apart from portable code, in
one unit per facility:

- **A library**, when a target replaces the facility with its own: device
  access, files, processes, run-time compilation. rig's drivers have this
  shape: `rig.amd` holds the rings, and `rig.amd.amdgpu` and `rig.amd.pci`
  reach the GPU through amdgpu and through PCI. A platform library is named
  by its mechanism (`vfio`, `amdgpu`), with `.unix` when it goes through
  OCaml's `Unix`. A portable library depends neither on a platform library
  nor on `unix`.
- **A file**, when portable C needs the fact inline: the clock, the page
  size, threads, cache sizes, executable memory. Each such file holds one
  facility. A library's unrelated platform code is never grouped in one
  file.

Library C does not wrap a call that OCaml's `Unix` makes. The library's
OCaml calls `Unix` itself, which also covers Windows.

## What portable C uses

The floor is what OCaml's runtime already requires. A stub includes
`<caml/mlvalues.h>`, which includes `<stdlib.h>`, `<stdatomic.h>`,
`<inttypes.h>` and `<stdio.h>`, and the runtime requires threads, C11
atomics and thread-local storage. ocaml-solo5's nolibc, the C library of
MirageOS on Solo5, is the smallest C library OCaml runs on. Portable C uses
what nolibc implements, without the functions it aborts on or fails in, and
what OCaml's runtime itself requires of every system.

### Language

- C11 with the GCC and Clang extensions that compile to instructions on
  every 64-bit target: attributes, vector types, the bit and overflow
  `__builtin_*` functions, and every `__int128` operation but division,
  remainder and conversion to or from floating point. GCC and Clang are
  raven's compilers.
- `_Thread_local`.
- Atomics of at most 8 bytes.
- `asm` and intrinsics under a test of the architecture (`__x86_64__`,
  `__aarch64__`), whose `#else` is portable C or a refusal at run time.

### Headers

- C11's freestanding headers, `<float.h>`, `<iso646.h>`, `<limits.h>`,
  `<stdalign.h>`, `<stdarg.h>`, `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`
  and `<stdnoreturn.h>`, and `<stdatomic.h>`.
- The compiler's own headers: `<cpuid.h>`, `<immintrin.h>`, `<arm_neon.h>`.
- `<caml/*.h>`, for the symbols OCaml's runtime defines. Its internals,
  which `CAML_INTERNALS` exposes or a stub declares itself, may be used.
  The C of the `unix` and `threads` libraries is outside the runtime.
- The installed headers of the raven libraries in the library's
  `(libraries)`.
- The headers of the C library below, for its names.

`<complex.h>` is not among them. Complex arithmetic uses the compiler's
`_Complex`, `__real__`, `__imag__` and `__builtin_conj`.

### The C library

Portable C calls these functions and reads `errno`, and no other name of
the C library. The check reads this list.

```
<string.h>    memcpy memmove memset memcmp memchr strlen strnlen strcmp
              strncmp strchr strstr
<stdlib.h>    malloc calloc realloc free posix_memalign abort strtod strtol
<stdio.h>     snprintf vsnprintf
<errno.h>     errno
<sys/time.h>  gettimeofday
<unistd.h>    sysconf
<pthread.h>   pthread_mutex_init pthread_mutex_destroy pthread_mutex_lock
              pthread_mutex_unlock pthread_cond_init pthread_cond_destroy
```

with every function that OpenLibm's `openlibm_math.h`, which nolibc's
`<math.h>` includes, declares or calls from its macros (`isnan` of a
`double` calls the function `isnan`), and these constraints:

- `sysconf` is called with `_SC_PAGESIZE` alone.
- `errno` and the `E*` constants serve an `#else` that reports a facility
  as absent, such as with `ENOSYS`.
- `abs`, `labs` and `llabs` are absent from nolibc. Write the comparison.
- nolibc's `<math.h>` also defines the macros `complex` and `I`, so no
  identifier of portable C is `complex` or `I`.
- `qsort`, `strcpy`, `strerror`, `pthread_self` and the file functions are
  declared by nolibc but abort or fail there.

A condition variable's wait, timed wait, signal and broadcast, and
`pthread_create`, appear only in a branch for systems with threads
([Platform code](#platform-code)). nolibc's mutexes do nothing, which is
correct on its one core, and its waits and signals abort.

### Never

- A call into the compiler's support library on x86-64: no `__int128`
  division or remainder (`__divti3`, `__udivti3`, `__modti3`), no
  `__int128` conversion to or from floating point (`__floattidf`), no
  atomic wider than 8 bytes. On arm64 the outline atomics GCC calls
  (`__aarch64_ldadd8_acq_rel` and the like) are tolerated.
- `__builtin_cpu_supports`, `__builtin_cpu_is` and `__builtin_cpu_init`,
  which read `__cpu_model` from the support library. CPU features are read
  once, through `<cpuid.h>` or the system.
- `__attribute__((constructor))`. Initialisation runs from the library's
  OCaml initialiser.
- A test of `_MSC_VER`.

A library's `*_EXTERN` macro, which a public header defines under `_WIN32`
as Windows' DLL linkage needs, selects no behaviour. It is the one OS name
a portable header tests.

## Platform code

Inside platform code, each conditional chooses by one kind of key:

- A POSIX facility is keyed on its POSIX option macro from `<unistd.h>`,
  written `defined(_POSIX_X) && _POSIX_X >= 0`. An undefined macro reads
  as 0 in `#if`, so the test of `defined` is required. A system that
  defines the macro as `-1` lacks the facility. One that defines it as 0,
  as glibc does `_POSIX_MONOTONIC_CLOCK`, supports it for compilation and
  perhaps at run time. The code then checks the call's failure at run time
  and fails loudly.
- An operating system's own API is keyed on the system's name: `_WIN32`,
  `__APPLE__`, `__linux__`.
- The final `#else` uses the portable list alone, and gives the facility's
  meaning on a system without it: one core, a clock read through
  `gettimeofday`, a wait that returns immediately.

Never `__has_include`, `__has_builtin`, `__unix__`, or the `HAS_*` macros of
OCaml's `caml/s.h`, which describe the system the compiler was configured
on.

A system's name comes before any option macro: mingw-w64's `<pthread.h>`
defines `_POSIX_THREADS` and `_POSIX_CLOCK_SELECTION` on Windows. A timed
wait on the monotonic clock, which needs threads, clock selection and the
clock, reads:

```c
#if defined(_WIN32)
  /* Win32's condition variables */
#elif defined(__APPLE__)
  /* macOS's relative timed wait */
#elif defined(_POSIX_THREADS) && _POSIX_THREADS >= 0 && \
    defined(_POSIX_CLOCK_SELECTION) && _POSIX_CLOCK_SELECTION >= 0 && \
    defined(_POSIX_MONOTONIC_CLOCK) && _POSIX_MONOTONIC_CLOCK >= 0
  /* POSIX: Linux and Unikraft compile this branch */
#else
  /* no threads: return immediately, the caller loops */
#endif
```

## The check

`.github/c_contract.py` checks the C of each package's `lib/` on Linux
x86-64 and arm64 with GCC 14, in the CI job `c-contract`. It compiles every
object of every library's stubs as dune compiles it, with
`-ffreestanding -nostdinc`, the compiler's own headers, OCaml's headers and
nolibc's headers at a pinned revision. The OS names are undefined and
nolibc defines no POSIX option macro, so each platform conditional takes
its `#else`. It enforces five rules:

- **Headers.** Each header of nolibc or OpenLibm that a library's own C
  includes is in the lists of [Headers](#headers) and
  [The C library](#the-c-library), or is `<math.h>`, as the source's
  preprocessed text shows its `#include` lines. A header nolibc lacks is
  missing, and stops the compile: the headers after it are read once it
  is gone. An undeclared function is an error.
- **Symbols.** Each object refers only to the list above, to the symbols
  OCaml's runtime defines, to the C of its library and of the raven
  libraries it depends on, to those the linker gives position-independent
  code (`_GLOBAL_OFFSET_TABLE_`, and `__tls_get_addr` for `_Thread_local`),
  and to arm64's outline atomics. The C of `unix` and `threads` is none of
  these.
- **Primitives.** Each primitive a library's bytecode archive declares is
  defined by the C its symbols may refer to or by OCaml's runtime, whose
  primitives `ocamlrun -p` prints. Those of `unix` and `threads` count for
  no library. A primitive that the program linking a library defines by
  design is in the script's `PROGRAM_PRIMITIVES` with its reason:
  `quill.runner.boot` declares `quill_runner_boot_data`, which the C
  generated for each runner defines.
- **Constructors.** No object has a constructor section.
- **Tests.** No conditional of a library's sources, comments removed and
  continued lines joined, names `_MSC_VER`, `__has_include`,
  `__has_builtin`, `__unix__`, `__unix` or a `HAS_*` macro.

An object that does not compile is read in dune's own build of it instead:
for its sections, the symbols it defines, and among those it refers to,
OCaml's, raven's, and the functions nolibc's `stubs.c` defines as stubs
that abort, fail or do nothing. glibc's aliases of a function
(`__strcpy_chk`, `__isoc23_sscanf`, `fcntl64`) count as the function. Its
other calls into the C library are checked once it compiles.
That build takes the host's branches, so it can name a function only a
platform branch calls.

A compile error counts by the first name it carries, an identifier or a
header; an object whose errors carry none counts by its source file.

Review holds the rest: where platform code lives and where OS names
appear, whether a conditional takes the right key, `sysconf`'s argument,
the thread branches, and which libraries depend on `unix`.

The C of tests, benches and examples runs on the host that runs them, and
the contract does not cover it. The script lists any other C outside a
`lib/` with the reason it is not library C, and stops on C it does not
know, and on a library that gives C other than by `foreign_stubs`.

The script's header says how to run it locally. It lists what each library
breaks today by name, as GCC 14 on Linux finds it. A diff that fixes a
break deletes its name from the list, and the check names what to delete.
