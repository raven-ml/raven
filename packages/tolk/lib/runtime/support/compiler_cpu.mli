(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The compiler of C for processors.

    Clang compiles the source to a relocatable ELF object that is freestanding:
    it links against nothing, so a loader places it in memory and runs it as it
    is, taking each function it does not define from the process. Where the
    processor lacks an instruction, Clang calls the C math library instead, such
    as [truncf] for a truncation without SSE4.1 and [fmaf] for a fused
    multiply-add without FMA, which the process holds; the half conversions it
    would call from its own runtime, which no library of the process holds, each
    object whose source names a half type defines ({!clang}). The Clang run is
    {!Setting.cc} when the compiler is made. *)

val clang : string -> Renderer.Compiler.t
(** [clang arch] is the compiler of C source to objects for [arch], written
    [MACHINE[-SYSTEM],CPU[,FEATURE]...], as in ["x86_64,znver2,avx,-avx512f"]:
    - [MACHINE] is [x86_64], [arm64] or [riscv64];
    - [SYSTEM] is the operating system the code runs on. [x86_64-windows]
      compiles for Windows' calling convention, that of the process's functions,
      which the object calls by name or which Clang calls itself, such as [fma]
      or [memcpy], and for its LLP64 types, where a [long] has 32 bits
      ({!Cstyle.clang} renders for them). The function rig calls must be
      declared [__attribute__((sysv_abi))], since rig calls by System V. Any
      other system compiles as no system;
    - [CPU] is a processor model that Clang knows, [native] for the host's. On
      [riscv64] it is an instruction set's name ({!Cpu_arch}), and [native] is
      [rv64g];
    - each [FEATURE] is an instruction set extension to enable, or to disable if
      it starts with [-]. On [riscv64] features cannot be disabled: each is an
      extension that the processor model gains, and Clang rejects an [arch] with
      a [-FEATURE]. [zvfh] and [zvfhmin] are left out for a Clang that does not
      know them ({!flags});
    - a [FEATURE] [tune=MODEL] instead tunes the code for the processor model
      [MODEL], [native] for the host's, as in ["x86_64,x86-64-v3,tune=native"]:
      it chooses among the instructions [CPU] and the features allow, and never
      allows another.

    Objects are ELF, optimized at [-O2] and position independent. Math functions
    do not set [errno], so that a square root is one instruction. Clang fuses
    only the multiply-adds the source writes ([-ffp-contract=off]), and rounds
    each other product and sum to its type. For an x86_64 processor without F16C
    or a riscv64 one without Zfhmin, which convert no half in hardware, each
    object whose source names a 16-bit float type, [__fp16] or [_Float16],
    defines the conversions between halves and floats that Clang calls
    ([__extendhfsf2] and [__truncsfhf2]): IEEE's, rounding to nearest with ties
    to even, with subnormals and infinities, and a NaN made quiet with the high
    bits of its payload, as the processors' conversions make it. A source that
    holds a half without naming either type, as through a [_Float16] literal or
    built-in alone, names one, as in a declaration, to have them; otherwise its
    object refers to them undefined. On [arm64] the register [x18] is left
    alone, since macOS and Windows clobber it, and LLVM's interleaved load
    combine, which combines loads that shuffles put together into wide loads, is
    off, since its time grows much faster than the lanes of a vector gathered
    from loads; the compiler proper receives
    [-mllvm -disable-interleaved-load-combine]. On [riscv64] an object holds no
    relocation that lets a linker shorten its code ([-mno-relax]) and no jump
    table, whose entries are relocations of their own ([-fno-jump-tables]), so
    that a link only fills in addresses. Loop idiom recognition, which replaces
    a loop by the library call or table it computes, is off, since the source
    makes no such call and under LLVM 22 and 23 its time grows exponentially
    with a chain of selections that each read the last twice; the compiler
    proper receives [-mllvm -disable-loop-idiom-all]. On [x86_64] LLVM's cmov
    conversion, which makes branches of the selections its model finds
    profitable, taking at most a quarter of them to be mispredicted, is off,
    since a search among random keys mispredicts half; the compiler proper
    receives [-mllvm -x86-cmov-converter=false], an option of every LLVM release
    from 5. Under a Clang of LLVM 18, 19 or 20, and under Apple's Clang 17 for
    [x86_64], the straight-line vectorizer, which packs independent scalar
    operations into vectors, is off, since it writes invalid code or wrong
    values for some packed integer lanes. Under a Clang before LLVM 23, under
    Apple's and under one of unknown release, AVX-512 is off for [x86_64]
    ({!flags}). Where Clang keeps it on all the same for [native], as LLVM 21
    does on a processor that states AVX10.1, [native] is the processor Clang
    resolves it to, by name, without AVX-512 and without the features the host
    has beyond that processor's; where it keeps it on for an AVX10.1 that [arch]
    names, a compile raises {!Renderer.Compiler.Compile_error} saying so. On
    x86_64 Windows the stack is not probed, since rig commits a thread's stack
    before it runs linked code, and nothing is kept below the stack pointer,
    which Windows may write. A source of more than 400 000 bytes compiles
    without the loop vectorizer, which packs a loop's iterations into vectors,
    to shorten its compile.

    Clang's compiler proper runs as Clang states it runs for these options
    ([clang -###]), its [-cc1] command, with LLVM's IR verifier on, which a
    release Clang turns off, and for a source of more than 400 000 bytes without
    [-vectorize-loops], as Clang's driver runs it under [-fno-vectorize]: code
    that an optimization makes invalid raises {!Renderer.Compiler.Compile_error}
    with Clang's diagnostic, which names the function, where it would compile
    into wrong values or crash Clang. Several sources
    ({!Renderer.Compiler.compile_all}) compile in one run of it, each source
    from a file of its own, so that Clang starts once for them; each object is
    the one Clang makes of its source alone, from standard input. A compile
    abandoned by an exception, such as one a signal handler raises, ends its
    Clang and leaves none of its files.

    A source compiles to the same object each time, and objects do not depend on
    the working directory. With {!Setting.ccache}, they are cached in the table
    [compile_C_obj_A_D], where [C] is the Clang run, [A] is [arch] with its
    commas replaced by underscores, and [D] the digest of what that Clang states
    it runs for these options, which starts with its version and installation,
    of the files of its compiler proper and of LLVM's libraries that it loads
    ({!C.identity}, {!C.llvm_libraries}), of the commands that compile a source
    of at most and of more than 400 000 bytes, of that length, and of the half
    conversions an object defines with the type names that select them: the
    commands name the processor and features they compile for and every option,
    or are replaced by why Clang rejects them or does not run. An object is read
    back only for its source, compiled by the same Clang with the same options
    and conversions. A source's length counts without the conversions. The table
    is named whatever {!Setting.ccache} holds.

    The options depend on the release of LLVM that Clang states, or that its
    macro [__clang_major__] names where it states none, as a compiler built on
    Clang may. Once per process, when the table or a compile first needs it,
    Clang's preprocessor states its version and gives its macros under the
    options of the release it stated to the last process, which the
    {!Helpers.Diskcache} keeps in the table [clang_llvm] while {!Setting.ccache}
    holds, or under no release's if it rejects those, and again under the
    options of another release it states, unless they only disable AVX10.1 and
    the macros show none of it on; Clang then states once what it runs for the
    options of its release. A run of the preprocessor that fails is not kept,
    nor is what [native] resolves to without it, and the next compile runs it
    again. {!Renderer.Compiler.compile} raises
    {!Renderer.Compiler.Compile_error} with Clang's diagnostics if Clang rejects
    the source or does not run, and before it compiles anything: naming the
    Clang and its version under a Clang before LLVM 16 or Apple's before 15, as
    it states its release, or as its macro [__clang_major__] names it where it
    states none, which compile some selections between a value and a zero into
    the zero of the wrong sign, as [x > 0.0f ? -0.0f : x] into [-0.0] at
    [x = +0.0]; naming why under a Clang whose preprocessor gives no macros; and
    naming SSE2 for an x86_64 [arch] that turns it off, without which Clang has
    no [_Float16]. {!Renderer.Compiler.disassemble} prints what [objdump -d]
    prints ({!Helpers.cpu_objdump}).

    Raises [Invalid_argument] naming [arch] if it has fewer than two fields, and
    naming its [MACHINE] if that is another. *)

val flags : version:string -> string -> string list
(** [flags ~version arch] is the arguments that make a Clang whose [--version]
    states [version], such as ["Ubuntu clang version 18.1.3 (1ubuntu1)"],
    compile for [arch] as {!clang} reads it: its target, processor, features and
    the processor it tunes for, in that order. Under a Clang before LLVM 23,
    under Apple's, and under one whose [version] names no release, which
    {!clang} reads from Clang's macros instead, an x86_64 [arch]'s arguments end
    by disabling AVX-512 ([-mno-avx512f]): these Clangs write wrong values for
    some bitwise selections under AVX-512's write masks. Under LLVM 18, 19 and
    20 and Apple's Clang 17 they disable AVX10.1 first ([-mno-avx10.1-512],
    [-mno-avx10.1-256]), which implies AVX-512 and which [native] enables by
    name. The code is then AVX2's, of the same values. LLVM 21 keeps an AVX10.1
    that [arch] or [native] names, and AVX-512 with it, whatever follows:
    {!clang} then compiles [native] for the processor it resolves to, by name,
    and nothing for an [arch] that names AVX10.1, whose
    {!Renderer.Compiler.Compile_error} says to name a processor or level without
    the [avx10.1] feature, or to use LLVM 22 or later. LLVM 23 and later take an
    x86_64 [arch]'s arguments alone.

    A riscv64 [arch]'s arguments leave out [zvfhmin] under LLVM 17, and [zvfh]
    too under LLVM 16, which refuse an [arch] that names them, under Apple's
    Clang and under one whose [version] names no release. The code then computes
    vectors of halves lane by lane, with the same values. Any other machine takes
    [arch]'s arguments alone.

    Raises [Invalid_argument] as {!clang} does. *)

(**/**)

val settle_waits : unit -> int
(** [settle_waits ()] is the number of times a compile of a {!clang} compiler
    has waited, in every domain since the program started, for another domain's
    compile to settle what Clang compiles that compiler's [arch] for. *)
