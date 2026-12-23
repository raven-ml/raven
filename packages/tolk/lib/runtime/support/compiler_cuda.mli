(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** The compiler of CUDA C++ for NVIDIA GPUs.

    NVRTC, NVIDIA's runtime compilation library, compiles the source. NVRTC's
    assembler crashes on some valid sources, so compiles run in processes of
    their own, which tolk starts from a program it carries: a compile that
    crashes ends its own process only. Each process serves compiles in turn,
    from any domain, and waits idle between them, so that NVRTC's setup is paid
    once per process; a compile that finds none idle starts another. This
    process keeps as many as it ran compiles at once, a search's parallelism,
    each holding about 18 MB of its own memory, until it exits. A process forked
    from this one starts its own and never uses its parent's. On Linux the
    program runs from memory, unless the system refuses; elsewhere, or then, it
    is written to {!Helpers.cache_dir}, under a name holding its digest, or to
    the temporary directory if the cache cannot be written or the system refuses
    to run it from there: where the system runs no program this process writes,
    every compile fails. The library, [libnvrtc], is the file {!C.findlib} finds
    for [nvrtc] when the compiler is made: the file [NVRTC_PATH] names, then the
    system's library directories and those of the CUDA toolkit. Each process
    loads it. NVRTC's own cache of binaries, which NVIDIA's libraries keep under
    [CUDA_CACHE_PATH], is disabled in those processes alone: its key misses some
    of the options, math and headers among them, so it could serve a binary
    compiled under others. *)

(** {1:headers Headers} *)

val fp8_header : string
(** [fp8_header] is the header that defines 8-bit floats. *)

val fp16_header : string
(** [fp16_header] is the header that defines half floats. *)

val bf16_header : string
(** [bf16_header] is the header that defines bfloat16. *)

(** {1:compiler Compiler} *)

val nvrtc : ?ptx:bool -> ?cache_key:string -> string -> Renderer.Compiler.t
(** [nvrtc ~ptx ~cache_key arch] is the compiler of CUDA C++ source for the GPU
    architecture [arch], as in ["sm_89"]: to PTX if [ptx] is [true] (the
    default), which the driver translates for the GPU it loads it on, and else
    to a cubin, the binary of [arch] itself.

    Headers are searched in [include] of the directory {!Setting.cuda_path}
    names when the compiler is made, or if it is empty in
    [/usr/local/cuda/include], [/usr/include] and [/opt/cuda/include]. From
    version 12.4, NVRTC compiles faster without textures, surfaces and the
    device runtime API ([--minimal]), which rendered kernels do not use.

    With {!Setting.ccache}, binaries are cached in the table [compile_K_A_D],
    where [K] is [cache_key] (default ["cuda"]), [A] is [arch], and [D] the
    digest of the program that runs NVRTC, whether it makes PTX, its options and
    the {!C.identity} of NVRTC's library, of the libraries of builtins beside
    it, and of {!fp8_header}, {!fp16_header} and {!bf16_header}. A binary is
    read back only for its source, compiled by the same NVRTC with the same
    options and these headers. An upgrade writes these anew with the headers
    they include; one of those that is replaced alone goes unseen, as does any
    other header a source includes, and builtins NVRTC finds elsewhere.

    Raises [Failure] naming [NVRTC_PATH] if no NVRTC is found.
    {!Renderer.Compiler.compile} raises {!Renderer.Compiler.Compile_error} with
    NVRTC's error and log if NVRTC rejects the source, with the reason if NVRTC
    cannot be loaded or reports no version, and with how the process ended, as
    the signal that killed it, and what it printed if it ends without answering,
    which fails that compile only; it raises [Failure] if a process cannot be
    started. {!Renderer.Compiler.disassemble} prints the GPU's instructions,
    which the CUDA toolkit's [ptxas] and [nvdisasm] find, or else why they could
    not, and leaves no file behind. *)
