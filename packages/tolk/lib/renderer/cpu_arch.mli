(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** CPU architectures, as a CPU target's arch names them.

    An arch is written [MACHINE[-SYSTEM],CPU[,FIELD...]], as in
    ["x86_64,x86-64-v3,avx512f,tune=native"]: the machine, [x86_64], [arm64] or
    [riscv64], with the system whose calling convention its code follows, as in
    [x86_64-windows]; the processor, or [native] for the machine's own; then
    features, each [f] enabling the feature [f] and [-f] disabling it, in the
    order the compiler applies them, and [tune=CPU], the processor the code is
    tuned for. *)

type t = private {
  machine : string;  (** The machine, as ["x86_64"]. *)
  system : string;  (** The system, as ["windows"], or [""]. *)
  cpu : string;  (** The processor, as ["x86-64-v3"] or ["native"]. *)
  features : string list;  (** The features, as written, in order. *)
  tune : string list;  (** The processors of the [tune] fields, in order. *)
}
(** The type for CPU architectures. *)

val of_string : string -> t
(** [of_string arch] reads [arch].

    Raises [Invalid_argument] naming [arch] if it has fewer than two fields, and
    naming its machine if that is not [x86_64], [arm64] or [riscv64]. *)

val has_feature : t -> string -> bool
(** [has_feature a f] is [true] iff [a]'s features enable [f] by name: its last
    mention among them is [f] and not [-f]. It reads nothing of what [a]'s
    processor has by itself, [native] included: [has_feature] of
    ["arm64,apple-m1"] and ["fp16"] is [false]. *)

val win64 : t -> bool
(** [win64 a] is [true] iff [a] is x86_64's under Windows: its machine is
    [x86_64] and its system [windows]. *)

val registers : t -> Renderer.registers option
(** [registers a] is the vector register file a kernel for [a] is planned in
    ({!Renderer.t.registers}): of [a] alone, never of a compiler or of the
    processor that runs, since it moves the order of a sum.

    On x86_64, 16 registers, of 32 bytes where [a] reaches AVX and of 16
    otherwise. [a] reaches AVX where its processor is [x86-64-v3] or
    [x86-64-v4], or a feature among [avx], [avx2], [fma] and [avx512f] enables
    it, and stops reaching it where [-avx] comes after, in the order written. A
    processor model or [native] names nothing: every x86_64 processor has SSE's
    registers. AVX-512's 32 registers of 64 bytes are not counted: Clang before
    LLVM 23 compiles with AVX-512 off, and the plan must not spill there. On
    arm64, its 32 SIMD registers of 16 bytes. On riscv64, none without the
    feature [v], and with it 32 registers: of 64 bytes where [zvl512b] says they
    have as many at least, of 32 where [zvl256b] does, and else of 16.

    The running values that keep a core's multiply-adds in flight take 8 of them
    on x86_64 where [a] reaches the instruction, by its level or the features
    [fma] and [avx512f]. A processor model or [native] tells nothing of it, as
    of AVX. On arm64 and riscv64 they are not stated: no such core was timed. *)
