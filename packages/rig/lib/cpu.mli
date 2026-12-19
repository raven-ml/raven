(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The host's processor: the arch {!Rig.host} states ({!Rig.arch}), from the
    instruction set this code is compiled for, the CPUID and XCR0 words of an
    x86-64 processor, and the features an arm64 or riscv64 host's system states.
*)

val host_arch : string
(** [host_arch] is this machine's host's {!Rig.arch}, read when rig starts. *)

val instruction_set : string -> string
(** [instruction_set arch] is ["x86_64"] for an x86-64 arch, as
    ["x86-64-v3+avxvnni"], ["arm64"] for an arm64 arch, as ["arm64+fp16"],
    ["riscv64"] for a riscv64 arch, as ["riscv64+v"], and [arch] for any other.
*)

val runs : arch:string -> string -> bool
(** [runs ~arch code] is [true] iff a processor of arch [arch] runs code
    compiled for the arch [code]: its own, and of its own instruction set that
    of a level at most its own whose features are all among its own. *)

type words = {
  ecx1 : int;  (** CPUID.01H:ECX. *)
  ebx7 : int;  (** CPUID.07H.00H:EBX. *)
  ecx7 : int;  (** CPUID.07H.00H:ECX. *)
  eax7_1 : int;  (** CPUID.07H.01H:EAX. *)
  ecx81 : int;  (** CPUID.80000001H:ECX. *)
  xcr0 : int;  (** XCR0. *)
}
(** The type for the words that state an x86-64 processor's features. *)

val x86_arch : words -> string
(** [x86_arch w] is the {!Rig.arch} of an x86-64 host whose words are [w]. *)

val riscv64_arch : extensions:int -> vector_bytes:int -> string
(** [riscv64_arch ~extensions ~vector_bytes] is the {!Rig.arch} of a riscv64
    host whose system states the bits [extensions] for the key
    [RISCV_HWPROBE_KEY_IMA_EXT_0] of Linux's [riscv_hwprobe], and whose vector
    registers hold [vector_bytes] bytes, [0] where it runs no V 1.0. *)
