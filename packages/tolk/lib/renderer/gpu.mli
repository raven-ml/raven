(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** What the instruction sets of GPUs share.

    A GPU's kernel is run by the threads of many blocks. It finds its arguments
    in memory or among constants, packed as on every target
    ({!Renderer.Tiny_elf}), and its thread's place in registers of the
    machine's. *)

(**/**)

(** The type for a thread's place along an axis, from [0] to [2]: that of the
    thread in its block, or of its block in the launch. *)
type index = Thread of int | Block of int

val index : Ops.t -> index
(** [index u] is what the {!Op.Special} [u] is.

    Raises [Invalid_argument] if its name is none that {!Gpudims} gives. *)

val places : Ops.t -> Ops.t -> int
(** [places sink] is [place], such that the argument of the parameter [p] of the
    kernel [sink] starts at the byte [place p] of its arguments. *)

val argument_sizes : Ops.t -> int list
(** [argument_sizes prg] is the bytes of each argument of the {!Op.Program}
    [prg], in their order. *)

val reserve : Isa.linear_ctx -> int -> int
(** [reserve ctx bytes] makes room for [bytes] more in the frame, which grows
    from [0], and is their place, a multiple of the least power of two that
    holds them, or of 16. *)
