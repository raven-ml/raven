(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Keys of programs.

    A program is a function of its kernel, its renderer, the settings and this
    library's sources, which its key names ({!Codegen.to_program}).

    A kernel asks for its program several times: its key is kept with it while
    it lives. *)

val kernel : Ops.t -> Ops.t
(** [kernel ast] is the kernel the program of [ast] is made from: [ast] with the
    operands of each commutative index operation ordered by its own ranges
    ({!Shape.commutative}). *)

val v : Ops.t -> Renderer.t -> string
(** [v ast ren] is the key under which {!Codegen.to_program} keeps the program
    of [ast] for [ren], in memory and on disk.

    Raises what {!Renderer.Compiler.cachekey} raises. *)
