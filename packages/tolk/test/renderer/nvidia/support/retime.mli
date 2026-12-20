(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Kernels of NVIDIA's compiler, with the waits of {!Tolk.Settle}.

    The compiler's own code puts tolk's times to the test on kernels tolk does
    not write. Its waits are dropped, and its words settled again as tolk's are,
    each at its place. *)

open Tolk

exception Left_out of string
(** Raised on a kernel that cannot be settled again, with why: a word of no row
    of {!Ptxas}, or no room for a wait between two words. *)

type need = Settle.dependence -> Ptxas.use -> Ptxas.use option -> Settle.need

val words : string -> Ptxas.word array * int list array
(** [words c] is the words of [c], and those that may run after each. *)

val code : ?need:need -> string -> string
(** [code ~need c] is the machine code [c] settled by [need], which defaults to
    {!Ptxas.need}. *)

val check : ?need:need -> string -> unit
(** [check ~need c] checks the waits of [c], as {!Timing.check} and
    {!Timing.check_controls}. *)

val cubin : (string -> string) -> string -> string
(** [cubin f c] is the cubin [c] with [f code] in place of the machine code of
    each of its functions, which is to be as long. *)
