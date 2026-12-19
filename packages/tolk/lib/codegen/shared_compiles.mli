(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Texts compiled once by several workers.

    Workers that compile the sources of a schedule's kernels side by side can
    hold the same text, as two kernels that differ in their names alone render
    ({!Compiled_text}): the first worker to reach its compile makes it, and the
    others wait for its binary. *)

type t
(** The type for the texts some workers share. *)

val create : unit -> t
(** [create ()] shares no text yet. *)

val compile : t -> (Renderer.Compiler.t * string) list -> string list
(** [compile t texts] is the binary of each text of [texts], compiled by its
    compiler. The texts no other call has reached are compiled first, each
    compiler's by one call of {!Renderer.Compiler.compile_all}; then it waits
    for the others and, where the call that took a text raised, compiles that
    text itself ({!Renderer.Compiler.compile_cached}).

    Raises as the compilers do. *)
