(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The text compiled for a program, without what shows its kernel, as
    {!Codegen.to_program} states. The program keeps the renderer's source. *)

val v : Renderer.t -> Ops.t -> string
(** [v ren prg] is the text [ren]'s compiler compiles for [prg], a program
    rendered for [ren].

    A source may hold code in the target's language, as it was written. One that
    joins lines at a backslash, or holds [??], which may be one, keeps its
    comments, so that a comment misread can drop no code.

    On the host, {!Renderer.symbol} is the entry {!Codegen.to_program} states.
*)
