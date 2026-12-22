(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Texts set in the faces of a theme, each once.

    A layout sets the texts of a figure's guides, and those of its marks that
    keep room for them, and the drawing takes them over. *)

module Text := Hugin_text.Text

type t
(** The type for the texts set in a theme so far. *)

val v : ?reused:t -> Theme.t -> t
(** [v ~reused theme] is no text yet set in [theme]. {!set} takes a text over
    from [reused] if that holds it and its theme is equal to [theme]. *)

val theme : t -> Theme.t
(** [theme t] is the theme of [t]. *)

val set :
  halign:Text.Layout.halign ->
  valign:Text.Layout.valign ->
  t ->
  float ->
  Text.t ->
  Text.Layout.t
(** [set ~halign ~valign t k text] is [text] set at [k] em, which [t] then
    holds. *)
