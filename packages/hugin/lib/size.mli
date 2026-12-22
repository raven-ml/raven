(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Figure sizes. *)

type length = Page of float | Panels of float
type t = { width : length; height : length }

val v : width:length -> height:length -> t
val figure : float -> float -> t
val panels : float -> float -> t
val mm : float -> float
val dpi : float -> float
val equal : t -> t -> bool
val pp : Format.formatter -> t -> unit
