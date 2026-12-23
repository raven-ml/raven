(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Reading a mark's channels to the host as rows. *)

module Ticks := Hugin_kit.Ticks

(** {1:context Context} *)

type ctx = {
  texts : Texts.t;  (** Those of the figure's theme. *)
  scales : Resolved.fitted array;
  frozen : Ticks.t array;  (** Per scale. *)
}

val theme : ctx -> Theme.t
(** [theme ctx] is the theme of [ctx]'s texts. *)

(** {1:reading Reading} *)

type reader
(** Reads the channels of one mark, each evaluated once and, when [whole], read
    to the host at most once. *)

val reader : whole:bool -> Figure.mark -> Resolved.part -> reader
(** [reader ~whole m part] reads [m], of [part] in its cell. *)

type sel = All | Rows of int array  (** Flat indices of the mark's shape. *)

val rows :
  ?only:string list ->
  ctx ->
  reader ->
  id:Common.id ->
  Coord.projection ->
  axes:Rows.fitted option * Rows.fitted option ->
  domain:Hugin_gg.Box2.t ->
  rooms:(int -> Role.axis -> float * float) ->
  warn:(string -> unit) ->
  int option array ->
  sel ->
  Rows.t
(** [rows ~only ctx rd ~id proj ~axes ~domain ~rooms ~warn reads sel] is the
    rows [sel] of the mark of [rd], in a panel whose x and y read the scales
    [axes], mapped onto [domain], whose binding [i] reads the scale [reads.(i)],
    with the bindings of the roles [only], all by default. A position on the
    scale [i] along [axis] keeps the rooms [rooms i axis], as fractions of the
    panel's side at its low and high ends. *)

val swatch :
  ctx ->
  Figure.mark ->
  id:Common.id ->
  Coord.projection ->
  warn:(string -> unit) ->
  scale:int ->
  reads:(int -> bool) ->
  n:int ->
  k:int ->
  float ->
  Rows.t option
(** [swatch ctx m ~id proj ~warn ~scale ~reads ~n ~k u] is the one row of the
    swatch of [m] for entry [k] of [n] at the normalised value [u] of the scale
    [scale], which the bindings of the indices [reads] read. A colour role bound
    to other data takes the ink at half its opacity, so that the swatch shows
    only what the legend does. It is [None], with a warning, if a value lies
    outside its role's range ({!Role.limits}). *)

val selection :
  Figure.mark -> [ `All | `Mask of Nx.host Nx.bool_t ] -> sel option
(** [selection m mask] is the rows of [m] that [mask] selects. *)

val reach_rows :
  ctx ->
  Figure.mark ->
  id:Common.id ->
  Coord.projection ->
  warn:(string -> unit) ->
  int option array ->
  Rows.t list
(** [reach_rows ctx m ~id proj ~warn reads] is the rows that the reach of [m] is
    called on, its binding [i] reading the scale [reads.(i)]: one row per symbol
    of its symbol scale, or one, in which each role of float range that reads a
    scale takes the larger end of its range, unstepped, each constant its value,
    a colour reading a scale the ink at half its opacity, and the other roles
    are unbound. *)

(** {1:ranges Ranges} *)

val colors : ctx -> int -> float -> Hugin_gg.Color.t
(** [colors ctx i u] is the colour a colour role gives [u] on the scale [i]. *)

val area : ctx -> int -> float -> float
(** [area ctx i u] is the area in square points that a role of area gives the
    normalised value [u] of the scale [i], [nan] if [u] is. *)

val zero : float Hugin_kit.Scale.t -> float
(** [zero s] is the normalised value of [0.] clamped into the domain of [s]. *)

val levels : ctx -> int -> float array option
(** [levels ctx i] is the levels of the scale [i] if it steps: the normalised
    ends of its domain and, between them, its frozen major ticks or the values
    it steps at, in increasing order. Its ranges are constant between
    consecutive levels. *)
