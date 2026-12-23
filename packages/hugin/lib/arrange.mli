(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Arranging figures: binds are evaluated and ids assigned, shares give scopes,
    layers broadcast over grids, and every panel's content becomes a list of
    occurrences. *)

module Text := Hugin_text.Text

(** {1:scopes Scopes} *)

(** The scope of a scale. *)
type key =
  | Node of Common.id  (** The whole figure at its root. *)
  | Cell of Common.id
  | Panels_of of Common.id * Common.id
      (** Per panel of the mark, in the cell. *)
  | Panel of Common.id * Common.id  (** The mark, the facet panel. *)

val equal_key : key -> key -> bool

type shares = {
  figure : Common.id;  (** The root of the figure, an {!Figure.Inset}'s own. *)
  given : (string * key) list;  (** By {!Figure.Share}, innermost first. *)
}

type env = {
  shares : shares;
  pending : string list;  (** Independent names awaiting the node's children. *)
  cell : Common.id;  (** The innermost grid cell, or the root. *)
}

val key_of : env -> string -> key
(** [key_of env name] is the scope of the scale [name] in [env]. *)

(** {1:contents Contents} *)

type occ = {
  mid : Common.id;
  mark : Figure.mark;
  order : int;
  shares : shares;
  per_panel : string list;
  clipped : bool;  (** Under a {!Figure.Clip}: its ink is cut at each box. *)
}
(** An occurrence: a mark in one cell. *)

type content = {
  occs : occ list;
  guides : (Common.id * Figure.guide * key) list;
      (** With the scope of the scale it names. *)
  frames : Common.id list;  (** The frames, which frame each panel. *)
  coords : (Common.id * Coord.t) list;
  held : (Common.id * shares) list;
      (** The nodes that lie in the content, each with the scopes a channel
          there reads. *)
  insets : inset list;
}

and inset = {
  where : occ;
      (** The mark of its facet channels: it lies in the panels where a row of
          them does. *)
  at : Hugin_gg.Box2.t;  (** Its part of the panel. *)
  root : Common.id;
  inner : shaped;
}

and shaped = { titles : (Text.Layout.halign * Text.t) list; body : body }
and body = Single of content | Arr of arr

and arr = {
  aid : Common.id;
  nrows : int;
  ncols : int;
  cells : cell list;
  widths : float list option;
  heights : float list option;
  gap : float option;
}

and cell = {
  row : int;
  col : int;
  rows : int;
  cols : int;
  cid : Common.id;
  s : shaped;
}

(** {1:arranging Arranging} *)

type read = Read : View.ident * 'a View.sort -> read  (** A key read. *)

type t = { shaped : shaped; order : Common.id list; reads : read list }
(** [order] is every node in figure order, [reads] the keys the binds read. *)

val arrange : View.t -> Figure.t -> t
(** [arrange view f] is [f] arranged, its binds reading [view]. *)

val pp_title : Format.formatter -> Text.Layout.halign * Text.t -> unit
(** [pp_title ppf t] formats the title [t], with its alignment unless it is
    [`Left]. *)

val readers : content -> occ list
(** [readers c] is what reads the scales of the panels of [c]: its marks, then
    the marks that place its insets. *)

val panels : Common.id -> shaped -> (Common.id * content) list
(** [panels id s] is the cells of the figure [s] of root [id] that hold content,
    with their ids, in reading order. *)

val figures : shaped -> (Common.id * shaped) list
(** [figures s] is [s] and the figures of its insets, each once, with their
    roots, each before its own insets. *)
