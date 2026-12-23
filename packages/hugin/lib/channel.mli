(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Channels: the data or constants a role is bound to. *)

module Scale := Hugin_kit.Scale
module Time := Hugin_kit.Time

(** {1:kinds Kinds} *)

val pp_kind : Format.formatter -> 'd Scale.kind -> unit
(** [pp_kind ppf k] formats [k] as an error names it, such as [temporal]. *)

(** {1:lifts Lifts} *)

(** How a channel lifts its data into its scale's domain. *)
type _ lift =
  | Num : {
      x : ('a, 'b, Nx.host) Nx.t;
      valid : Nx.host Nx.bool_t option;
    }
      -> float lift
  | Index : int -> float lift
  | Floats : float array -> float lift
  | Time : {
      counts : ('a, 'b, Nx.host) Nx.t;  (** Of an integer dtype. *)
      resolution : Time.resolution;
      valid : Nx.host Nx.bool_t option;
    }
      -> Time.t lift
  | Counts : Time.resolution * int64 array -> Time.t lift
  | Cat : {
      codes : ('a, 'b, Nx.host) Nx.t;
      valid : Nx.host Nx.bool_t option;
      labels : string array option;
    }
      -> string lift
  | Strings : string array -> string lift
  | Dim : {
      axis : int;
      valid : Nx.host Nx.bool_t option;
      labels : string array option;
    }
      -> string lift

val kind : 'd lift -> 'd Scale.kind
(** [kind l] is the kind of the scales that read [l]. *)

val lift_shape : 'd lift -> int array option
(** [lift_shape l] is the shape [l] takes part in broadcasting with, if any. *)

val equal_lift : 'd lift -> 'e lift -> ('d, 'e) Type.eq option
(** [equal_lift l l'] is [Some Type.Equal] iff [l] and [l'] lift the same data
    alike: tensors and validity masks physically equal, arrays and labels equal
    by value. *)

val beyond_int64 : ('a, 'b, Nx.host) Nx.t -> Nx.host Nx.bool_t option
(** [beyond_int64 counts] is [true] at each of the integer [counts] past the
    range of int64, [None] if their dtype holds no such count. *)

(** {1:channels Channels} *)

type 'd data = {
  lift : 'd lift;
  spec : 'd Scale.t option;
  title : string option;
}

(** What the values of a position given by cells are: their edges, one more than
    the cells, or their centres. *)
type cells = Edges | Centers

type ('d, 'r) t =
  | Const : 'r -> ('d, 'r) t
  | Data : 'd data -> ('d, 'r) t
  | Map : ('r -> 'r) * ('d, 'r) t -> ('d, 'r) t
  | Cells : cells * int * ('d, 'r) t -> ('d, 'r) t
      (** [Cells (by, k, c)]: [c] holds the edges or the centres of cells along
          the axis [k] of its mark's shape ([Hugin.edges], [Hugin.centers]). A
          mark lowers it when it is made ([Figure.make_mark]), so no mark's
          bindings hold it. *)
  | Within : (string, 'r) t * (string, 'r) t -> (string, 'r) t
      (** [Within (c, outer)]: the bands of [c] within those of [outer]
          ([Hugin.within]), lowered likewise. Its data is that of [outer]. *)

val equal : 'r Role.range -> ('d, 'r) t -> ('e, 'r) t -> bool

val data : ('d, 'r) t -> 'd data option
(** [data c] is the lift, specification and title of [c], if it holds data. *)

val constant : ('d, 'r) t -> 'r option
(** [constant c] is the value of [c] for every row, if it holds no data. *)

val mapping : ('d, 'r) t -> 'r -> 'r
(** [mapping c] is the composition of the {!map_range} functions of [c]. *)

val mapped : ('d, 'r) t -> bool
(** [mapped c] is [true] iff a {!map_range}, {!unkeyed} included, made [c] or
    the channel its cells or bands are of. *)

val keyed : ('d, 'r) t -> bool
(** [keyed c] is [true] iff [c] holds data and no {!map_range}, {!unkeyed}
    included, made it: its mark draws keys in the legend of its scale. *)

val edges_axis : ('d, 'r) t -> int option
(** [edges_axis c] is [Some k] if [c] is [Cells (_, k, _)] under its maps. *)

val cells : ('d, 'r) t -> (cells * int * ('d, 'r) t) option
(** [cells c] is [Some (by, k, c')] if [c] is [Cells (by, k, c')] under its
    maps. *)

val inner : ('d, 'r) t -> (string, 'r) t option
(** [inner c] is [Some i] if [c] is [Within (i, _)] under its maps. *)

val with_data : ('d, 'r) t -> 'd data -> ('d, 'r) t
(** [with_data c d] is [c] without its [Cells] or [Within] node, holding [d] in
    place of its data, under the same maps. *)

val scale_kind : ('d, 'r) t -> 'd Scale.kind option
(** [scale_kind c] is the kind of scale that reads the data of [c], [None] if
    [c] is a constant. *)

val varies : int array -> ('d, 'r) t -> int -> bool
(** [varies shape c a] is [true] iff the values of [c] in a mark of shape
    [shape] can differ along its axis [a], counted from the last if negative. *)

(** {1:making Making channels} *)

val num :
  ?scale:float Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ('a, 'b, Nx.host) Nx.t ->
  (float, 'r) t

val time :
  ?scale:Time.t Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  Time.resolution ->
  ('a, 'b, Nx.host) Nx.t ->
  (Time.t, 'r) t

val cat :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  ('a, 'b, Nx.host) Nx.t ->
  (string, 'r) t

val strings :
  ?scale:string Scale.t -> ?title:string -> string array -> (string, 'r) t

val floats :
  ?scale:float Scale.t -> ?title:string -> float array -> (float, 'r) t

val instants :
  ?scale:Time.t Scale.t -> ?title:string -> Time.t array -> (Time.t, 'r) t

val dim :
  ?scale:string Scale.t ->
  ?valid:Nx.host Nx.bool_t ->
  ?title:string ->
  ?labels:string array ->
  int ->
  (string, 'r) t

val index : ?scale:float Scale.t -> ?title:string -> int -> (float, 'r) t
val const : 'r -> ('d, 'r) t
val map_range : ('r -> 'r) -> ('d, 'r) t -> ('d, 'r) t
val unkeyed : ('d, 'r) t -> ('d, 'r) t
val edges : ?axis:int -> ('d, 'r) t -> ('d, 'r) t
val centers : ('d, 'r) t -> ('d, 'r) t
val within : (string, 'r) t -> (string, 'r) t -> (string, 'r) t

(** {1:shapes Shapes} *)

val axis_of : int array -> int -> int option
(** [axis_of shape k] is the axis [k] of [shape], counting from the last for a
    negative [k]. *)
