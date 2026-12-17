(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** [Nx.Ptree]'s walks: paths, cursors, descriptions and the operations derived
    from one walk. [Nx.Ptree] adds those that compute with arrays. This module
    lies above {!Prim}. *)

module Path : sig
  type seg = Value.seg = Field of string | Index of int
  type t = Value.path

  val root : t
  val v : seg list -> t
  val add : seg -> t -> t
  val segments : t -> seg list
  val equal : t -> t -> bool
  val to_string : t -> string
  val pp : Format.formatter -> t -> unit
end

type report = Value.report =
  | Int of int
  | Case of string
  | Present of bool
  | Length of int

type visit = Leaf of Path.t | Report of Path.t * report

type ('d, 'e) visitor = ('d, 'e) Value.visitor = {
  by : string;
  tensor : 'v 's. Path.t -> ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t;
  report : Path.t -> report -> unit;
}
(** What a walk does at an array of a fixed type and at a report. *)

type ('s, 'd) t = ('d, 'd) visitor -> Path.t -> 's -> 's
(** A description is its walk: [w v p x] walks [x] at [p] with [v]. *)

module Walk : sig
  type ('a, 'b, 'd, 'e) cursor = ('a, 'b, 'd, 'e) Value.cursor

  val field :
    ('a, 'b, 'd, 'e) cursor ->
    string ->
    (('a, 'b, 'd, 'e) cursor -> 'u -> 'w) ->
    'u ->
    'w

  val index :
    ('a, 'b, 'd, 'e) cursor ->
    int ->
    (('a, 'b, 'd, 'e) cursor -> 'u -> 'w) ->
    'u ->
    'w

  val leaf : ('a, 'b, 'd, 'e) cursor -> 'a -> 'b

  val tensor :
    ('a, 'b, 'd, 'e) cursor -> ('v, 's, 'd) Value.t -> ('v, 's, 'e) Value.t

  val path : ('a, 'b, 'd, 'e) cursor -> Path.t
  val int : ('a, 'b, 'd, 'e) cursor -> int -> int
  val case : ('a, 'b, 'd, 'e) cursor -> string -> unit

  val option :
    (('a, 'b, 'd, 'e) cursor -> 'u -> 'w) ->
    ('a, 'b, 'd, 'e) cursor ->
    'u option ->
    'w option

  val list :
    (('a, 'b, 'd, 'e) cursor -> 'u -> 'w) ->
    ('a, 'b, 'd, 'e) cursor ->
    'u list ->
    'w list

  val under :
    (('p, 'q, 'd, 'e) cursor -> 'u -> 'w) ->
    (('a, 'b, 'd, 'e) cursor -> 'p -> 'q) ->
    ('a, 'b, 'd, 'e) cursor ->
    'u ->
    'w

  val structure : ('s, 'd) t -> ('a, 'b, 'd, 'd) cursor -> 's -> 's
end

module type S = sig
  type ('a, 'd) t

  val walk : ('a, 'b, 'd, 'e) Walk.cursor -> ('a, 'd) t -> ('b, 'e) t
end

val walk :
  (module U : S) ->
  ('a -> 'b) -> ('d, 'e) visitor -> ('a, 'd) U.t -> ('b, 'e) U.t
(** [walk (module U) leaf v x] is [U.walk] of [x] from the root, each position
    of the parameter mapped by [leaf] and the rest visited by [v]. *)

val walk_fixed :
  ('a 'b. ('a, 'b, 'd, 'e) Walk.cursor -> 's -> 't) ->
  ('d, 'e) visitor ->
  's ->
  't
(** [walk_fixed walk v x] is [walk] of [x] from the root, its fixed arrays and
    reports visited by [v]. [walk] reaches no position of a parameter. *)

val same : Path.t -> 'a -> 'a
(** [same p x] is [x]. *)

val unreported : Path.t -> report -> unit
(** [unreported p r] ignores [r]. *)

val kept : by:string -> ('d, 'd) visitor
(** [kept ~by] returns each array and ignores each report, its refusals naming
    [by]. A visitor built once, as [{ by; tensor = same; report = unreported }]
    at the top level, allocates nothing at a call. *)

val rewalk :
  ('d, 'e) visitor ->
  Path.t ->
  ('w, 'r) Nx_array.Dtype.t ->
  ('v, 's, 'd) Value.t ->
  ('w, 'r, 'e) Value.t option
(** [rewalk v p dt x] is [Some y] iff a representation that walks owns [x]: [v]
    is given the case [name ^ " " ^ dtype] at [p], [name] the representation's
    and [dtype] the name of [x]'s, and [y] is the representation's walk of [x]
    with [v] at [p], rebuilt at [dt]. {!Walk.tensor} and {!val-tensor} walk such
    an [x] so, at its own dtype. It is [None] for a value of a representation
    without a walk and any value no representation owns, and allocates nothing
    then. *)

(** {1:structures Structures} *)

val instantiate : (module U : S) -> ((('v, 's, 'd) Value.t, 'd) U.t, 'd) t
val nest : (module U : S) -> ('s, 'd) t -> (('s, 'd) U.t, 'd) t

type ('s, 'd) parts

val record : (('s, 'd) parts -> 's) -> ('s, 'd) t
val part : ('s, 'd) parts -> string -> ('p, 'd) t -> ('s -> 'p) -> 'p
val v : ('a 'b. ('a, 'b, 'd, 'd) Walk.cursor -> 's -> 's) -> ('s, 'd) t
val tensor : (('v, 's, 'd) Value.t, 'd) t
val int : (int, 'd) t
val unit : (unit, 'd) t
val pair : ('a, 'd) t -> ('b, 'd) t -> ('a * 'b, 'd) t
val triple : ('a, 'd) t -> ('b, 'd) t -> ('c, 'd) t -> ('a * 'b * 'c, 'd) t

val quad :
  ('a, 'd) t ->
  ('b, 'd) t ->
  ('c, 'd) t ->
  ('e, 'd) t ->
  ('a * 'b * 'c * 'e, 'd) t

val option : ('a, 'd) t -> ('a option, 'd) t
val list : ('a, 'd) t -> ('a list, 'd) t

(** {1:derived Maps and folds} *)

val map_by :
  by:string ->
  ('s, 'd) t ->
  ('v 'r. Path.t -> ('v, 'r, 'd) Value.t -> ('v, 'r, 'd) Value.t) ->
  's ->
  's
(** [map_by ~by] is {!map}, its refusals naming [by]. So are {!fold_by}
    and {!flatten_by} of theirs. *)

val map :
  ('s, 'd) t ->
  ('v 'r. Path.t -> ('v, 'r, 'd) Value.t -> ('v, 'r, 'd) Value.t) ->
  's ->
  's

val zip :
  by:string ->
  ('s, 'd) t ->
  ('v 'r.
   Path.t ->
   ('v, 'r, 'd) Value.t ->
   ('v, 'r, 'd) Value.t ->
   ('v, 'r, 'd) Value.t) ->
  's ->
  's ->
  's
(** [zip ~by s f x y] is [Nx.Ptree.map2 s f x y], its messages naming [by]. *)

val map2 :
  ('s, 'd) t ->
  ('v 'r.
   Path.t ->
   ('v, 'r, 'd) Value.t ->
   ('v, 'r, 'd) Value.t ->
   ('v, 'r, 'd) Value.t) ->
  's ->
  's ->
  's

val fold_by :
  by:string ->
  ('s, 'd) t ->
  ('v 'r. Path.t -> ('v, 'r, 'd) Value.t -> 'acc -> 'acc) ->
  's ->
  'acc ->
  'acc

val fold :
  ('s, 'd) t ->
  ('v 'r. Path.t -> ('v, 'r, 'd) Value.t -> 'acc -> 'acc) ->
  's ->
  'acc ->
  'acc

val visits : ('s, 'd) t -> 's -> visit list
val pp_visit : Format.formatter -> visit -> unit

val pp_path : Format.formatter -> Path.t -> unit
(** [pp_path] formats a path, the root as [the root]. *)

(** {1:payload Payloads} *)

module Payload : sig
  val map :
    (module U : S) -> (Path.t -> 'a -> 'b) -> ('a, 'd) U.t -> ('b, 'd) U.t

  val map2 :
    (module U : S) ->
    (Path.t -> 'a -> 'b -> 'c) -> ('a, 'd) U.t -> ('b, 'd) U.t -> ('c, 'd) U.t

  val fold :
    (module U : S) ->
    (Path.t -> 'a -> 'acc -> 'acc) -> ('a, 'd) U.t -> 'acc -> 'acc
end

(** {1:signatures Signatures} *)

type (_, 'd) fn = private
  | Returns : ('a, 'd) t -> ('a, 'd) fn
  | Arg : ('a, 'd) t * ('b, 'd) fn -> ('a -> 'b, 'd) fn

val ( @-> ) : ('a, 'd) t -> ('b, 'd) fn -> ('a -> 'b, 'd) fn
val returns : ('a, 'd) t -> ('a, 'd) fn

(** {1:flattening Flattening} *)

type 'd packed = P : ('v, 's, 'd) Value.t -> 'd packed

module Skeleton : sig
  type t

  val equal : t -> t -> bool
  val hash : t -> int
  val diff : this:string -> t -> that:string -> t -> string option
end

val flatten_by : by:string -> ('s, 'd) t -> 's -> 'd packed list * Skeleton.t
val flatten : ('s, 'd) t -> 's -> 'd packed list * Skeleton.t

val same_leaves :
  by:string -> ('s, 'd) t -> this:string -> 's -> that:string -> 's -> unit

val rebuild : ('s, 'd) t -> like:'s -> 'd packed list -> 's
