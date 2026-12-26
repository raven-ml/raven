(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Lines: the implementation of {!Hvel.Line}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val make : point:('b, 'd) x -> direction:('b, 'd) x -> ('b, 'd) x
val through : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val distance : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val closest : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x

val closest_points :
  ('b, 'd) x -> ('b, 'd) x -> (first:('b, 'd) x * second:('b, 'd) x)

val direction : ('b, 'd) x -> ('b, 'd) x

val meet_plane :
  ('b, 'd) x -> ('b, 'd) x -> (point:('b, 'd) x * hit:'d Nx.bool_t)

val meet_sphere :
  ('b, 'd) x ->
  ('b, 'd) x ->
  (enter:('b, 'd) x * leave:('b, 'd) x * hit:'d Nx.bool_t)

val normalize : ('b, 'd) x -> ('b, 'd) x
