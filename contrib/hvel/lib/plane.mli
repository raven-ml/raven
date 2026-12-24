(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Planes: the implementation of {!Hvel.Plane}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val make : point:('b, 'd) x -> normal:('b, 'd) x -> ('b, 'd) x
val through : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val signed_distance : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val normal : ('b, 'd) x -> ('b, 'd) x
val meet : ('b, 'd) x -> ('b, 'd) x -> (line:('b, 'd) x * hit:'d Nx.bool_t)

val meet_sphere :
  ('b, 'd) x -> ('b, 'd) x -> (circle:('b, 'd) x * hit:'d Nx.bool_t)

val normalize : ('b, 'd) x -> ('b, 'd) x
