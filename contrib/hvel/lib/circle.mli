(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Circles: the implementation of {!Hvel.Circle}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val make :
  center:('b, 'd) x -> normal:('b, 'd) x -> radius:('b, 'd) x -> ('b, 'd) x

val through : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val of_line : ('b, 'd) x -> ('b, 'd) x
val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val scale : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val center : ('b, 'd) x -> ('b, 'd) x
val normal : ('b, 'd) x -> ('b, 'd) x
val radius : ('b, 'd) x -> ('b, 'd) x
val distance : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val normalize : ('b, 'd) x -> ('b, 'd) x
