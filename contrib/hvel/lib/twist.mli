(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Twists: the implementation of {!Hvel.Twist}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val make : angular:('b, 'd) x -> linear:('b, 'd) x -> ('b, 'd) x
val angular : ('b, 'd) x -> ('b, 'd) x
val linear : ('b, 'd) x -> ('b, 'd) x
val velocity : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val rate_vector : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val rate_sphere : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val scale_linear : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
