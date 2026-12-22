(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Points: the implementation of {!Hvel.Point}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val distance : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x

val moved : ('b, 'd) Algebra.t -> ('b, 'd) Algebra.t -> ('b, 'd) x
(** [moved m x] is the point to which the motion [m] takes the end of the vector
    [x] from the origin. *)
