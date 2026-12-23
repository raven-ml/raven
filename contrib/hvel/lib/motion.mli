(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Motions: the implementation of {!Hvel.Motion}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val of_translation : ('b, 'd) x -> ('b, 'd) x
val of_axis_angle : axis:('b, 'd) x -> angle:('b, 'd) x -> ('b, 'd) x
val around : ('b, 'd) x -> angle:('b, 'd) x -> ('b, 'd) x
val of_quaternion_wxyz : ('b, 'd) x -> ('b, 'd) x
val of_matrix : ('b, 'd) x -> ('b, 'd) x
val chain : ('b, 'd) x list -> ('b, 'd) x
val inverse : ('b, 'd) x -> ('b, 'd) x
val interpolate : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val exp : ('b, 'd) x -> ('b, 'd) x
val log : ('b, 'd) x -> ('b, 'd) x
val normalize : ('b, 'd) x -> ('b, 'd) x
val scale_translation : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val translation : ('b, 'd) x -> ('b, 'd) x
val to_quaternion_wxyz : ('b, 'd) x -> ('b, 'd) x
val to_matrix : ('b, 'd) x -> ('b, 'd) x
