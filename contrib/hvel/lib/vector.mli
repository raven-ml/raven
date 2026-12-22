(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Vectors: the implementation of {!Hvel.Vector}. *)

type ('b, 'd) x := (float, 'b, 'd) Nx.t

val move : ('b, 'd) x -> ('b, 'd) x -> ('b, 'd) x
val length : ('b, 'd) x -> ('b, 'd) x
