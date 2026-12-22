(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Formulas of geometric algebra: the implementation of {!Hvel.Algebra}. *)

type basis_vector = E of int | Infinity | Origin
type basis = basis_vector list list
type ('b, +'d) t

val blades : basis_vector list -> basis
val read : basis -> (float, 'b, 'd) Nx.t -> ('b, 'd) t
val write : basis -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
val of_number : (float, 'b, 'd) Nx.t -> ('b, 'd) t
val to_number : ('b, 'd) t -> (float, 'b, 'd) Nx.t
val of_float : float -> ('b, 'd) t
val blade : basis_vector list -> ('b, 'd) t
val ( + ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
val ( - ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
val ( ~- ) : ('b, 'd) t -> ('b, 'd) t
val ( * ) : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
val wedge : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
val reverse : ('b, 'd) t -> ('b, 'd) t
val grade : int -> ('b, 'd) t -> ('b, 'd) t
val sandwich : ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
val exp : ('b, 'd) t -> ('b, 'd) t
val pp : Format.formatter -> ('b, 'd) t -> unit
