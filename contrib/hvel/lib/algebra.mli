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

(** {1:series Functions with a series at zero}

    For the formulas of the library's other modules. *)

val with_series :
  (float, 'b, 'd) Nx.t ->
  float list ->
  ((float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t) ->
  (float, 'b, 'd) Nx.t
(** [with_series x terms closed] is a function of [x] that has a closed form
    away from zero, such as [sin h / h] as a function of [h²]. Where [x] is at
    least 0.05 it is [closed x]. Elsewhere it is the power series in [x] whose
    coefficients are [terms], the constant first. [closed] reads 0.05 in place
    of a smaller number, so it and its derivatives must be finite from there on.
*)
