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

(** {1:kinds For the library's other modules} *)

val write_by : by:string -> basis -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [write_by ~by basis a] is [write basis a], and raises in the name of [by].
*)

val inner : by:string -> ('b, 'd) t -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [inner ~by a b] is the number [grade 0 (a * b)], and computes no other part.
    It raises in the name of [by] if [a] and [b] are made of floats alone. *)

val norm2 : by:string -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [norm2 ~by a] is [inner ~by a (reverse a)]. *)

val coefficient :
  by:string -> basis_vector list -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [coefficient ~by b a] is the number of [a] on the blade [b], zero if it has
    none. It raises in the name of [by] if [a] is made of floats alone. *)

val without : basis -> ('b, 'd) t -> ('b, 'd) t
(** [without basis a] is [a] less its parts on the blades of [basis]. *)

val where : 'd Nx.bool_t -> ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
(** [where c a b] is the element [a] where [c] holds and [b] elsewhere. [c]'s
    shape broadcasts to the batch of [a] and [b], one of which must hold a
    tensor. *)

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
