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

val invalid_argf : ('a, Format.formatter, unit, 'b) format4 -> 'a
(** [invalid_argf fmt …] raises [Invalid_argument] with the message. *)

val write_by : by:string -> basis -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [write_by ~by basis a] is [write basis a], and raises in the name of [by].
*)

(** The elements that the functions below take must hold a tensor, and their
    batches must broadcast. *)

val inner : ('b, 'd) t -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [inner a b] is the number [grade 0 (a * b)], and computes no other part. *)

val norm2 : ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [norm2 a] is [inner a (reverse a)]. *)

val coefficient : basis_vector list -> ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [coefficient b a] is the number of [a] on the blade [b], zero if it has
    none. *)

val without : basis -> ('b, 'd) t -> ('b, 'd) t
(** [without basis a] is [a] less its parts on the blades of [basis]. *)

val where : 'd Nx.bool_t -> ('b, 'd) t -> ('b, 'd) t -> ('b, 'd) t
(** [where c a b] is the element [a] where [c] holds and [b] elsewhere. [c]'s
    shape broadcasts with the batch of [a] and [b], one of which must hold a
    tensor. *)

val matrix : basis -> (('b, 'd) t -> ('b, 'd) t) -> (float, 'b, 'd) Nx.t
(** [matrix basis f] is the matrix of the linear map [f] in [basis], acting on
    column vectors. Its last two axes have the length of [basis]. *)
