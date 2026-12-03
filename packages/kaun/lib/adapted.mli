(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Adapted matrices ({!Lora}): what {!Lora.adapted} makes and {!Linear.apply}
    and {!Embedding.apply} read, with the arithmetic of an adapter's update.

    An adapted matrix is a traced value of its matrix's form, owned by an inert
    interpretation of its own ({!Nx.Prim.inert}) whose refusal names its path.
    The functions here check nothing: {!Lora} checks factors, dtypes and
    placements before it calls them. *)

(** {1:arithmetic Arithmetic} *)

val update :
  multiplier:float ->
  a:(float, 'c, 'd) Nx.t ->
  b:(float, 'c, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'c, 'd) Nx.t
(** [update ~multiplier ~a ~b x] is the term {!Lora.apply} states, at the
    factors' dtype. *)

val merge :
  multiplier:float ->
  a:(float, 'c, 'd) Nx.t ->
  b:(float, 'c, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [merge ~multiplier ~a ~b w] is the merged matrix {!Lora.merge} states. *)

(** {1:adapted Adapted matrices} *)

type ('b, +'d) t
(** The type for what an adapted matrix of dtype layout ['b] keeps. *)

val v :
  path:Nx.Ptree.Path.t ->
  multiplier:float ->
  dropout:(float * 'd Nx.Rng.key * int) option ->
  a:(float, 'c, 'd) Nx.t ->
  b:(float, 'c, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t ->
  (float, 'b, 'd) Nx.t
(** [v ~path ~multiplier ~dropout ~a ~b w] is the adapted matrix of [w], which
    may be adapted too, at [path] in its model. [dropout] is a rate, a key and
    the index that each read folds into the key. It computes nothing. *)

val find : by:string -> (float, 'b, 'd) Nx.t -> ('b, 'd) t option
(** [find ~by w] is what [w] keeps if [w] is an adapted matrix, and [None] for
    any other value, for which it allocates nothing.

    Raises [Invalid_argument] naming [by] and the matrix's path if [w] is an
    adapted matrix that was donated. *)

val matrix : ('b, 'd) t -> (float, 'b, 'd) Nx.t
(** [matrix h] is the matrix [h] keeps. *)

(** {1:inputs Inputs} *)

val input : by:string -> ('v, 's, 'd) Nx.t -> ('v, 's, 'd) Nx.t
(** [input ~by x] is [x] as the reads of an adapted matrix take it, which read
    their input more than once. Where [x] is a handle made of an array, it is
    {!Nx.copy} of [x] under [by]'s name, an array. The copy consumes the handle
    as an operation's read of it does ({!Nx.section-moving}). Otherwise it is
    [x] itself, a handle of a traced value included, which its interpretation
    reads any number of times, and it allocates nothing.

    Raises [Invalid_argument] naming [by] if the handle has ended. *)

(** {1:reads Reads} *)

val term : ('b, 'd) t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [term h x] is {!update} of [h]'s adapter at [x], read through [h]'s dropout,
    cast to the matrix's dtype. *)

val rows : ('b, 'd) t -> 'd Nx.int64_t -> (float, 'b, 'd) Nx.t
(** [rows h ids] is the rows [(s · b.(ids)) @ a] of [h]'s update, cast to the
    matrix's dtype. *)

val merged : ('b, 'd) t -> (float, 'b, 'd) Nx.t -> (float, 'b, 'd) Nx.t
(** [merged h w] is {!merge} of [h]'s adapter and multiplier into [w], which
    stands for the matrix [h] keeps. *)
