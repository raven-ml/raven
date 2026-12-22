(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Another model of the algebra.

    A basis vector is a matrix of [2ⁿ] by [2ⁿ] integers or halves, the geometric
    product is the product of matrices, and the blades' matrices are linearly
    independent. [gs] below is the list of the [n] basis vectors. *)

open Hvel

type matrix = (float, Nx.float64_elt, Nx.host) Nx.t
(** The last two axes are the matrix. *)

val blade : Algebra.basis_vector list -> Algebra.basis_vector list -> matrix
(** [blade gs b] is the matrix of [Algebra.blade b]. *)

val outer :
  Algebra.basis_vector list ->
  Algebra.basis_vector list ->
  int * matrix ->
  matrix
(** [outer gs us (k, b)] is the outer product of the vectors [us] and [b], which
    has grade [k]. *)

val of_numbers : Algebra.basis_vector list -> Algebra.basis -> matrix -> matrix
(** [of_numbers gs basis x] is the matrix of [Algebra.read basis x]. *)

val to_numbers : Algebra.basis_vector list -> Algebra.basis -> matrix -> matrix
(** [to_numbers gs basis m] is the coefficients of [m] on [basis], whatever its
    other parts. *)
