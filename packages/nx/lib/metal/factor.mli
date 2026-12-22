(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The factorisations' launches of factor.metal, one call a routine.

    A plan takes a call that fits and lowers it to one {!Plan.t} of
    factor.metal's steps, each step's units split into launches that each keep
    within {!Plan.allowed}. Each element of [cholesky], [lu] and
    [solve_triangular] takes the operations of the unblocked right-looking
    algorithm; no result's bits depend on the batch. A call of no element plans
    [None]. A call is declined at a dtype other than [float32] and [complex64]
    (nx_metal.mli's Matrices). An operand whose batch axes do not merge into one
    strided axis is copied into the workspace first.

    Each plan takes [gpu], the GPU it is for ({!Loop.map}), and the call's facts
    ({!Operands}): its destinations, then its operands, in the order of
    {!Nx_kernel.S}'s arguments. *)

val cholesky :
  gpu:Plan.gpu ->
  Nx_kernel.triangle ->
  Operands.t ->
  (Plan.t option, Nx_array.answer) result
(** [cholesky ~gpu t xs] plans {!Nx_kernel.S.cholesky}. *)

val lu : gpu:Plan.gpu -> Operands.t -> (Plan.t option, Nx_array.answer) result
(** [lu ~gpu xs] plans {!Nx_kernel.S.lu}. *)

val qr : gpu:Plan.gpu -> Operands.t -> (Plan.t option, Nx_array.answer) result
(** [qr ~gpu xs] plans {!Nx_kernel.S.qr}, its factors as [q]'s shape states. *)

val solve_triangular :
  gpu:Plan.gpu ->
  Nx_kernel.triangle ->
  adjoint:bool ->
  unit_diagonal:bool ->
  Operands.t ->
  (Plan.t option, Nx_array.answer) result
(** [solve_triangular ~gpu t ~adjoint ~unit_diagonal xs] plans
    {!Nx_kernel.S.solve_triangular}. *)

(** {1:svd The QR an svd takes first} *)

exception Decline
(** Raised by a planner below for a step that finds no launches: its call
    declines. *)

(** The memory a view lies in: the buffer of the call's operand [k]
    ({!Operands}) from its first byte, or the workspace from a byte, a piece
    {!Plan.take} gave. *)
type mem = Op of int | Work of int

type view = { mem : mem; off : int; sb : int; rs : int; cs : int }
(** Matrices of [mem]: element [(i, j)] of matrix [z] at
    [off + z sb + i rs + j cs], in elements. *)

type reflectors
(** Householder reflectors whose product is the unitary factor of a QR. *)

val factor :
  gpu:Plan.gpu ->
  Plan.builder ->
  Nx_array.Dtype.any ->
  batch:int ->
  view ->
  m:int ->
  n:int ->
  keep:bool ->
  reflectors
(** [factor ~gpu b dt ~batch a ~m ~n ~keep] plans into [b] the QR, in place, of
    the [batch] matrices [a] of [dt], [m] x [n] with [m >= n >= 1], one after
    another and row-major: their upper triangles then hold R. With [keep] the
    reflectors serve {!apply}; without, R alone is of use. They hold pieces of
    [b]'s workspace, [n + w (m + w ⌈n / 128⌉)] elements a matrix,
    [w = min(n, 128)], and τ's [n] alone without [keep] where [n <= 32]; the
    steps take [2 n w] more, their products' copies and sums aside, and give
    them back.

    Raises [Invalid_argument] if [dt] is neither [float32] nor [complex64], and
    {!Decline}. *)

val householder :
  gpu:Plan.gpu ->
  Plan.builder ->
  Nx_array.Dtype.any ->
  batch:int ->
  view ->
  tau:int ->
  stride:int ->
  m:int ->
  k:int ->
  conj:bool ->
  reflectors
(** [householder ~gpu b dt ~batch a ~tau ~stride ~m ~k ~conj] plans into [b] the
    blocks of [H(0) ⋯ H(k - 1)], [H(j) = I - τ_j v vᴴ], for the [batch] matrices
    [a] of [dt], [m] x [k] with [m >= k >= 1]: [v] is column [j] of [a] below
    its diagonal, 1 at row [j] and 0 above, what [a] holds there unread. The [k]
    τ of matrix [z] lie from byte [tau + z stride] of the workspace; under
    [conj] they are read conjugated. The reflectors hold [w (m + w ⌈k / 128⌉)]
    elements a matrix of [b]'s workspace, [w = min(k, 128)], and read [a] when
    applied; the steps take [2 w w] more, and their products' sums at most
    [196,608], up to 64 ranges of [96 x 32] outputs, and give them back.

    Raises [Invalid_argument] if [dt] is neither [float32] nor [complex64], and
    {!Decline}. *)

val apply : reflectors -> view -> cols:int -> diagonal:bool -> unit
(** [apply q x ~cols ~diagonal] plans [x <- Q x] for the matrices [x] of [m] x
    [cols], whose rows or whose columns are of neighbouring elements, into the
    builder [q] was planned into. Under [diagonal] the matrices are zero off
    their diagonals, and the products skip those zeros. With [w = min(k, 128)]
    and [c = min(cols, 1,024)], it takes [2 c w] elements a matrix, and for its
    products' sums at most [64 c w], up to 64 ranges of [w] x [c] outputs, and
    gives them back, its products' copies aside.

    Raises {!Decline}. *)

(**/**)

val bound_lu : rows:int option -> unit
(** [bound_lu ~rows:(Some r)] makes an LU panel of [m] rows over several groups
    take [⌈m / r⌉] groups of at most [r] rows in place of its rule's, so that
    tests reach a level search, several rows a thread and a partial last group
    with small matrices; [bound_lu ~rows:None] restores the rule. It applies to
    calls planned after it returns, and changes no bit. For tests.

    Raises [Invalid_argument] if [r < 1]. *)

val bound_divide : below:int -> unit
(** [bound_divide ~below] makes the LU's and the triangular solve's launches
    divide their units in 64 bits where a launch's last unit or its divisor
    reaches [below], in place of [2{^32}], past which the 32-bit division by a
    divisor fails, so that tests reach both divisions and a launch across the
    bound with small matrices. It applies to calls planned after it returns, and
    changes no bit. For tests.

    Raises [Invalid_argument] if [below] is not in \[1; [2{^32}]\]. *)
