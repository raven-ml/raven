(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The spectral routines' launches of spectral.metal, one call a routine.

    A plan takes a call nx.metal found nothing to refuse in and lowers it to one
    {!Plan.t} of spectral.metal's steps over the operand, read in place where it
    is C-contiguous, else copied into the workspace by {!Contract.copy}, and
    each matrix's workspace, each step's units split into launches that each
    keep within {!Plan.allowed}. No result's bits depend on the batch, nor on
    where a launch's units start or end. A call of no matrix, or for [eigh] and
    [eig] of order [0], plans [None]. A call is declined at a dtype other than
    [float32] and [complex64], of an operand whose batch axes do not merge into
    one strided axis, where a single unit of a step passes the budget or Metal
    grants a kernel fewer threads than its group, and past the paths
    nx_metal.mli's Matrices states.

    Each plan takes [gpu], the GPU it is for ({!Loop.map}), and the call's facts
    ({!Operands}): its destinations, then its operand. *)

val eigh : gpu:Plan.gpu -> Operands.t -> (Plan.t option, Nx_array.answer) result
(** [eigh ~gpu xs] plans {!Nx_kernel.S.eigh}: [w], then [v] where the call
    stores it. *)

val svd : gpu:Plan.gpu -> Operands.t -> (Plan.t option, Nx_array.answer) result
(** [svd ~gpu xs] plans {!Nx_kernel.S.svd}: [s], then [u] and [vh] where the
    call stores them, its factors as their shapes state. *)

val eig : gpu:Plan.gpu -> Operands.t -> (Plan.t option, Nx_array.answer) result
(** [eig ~gpu xs] plans {!Nx_kernel.S.eig}: [w], then [v] where the call stores
    it, then, for tests, an [int32] destination of [nb x 7] elements where [xs]
    has one: each matrix's count of the multishift QR's launches that ended at
    its allowance, at its epoch's windows, after an early deflation, at a
    sweep's end, at [bound_iterations]' [steps] double-shift sweeps, at the
    iteration's end, and at a full log of far updates. *)

(**/**)

val svd_of_facts :
  gpu:Plan.gpu ->
  s:Operands.operand ->
  ?vectors:Operands.operand * Operands.operand ->
  Operands.operand ->
  (Plan.t option, Nx_array.answer) result
(** [svd_of_facts ~gpu ~s ~vectors a] is {!svd}'s plan of a call whose [s], [u]
    and [vh], and [a], have those facts. It reads no buffer, so tests plan calls
    of any extents. *)

val eig_qr_fits :
  gpu:Plan.gpu -> Nx_array.Dtype.any -> n:int -> vectors:bool -> bool
(** [eig_qr_fits ~gpu dt ~n ~vectors] is [true] iff a launch on [gpu] of [eig]'s
    multishift QR on one matrix of order [n] at [dt], with [v] where [vectors],
    fits its largest unit within {!Plan.allowed} under the current limits: the
    rule behind nx_metal.mli's decline orders. It plans no launch and makes no
    array. *)

val bound_iterations :
  sweeps:int -> steps:int -> qr:int -> passes:int -> secular:int -> unit
(** [bound_iterations ~sweeps ~steps ~qr ~passes ~secular] is
    {!Nx_metal.bound_iterations}. *)

val bound_schur :
  ?epoch:int ->
  ?allowance:float ->
  sweeps:int ->
  shifts:int ->
  window:int ->
  unit ->
  unit
(** [bound_schur ?epoch ?allowance ~sweeps ~shifts ~window ()] is
    {!Nx_metal.bound_schur}. *)
