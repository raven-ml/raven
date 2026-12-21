(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Attention's launches of attention.hip.

    A call is one submission: for each of its bands, a map of each output of the
    pair program that is not its plain value into the workspace, output 1's
    after a launch that stores the scores it reads, then the launch that
    computes [o] and [lse] from them. A call goes in bands, each some lead
    indices, heads or rows, where what its maps store passes
    {!Plan.kept_workspace}. No band changes a bit. *)

val attention :
  Nx_kernel.Prog.t ->
  scale:float ->
  o:Nx_array.any ->
  lse:Nx_array.any ->
  ?lengths:Nx_array.any ->
  ?starts:Nx_array.any ->
  Nx_array.any ->
  (Nx_array.any, Nx_array.any) Nx_kernel.kv ->
  Nx_array.any iarray ->
  (Plan.t option, Nx_array.answer) result
(** [attention p ~scale ~o ~lse ?lengths ?starts q kv loads] plans
    {!Nx_kernel.S.attention}, [None] where it has no query row. It is
    [Error Declined] as {!Loop.map} is. *)

val bound_pieces : int -> unit
(** [bound_pieces n] makes a call planned after it returns go in bands past [n]
    bytes, at least 0 and at most {!Plan.kept_workspace}, the initial bound. For
    tests.

    Raises [Invalid_argument] if [n] is out of these bounds. *)
