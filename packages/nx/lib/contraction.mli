(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Contractions: two-operand patterns and matrix products lowered to one
    {!Value.Contract} between movements, and patterns of more operands to a
    tree of them. With [sum], a contraction over cut summed axes is the
    devices' terms ({!Eval.contract}); a tree's and a chain's inner
    products close. Each function raises [Invalid_argument] naming [by] as
    [Nx.contract], [Nx.einsum], [Nx.matmul] and [Nx.dot] state. This module
    lies above {!Pattern}, {!Donate} and {!Eval}. *)

val contract :
  by:string ->
  ?sum:bool ->
  ?sizes:(string * int) list ->
  ?init:('v, 's, 'd) Value.t ->
  ('v, 's) Nx_array.Dtype.t ->
  Pattern.t ->
  ('a, 'b, 'd) Value.t ->
  ('c, 'e, 'd) Value.t ->
  ('v, 's, 'd) Value.t

val init_to :
  by:string -> int array -> ('v, 's, 'd) Value.t -> ('v, 's, 'd) Value.t
(** [init_to ~by s init] is [init] broadcast to the shape [s] of the result
    it starts, a view.

    Raises [Invalid_argument] naming [by] if [init]'s shape does not
    broadcast to [s]. *)

val matmul :
  by:string ->
  ?sum:bool ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t

val rows :
  by:string ->
  ?sum:bool ->
  ?init:('v, 's, 'd) Value.t ->
  'd Value.index ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t
(** [rows ~by ids a b] is each row of [a], [[| p; k |]], times the matrix of
    [b], [[| e; k; n |]], that its id in [ids], [[| p |]], names, from its row
    of [init], [[| p; n |]] (default none), in one [Rows] segmented contraction
    ({!Nx_kernel.type-segments}), at [a]'s dtype and accumulated as {!matmul}
    does: [[| p; n |]]. *)

val along :
  by:string ->
  ?sum:bool ->
  batch:(int * int) iarray ->
  contracting:(int * int) iarray ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t
(** [along ~by ~batch ~contracting a b] is [a] and [b] contracted along the
    axis pairs [batch] and [contracting], each an axis of [a] and one of [b]
    of equal extent, at [a]'s dtype and accumulated as {!matmul} does. The
    result's axes are the batch axes, then [a]'s others, then [b]'s, each in
    its operand's order. *)

val dot :
  by:string ->
  ?sum:bool ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t ->
  ('v, 's, 'd) Value.t

val einsum :
  by:string ->
  ?sum:bool ->
  ?sizes:(string * int) list ->
  Pattern.t ->
  ('v, 's, 'd) Value.t list ->
  ('v, 's, 'd) Value.t

val chain :
  by:string -> ('v, 's, 'd) Value.t list -> ('v, 's, 'd) Value.t
(** [chain ~by xs] is [Nx.multi_dot xs], raising naming [by] as it states. *)
