(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Shapes: the facts about extents that movements and layouts share.

    A shape is an [int iarray] of extents. Each function that refuses one
    raises [Invalid_argument] whose message starts with the name of the public
    function the caller passes as [fn]. *)

val max_rank : int
(** {!Nx_array.Layout.max_rank}. *)

val max_numel : int
(** {!Nx_array.Layout.max_numel}. *)

val numel : string -> int iarray -> int
(** [numel fn s] is the product of [s]'s extents, [1] for no extent. Raises
    [Invalid_argument] with its {!refusal} if [s] has one. *)

val refusal : int iarray -> string option
(** {!Nx_array.Layout.refusal}. *)

val zeros : int -> int array
(** [zeros r] is a fresh array of [r] zeros. *)

val freeze : int array -> int iarray
(** [freeze a] is [a] as an immutable array, without a copy. The caller must
    not write [a] afterwards, nor let it escape. *)

val pp : Format.formatter -> int iarray -> unit
(** [pp] formats a shape or an index for messages, as [[2; 3]]. *)
