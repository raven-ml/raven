(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Where a tensor core's lanes hold the elements of its matrices. *)

val coords :
  Tolk.Tc.t ->
  (int * int) array array * (int * int) array array * (int * int) array array
(** [coords tc] is, for [A], [B] and [C] in turn, the coordinates of the element
    that each lane holds at each element index: [(row, column)] for [A] and [C],
    [(k, column)] for [B]. *)
