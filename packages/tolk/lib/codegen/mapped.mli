(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Values stored with their readers' maps applied. *)

val store : Ops.t -> Ops.t
(** [store sink] is the tensor graph [sink] with each value that runs a
    reduction and is read only in disjoint boxes of integer bounds, at least one
    box read through a map of it alone, stored mapped: each such box holds its
    map's value, which its readers read there, so that the map runs once an
    element, in the value's kernel. A map is the elementwise operations of the
    box's shape that read the box and constants, each a scalar or of the box's
    shape, read elsewhere through one value of the stored value's type: it is
    computed at every element of the value, where every elementwise operation
    gives a value, and kept inside its box only. A box read otherwise, or both
    raw and through a map, is read raw. *)
