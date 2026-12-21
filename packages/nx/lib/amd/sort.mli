(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Sorts and numberings, planned as calls of the [sort_*] and [unique_*]
    kernels. *)

val sort :
  axis:int ->
  descending:bool ->
  values:('v, 's) Nx_array.t ->
  positions:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  ('v, 's) Nx_array.t ->
  (Plan.t option, Nx_array.answer) result
(** [sort ~axis ~descending ~values ~positions x] plans
    {!Nx_kernel.S.sort} of a call that fits: [None] where it has no
    element, else a block sort in LDS of slices of at most 4096 elements
    (2048 of complex128), a select then a block sort where each slice
    keeps at most a quarter of that, and otherwise a radix sort of a pass
    a key byte. Its workspace and tickets are those nx_amd.mli states, and
    no launch's groups lie in the slow band ({!Plan.in_band}). *)

val unique :
  ids:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  first:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  counts:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  count:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  (int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  (Plan.t option, Nx_array.answer) result
(** [unique ~ids ~first ~counts ~count keys] plans {!Nx_kernel.S.unique}
    of a call that fits: a radix sort of the rows a word at a time from
    the last, then their numbering. No launch's groups lie in the slow
    band ({!Plan.in_band}). *)

val word_sort :
  Plan.builder ->
  bytes:int ->
  n:int ->
  x:int ->
  values:int ->
  positions:int ->
  ?live:int ->
  unit ->
  unit
(** [word_sort b ~bytes ~n ~x ~values ~positions ?live ()] adds to [b] a
    stable ascending radix sort of [n] unsigned words of [bytes], 4 or 8,
    at byte [x] of the workspace, or, given [live], of the first of them
    as many as the 64-bit count at that byte: each sorted word at byte
    [values] and its index, 64 bits, at byte [positions]. *)

val set_direct_rows : int option -> unit
(** [set_direct_rows n] makes a numbering of at most [m] rows, [Some m],
    store its rows' ids at their rows and one of more sort them by row; or,
    [None], the initial state, makes one do so where its rows' 8 bytes each
    fit half the device's last-level cache. For tests. *)

val bound_sorts : parts:int -> groups:int -> unit
(** [bound_sorts ~parts ~groups] makes a radix pass cut a slice into at
    most [parts] parts, in place of 256, and a sort's launches take at
    most [groups] groups, in place of {!Plan.stride_groups}, so that tests
    reach parts of several tiles and groups of several turns with small
    arrays. It applies to calls planned after it returns.

    Raises [Invalid_argument] if [parts] is not from 1 to 256 or [groups]
    not from 1 to {!Plan.stride_groups}. *)
