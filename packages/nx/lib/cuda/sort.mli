(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Sorts and numberings: their launches of sort.cu.

    A plan takes a call nx.cuda found nothing to refuse in and chooses its
    path by the slice's length and the elements it keeps (sort.cu states
    the paths), then writes each launch's parameters. *)

val sort :
  axis:int ->
  descending:bool ->
  values:('v, 's) Nx_array.t ->
  positions:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  ('v, 's) Nx_array.t ->
  Launch.plan
(** [sort ~axis ~descending ~values ~positions x] plans
    {!Nx_kernel.S.sort}: one call, its state between its launches in the
    workspace. It is [Error Declined] where a launch would take more than
    [2{^31} - 1] groups. *)

val unique :
  ids:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  first:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  counts:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  count:(int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  (int64, Nx_array.Dtype.int64_elt) Nx_array.t ->
  Launch.plan
(** [unique ~ids ~first ~counts ~count keys] plans {!Nx_kernel.S.unique}:
    a sort of the rows a word, then the numbering, as one call over the
    workspace, or, for keys of more than 8 words, as several of up to 8
    words' sorts each over a buffer of the call's own, so that the
    submissions a device keeps stay few. It is [Error Declined] as {!sort}
    is. *)

val word_end : ?bytes:int -> n:int -> base:int -> unit -> int
(** [word_end ?bytes ~n ~base ()] is the byte of the workspace where
    {!word_sort}'s regions from [base] end. *)

val word_sort :
  ?bytes:int ->
  n:int ->
  base:int ->
  off:int ->
  sx:int ->
  ?through:int ->
  ?values:int ->
  ?live:int ->
  positions:int ->
  unit ->
  Launch.t list
(** [word_sort ?bytes ~n ~base ~off ~sx ?through ?values ?live ~positions
    ()] is the launches of a stable ascending sort of [n] unsigned words of
    [bytes], 4 or 8 (the default), row [i]'s at element [off + i sx] of slot
    0's buffer, or, given [through], at that of the index at byte
    [through + 8 i] of the workspace, slot 1; given [live], of the first of
    them as many as the 64-bit count at that byte of the workspace, at most
    [n]. It writes each sorted row's index at byte [positions] of the
    workspace, its word at byte [values] if given, and keeps its state from
    byte [base]. *)

val set_run_words : int -> unit
(** [set_run_words n] makes a numbering's submission sort at most [n]
    words, at least one and at most 8, for tests. *)

val set_direct_rows : int option -> unit
(** [set_direct_rows n] makes a numbering of at most [m] rows, [Some m],
    store its rows' ids at their rows and one of more sort them by row; or,
    [None], the initial state, makes one do so where its rows' 8 bytes each
    fit half the device's last-level cache. For tests. *)
