(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Gathers, scatters, assemblies and folds: a call's launches of moves.hip.

    Each plans a call that fits and that nx.amd found nothing to refuse in, as
    one call ({!Plan}); [None] where it has no element to write. A launch's grid
    follows its work alone and changes no bit. *)

type index := (int64, Nx_array.Dtype.int64_elt) Nx_array.t
type planned := (Plan.t option, Nx_array.answer) result

val gather :
  axis:int -> dst:('v, 's) Nx_array.t -> index -> ('v, 's) Nx_array.t -> planned
(** [gather ~axis ~dst idx x] plans {!Nx_kernel.S.gather}: one launch. *)

val gather_ranges :
  dst:('v, 's) Nx_array.t ->
  starts:index ->
  ends:index ->
  ('v, 's) Nx_array.t ->
  planned
(** [gather_ranges ~dst ~starts ~ends x] plans {!Nx_kernel.S.gather_ranges}: the
    runs' running maxima of their ends in the workspace, 24 bytes a run and 8
    for each 4096 runs of a row, then the gather. *)

val assemble :
  fill:'v ->
  dst:('v, 's) Nx_array.t ->
  (Nx_array.Move.range iarray * ('v, 's) Nx_array.t) iarray ->
  planned
(** [assemble ~fill ~dst pieces] plans {!Nx_kernel.S.assemble}: a fill where the
    pieces may not cover [dst], then the pieces in order, a launch for each
    group of them its words hold. *)

val fold :
  Nx_kernel.pad -> dst:('v, 's) Nx_array.t -> ('v, 's) Nx_array.t -> planned
(** [fold p ~dst x] plans {!Nx_kernel.S.fold}: one launch. *)

val scatter :
  Nx_kernel.combine ->
  unique:bool ->
  axis:int ->
  dst:('v, 's) Nx_array.t ->
  into:('v, 's) Nx_array.t ->
  index ->
  ('v, 's) Nx_array.t ->
  planned
(** [scatter c ~unique ~axis ~dst ~into idx u] plans {!Nx_kernel.S.scatter}: a
    copy of [into] unless it is [dst], then one pass; for [Set], a zeroing and
    two passes; for a complex [Max] or [Min], a zeroing and two passes for
    complex64, three for complex128; or a float [Add]'s position tree in the
    workspace: its units' keys, or tiles of few targets, their sort by
    {!Sort.word_sort}, then the tree's levels. *)
