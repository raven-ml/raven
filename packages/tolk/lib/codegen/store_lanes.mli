(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The lanes of a kernel's loops that only store.

    A loop inside a kernel may fill or copy an array, as a loop of lanes does
    its carries. The optimisations give a kernel's axes lanes and leave such a
    loop one element a trip: a C compiler makes vectors of it, and nothing does
    where tolk fills vector registers itself. *)

val take : Renderer.t -> Ops.t -> Ops.t
(** [take ren sink] is the kernel [sink], its ranges not yet expanded, with
    vectors for trips in each {!Ops.Axis_type.Loop} that only stores consecutive
    elements, where {!Renderer.fills_vectors} holds of [ren] and it has the
    types [sink] computes. Such a loop:
    - has a constant number of trips, more than the lanes a vector register has
      of the widest type it moves;
    - closes one store without a gate, whose address is the loop's range and
      what the loop does not change;
    - stores what elementwise operations make of values the loop does not change
      and of elements it loads as it stores, from other buffers or from where it
      stores;
    - holds no other loop and no lanes.

    The trips left over run in a loop of their own after it. *)
