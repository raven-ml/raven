(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The lanes of a kernel's loops that only store.

    A kernel may hold several loops, as a step of a solver over lanes that stop
    apart does. The optimisations give lanes to one of them, and none to a loop
    that is no axis of the kernel. A C compiler makes vectors of the others, and
    nothing does where tolk fills vector registers itself: {!take} does, for
    each loop that only stores and whose trips threads do not share. *)

val take : Renderer.t -> Ops.t -> Ops.t
(** [take ren sink] is the kernel [sink], its ranges not yet expanded, with
    vectors for trips in each loop below, where {!Renderer.fills_vectors} holds
    of [ren], which has the types [sink] computes, and {!Setting.noopt} is not
    set. Such a loop:
    - is an {!Ops.Axis_type.Loop}, or an {!Ops.Axis_type.Weak} range whose trips
      threads cannot share ({!Blocks.can_split}). It is the innermost that its
      {!Op.End} closes ({!Ops.closed_ranges});
    - has a constant number of trips, no fewer than the lanes a vector register
      has of the widest type it moves;
    - closes stores alone, each of other storage than the others, without a
      gate, at an address that is the loop's range and what the loop does not
      change;
    - stores what elementwise operations make of values that do not name the
      loop's range, which are read once before it, and of elements it loads as
      it stores, from storage it does not store or from where the same store
      stores;
    - holds no other loop and no lanes.

    The trips left over run in a loop of their own after it. Both loops keep the
    range's type, within the other ranges the end closes. *)

val takes_within : Renderer.t -> Ops.t -> Ops.t -> bool
(** [takes_within ren sink axis] is [true] iff {!take} gives vectors to a loop
    of [sink] whose trips compute from the range [axis] around it, once the
    effects of [sink] are bare ({!Simplify.pin_effects}). Lanes along [axis]
    would leave that loop without. *)
