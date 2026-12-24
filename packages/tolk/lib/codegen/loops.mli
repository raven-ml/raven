(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Values that share a loop, and values kept out of one.

    The functions take a graph whose reads name their elements, as
    {!Rangeify.get_kernel_graph} makes it, before it decides which of its
    removable stages are stored. *)

val store_reductions :
  cores:(Ops.device * Heuristic.cores) list -> Indexing.fresh -> Ops.t -> Ops.t
(** [store_reductions ~cores fresh graph] is [graph] with the reductions that
    would slow their kernel read from stages of their own, over ranges taken
    from [fresh]:

    - of the matrix products one kernel computes and a tensor core of its device
      takes ([cores]), neither reading the other, each but the first;
    - a reduction of more than 32 terms an element that another of its kernel
      reads inside the ranges it closes, where that kernel has fewer outputs
      than fill its device ([fill] of [cores]). Its own kernel's reductions are
      then asked the same.

    A device that [cores] doesn't name keeps the second in their kernel. Their
    stages are kept. *)

val join_stores : Ops.t -> Ops.t
(** [join_stores graph] is [graph] with the stores that compute the same
    reductions from the stages they share in one loop, and so in one kernel,
    which computes the reductions once. They are on one device, write different
    storage over ranges of the same sizes, under the same ranges they leave
    open, read each stage they share at the same elements, and none waits for
    another. *)

val share_reductions : Ops.t -> Ops.t
(** [share_reductions graph] is [graph] with the reductions of each stored value,
    and those of each loop a back edge repeats, closing the same ranges where
    they close ranges of the same sizes, the outputs of one are among the
    other's, and neither reads the other, through the loops of others too, or
    runs in the ranges it closes: what they share is then computed once, in one
    loop. *)
