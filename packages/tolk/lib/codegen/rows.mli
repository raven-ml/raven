(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Rows reduced where they are read.

    A kernel that reduces a row and computes an output an element of it, as a
    softmax, is laid out along the row ({!Heuristic.row}). *)

val inline :
  cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t * Ops.t list
(** [inline ~cores graph] is [graph] with stages that reduce a row computed
    where they are read, and the ranges these stages' reductions close.
    [graph]'s removable stages are those {!Fusion.fuse} leaves stored.

    On a device whose kernels run their points in parallel, a removable stage
    whose value runs a reduction and which only kernels read, each as its value,
    is computed in each kernel that reads it where each such kernel, with the
    stage's value in place, is a row kernel whose layout fits
    ({!Heuristic.row}) and holds at most 8192 nodes in the copies of its value
    past the first, one for each element of the row a thread takes, each node
    weighed as {!Fusion.weight} does. One of no range is computed in one kernel
    at most. The step repeats while a stage is inlined, a stage reading one
    inlined in the same round waiting for the next. *)
