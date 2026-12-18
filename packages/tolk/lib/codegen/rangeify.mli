(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** From tensor graphs to kernel graphs.

    A kernel graph is what runs: storage, and calls to kernels that read and
    write it. Each kernel is a {!Op.Sink} carrying {!Ops.type-kernel_info},
    whose loops are ranges ({!Op.Range}) and whose storage is its parameters.
    The graph holds no movements: a value is its storage. *)

val get_kernel_graph :
  cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t
(** [get_kernel_graph ~cores sink] is the kernel graph of the prepared tensor
    graph [sink] ({!Prepare.prepare_rangeify}). [cores] tell each device's
    kernels ({!Heuristic.val-cores} of its renderer): their tensor cores, and
    whether they run their points at once. A device [cores] does not list takes
    no core and runs them in turn.

    + {b Maps.} A reduced value read only through maps of its parts is stored
      mapped ({!Mapped.store}).
    + {b Stages.} Each value that may be stored before the kernels that read it
      takes a stage ({!Op.Stage}): one that several values read, unless it
      computes nothing, a reduction or a computed value that a broadcast
      repeats, and each argument of a call. Only these last, and the stages
      [sink] came with, are kept ({!Indexing.is_kept}). A value of no device
      takes a stage on each device that reads it. A value of a weak type takes
      none.
    + {b Ranges.} Each store, reduction and stage loops over ranges of its own,
      and each read of a value becomes reads of its sources at the elements it
      needs. No movement is left. A padded element is a [0] the value selects.
    + {b Simplification.} The graph is simplified ({!Shape.val-symbolic},
      {!Simplify.pm_reduce_simplify}). A stage drops the axes its value does not
      vary along, and one of a value of no device, which runs no reduction and
      less work than an exponential, is computed where it is read.
    + {b Loops.} Reductions a kernel would run inside another's loop are stored
      apart, stores that compute the same reductions join one loop, and so do
      the reductions of one value ({!Loops}).
    + {b Fusion.} Each removable stage is computed where it is read, or stored
      ({!Fusion}). Then, unless {!Setting.noopt} is set or {!Setting.rows} is
      off, those that reduce a row are computed in the kernels laid out along it
      ({!Rows.inline}).
    + {b Storage.} Each stage left becomes a store into new storage
      ({!Op.Alloc}), as large as the largest size of its ranges, at its
      committed type ({!Ops.commit_dtype}) or the narrower one
      {!Indexing.stored_value} gives. Where an item of the sink stores a stage
      whole, in its order, type and device, into storage nothing else reads or
      writes, and another item reads the stage, it is stored there instead, and
      the item's copy is dropped. A store whose value reads its destination at
      another element than the one it writes stores its value first, which it
      would otherwise overwrite before reading it.
    + {b Kernels.} Each store becomes a call to a kernel of its own. Its
      parameters name no device and are numbered from [0], the call passing at
      slot [k] its [k]th argument: the storage the kernel reads and writes, each
      state of it once, and the variables it reads. A state read through a join
      ({!Ops.is_join}) is the state under it, after what the join waits for. The
      kernel's ranges are numbered from [0]. One that reduces a row
      {!Rows.inline} placed, and whose layout fits ({!Heuristic.kernel_row}), is
      marked a row kernel ({!Ops.kernel_info}).

    Calls [sink] already holds, as kernels given as code, keep their bodies. An
    end over {!Ops.Axis_type.Loop} ranges of a call is a loop that runs the call
    once per trip, and stays one.

    With the setting {!Setting.spec} at [1] or more, the result is checked
    against {!Spec.kernel_graph}.

    Raises [Invalid_argument] if a value is ordered after effects with no
    storage to hold it, as a constant after a store, if an argument of a call
    compiled on its own starts off the boundary its code was made for, or if the
    check fails. *)
