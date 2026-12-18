(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** From tensor graphs to kernel graphs.

    A kernel graph is what runs: storage, and calls to kernels that read and
    write it. Each kernel is a {!Op.Sink} carrying {!Ops.type-kernel_info},
    whose loops are ranges ({!Op.Range}) and whose storage is its parameters.
    The graph holds no movements: a value is its storage.

    A tensor graph becomes one in passes:

    + {b Maps.} {!Mapped} stores reduced values with their readers' maps
      applied.
    + {b Stages.} Each value that may be stored before the kernels that read it
      takes a stage ({!Op.Stage}): one that several values read, unless it
      computes nothing, a reduction or a computed value that a broadcast
      repeats, and each argument of a call that the call cannot take as it is.
      Only these last, and the stages the graph came with, are kept
      ({!Indexing.is_kept}). A value of no device takes a stage on each device
      that reads it, and one of a weak type none. A store's destination is read
      through no stage.
    + {b Ranges.} Each store, reduction and stage loops over ranges of its own,
      and each read of a value becomes reads of its sources at the elements it
      needs. A padded element is a [0] the value selects.
    + {b Simplification.} The graph is simplified ({!Shape.val-symbolic},
      {!Simplify.pm_reduce_simplify}). A stage drops the axes its value does not
      vary along, and one of no device that runs no reduction and less work than
      an exponential is computed where it is read.
    + {b Loops.} {!Loops} stores apart, joins and shares loops.
    + {b Fusion.} {!Fusion} computes stages where they are read or stores them,
      then {!Rows} computes those that reduce a row in the kernels laid out
      along it, unless {!Setting.noopt} is set or {!Setting.rows} is off.
    + {b Storage.} Each stage left becomes a store into new storage
      ({!Op.Alloc}), as large as the largest size of its ranges, at its
      committed type ({!Ops.commit_dtype}) or the one {!Indexing.stored_value}
      gives. An item of the sink that stores a stage whole, in its order, type
      and device, into storage nothing else reads or writes holds the stage
      itself, where another item reads the stage. Where the item is several
      disjoint writes ({!Ops.after_disjoint}), or is read itself, the stage's
      kernel writes both storages. A store whose value reads its destination at
      another element than the one it writes stores its value first.
    + {b Kernels.} Each store becomes a call to a kernel of its own. Its
      parameters name no device and are numbered from [0], the call passing at
      slot [k] its [k]th argument: the storage the kernel reads and writes, each
      state of it once, and the variables it reads. A state read through a join
      ({!Ops.is_join}) is the state under it, after what the join waits for. The
      kernel's ranges are numbered from [0]. One that reduces a row {!Rows}
      placed, and whose layout fits ({!Heuristic.kernel_row}), is marked a row
      kernel ({!Ops.kernel_info}). *)

val get_kernel_graph :
  cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t
(** [get_kernel_graph ~cores sink] is the kernel graph of the prepared tensor
    graph [sink] ({!Prepare.prepare_rangeify}). [cores] tell each device's
    kernels ({!Heuristic.val-cores} of its renderer): their tensor cores, and
    whether they run their points in parallel. A device [cores] does not list
    takes no core and runs them in turn.

    Calls [sink] already holds, as kernels given as code, keep their bodies. An
    end over {!Ops.Axis_type.Loop} ranges of a call is a loop that runs the call
    once per trip, and stays one.

    With the setting {!Setting.spec} at [1] or more, the result is checked
    against {!Spec.kernel_graph}.

    Raises [Invalid_argument] if a value is ordered after effects with no
    storage to hold it, as a constant after a store, if a call compiled on its
    own can neither take an argument as it is nor read a copy of it, as one it
    writes that is no run of storage, or if the check fails. *)
