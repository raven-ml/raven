(*---------------------------------------------------------------------------
  Copyright (c) 2024 the tiny corp. MIT License (see LICENSE-tinygrad).
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: MIT AND ISC
  ---------------------------------------------------------------------------*)

(** From tensor graphs to kernel graphs.

    A {e kernel graph} holds what runs, storage and the calls to kernels that
    read and write it. Each kernel is a {!Op.Sink} carrying
    {!Ops.type-kernel_info}, whose loops are ranges ({!Op.Range}) and whose
    storage is its parameters. A value of the graph is its storage, and the only
    movements left are in arguments that calls take as they are: runs of storage
    ({!Shape.run_of_storage}) and views that move with a loop around the call.

    A tensor graph becomes one in passes, described here in the terms of
    {!Indexing}:

    + {b Maps.} {!Mapped} stores reduced values with their readers' maps
      applied.
    + {b Stages.} Each value that may be stored before the kernels that read it
      takes a stage ({!Op.Stage}). Such a value is a computed value that several
      values read or a broadcast repeats, a reduction that one value reads
      through padding to at least twice its elements, the computed source of a
      gather ({!Indexing.is_gather}), or an argument of a call that the call
      cannot take as it is. The stages of arguments, and those the graph came
      with, are kept, and the others removable. A value on no device takes a
      stage on each device that reads it, and a value of a weak type only where
      it is such an argument. A store's destination is read through no stage.
    + {b Ranges.} Each store, reduction and stage loops over ranges of its own,
      and each read of a value becomes reads of its sources at the elements it
      needs. A padded element is a [0] the value selects.
    + {b Simplification.} The graph is simplified ({!Shape.val-symbolic},
      {!Simplify.pm_reduce_simplify}). A removable stage drops the axes its
      value does not vary along. A stage of a free value ({!Fusion.is_free}) is
      computed where it is read, a kept one only if it is one value throughout.
    + {b Loops.} {!Loops} stores reductions apart, joins stores and shares
      loops.
    + {b Fusion.} {!Fusion} stores each removable stage or computes it where it
      is read. {!Rows} then computes those that reduce a row in the kernels laid
      out along it, unless {!Setting.noopt} is set or {!Setting.rows} is off.
    + {b Storage.} Each stage left becomes a store into new storage
      ({!Op.Alloc}), as large as the largest size of its ranges, at its
      committed type ({!Ops.commit_dtype}) or the one {!Indexing.stored_value}
      gives. Where an item of the sink stores a stage whole, in its order, type
      and device, into storage nothing else reads or writes, and the stage has
      another reader, that storage holds the stage. If the item is several
      disjoint writes ({!Ops.after_disjoint}), or is read itself, the stage's
      kernel writes both storages. A store whose value reads its destination at
      another element than the one it writes stores its value first, over the
      ranges its ends close. A stage under a range it leaves open, as one in a
      loop of lanes ({!Ops.end_}), stays a stage, in the registers of the kernel
      that reads it.
    + {b Kernels.} Each store becomes a call to a kernel of its own. The
      kernel's parameters name no device and are numbered from [0], the call
      passing at slot [k] its [k]th argument: the storage the kernel reads and
      writes, each state of it once, and the variables it reads. Register
      storage is the kernel's own, and so is a state that waits for an effect of
      the kernel ({!Indexing.runs_inside}): the kernel takes its storage. A
      state read through a join ({!Ops.is_join}) is the state under it, after
      what the join waits for. The kernel's ranges are numbered from [0]. A
      kernel that reduces a row {!Rows} placed, and whose layout fits
      ({!Heuristic.kernel_row}), is marked a row kernel ({!Ops.kernel_info}). *)

val storage_param : Ops.t -> int -> Ops.t
(** [storage_param u slot] is the parameter of [slot] by which a kernel takes
    [u], a state of storage or a view of it: of its shape, type and start
    ({!Shape.storage_phase}), and of no device. *)

val get_kernel_graph :
  cores:(Ops.device * Heuristic.cores) list -> Ops.t -> Ops.t
(** [get_kernel_graph ~cores sink] is the kernel graph of the prepared tensor
    graph [sink] ({!Prepare.prepare_rangeify}). [cores] tell each device's
    kernels ({!Heuristic.val-cores} of its renderer): their tensor cores, and
    whether they run their points in parallel. A device [cores] does not list
    takes no core and runs them in turn.

    Calls [sink] already holds, such as kernels given as code, keep their
    bodies. An end over {!Ops.Axis_type.Loop} ranges of a call is a loop that
    runs the call once per trip, and stays one.

    With the setting {!Setting.spec} at [1] or more, the result is checked
    against {!Spec.kernel_graph}.

    Raises [Invalid_argument] if a value is ordered after effects and no storage
    holds it, such as a constant after a store. Raises [Invalid_argument] if a
    call compiled on its own can neither take an argument as it is nor read a
    copy of it, such as one it writes that is not a run of storage. Raises
    [Invalid_argument] if a kernel that a back edge repeats takes more buffers
    than {!Setting.max_kernel_buffers}, since no stage can split it. Raises
    [Invalid_argument] if the check fails. *)
