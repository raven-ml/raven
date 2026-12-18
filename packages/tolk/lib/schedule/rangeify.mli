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
    whether they run their points at once, a device it does not list taking
    no core and running them in turn. In turn:

    {ol
     {- a value that runs a reduction and is read only in disjoint boxes of
        integer bounds, at least one box read through a map of it alone, is
        stored mapped: each such box holds its map's value, which its readers
        read there, so that the map runs once an element, in the value's kernel.
        A map is the elementwise operations of the box's shape that read the box
        and constants, each a scalar or of the box's shape, read elsewhere
        through one value of the stored value's type: it is computed at every
        element of the value, where every elementwise operation gives a value,
        and kept inside its box only. A box read otherwise, or both raw and
        through a map, is read raw;
     }
     {- ranges index the graph ({!Indexing.run_rangeify}, given [cores]), which
        decides which stores end as one kernel;
     }
     {- the graph is simplified ({!Shape.val-symbolic},
        {!Simplify.pm_reduce_simplify}), and storage that need not exist is
        removed:
        - a stage ({!Op.Stage}) of a constant is the constant, and one that a
          later pass may inline drops the axes its value does not vary along;
        - a stage of a read of storage, or of another stage, at the stage's own
          ranges is the run of that storage or stage the ranges read;
        - an index of a stage that a later pass may inline back is the staged
          value, recomputed at the index, unless it reads more than three
          storages, a reduction in it reads one, or its copies beyond the first
          exceed 360 nodes, so that copies of copies cannot grow the kernels
          faster than the program, nor recomputation the work of a reduction
          past what storing the value costs. A value of more than three
          storages is inlined all the same where: each of its reads is
          computed in a value stored as it is in the graph this step starts
          from, that of a store, the sink or a stage no pass removes; the
          stage is not one kept for being read where it is broadcast
          ({!Ops.type-keep}); and its reads compute each of its elements at
          most once in all, none in a reduction, a read of half its elements
          computing each of them half a time. Its copies beyond the first are
          the nodes of its value inside its ranges, which each index copies,
          times the copies its reads make less one. A {!Op.Threefry}, which
          code generation spells out after this step, counts as its spelled
          operations, a transcendental operation as tolk's float32
          exponential's, and a multiply-add as two. A read makes one copy at
          each distinct index, and in a reduction one per trip of the
          reduction's ranges its index runs in, but at most its trips per
          element of the stage: a running sum's windows of [w] compute each
          element [w] times, and a sum computes each element once. Outputs
          whose index reads a range of a constant size only through floor
          divisions and remainders by constants that divide the size of what
          they apply to, in components that read no other range, read the
          value at one index across the digits these drop, which makes no
          copy, unless another component of the index or a sum computed at
          one trip also runs in that range. A read whose index runs in no reduction range makes one
          copy, as a broadcast through an expand, a reshape or padding does.
          Trips in padding count, since inlined there the value's loads are
          skipped and its arithmetic is not. A sum over
          one range that selects one trip, where an index equals the range
          ({!Simplify.load_collapse}), is computed at that index alone, once for
          each point of the ranges the index runs in, so its range counts as
          the ranges its selecting conditions read besides it, as a read at
          that index would: a factor over another range inside the sum
          broadcasts the selected value along it; reads of stages a later
          pass may inline whose values read no storage, as a range's
          positions do, are seen as those values there, and count such a
          sum's own trips, so that they are inlined as that test assumes. An
          axis the value does not vary along counts neither elements nor trips,
          since inlining at its index leaves the value as it is, and a symbolic
          size counts at its largest. The reads are those of the graph this step
          starts from: a read the step itself makes, such as inlining a reader
          of the stage at several indices, is not counted. They are counted at
          each range of the stage, taking the least count, and stages over one
          device range share it: two such stages read once each, with no range
          of their own, count as read twice;
        - a stage kept for being read where it is broadcast ({!Ops.type-keep})
          stays stored where its value runs a transcendental operation
          ({!Op.Exp2}, {!Op.Log2}, {!Op.Sin}, {!Op.Pow}), or does at least the
          work of tolk's float32 exponential ({!Transcendental.xexp2}),
          simplified, inside its ranges at a read outside a sum that selects one
          trip, a multiply-add counting as two elementwise operations, a
          {!Op.Threefry} as its spelled ones, a transcendental operation as the
          exponential's, and positions as none. On a device whose kernels run
          their points at once it is inlined all the same where its reads
          compute each of its elements at most once and no reduction reads it
          again at outputs its index does not run in;
        - such a stage of more than one storage also stays stored where every
          output of a reduction reads it, its index running only along the
          reduction's ranges;
        - such a stage of more than one storage that a reduction reads again at
          outputs its index does not run in stays stored, unless it holds more
          bytes than it reads or its elements times the work of one element are
          within 360;
        - on a device whose kernels run their points at once, a stage that reads
          storage, runs no reduction and no transcendental operation and holds
          more bytes than it reads, as a decoded weight does, is inlined despite
          the three rules above while its reads compute each of its elements at
          most 64 times in all, and at most 64 times 46 operations, a Q4_K
          weight's decode, in all: the copies its reads make, counted on the
          graph this step starts from, times the most outputs at which a
          reduction, or a stage it is read whole in, reads it again where its
          index does not run, and, read outside any reduction, times the
          positions its reads take for each of its elements. A read in a stage
          that is itself inlined counts once there, so a stage inlined into
          another may be computed more times. Its copies beyond the first then
          count each read once, whatever its trips, against the 360 nodes;
        - an index of storage whose every write is invalid is invalid;
        - a store of a value into itself does nothing;
     }
     {- unless {!Setting.noopt} is set or {!Setting.rows} is off, a stage on a
        device whose kernels run their points at once, that no pass must keep
        whole or as an argument ({!Ops.type-keep}), whose value runs a reduction
        and which only kernels read, each as their value, is computed in each
        kernel that reads it where each such kernel, with the stage's value in
        place, is a row kernel whose layout fits ({!Heuristic.row}). Each kernel
        that computes such a stage's reduction, wherever later steps place it,
        and whose layout still fits ({!Heuristic.kernel_row}), is marked a row
        kernel ({!Ops.kernel_info}'s [row]), which the optimiser lays out along
        its row; one a later step changed so that the layout no longer fits is
        left unmarked, to the optimiser's other rules. The step repeats while a
        stage is inlined, a stage reading one inlined in the same round waiting
        for the next, and the rules above are applied again after it;
     }
     {- a value of no range that [k] kernels compute, each kernel being a stage
        or a store or end whose ranges are all closed, is staged in one element
        on each device where two of its kernels or more compute it, and read by
        those kernels: always, when it holds a reduction, whose work grows with
        what it reads and whose float sums each kernel may combine in its own
        order, and otherwise when [(k - 1) n > 360], [n] the computed nodes of
        its value (elementwise operations and reductions on a device), each
        counted as the nodes above count it, down to storage. A value of no
        device, computed from constants and positions, is staged on the device
        of the kernels that read it, and a device where one kernel reads it
        computes it in that kernel. Values are weighed from the kernels down,
        each where some consumer computes it in fewer kernels; a weak value is
        never staged, and below it, as below a load or a value with ranges, the
        value beneath is weighed in its place. A value that, counted down to the
        values staged below it, holds no reduction and whose nodes are within
        the bound is computed in each kernel again, and those below it count its
        kernels as theirs. A value of [n] nodes that 3 kernels compute is staged
        past 180 nodes. With the bound on stages, a program of [N] nodes makes
        kernels of at most [N] nodes plus 360 for each stage inlined and for
        each value of no range left in several kernels; values with ranges that
        several kernels share through a range are not bounded;
     }
     {- when a kernel may access at most [n] buffers (the setting
        {!Setting.max_kernel_buffers}, if not [0]), an operation that reads [n]
        buffers or more stores its elementwise sources first; and a store
        whose value reads its destination's storage at another index than the
        one it writes, other than through a stage or an {!Op.After}, stores
        its value first, since the store would overwrite elements the value
        reads;
     }
     {- each stage becomes a store into new storage ({!Op.Alloc}) of its
        committed type ({!Ops.commit_dtype}), as large as the stage is at the
        largest size of each of its ranges, closed by an {!Op.End} over its
        ranges and read after it; a stage of storage that effects write ends
        those writes instead. Where an item of the sink stores a stage
        whole, in its order, type and device, into a parameter or buffer
        that nothing else reads or writes and the stage's value does not
        read, and another item reads the stage, the stage is stored into
        that storage instead, unless it is stored narrower than its readers
        read it ({!Ops.widens}); of two such items, the first in the sink's
        order holds it. The item's copy is dropped, and the sink names the
        state that store leaves. Invalid writes are dropped;
     }
     {- each store or end whose ranges are all closed becomes a call to a
        kernel of its own: each state of storage it reads or writes becomes a
        parameter that names no device, the kernel running on its call's
        arguments' devices, numbered from [0], the call passing at slot [k]
        its [k]th argument, its ranges are renumbered from [0], and the call's arguments are those
        states, a state read through a join ({!Ops.is_join}) being the state
        under it, after what the join waits for. An end of a call over {!Ops.Axis_type.Loop}
        ranges is a loop that runs the call once per trip, and no kernel;
     }
     {- the calls' arguments and the storage lose their indices and their views,
        but for the views a loop's call reads that move with the loop's ranges,
        and a run of storage passed to a call compiled on its own
        ({!Shape.run_of_storage}), which the call takes where the run starts.
        The bodies of calls [sink] already holds, as kernels given as code, are
        left as they are.
     }
    }

    With the setting {!Setting.spec} at [1] or more, the result is checked
    against {!Spec.kernel_graph}.

    Raises [Invalid_argument] if a stage has no elements, which a prepared
    graph does not have, if a kernel's value is ordered after effects with no
    storage to hold it, as a constant after a store, or if the check
    fails. *)

(**/**)

val transcendental_work : unit -> int
(** [transcendental_work ()] is the work, in elementwise operations, of tolk's
    float32 exponential, simplified as a frontend's spelling of it meets
    {!Shape.symbolic}: the bound of {!get_kernel_graph}'s step 3 for a stage
    kept for being read where it is broadcast, and what it weighs a
    transcendental operation as. For the suites. *)

val threefry_work : unit -> int
(** [threefry_work ()] is the work, in elementwise operations, of tolk's
    Threefry-2x32 ({!Decomp_op.threefry2x32}) spelled out as code generation
    spells it: what {!get_kernel_graph} weighs an {!Op.Threefry} as. For the
    suites. *)
