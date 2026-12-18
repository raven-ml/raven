(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Which stages are stored, and which are computed where they are read.

    Storing a value costs a kernel and a round trip through memory. Computing it
    where it is read costs its work again, at each place and each time the reads
    compute an element. The functions decide each removable stage
    ({!Indexing.is_removable}) of a graph whose reads name their elements, as
    {!Rangeify.get_kernel_graph} makes it. *)

val fuse : threads:Ops.device list -> Indexing.fresh -> Ops.t -> Ops.t
(** [fuse ~threads fresh graph] is [graph] with each removable stage of several
    elements that its kernels compute no dearer than memory computed at each of
    its reads. [threads] are the devices whose kernels run their points at once.

    A stage whose only read computes each element at most once is computed
    there. Any other is stored if a rule below holds, the stages it reads being
    decided first:

    - its value reduces storage;
    - its value reads more than three storages, unless its readers are stored as
      they are and compute each of its elements at most once in all;
    - its copies past the first exceed 360 nodes, each weighing what {!weight}
      gives it. A read makes one copy, or one for each time the reductions it
      runs in compute an element again: a running sum's windows of [w] compute
      each [w] times. A sum that selects one trip ({!Simplify.load_collapse})
      reads at that trip alone;
    - a broadcast reads it ({!Ops.type-keep}), and its value runs a
      transcendental operation or {!transcendental_work} operations an element,
      unless it is on a device of [threads] and computed once an element;
    - a broadcast reads it, it reads several storages, and each output of a
      reduction would compute it again, unless it holds more bytes than it reads
      or is 360 operations in all.

    Two kinds of values answer to fewer rules. A view of storage, which computes
    positions alone, is read in place however many copies that makes. A value on
    a device of [threads] that holds more bytes than it reads and reduces
    nothing, as a decoded weight, is computed at each read while that computes
    each element at most 64 times and stays within 64 times the work of a Q4_K
    weight's decode.

    With {!Setting.max_kernel_buffers} at [n > 0], an elementwise operation that
    would read [n] storages or more stores its computed sources first, over
    ranges taken from [fresh]. *)

val store_scalars : Ops.t -> Ops.t
(** [store_scalars graph] is [graph] with each removable stage of one element
    stored, at index [0], or computed in each kernel that reads it. It is stored
    if several kernels read it and its value runs a reduction, if a broadcast
    reads it and its value reduces storage, or if the nodes its kernels compute
    again, and those they compute again for the values that read it, exceed 360:
    a program's kernels grow at most linearly in it. *)

(** {1:work Work} *)

val weight : Ops.t list -> int
(** [weight nodes] is the number of nodes [nodes] stand for: a {!Op.Threefry}
    its spelled operations, a transcendental operation {!transcendental_work}, a
    multiply-add two and any other node one. *)

val transcendental_work : unit -> int
(** [transcendental_work ()] is the operations of the float32 exponential
    ({!Transcendental.xexp2}), the least a transcendental function computes. *)

(**/**)

(* For its tests. *)

val threefry_work : unit -> int
