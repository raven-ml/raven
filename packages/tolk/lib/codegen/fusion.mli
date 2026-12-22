(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. ISC License.

  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Which stages are stored, and which are computed where they are read.

    Storing a value costs a kernel and a round trip through memory. Computing it
    where it is read costs its work again, at each place and each time the reads
    compute an element. {!fuse} decides each removable stage
    ({!Indexing.is_removable}) of a graph whose reads name their elements, as
    {!Rangeify.get_kernel_graph} makes it.

    {b Copies.} A read computed in place makes one copy of the stage's value, or
    one for each time the reductions it runs in compute an element again: a
    running sum's windows of [w] compute each [w] times. A sum that selects one
    trip ({!Simplify.load_collapse}) reads at that trip alone.

    {b Work.} A node counts one, a multiply-add two, a {!Op.Threefry} its
    spelled operations and a transcendental operation an exponential's, those of
    {!Transcendental.xexp2} at float32, the least such a function computes. *)

val fuse :
  cores:(Ops.device * Heuristic.cores) list -> Indexing.fresh -> Ops.t -> Ops.t
(** [fuse ~cores fresh graph] is [graph] with each removable stage stored, or
    computed at each of its reads where that is no dearer than memory. [cores]
    tell each device's kernels, as {!Rangeify.get_kernel_graph} takes them.

    A stage whose only read computes each element at most once is computed
    there. Any other of several elements is stored if a rule below holds, the
    stages it reads being decided first:

    - its value reduces storage;
    - its value reads more than three storages, unless its readers are stored as
      they are and compute each of its elements at most once in all;
    - its copies past the first exceed 360 nodes;
    - a broadcast reads it ({!Ops.type-keep}), and its value runs a
      transcendental operation or an exponential's work an element, unless its
      device runs a kernel's points in parallel and they compute each element
      once;
    - a broadcast reads it, it reads several storages, and each output of a
      reduction would compute it again, unless it holds more bytes than it reads
      or is 360 operations in all.

    A view of storage, which computes positions alone, is read in place however
    many copies that makes. Where points run in parallel, a value that holds
    more bytes than it reads and reduces nothing, as a decoded weight, is
    computed at each read while that computes each element at most 64 times and
    stays within 64 times the work of a Q4_K weight's decode.

    A stage of one element is stored, at the index [0], if a broadcast reads it
    and its value reduces storage, if several kernels read it and its value runs
    a reduction, or if the nodes its kernels compute again, and those they
    compute again for the values that read it, exceed 360. So a program's
    kernels grow at most linearly in it.

    With {!Setting.max_kernel_buffers} at [n > 0], an elementwise operation that
    would read [n] storages or more stores its computed sources first, over
    ranges taken from [fresh]. *)

val weight : Ops.t list -> int
(** [weight nodes] is the work of [nodes], each counted as above, positions
    included. *)

val is_free : Ops.t -> bool
(** [is_free x] is whether the value [x] costs nothing to compute where it is
    read: arithmetic on constants and positions, on no device, that runs no
    reduction and less work than an exponential. A value holds those inlined
    into it, so a chain of them stops growing. *)

(**/**)

(* For its tests. *)

val transcendental_work : unit -> int
(** [transcendental_work ()] is an exponential's work. *)

val threefry_work : unit -> int
