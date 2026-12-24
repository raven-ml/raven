(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The order of a kernel's loads and stores.

    The nodes of a kernel run in an order that only their dependencies fix. A
    load that follows a store of what it reads says so, by an {!Op.After} of its
    storage, of its index or of the bound of a loop it runs in. That a store
    follows an earlier load shows only where the stored value reads the load,
    and lowering can fold that away while another node still reads the load:
    where [x[0] = 1] and [y[0] = x[0] + x[1]] came from one loop over lanes, the
    store of [x[0]] no longer says that it runs last.

    {!Linearizer.linearize} happens to list a loop's loads before its stores,
    but an instruction ({!Isa}) is neither, and stands wherever its dependencies
    leave it. *)

val check : Ops.t -> unit
(** [check sink] raises [Invalid_argument], naming the kernel [sink] and the
    storage, if a load of storage that [sink] makes comes after no write of it.
    Such storage holds nothing before its first write, so either [sink] never
    writes what it reads, or a pass lost the {!Op.After} of the write that the
    load follows, and the write with it where nothing else held it. A load comes
    after what it depends on, as {!loads_first} says. The writes are those of
    {!Uniform.writers}.

    A load that follows one write and lost another passes, and so does any load
    of a parameter, which has a value from before. A load is refused too if its
    only write has folded away, under a gate that never holds, and the load has
    not. *)

val loads_first : Ops.t -> Ops.t
(** [loads_first sink] is the kernel [sink] with each store run after the loads
    of its storage that do not depend on it: such a load reads what was there
    before. Each order that keeps the dependencies of the result has every load
    read what it reads in [sink]. Two stores in no order stay so.

    A node depends on its sources, and on what the loops it runs in start after.
    In a loop that both run in, the store waits for the load in each trip. Where
    the load runs in a loop that the store does not, the store waits for the end
    of that loop, and where the store does, that loop waits to start.

    A store of memory that a workgroup shares may also be another thread's, of
    any element, and only a barrier has it wait for this thread's load. So where
    a store of such storage depends on barriers that a load of it does not, one
    of them runs after the load: the last, if none does in [sink]. Two accesses
    are not held so:
    - those of global memory, which tolk places no barrier for;
    - a load, and a store in the next trip of a loop around both. The barrier
      that ends a trip, which [sink] already has, runs after the loads of the
      trip's effects and of the condition of an {!Op.Backedge}.

    A load and a store are left alone where they are shown to be apart: they
    start at two constants from one base. Where they are apart for another
    reason, the store waits though it need not, and two loops that each load
    what the other stores are refused, unless one depends on the other.

    A load whose {!Op.After} of a store was lost is taken for one that comes
    before it, and reads the old value: nothing here tells the two apart.
    {!check} does where the storage is the kernel's own and the load follows no
    other write of it.

    Accesses of two parameters are taken to be of two storages, and only
    [sink]'s own loads and stores count, not what a call or its body does to a
    buffer it is passed. Nor is a race between threads ordered: two threads that
    reach one element, each in its trip of one hardware index.

    [sink] is a lowered kernel whose loops are not chained yet
    ({!Linearizer.add_control_flow}): each {!Op.End} closes one range, and each
    load and store goes through an {!Op.Index} or an {!Op.Shrink}, not cast, of
    a parameter or a buffer.

    Raises [Invalid_argument] if no order runs each load before the stores it
    does not depend on and before the barriers above, as where two loops each
    load what the other stores. Another barrier than the last might allow one,
    but only where neither of the two depends on the other. *)
