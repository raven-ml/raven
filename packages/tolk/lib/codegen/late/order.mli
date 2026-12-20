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

val loads_first : Ops.t -> Ops.t
(** [loads_first sink] is the kernel [sink] with each store run after the loads
    of its storage that do not depend on it: such a load reads what was there
    before. Each order that keeps the dependencies of the result has every load
    read what it reads in [sink]. Two stores in no order stay so.

    A node depends on its sources, and on what the loops it runs in start after.
    In a loop that both run in, the store waits for the load in each trip. Where
    the load runs in a loop that the store does not, the store waits for the end
    of that loop, and where the store does, that loop waits to start.

    A load and a store are left alone where they are shown to be apart: they
    start at two constants from one base. Where they are apart for another
    reason, the store waits though it need not.

    A load whose {!Op.After} of a store was lost is taken for one that comes
    before it, and reads the old value: nothing here tells the two apart.

    Accesses of two parameters are taken to be of two storages, and only
    [sink]'s own loads and stores count, not what a call or its body does to a
    buffer it is passed. Nor is a race between threads ordered: two threads that
    reach one element, each in its trip of one hardware index.

    [sink] is a lowered kernel whose loops are not chained yet
    ({!Linearizer.add_control_flow}): each {!Op.End} closes one range, and each
    load and store goes through an {!Op.Index} or an {!Op.Shrink}, not cast, of
    a parameter or a buffer.

    Raises [Invalid_argument] if no order runs each load before the stores it
    does not depend on, as where two loops each load what the other stores. *)
