(*---------------------------------------------------------------------------
  Copyright (c) 2026 The Raven authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** This machine's memory for functions that reach it.

    {!Function} checks every argument first. Sizes are positive, addresses are
    on a page, and contiguous memory is at most 2 MiB, a huge page that starts
    on 2 MiB. What the system refuses raises {!Fail.Failed}, and off Linux
    every value but {!page} and {!set_own_length} raises it. Any domain may
    use this module. *)

val page : int
(** [page] is the system's page size in bytes. *)

val huge : int
(** [huge] is the size of a huge page, 2 MiB. Contiguous memory larger than a
    page is one huge page. *)

val reserve : base:int -> int -> unit
(** [reserve ~base n] reserves [n] addresses from [base] once per range, for
    {!map} and {!alloc} only. *)

val map : ?va:int -> int -> int
(** [map n] is the address of [n] bytes, a multiple of {!page}, of new, zeroed,
    shared memory of the process, at [va] or where the system chooses. It is
    neither locked nor read for its addresses, since a function behind an
    IOMMU reaches it through mappings that VFIO removes when the process's
    files close. It allocates nothing once the system answered, so that a
    caller records the address before anything can cut it. *)

val unmap : int -> int -> unit
(** [unmap a n] releases the [n] bytes of {!map} memory at [a]. *)

(** {1:store Memory that outlives the process}

    The memory of functions taken physically, which outlives the process as
    {{!Function.dma}system memory} states. It lies in huge pages of a file of
    the process under the machine's root, in [dev/hugepages], laid out as
    [sysmem.ml] comments. The process holds a read lock of an open file
    description on its file while it lives (fcntl(2)), so a file whose lock is
    free is a dead process's. {!collect_dead}, {!left} and {!forget} tell a dead
    process's file by testing for that lock, and place none. A system without
    such locks, Windows, tells no file dead: they delete nothing and {!left} is
    [false]. Only Linux takes a function physically.

    A child of [fork] keeps the addresses its parent reserved ({!reserve}) and
    none of its files. A store stays its maker's. *)

type store
(** The type for the memory of one take of a function taken physically. A
    store counts each 2 MiB block that holds memory it allocated or reached
    ({!reach}), and a block's huge page goes back once no store counts it.
    A store's count of a block changes in one step with the block's, so an
    exception, an asynchronous one too, leaves each store giving back exactly
    what it counts ({!free_all}). *)

val store : root:string -> bus:string -> store
(** [store ~root ~bus] is the memory of the function at [bus] of the machine
    whose root is [root]. It makes its file at the first {!alloc}. *)

val root : store -> string
(** [root s] is the root of [s]'s machine. *)

val alloc :
  ?contiguous:bool ->
  ?va:int ->
  store ->
  int ->
  (Window.t * (int * int) list) option
(** [alloc s n] is [n] bytes, rounded up to {!page}, of new, zeroed memory in
    huge pages of the file under [s]'s root, with its physical runs read from
    [proc/self/pagemap] there. Each run lies in one 2 MiB block, and the runs of
    neighbouring blocks merge where their physical pages follow. The memory lies
    at [va], or at addresses of the process's own, on 2 MiB if [contiguous]
    memory is larger than a page. [va] and the 2 MiB blocks around it lie in a
    range {!reserve} reserved, as {!Function.alloc_dma} checks. It is [None] if
    the machine has no free huge page for a new block, or the process no free
    addresses of its own. [s] counts each block from the step that takes it,
    so an exception that ends the call leaves the memory to {!free_all} of
    [s].
    Raises {!Fail.Failed}, counting nothing, if a block holds memory of
    another root, or if the root's [proc/self/mounts] shows its [dev/hugepages]
    on no hugetlbfs of 2 MiB pages. *)

val free : store -> Window.t -> unit
(** [free s w] gives back [s]'s count of {!alloc}'s memory [w]. A huge page goes
    back once no store counts it. A [w] that [s] counts no more, such as after
    {!free_all}, gives back nothing. A huge page whose give-back an exception
    ended goes back at the next {!alloc} in its 2 MiB block, or at the next
    {!free_all} of any store. *)

val close : store -> unit
(** [close s] records that [s]'s function, with its bus mastering off, reaches
    no memory any more: it gives back [s]'s counts of {!reach}, and the
    function leaves the lists of the process's files, each of which goes
    once it lists no function and holds no memory. The memory {!alloc} gave
    stays, mapped and counted, for {!free} and {!free_all}. A file a dead
    process left goes at {!collect_dead} once it lists no function, or at
    {!forget} of each function it lists. A [close] of [s] called again after
    an exception ended one finishes it. *)

val free_all : store -> unit
(** [free_all s] gives back every count of {!alloc}'s memory that [s] holds,
    which the process's windows on it then no longer reach, and each file of
    [s]'s root that then lists no function and holds no memory goes. It
    changes no file's list, which a later store of the same function may
    have joined, so it follows {!close} of [s] once [s]'s function masters
    the bus no more. A [free_all] called again after an exception ended one
    finishes it. *)

val set_own_length : int -> int
(** [set_own_length n] makes each range of the process's own addresses that
    {!alloc} reserves from then on, for memory without an address, [n] bytes,
    or as many as a request needs. It is the length it replaces. The first
    is 1 GiB. *)

val reach : store -> int -> int -> (int * int) list option
(** [reach s a n] is the physical runs of the [n] bytes at [a], if each 2 MiB
    block that holds them is one {!alloc} gave under [s]'s root, which a
    store still counts. [s] counts them, so their huge pages stay until
    {!unreach}, and their file stays until [s]'s function no longer reaches
    it either. It is [None], recording nothing, otherwise.

    Raises {!Fail.Failed}, recording nothing, if the record cannot be written
    for after the process's death. *)

val unreach : store -> int -> int -> unit
(** [unreach s a n] ends one {!reach} of [s] of the [n] bytes at [a], if [s]
    counts one. *)

val exit : unit -> unit
(** [exit ()] deletes the process's files that list no function, blocks and
    all, since nothing else frees them once the process exits. Their memory
    stays mapped until then. The exit function of {!Local} calls it, after
    its takes are given back. *)

val collect_dead : root:string -> unit
(** [collect_dead ~root] deletes the files under [root] that dead processes
    left and that list no function, whatever memory they hold. Each function
    that reached such a file has been released with its bus mastering off, or
    its GPU has been reset. Called at each take of a function of the machine. *)

val left : root:string -> bus:string -> bool
(** [left ~root ~bus] is [true] iff a dead process left memory under [root]
    that the function at [bus] reaches. The GPU may still write it, and
    holds its pages until {!forget}. Raises {!Fail.Failed}, naming the file, if
    a file under [root] cannot be opened for another reason than its end. *)

val forget : root:string -> bus:string -> unit
(** [forget ~root ~bus] records that the GPU of the function at [bus] was
    reset, so that it reaches none of the memory that dead processes left. The
    function leaves the list of every file under [root] that a dead process
    left. Each such file that no function reaches then goes, also when
    another process's [forget] of another function of the file runs at the
    same time. The
    process's own files keep listing the function, since its driver may reach
    their memory again, until its release ({!close}). Called with the function
    taken. *)
